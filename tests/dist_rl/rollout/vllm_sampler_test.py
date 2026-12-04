# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project

"""Tests for VllmSampler."""

import asyncio
import collections
import importlib
import importlib.metadata
import sys
from types import SimpleNamespace
from typing import Any
from unittest import mock

from absl.testing import absltest
import numpy as np

try:
  import transformers  # pylint: disable=g-import-not-at-top,unused-import
except ImportError:
  pass

_orig_meta_version = importlib.metadata.version


def _version_shim(pkg):
  if pkg == "transformers":
    return "5.0.0"
  return _orig_meta_version(pkg)


importlib.metadata.version = _version_shim

try:
  import openai_harmony  # pylint: disable=g-import-not-at-top,unused-import
except ImportError:
  # openai_harmony is not installed in every environment this test runs in,
  # so stub it only when it is missing; where it is installed, a stub would
  # shadow the real package. vLLM uses openai_harmony.Message as a pydantic
  # field type (ChatCompletionMessageParam), so the stub's Message must be a
  # type pydantic can build a schema for. A MagicMock attribute makes
  # importing vLLM fail with PydanticSchemaGenerationError.
  _openai_harmony_stub = mock.MagicMock()
  _openai_harmony_stub.Message = Any
  sys.modules["openai_harmony"] = _openai_harmony_stub

for _name in (
    "xgrammar",
    "xgrammar.structural_tag",
    "xgrammar.openai_tool_call_schema",
):
  try:
    importlib.import_module(_name)
  except ImportError:
    sys.modules[_name] = mock.MagicMock()

# Import before vllm so vLLM patches it directly instead of adding an import
# hook, which breaks under TAP's import profiler.
importlib.import_module("torch._inductor.pattern_matcher")

from tunix.common import configs  # pylint: disable=g-import-not-at-top
from tunix.dist_rl.common import datatypes  # pylint: disable=g-import-not-at-top
from tunix.dist_rl.rollout import sampler as base_sampler_lib  # pylint: disable=g-import-not-at-top
from tunix.dist_rl.rollout import vllm_sampler  # pylint: disable=g-import-not-at-top
from tunix.dist_rl.weight_sync import raiden_weight_sync_delegate  # pylint: disable=g-import-not-at-top
from tunix.dist_rl.worker import accelerator_info as accelerator_info_lib  # pylint: disable=g-import-not-at-top
from vllm.engine.async_llm_engine import AsyncLLMEngine  # pylint: disable=g-import-not-at-top
from vllm.v1.engine import core_client  # pylint: disable=g-import-not-at-top

_FAKE_CPU_DEVICE_WIRE = [
    {"platform": "cpu", "device_kind": "cpu", "device_id": 0}
]


def _config(**overrides: Any) -> configs.RolloutConfig:
  """Returns a RolloutConfig that VllmSampler can build its engine args from."""
  fields: dict[str, Any] = dict(
      tensor_parallel_size=1,
      data_parallel_size=1,
      rollout_vllm_model_version="Qwen/Qwen2.5-1.5B",
  )
  fields.update(overrides)
  return configs.RolloutConfig(**fields)


def _parallel_config(
    dp_size: int = 1,
    *,
    dp_local_size: int | None = None,
    external_lb: bool = False,
    hybrid_lb: bool = False,
    dp_rank_local: int | None = None,
) -> SimpleNamespace:
  """Returns a live-engine ParallelConfig stub for VllmSampler.start()."""
  return SimpleNamespace(
      data_parallel_size=dp_size,
      data_parallel_size_local=(
          dp_size if dp_local_size is None else dp_local_size
      ),
      data_parallel_external_lb=external_lb,
      data_parallel_hybrid_lb=hybrid_lb,
      local_engines_only=external_lb or hybrid_lb,
      data_parallel_rank_local=dp_rank_local,
  )


class VllmSamplerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.mock_engine = mock.MagicMock()
    self.mock_engine.pause_generation = mock.AsyncMock()
    self.mock_engine.resume_generation = mock.AsyncMock()
    self.mock_engine.reset_prefix_cache = mock.AsyncMock()
    self.mock_engine.collective_rpc = mock.AsyncMock(return_value=[])
    self.mock_engine.do_log_stats = mock.AsyncMock()
    self.mock_engine.vllm_config = SimpleNamespace(
        parallel_config=_parallel_config(1)
    )

    self.sampler = vllm_sampler.VllmSampler(
        server_id="vllm_slice_01",
        config=_config(
            temperature=0.7,
            return_logprobs=True,
            weight_sync_mode="raiden",
        ),
    )
    self.sampler._engine = self.mock_engine
    self.sampler._is_running = True

  def test_single_sampling_request(self):
    async def mock_generate_stream(
        prompt, sampling_params, request_id, *, data_parallel_rank=None
    ):
      del prompt, sampling_params, data_parallel_rank
      mock_output_choice = SimpleNamespace(
          text=f"completion result for {request_id}",
          token_ids=[101, 102, 103],
          cumulative_logprob=-0.6,
          finish_reason="stop",
          logprobs=[
              {101: SimpleNamespace(logprob=-0.1)},
              {102: SimpleNamespace(logprob=-0.2)},
              {103: SimpleNamespace(logprob=-0.3)},
          ],
          routed_experts=None,
      )
      yield SimpleNamespace(outputs=[mock_output_choice])

    self.mock_engine.generate.side_effect = mock_generate_stream

    req = base_sampler_lib.SamplingRequest(
        request_id="req_01",
        prompt="Test prompt",
        max_tokens=16,
    )
    response = asyncio.run(self.sampler.sample(req))
    self.assertIsInstance(response, base_sampler_lib.SamplingResponse)
    self.assertEqual(response.request_id, "req_01")
    self.assertEqual(response.text, "completion result for req_01")
    np.testing.assert_array_equal(response.token_ids, [101, 102, 103])
    np.testing.assert_allclose(response.logprobs, [-0.1, -0.2, -0.3])
    self.assertEqual(response.finish_reason, "stop")

  def test_batch_sampling_requests(self):
    async def mock_generate_stream(
        prompt, sampling_params, request_id, *, data_parallel_rank=None
    ):
      del prompt, sampling_params, data_parallel_rank
      if request_id == "req_a":
        choice = SimpleNamespace(
            text="completion a",
            token_ids=[10, 20],
            finish_reason="stop",
            logprobs=[
                {10: SimpleNamespace(logprob=-0.5)},
                {20: SimpleNamespace(logprob=-0.6)},
            ],
            routed_experts=None,
        )
      else:
        choice = SimpleNamespace(
            text="completion b",
            token_ids=[30, 40],
            finish_reason="length",
            logprobs=[
                {30: SimpleNamespace(logprob=-0.7)},
                {40: SimpleNamespace(logprob=-0.8)},
            ],
            routed_experts=None,
        )
      yield SimpleNamespace(outputs=[choice])

    self.mock_engine.generate.side_effect = mock_generate_stream

    reqs = [
        base_sampler_lib.SamplingRequest(
            request_id="req_a",
            prompt="Prompt A",
        ),
        base_sampler_lib.SamplingRequest(
            request_id="req_b",
            prompt="Prompt B",
        ),
    ]
    responses = asyncio.run(self.sampler.sample(reqs))
    self.assertIsInstance(responses, list)
    self.assertLen(responses, 2)
    self.assertEqual(responses[0].request_id, "req_a")
    self.assertEqual(responses[0].text, "completion a")
    self.assertEqual(responses[1].request_id, "req_b")
    self.assertEqual(responses[1].text, "completion b")
    self.assertEqual(responses[1].finish_reason, "length")

  def test_fs_weight_sync_mode_fails_fast(self):
    with self.assertRaisesRegex(ValueError, "weight_sync_mode='fs' needs"):
      vllm_sampler.VllmSampler(
          server_id="fs_unsupported",
          config=_config(weight_sync_mode="fs"),
      )

  def test_sample_error_resilience(self):
    async def mock_failing_stream(
        prompt, sampling_params, request_id, *, data_parallel_rank=None
    ):
      del prompt, sampling_params, request_id, data_parallel_rank
      raise RuntimeError("OOM on sequence generation")
      yield None

    self.mock_engine.generate.side_effect = mock_failing_stream
    reqs = [
        base_sampler_lib.SamplingRequest(
            prompt="Test error prompt",
            request_id="err_req",
        )
    ]
    results = asyncio.run(self.sampler.sample(reqs))
    self.assertLen(results, 1)
    res = results[0]
    self.assertIsNotNone(res.error)
    self.assertEqual(res.error.error_type, "RuntimeError")
    self.assertIn("OOM", res.error.message)
    self.assertTrue(res.error.retryable)

  def test_malformed_response_raises_instead_of_empty_completion(self):
    async def mock_generate_stream(
        prompt, sampling_params, request_id, *, data_parallel_rank=None
    ):
      del prompt, sampling_params, request_id, data_parallel_rank
      yield SimpleNamespace(
          outputs=[
              SimpleNamespace(
                  text="two tokens",
                  token_ids=[1, 2],
                  finish_reason="stop",
                  # One logprob for two tokens: SamplingResponse rejects it.
                  logprobs=[{1: SimpleNamespace(logprob=-0.1)}],
              )
          ]
      )

    self.mock_engine.generate.side_effect = mock_generate_stream
    req = base_sampler_lib.SamplingRequest(request_id="bad", prompt="p")
    with self.assertRaisesRegex(ValueError, "logprobs shape"):
      asyncio.run(self.sampler.sample(req))

  def test_num_logprobs_above_one_returns_topk(self):
    seen_params = []
    lp = lambda x: SimpleNamespace(logprob=x)
    choice = SimpleNamespace(
        text="ab",
        token_ids=[5, 6],
        finish_reason="stop",
        logprobs=[
            {5: lp(-2.0), 7: lp(-0.1), 8: lp(-1.5)},
            {6: lp(-0.2), 9: lp(-1.0)},
        ],
    )

    async def mock_generate_stream(
        prompt, sampling_params, request_id, *, data_parallel_rank=None
    ):
      del prompt, request_id, data_parallel_rank
      seen_params.append(sampling_params)
      yield SimpleNamespace(outputs=[choice])

    self.mock_engine.generate.side_effect = mock_generate_stream

    def _sample(sampler):
      sampler._engine = self.mock_engine
      sampler._is_running = True
      req = base_sampler_lib.SamplingRequest(prompt="p")
      return asyncio.run(sampler.sample(req))

    # Top-k is requested even when the sampled logprobs are not.
    topk_sampler = vllm_sampler.VllmSampler(
        "topk", _config(return_logprobs=False, num_logprobs=2)
    )
    topk_sampler.initialize()
    self.assertEqual(topk_sampler.engine_args.max_logprobs, 2)
    res = _sample(topk_sampler)
    np.testing.assert_allclose(res.logprobs, [-2.0, -0.2])
    np.testing.assert_array_equal(res.topk_token_ids, [[7, 8], [6, 9]])
    np.testing.assert_allclose(res.topk_logprobs, [[-0.1, -1.5], [-0.2, -1.0]])
    self.assertIsNone(_sample(self.sampler).topk_token_ids)
    self.assertEqual([p.logprobs for p in seen_params], [2, 1])

    # Top-k that does not cover the generated tokens is rejected.
    for missing in (None, []):
      choice.logprobs = missing
      with self.assertRaisesRegex(ValueError, "topk_token_ids has 0 rows"):
        _sample(topk_sampler)

  def test_lifecycle_methods(self):
    self.sampler._mesh = "mock_mesh"
    asyncio.run(self.sampler.pause())
    self.assertTrue(self.sampler._is_paused)
    self.mock_engine.pause_generation.assert_not_awaited()

    asyncio.run(self.sampler.resume())
    self.assertFalse(self.sampler._is_paused)
    self.mock_engine.resume_generation.assert_not_awaited()

    mesh = asyncio.run(self.sampler.get_mesh())
    self.assertEqual(mesh, "mock_mesh")

    asyncio.run(self.sampler.stop())
    self.assertFalse(self.sampler._is_running)
    self.assertIsNone(self.sampler._engine)

  def test_weight_sync_lifecycle(self):
    self.mock_engine.collective_rpc.side_effect = [
        [{
            "unit": {
                "job_name": "rollout",
                "job_replica_id": "",
                "data_name": "",
                "data_replica_idx": 0,
            },
            "variables": (),
            "mesh_shape": (1,),
            "mesh_axes": ("fsdp",),
            "data_address": "",
            "control_plane_rpc_address": "",
        }],
        [],  # start_weight_update
        [{"tensor": 1.0}],  # raiden_h2d
        [],  # refresh_model_state_leaves
        [],  # finish_weight_update
        [],  # start_weight_update (round 2)
        [],  # finish_weight_update (abort round 2)
    ]

    meta = asyncio.run(self.sampler.get_weight_sync_metadata())
    self.assertLen(meta, 1)

    sync_req = base_sampler_lib.WeightSyncRequest(
        policy_version=1, extra_config={"req_id": "r1", "uuid": 1}
    )
    res_pre = asyncio.run(self.sampler.pre_weight_sync(sync_req))
    self.assertTrue(res_pre)
    self.mock_engine.collective_rpc.assert_any_call(
        "start_weight_update", args=(), kwargs={"free_kv_cache": False}
    )

    res_sync = asyncio.run(self.sampler.weight_sync(sync_req))
    self.assertIsNone(res_sync)
    self.mock_engine.collective_rpc.assert_any_call(
        "raiden_h2d", args=(), kwargs={"uuid": 1}
    )
    self.mock_engine.collective_rpc.assert_any_call(
        "refresh_model_state_leaves", args=(), kwargs={}
    )

    res_post = asyncio.run(self.sampler.post_weight_sync(sync_req))
    self.assertEqual(res_post, 1)
    self.mock_engine.collective_rpc.assert_any_call(
        "finish_weight_update", args=(), kwargs={}
    )

    status = asyncio.run(self.sampler.get_weight_sync_status())
    self.assertEqual(status.get("phase"), "committed")
    self.assertEqual(
        asyncio.run(self.sampler.get_transfer_status("r1")), "SUCCESS"
    )

    # Test abort path on next round (with higher uuid)
    sync_req_2 = base_sampler_lib.WeightSyncRequest(
        policy_version=2, extra_config={"req_id": "r2", "uuid": 2}
    )
    asyncio.run(self.sampler.pre_weight_sync(sync_req_2))
    res_abort = asyncio.run(self.sampler.abort_weight_sync(sync_req_2))
    self.assertTrue(res_abort)
    status_2 = asyncio.run(self.sampler.get_weight_sync_status())
    self.assertEqual(status_2.get("phase"), "aborted")

  def test_get_load_info(self):
    self.mock_engine.engine = SimpleNamespace(
        make_stats=lambda: SimpleNamespace(
            num_waiting_reqs=3,
            num_running_reqs=1,
            kv_cache_usage=0.255,
        )
    )
    load_info = asyncio.run(self.sampler.get_load_info())
    self.assertIsInstance(load_info, base_sampler_lib.LoadInfo)
    self.assertEqual(load_info.num_requests_waiting, 3)
    self.assertEqual(load_info.num_requests_running, 1)
    self.assertAlmostEqual(load_info.kv_cache_usage_perc, 25.5)

  def test_engine_args_built_from_config(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="engine_args",
        config=_config(
            kv_cache_size=4096,
            tensor_parallel_size=2,
            data_parallel_size=3,
            return_routed_experts=True,
            seed=1234,
            rollout_vllm_model_version="Qwen/Qwen3-8B",
            rollout_vllm_hbm_utilization=0.75,
            rollout_vllm_async_scheduling=True,
            rollout_vllm_max_num_seqs=16,
            rollout_vllm_max_num_batched_tokens=4096,
            rollout_vllm_hf_config_path="/tmp/hf_config.json",
            rollout_vllm_kwargs={"dtype": "bfloat16"},
        ),
    )
    self.assertIsNone(sampler.engine_args)
    sampler.initialize()
    engine_args = sampler.engine_args
    self.assertIsNotNone(engine_args)
    assert engine_args is not None
    self.assertEqual(engine_args.model, "Qwen/Qwen3-8B")
    self.assertEqual(engine_args.max_model_len, 4096)
    self.assertTrue(engine_args.trust_remote_code)
    self.assertEqual(engine_args.gpu_memory_utilization, 0.75)
    self.assertEqual(engine_args.hf_config_path, "/tmp/hf_config.json")
    self.assertEqual(engine_args.tensor_parallel_size, 2)
    self.assertEqual(engine_args.data_parallel_size, 3)
    self.assertTrue(engine_args.async_scheduling)
    self.assertEqual(engine_args.max_num_seqs, 16)
    self.assertEqual(engine_args.max_num_batched_tokens, 4096)
    self.assertEqual(engine_args.max_logprobs, 1)
    self.assertEqual(engine_args.logprobs_mode, "processed_logprobs")
    self.assertTrue(engine_args.enable_return_routed_experts)
    self.assertEqual(engine_args.seed, 1234)
    self.assertEqual(engine_args.dtype, "bfloat16")

  def test_lora_config_expanded_and_rejects_dp_greater_than_one(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="lora_args",
        config=_config(
            data_parallel_size=1,
            rollout_vllm_lora_config={"max_lora_rank": 16, "max_loras": 2},
        ),
    )
    sampler.initialize()
    assert sampler.engine_args is not None
    self.assertTrue(sampler.engine_args.enable_lora)
    self.assertEqual(sampler.engine_args.max_lora_rank, 16)
    self.assertEqual(sampler.engine_args.max_loras, 2)

    with self.assertRaisesRegex(
        ValueError, "LoRA is not supported with rollout data parallelism"
    ):
      vllm_sampler.VllmSampler(
          server_id="lora_bad_dp",
          config=_config(
              data_parallel_size=2,
              rollout_vllm_lora_config={"max_lora_rank": 16},
          ),
      )

    with self.assertRaisesRegex(
        ValueError, "LoRA is not supported with rollout data parallelism"
    ):
      vllm_sampler.VllmSampler(
          server_id="lora_bad_dp_kwarg",
          config=_config(
              data_parallel_size=1,
              rollout_vllm_lora_config={"max_lora_rank": 16},
              rollout_vllm_kwargs={"data_parallel_size": 2},
          ),
      )

  def test_rollout_vllm_kwargs_override_engine_args(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="engine_args_override",
        config=_config(
            kv_cache_size=4096,
            rollout_vllm_kwargs={
                "async_scheduling": None,
                "max_model_len": 2048,
            },
        ),
    )
    sampler.initialize()
    assert sampler.engine_args is not None
    self.assertIsNone(sampler.engine_args.async_scheduling)
    self.assertEqual(sampler.engine_args.max_model_len, 2048)

  def test_additional_config_passed_only_when_set(self):
    unset = vllm_sampler.VllmSampler(server_id="no_extra", config=_config())
    unset.initialize()
    assert unset.engine_args is not None
    self.assertEqual(unset.engine_args.additional_config, {})
    with_extra = vllm_sampler.VllmSampler(
        server_id="extra",
        config=_config(
            rollout_vllm_additional_config={
                "model": "maxtext",
                "maxtext_config": {
                    "weight_dtype": "bfloat16",
                    "allow_split": True,
                },
            },
            rollout_vllm_kwargs={
                "additional_config": {
                    "sharding": {"ep": 4},
                    "maxtext_config": {"allow_split": False},
                }
            },
        ),
    )
    with_extra.initialize()
    assert with_extra.engine_args is not None
    self.assertEqual(
        with_extra.engine_args.additional_config,
        {
            "model": "maxtext",
            "sharding": {"ep": 4},
            "maxtext_config": {
                "weight_dtype": "bfloat16",
                "allow_split": False,
            },
        },
    )

  def test_non_positive_parallelism_raises(self):
    with self.assertRaisesRegex(ValueError, "tensor_parallel_size"):
      vllm_sampler.VllmSampler(
          server_id="bad_parallelism", config=configs.RolloutConfig()
      )

  def test_weight_sync_starts_an_idle_engine(self):
    self.sampler._is_running = False
    self.mock_engine.collective_rpc.side_effect = lambda method, **_kwargs: (
        [_FAKE_CPU_DEVICE_WIRE]
        if method == accelerator_info_lib.VLLM_DEVICE_RECORDS_RPC
        else []
    )
    mock_llm_cls = mock.MagicMock()
    mock_llm_cls.from_engine_args.return_value = self.mock_engine

    async def run_test():
      await self.sampler.bind_weight_sync()
      mock_llm_cls.from_engine_args.assert_called_once_with(
          self.sampler.engine_args
      )
      self.mock_engine.collective_rpc.assert_any_call(
          "bind_raiden_sync",
          args=(0, 4, "replica_vllm_slice_01"),
          kwargs={},
      )

      await self.sampler.get_weight_sync_metadata()
      mock_llm_cls.from_engine_args.assert_called_once()
      await self.sampler.stop()

    with mock.patch(
        "vllm.engine.async_llm_engine.AsyncLLMEngine",
        mock_llm_cls,
    ):
      asyncio.run(run_test())

  def test_raiden_disabled_phases_short_circuit_before_engine_start(self):
    uninit = vllm_sampler.VllmSampler(
        server_id="uninit_no_raiden", config=_config(weight_sync_mode="none")
    )
    self.assertIsNone(asyncio.run(uninit.bind_weight_sync()))
    self.assertTrue(
        asyncio.run(
            uninit.pre_weight_sync(base_sampler_lib.WeightSyncRequest())
        )
    )
    self.assertTrue(
        asyncio.run(
            uninit.post_weight_sync(base_sampler_lib.WeightSyncRequest())
        )
    )
    self.assertTrue(
        asyncio.run(
            uninit.abort_weight_sync(base_sampler_lib.WeightSyncRequest())
        )
    )
    with self.assertRaises(NotImplementedError):
      asyncio.run(uninit.get_weight_sync_metadata())
    with self.assertRaisesRegex(
        RuntimeError, "supports Raiden weight sync only"
    ):
      asyncio.run(uninit.weight_sync(base_sampler_lib.WeightSyncRequest()))

  def test_raiden_job_name_derived_from_server_id(self):
    sampler = vllm_sampler.VllmSampler(server_id="worker-42", config=_config())
    self.assertEqual(sampler.raiden_job_name, "replica_worker-42")

  def test_init_does_not_warn_when_server_mode_is_on(self):
    with self.assertNoLogs(vllm_sampler.logger, level="WARNING"):
      vllm_sampler.VllmSampler(
          server_id="worker-default",
          config=_config(rollout_vllm_server_mode=True),
      )

  def test_init_warns_when_server_mode_is_false(self):
    with self.assertLogs(level="WARNING") as cm:
      vllm_sampler.VllmSampler(
          server_id="worker-warn",
          config=_config(rollout_vllm_server_mode=False),
      )
    self.assertTrue(
        any("rollout_vllm_server_mode=False" in msg for msg in cm.output)
    )

  def test_canonicalize_variable_names_bracketed_to_dotted(self):
    entry = {
        "unit": {"job_name": "destination"},
        "variables": [
            {"name": "['base']['decoder']['layers_0']['w']", "shape": (10, 10)},
            {"name": "['model']['decoder']['w2'].value", "shape": (20, 20)},
            {"name": "already.canonical.key", "shape": (30, 30)},
        ],
    }
    canonical = raiden_weight_sync_delegate.canonicalize_variable_names(entry)
    names = [v["name"] for v in canonical["variables"]]
    self.assertEqual(
        names, ["decoder.layers.0.w", "decoder.w2", "already.canonical.key"]
    )

  def test_canonicalize_variable_names_empty_key_raises(self):
    entry = {
        "variables": [
            {"name": "['base'].value"},
        ]
    }
    with self.assertRaisesRegex(ValueError, "canonicalised to an empty key"):
      raiden_weight_sync_delegate.canonicalize_variable_names(entry)

  def test_canonicalize_variable_names_collision_raises(self):
    entry = {
        "variables": [
            {"name": "['base']['decoder']['layers_0']['w']"},
            {"name": "['model']['decoder']['layers'][0]['w'].value"},
        ]
    }
    with self.assertRaisesRegex(ValueError, "both canonicalise to"):
      raiden_weight_sync_delegate.canonicalize_variable_names(entry)

  def test_canonicalize_variable_names_passthrough(self):
    empty_entry = {"unit": {"job_name": "dst"}}
    self.assertEqual(
        raiden_weight_sync_delegate.canonicalize_variable_names(empty_entry),
        empty_entry,
    )

  def test_partial_rollout_uses_pause_generation_keep_and_preserves_cache(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="vllm_slice_partial",
        config=_config(weight_sync_mode="raiden", partial_rollout=True),
    )
    sampler._engine = self.mock_engine
    sampler._is_running = True

    req = base_sampler_lib.WeightSyncRequest(
        policy_version=1, extra_config={"req_id": "r1", "uuid": 1}
    )
    asyncio.run(sampler.pre_weight_sync(req))
    self.mock_engine.pause_generation.assert_awaited_once_with(
        mode="keep", clear_cache=False
    )
    self.mock_engine.reset_prefix_cache.assert_not_awaited()

    asyncio.run(sampler.post_weight_sync(req))
    self.mock_engine.reset_prefix_cache.assert_not_awaited()
    self.mock_engine.resume_generation.assert_awaited_once()

  def test_build_vllm_params_forwards_cache_salt(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="cache_salt",
        config=_config(temperature=0.6, partial_rollout=True),
    )
    req = base_sampler_lib.SamplingRequest(
        prompt="test", max_tokens=32, cache_salt="policy_v4"
    )
    vllm_params = sampler._build_vllm_params(req)
    self.assertEqual(getattr(vllm_params, "cache_salt", None), "policy_v4")

  def test_sample_forwards_cache_salt_for_string_and_token_prompts(self):
    captured_prompts = []

    async def mock_generate_stream(
        prompt, sampling_params, request_id, *, data_parallel_rank=None
    ):
      del sampling_params, request_id, data_parallel_rank
      captured_prompts.append(prompt)
      yield SimpleNamespace(
          outputs=[
              SimpleNamespace(
                  text="ok",
                  token_ids=[1],
                  finish_reason="stop",
                  logprobs=None,
              )
          ]
      )

    self.mock_engine.generate.side_effect = mock_generate_stream
    reqs = [
        base_sampler_lib.SamplingRequest(
            request_id="turn0_str",
            prompt="Turn 0 prompt string",
            max_tokens=16,
            cache_salt="policy_v0",
        ),
        base_sampler_lib.SamplingRequest(
            request_id="turn1_tokens",
            prompt=np.array([10, 20, 30], dtype=np.int32),
            max_tokens=16,
            cache_salt="policy_v0",
        ),
        base_sampler_lib.SamplingRequest(
            request_id="unsalted_str",
            prompt="Unsalted string prompt",
            max_tokens=16,
        ),
        base_sampler_lib.SamplingRequest(
            request_id="unsalted_tokens",
            prompt=np.array([40, 50], dtype=np.int32),
            max_tokens=16,
        ),
    ]
    asyncio.run(self.sampler.sample(reqs))
    self.assertEqual(
        captured_prompts,
        [
            {"prompt": "Turn 0 prompt string", "cache_salt": "policy_v0"},
            {"prompt_token_ids": [10, 20, 30], "cache_salt": "policy_v0"},
            "Unsalted string prompt",
            {"prompt_token_ids": [40, 50]},
        ],
    )

  def test_build_vllm_params_forwards_routed_experts_prompt_start(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="routed_experts", config=_config(temperature=0.6)
    )
    req = base_sampler_lib.SamplingRequest(
        prompt="test", max_tokens=32, routed_experts_prompt_start=48
    )
    vllm_params = sampler._build_vllm_params(req)
    self.assertEqual(
        getattr(vllm_params, "routed_experts_prompt_start", 0), 48
    )

  def test_build_vllm_params_detokenizes(self):
    """Callers that read `SamplingResponse.text` get text back."""
    sampler = vllm_sampler.VllmSampler(
        server_id="detokenize", config=_config(temperature=0.6)
    )
    req = base_sampler_lib.SamplingRequest(
        prompt="test",
        max_tokens=32,
    )
    vllm_params = sampler._build_vllm_params(req)
    self.assertTrue(vllm_params.detokenize)
    self.assertTrue(vllm_params.include_stop_str_in_output)

  def test_build_vllm_params_applies_rollout_vllm_sampling_kwargs(self):
    """A worker opts out of the detokenize and stop-string defaults."""
    sampler = vllm_sampler.VllmSampler(
        server_id="sampling_kwargs",
        config=_config(
            rollout_vllm_sampling_kwargs={
                "detokenize": False,
                "include_stop_str_in_output": False,
            }
        ),
    )
    req = base_sampler_lib.SamplingRequest(
        prompt="test",
        max_tokens=32,
    )
    vllm_params = sampler._build_vllm_params(req)
    self.assertFalse(vllm_params.detokenize)
    self.assertFalse(vllm_params.include_stop_str_in_output)

  def test_build_vllm_params_maps_rollout_config(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="config_mapping",
        config=_config(
            temperature=0.6,
            top_p=0.8,
            top_k=20,
            max_tokens_to_generate=128,
            eos_tokens=[1, 2],
            return_logprobs=True,
        ),
    )
    req = base_sampler_lib.SamplingRequest(prompt="test")
    vllm_params = sampler._build_vllm_params(req)
    self.assertAlmostEqual(vllm_params.temperature, 0.6)
    self.assertAlmostEqual(vllm_params.top_p, 0.8)
    self.assertEqual(vllm_params.top_k, 20)
    self.assertEqual(vllm_params.max_tokens, 128)
    self.assertEqual(vllm_params.stop_token_ids, [1, 2])
    self.assertEqual(vllm_params.logprobs, 1)

  def test_build_vllm_params_defaults_unset_rollout_config_fields(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="config_defaults",
        config=_config(top_p=None, top_k=None, return_logprobs=False),
    )
    req = base_sampler_lib.SamplingRequest(prompt="test")
    vllm_params = sampler._build_vllm_params(req)
    self.assertAlmostEqual(vllm_params.top_p, 0.95)
    self.assertEqual(vllm_params.top_k, -1)
    self.assertIsNone(vllm_params.logprobs)

  def test_build_vllm_params_request_max_tokens_takes_precedence(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="max_tokens",
        config=_config(
            max_tokens_to_generate=128,
            rollout_vllm_sampling_kwargs={"max_tokens": 64},
        ),
    )
    req = base_sampler_lib.SamplingRequest(prompt="test", max_tokens=32)
    vllm_params = sampler._build_vllm_params(req)
    self.assertEqual(vllm_params.max_tokens, 32)

  def test_pre_weight_sync_forwards_free_kv_cache_and_tracks_transfer_status(
      self,
  ):
    self.assertEqual(
        asyncio.run(self.sampler.get_transfer_status("transfer_99")),
        "MISSING",
    )
    sync_req = base_sampler_lib.WeightSyncRequest(
        policy_version=12,
        extra_config={"req_id": "transfer_99", "uuid": 1},
    )
    asyncio.run(self.sampler.pre_weight_sync(sync_req, free_kv_cache=True))
    self.assertTrue(self.sampler._is_paused)
    self.mock_engine.reset_prefix_cache.assert_awaited_once()
    self.mock_engine.collective_rpc.assert_any_call(
        "start_weight_update", args=(), kwargs={"free_kv_cache": True}
    )
    self.assertEqual(
        asyncio.run(self.sampler.get_transfer_status("transfer_99")),
        "IN_PROGRESS",
    )

    asyncio.run(self.sampler.post_weight_sync(sync_req))
    self.assertEqual(
        asyncio.run(self.sampler.get_transfer_status("transfer_99")),
        "SUCCESS",
    )

  def test_clear_prefix_cache(self):
    self.sampler._cache_valid = True
    asyncio.run(self.sampler._clear_prefix_cache())
    self.assertFalse(self.sampler._cache_valid)
    self.mock_engine.reset_prefix_cache.assert_awaited_once()

  def test_raiden_h2d_forwards_uuid(self):
    asyncio.run(self.sampler.raiden_h2d(uuid=123))
    self.mock_engine.collective_rpc.assert_awaited_once_with(
        "raiden_h2d", args=(), kwargs={"uuid": 123}
    )

  def test_raiden_h2d_defaults_uuid_to_none(self):
    asyncio.run(self.sampler.raiden_h2d())
    self.mock_engine.collective_rpc.assert_awaited_once_with(
        "raiden_h2d", args=(), kwargs={"uuid": None}
    )

  def _make_dp_sampler(
      self,
      dp_size: int,
      *,
      live_parallel_config: SimpleNamespace | None = None,
      **config_overrides: Any,
  ) -> tuple[vllm_sampler.VllmSampler, list[tuple[str, int | None]]]:
    recorded: list[tuple[str, int | None]] = []
    pc = live_parallel_config or _parallel_config(dp_size)
    self.mock_engine.vllm_config = SimpleNamespace(parallel_config=pc)
    num_ranks = (
        pc.data_parallel_size_local
        if pc.local_engines_only
        else pc.data_parallel_size
    )

    async def _gen(
        prompt, sampling_params, request_id, *, data_parallel_rank=None
    ):
      del prompt, sampling_params
      if data_parallel_rank is not None and not (
          0 <= data_parallel_rank < num_ranks
      ):
        raise ValueError(
            f"data_parallel_rank {data_parallel_rank} out of [0, {num_ranks})"
        )
      recorded.append((request_id, data_parallel_rank))
      yield SimpleNamespace(
          outputs=[
              SimpleNamespace(
                  text="ok", token_ids=[1], finish_reason="stop", logprobs=None
              )
          ]
      )

    self.mock_engine.generate.side_effect = _gen
    self.mock_engine.collective_rpc.reset_mock()
    self.mock_engine.engine_core = mock.create_autospec(
        core_client.DPLBAsyncMPClient, instance=True
    )
    self.mock_engine.engine_core.call_utility_all_async.return_value = [
        [] for _ in range(max(1, num_ranks))
    ]
    sampler = vllm_sampler.VllmSampler(
        server_id=f"vllm_dp{dp_size}",
        config=_config(data_parallel_size=dp_size, **config_overrides),
    )
    sampler._engine = self.mock_engine
    sampler._is_running = True
    return sampler, recorded

  def _sample_route(
      self, sampler: vllm_sampler.VllmSampler, route_key: str | None
  ) -> None:
    req_id = route_key if route_key else "anon"
    asyncio.run(
        sampler.sample(
            base_sampler_lib.SamplingRequest(
                request_id=req_id, route_key=route_key, prompt="p"
            )
        )
    )

  def test_sticky_dp_routing_pins_turns_and_balances_across_ranks(self):
    dp_size = 4
    sampler, recorded = self._make_dp_sampler(dp_size)

    # Wave 1 spreads 4 distinct episodes evenly across all ranks.
    wave1 = [f"t{i}" for i in range(dp_size)]
    for key in wave1:
      self._sample_route(sampler, key)
    wave1_ranks = dict(recorded)
    self.assertEqual(set(wave1_ranks.values()), set(range(dp_size)))

    # Subsequent turns in reverse order reuse each episode's pinned rank.
    recorded.clear()
    for _ in range(2):
      for key in reversed(wave1):
        self._sample_route(sampler, key)
    for key, rank in recorded:
      self.assertEqual(rank, wave1_ranks[key])

    # Wave 2 brings total active load to 2 episodes per rank.
    recorded.clear()
    for i in range(dp_size, 2 * dp_size):
      self._sample_route(sampler, f"t{i}")
    all_ranks = list(wave1_ranks.values()) + [rank for _, rank in recorded]
    self.assertEqual(
        collections.Counter(all_ranks), {r: 2 for r in range(dp_size)}
    )

    # Releasing a rank-0 pin frees rank 0 (idempotent on repeat release); next
    # new episode selects the freed least-loaded rank.
    rank0_key = next(k for k, r in wave1_ranks.items() if r == 0)
    sampler.release_route(rank0_key)
    sampler.release_route(rank0_key)
    recorded.clear()
    self._sample_route(sampler, "t_new")
    self.assertEqual(recorded, [("t_new", 0)])

  def test_sticky_dp_routing_anonymous_and_single_dp_not_pinned(self):
    # Multi-DP with unset/empty route_key passes None and does not skew load.
    dp_sampler, recorded = self._make_dp_sampler(4)
    self._sample_route(dp_sampler, None)
    self._sample_route(dp_sampler, "")
    self.assertEqual([rank for _, rank in recorded], [None, None])
    recorded.clear()
    for i in range(4):
      self._sample_route(dp_sampler, f"k{i}")
    self.assertEqual({rank for _, rank in recorded}, {0, 1, 2, 3})

    # Single-DP passes None even when route_key is set.
    single_sampler, single_recorded = self._make_dp_sampler(1)
    self._sample_route(single_sampler, "t1")
    single_sampler.release_route("t1")
    self.assertEqual(single_recorded, [("t1", None)])

  def test_sticky_dp_routes_reset_on_cache_clear_and_stop(self):
    sampler, recorded = self._make_dp_sampler(
        4, weight_sync_mode="raiden", partial_rollout=True
    )
    self._sample_route(sampler, "t0")
    self._sample_route(sampler, "t1")
    self.assertEqual(recorded, [("t0", 0), ("t1", 1)])

    # partial_rollout with free_kv_cache=False keeps sticky pins intact.
    sync_req = base_sampler_lib.WeightSyncRequest(
        policy_version=1, extra_config={"req_id": "r1", "uuid": 1}
    )
    asyncio.run(sampler.pre_weight_sync(sync_req, free_kv_cache=False))
    asyncio.run(sampler.post_weight_sync(sync_req))
    recorded.clear()
    self._sample_route(sampler, "t1")
    self.assertEqual(recorded, [("t1", 1)])

    # pre_weight_sync with free_kv_cache=True clears prefix cache and drops
    # pins so surviving episodes re-spread from rank 0; releasing an
    # already-cleared key is a safe no-op.
    sync_req_clear = base_sampler_lib.WeightSyncRequest(
        policy_version=2, extra_config={"req_id": "r2", "uuid": 2}
    )
    asyncio.run(sampler.pre_weight_sync(sync_req_clear, free_kv_cache=True))
    asyncio.run(sampler.post_weight_sync(sync_req_clear))
    sampler.release_route("t0")
    recorded.clear()
    self._sample_route(sampler, "t1")
    self.assertEqual(recorded, [("t1", 0)])

    # stop() also drops residual pins before a subsequent engine lifecycle.
    asyncio.run(sampler.stop())
    sampler._engine = self.mock_engine
    sampler._is_running = True
    sampler._is_paused = False
    recorded.clear()
    self._sample_route(sampler, "t2")
    self.assertEqual(recorded, [("t2", 0)])

  def test_sticky_dp_routing_syncs_dp_size_from_live_engine(self):
    cases = (
        (
            "internal_lb",
            4,
            _parallel_config(4, dp_local_size=1),
            [0, 1, 2, 3],
            True,
        ),
        (
            "spmd_downgrade",
            4,
            _parallel_config(1, dp_local_size=1),
            [None] * 4,
            False,
        ),
        (
            "hybrid_lb",
            8,
            _parallel_config(8, dp_local_size=2, hybrid_lb=True),
            [0, 1, 0, 1],
            True,
        ),
        (
            "hybrid_lb_zero_sentinel",
            4,
            _parallel_config(4, dp_local_size=0, hybrid_lb=True),
            [None] * 4,
            False,
        ),
        (
            "external_lb",
            4,
            _parallel_config(4, dp_local_size=2, external_lb=True),
            [None] * 4,
            False,
        ),
        (
            "offline_single_rank",
            4,
            _parallel_config(4, dp_rank_local=0),
            [None] * 4,
            False,
        ),
    )
    for name, req_dp, pc, expected_ranks, expects_all_engines in cases:
      with self.subTest(name=name):
        sampler, recorded = self._make_dp_sampler(
            req_dp, live_parallel_config=pc
        )
        sampler._engine = None
        sampler._is_running = False
        mock_llm_cls = mock.MagicMock()
        mock_llm_cls.from_engine_args.return_value = self.mock_engine

        self.mock_engine.collective_rpc.return_value = [_FAKE_CPU_DEVICE_WIRE]
        self.mock_engine.engine_core.call_utility_all_async.return_value = [
            [_FAKE_CPU_DEVICE_WIRE]
            for _ in range(
                max(
                    1,
                    pc.data_parallel_size_local
                    if pc.local_engines_only
                    else pc.data_parallel_size,
                )
            )
        ]

        async def _run(s=sampler):
          await s.start()
          for i in range(4):
            res = await s.sample(
                base_sampler_lib.SamplingRequest(
                    request_id=f"e{i}", route_key=f"e{i}", prompt="p"
                )
            )
            self.assertIsNone(res.error)
          await s.raiden_h2d(uuid=1)
          await s.stop()

        with mock.patch(
            "vllm.engine.async_llm_engine.AsyncLLMEngine", mock_llm_cls
        ):
          asyncio.run(_run())
        self.assertEqual([r for _, r in recorded], expected_ranks)
        engine_core = self.mock_engine.engine_core
        if expects_all_engines:
          self.assertEqual(
              engine_core.call_utility_all_async.await_args_list,
              [
                  mock.call(
                      "collective_rpc",
                      accelerator_info_lib.VLLM_DEVICE_RECORDS_RPC,
                      None,
                      (),
                      {},
                  ),
                  mock.call(
                      "collective_rpc", "raiden_h2d", None, (), {"uuid": 1}
                  ),
              ],
          )
          self.mock_engine.collective_rpc.assert_not_awaited()
        else:
          self.assertEqual(
              self.mock_engine.collective_rpc.await_args_list,
              [
                  mock.call(
                      accelerator_info_lib.VLLM_DEVICE_RECORDS_RPC,
                      args=(),
                      kwargs={},
                  ),
                  mock.call("raiden_h2d", args=(), kwargs={"uuid": 1}),
              ],
          )
          engine_core.call_utility_all_async.assert_not_awaited()

  def test_multi_dp_collective_rpc_flattens_all_dp_engines(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="vllm_dp3_tp2",
        config=_config(
            tensor_parallel_size=2,
            data_parallel_size=3,
            weight_sync_mode="raiden",
        ),
    )

    def _unit_dict(dp_rank: int, tp_rank: int) -> dict[str, Any]:
      return {
          "unit": {
              "job_name": "replica_vllm_dp3_tp2",
              "job_replica_id": f"{dp_rank}_{tp_rank}",
              "data_name": "weights",
              "data_replica_idx": dp_rank * 2 + tp_rank,
          },
          "variables": (),
          "mesh_shape": (3, 2),
          "mesh_axes": ("dp", "tp"),
          "shards": (f"10.0.0.{dp_rank + 1}:{20000 + tp_rank}",),
          "control_plane_rpc_address": (
              f"10.0.0.{dp_rank + 1}:{21000 + tp_rank}"
          ),
      }

    engine_core = mock.create_autospec(
        core_client.DPLBAsyncMPClient, instance=True
    )
    engine_core.call_utility_all_async.side_effect = [
        [
            [_unit_dict(dp, 0), _unit_dict(dp, 1)]
            for dp in range(3)
        ],
        [
            [{"w": float(dp * 2)}, {"w": float(dp * 2 + 1)}]
            for dp in range(3)
        ],
        [[None, None], [None, None], [None, None]],
    ]
    engine = mock.MagicMock()
    engine.collective_rpc = mock.AsyncMock(
        side_effect=AssertionError(
            "dp_size > 1 must call engine_core.call_utility_all_async"
        )
    )
    engine.engine_core = engine_core
    sampler._engine = engine
    sampler._is_running = True

    meta = asyncio.run(sampler.get_weight_sync_metadata())
    self.assertLen(meta, 6)
    self.assertEqual(
        [m.unit.data_replica_idx for m in meta], [0, 1, 2, 3, 4, 5]
    )
    self.assertEqual(meta[0].shards, ("10.0.0.1:20000",))
    self.assertEqual(meta[-1].shards, ("10.0.0.3:20001",))
    engine_core.call_utility_all_async.assert_any_await(
        "collective_rpc", "get_raiden_metadata", None, (), {}
    )

    checksums = asyncio.run(sampler.raiden_h2d(uuid=7))
    self.assertEqual(
        checksums,
        [
            {"w": 0.0},
            {"w": 1.0},
            {"w": 2.0},
            {"w": 3.0},
            {"w": 4.0},
            {"w": 5.0},
        ],
    )
    engine_core.call_utility_all_async.assert_any_await(
        "collective_rpc", "raiden_h2d", None, (), {"uuid": 7}
    )

    asyncio.run(sampler.refresh_model_state_leaves())
    engine_core.call_utility_all_async.assert_any_await(
        "collective_rpc", "refresh_model_state_leaves", None, (), {}
    )
    engine.collective_rpc.assert_not_awaited()

  def test_multi_dp_collective_rpc_fails_fast_on_dp_count_mismatch(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="vllm_dp4",
        config=_config(
            tensor_parallel_size=2,
            data_parallel_size=4,
            weight_sync_mode="raiden",
        ),
    )
    engine_core = mock.create_autospec(
        core_client.DPLBAsyncMPClient, instance=True
    )
    engine = mock.MagicMock()
    engine.engine_core = engine_core
    sampler._engine = engine
    sampler._is_running = True

    for returned_count in (1, 5):
      with self.subTest(returned_count=returned_count):
        engine_core.call_utility_all_async.return_value = [
            [{"w": 0.0}, {"w": 1.0}] for _ in range(returned_count)
        ]
        with self.assertRaisesRegex(
            RuntimeError, f"expected 4 DP engine results.*got {returned_count}"
        ):
          asyncio.run(sampler.raiden_h2d(uuid=1))

  def test_multi_dp_get_weight_sync_metadata_rejects_duplicate_units(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="vllm_dp2_dup",
        config=_config(
            tensor_parallel_size=2,
            data_parallel_size=2,
            weight_sync_mode="raiden",
        ),
    )
    dup_unit = {
        "unit": {
            "job_name": "replica_vllm_dp2_dup",
            "job_replica_id": "0_0",
            "data_name": "weights",
            "data_replica_idx": 0,
        },
        "variables": (),
        "mesh_shape": (2, 2),
        "mesh_axes": ("dp", "tp"),
        "shards": ("10.0.0.1:20000",),
        "control_plane_rpc_address": "10.0.0.1:21000",
    }
    unique_unit = {
        "unit": {
            "job_name": "replica_vllm_dp2_dup",
            "job_replica_id": "0_1",
            "data_name": "weights",
            "data_replica_idx": 1,
        },
        "variables": (),
        "mesh_shape": (2, 2),
        "mesh_axes": ("dp", "tp"),
        "shards": ("10.0.0.1:20001",),
        "control_plane_rpc_address": "10.0.0.1:21001",
    }
    engine_core = mock.create_autospec(
        core_client.DPLBAsyncMPClient, instance=True
    )
    engine_core.call_utility_all_async.return_value = [
        [dup_unit, unique_unit],
        [dup_unit],
    ]
    engine = mock.MagicMock()
    engine.engine_core = engine_core
    sampler._engine = engine
    sampler._is_running = True

    with self.assertRaisesRegex(
        RuntimeError, "duplicate Raiden work unit IDs"
    ) as ctx:
      asyncio.run(sampler.get_weight_sync_metadata())
    self.assertIn("job_replica_id='0_0'", str(ctx.exception))
    self.assertNotIn("job_replica_id='0_1'", str(ctx.exception))

  def test_weight_sync_when_raiden_disabled(self):
    sampler = vllm_sampler.VllmSampler(
        server_id="vllm_no_raiden", config=_config(weight_sync_mode="none")
    )
    self.assertFalse(sampler.enable_raiden)
    self.assertIsNone(asyncio.run(sampler.bind_weight_sync()))
    with self.assertRaises(NotImplementedError):
      asyncio.run(sampler.get_weight_sync_metadata())
    self.assertTrue(
        asyncio.run(
            sampler.pre_weight_sync(base_sampler_lib.WeightSyncRequest())
        )
    )
    with self.assertRaises(RuntimeError):
      asyncio.run(sampler.weight_sync(base_sampler_lib.WeightSyncRequest()))
    self.assertTrue(
        asyncio.run(
            sampler.post_weight_sync(base_sampler_lib.WeightSyncRequest())
        )
    )
    self.assertTrue(
        asyncio.run(
            sampler.abort_weight_sync(base_sampler_lib.WeightSyncRequest())
        )
    )

    invalid_cfg = _config()
    invalid_cfg.weight_sync_mode = "invalid"  # type: ignore[assignment]
    with self.assertRaises(ValueError):
      vllm_sampler.VllmSampler(server_id="bad_mode", config=invalid_cfg)

  def test_bind_weight_sync_omits_auto_h2d_by_default_and_passes_false_when_disabled(
      self,
  ):
    asyncio.run(self.sampler.bind_weight_sync())
    self.mock_engine.collective_rpc.assert_awaited_once_with(
        "bind_raiden_sync",
        args=(0, 4, self.sampler.raiden_job_name),
        kwargs={},
    )

    deferred_sampler = vllm_sampler.VllmSampler(
        server_id="vllm_deferred",
        config=_config(
            weight_sync_mode="raiden",
            weight_sync_auto_h2d=False,
        ),
    )
    deferred_engine = mock.MagicMock()
    deferred_engine.collective_rpc = mock.AsyncMock(return_value=[])
    deferred_sampler._engine = deferred_engine
    deferred_sampler._is_running = True

    asyncio.run(deferred_sampler.bind_weight_sync())
    deferred_engine.collective_rpc.assert_awaited_once_with(
        "bind_raiden_sync",
        args=(0, 4, deferred_sampler.raiden_job_name),
        kwargs={"auto_h2d": False},
    )

    with self.assertRaisesRegex(TypeError, "auto_h2d must be a bool or None"):
      asyncio.run(deferred_sampler.bind_raiden_sync(auto_h2d="false"))

  def test_get_weight_sync_metadata_preserves_auto_h2d_and_rejects_mismatch(
      self,
  ):
    worker_meta_false = {
        "unit": {
            "job_name": "rollout",
            "job_replica_id": "0",
            "data_name": "",
            "data_replica_idx": 0,
        },
        "variables": (),
        "mesh_shape": (1,),
        "mesh_axes": ("fsdp",),
        "auto_h2d": False,
    }
    worker_meta_true = {
        **worker_meta_false,
        "unit": {**worker_meta_false["unit"], "job_replica_id": "1"},
        "auto_h2d": True,
    }

    self.mock_engine.collective_rpc.return_value = [
        worker_meta_false,
        {
            **worker_meta_false,
            "unit": {**worker_meta_false["unit"], "job_replica_id": "1"},
        },
    ]
    parsed = asyncio.run(self.sampler.get_weight_sync_metadata())
    self.assertLen(parsed, 2)
    for m in parsed:
      self.assertIs(m.auto_h2d, False)

    self.mock_engine.collective_rpc.return_value = [
        worker_meta_false,
        worker_meta_true,
    ]
    with self.assertRaisesRegex(RuntimeError, "inconsistent auto_h2d"):
      asyncio.run(self.sampler.get_weight_sync_metadata())


class RoundUuidTest(absltest.TestCase):
  """Covers the extra_config -> Raiden transfer generation extraction."""

  def test_extracts_positive_uuid(self):
    req = base_sampler_lib.WeightSyncRequest(
        policy_version=1, extra_config={"req_id": "r1", "uuid": 7}
    )
    self.assertEqual(raiden_weight_sync_delegate.round_uuid(req), 7)

  def test_absent_extra_config_raises(self):
    with self.assertRaisesRegex(ValueError, "missing a usable transfer uuid"):
      raiden_weight_sync_delegate.round_uuid(None)

  def test_absent_uuid_key_raises(self):
    req = base_sampler_lib.WeightSyncRequest(
        policy_version=1, extra_config={"req_id": "r1"}
    )
    with self.assertRaisesRegex(ValueError, "missing a usable transfer uuid"):
      raiden_weight_sync_delegate.round_uuid(req)

  def test_non_positive_uuid_raises(self):
    for sentinel in (0, -1):
      req = base_sampler_lib.WeightSyncRequest(
          policy_version=1, extra_config={"req_id": "r1", "uuid": sentinel}
      )
      with self.assertRaisesRegex(ValueError, "non-positive transfer uuid"):
        raiden_weight_sync_delegate.round_uuid(req)

  def test_malformed_uuid_raises(self):
    req = base_sampler_lib.WeightSyncRequest(
        policy_version=1, extra_config={"req_id": "r1", "uuid": "not-an-int"}
    )
    with self.assertRaisesRegex(ValueError, "missing a usable transfer uuid"):
      raiden_weight_sync_delegate.round_uuid(req)


class VllmSamplerLogStatsTest(absltest.TestCase):
  """Tests the periodic flush of vLLM engine stats while the sampler runs."""

  def setUp(self):
    super().setUp()
    interval_patcher = mock.patch("vllm.envs.VLLM_LOG_STATS_INTERVAL", 0.01)
    interval_patcher.start()
    self.addCleanup(interval_patcher.stop)
    self.mock_engine = mock.create_autospec(AsyncLLMEngine, instance=True)
    self.mock_engine.collective_rpc.return_value = [_FAKE_CPU_DEVICE_WIRE]
    self.mock_engine.vllm_config = SimpleNamespace(
        parallel_config=_parallel_config(1)
    )
    mock_engine_cls = mock.MagicMock()
    mock_engine_cls.from_engine_args.return_value = self.mock_engine
    engine_cls_patcher = mock.patch(
        "vllm.engine.async_llm_engine.AsyncLLMEngine",
        mock_engine_cls,
    )
    engine_cls_patcher.start()
    self.addCleanup(engine_cls_patcher.stop)
    self.sampler = vllm_sampler.VllmSampler(
        server_id="vllm-rollout-0", config=_config()
    )

  def test_start_flushes_stats_until_stop(self):
    """start() flushes engine stats periodically; stop() cancels it."""

    async def run_test():
      flushed = asyncio.Event()
      self.mock_engine.do_log_stats.side_effect = flushed.set

      await self.sampler.start()
      await asyncio.wait_for(flushed.wait(), timeout=5)
      log_stats_task = self.sampler._log_stats_task
      await self.sampler.stop()

      self.assertTrue(log_stats_task.cancelled())
      self.assertIsNone(self.sampler._log_stats_task)

    asyncio.run(run_test())

  def test_failed_flush_is_logged_and_flushing_continues(self):
    """A failing flush is logged and does not end the periodic flush."""

    async def run_test():
      recovered = asyncio.Event()
      num_flushes = 0

      def flaky_flush():
        nonlocal num_flushes
        num_flushes += 1
        if num_flushes == 1:
          raise RuntimeError("stats unavailable")
        recovered.set()

      self.mock_engine.do_log_stats.side_effect = flaky_flush

      with self.assertLogs(
          vllm_sampler.VllmSampler.__module__, level="ERROR"
      ) as logs:
        await self.sampler.start()
        await asyncio.wait_for(recovered.wait(), timeout=5)
      await self.sampler.stop()

      self.assertIsInstance(logs.records[0].exc_info[1], RuntimeError)

    asyncio.run(run_test())

  def test_stop_propagates_its_own_cancellation(self):
    """Cancelling stop() is not swallowed, and a retried stop() finishes."""

    async def run_test():
      await self.sampler.start()
      stop_task = asyncio.create_task(self.sampler.stop())
      # Lets stop() run until it waits for the flush task to finish.
      await asyncio.sleep(0)
      self.assertTrue(self.sampler._log_stats_task.cancelling())
      stop_task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await stop_task

      await self.sampler.stop()
      self.assertFalse(self.sampler._is_running)
      self.assertIsNone(self.sampler._log_stats_task)

    asyncio.run(run_test())

  def test_routed_experts_shape_all_paths_and_caching(self):
    # 1. return_routed_experts=False -> None without touching engine.
    dense_sampler = vllm_sampler.VllmSampler(
        server_id="dense",
        config=_config(return_routed_experts=False),
    )
    self.assertIsNone(dense_sampler.routed_experts_shape())

    # 2. Neither _engine nor engine_args initialized -> None.
    uninit_moe = vllm_sampler.VllmSampler(
        server_id="uninit_moe",
        config=_config(return_routed_experts=True),
    )
    self.assertIsNone(uninit_moe.routed_experts_shape())

    # 3. engine_args.create_model_config() path (plus non-positive -> None).
    non_pos_cfg = SimpleNamespace(
        get_total_num_hidden_layers=lambda: 32,
        get_num_experts_per_tok=lambda: 0,
    )
    uninit_moe.engine_args = SimpleNamespace(
        create_model_config=mock.Mock(return_value=non_pos_cfg)
    )
    self.assertIsNone(uninit_moe.routed_experts_shape())

    valid_cfg = SimpleNamespace(
        get_total_num_hidden_layers=mock.Mock(return_value=61),
        get_num_experts_per_tok=mock.Mock(return_value=8),
    )
    uninit_moe.engine_args = SimpleNamespace(
        create_model_config=mock.Mock(return_value=valid_cfg)
    )
    self.assertEqual(uninit_moe.routed_experts_shape(), (61, 8))
    # Cached on second call without re-invoking create_model_config().
    self.assertEqual(uninit_moe.routed_experts_shape(), (61, 8))
    uninit_moe.engine_args.create_model_config.assert_called_once()

    # 4. _engine.vllm_config.model_config path.
    engine_moe = vllm_sampler.VllmSampler(
        server_id="engine_moe",
        config=_config(return_routed_experts=True),
    )
    engine_moe._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                get_total_num_hidden_layers=lambda: 48,
                get_num_experts_per_tok=lambda: 6,
            )
        )
    )
    self.assertEqual(engine_moe.routed_experts_shape(), (48, 6))

  def test_vllm_prometheus_stats_reader_integrates_with_stat_logger_manager(
      self,
  ):
    from tunix.dist_rl.worker import otel_metrics  # pylint: disable=g-import-not-at-top
    from vllm.v1.metrics import loggers as vllm_loggers  # pylint: disable=g-import-not-at-top
    from vllm.v1.metrics import prometheus as vllm_prometheus  # pylint: disable=g-import-not-at-top
    from vllm.v1.metrics import stats as vllm_stats  # pylint: disable=g-import-not-at-top

    self.addCleanup(vllm_prometheus.unregister_vllm_metrics)
    vllm_prometheus.unregister_vllm_metrics()

    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            served_model_name="test-model",
            max_model_len=2048,
            is_diffusion=False,
        ),
        observability_config=SimpleNamespace(
            show_hidden_metrics=False,
            kv_cache_metrics=False,
            custom_histogram_buckets=None,
            enable_mfu_metrics=False,
        ),
        speculative_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        cache_config=SimpleNamespace(metrics_info=lambda: {"block_size": "16"}),
        watermark_config=None,
        lora_config=None,
        parallel_config=SimpleNamespace(
            data_parallel_size=2,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
        ),
    )

    reader = otel_metrics.VllmPrometheusStatsReader()
    # Before vLLM creates StatLoggerManager, Prometheus metrics are Absent.
    self.assertIsNone(reader())

    manager = vllm_loggers.StatLoggerManager(
        vllm_config=vllm_cfg,  # type: ignore[arg-type]
        engine_idxs=[0, 1],
        enable_default_loggers=False,
    )
    manager.log_engine_initialized()
    self.assertEqual(
        reader(),
        otel_metrics.VllmStatsSnapshot(
            requests_running=0,
            requests_waiting=0,
            kv_cache_usage_ratio=0.0,
            decode_tokens_total=0,
            preemptions_total=0,
        ),
    )

    iter0 = vllm_stats.IterationStats()
    iter0.num_generation_tokens = 1100
    iter0.num_preempted_reqs = 2
    manager.record(
        scheduler_stats=vllm_stats.SchedulerStats(
            num_running_reqs=5,
            num_waiting_reqs=3,
            num_skipped_waiting_reqs=1,
            kv_cache_usage=0.84,
        ),
        iteration_stats=iter0,
        engine_idx=0,
    )
    iter1 = vllm_stats.IterationStats()
    iter1.num_generation_tokens = 650
    iter1.num_preempted_reqs = 1
    manager.record(
        scheduler_stats=vllm_stats.SchedulerStats(
            num_running_reqs=3,
            num_waiting_reqs=3,
            num_skipped_waiting_reqs=0,
            kv_cache_usage=0.61,
        ),
        iteration_stats=iter1,
        engine_idx=1,
    )
    self.assertEqual(
        reader(),
        otel_metrics.VllmStatsSnapshot(
            requests_running=8,
            requests_waiting=7,
            kv_cache_usage_ratio=0.84,
            decode_tokens_total=1750,
            preemptions_total=3,
        ),
    )

    # Verify default `RolloutWorkerOtelMetrics` wiring (without passing
    # `vllm_stats_snapshot_fn`) emits all four vLLM OTel instruments end to end
    # from the live Prometheus registry populated by `StatLoggerManager`.
    from opentelemetry.sdk import metrics as sdk_metrics  # pylint: disable=g-import-not-at-top
    from opentelemetry.sdk.metrics import export as sdk_metrics_export  # pylint: disable=g-import-not-at-top
    from tunix.dist_rl.testing import otel_testing  # pylint: disable=g-import-not-at-top

    otel_reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[otel_reader])
    self.addCleanup(provider.shutdown)
    worker_otel = otel_metrics.RolloutWorkerOtelMetrics(
        worker_id="rollout-vllm",
        inflight_phase_counts_fn=lambda: {
            "sampling": 8,
            "env": 0,
            "paused": 0,
        },
        meter_provider=provider,
    )
    self.addCleanup(worker_otel.unregister_inflight)
    collected = otel_testing.collect_metrics(otel_reader)
    self.assertEqual(
        {
            attrs["state"]: val
            for val, _, attrs in collected["tunix.worker.vllm.requests"]
        },
        {"running": 8, "waiting": 7},
    )
    self.assertEqual(
        collected["tunix.worker.kv_cache_usage_ratio"],
        [(0.84, None, {"worker_id": "rollout-vllm"})],
    )
    self.assertEqual(
        collected["tunix.worker.decode_tokens.total"],
        [(1750, None, {"worker_id": "rollout-vllm"})],
    )
    self.assertEqual(
        collected["tunix.worker.vllm.preemptions.total"],
        [(3, None, {"worker_id": "rollout-vllm"})],
    )

    # Restarting StatLoggerManager unregisters and resets Prometheus counters to
    # 0, while VllmPrometheusStatsReader keeps both counters monotonic.
    restarted = vllm_loggers.StatLoggerManager(
        vllm_config=vllm_cfg,  # type: ignore[arg-type]
        engine_idxs=[0, 1],
        enable_default_loggers=False,
    )
    restarted.log_engine_initialized()
    iter_post = vllm_stats.IterationStats()
    iter_post.num_generation_tokens = 40
    iter_post.num_preempted_reqs = 1
    restarted.record(
        scheduler_stats=vllm_stats.SchedulerStats(
            num_running_reqs=1,
            num_waiting_reqs=0,
            num_skipped_waiting_reqs=0,
            kv_cache_usage=0.12,
        ),
        iteration_stats=iter_post,
        engine_idx=0,
    )
    self.assertEqual(
        reader(),
        otel_metrics.VllmStatsSnapshot(
            requests_running=1,
            requests_waiting=0,
            kv_cache_usage_ratio=0.12,
            decode_tokens_total=1790,
            preemptions_total=4,
        ),
    )

  def test_start_collects_and_deduplicates_tpu_accelerator_info(self):
    self.assertIsNone(self.sampler.accelerator_info())
    # Two workers returning overlapping 2-core TPU v7x chip coordinates.
    chip_0 = [
        {
            "platform": "tpu",
            "device_kind": "TPU7x",
            "slice_index": 0,
            "coords": [0, 0, 0],
            "core_on_chip": 0,
            "device_id": 0,
        },
        {
            "platform": "tpu",
            "device_kind": "TPU7x",
            "slice_index": 0,
            "coords": [0, 0, 0],
            "core_on_chip": 1,
            "device_id": 1,
        },
    ]
    chip_1 = [
        {
            "platform": "tpu",
            "device_kind": "TPU7x",
            "slice_index": 0,
            "coords": [1, 0, 0],
            "core_on_chip": 0,
            "device_id": 2,
        },
        {
            "platform": "tpu",
            "device_kind": "TPU7x",
            "slice_index": 0,
            "coords": [1, 0, 0],
            "core_on_chip": 1,
            "device_id": 3,
        },
    ]
    self.mock_engine.collective_rpc.return_value = [
        chip_0 + chip_1,
        chip_0 + chip_1,
    ]

    async def _run():
      await self.sampler.start()
      info = self.sampler.accelerator_info()
      await self.sampler.stop()
      return info

    info = asyncio.run(_run())
    self.assertEqual(
        info,
        datatypes.AcceleratorInfo(
            accelerator_kind="tpu",
            family="v7x",
            num_chips=2,
            num_devices=4,
            devices_per_chip=2,
            pool_id="worker:vllm-rollout-0",
        ),
    )


if __name__ == "__main__":
  absltest.main()
