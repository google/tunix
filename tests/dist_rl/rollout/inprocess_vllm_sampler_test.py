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

"""Tests for InprocessVllmSampler with Tunix VllmSampler and Raiden delegate."""

import asyncio
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.common import configs
from tunix.dist_rl.common import datatypes as dist_rl_datatypes
from tunix.dist_rl.rollout import inprocess_vllm_sampler
from tunix.dist_rl.rollout import sampler as base_sampler_lib
from tunix.dist_rl.weight_sync import basic_delegate
from tunix.dist_rl.weight_sync import basic_handler
from tunix.dist_rl.weight_sync import fs_synchronizer
from tunix.dist_rl.weight_sync import raiden_weight_sync_delegate
from tunix.dist_rl.weight_sync import weight_sync
from tunix.generate import base_sampler
from tunix.generate import mappings


class InprocessVllmSamplerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.mock_vllm_sampler = mock.MagicMock()
    self.mock_vllm_sampler.return_value = base_sampler.SamplerOutput(
        text=["completion 1"],
        logits=None,
        tokens=[np.array([10, 20, 30], dtype=np.int32)],
        padded_prompt_tokens=np.array([[1, 2]], dtype=np.int32),
        logprobs=None,
    )
    self.mock_vllm_sampler.mesh = "mock_mesh"
    self.mock_vllm_lib = mock.MagicMock()
    self.mock_vllm_lib.VllmSampler.return_value = self.mock_vllm_sampler

    self.patcher = mock.patch.object(
        inprocess_vllm_sampler,
        "_get_vllm_sampler_cls",
        return_value=self.mock_vllm_lib,
    )
    self.patcher.start()

    self.mock_tokenizer = mock.MagicMock()
    self.config = configs.RolloutConfig(
        weight_sync_mode=weight_sync.WeightSyncMode.IN_MEMORY,
        tensor_parallel_size=1,
        data_parallel_size=1,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        seed=7,
        max_tokens_to_generate=48,
        return_logprobs=True,
    )

    self.sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_slice_01",
        tokenizer=self.mock_tokenizer,
        config=self.config,
    )
    self.sampler.initialize()

  def tearDown(self):
    self.patcher.stop()
    super().tearDown()

  def test_implements_sampler_protocol(self):
    self.assertIsInstance(self.sampler, base_sampler_lib.Sampler)
    self.assertIs(self.sampler.supports_stop_strings, True)
    self.assertIs(self.sampler.supports_sampling_overrides, True)
    self.assertIs(self.sampler.routed_experts_excludes_last_token, True)

  @parameterized.named_parameters(
      dict(
          testcase_name="single_stop_and_eval_overrides",
          req_kwargs_list=[
              dict(stop=("</function>", "STOP"), temperature=0.0, top_p=0.8)
          ],
          expected_override_kwargs=dict(
              temperature=0.0,
              top_p=0.8,
              stop=["</function>", "STOP"],
              include_stop_str_in_output=True,
          ),
      ),
      dict(
          testcase_name="single_empty_stop_tuple",
          req_kwargs_list=[dict(stop=())],
          expected_override_kwargs=dict(temperature=0.7, top_p=0.9, stop=[]),
      ),
      dict(
          testcase_name="homogeneous_batch_overrides",
          req_kwargs_list=[
              dict(stop=("END",), temperature=0.3, top_p=0.75),
              dict(stop=("END",), temperature=0.3, top_p=0.75),
          ],
          expected_override_kwargs=dict(
              temperature=0.3,
              top_p=0.75,
              stop=["END"],
              include_stop_str_in_output=True,
          ),
      ),
      dict(
          testcase_name="override_matching_config_default_in_batch",
          req_kwargs_list=[
              dict(temperature=0.7, top_p=0.9),
              dict(),
          ],
          expected_override_kwargs=dict(temperature=0.7, top_p=0.9),
      ),
  )
  def test_per_request_sampling_overrides_forwarded(
      self, req_kwargs_list, expected_override_kwargs
  ):
    n = len(req_kwargs_list)
    self.mock_vllm_sampler.return_value = base_sampler.SamplerOutput(
        text=[f"c{i}" for i in range(n)],
        logits=None,
        tokens=[np.array([10, 20], dtype=np.int32) for _ in range(n)],
        padded_prompt_tokens=np.tile(
            np.array([1, 2], dtype=np.int32), (n, 1)
        ),
        logprobs=None,
    )
    reqs = [
        base_sampler_lib.SamplingRequest(
            request_id=f"req_{i}", prompt=f"p{i}", **kw
        )
        for i, kw in enumerate(req_kwargs_list)
    ]
    sample_arg = reqs[0] if n == 1 else reqs
    asyncio.run(self.sampler.sample(sample_arg))
    call_kwargs = self.mock_vllm_sampler.call_args.kwargs
    override_keys = (
        "temperature",
        "top_p",
        "stop",
        "include_stop_str_in_output",
    )
    self.assertEqual(
        {k: call_kwargs[k] for k in override_keys if k in call_kwargs},
        expected_override_kwargs,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="temperature_collision_single",
          sampling_kwargs={"temperature": 0.5},
          req_kwargs_list=[dict(temperature=0.0)],
          regex="cannot apply per-request temperature override",
      ),
      dict(
          testcase_name="temperature_collision_in_batch",
          sampling_kwargs={"temperature": 0.5},
          req_kwargs_list=[dict(), dict(temperature=0.7)],
          regex="cannot apply per-request temperature override",
      ),
      dict(
          testcase_name="top_p_collision_single",
          sampling_kwargs={"top_p": 0.8},
          req_kwargs_list=[dict(top_p=0.95)],
          regex="cannot apply per-request top_p override",
      ),
      dict(
          testcase_name="top_p_collision_in_batch",
          sampling_kwargs={"top_p": 0.8},
          req_kwargs_list=[dict(), dict(top_p=0.9)],
          regex="cannot apply per-request top_p override",
      ),
  )
  def test_sampling_kwargs_collision_fails_fast(
      self, sampling_kwargs, req_kwargs_list, regex
  ):
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_sampling_kwargs_collision",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.IN_MEMORY,
            tensor_parallel_size=1,
            data_parallel_size=1,
            temperature=0.7,
            top_p=0.9,
            rollout_vllm_sampling_kwargs=sampling_kwargs,
        ),
    )
    sampler.initialize()
    self.mock_vllm_sampler.reset_mock()
    reqs = [
        base_sampler_lib.SamplingRequest(
            request_id=f"req_{i}", prompt=f"p{i}", **kw
        )
        for i, kw in enumerate(req_kwargs_list)
    ]
    sample_arg = reqs[0] if len(reqs) == 1 else reqs
    with self.assertRaisesRegex(ValueError, regex):
      asyncio.run(sampler.sample(sample_arg))
    self.mock_vllm_sampler.assert_not_called()

  def test_sampling_kwargs_without_per_request_override_succeeds(self):
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_sampling_kwargs_ok",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.IN_MEMORY,
            tensor_parallel_size=1,
            data_parallel_size=1,
            temperature=0.7,
            top_p=0.9,
            rollout_vllm_sampling_kwargs={
                "temperature": 0.5,
                "top_p": 0.8,
                "include_stop_str_in_output": False,
            },
        ),
    )
    sampler.initialize()
    self.mock_vllm_sampler.reset_mock()
    req = base_sampler_lib.SamplingRequest(
        request_id="req_stop_only", prompt="p0", stop=("</function>",)
    )
    asyncio.run(sampler.sample(req))
    call_kwargs = self.mock_vllm_sampler.call_args.kwargs
    self.assertEqual(call_kwargs["stop"], ["</function>"])
    self.assertIs(call_kwargs["include_stop_str_in_output"], True)

  @parameterized.named_parameters(
      dict(
          testcase_name="mixed_temperatures",
          config_top_p=0.9,
          req_kwargs_list=[dict(temperature=0.2), dict(temperature=0.8)],
          regex="cannot mix distinct temperature values",
      ),
      dict(
          testcase_name="temperature_override_vs_config_default",
          config_top_p=0.9,
          req_kwargs_list=[dict(temperature=0.0), dict()],
          regex="cannot mix distinct temperature values",
      ),
      dict(
          testcase_name="mixed_top_p",
          config_top_p=0.9,
          req_kwargs_list=[dict(top_p=0.5), dict(top_p=0.8)],
          regex="cannot mix distinct top_p values",
      ),
      dict(
          testcase_name="top_p_override_vs_config_default",
          config_top_p=0.9,
          req_kwargs_list=[dict(top_p=0.5), dict()],
          regex="cannot mix distinct top_p values",
      ),
      dict(
          testcase_name="top_p_override_vs_none_config_default",
          config_top_p=None,
          req_kwargs_list=[dict(top_p=0.5), dict()],
          regex="cannot mix distinct top_p values",
      ),
      dict(
          testcase_name="mixed_stop_strings",
          config_top_p=0.9,
          req_kwargs_list=[dict(stop=("A",)), dict(stop=("B",))],
          regex="cannot mix distinct stop values",
      ),
      dict(
          testcase_name="stop_override_vs_none",
          config_top_p=0.9,
          req_kwargs_list=[dict(stop=("A",)), dict()],
          regex="cannot mix distinct stop values",
      ),
      dict(
          testcase_name="empty_stop_vs_none",
          config_top_p=0.9,
          req_kwargs_list=[dict(stop=()), dict()],
          regex="cannot mix distinct stop values",
      ),
  )
  def test_conflicting_batch_overrides_fail_fast(
      self, config_top_p, req_kwargs_list, regex
  ):
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_conflict",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.IN_MEMORY,
            tensor_parallel_size=1,
            data_parallel_size=1,
            temperature=0.7,
            top_p=config_top_p,
        ),
    )
    sampler.initialize()
    self.mock_vllm_sampler.reset_mock()
    reqs = [
        base_sampler_lib.SamplingRequest(
            request_id=f"req_{i}", prompt=f"p{i}", **kw
        )
        for i, kw in enumerate(req_kwargs_list)
    ]
    with self.assertRaisesRegex(ValueError, regex):
      asyncio.run(sampler.sample(reqs))
    self.mock_vllm_sampler.assert_not_called()

  def test_missing_tokenizer_raises(self):
    with self.assertRaises(TypeError):
      inprocess_vllm_sampler.InprocessVllmSampler(  # pyrefly: ignore[missing-argument]
          server_id="vllm_slice_01",
          config=self.config,
      )

  def test_real_raiden_delegate_instantiation(self):
    raiden_config = configs.RolloutConfig(
        weight_sync_mode=weight_sync.WeightSyncMode.RAIDEN,
        tensor_parallel_size=1,
        data_parallel_size=1,
    )
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_raiden_slice",
        tokenizer=self.mock_tokenizer,
        config=raiden_config,
    )
    self.assertTrue(sampler.enable_raiden)
    self.assertIsNotNone(sampler.raiden_sync_delegate)
    self.assertEqual(
        sampler.raiden_sync_delegate._synchronizers[0].job_name,
        "vllm_raiden_slice",
    )
    self.assertFalse(sampler.raiden_sync_delegate.is_bounded())

  def test_fs_mode_requires_injected_delegate(self):
    for extra_kwargs in ({}, {"raiden_sync_delegate": None}):
      with self.subTest(extra_kwargs=extra_kwargs):
        with self.assertRaisesRegex(ValueError, "requires an injected"):
          inprocess_vllm_sampler.InprocessVllmSampler(
              server_id="vllm_fs_slice",
              tokenizer=self.mock_tokenizer,
              config=configs.RolloutConfig(
                  weight_sync_mode=weight_sync.WeightSyncMode.FS
              ),
              **extra_kwargs,
          )

  def test_explicit_none_delegate_matches_default(self):
    raiden_sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_raiden_none",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.RAIDEN,
            tensor_parallel_size=1,
            data_parallel_size=1,
        ),
        raiden_sync_delegate=None,
    )
    self.assertTrue(raiden_sampler.enable_raiden)
    self.assertIsNotNone(raiden_sampler.raiden_sync_delegate)

    none_sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_none_none",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.NONE
        ),
        raiden_sync_delegate=None,
    )
    self.assertFalse(none_sampler.enable_raiden)
    self.assertIsNone(none_sampler.raiden_sync_delegate)

  def test_real_basic_delegate_instantiation(self):
    basic_config = configs.RolloutConfig(
        weight_sync_mode=weight_sync.WeightSyncMode.BASIC,
        tensor_parallel_size=1,
        data_parallel_size=1,
    )
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_basic_slice",
        tokenizer=self.mock_tokenizer,
        config=basic_config,
    )
    self.assertFalse(sampler.enable_raiden)
    self.assertIsNotNone(sampler._sync_delegate)
    self.assertEqual(sampler._sync_delegate._server_id, "vllm_basic_slice")
    self.assertFalse(sampler._sync_delegate.is_bounded())
  def test_weight_sync_mode_read_from_rollout_config(self):
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="rollout_cfg",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(weight_sync_mode="none"),
    )
    self.assertEqual(
        sampler.config.weight_sync_mode, weight_sync.WeightSyncMode.NONE
    )
    self.assertFalse(sampler.enable_raiden)
    self.assertIsNone(sampler.raiden_sync_delegate)

  def test_basic_partial_rollout_and_stop_closes_delegate_before_vllm_stop(
      self,
  ):
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_basic_partial",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.BASIC,
            partial_rollout=True,
        ),
    )
    delegate = sampler._sync_delegate
    self.assertIsInstance(delegate, basic_delegate.BasicDestinationDelegate)
    assert isinstance(delegate, basic_delegate.BasicDestinationDelegate)
    self.assertIs(delegate.partial_rollout, True)

    call_order: list[str] = []
    orig_close = delegate.close
    sampler.vllm_sampler = self.mock_vllm_sampler
    self.mock_vllm_sampler.stop.side_effect = (
        lambda *args, **kwargs: call_order.append("vllm_stop")
    )
    with mock.patch.object(
        delegate,
        "close",
        side_effect=lambda: (call_order.append("delegate_close"), orig_close())[
            1
        ],
    ):
      self.assertTrue(asyncio.run(sampler.stop()))
    self.assertEqual(call_order, ["delegate_close", "vllm_stop"])
    self.assertTrue(delegate._closed)

    invalid_cfg = configs.RolloutConfig()
    invalid_cfg.weight_sync_mode = "invalid"  # type: ignore[assignment]
    with self.assertRaises(ValueError):
      inprocess_vllm_sampler.InprocessVllmSampler(
          server_id="bad_mode",
          tokenizer=self.mock_tokenizer,
          config=invalid_cfg,
      )

  def test_initialize_builds_vllm_config_from_rollout_config(self):
    mesh = mock.MagicMock()
    config = configs.RolloutConfig(
        weight_sync_mode="none",
        tensor_parallel_size=2,
        data_parallel_size=4,
        return_logprobs=True,
        num_logprobs=4,
        return_routed_experts=True,
        eos_tokens=[7],
        partial_rollout=True,
        seed=11,
        rollout_vllm_model_version="/models/qwen",
        rollout_vllm_hbm_utilization=0.6,
        rollout_vllm_init_with_random_weights=False,
        rollout_vllm_max_num_seqs=32,
        rollout_vllm_kwargs={"max_model_len": 2048, "dtype": "bfloat16"},
        rollout_vllm_sampling_kwargs={"skip_special_tokens": False},
    )
    self.mock_vllm_lib.VllmConfig.reset_mock()
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="engine_cfg",
        tokenizer=self.mock_tokenizer,
        config=config,
        mesh=mesh,
    )
    sampler.initialize()

    vllm_config_kwargs = self.mock_vllm_lib.VllmConfig.call_args.kwargs
    # Concurrent sample() threads need the single-engine-loop driver.
    self.assertTrue(vllm_config_kwargs["server_mode"])
    self.assertIs(vllm_config_kwargs["mesh"], mesh)
    self.assertEqual(vllm_config_kwargs["tensor_parallel_size"], 2)
    self.assertEqual(vllm_config_kwargs["data_parallel_size"], 4)
    self.assertTrue(vllm_config_kwargs["return_logprobs"])
    self.assertEqual(vllm_config_kwargs["num_logprobs"], 4)
    self.assertTrue(vllm_config_kwargs["return_routed_experts"])
    self.assertEqual(vllm_config_kwargs["eos_tokens"], [7])
    self.assertTrue(vllm_config_kwargs["partial_rollout"])
    self.assertEqual(vllm_config_kwargs["hbm_utilization"], 0.6)
    self.assertFalse(vllm_config_kwargs["init_with_random_weights"])
    self.assertEqual(
        vllm_config_kwargs["sampling_kwargs"], {"skip_special_tokens": False}
    )
    self.assertEqual(
        vllm_config_kwargs["mapping_config"], mappings.MappingConfig()
    )
    engine_kwargs = vllm_config_kwargs["engine_kwargs"]
    self.assertEqual(engine_kwargs["model"], "/models/qwen")
    self.assertEqual(engine_kwargs["max_num_seqs"], 32)
    self.assertEqual(engine_kwargs["max_model_len"], 2048)
    self.assertEqual(engine_kwargs["dtype"], "bfloat16")
    self.assertEqual(engine_kwargs["max_logprobs"], 4)
    self.assertEqual(engine_kwargs["seed"], 11)
    self.mock_vllm_lib.VllmSampler.assert_called_with(
        tokenizer=sampler.tokenizer,
        config=self.mock_vllm_lib.VllmConfig.return_value,
    )

  def test_initialize_passes_the_configured_mapping_config(self):
    mapping_config = mappings.MappingConfig()
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="mapping_cfg",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(
            tensor_parallel_size=1,
            data_parallel_size=1,
            rollout_mapping_config=mapping_config,
        ),
    )
    sampler.initialize()
    self.assertIs(
        self.mock_vllm_lib.VllmConfig.call_args.kwargs["mapping_config"],
        mapping_config,
    )

  def test_initialize_takes_engine_defaults_from_rollout_config(self):
    with mock.patch.dict("os.environ", {"TPU_MULTIHOST_BACKEND": "ray"}):
      sampler = inprocess_vllm_sampler.InprocessVllmSampler(
          server_id="engine_defaults",
          tokenizer=self.mock_tokenizer,
          config=configs.RolloutConfig(
              kv_cache_size=4096,
              tensor_parallel_size=1,
              data_parallel_size=1,
              rollout_vllm_additional_config={
                  "maxtext_config": {
                      "weight_dtype": "bfloat16",
                      "allow_split": True,
                  }
              },
              rollout_vllm_kwargs={
                  "additional_config": {
                      "sharding": {"ep": 4},
                      "maxtext_config": {"allow_split": False},
                  }
              },
          ),
      )
      sampler.initialize()

    vllm_config_kwargs = self.mock_vllm_lib.VllmConfig.call_args.kwargs
    self.assertEqual(vllm_config_kwargs["tpu_backend_type"], "jax")
    self.assertEqual(vllm_config_kwargs["hbm_utilization"], 0.5)
    self.assertEqual(
        vllm_config_kwargs["additional_config"],
        {
            "sharding": {"ep": 4},
            "maxtext_config": {
                "weight_dtype": "bfloat16",
                "allow_split": False,
            },
        },
    )
    engine_kwargs = vllm_config_kwargs["engine_kwargs"]
    self.assertEqual(engine_kwargs["max_model_len"], 4096)
    self.assertEqual(engine_kwargs["distributed_executor_backend"], "ray")
    self.assertTrue(engine_kwargs["trust_remote_code"])

  def test_initialize_validates_parallelism_and_lora(self):
    with self.assertRaisesRegex(ValueError, "tensor_parallel_size"):
      inprocess_vllm_sampler.InprocessVllmSampler(
          server_id="bad_tp",
          tokenizer=self.mock_tokenizer,
          config=configs.RolloutConfig(),
      ).initialize()

    with self.assertRaisesRegex(
        ValueError, "LoRA is not supported with rollout data parallelism"
    ):
      inprocess_vllm_sampler.InprocessVllmSampler(
          server_id="bad_lora_dp",
          tokenizer=self.mock_tokenizer,
          config=configs.RolloutConfig(
              tensor_parallel_size=1,
              data_parallel_size=2,
              rollout_vllm_lora_config={"max_lora_rank": 8},
          ),
      ).initialize()

  def test_initialize_warns_when_server_mode_is_false(self):
    self.mock_vllm_lib.VllmConfig.reset_mock()
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="warn_slice",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(
            tensor_parallel_size=1,
            data_parallel_size=1,
            rollout_vllm_server_mode=False,
        ),
    )
    with self.assertLogs(level="WARNING") as cm:
      sampler.initialize()
    self.assertTrue(
        any("rollout_vllm_server_mode=False" in msg for msg in cm.output)
    )
    self.assertTrue(
        self.mock_vllm_lib.VllmConfig.call_args.kwargs["server_mode"]
    )

    self.mock_vllm_lib.VllmConfig.reset_mock()
    inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="extra_kwargs_slice",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(
            tensor_parallel_size=1,
            data_parallel_size=1,
            rollout_vllm_kwargs={
                "server_mode": False,
                "gpu_memory_utilization": 0.85,
            },
        ),
    ).initialize()
    vllm_cfg_kwargs = self.mock_vllm_lib.VllmConfig.call_args.kwargs
    self.assertNotIn("server_mode", vllm_cfg_kwargs["engine_kwargs"])
    self.assertEqual(vllm_cfg_kwargs["hbm_utilization"], 0.85)

  def test_sample_renders_chat_message_prompts_with_chat_template(self):
    self.mock_tokenizer.apply_chat_template.return_value = "<templated>"
    messages = [{"role": "user", "content": "hi"}]
    req = base_sampler_lib.SamplingRequest(
        prompt=messages,
        max_tokens=9,
    )
    asyncio.run(self.sampler.sample(req))

    self.mock_tokenizer.apply_chat_template.assert_called_once_with(
        messages, add_generation_prompt=True, tokenize=False
    )
    self.assertEqual(
        self.mock_vllm_sampler.call_args.kwargs["input_strings"],
        ["<templated>"],
    )

  def test_lifecycle_methods(self):
    self.assertTrue(asyncio.run(self.sampler.start()))
    self.assertTrue(asyncio.run(self.sampler.pause()))
    self.assertTrue(asyncio.run(self.sampler.resume()))
    self.assertEqual(asyncio.run(self.sampler.get_mesh()), "mock_mesh")
    self.assertTrue(asyncio.run(self.sampler.stop()))
    self.mock_vllm_sampler.stop.assert_called_once()

  def test_single_sampling_request(self):
    req = base_sampler_lib.SamplingRequest(
        request_id="vllm_req_01",
        prompt="hello vllm",
        max_tokens=16,
    )
    response = asyncio.run(self.sampler.sample(req))
    self.assertIsInstance(response, base_sampler_lib.SamplingResponse)
    self.assertEqual(response.request_id, "vllm_req_01")
    self.assertEqual(response.text, "completion 1")
    np.testing.assert_array_equal(response.prompt_token_ids, [1, 2])
    np.testing.assert_array_equal(response.token_ids, [10, 20, 30])
    self.mock_vllm_sampler.assert_called_once()
    call_kwargs = self.mock_vllm_sampler.call_args.kwargs
    self.assertEqual(call_kwargs["max_generation_steps"], 16)
    self.assertEqual(call_kwargs["temperature"], 0.7)
    self.assertEqual(call_kwargs["top_p"], 0.9)
    self.assertEqual(call_kwargs["top_k"], 50)
    self.assertNotIn("seed", call_kwargs)
    self.assertTrue(call_kwargs["return_logprobs"])
    self.assertEqual(call_kwargs["input_strings"], ["hello vllm"])

  def test_batch_sampling_requests(self):
    self.mock_vllm_sampler.return_value = base_sampler.SamplerOutput(
        text=["completion 1", "completion 2"],
        logits=None,
        tokens=[
            np.array([10, 20], dtype=np.int32),
            np.array([40, 50], dtype=np.int32),
        ],
        padded_prompt_tokens=np.array([[1, 2], [3, 4]], dtype=np.int32),
        logprobs=None,
    )
    reqs = [
        base_sampler_lib.SamplingRequest(
            request_id="req_1",
            prompt="prompt 1",
            max_tokens=12,
        ),
        base_sampler_lib.SamplingRequest(
            request_id="req_2",
            prompt="prompt 2",
        ),
    ]
    responses = asyncio.run(self.sampler.sample(reqs))
    self.assertIsInstance(responses, list)
    self.assertLen(responses, 2)
    self.assertEqual(responses[0].text, "completion 1")
    self.assertEqual(responses[1].text, "completion 2")
    np.testing.assert_array_equal(responses[0].prompt_token_ids, [1, 2])
    np.testing.assert_array_equal(responses[1].prompt_token_ids, [3, 4])
    call_kwargs = self.mock_vllm_sampler.call_args.kwargs
    self.assertEqual(call_kwargs["max_generation_steps"], 48)
    self.assertEqual(call_kwargs["temperature"], 0.7)
    self.assertEqual(call_kwargs["top_p"], 0.9)
    self.assertEqual(call_kwargs["top_k"], 50)
    self.assertNotIn("seed", call_kwargs)
    self.assertTrue(call_kwargs["return_logprobs"])
    self.assertEqual(call_kwargs["input_strings"], ["prompt 1", "prompt 2"])

  def test_unset_top_k_disables_top_k(self):
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_unset_top_k",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.IN_MEMORY,
            tensor_parallel_size=1,
            data_parallel_size=1,
        ),
    )
    sampler.initialize()
    asyncio.run(
        sampler.sample(
            base_sampler_lib.SamplingRequest(request_id="r", prompt="p")
        )
    )
    self.assertEqual(self.mock_vllm_sampler.call_args.kwargs["top_k"], -1)

  def test_empty_batch_returns_empty_list(self):
    self.assertEqual(asyncio.run(self.sampler.sample([])), [])
    self.mock_vllm_sampler.assert_not_called()

  def test_topk_logprobs_reach_each_response_in_order(self):
    self.mock_vllm_sampler.return_value = base_sampler.SamplerOutput(
        text=["completion 1", "completion 2"],
        logits=None,
        tokens=[np.array([10, 20], dtype=np.int32)] * 2,
        padded_prompt_tokens=np.array([[1, 2], [3, 4]], dtype=np.int32),
        logprobs=None,
        topk_token_ids=[np.full((2, 3), i, np.int32) for i in range(2)],
        topk_logprobs=[np.full((2, 3), -i, np.float32) for i in range(2)],
    )
    responses = asyncio.run(
        self.sampler.sample([
            base_sampler_lib.SamplingRequest(request_id="req_1", prompt="p1"),
            base_sampler_lib.SamplingRequest(request_id="req_2", prompt="p2"),
        ])
    )
    for i, response in enumerate(responses):
      np.testing.assert_array_equal(response.topk_token_ids, np.full((2, 3), i))
      np.testing.assert_array_equal(response.topk_logprobs, np.full((2, 3), -i))

  def test_weight_sync_without_raiden_delegate(self):
    mock_weights = {"layer1": "weights"}
    req = base_sampler_lib.WeightSyncRequest(weights=mock_weights)
    res = asyncio.run(self.sampler.weight_sync(sync_request=req))
    self.assertIsNone(res)
    self.mock_vllm_sampler.update_params.assert_called_once_with(
        mock_weights, filter_types=None
    )

    # Missing weights in sync_request should raise ValueError
    empty_req = base_sampler_lib.WeightSyncRequest()
    with self.assertRaises(ValueError):
      asyncio.run(self.sampler.weight_sync(sync_request=empty_req))

    self.assertIsNone(asyncio.run(self.sampler.bind_weight_sync()))
    self.assertTrue(
        asyncio.run(
            self.sampler.pre_weight_sync(base_sampler_lib.WeightSyncRequest())
        )
    )
    self.assertTrue(
        asyncio.run(
            self.sampler.post_weight_sync(base_sampler_lib.WeightSyncRequest())
        )
    )
    with self.assertRaises(NotImplementedError):
      asyncio.run(self.sampler.get_weight_sync_metadata())

  def test_weight_sync_with_raiden_delegate(self):
    mock_delegate = mock.MagicMock(
        spec=raiden_weight_sync_delegate.RaidenWeightSyncDelegate
    )
    mock_delegate.serving_corrupted = False
    mock_delegate.has_uncommitted_mutation = False
    mock_delegate.is_bounded.return_value = False
    mock_delegate.bind_weight_sync = mock.AsyncMock(return_value=True)
    mock_delegate.get_weight_sync_metadata = mock.AsyncMock(
        return_value=[{"unit": "rollout"}]
    )
    mock_delegate.pre_weight_sync = mock.AsyncMock(return_value=True)
    mock_delegate.weight_sync = mock.AsyncMock(return_value=5)
    mock_delegate.post_weight_sync = mock.AsyncMock(return_value=True)
    mock_delegate.abort_weight_sync = mock.AsyncMock(return_value=True)

    fake_transformer_state = {"param": "tensor"}
    self.mock_vllm_sampler.transformer_state = fake_transformer_state

    raiden_config = configs.RolloutConfig(
        weight_sync_mode=weight_sync.WeightSyncMode.RAIDEN,
        tensor_parallel_size=1,
        data_parallel_size=1,
    )

    raiden_sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_raiden_slice",
        tokenizer=self.mock_tokenizer,
        config=raiden_config,
        raiden_sync_delegate=mock_delegate,
    )
    raiden_sampler.initialize()

    sync_req = base_sampler_lib.WeightSyncRequest(policy_version=5)

    # 1. bind_weight_sync
    asyncio.run(raiden_sampler.bind_weight_sync(sync_req))
    mock_delegate.bind_weight_sync.assert_awaited_once_with(
        sync_request=sync_req,
        state=fake_transformer_state,
        sampler=raiden_sampler,
    )
    mock_delegate.is_bounded.return_value = True

    # 2. get_weight_sync_metadata
    metadata = asyncio.run(raiden_sampler.get_weight_sync_metadata())
    self.assertEqual(metadata, [{"unit": "rollout"}])

    # 3. pre_weight_sync
    self.assertTrue(asyncio.run(raiden_sampler.pre_weight_sync(sync_req)))
    mock_delegate.pre_weight_sync.assert_awaited_once_with(
        sync_request=sync_req
    )

    # 4. weight_sync
    version = asyncio.run(raiden_sampler.weight_sync(sync_req))
    self.assertEqual(version, 5)
    mock_delegate.weight_sync.assert_awaited_once_with(sync_request=sync_req)

    # 5. post_weight_sync
    self.assertTrue(asyncio.run(raiden_sampler.post_weight_sync(sync_req)))
    mock_delegate.post_weight_sync.assert_awaited_once_with(
        sync_request=sync_req
    )

  def test_raiden_bind_is_idempotent_when_already_bound(self):
    mock_delegate = mock.MagicMock(
        spec=raiden_weight_sync_delegate.RaidenWeightSyncDelegate
    )
    mock_delegate.is_bounded.return_value = True
    mock_delegate.bind_weight_sync = mock.AsyncMock(return_value=True)
    self.mock_vllm_sampler.transformer_state = {"param": "tensor"}

    raiden_config = configs.RolloutConfig(
        weight_sync_mode=weight_sync.WeightSyncMode.RAIDEN,
        tensor_parallel_size=1,
        data_parallel_size=1,
    )

    raiden_sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_raiden_slice",
        tokenizer=self.mock_tokenizer,
        config=raiden_config,
        raiden_sync_delegate=mock_delegate,
    )
    raiden_sampler.initialize()

    self.assertTrue(asyncio.run(raiden_sampler.bind_weight_sync()))
    mock_delegate.bind_weight_sync.assert_not_awaited()

  def test_raiden_bind_without_transformer_state_raises(self):
    mock_delegate = mock.MagicMock(
        spec=raiden_weight_sync_delegate.RaidenWeightSyncDelegate
    )
    mock_delegate.serving_corrupted = False
    mock_delegate.has_uncommitted_mutation = False
    mock_delegate.is_bounded.return_value = False
    if hasattr(self.mock_vllm_sampler, "transformer_state"):
      del self.mock_vllm_sampler.transformer_state

    raiden_config = configs.RolloutConfig(
        weight_sync_mode=weight_sync.WeightSyncMode.RAIDEN,
        tensor_parallel_size=1,
        data_parallel_size=1,
    )

    raiden_sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_raiden_slice",
        tokenizer=self.mock_tokenizer,
        config=raiden_config,
        raiden_sync_delegate=mock_delegate,
    )
    raiden_sampler.initialize()

    with self.assertRaisesRegex(AttributeError, "transformer_state"):
      asyncio.run(raiden_sampler.bind_weight_sync())

  def test_exposes_weights_and_cache_hooks_from_vllm_sampler(self):
    fake_state = {"w": 1}
    fake_runner = types.SimpleNamespace(state=fake_state, state_leaves=None)
    self.mock_vllm_sampler.transformer_state = fake_state
    self.mock_vllm_sampler.model_runner = fake_runner
    self.assertIs(self.sampler.transformer_state, fake_state)
    self.assertIs(self.sampler.model_runner, fake_runner)

    self.sampler.update_params({"w": 2})
    self.mock_vllm_sampler.update_params.assert_called_once_with(
        {"w": 2}, filter_types=None
    )
    self.mock_vllm_sampler.update_params.reset_mock()
    self.sampler.update_params({"w": 3}, filter_types=(int,))
    self.mock_vllm_sampler.update_params.assert_called_once_with(
        {"w": 3}, filter_types=(int,)
    )

    self.sampler.delete_cache()
    self.mock_vllm_sampler.delete_cache.assert_called_once_with()

    self.sampler.reset_prefix_cache()
    self.mock_vllm_sampler.reset_prefix_cache.assert_called_once_with()

    self.sampler.reinitialize_cache()
    self.mock_vllm_sampler.reinitialize_cache.assert_called_once_with()

    self.sampler.refresh_state_leaves()
    self.mock_vllm_sampler.refresh_state_leaves.assert_called_once_with()

    self.assertIsInstance(
        self.sampler, basic_delegate.HfWeightUpdatableSampler
    )
    manifest_sentinel = {"rules": []}
    self.mock_vllm_sampler.from_hf_manifest.return_value = manifest_sentinel
    self.assertIs(self.sampler.from_hf_manifest(), manifest_sentinel)
    self.mock_vllm_sampler.from_hf_manifest.assert_called_once_with()

    self.mock_vllm_sampler.expected_hf_shapes.return_value = {
        "model.norm.weight": jax.ShapeDtypeStruct((4,), jnp.float32),
        "model.embed.weight": jax.ShapeDtypeStruct((8, 4), jnp.bfloat16),
    }
    expected_meta = (
        weight_sync.TensorMetadata(
            name="model.embed.weight",
            shape=(8, 4),
            mesh_shape=(1, 1),
            layout=(1, 0),
            item_size=2,
        ),
        weight_sync.TensorMetadata(
            name="model.norm.weight",
            shape=(4,),
            mesh_shape=(1,),
            layout=(0,),
            item_size=4,
        ),
    )
    self.assertEqual(self.sampler.expected_hf_variables(), expected_meta)
    self.mock_vllm_sampler.expected_hf_shapes.assert_called_once_with()

    hf_weights = {"model.norm.weight": np.ones((4,), dtype=np.float32)}
    self.sampler.update_params_from_hf(dict(hf_weights))
    self.mock_vllm_sampler.update_params_from_hf.assert_called_once_with(
        hf_weights, preserve_active_kv_cache=None
    )
    self.mock_vllm_sampler.update_params_from_hf.reset_mock()
    self.sampler.update_params_from_hf(
        types.MappingProxyType(hf_weights), preserve_active_kv_cache=True
    )
    self.mock_vllm_sampler.update_params_from_hf.assert_called_once_with(
        hf_weights, preserve_active_kv_cache=True
    )

  def test_update_params_from_hf_unpacks_raw_tensor_payloads_and_passes_arrays(
      self,
  ):
    local_cpus = jax.local_devices(backend="cpu")
    cpu_device = local_cpus[0] if local_cpus else jax.devices("cpu")[0]
    np_passthru = np.array([1.0, 2.0], dtype=np.float32)
    jax_passthru = jax.device_put(
        jnp.array([3.0], dtype=jnp.float32), cpu_device
    )

    payloads = {
        "bf16": basic_handler.RawTensorPayload(
            buffer=np.array([0x3F80], dtype=np.uint16),
            shape=(1,),
            dtype="bf16",
        ),
        "bfloat16": basic_handler.RawTensorPayload(
            buffer=np.array([0x4000], dtype=np.uint16),
            shape=(1,),
            dtype="bfloat16",
        ),
        "u16": basic_handler.RawTensorPayload(
            buffer=np.array([0x3F80], dtype=np.uint16),
            shape=(1,),
            dtype="uint16",
        ),
        "f32": basic_handler.RawTensorPayload(
            buffer=np.array([5.5], dtype=np.float32),
            shape=(1,),
            dtype="f32",
        ),
        "np_raw": np_passthru,
        "jax_raw": jax_passthru,
    }
    self.sampler.update_params_from_hf(payloads, preserve_active_kv_cache=False)
    self.assertEmpty(payloads)

    self.mock_vllm_sampler.update_params_from_hf.assert_called_once()
    call_args = self.mock_vllm_sampler.update_params_from_hf.call_args
    self.assertFalse(call_args.kwargs["preserve_active_kv_cache"])
    forwarded = call_args.args[0]

    self.assertEqual(forwarded["bf16"].dtype, jnp.bfloat16)
    self.assertEqual(forwarded["bf16"].devices(), {cpu_device})
    self.assertEqual(float(forwarded["bf16"][0]), 1.0)

    self.assertEqual(forwarded["bfloat16"].dtype, jnp.bfloat16)
    self.assertEqual(forwarded["bfloat16"].devices(), {cpu_device})
    self.assertEqual(float(forwarded["bfloat16"][0]), 2.0)

    self.assertEqual(forwarded["u16"].dtype, jnp.uint16)
    self.assertEqual(forwarded["u16"].devices(), {cpu_device})
    self.assertEqual(int(forwarded["u16"][0]), 0x3F80)

    self.assertEqual(forwarded["f32"].dtype, jnp.float32)
    self.assertEqual(forwarded["f32"].devices(), {cpu_device})
    self.assertEqual(float(forwarded["f32"][0]), 5.5)

    self.assertIs(forwarded["np_raw"], np_passthru)
    self.assertIs(forwarded["jax_raw"], jax_passthru)

  def test_basic_bind_does_not_access_transformer_state(self):
    mock_delegate = mock.MagicMock(
        spec=basic_delegate.BasicDestinationDelegate
    )
    mock_delegate.is_bounded.return_value = False
    mock_delegate.bind_weight_sync = mock.AsyncMock(return_value=True)
    if hasattr(self.mock_vllm_sampler, "transformer_state"):
      del self.mock_vllm_sampler.transformer_state

    basic_config = configs.RolloutConfig(
        weight_sync_mode=weight_sync.WeightSyncMode.BASIC,
        tensor_parallel_size=1,
        data_parallel_size=1,
    )
    with mock.patch.object(
        basic_delegate,
        "BasicDestinationDelegate",
        return_value=mock_delegate,
    ):
      basic_sampler = inprocess_vllm_sampler.InprocessVllmSampler(
          server_id="vllm_basic_slice",
          tokenizer=self.mock_tokenizer,
          config=basic_config,
      )
    basic_sampler.initialize()

    self.assertTrue(asyncio.run(basic_sampler.bind_weight_sync()))
    mock_delegate.bind_weight_sync.assert_awaited_once_with(
        sync_request=None,
        state=None,
        sampler=basic_sampler,
    )

    uninit = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="uninit_slice",
        tokenizer=self.mock_tokenizer,
        config=self.config,
    )
    with self.assertRaisesRegex(RuntimeError, "not initialized"):
      _ = uninit.transformer_state
    with self.assertRaisesRegex(RuntimeError, "not initialized"):
      _ = uninit.model_runner
    with self.assertRaisesRegex(RuntimeError, "not initialized"):
      uninit.update_params({"w": 2})

  def test_fs_weight_sync_end_to_end_updates_inprocess_vllm_model_runner(self):
    staging_dir = self.create_tempdir().full_path
    src_sync = fs_synchronizer.FSSynchronizer(
        "trainer",
        fs_synchronizer.FSSynchronizerConfig(staging_dir=staging_dir),
    )
    src_req = dist_rl_datatypes.WeightSyncRequest(
        policy_version=3, extra_config={"req_id": "r3", "uuid": 3}
    )
    src_sync.bind({"w": jnp.full((2, 2), 7.0, dtype=jnp.float32)})
    src_sync.d2h(sync_request=src_req)
    src_md = src_sync.work_unit_metadata()

    old_weight = jnp.ones((2, 2), dtype=jnp.float32)
    runner = types.SimpleNamespace(state={"w": old_weight}, state_leaves=None)
    self.mock_vllm_sampler.model_runner = runner
    self.mock_vllm_sampler.transformer_state = runner.state

    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        server_id="vllm_fs_slice",
        synchronizer=fs_synchronizer.FSSynchronizer(
            "vllm_fs_slice",
            fs_synchronizer.FSSynchronizerConfig(staging_dir=staging_dir),
        ),
    )
    fs_sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_fs_slice",
        tokenizer=self.mock_tokenizer,
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.FS,
            tensor_parallel_size=1,
            data_parallel_size=1,
        ),
        raiden_sync_delegate=delegate,
    )
    fs_sampler.initialize()

    sync_req = base_sampler_lib.WeightSyncRequest(
        policy_version=3,
        source_metadata=[src_md],
        extra_config={"req_id": "r3", "uuid": 3},
    )
    asyncio.run(fs_sampler.bind_weight_sync(sync_req))
    self.assertTrue(asyncio.run(fs_sampler.pre_weight_sync(sync_req)))
    self.assertEqual(asyncio.run(fs_sampler.weight_sync(sync_req)), 3)
    self.assertTrue(asyncio.run(fs_sampler.post_weight_sync(sync_req)))

    np.testing.assert_allclose(
        np.asarray(runner.state["w"]), np.full((2, 2), 7.0, dtype=np.float32)
    )
    self.assertIs(runner.state_leaves, runner.state)
    self.assertTrue(old_weight.is_deleted())
    self.mock_vllm_sampler.delete_cache.assert_called_once_with()
    self.mock_vllm_sampler.reinitialize_cache.assert_called_once_with()
    src_sync.close()

  def test_other_sampler_methods(self):
    self.assertEqual(
        asyncio.run(self.sampler.get_transfer_status("req_1")),
        "SUCCESS",
    )
    self.assertTrue(
        asyncio.run(
            self.sampler.migrate_kv_cache(
                source_server_id="s1",
                target_server_id="s2",
                token_ids=[1, 2, 3],
            )
        )
    )
    load_info = asyncio.run(self.sampler.get_load_info())
    self.assertIsInstance(load_info, base_sampler_lib.LoadInfo)

  def test_uninitialized_sampler_raises(self):
    uninit = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="empty",
        tokenizer=self.mock_tokenizer,
        config=self.config,
    )
    with self.assertRaisesRegex(RuntimeError, "not initialized"):
      asyncio.run(
          uninit.sample(base_sampler_lib.SamplingRequest(prompt="test"))
      )

  def test_vllm_sampler_deferred_to_initialize(self):
    self.mock_vllm_lib.VllmSampler.reset_mock()
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="deferred_slice",
        tokenizer=self.mock_tokenizer,
        config=self.config,
    )
    self.assertIsNone(sampler.vllm_sampler)
    self.mock_vllm_lib.VllmSampler.assert_not_called()

    sampler.initialize()
    self.assertIsNotNone(sampler.vllm_sampler)
    self.mock_vllm_lib.VllmSampler.assert_called_once()


class RoutedExpertsTest(absltest.TestCase):
  """Captured MoE routing must reach the matching response."""

  def _sampler(self, routed_experts):
    rows = len(routed_experts) if routed_experts else 1
    inner_sampler = mock.MagicMock()
    inner_sampler.return_value = base_sampler.SamplerOutput(
        text=["c"] * rows,
        logits=None,
        tokens=[np.array([10, 20, 30], dtype=np.int32)] * rows,
        padded_prompt_tokens=np.tile(
            np.array([1, 2], dtype=np.int32), (rows, 1)
        ),
        logprobs=None,
        routed_experts=routed_experts,
    )
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="rollout",
        tokenizer=mock.MagicMock(),
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.IN_MEMORY,
            return_routed_experts=True,
        ),
    )
    sampler.vllm_sampler = inner_sampler
    return sampler

  def _requests(self, n):
    return [
        base_sampler_lib.SamplingRequest(
            request_id=f"req-{i}",
            prompt=np.array([1, 2], dtype=np.int32),
            max_tokens=3,
        )
        for i in range(n)
    ]

  def test_routing_reaches_each_response_in_order(self):
    """Row i's routing must land on row i, or replay trains the wrong tokens."""
    routed = [np.full((3, 2, 2), i, dtype=np.int32) for i in range(2)]
    responses = asyncio.run(self._sampler(routed).sample(self._requests(2)))

    self.assertLen(responses, 2)
    for i, response in enumerate(responses):
      self.assertEqual(response.request_id, f"req-{i}")
      np.testing.assert_array_equal(response.routed_experts, routed[i])

  def test_forwards_routed_experts_prompt_start(self):
    """Cumulative prompt offset must be forwarded to the vLLM sampler as a list."""
    sampler = self._sampler(None)
    req = base_sampler_lib.SamplingRequest(
        request_id="req-0",
        prompt=np.array([1, 2, 3, 4], dtype=np.int32),
        max_tokens=3,
        routed_experts_prompt_start=12,
    )
    asyncio.run(sampler.sample([req]))
    call_kwargs = sampler.vllm_sampler.call_args.kwargs
    self.assertEqual(call_kwargs.get("routed_experts_prompt_start"), [12])

  def test_forwards_heterogeneous_batch_routed_experts_prompt_start(self):
    """Per-prompt offsets in heterogeneous batch must be preserved without collapse."""
    sampler = self._sampler([None, None])
    req0 = base_sampler_lib.SamplingRequest(
        request_id="req-0",
        prompt=np.array([1, 2, 3, 4], dtype=np.int32),
        max_tokens=3,
        routed_experts_prompt_start=8,
    )
    req1 = base_sampler_lib.SamplingRequest(
        request_id="req-1",
        prompt=np.array([1, 2, 3, 4, 5, 6], dtype=np.int32),
        max_tokens=3,
        routed_experts_prompt_start=14,
    )
    asyncio.run(sampler.sample([req0, req1]))
    call_kwargs = sampler.vllm_sampler.call_args.kwargs
    self.assertEqual(call_kwargs.get("routed_experts_prompt_start"), [8, 14])

  def test_concurrent_sample_calls_do_not_block_event_loop(self):
    """Concurrent sample() calls must run in parallel on the sampler's executor."""
    import threading  # pylint: disable=g-import-not-at-top

    num_concurrent = 4
    barrier = threading.Barrier(num_concurrent, timeout=5.0)

    def _blocking_vllm_call(**kwargs):
      del kwargs
      barrier.wait()
      return base_sampler.SamplerOutput(
          text=["parallel completion"],
          logits=None,
          tokens=[np.array([10, 20], dtype=np.int32)],
          padded_prompt_tokens=np.array([[1, 2]], dtype=np.int32),
          logprobs=None,
      )

    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_concurrent_slice",
        tokenizer=mock.MagicMock(),
        config=configs.RolloutConfig(),
        max_concurrency=num_concurrent,
    )
    sampler.vllm_sampler = mock.MagicMock(side_effect=_blocking_vllm_call)

    async def _run_concurrent():
      reqs = [
          base_sampler_lib.SamplingRequest(
              request_id=f"req-{i}",
              prompt=f"prompt {i}",
          )
          for i in range(num_concurrent)
      ]
      return await asyncio.gather(*(sampler.sample(r) for r in reqs))

    responses = asyncio.run(_run_concurrent())
    self.assertLen(responses, num_concurrent)
    for i, resp in enumerate(responses):
      self.assertEqual(resp.request_id, f"req-{i}")
      self.assertEqual(resp.text, "parallel completion")
    asyncio.run(sampler.stop())

  def test_sample_with_token_id_prompt_and_prompt_lengths(self):
    sampler = self._sampler(None)
    sampler.vllm_sampler.return_value = base_sampler.SamplerOutput(
        text=["completion"],
        logits=None,
        tokens=[np.array([30, 40], dtype=np.int32)],
        padded_prompt_tokens=np.array([[0, 0, 0, 10, 20]], dtype=np.int32),
        prompt_lengths=np.array([3], dtype=np.int32),
        logprobs=None,
    )
    req = base_sampler_lib.SamplingRequest(
        request_id="req_tok",
        prompt=np.array([0, 10, 20], dtype=np.int32),
    )
    resp = asyncio.run(sampler.sample(req))
    call_kwargs = sampler.vllm_sampler.call_args.kwargs
    self.assertIsNone(call_kwargs["input_strings"])
    self.assertLen(call_kwargs["prompt_token_ids"], 1)
    np.testing.assert_array_equal(
        call_kwargs["prompt_token_ids"][0], [0, 10, 20]
    )
    np.testing.assert_array_equal(resp.prompt_token_ids, [0, 10, 20])

  def test_hf_tokenizer_wrapped_with_tokenizer_adapter(self):
    from transformers import tokenization_utils_base  # pylint: disable=g-import-not-at-top
    from tunix.generate import tokenizer_adapter  # pylint: disable=g-import-not-at-top

    class _DummyHFTokenizer(tokenization_utils_base.PreTrainedTokenizerBase):
      pad_token_id = 0
      eos_token_id = 2

      def __init__(self):  # pylint: disable=super-init-not-called
        pass

    hf_tok = _DummyHFTokenizer()

    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_hf_tok_slice",
        tokenizer=hf_tok,
        config=configs.RolloutConfig(),
    )
    self.assertIsInstance(sampler.tokenizer, tokenizer_adapter.TokenizerAdapter)
    inner_sampler = mock.MagicMock()
    inner_sampler.return_value = base_sampler.SamplerOutput(
        text=["completion"],
        logits=None,
        tokens=[np.array([30, 40], dtype=np.int32)],
        padded_prompt_tokens=np.array([[0, 0, 10, 20]], dtype=np.int32),
        prompt_lengths=np.array([2], dtype=np.int32),
        logprobs=None,
    )
    sampler.vllm_sampler = inner_sampler
    req = base_sampler_lib.SamplingRequest(
        request_id="req_hf",
        prompt="hello world",
    )
    resp = asyncio.run(sampler.sample(req))
    np.testing.assert_array_equal(resp.prompt_token_ids, [10, 20])

  def test_forwards_cache_salt_scalar_and_per_prompt(self):
    sampler = self._sampler([None, None])
    req_single = base_sampler_lib.SamplingRequest(
        request_id="req-0",
        prompt="prompt 0",
        max_tokens=3,
        cache_salt="policy_v2",
    )
    asyncio.run(sampler.sample([req_single]))
    self.assertEqual(
        sampler.vllm_sampler.call_args.kwargs.get("cache_salt"), "policy_v2"
    )

    req_a = base_sampler_lib.SamplingRequest(
        request_id="req-a",
        prompt="prompt a",
        max_tokens=3,
        cache_salt="policy_v2",
    )
    req_b = base_sampler_lib.SamplingRequest(
        request_id="req-b",
        prompt="prompt b",
        max_tokens=3,
        cache_salt="policy_v3",
    )
    asyncio.run(sampler.sample([req_a, req_b]))
    self.assertEqual(
        sampler.vllm_sampler.call_args.kwargs.get("cache_salt"),
        ["policy_v2", "policy_v3"],
    )

  def test_weight_sync_pauses_and_resumes_vllm_sampler(self):
    mock_delegate = mock.MagicMock(
        spec=raiden_weight_sync_delegate.RaidenWeightSyncDelegate
    )
    mock_delegate.serving_corrupted = False
    mock_delegate.has_uncommitted_mutation = False
    mock_delegate.pre_weight_sync = mock.AsyncMock(return_value=True)
    mock_delegate.post_weight_sync = mock.AsyncMock(return_value=True)
    mock_delegate.abort_weight_sync = mock.AsyncMock(return_value=True)

    inner_sampler = mock.MagicMock()
    sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="rollout",
        tokenizer=mock.MagicMock(),
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.RAIDEN,
            partial_rollout=True,
        ),
        raiden_sync_delegate=mock_delegate,
    )
    sampler.vllm_sampler = inner_sampler
    sync_req = base_sampler_lib.WeightSyncRequest(policy_version=2)

    asyncio.run(sampler.pre_weight_sync(sync_req))
    inner_sampler.pause.assert_called_once_with(mode="keep", clear_cache=False)

    asyncio.run(sampler.post_weight_sync(sync_req))
    inner_sampler.resume.assert_called_once()

    inner_sampler.reset_mock()
    asyncio.run(sampler.pre_weight_sync(sync_req))
    inner_sampler.pause.assert_called_once_with(mode="keep", clear_cache=False)
    asyncio.run(sampler.abort_weight_sync(sync_req))
    inner_sampler.resume.assert_called_once()

  def test_routed_experts_shape_delegation_and_none_paths(self):
    inner_sampler = mock.MagicMock()
    inner_sampler.routed_experts_shape.return_value = (61, 8)
    dense_sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="dense_inproc",
        tokenizer=mock.MagicMock(),
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.NONE,
            return_routed_experts=False,
        ),
    )
    dense_sampler.vllm_sampler = inner_sampler
    self.assertIsNone(dense_sampler.routed_experts_shape())
    inner_sampler.routed_experts_shape.assert_not_called()

    moe_sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="moe_inproc",
        tokenizer=mock.MagicMock(),
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.NONE,
            return_routed_experts=True,
        ),
    )
    # Before initialize(), vllm_sampler is None -> None.
    self.assertIsNone(moe_sampler.routed_experts_shape())

    moe_sampler.vllm_sampler = inner_sampler
    self.assertEqual(moe_sampler.routed_experts_shape(), (61, 8))
    inner_sampler.routed_experts_shape.assert_called_once_with()

  def test_weight_sync_auto_h2d_false_wires_to_raiden_delegate(self):
    default_sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="inproc_default",
        tokenizer=mock.MagicMock(),
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.RAIDEN,
        ),
    )
    self.assertIs(default_sampler.raiden_sync_delegate._auto_h2d, True)
    self.assertIs(
        default_sampler.raiden_sync_delegate._synchronizers[0]._auto_h2d, True
    )

    deferred_sampler = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="inproc_deferred",
        tokenizer=mock.MagicMock(),
        config=configs.RolloutConfig(
            weight_sync_mode=weight_sync.WeightSyncMode.RAIDEN,
            weight_sync_auto_h2d=False,
        ),
    )
    self.assertIs(deferred_sampler.raiden_sync_delegate._auto_h2d, False)
    sync = deferred_sampler.raiden_sync_delegate._synchronizers[0]
    self.assertIs(sync._auto_h2d, False)
    self.assertIs(sync._is_destination, True)


if __name__ == "__main__":
  absltest.main()
