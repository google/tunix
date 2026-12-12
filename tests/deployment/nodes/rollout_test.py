# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the distributed RL rollout worker node."""

import asyncio
from collections.abc import Mapping
import contextlib
import dataclasses
import functools
import json
import os
import signal
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
import jax.numpy as jnp
from tunix.deployment.launch import resolve_config
from tunix.deployment.nodes import node_utils
from tunix.deployment.nodes import rollout
from tunix.generate import mappings as mappings_lib
from tunix.models import automodel
from tunix.rl.agentic.parser.chat_template_parser import parser
from tunix.rl.common import datatypes
from tunix.rl.common import execution_target
from tunix.rl.common import gcs_cache
from tunix.rl.common import otel_setup
from tunix.rl.infra.worker import rollout_worker
from tunix.rl.rollout import inprocess_vllm_sampler
from tunix.rl.rollout import vanilla_sampler
from tunix.rl.rollout import vllm_sampler
from tunix.rl.weight_sync import weight_sync as weight_sync_lib
from tunix.tests.rl import test_utils as mocks
from tunix.utils import maxtext_utils

# A MaxText rollout gets real weights only from a MaxText trainer over Raiden.
_MAXTEXT_ROLLOUT_ARGV = (
    "model_config.model_source=maxtext",
    "model_config.model_name=qwen3-30b-a3b",
    "model_config.model_path=/ckpt/qwen3-30b-a3b/0/items",
    "model_config.kwargs.maxtext_model_name=qwen3-30b-a3b",
    "weight_sync_config.mode=raiden",
)
_ROUTED_EXPERTS_ARGV = (
    *_MAXTEXT_ROLLOUT_ARGV,
    "vllm_config.return_routed_experts=true",
)
# An evaluation of one checkpoint of a MaxText trainer.
_EVAL_CHECKPOINT_ARGV = (
    *_MAXTEXT_ROLLOUT_ARGV,
    "run_mode=eval",
    "eval_config.checkpoint_dir=/runs/1/checkpoints",
    "eval_config.checkpoint_step=20",
)
# `base_dist_config.yaml` names no task; `rollout.main` needs one.
_TASK_ARGV = (
    "data_module=my_task.data",
    "env_class_path=my_env",
    "agent_class_path=my_agent",
    "registry_module=my_task.registry",
)
# The variables `node_utils.apply_library_env` sets.
_LIBRARY_ENV_VARS = (
    "VERIFY_WEIGHTS",
    "TPU_RAIDEN_DATA_NICS",
    "SKIP_JAX_PRECOMPILE",
)


def _hp(*argv: str) -> resolve_config.DistHyperParameters:
  return resolve_config.initialize(list(argv))


def _vllm_rollout_config(*argv: str):
  """Returns the RolloutConfig built for the `rollout_engine=vllm` worker."""
  hp = _hp("rollout_engine=vllm", *argv)
  return rollout._rollout_config(hp, mock.Mock(), sampler_type="vllm")


def _vllm_engine_kwargs(*argv: str) -> Mapping[str, Any]:
  """Returns the AsyncEngineArgs kwargs of the `rollout_engine=vllm` worker."""
  hp = _hp("rollout_engine=vllm", *argv)
  config = rollout._rollout_config(hp, mock.Mock(), sampler_type="vllm")
  sampler = rollout._create_vllm_sampler(hp, "rollout-0", mock.Mock(), config)
  assert isinstance(sampler, vllm_sampler.VllmSampler)
  return sampler._engine_kwargs


def _inprocess_vllm_rollout_config(*argv: str):
  """Returns the RolloutConfig built for the `inprocess_vllm` worker."""
  hp = _hp(*argv)
  return rollout._rollout_config(hp, mock.Mock(), sampler_type="inprocess_vllm")


def _rollout_config(*argv: str):
  return rollout._rollout_config(
      _hp(*argv), mock.Mock(), sampler_type="inprocess_vllm"
  )


class ModelFamilyTest(absltest.TestCase):

  def test_auto_chat_parser_matches_the_most_specific_family(self):
    # Uses the real `CHAT_PARSERS`: "gemma-4"/"gemma4" must win over the
    # "gemma" substring.
    tokenizer = mock.MagicMock(bos_token="<bos>", eos_token="<eos>")
    for model_id, expected in (
        ("google/gemma-4-E2B-it", parser.Gemma4ChatTemplateParser),
        ("gemma4_e2b", parser.Gemma4ChatTemplateParser),
        ("google/gemma-2-2b-it", parser.GemmaChatTemplateParser),
        ("Qwen/Qwen3-1.7B", parser.QwenChatTemplateParser),
        ("qwen3_8b", parser.QwenChatTemplateParser),
        ("qwen3_8b_base", parser.QwenChatTemplateParser),
        ("qwen38-2.4t-a95b", parser.QwenChatTemplateParser),
        ("/ckpt/qwen3.5-baselines/Qwen3-8B", parser.QwenChatTemplateParser),
        ("/ckpt/qwen3.8-baselines/Qwen3-8B", parser.QwenChatTemplateParser),
        ("Qwen/Qwen3.5-0.8B", parser.Qwen35ChatTemplateParser),
        ("Qwen/Qwen3.5-35B-A3B", parser.Qwen35ChatTemplateParser),
        ("qwen3p5-35b-a3b", parser.Qwen35ChatTemplateParser),
        ("qwen-3.5-0.8b", parser.Qwen35ChatTemplateParser),
        ("qwen35-35b", parser.Qwen35ChatTemplateParser),
        ("Qwen/Qwen3.8-2.4T-A95B", parser.Qwen38ChatTemplateParser),
        ("Qwen-3.8-2.4T", parser.Qwen38ChatTemplateParser),
        ("qwen3_8_2p4t", parser.Qwen38ChatTemplateParser),
        ("qwen3p8_2p4t_a95b", parser.Qwen38ChatTemplateParser),
    ):
      with self.subTest(model_id=model_id):
        result = rollout._chat_parser_for(
            model_id, tokenizer, "auto", enable_thinking=False
        )
        self.assertIs(type(result), expected)
        if not isinstance(result, parser.BaseChatTemplateParser):
          self.fail(f"Expected a template parser, got {type(result)}.")
        self.assertFalse(result.enable_thinking)

  def test_raw_mode_uses_raw_text_parser(self):
    hp = _hp("chat_parser_config.type=raw")
    self.assertIsInstance(
        rollout._create_chat_parser(hp, mock.Mock()), parser.RawTextParser
    )

  def test_validate_rollout_config_rejects_qwen3p5_unsupported_weight_sync(
      self,
  ):
    with self.subTest("oop_vllm_with_raiden"):
      oop_hp = _hp(
          "rollout_engine=vllm",
          "model_config.model_id=Qwen/Qwen3.5-0.8B",
          "weight_sync_config.mode=raiden",
          "rollout_model_config.mesh.shape=(1,1)",
      )
      with self.assertRaisesRegex(ValueError, "use inprocess_vllm instead"):
        rollout._validate_rollout_config(oop_hp)
      oop_config = rollout._rollout_config(
          oop_hp, mock.Mock(), sampler_type="vllm"
      )
      with mock.patch.object(
          vllm_sampler, "VllmSampler", autospec=True
      ) as mock_sampler_cls:
        with self.assertRaisesRegex(ValueError, "use inprocess_vllm instead"):
          rollout._create_vllm_sampler(
              oop_hp, "rollout-0", mock.Mock(), oop_config
          )
        mock_sampler_cls.assert_not_called()

    for name, overrides, exc_type, regex in (
        (
            "inprocess_tp_gt_1",
            (
                "model_config.model_id=Qwen/Qwen3.5-2B",
                "weight_sync_config.mode=raiden",
                "rollout_model_config.mesh.shape=(1,2)",
            ),
            NotImplementedError,
            "tensor_parallel_size=1 only",
        ),
        (
            "inprocess_lora",
            (
                "model_config.model_id=Qwen/Qwen3.5-0.8B",
                "weight_sync_config.mode=raiden",
                "rollout_model_config.mesh.shape=(1,1)",
                "rollout_model_config.lora_config={'rank': 8, 'alpha': 16.0}",
            ),
            NotImplementedError,
            "Qwen3.5 LoRA",
        ),
        (
            "inprocess_real_weights_raiden",
            (
                "model_config.model_id=Qwen/Qwen3.5-0.8B",
                "weight_sync_config.mode=raiden",
                "vllm_config.init_with_random_weights=false",
                "rollout_model_config.mesh.shape=(1,1)",
            ),
            ValueError,
            "requires init_with_random_weights=True",
        ),
        (
            "inprocess_in_memory_default_real_weights",
            (
                "model_config.model_id=Qwen/Qwen3.5-0.8B",
                "weight_sync_config.mode=in_memory",
                "rollout_model_config.mesh.shape=(1,1)",
            ),
            ValueError,
            "requires init_with_random_weights=True",
        ),
        (
            "inprocess_fs_explicit_real_weights",
            (
                "model_config.model_id=Qwen/Qwen3.5-0.8B",
                "weight_sync_config.mode=fs",
                "weight_sync_config.staging_dir=gs://bucket/ws",
                "vllm_config.init_with_random_weights=false",
                "rollout_model_config.mesh.shape=(1,1)",
            ),
            ValueError,
            "requires init_with_random_weights=True",
        ),
    ):
      with self.subTest(name):
        with self.assertRaisesRegex(exc_type, regex):
          rollout._validate_rollout_config(
              _hp("rollout_engine=inprocess_vllm", *overrides)
          )

  def test_qwen3p5_samplers_plumb_mapping_config_and_hf_overrides(self):
    with self.subTest("dense_inproc_raiden"):
      dense_inproc = _inprocess_vllm_rollout_config(
          "rollout_engine=inprocess_vllm",
          "model_config.model_id=Qwen/Qwen3.5-0.8B",
          "weight_sync_config.mode=raiden",
          "rollout_model_config.mesh.shape=(1,1)",
      )
      self.assertIsNotNone(dense_inproc.rollout_mapping_config)
      self.assertIsNotNone(
          dense_inproc.rollout_mapping_config.preprocess_src_state
      )
      self.assertIn(
          "layers.*.linear_attn.in_proj_qkvz.kernel",
          dense_inproc.rollout_mapping_config.to_hf_mappings,
      )
      self.assertEqual(
          dense_inproc.rollout_vllm_kwargs["hf_overrides"],
          {"architectures": ["Qwen3_5ForCausalLM"]},
      )
      raiden_hp = _hp(
          "model_config.model_id=Qwen/Qwen3.5-0.8B",
          "weight_sync_config.mode=raiden",
      )
      self.assertEmpty(
          rollout._vllm_hf_overrides(raiden_hp, sampler_type="vllm")
      )

    with self.subTest("static_oop"):
      static_oop = _vllm_engine_kwargs(
          "model_config.model_id=Qwen/Qwen3.5-35B-A3B",
          "weight_sync_config.mode=none",
      )
      self.assertNotIn("hf_overrides", static_oop)

    with self.subTest("maxtext_moe_inproc"):
      maxtext_moe_inproc = _inprocess_vllm_rollout_config(
          "rollout_engine=inprocess_vllm",
          "model_config.model_id=Qwen/Qwen3.5-35B-A3B",
          "model_config.model_source=maxtext",
          "model_config.model_path=/ckpt/qwen3.5-35b-a3b",
          "model_config.model_name=qwen3.5-35b-a3b",
          "model_config.kwargs.maxtext_model_name=qwen3.5-35b-a3b",
          "weight_sync_config.mode=raiden",
      )
      self.assertEqual(
          maxtext_moe_inproc.rollout_mapping_config,
          mappings_lib.MappingConfig(),
      )
      self.assertEqual(
          maxtext_moe_inproc.rollout_vllm_kwargs["hf_overrides"],
          dict(maxtext_utils.VLLM_MAXTEXT_HF_OVERRIDES),
      )

    with self.subTest("static_moe_inproc"):
      static_moe_inproc = _inprocess_vllm_rollout_config(
          "rollout_engine=inprocess_vllm",
          "rollout_model_config.model_id=Qwen/Qwen3.5-35B-A3B",
          "weight_sync_config.mode=none",
      )
      self.assertEqual(
          static_moe_inproc.rollout_mapping_config,
          mappings_lib.MappingConfig(),
      )
      self.assertNotIn("hf_overrides", static_moe_inproc.rollout_vllm_kwargs)

  def test_gemma4_vllm_overrides_match_text_only_reference(self):
    overrides = rollout._vllm_hf_overrides(
        _hp("model_config.model_id=google/gemma-4-E2B-it")
    )

    self.assertEqual(overrides["architectures"], ["Gemma4ForCausalLM"])
    self.assertEqual(overrides["final_logit_softcapping"], 30.0)
    self.assertEqual(overrides["text_config"]["final_logit_softcapping"], 30.0)

  def test_qwen_does_not_get_gemma4_overrides(self):
    self.assertEmpty(
        rollout._vllm_hf_overrides(_hp("model_config.model_id=Qwen/Qwen3-8B"))
    )

  def test_maxtext_overrides_take_precedence_over_gemma4(self):
    overrides = rollout._vllm_hf_overrides(
        _hp(
            *_MAXTEXT_ROLLOUT_ARGV,
            "rollout_model_config.model_id=google/gemma-4-E2B-it",
        )
    )

    self.assertEqual(overrides, dict(maxtext_utils.VLLM_MAXTEXT_HF_OVERRIDES))

  def test_maxtext_model_name_reads_kwargs(self):
    self.assertEqual(rollout._maxtext_model_name(_hp()), "")
    self.assertEqual(
        rollout._maxtext_model_name(_hp(*_MAXTEXT_ROLLOUT_ARGV)),
        "qwen3-30b-a3b",
    )
    self.assertEqual(
        rollout._maxtext_model_name(
            _hp(
                *_MAXTEXT_ROLLOUT_ARGV,
                "model_config.kwargs.maxtext_model_name=qwen3-30b",
            )
        ),
        "qwen3-30b",
    )

  def test_registered_parser_is_gemma4_specific(self):
    self.assertIs(
        rollout.CHAT_PARSERS["gemma-4"],
        parser.Gemma4ChatTemplateParser,
    )


class RolloutConfigTest(absltest.TestCase):

  def test_builds_dist_rollout_config_from_config(self):
    config = rollout._rollout_config(
        _hp(
            "rollout_config.max_prompt_length=128",
            "rollout_config.total_generation_steps=64",
            "rollout_config.temperature=0.7",
            "rollout_config.top_p=0.95",
            "weight_sync_config.mode=raiden",
        ),
        mock.Mock(),
        sampler_type="vllm",
    )
    # No local weights in `model_download_path`, so vLLM serves `model_id`.
    self.assertEqual(config.rollout_vllm_model_version, "Qwen/Qwen3-1.7B")
    self.assertEqual(
        config.weight_sync_mode, weight_sync_lib.WeightSyncMode.RAIDEN
    )
    self.assertEqual(config.max_prompt_length, 128)
    self.assertEqual(config.max_tokens_to_generate, 64)
    self.assertEqual(config.max_response_length, 64)
    self.assertEqual(config.temperature, 0.7)
    self.assertEqual(config.top_p, 0.95)
    self.assertFalse(config.overlong_filter)
    self.assertTrue(config.return_logprobs)
    # No `rollout_config.eos_tokens`: generation stops at the tokenizer's EOS.
    self.assertIsNone(config.eos_tokens)
    self.assertIsNone(config.trajectory_store_config)

  def test_rollout_config_accepts_basic(self):
    hp = _hp("weight_sync_config.mode=basic")
    config = rollout._rollout_config(
        hp,
        mock.Mock(),
        sampler_type="inprocess_vllm",
    )
    self.assertEqual(
        config.weight_sync_mode, weight_sync_lib.WeightSyncMode.BASIC
    )
    self.assertEqual(
        config.rollout_mapping_config, mappings_lib.MappingConfig()
    )

  def test_eos_token_strings_resolve_through_tokenizer(self):
    tokenizer = mock.Mock()
    tokenizer.encode.return_value = [7]
    hp = _hp("rollout_config.eos_tokens='<|im_end|>,3'")
    self.assertEqual(rollout._eos_token_ids(hp, tokenizer), [7, 3])
    tokenizer.encode.assert_called_once_with(
        "<|im_end|>", add_special_tokens=False
    )

    tokenizer.encode.return_value = [7, 8]
    with self.assertRaisesRegex(ValueError, "is not a single token"):
      rollout._eos_token_ids(hp, tokenizer)

  def test_empty_eos_tokens_defer_to_tokenizer(self):
    self.assertIsNone(
        rollout._eos_token_ids(_hp("rollout_config.eos_tokens="), mock.Mock())
    )

  def test_trajectory_store_config_reaches_rollout_config(self):
    self.assertIsNone(_rollout_config().trajectory_store_config)
    self.assertEqual(
        _rollout_config(
            "trajectory_store_config.enable=true",
            "trajectory_store_config.dir=/tmp/store",
            "cluster_config.run_id=run_1",
        ).trajectory_store_config,
        {"backend": "file", "root_dir": "/tmp/store", "run_id": "run_1"},
    )

  def test_in_flight_weight_updates_sets_partial_rollout(self):
    self.assertFalse(_rollout_config().partial_rollout)
    self.assertTrue(
        _rollout_config(
            "weight_sync_config.in_flight_weight_updates=true"
        ).partial_rollout
    )

  def test_auto_h2d_reaches_rollout_config(self):
    self.assertTrue(_rollout_config().weight_sync_auto_h2d)
    self.assertFalse(
        _rollout_config(
            "weight_sync_config.mode=raiden",
            "weight_sync_config.raiden.auto_h2d=false",
        ).weight_sync_auto_h2d
    )

  def test_routed_experts_settings_reach_rollout_config(self):
    defaults = _rollout_config()
    self.assertFalse(defaults.return_routed_experts)
    self.assertEqual(defaults.routed_experts_encode_mode, "auto")
    self.assertIsNone(defaults.routed_experts_num_experts)

    enabled = _rollout_config(
        "vllm_config.return_routed_experts=true",
        "vllm_config.routed_experts_encode_mode=uint10",
        "vllm_config.routed_experts_num_experts=256",
    )
    self.assertTrue(enabled.return_routed_experts)
    self.assertEqual(enabled.routed_experts_encode_mode, "uint10")
    self.assertEqual(enabled.routed_experts_num_experts, 256)

  def test_lora_config_requires_rank(self):
    with self.assertRaisesRegex(ValueError, "missing 'rank'"):
      rollout._validate_rollout_config(
          _hp("rollout_model_config.lora_config={'alpha': 64.0}")
      )
    self.assertEqual(
        rollout._lora_rank(
            _hp("rollout_model_config.lora_config={'rank': 16, 'alpha': 1.0}")
        ),
        16,
    )

  def test_episode_timeout_derives_drain_timeout_in_rollout_config(self):
    defaults = _rollout_config()
    self.assertEqual(defaults.episode_timeout, 600.0)
    self.assertEqual(defaults.drain_timeout_s, 660.0)
    custom = _rollout_config("agentic_grpo_config.episode_timeout=1800")
    self.assertEqual(custom.episode_timeout, 1800.0)
    self.assertEqual(custom.drain_timeout_s, 1860.0)
    with self.assertRaisesRegex(
        ValueError, "episode_timeout_secs must be a positive finite number"
    ):
      rollout._validate_rollout_config(
          _hp("agentic_grpo_config.episode_timeout=0")
      )


class RolloutConfigPlumbingTest(absltest.TestCase):

  def test_top_k_reaches_rollout_config(self):
    self.assertEqual(_rollout_config("rollout_config.top_k=20").top_k, 20)

  def test_overlong_filter_reaches_rollout_config(self):
    self.assertTrue(
        _rollout_config(
            "agentic_grpo_config.overlong_filter=true"
        ).overlong_filter
    )

  def test_use_rollout_logps_controls_return_logprobs(self):
    self.assertFalse(
        _rollout_config(
            "agentic_grpo_config.use_rollout_logps=false"
        ).return_logprobs
    )
    self.assertTrue(
        _rollout_config(
            "agentic_grpo_config.use_rollout_logps=true"
        ).return_logprobs
    )

  def test_opd_ignores_generation_config_sampling_defaults(self):
    self.assertNotIn(
        "generation_config",
        _inprocess_vllm_rollout_config().rollout_vllm_kwargs,
    )
    self.assertEqual(
        _inprocess_vllm_rollout_config(
            "opd_config.enabled=true", "opd_config.coefficient=0.0"
        ).rollout_vllm_kwargs["generation_config"],
        "vllm",
    )

  def test_defaults_disable_top_k(self):
    config = _rollout_config()
    self.assertEqual(config.top_k, -1)
    self.assertTrue(config.return_logprobs)

  def test_per_replica_seed_derives_32bit_seed_and_reaches_all_samplers(self):
    replica_env = node_utils.ROLLOUT_REPLICA_ENV
    env_without_replica = {
        k: v for k, v in os.environ.items() if k != replica_env
    }
    with mock.patch.dict(os.environ, env_without_replica, clear=True):
      self.assertEqual(_rollout_config().seed, 42)
      self.assertEqual(_vllm_engine_kwargs()["seed"], 42)
      self.assertEqual(_rollout_config("rollout_config.seed=0").seed, 0)
      self.assertEqual(_vllm_engine_kwargs("rollout_config.seed=0")["seed"], 0)

    multi_argv = (
        "cluster_config.target=k8s",
        "cluster_config.rollout_replicas=8",
        "agentic_grpo_config.beta=0.0",
    )
    expected_replica5 = rollout.common_configs.replica_seed(42, 5)
    self.assertNotEqual(expected_replica5, 42)
    with mock.patch.dict(os.environ, {replica_env: "5"}):
      self.assertEqual(_rollout_config(*multi_argv).seed, expected_replica5)
      self.assertEqual(
          _vllm_engine_kwargs(*multi_argv)["seed"], expected_replica5
      )
      self.assertEqual(
          rollout._rollout_config(
              _hp(*multi_argv), mock.Mock(), sampler_type="vanilla"
          ).seed,
          expected_replica5,
      )
      # Large base seeds still produce a valid 32-bit unsigned seed.
      large_seed = _vllm_engine_kwargs(
          *multi_argv, f"rollout_config.seed={2**32 - 2}"
      )["seed"]
      self.assertEqual(
          large_seed, rollout.common_configs.replica_seed(2**32 - 2, 5)
      )
      self.assertGreaterEqual(large_seed, 0)
      self.assertLess(large_seed, 2**32)

  def test_vllm_model_version_only_for_vllm_samplers(self):
    hp = _hp()
    self.assertEqual(
        rollout._rollout_config(
            hp, mock.Mock(), sampler_type="vanilla"
        ).rollout_vllm_model_version,
        "",
    )
    self.assertEqual(
        rollout._rollout_config(
            hp, mock.Mock(), sampler_type="vllm"
        ).rollout_vllm_model_version,
        "Qwen/Qwen3-1.7B",
    )


class ValidateRolloutConfigTest(absltest.TestCase):

  def test_rejects_lora_with_vanilla_sampler(self):
    with self.assertRaisesRegex(ValueError, "not supported with.*vanilla"):
      rollout._validate_rollout_config(
          _hp(
              "rollout_engine=vanilla",
              "rollout_model_config.lora_config={'rank': 8, 'alpha': 8.0}",
          )
      )

  def test_rejects_non_default_tpu_backend_type_for_non_inprocess_vllm(self):
    for rollout_engine in ("vllm", "vanilla"):
      with self.subTest(rollout_engine=rollout_engine):
        with self.assertRaisesRegex(
            ValueError, "tpu_backend_type is only supported"
        ):
          rollout._validate_rollout_config(
              _hp(
                  f"rollout_engine={rollout_engine}",
                  "vllm_config.tpu_backend_type=torchax",
              )
          )
    rollout._validate_rollout_config(
        _hp(
            "rollout_engine=inprocess_vllm",
            "vllm_config.tpu_backend_type=torchax",
        )
    )


class CreateRolloutWorkerTest(absltest.TestCase):
  """`_create_rollout_worker` with only the sampler/model classes mocked."""

  def setUp(self):
    super().setUp()
    self.tokenizer = mock.MagicMock(bos_token="<bos>", eos_token="<eos>")
    self.mock_worker_cls = self.enter_context(
        mock.patch.object(rollout.rollout_worker, "RolloutWorker")
    )

  def _worker_kwargs(self) -> Mapping[str, Any]:
    self.mock_worker_cls.assert_called_once()
    return self.mock_worker_cls.call_args.kwargs

  def test_vanilla_loads_local_weights_and_shares_config(self):
    mesh = mock.MagicMock()
    with (
        mock.patch.object(
            node_utils, "ensure_local_safetensors", return_value="/models/q"
        ) as mock_ensure,
        mock.patch.object(node_utils, "create_mesh", return_value=mesh),
        mock.patch.object(
            automodel.AutoModel,
            "from_pretrained",
            return_value=(mock.sentinel.model, "/models/q"),
        ) as mock_from_pretrained,
        mock.patch.object(vanilla_sampler, "VanillaSampler") as sampler_cls,
    ):
      rollout._create_rollout_worker(
          _hp(
              "rollout_engine=vanilla",
              "rollout_model_config.dtype=bfloat16",
              "rollout_model_config.load_dtype=float32",
              "rollout_config.max_prompt_length=128",
              "rollout_config.total_generation_steps=64",
          ),
          "rollout-0",
          self.tokenizer,
      )

    # Cold start: the weights are fetched into `model_download_path` first.
    self.assertEqual(mock_ensure.call_args.args[1], "Qwen/Qwen3-1.7B")
    load_kwargs = mock_from_pretrained.call_args.kwargs
    self.assertEqual(load_kwargs["model_path"], "/models/q")
    self.assertEqual(load_kwargs["dtype"], "bfloat16")
    self.assertEqual(load_kwargs["load_dtype"], "float32")
    sampler_config = sampler_cls.call_args.kwargs["config"]
    self.assertEqual(sampler_config.kv_cache_size, 192)
    worker_kwargs = self._worker_kwargs()
    self.assertIs(worker_kwargs["config"], sampler_config)
    self.assertIs(worker_kwargs["sampler"], sampler_cls.return_value)
    # The base config's `chat_parser_config.type` is "raw".
    self.assertIsInstance(worker_kwargs["chat_parser"], parser.RawTextParser)

  def test_vllm_shares_config_with_sampler(self):
    with mock.patch.object(
        vllm_sampler, "VllmSampler", autospec=True
    ) as sampler_cls:
      rollout._create_rollout_worker(
          _hp("rollout_engine=vllm"), "rollout-0", self.tokenizer
      )
    worker_kwargs = self._worker_kwargs()
    self.assertIs(worker_kwargs["sampler"], sampler_cls.return_value)
    self.assertIs(
        worker_kwargs["config"], sampler_cls.call_args.kwargs["config"]
    )
    self.assertEqual(
        worker_kwargs["config"].rollout_vllm_model_version, "Qwen/Qwen3-1.7B"
    )
    # The base config's `env_kwargs` / `agent_kwargs` are empty.
    self.assertEqual(worker_kwargs["env_config"], {})
    self.assertEqual(worker_kwargs["agent_config"], {})

  def test_worker_gets_env_and_agent_settings(self):
    with mock.patch.object(vllm_sampler, "VllmSampler", autospec=True):
      rollout._create_rollout_worker(
          _hp(
              "rollout_engine=vllm",
              "env_class_path=frozenlake_env",
              "agent_class_path=frozenlake_agent",
              "env_kwargs={'map_size': 4, 'slippery': False}",
              "agent_kwargs.use_multistep_prompt=true",
          ),
          "rollout-0",
          self.tokenizer,
      )
    worker_kwargs = self._worker_kwargs()
    self.assertEqual(worker_kwargs["env_name"], "frozenlake_env")
    self.assertEqual(worker_kwargs["agent_name"], "frozenlake_agent")
    self.assertEqual(
        worker_kwargs["env_config"], {"map_size": 4, "slippery": False}
    )
    self.assertEqual(
        worker_kwargs["agent_config"], {"use_multistep_prompt": True}
    )

  def test_inprocess_vllm_builds_inprocess_sampler(self):
    with (
        mock.patch.object(
            rollout, "_import_vllm_sampler", return_value=mock.Mock()
        ),
        mock.patch.object(node_utils, "create_mesh"),
        mock.patch.object(
            inprocess_vllm_sampler, "InprocessVllmSampler"
        ) as sampler_cls,
    ):
      rollout._create_rollout_worker(
          _hp("rollout_engine=inprocess_vllm"), "rollout-0", self.tokenizer
      )
    worker_kwargs = self._worker_kwargs()
    self.assertIs(worker_kwargs["sampler"], sampler_cls.return_value)


class SamplerTest(absltest.TestCase):

  def test_vllm_sampler_engine_kwargs_follow_config(self):
    kwargs = _vllm_engine_kwargs(
        "rollout_model_config.mesh.shape=(2,4)",
        "vllm_config.max_num_seqs=64",
        "vllm_config.max_model_len=4096",
        "vllm_config.dtype=float32",
    )
    self.assertEqual(kwargs["tensor_parallel_size"], 4)
    self.assertEqual(kwargs["data_parallel_size"], 2)
    self.assertEqual(kwargs["max_num_seqs"], 64)
    self.assertIsNone(kwargs["max_num_batched_tokens"])
    self.assertEqual(kwargs["max_model_len"], 4096)
    self.assertEqual(kwargs["dtype"], "float32")
    self.assertFalse(kwargs["enable_lora"])
    self.assertFalse(kwargs["enable_prefix_caching"])
    self.assertEqual(kwargs["model"], "Qwen/Qwen3-1.7B")

  def test_vllm_sampler_detokenize_follows_config(self):
    self.assertIs(
        _vllm_rollout_config().rollout_vllm_sampling_kwargs["detokenize"],
        True,
    )
    self.assertIs(
        _vllm_rollout_config(
            "vllm_config.detokenize=false"
        ).rollout_vllm_sampling_kwargs["detokenize"],
        False,
    )

  def test_vllm_sampler_always_runs_in_server_mode(self):
    self.assertTrue(_vllm_rollout_config().rollout_vllm_server_mode)

  def test_vllm_sampler_rejects_lora_with_data_parallelism(self):
    with self.assertRaisesRegex(ValueError, "LoRA is not supported"):
      _vllm_engine_kwargs(
          "rollout_model_config.mesh.shape=(2,1)",
          "rollout_model_config.lora_config={'rank': 8, 'alpha': 8.0}",
      )

  def test_vllm_sampler_captures_routed_experts_only_when_asked(self):
    default = _vllm_engine_kwargs(*_MAXTEXT_ROLLOUT_ARGV)
    self.assertIs(default["enable_return_routed_experts"], False)
    self.assertNotIn(
        "return_routed_experts", default["additional_config"]["maxtext_config"]
    )

    enabled = _vllm_engine_kwargs(*_ROUTED_EXPERTS_ARGV)
    self.assertIs(enabled["enable_return_routed_experts"], True)
    self.assertIs(
        enabled["additional_config"]["maxtext_config"]["return_routed_experts"],
        True,
    )

  def test_inprocess_vllm_sampler_captures_routed_experts(self):
    config = _inprocess_vllm_rollout_config(*_ROUTED_EXPERTS_ARGV)
    self.assertIs(config.return_routed_experts, True)
    self.assertIs(
        config.rollout_vllm_additional_config["maxtext_config"][
            "return_routed_experts"
        ],
        True,
    )

  def test_inprocess_vllm_config_follows_config(self):
    config = _inprocess_vllm_rollout_config(
        "rollout_model_config.mesh.shape=(1,4)",
        "vllm_config.hbm_utilization=0.75",
        "vllm_config.tpu_backend_type=torchax",
        "weight_sync_config.in_flight_weight_updates=true",
    )
    self.assertEqual(config.tensor_parallel_size, 4)
    self.assertEqual(config.data_parallel_size, 1)
    self.assertEqual(config.rollout_vllm_hbm_utilization, 0.75)
    self.assertEqual(config.rollout_vllm_tpu_backend_type, "torchax")
    self.assertTrue(config.partial_rollout)
    # Partial rollout needs prefix caching to resume frozen trajectories.
    self.assertTrue(config.rollout_vllm_kwargs["enable_prefix_caching"])
    self.assertIsNone(config.rollout_vllm_lora_config)
    self.assertIsNone(config.rollout_vllm_additional_config)

  def test_inprocess_vllm_random_init_follows_weight_sync_mode(self):
    for argv, expected in (
        # The base config (`weight_sync_config.mode: none`) loads the
        # checkpoint.
        ((), False),
        # Raiden's bootstrap sync loads the trainer's weights before step 0.
        (("weight_sync_config.mode=raiden",), True),
        (
            (
                "weight_sync_config.mode=raiden",
                "vllm_config.init_with_random_weights=false",
            ),
            False,
        ),
    ):
      with self.subTest(argv=argv):
        self.assertIs(
            _inprocess_vllm_rollout_config(
                *argv
            ).rollout_vllm_init_with_random_weights,
            expected,
        )

  def test_vllm_samplers_plumb_float32_logit_flags_when_set(self):
    default_mt_cfg = _vllm_engine_kwargs(*_MAXTEXT_ROLLOUT_ARGV)[
        "additional_config"
    ]["maxtext_config"]
    self.assertNotIn("float32_gate_logits", default_mt_cfg)
    self.assertNotIn("float32_logits", default_mt_cfg)

    argv = (
        *_MAXTEXT_ROLLOUT_ARGV,
        "rollout_model_config.kwargs.float32_gate_logits=true",
        "rollout_model_config.kwargs.float32_logits=false",
    )
    vllm_mt_cfg = _vllm_engine_kwargs(*argv)["additional_config"][
        "maxtext_config"
    ]
    self.assertIs(vllm_mt_cfg["float32_gate_logits"], True)
    self.assertIs(vllm_mt_cfg["float32_logits"], False)

    inproc_mt_cfg = _inprocess_vllm_rollout_config(
        *argv
    ).rollout_vllm_additional_config["maxtext_config"]
    self.assertIs(inproc_mt_cfg["float32_gate_logits"], True)
    self.assertIs(inproc_mt_cfg["float32_logits"], False)

  def test_vllm_hbm_utilization_defaults_per_sampler(self):
    self.assertNotIn(
        "gpu_memory_utilization", _vllm_engine_kwargs("rollout_engine=vllm")
    )
    self.assertEqual(
        _vllm_engine_kwargs(
            "rollout_engine=vllm", "vllm_config.hbm_utilization=0.8"
        )["gpu_memory_utilization"],
        0.8,
    )

    self.assertIsNone(
        _inprocess_vllm_rollout_config(
            "rollout_engine=inprocess_vllm"
        ).rollout_vllm_hbm_utilization
    )
    self.assertEqual(
        _inprocess_vllm_rollout_config(
            "rollout_engine=inprocess_vllm", "vllm_config.hbm_utilization=0.8"
        ).rollout_vllm_hbm_utilization,
        0.8,
    )

  def test_fs_sync_delegate_binds_hf_manifest_and_validates_preconditions(self):
    self.assertIsNone(
        rollout._fs_sync_delegate(
            _hp(), "rollout-0", _inprocess_vllm_rollout_config()
        )
    )
    fs_argv = (
        "rollout_engine=inprocess_vllm",
        "weight_sync_config.mode=fs",
        "weight_sync_config.staging_dir=gs://bucket/ws",
    )
    # mode="fs" skips vllm_mapping_config_for_model completely (no coupling to
    # legacy mapping_vllm_jax.TO_HF_MAPPINGS).
    with mock.patch.object(
        rollout.vllm_model_config,
        "vllm_mapping_config_for_model",
        side_effect=AssertionError("mode=fs must not read mapping_vllm_jax"),
    ):
      config = _inprocess_vllm_rollout_config(*fs_argv)
    self.assertIsNone(config.rollout_mapping_config)

    builder_calls: list[tuple[object, object]] = []

    def _vllm_jax_builder(cfg, dst_shapes=None):
      builder_calls.append((cfg, dst_shapes))
      return {
          "rules": [{
              "source_keys": ["model.embed_tokens.weight"],
              "target_keys": ["embed_tokens.weight"],
              "ops": [],
          }],
      }

    with (
        mock.patch.object(
            rollout.automodel,
            "call_model_config",
            return_value=mock.sentinel.model_cfg,
        ),
        mock.patch.object(
            rollout.vllm_from_hf_manifest,
            "resolve_vllm_jax_from_hf_manifest_builder",
            return_value=_vllm_jax_builder,
        ),
    ):
      delegate = rollout._fs_sync_delegate(_hp(*fs_argv), "rollout-0", config)
    self.assertEqual(builder_calls, [(mock.sentinel.model_cfg, None)])
    if delegate is None or not delegate._synchronizers:
      self.fail("mode=fs built no synchronizer.")
    synchronizer = delegate._synchronizers[0]
    self.assertIsInstance(synchronizer, rollout.fs_synchronizer.FSSynchronizer)
    assert isinstance(synchronizer, rollout.fs_synchronizer.FSSynchronizer)
    # Inference-only buffers (cos_sin_cache) are filtered out before
    # building dst_shapes; vLLM `model.` prefix is dropped by param_key.
    synchronizer.bind({
        "model": {
            "embed_tokens": {"weight": jnp.zeros((4, 2), jnp.float32)},
            "cos_sin_cache": jnp.zeros((8,), jnp.float32),
        }
    })
    self.assertEqual(
        builder_calls[-1],
        (mock.sentinel.model_cfg, {"embed_tokens.weight": (4, 2)}),
    )
    self.assertEqual(synchronizer.job_name, "rollout-0")
    self.assertEqual(synchronizer.config.staging_dir, "gs://bucket/ws")
    manifest = synchronizer._from_hf_manifest
    if manifest is None:
      self.fail("mode=fs bound no HF -> vLLM manifest.")
    self.assertEqual(
        [r["target_keys"] for r in manifest["rules"]],
        [["embed_tokens.weight"]],
    )
    # Duplicate canonical param_key fails fast.
    with self.assertRaisesRegex(ValueError, "empty or colliding"):
      synchronizer.bind({
          "model": {"w": jnp.zeros((2, 2), jnp.float32)},
          "base": {"w": jnp.zeros((2, 2), jnp.float32)},
      })

    with mock.patch.dict(os.environ, {"TPU_MULTIHOST_BACKEND": "ray"}):
      with self.assertRaisesRegex(ValueError, "TPU_MULTIHOST_BACKEND"):
        rollout._fs_sync_delegate(_hp(*fs_argv), "rollout-0", config)

    with self.assertRaisesRegex(ValueError, "tpu_backend_type='jax'"):
      rollout._fs_sync_delegate(
          _hp(*fs_argv),
          "rollout-0",
          dataclasses.replace(config, rollout_vllm_tpu_backend_type="torchax"),
      )

    # Families without `HF -> vllm_jax` manifest support fail fast pre-init.
    with mock.patch.object(
        rollout.vllm_from_hf_manifest,
        "resolve_vllm_jax_from_hf_manifest_builder",
        side_effect=ValueError("vllm_jax HF manifest is not supported"),
    ):
      with self.assertRaisesRegex(ValueError, "vllm_jax HF manifest"):
        rollout._fs_sync_delegate(_hp(*fs_argv), "rollout-0", config)

    # Unsupported variants (e.g. Qwen3 MoE) fail fast during eager validation.
    def _reject_moe(cfg, dst_shapes=None):
      del cfg, dst_shapes
      raise ValueError("does not support Qwen3 MoE")

    with (
        mock.patch.object(
            rollout.automodel,
            "call_model_config",
            return_value=mock.sentinel.moe_cfg,
        ),
        mock.patch.object(
            rollout.vllm_from_hf_manifest,
            "resolve_vllm_jax_from_hf_manifest_builder",
            return_value=_reject_moe,
        ),
    ):
      with self.assertRaisesRegex(ValueError, "Qwen3 MoE"):
        rollout._fs_sync_delegate(_hp(*fs_argv), "rollout-0", config)

  def test_create_inprocess_vllm_sampler_passes_sync_delegate(self):
    sentinel_delegate = mock.sentinel.fs_delegate
    for label, delegate_value in (
        ("non_fs", None),
        ("fs", sentinel_delegate),
    ):
      with self.subTest(case=label):
        with (
            mock.patch.object(rollout, "_validate_vllm_model_config"),
            mock.patch.object(
                rollout, "_fs_sync_delegate", return_value=delegate_value
            ),
            mock.patch.object(rollout, "_import_vllm_sampler"),
            mock.patch.object(
                rollout.node_utils, "create_mesh", return_value=mock.sentinel.m
            ),
            mock.patch(
                "tunix.rl.rollout.inprocess_vllm_sampler.InprocessVllmSampler"
            ) as mock_sampler_cls,
        ):
          rollout._create_inprocess_vllm_sampler(
              _hp(),
              "rollout-0",
              mock.MagicMock(),
              _inprocess_vllm_rollout_config(),
          )
        kwargs = mock_sampler_cls.call_args.kwargs
        self.assertIn("raiden_sync_delegate", kwargs)
        self.assertIs(kwargs["raiden_sync_delegate"], delegate_value)


class EngineKwargsTest(absltest.TestCase):

  def test_engine_kwargs_merges_maxtext_recipe_config(self):
    recipe_engine_kwargs = {
        "enable_expert_parallel": True,
        "kv_cache_dtype": "bfloat16",
        "block_size": 256,
        "limit_mm_per_prompt": {"image": 0, "video": 0},
        "additional_config": {
            "sharding": {"sharding_strategy": {"expert_parallelism": 4}},
            "custom_mamba_cache_multiplier": 16,
            "maxtext_config": {
                "use_multimodal": False,
                "allow_split_physical_axes": False,
            },
        },
    }
    kwargs = _vllm_engine_kwargs(
        "rollout_engine=vllm",
        *_ROUTED_EXPERTS_ARGV,
        "rollout_model_config.kwargs.attention=vllm_rpa",
        "vllm_config.max_model_len=65536",
        "vllm_config.max_num_seqs=16",
        "vllm_config.hbm_utilization=0.9",
        f"vllm_config.engine_kwargs={json.dumps(recipe_engine_kwargs)}",
    )
    self.assertEqual(kwargs["max_model_len"], 65536)
    self.assertEqual(kwargs["max_num_seqs"], 16)
    self.assertEqual(kwargs["gpu_memory_utilization"], 0.9)
    self.assertIs(kwargs["enable_return_routed_experts"], True)
    self.assertIs(kwargs["enable_expert_parallel"], True)
    self.assertEqual(kwargs["kv_cache_dtype"], "bfloat16")
    self.assertEqual(kwargs["block_size"], 256)
    self.assertEqual(kwargs["limit_mm_per_prompt"], {"image": 0, "video": 0})
    additional = kwargs["additional_config"]
    self.assertEqual(additional["custom_mamba_cache_multiplier"], 16)
    self.assertEqual(
        additional["sharding"],
        {"sharding_strategy": {"expert_parallelism": 4}},
    )
    mt_cfg = additional["maxtext_config"]
    # Node-built MaxText keys survive the deep merge.
    self.assertEqual(mt_cfg["model_name"], "qwen3-30b-a3b")
    self.assertIs(mt_cfg["scan_layers"], False)
    self.assertEqual(mt_cfg["attention"], "vllm_rpa")
    self.assertIs(mt_cfg["return_routed_experts"], True)
    # User keys are added, and non-forbidden node-built keys can be overridden.
    self.assertIs(mt_cfg["use_multimodal"], False)
    self.assertIs(mt_cfg["allow_split_physical_axes"], False)

  def test_engine_kwargs_without_maxtext_and_override_precedence(self):
    kwargs = _vllm_engine_kwargs(
        "rollout_engine=vllm",
        "vllm_config.engine_kwargs.enable_expert_parallel=true",
        "vllm_config.engine_kwargs.additional_config.sharding"
        ".tensor_parallelism=4",
    )
    self.assertIs(kwargs["enable_expert_parallel"], True)
    self.assertEqual(
        kwargs["additional_config"], {"sharding": {"tensor_parallelism": 4}}
    )
    self.assertNotIn("hf_overrides", kwargs)

    self.assertNotIn(
        "additional_config", _vllm_engine_kwargs("rollout_engine=vllm")
    )
    self.assertNotIn(
        "additional_config",
        _vllm_engine_kwargs(
            "rollout_engine=vllm",
            "vllm_config.engine_kwargs.additional_config={}",
        ),
    )

  def test_engine_kwargs_override_gemma4_stats_defaults(self):
    gemma4 = "model_config.model_id=google/gemma-4-E2B-it"
    self.assertNotIn("kv_cache_metrics", _vllm_engine_kwargs())
    for rollout_engine, kwargs in (
        ("vllm", _vllm_engine_kwargs(gemma4)),
        (
            "inprocess_vllm",
            _inprocess_vllm_rollout_config(gemma4).rollout_vllm_kwargs,
        ),
    ):
      with self.subTest(rollout_engine=rollout_engine):
        self.assertIs(kwargs["kv_cache_metrics"], True)
        self.assertIs(kwargs["disable_log_stats"], False)

    overridden = _vllm_engine_kwargs(
        gemma4,
        "vllm_config.engine_kwargs.kv_cache_metrics=false",
        "vllm_config.engine_kwargs.disable_log_stats=true",
    )
    self.assertIs(overridden["kv_cache_metrics"], False)
    self.assertIs(overridden["disable_log_stats"], True)

  def test_otel_enable_sets_disable_log_stats_false_and_allows_override(self):
    self.assertNotIn("disable_log_stats", _vllm_engine_kwargs())
    self.assertNotIn(
        "disable_log_stats",
        _inprocess_vllm_rollout_config().rollout_vllm_kwargs,
    )
    for rollout_engine, kwargs in (
        ("vllm", _vllm_engine_kwargs("otel_config.enable=true")),
        (
            "inprocess_vllm",
            _inprocess_vllm_rollout_config(
                "otel_config.enable=true"
            ).rollout_vllm_kwargs,
        ),
    ):
      with self.subTest(rollout_engine=rollout_engine):
        self.assertIs(kwargs["disable_log_stats"], False)

    overridden = _inprocess_vllm_rollout_config(
        "otel_config.enable=true",
        "vllm_config.engine_kwargs.disable_log_stats=true",
    ).rollout_vllm_kwargs
    self.assertIs(overridden["disable_log_stats"], True)

  def test_engine_kwargs_reach_the_inprocess_vllm_engine(self):
    # `InprocessVllmSampler` forwards `rollout_vllm_kwargs` to vLLM's
    # `EngineArgs`, merging `additional_config` with the MaxText one.
    kwargs = _inprocess_vllm_rollout_config(
        "vllm_config.engine_kwargs.enable_expert_parallel=true",
        "vllm_config.engine_kwargs.additional_config.sharding"
        ".sharding_strategy.attn_dp_size=2",
    ).rollout_vllm_kwargs
    self.assertIs(kwargs["enable_expert_parallel"], True)
    self.assertEqual(
        kwargs["additional_config"],
        {"sharding": {"sharding_strategy": {"attn_dp_size": 2}}},
    )

  def test_engine_kwargs_load_format_rejected_when_inprocess_starts_random(
      self,
  ):
    # The in-process sampler sets `load_format="dummy"` over it when the
    # rollout starts from random weights (the default with Raiden).
    load_format = "vllm_config.engine_kwargs.load_format=safetensors"
    with self.assertRaisesRegex(
        ValueError, r"vllm_config\.engine_kwargs\.load_format has no effect"
    ):
      rollout._vllm_engine_kwargs(
          _hp(
              "rollout_engine=inprocess_vllm",
              "weight_sync_config.mode=raiden",
              load_format,
          )
      )
    # Loading the checkpoint, or the `vllm` engine, keeps it.
    for argv in (
        (
            "rollout_engine=inprocess_vllm",
            "weight_sync_config.mode=raiden",
            "vllm_config.init_with_random_weights=false",
        ),
        ("rollout_engine=vllm", "weight_sync_config.mode=raiden"),
    ):
      with self.subTest(argv=argv):
        self.assertEqual(
            rollout._vllm_engine_kwargs(_hp(*argv, load_format)),
            {"load_format": "safetensors"},
        )

  def test_engine_kwargs_rejected_for_vanilla_rollout_engine(self):
    with self.assertRaisesRegex(
        ValueError,
        r"vllm_config\.engine_kwargs needs a vLLM rollout_engine \(vllm or"
        r" inprocess_vllm\); got rollout_engine: 'vanilla'",
    ):
      rollout._validate_rollout_config(
          _hp(
              "rollout_engine=vanilla",
              "vllm_config.engine_kwargs.enable_expert_parallel=true",
          )
      )

  def test_engine_kwargs_rejects_forbidden_keys_and_malformed_inputs(self):
    with self.assertRaisesRegex(
        ValueError, r"engine_kwargs\.additional_config must be a mapping"
    ):
      rollout._vllm_engine_kwargs(
          _hp(
              "rollout_engine=vllm",
              "vllm_config.engine_kwargs.additional_config=1",
          )
      )
    with self.assertRaisesRegex(
        ValueError,
        r"engine_kwargs\.additional_config\.maxtext_config must be a mapping",
    ):
      rollout._vllm_engine_kwargs(
          _hp(
              "rollout_engine=vllm",
              *_MAXTEXT_ROLLOUT_ARGV,
              "vllm_config.engine_kwargs.additional_config.maxtext_config=1",
          )
      )
    with self.assertRaisesRegex(
        ValueError,
        r"engine_kwargs\.additional_config\.maxtext_config requires a MaxText"
        " rollout model",
    ):
      rollout._vllm_engine_kwargs(
          _hp(
              "rollout_engine=vllm",
              "vllm_config.engine_kwargs.additional_config.maxtext_config"
              ".use_multimodal=false",
          )
      )

    for rollout_engine in ("vllm", "inprocess_vllm"):
      for key in rollout._FORBIDDEN_ROLLOUT_KWARGS:
        with self.subTest(rollout_engine=rollout_engine, top_level_key=key):
          with self.assertRaisesRegex(
              ValueError,
              r"vllm_config\.engine_kwargs contains keys managed by other"
              rf" config fields or rollout invariants: \['{key}'\]",
          ):
            rollout._vllm_engine_kwargs(
                _hp(
                    f"rollout_engine={rollout_engine}",
                    f"vllm_config.engine_kwargs.{key}=1",
                )
            )

    for mt_key in rollout._FORBIDDEN_MAXTEXT_CONFIG_KEYS:
      with self.subTest(maxtext_key=mt_key):
        with self.assertRaisesRegex(
            ValueError,
            r"maxtext_config contains keys managed by other config fields or"
            rf" rollout invariants: \['{mt_key}'\]",
        ):
          rollout._vllm_engine_kwargs(
              _hp(
                  "rollout_engine=vllm",
                  *_MAXTEXT_ROLLOUT_ARGV,
                  "vllm_config.engine_kwargs.additional_config.maxtext_config"
                  f".{mt_key}=1",
              )
          )

  def test_forbidden_keys_cover_node_built_engine_kwargs(self):
    # Drift guard: every `AsyncEngineArgs` key `_create_vllm_sampler` builds
    # from other config fields (except `additional_config`, which is
    # deep-merged) must stay in `_FORBIDDEN_ROLLOUT_KWARGS`.
    maximal_argv = (
        "rollout_engine=vllm",
        *_ROUTED_EXPERTS_ARGV,
        "rollout_model_config.kwargs.attention=vllm_rpa",
        "rollout_model_config.kwargs.float32_gate_logits=true",
        "rollout_model_config.kwargs.float32_logits=true",
        "weight_sync_config.prefuse_moe_weights=true",
        "rollout_model_config.lora_config={'rank': 8, 'alpha': 8.0}",
        "vllm_config.hbm_utilization=0.9",
        "vllm_config.max_num_seqs=16",
        "vllm_config.max_num_batched_tokens=2048",
        "vllm_config.max_model_len=8192",
    )
    kwargs = _vllm_engine_kwargs(*maximal_argv)
    self.assertLessEqual(
        set(kwargs) - {"additional_config"},
        rollout._FORBIDDEN_ROLLOUT_KWARGS,
    )
    mt_built = rollout._maxtext_additional_config(_hp(*maximal_argv))
    if mt_built is None:
      self.fail("MaxText rollout built no additional_config.")
    self.assertLessEqual(
        set(mt_built["maxtext_config"])
        - {
            "enable_dp_attention",
            "allow_split_physical_axes",
            "log_config",
            "weight_dtype",
        },
        rollout._FORBIDDEN_MAXTEXT_CONFIG_KEYS,
    )


def _resolve_scanned_checkpoint(path: str | os.PathLike[str]) -> object:
  """Signature of MaxText's `scanned_checkpoint_loader` function."""
  raise NotImplementedError(path)


def _load_scanned_checkpoint(
    path: str | os.PathLike[str],
    target: object,
    maxtext_config: Mapping[str, object],
    *,
    base_config_path: str | os.PathLike[str] | None = None,
) -> None:
  """Signature of MaxText's `scanned_checkpoint_loader` function."""
  raise NotImplementedError(path, target, maxtext_config, base_config_path)


@dataclasses.dataclass(frozen=True)
class _FakeScannedCheckpointLoader:
  """Autospecced stand-ins for MaxText's `scanned_checkpoint_loader`."""

  resolve_scanned_checkpoint: mock.MagicMock
  load_scanned_checkpoint: mock.MagicMock


def _fake_scanned_checkpoint_loader() -> (
    tuple[_FakeScannedCheckpointLoader, dict[str, types.ModuleType]]
):
  """Returns a fake MaxText `scanned_checkpoint_loader` to install.

  `rollout._load_eval_checkpoint` imports the loader when it runs, so the fake
  stands in for it once in `sys.modules`, and MaxText need not be installed
  (the OSS CPU tests run without it). Its functions are autospecced from the
  MaxText signatures, so a call that does not match them fails.

  Returns:
    The fake loader's functions, and the `sys.modules` entries that install it.
  """
  fake = _FakeScannedCheckpointLoader(
      resolve_scanned_checkpoint=mock.create_autospec(
          _resolve_scanned_checkpoint
      ),
      load_scanned_checkpoint=mock.create_autospec(_load_scanned_checkpoint),
  )
  loader = types.ModuleType("scanned_checkpoint_loader")
  for name in ("resolve_scanned_checkpoint", "load_scanned_checkpoint"):
    setattr(loader, name, getattr(fake, name))
  package = types.ModuleType("vllm")
  setattr(package, "scanned_checkpoint_loader", loader)
  return fake, {
      "maxtext.src.maxtext.integration.vllm": package,
      "maxtext.src.maxtext.integration.vllm.scanned_checkpoint_loader": loader,
      "maxtext.integration.vllm": package,
      "maxtext.integration.vllm.scanned_checkpoint_loader": loader,
  }


class LoadEvalCheckpointTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.loader, modules = _fake_scanned_checkpoint_loader()
    self.enter_context(mock.patch.dict("sys.modules", modules))
    self.enter_context(
        mock.patch.object(inprocess_vllm_sampler, "_get_vllm_sampler_cls")
    )

  def _worker(
      self, sampler: rollout.sampler_lib.Sampler
  ) -> rollout_worker.RolloutWorker:
    return rollout_worker.RolloutWorker(
        worker_id="rollout-0",
        config=rollout_worker.RolloutConfig(),
        sampler=sampler,
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer="mock",
        chat_parser="mock",
    )

  def _inprocess_sampler(
      self, *argv: str
  ) -> inprocess_vllm_sampler.InprocessVllmSampler:
    """Returns the rollout node's in-process sampler for the config."""
    return inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="rollout-0",
        tokenizer=mock.MagicMock(),
        config=_inprocess_vllm_rollout_config(*argv),
    )

  def test_loads_the_checkpoint_into_the_initialized_sampler(self):
    hp = _hp(*_EVAL_CHECKPOINT_ARGV)
    sampler = self._inprocess_sampler(*_EVAL_CHECKPOINT_ARGV)
    worker = self._worker(sampler)
    worker_states = []
    self.loader.load_scanned_checkpoint.side_effect = (
        lambda *unused_args: worker_states.append(worker.state)
    )

    rollout._load_eval_checkpoint(hp, worker, "/runs/1/checkpoints/20")

    self.loader.resolve_scanned_checkpoint.assert_called_once_with(
        "/runs/1/checkpoints/20"
    )
    self.loader.load_scanned_checkpoint.assert_called_once()
    checkpoint_path, target, maxtext_config = (
        self.loader.load_scanned_checkpoint.call_args.args
    )
    self.assertEqual(checkpoint_path, "/runs/1/checkpoints/20")
    self.assertIs(target, sampler)
    # The MaxText config the rollout model was built from.
    self.assertEqual(maxtext_config["model_name"], "qwen3-30b-a3b")
    self.assertFalse(maxtext_config["scan_layers"])
    # The sampler was initialized before the load.
    self.assertEqual(worker_states, [datatypes.WorkerState.READY])

  def test_restores_with_the_engine_kwargs_maxtext_overrides(self):
    argv = (
        *_EVAL_CHECKPOINT_ARGV,
        (
            "vllm_config.engine_kwargs.additional_config.maxtext_config"
            ".use_multimodal=false"
        ),
    )
    sampler = self._inprocess_sampler(*argv)

    rollout._load_eval_checkpoint(
        _hp(*argv), self._worker(sampler), "/runs/1/checkpoints/20"
    )

    _, _, maxtext_config = self.loader.load_scanned_checkpoint.call_args.args
    additional_config = sampler.vllm_additional_config()
    assert additional_config is not None
    self.assertEqual(maxtext_config, additional_config["maxtext_config"])
    self.assertIs(maxtext_config["use_multimodal"], False)
    self.assertEqual(maxtext_config["model_name"], "qwen3-30b-a3b")

  def test_rejects_a_sampler_that_cannot_load_a_checkpoint(self):
    hp = _hp(*_EVAL_CHECKPOINT_ARGV)
    worker = self._worker(mocks.MockBaseSamplerImpl(sampler_name="mock"))

    with self.assertRaisesRegex(
        TypeError, "needs a MaxText inprocess_vllm rollout"
    ):
      rollout._load_eval_checkpoint(hp, worker, "/runs/1/checkpoints/20")

    self.assertEqual(worker.state, datatypes.WorkerState.PENDING)
    self.loader.load_scanned_checkpoint.assert_not_called()

  def test_rejects_an_inprocess_sampler_without_a_maxtext_model(self):
    hp = _hp(*_EVAL_CHECKPOINT_ARGV)
    # A Hugging Face `inprocess_vllm` rollout has no MaxText config.
    worker = self._worker(self._inprocess_sampler())

    with self.assertRaisesRegex(
        TypeError, "needs a MaxText inprocess_vllm rollout"
    ):
      rollout._load_eval_checkpoint(hp, worker, "/runs/1/checkpoints/20")

    self.assertEqual(worker.state, datatypes.WorkerState.PENDING)
    self.loader.load_scanned_checkpoint.assert_not_called()

  def test_rejects_a_ray_multihost_worker(self):
    hp = _hp(*_EVAL_CHECKPOINT_ARGV)
    worker = self._worker(self._inprocess_sampler(*_EVAL_CHECKPOINT_ARGV))

    with mock.patch.dict(os.environ, {"TPU_MULTIHOST_BACKEND": "ray"}):
      with self.assertRaisesRegex(
          ValueError, "does not support TPU_MULTIHOST_BACKEND='ray'"
      ):
        rollout._load_eval_checkpoint(hp, worker, "/runs/1/checkpoints/20")

    self.assertEqual(worker.state, datatypes.WorkerState.PENDING)
    self.loader.load_scanned_checkpoint.assert_not_called()


class RolloutMainTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # `main` sets the library variables: start without them, and restore the
    # test's environment afterwards.
    env = {k: v for k, v in os.environ.items() if k not in _LIBRARY_ENV_VARS}
    self.enter_context(mock.patch.dict(os.environ, env, clear=True))

  def test_main_restores_jax_cache_before_jax_init(self):
    events: list[str] = []
    context = mock.Mock()
    context.initialize_runtime.side_effect = functools.partial(
        node_utils.context_lib.ProcessContext.initialize_runtime, context
    )

    def _fake_jax_init() -> None:
      events.append("jax_init")
      raise RuntimeError("stop at jax init")

    context.jax.initialize.side_effect = _fake_jax_init

    def _fake_restore(
        params: gcs_cache.RolloutCacheKeyParams | None = None,
    ) -> bool:
      if params is None:
        raise AssertionError("restore_jax_cache needs cache params.")
      events.append(f"restore:{params.sampler}")
      return True

    argv = [*_TASK_ARGV, "rollout_engine=vanilla"]
    with contextlib.ExitStack() as stack:
      mock_import = stack.enter_context(
          mock.patch.object(rollout.importlib, "import_module")
      )
      mock_restore = stack.enter_context(
          mock.patch.object(
              gcs_cache,
              "restore_jax_cache",
              side_effect=_fake_restore,
          )
      )
      with self.assertRaisesRegex(RuntimeError, "stop at jax init"):
        rollout.main(argv, context=context)

    mock_import.assert_called_once_with("my_task.registry")
    mock_restore.assert_called_once()
    # The same key the launcher derives the k8s cache URI from.
    self.assertEqual(
        mock_restore.call_args.kwargs["params"],
        resolve_config.rollout_cache_params(resolve_config.initialize(argv)),
    )
    self.assertEqual(events, ["restore:vanilla", "jax_init"])

  def test_main_exports_otel_metrics_as_the_rollout(self):
    worker_service = mock.MagicMock(trajectory_store=None)
    with contextlib.ExitStack() as stack:
      # `main` sets environment defaults; restore the test's environment.
      stack.enter_context(mock.patch.dict(os.environ))
      stack.enter_context(mock.patch.object(rollout.importlib, "import_module"))
      stack.enter_context(mock.patch.object(gcs_cache, "restore_jax_cache"))
      stack.enter_context(mock.patch.object(node_utils, "load_hf_tokenizer"))
      stack.enter_context(
          mock.patch.object(
              rollout, "_create_rollout_worker", return_value=worker_service
          )
      )
      serve_worker = stack.enter_context(
          mock.patch.object(
              node_utils, "serve_worker", new_callable=mock.AsyncMock
          )
      )
      setup_metrics = stack.enter_context(
          mock.patch.object(otel_setup, "setup_metrics", return_value=True)
      )
      shutdown_metrics = stack.enter_context(
          mock.patch.object(otel_setup, "shutdown_metrics")
      )
      rollout.main(
          [*_TASK_ARGV, "cluster_config.run_id=run_1"], context=mock.Mock()
      )

    setup_metrics.assert_called_once_with(
        service_name="tunix-rollout",
        endpoint="",
        export_interval_ms=otel_setup.DEFAULT_EXPORT_INTERVAL_MS,
        export_timeout_s=otel_setup.DEFAULT_EXPORT_TIMEOUT_S,
        resource_attributes={
            "tunix.worker_id": rollout.LOCAL_WORKER_ID,
            "tunix.role": "rollout",
            "tunix.run_id": "run_1",
        },
        export_dir="",
        jsonl_flush_interval_ms=otel_setup.DEFAULT_JSONL_FLUSH_INTERVAL_MS,
    )
    serve_worker.assert_awaited_once()
    shutdown_metrics.assert_called_once_with()

  def test_main_serves_with_the_config_fingerprint(self):
    argv = [*_TASK_ARGV, "cluster_config.run_id=run_1"]
    worker_service = mock.MagicMock(trajectory_store=None)
    with contextlib.ExitStack() as stack:
      # `main` sets environment defaults; restore the test's environment.
      stack.enter_context(mock.patch.dict(os.environ))
      stack.enter_context(mock.patch.object(rollout.importlib, "import_module"))
      stack.enter_context(mock.patch.object(gcs_cache, "restore_jax_cache"))
      stack.enter_context(mock.patch.object(node_utils, "load_hf_tokenizer"))
      stack.enter_context(
          mock.patch.object(
              rollout, "_create_rollout_worker", return_value=worker_service
          )
      )
      serve_worker = stack.enter_context(
          mock.patch.object(
              node_utils, "serve_worker", new_callable=mock.AsyncMock
          )
      )
      shutdown_metrics = stack.enter_context(
          mock.patch.object(otel_setup, "shutdown_metrics")
      )
      rollout.main(argv, context=mock.Mock())

    serve_worker.assert_awaited_once()
    shutdown_metrics.assert_not_called()
    self.assertEqual(
        serve_worker.call_args.kwargs["config_sha256"],
        resolve_config.config_fingerprint(resolve_config.initialize(argv)),
    )

  def _checkpoint_loads_and_serves(
      self, *argv: str
  ) -> tuple[mock.MagicMock, mock.MagicMock]:
    """Runs `main`; returns its load and serve calls, and the worker."""
    worker_service = mock.MagicMock(trajectory_store=None)
    calls = mock.MagicMock()
    with contextlib.ExitStack() as stack:
      # `main` sets environment defaults; restore the test's environment.
      stack.enter_context(mock.patch.dict(os.environ))
      stack.enter_context(mock.patch.object(rollout.importlib, "import_module"))
      stack.enter_context(mock.patch.object(gcs_cache, "restore_jax_cache"))
      stack.enter_context(mock.patch.object(node_utils, "load_hf_tokenizer"))
      stack.enter_context(
          mock.patch.object(
              rollout, "_create_rollout_worker", return_value=worker_service
          )
      )
      calls.attach_mock(
          stack.enter_context(
              mock.patch.object(rollout, "_load_eval_checkpoint")
          ),
          "load_eval_checkpoint",
      )
      calls.attach_mock(
          stack.enter_context(
              mock.patch.object(
                  node_utils, "serve_worker", new_callable=mock.AsyncMock
              )
          ),
          "serve_worker",
      )
      rollout.main([*_TASK_ARGV, *argv], context=mock.Mock())
    return calls, worker_service

  def test_main_loads_the_eval_checkpoint_before_serving(self):
    calls, worker_service = self._checkpoint_loads_and_serves(
        *_EVAL_CHECKPOINT_ARGV
    )

    self.assertEqual(
        [name for name, _, _ in calls.mock_calls],
        ["load_eval_checkpoint", "serve_worker"],
    )
    _, worker, checkpoint_path = calls.load_eval_checkpoint.call_args.args
    self.assertIs(worker, worker_service)
    self.assertEqual(checkpoint_path, "/runs/1/checkpoints/20")

  def test_main_stops_the_engine_when_the_checkpoint_load_fails(self):
    worker_service = mock.MagicMock(trajectory_store=None)
    worker_service.sampler.stop = mock.AsyncMock()
    with contextlib.ExitStack() as stack:
      stack.enter_context(mock.patch.dict(os.environ))
      stack.enter_context(mock.patch.object(rollout.importlib, "import_module"))
      stack.enter_context(mock.patch.object(gcs_cache, "restore_jax_cache"))
      stack.enter_context(mock.patch.object(node_utils, "load_hf_tokenizer"))
      stack.enter_context(
          mock.patch.object(
              rollout, "_create_rollout_worker", return_value=worker_service
          )
      )
      stack.enter_context(
          mock.patch.object(
              rollout,
              "_load_eval_checkpoint",
              side_effect=ValueError("layout mismatch"),
          )
      )
      serve_worker = stack.enter_context(
          mock.patch.object(
              node_utils, "serve_worker", new_callable=mock.AsyncMock
          )
      )
      with self.assertRaisesRegex(ValueError, "layout mismatch"):
        rollout.main([*_TASK_ARGV, *_EVAL_CHECKPOINT_ARGV], context=mock.Mock())

    worker_service.stop.assert_called_once_with()
    worker_service.sampler.stop.assert_awaited_once_with()
    serve_worker.assert_not_awaited()

  def test_main_loads_no_checkpoint_without_one_to_evaluate(self):
    for argv in ((), ("run_mode=eval",)):
      with self.subTest(argv=argv):
        calls, _ = self._checkpoint_loads_and_serves(*argv)

        calls.load_eval_checkpoint.assert_not_called()
        calls.serve_worker.assert_awaited_once()

  def test_drain_stops_the_sampler_even_when_the_worker_stop_raises(self):
    worker_service = mock.MagicMock(trajectory_store=None)
    # E.g. `RolloutWorker.stop()` re-raising an earlier failed stop.
    worker_service.stop.side_effect = RuntimeError("failed to stop cleanly")
    worker_service.sampler.stop = mock.AsyncMock()
    with contextlib.ExitStack() as stack:
      # `main` sets environment defaults; restore the test's environment.
      stack.enter_context(mock.patch.dict(os.environ))
      stack.enter_context(mock.patch.object(rollout.importlib, "import_module"))
      stack.enter_context(mock.patch.object(gcs_cache, "restore_jax_cache"))
      stack.enter_context(mock.patch.object(node_utils, "load_hf_tokenizer"))
      stack.enter_context(
          mock.patch.object(
              rollout, "_create_rollout_worker", return_value=worker_service
          )
      )
      serve_worker = stack.enter_context(
          mock.patch.object(
              node_utils, "serve_worker", new_callable=mock.AsyncMock
          )
      )
      rollout.main(
          [*_TASK_ARGV, "cluster_config.run_id=run_1"], context=mock.Mock()
      )

    drain_fn = serve_worker.call_args.kwargs["drain_fn"]
    with self.assertRaisesRegex(RuntimeError, "failed to stop cleanly"):
      asyncio.run(drain_fn())
    worker_service.sampler.stop.assert_awaited_once_with()

  def test_main_sets_library_env_before_logging_the_resolved_config(self):
    logged_env: dict[str, str] = {}
    os.environ.pop("VLLM_WORKER_MULTIPROC_METHOD", None)

    def _log_resolved_config(
        hp: resolve_config.DistHyperParameters, role: str
    ) -> str:
      del hp, role
      logged_env.update(
          (name, os.environ[name])
          for name in (*_LIBRARY_ENV_VARS, "VLLM_WORKER_MULTIPROC_METHOD")
          if name in os.environ
      )
      raise RuntimeError("stop after logging")

    with contextlib.ExitStack() as stack:
      stack.enter_context(mock.patch.object(rollout.importlib, "import_module"))
      stack.enter_context(mock.patch.object(gcs_cache, "restore_jax_cache"))
      stack.enter_context(
          mock.patch.object(
              node_utils,
              "log_resolved_config",
              side_effect=_log_resolved_config,
          )
      )
      with self.assertRaisesRegex(RuntimeError, "stop after logging"):
        rollout.main(
            [
                *_TASK_ARGV,
                "vllm_config.skip_jax_precompile=false",
                "weight_sync_config.raiden.data_nics=eth1",
            ],
            context=mock.Mock(),
        )
    self.assertEqual(
        logged_env,
        {
            "VERIFY_WEIGHTS": "false",
            "TPU_RAIDEN_DATA_NICS": "eth1",
            "SKIP_JAX_PRECOMPILE": "0",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        },
    )

  def test_main_preserves_explicit_vllm_worker_multiproc_method(self):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "fork"
    with contextlib.ExitStack() as stack:
      stack.enter_context(mock.patch.object(rollout.importlib, "import_module"))
      stack.enter_context(mock.patch.object(gcs_cache, "restore_jax_cache"))
      stack.enter_context(
          mock.patch.object(
              node_utils,
              "log_resolved_config",
              side_effect=RuntimeError("stop after logging"),
          )
      )
      with self.assertRaisesRegex(RuntimeError, "stop after logging"):
        rollout.main(list(_TASK_ARGV), context=mock.Mock())
    self.assertEqual(os.environ["VLLM_WORKER_MULTIPROC_METHOD"], "fork")

  def test_main_rejects_another_library_value_before_starting(self):
    os.environ["SKIP_JAX_PRECOMPILE"] = "0"
    with mock.patch.object(rollout.importlib, "import_module") as mock_import:
      with self.assertRaisesRegex(
          ValueError, "set vllm_config.skip_jax_precompile instead"
      ):
        rollout.main(list(_TASK_ARGV), context=mock.Mock())
    mock_import.assert_not_called()

  def test_main_requires_a_task(self):
    with self.assertRaisesRegex(
        ValueError,
        "names no task: data_module, env_class_path, agent_class_path,"
        " registry_module must be set",
    ):
      rollout.main([], context=mock.Mock())

  def test_main_raises_without_discovery_context(self):
    with self.assertRaisesRegex(RuntimeError, "Require discovery API"):
      rollout.main([], context=None)

  def test_main_gpu_and_torch_tpu_targets_gate_tpu_env_and_jax_cache(self):
    worker_service = mock.MagicMock(trajectory_store=None)
    ctx_gpu = mock.Mock()
    ctx_gpu.initialize_runtime.side_effect = functools.partial(
        node_utils.context_lib.ProcessContext.initialize_runtime, ctx_gpu
    )
    with contextlib.ExitStack() as stack:
      stack.enter_context(
          mock.patch.dict(os.environ, {"TUNIX_WORKER_PORT": "41234"})
      )
      stack.enter_context(mock.patch.object(rollout.importlib, "import_module"))
      mock_restore = stack.enter_context(
          mock.patch.object(gcs_cache, "restore_jax_cache")
      )
      stack.enter_context(mock.patch.object(node_utils, "load_hf_tokenizer"))
      stack.enter_context(
          mock.patch.object(
              rollout, "_create_rollout_worker", return_value=worker_service
          )
      )
      stack.enter_context(
          mock.patch.object(
              node_utils, "serve_worker", new_callable=mock.AsyncMock
          )
      )
      rollout.main(
          [
              *_TASK_ARGV,
              "cluster_config.target=external",
              "cluster_config.artifact_root=/artifacts/run",
              "execution_targets.rollout=jax:gpu",
          ],
          context=ctx_gpu,
      )
      self.assertNotIn("VLLM_TPU_RPA_VERSION", os.environ)
      self.assertNotIn("DISABLE_MOSAIC_ATTN", os.environ)
    mock_restore.assert_called_once()
    ctx_gpu.initialize_runtime.assert_not_called()

    ctx_torch = mock.Mock()
    with contextlib.ExitStack() as stack:
      stack.enter_context(
          mock.patch.dict(os.environ, {"TUNIX_WORKER_PORT": "41234"})
      )
      stack.enter_context(mock.patch.object(rollout.importlib, "import_module"))
      mock_restore_torch = stack.enter_context(
          mock.patch.object(gcs_cache, "restore_jax_cache")
      )
      stack.enter_context(mock.patch.object(node_utils, "load_hf_tokenizer"))
      stack.enter_context(
          mock.patch.object(
              rollout, "_create_rollout_worker", return_value=worker_service
          )
      )
      stack.enter_context(
          mock.patch.object(
              node_utils, "serve_worker", new_callable=mock.AsyncMock
          )
      )
      rollout.main(
          [
              *_TASK_ARGV,
              "cluster_config.target=external",
              "cluster_config.artifact_root=/artifacts/run",
              "execution_targets.rollout=torch:tpu",
          ],
          context=ctx_torch,
      )
      self.assertEqual(os.environ["VLLM_TPU_RPA_VERSION"], "2")
    mock_restore_torch.assert_not_called()
    ctx_torch.initialize_runtime.assert_called_once_with(
        execution_target.TORCH_TPU
    )

  def test_score_centering_wires_num_logprobs_into_vllm_engine(self):
    cfg = _inprocess_vllm_rollout_config(
        "agentic_grpo_config.score_centering=true",
        "agentic_grpo_config.score_centering_top_k=64",
    )
    self.assertEqual(cfg.num_logprobs, 64)
    engine_kwargs = _vllm_engine_kwargs(
        "agentic_grpo_config.score_centering=true",
        "agentic_grpo_config.score_centering_top_k=64",
    )
    self.assertEqual(engine_kwargs["max_logprobs"], 64)


class ChatParserReasoningEffortTest(absltest.TestCase):

  def test_create_chat_parser_forwards_qwen38_reasoning_effort(self):
    for configured, expected_instruction in (
        (None, "Reasoning effort is set to xhigh."),
        ("xhigh", "Reasoning effort is set to xhigh."),
        ("medium", ""),
        ("low", "Reasoning effort is set to low."),
    ):
      with self.subTest(configured=configured):
        effort_arg = "null" if configured is None else configured
        hp = _hp(
            "rollout_model_config.model_id=Qwen/Qwen3.8-2.4T-A95B",
            "chat_parser_config.type=auto",
            "chat_parser_config.enable_thinking=true",
            f"chat_parser_config.reasoning_effort={effort_arg}",
        )
        rollout._validate_rollout_config(hp)
        chat_parser = rollout._create_chat_parser(hp, mock.Mock())
        self.assertIsInstance(chat_parser, parser.Qwen38ChatTemplateParser)
        rendered = chat_parser.parse(
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
            is_first_msg=True,
        )
        if expected_instruction:
          self.assertIn(expected_instruction, rendered)
        else:
          self.assertNotIn("Reasoning effort is set to", rendered)

  def test_rejects_reasoning_effort_on_unsupported_parser(self):
    for model_id, parser_name in (
        ("Qwen/Qwen3-32B", "QwenChatTemplateParser"),
        ("google/gemma-4-E2B-it", "Gemma4ChatTemplateParser"),
        ("mistralai/Mistral-7B", "DefaultChatTemplateParser"),
    ):
      with self.subTest(model_id=model_id):
        with self.assertRaisesRegex(ValueError, parser_name):
          rollout._chat_parser_for(
              model_id,
              mock.Mock(),
              "auto",
              enable_thinking=True,
              reasoning_effort="low",
          )

  def test_chat_parser_for_rejects_raw_invalid_and_non_str_effort(self):
    with self.assertRaisesRegex(ValueError, "raw"):
      rollout._chat_parser_for(
          "Qwen/Qwen3.8-2.4T-A95B",
          mock.Mock(),
          "raw",
          enable_thinking=True,
          reasoning_effort="low",
      )
    with self.assertRaisesRegex(ValueError, "enable_thinking=true"):
      rollout._chat_parser_for(
          "Qwen/Qwen3.8-2.4T-A95B",
          mock.Mock(),
          "auto",
          enable_thinking=False,
          reasoning_effort="low",
      )
    with self.assertRaisesRegex(ValueError, "reasoning_effort"):
      rollout._chat_parser_for(
          "Qwen/Qwen3.8-2.4T-A95B",
          mock.Mock(),
          "auto",
          enable_thinking=True,
          reasoning_effort="high",
      )
    with self.assertRaisesRegex(TypeError, "reasoning_effort"):
      rollout._chat_parser_for(
          "Qwen/Qwen3.8-2.4T-A95B",
          mock.Mock(),
          "auto",
          enable_thinking=True,
          reasoning_effort=123,  # type: ignore[arg-type]
      )
    with self.assertRaisesRegex(TypeError, "enable_thinking must be a bool"):
      rollout._chat_parser_for(
          "Qwen/Qwen3.8-2.4T-A95B",
          mock.Mock(),
          "auto",
          enable_thinking="false",  # type: ignore[arg-type]
      )


class TorchTpuVllmRolloutTest(absltest.TestCase):
  """Tests MaxText `jax:tpu` trainer + `torch:tpu` vLLM rollout validation."""

  def _torch_tpu_argv(
      self, model_name: str, model_id: str, *extra: str
  ) -> list[str]:
    return [
        "execution_targets.trainer=jax:tpu",
        "execution_targets.rollout=torch:tpu",
        "execution_targets.placement=disaggregated",
        f"model_config.model_name={model_name}",
        f"model_config.model_id={model_id}",
        "model_config.model_source=huggingface",
        "rollout_engine=vllm",
        "rollout_model_config.model_source=huggingface",
        "rollout_model_config.mesh.shape=(1,2)",
        "weight_sync_config.mode=raiden",
        *extra,
    ]

  def test_maxtext_actor_with_torch_tpu_vllm_rollout_allowed(self):
    tokenizer = mock.MagicMock(bos_token="", eos_token="<|im_end|>")
    for model_name, model_id, maxtext_name in (
        ("Qwen3.5-35B-A3B", "Qwen/Qwen3.5-35B-A3B", "qwen3.5-35b-a3b"),
        (
            "Qwen3.8-2.4T-A95B",
            "Qwen/Qwen3.8-2.4T-A95B-FP8",
            "qwen3.8-2.4t-a95b",
        ),
    ):
      with self.subTest(model_name=model_name):
        hp = resolve_config.initialize(
            self._torch_tpu_argv(
                model_name,
                model_id,
                "actor_model_config.model_source=maxtext",
                "actor_model_config.model_path=gs://bucket/ckpt",
                f"actor_model_config.kwargs.maxtext_model_name={maxtext_name}",
                "weight_sync_config.use_weight_converter=true",
            )
        )
        self.assertTrue(rollout._is_torch_tpu_vllm_rollout(hp))
        rollout._validate_rollout_config(hp)
        cfg = rollout._rollout_config(hp, tokenizer, sampler_type="vllm")
        sampler = rollout._create_vllm_sampler(hp, "rollout-0", tokenizer, cfg)
        self.assertIsInstance(sampler, vllm_sampler.VllmSampler)
        self.assertTrue(sampler.enable_raiden)

  def test_non_maxtext_actor_with_torch_tpu_vllm_rollout_still_rejected(self):
    for model_name, model_id, exc_type, pattern in (
        (
            "Qwen3.5-0.8B",
            "Qwen/Qwen3.5-0.8B",
            ValueError,
            "Out-of-process vLLM rollout.*not supported",
        ),
        (
            "Qwen3.8-2.4T-A95B",
            "Qwen/Qwen3.8-2.4T-A95B-FP8",
            NotImplementedError,
            "Qwen3.8 vLLM rollout weight sync without MaxText",
        ),
    ):
      with self.subTest(model_name=model_name):
        hp = resolve_config.initialize(
            self._torch_tpu_argv(model_name, model_id)
        )
        self.assertTrue(rollout._is_torch_tpu_vllm_rollout(hp))
        with self.assertRaisesRegex(exc_type, pattern):
          rollout._validate_rollout_config(hp)

  def test_jax_tpu_vllm_rollout_still_rejects_non_maxtext_qwen38(self):
    hp = resolve_config.initialize(
        self._torch_tpu_argv(
            "Qwen3.8-2.4T-A95B",
            "Qwen/Qwen3.8-2.4T-A95B-FP8",
            "execution_targets.rollout=jax:tpu",
        )
    )
    self.assertFalse(rollout._is_torch_tpu_vllm_rollout(hp))
    with self.assertRaisesRegex(
        NotImplementedError, "Qwen3.8 vLLM rollout weight sync without MaxText"
    ):
      rollout._validate_rollout_config(hp)

  def test_torch_tpu_inprocess_vllm_with_maxtext_actor_still_rejected(self):
    hp = resolve_config.initialize(
        self._torch_tpu_argv(
            "Qwen3.8-2.4T-A95B",
            "Qwen/Qwen3.8-2.4T-A95B-FP8",
            "rollout_engine=inprocess_vllm",
            "actor_model_config.model_source=maxtext",
            "actor_model_config.model_path=gs://bucket/ckpt",
            "actor_model_config.kwargs.maxtext_model_name=qwen3.8-2.4t-a95b",
            "weight_sync_config.use_weight_converter=true",
        )
    )
    self.assertFalse(rollout._is_torch_tpu_vllm_rollout(hp))
    with self.assertRaisesRegex(
        NotImplementedError, "Qwen3.8 vLLM rollout weight sync without MaxText"
    ):
      rollout._validate_rollout_config(hp)


class OpenAIServerRolloutNodeTest(absltest.TestCase):
  """Tests OpenAI server config wiring and lifecycle in `rollout.py`."""

  def _run_main(
      self,
      argv: list[str],
      worker_service: mock.MagicMock,
      *,
      context: Any = ...,
      serve_side_effect: Any = None,
  ) -> tuple[mock.MagicMock, mock.AsyncMock]:
    effective_context = mock.Mock() if context is ... else context
    with contextlib.ExitStack() as stack:
      stack.enter_context(mock.patch.dict(os.environ))
      mock_import = stack.enter_context(
          mock.patch.object(rollout.importlib, "import_module")
      )
      stack.enter_context(mock.patch.object(gcs_cache, "restore_jax_cache"))
      stack.enter_context(mock.patch.object(node_utils, "load_hf_tokenizer"))
      stack.enter_context(
          mock.patch.object(
              rollout, "_create_rollout_worker", return_value=worker_service
          )
      )
      serve_worker = stack.enter_context(
          mock.patch.object(
              node_utils,
              "serve_worker",
              new_callable=mock.AsyncMock,
              side_effect=serve_side_effect,
          )
      )
      rollout.main(argv, context=effective_context)
    return mock_import, serve_worker

  def test_rollout_config_plumbs_rl_session_and_stateless_eval(self):
    for overrides in (
        (
            "openai_server_config.mode=rl_session",
            "openai_server_config.runner_name=my_runner",
            "openai_server_config.bind_host=127.0.0.1",
            "openai_server_config.max_turns=16",
            "weight_sync_config.in_flight_weight_updates=true",
        ),
        (
            "openai_server_config.mode=stateless_eval",
            "openai_server_config.served_model_name=eval-model",
        ),
    ):
      with self.subTest(overrides=overrides):
        hp = _hp(*overrides)
        cfg = rollout._rollout_config(
            hp, mock.Mock(), sampler_type="inprocess_vllm"
        )
        self.assertEqual(
            cfg.openai_server_config,
            resolve_config.build_openai_server_config(hp),
        )

  def _run_stateless_eval_until_sigterm(
      self, context: Any
  ) -> tuple[list[str], mock.MagicMock, mock.MagicMock, mock.AsyncMock]:
    events: list[str] = []
    sampler = mock.MagicMock()
    sampler.initialize.side_effect = lambda: events.append("sampler_init")
    sampler.start = mock.AsyncMock(
        side_effect=lambda: events.append("sampler_start")
    )
    sampler.stop = mock.AsyncMock(
        side_effect=lambda: events.append("sampler_stop")
    )
    cache_syncer = mock.MagicMock()
    cache_syncer.sync.side_effect = lambda **kw: events.append("cache_sync")
    cache_syncer.wait.side_effect = lambda: events.append("cache_wait")
    server = mock.MagicMock(base_url="http://127.0.0.1:41234")
    server.start = mock.AsyncMock(
        side_effect=lambda: events.append("server_start")
    )
    server.stop = mock.AsyncMock(
        side_effect=lambda: events.append("server_stop")
    )
    orig_wait = asyncio.Event.wait
    signaled = False

    async def _raise_sigterm_on_wait(event: asyncio.Event) -> bool:
      nonlocal signaled
      if not signaled:
        signaled = True
        signal.raise_signal(signal.SIGTERM)
      return await orig_wait(event)

    from tunix.rl.rollout import openai_renderer  # pylint: disable=g-import-not-at-top
    from tunix.rl.rollout import openai_server  # pylint: disable=g-import-not-at-top

    with contextlib.ExitStack() as stack:
      stack.enter_context(mock.patch.dict(os.environ))
      mock_import = stack.enter_context(
          mock.patch.object(rollout.importlib, "import_module")
      )
      stack.enter_context(mock.patch.object(gcs_cache, "restore_jax_cache"))
      stack.enter_context(
          mock.patch.object(
              gcs_cache, "JaxCacheSyncer", return_value=cache_syncer
          )
      )
      stack.enter_context(mock.patch.object(node_utils, "load_hf_tokenizer"))
      create_worker = stack.enter_context(
          mock.patch.object(rollout, "_create_rollout_worker")
      )
      serve_worker = stack.enter_context(
          mock.patch.object(
              node_utils, "serve_worker", new_callable=mock.AsyncMock
          )
      )
      stack.enter_context(
          mock.patch.dict(
              rollout._SAMPLER_BUILDERS,
              {"inprocess_vllm": mock.Mock(return_value=sampler)},
          )
      )
      stack.enter_context(
          mock.patch.object(openai_renderer, "HfJinjaChatRenderer")
      )
      stack.enter_context(
          mock.patch.object(
              openai_server, "OpenAIRolloutServer", return_value=server
          )
      )
      stack.enter_context(
          mock.patch.object(asyncio.Event, "wait", new=_raise_sigterm_on_wait)
      )
      rollout.main(
          [
              "openai_server_config.mode=stateless_eval",
              "registry_module=should.not.import",
              "cluster_config.run_id=eval_run",
          ],
          context=context,
      )
    return events, mock_import, create_worker, serve_worker

  def test_main_stateless_eval_serves_directly_without_worker_or_discovery(
      self,
  ):
    failing_context = mock.Mock()
    failing_context.ipc.discovery.register.side_effect = AssertionError(
        "discovery.register must not be called in stateless_eval"
    )
    for label, ctx in (
        ("failing_discovery", failing_context),
        ("no_context", None),
    ):
      with self.subTest(context=label):
        events, mock_import, create_worker, serve_worker = (
            self._run_stateless_eval_until_sigterm(ctx)
        )
        mock_import.assert_not_called()
        create_worker.assert_not_called()
        serve_worker.assert_not_awaited()
        self.assertEqual(
            events,
            [
                "sampler_init",
                "sampler_start",
                "cache_sync",
                "server_start",
                "server_stop",
                "cache_wait",
                "sampler_stop",
            ],
        )
    failing_context.ipc.discovery.register.assert_not_called()

  def test_wait_for_shutdown_signal_propagates_cancellation(self):
    async def _run() -> None:
      task = asyncio.create_task(rollout._wait_for_shutdown_signal())
      await asyncio.sleep(0)
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(_run())

  def test_create_rollout_worker_rl_session_skips_adapter_and_chat_parser(self):
    hp = _hp(
        "openai_server_config.mode=rl_session",
        "openai_server_config.runner_name=my_runner",
        "weight_sync_config.in_flight_weight_updates=true",
        "data_module=my_task.data",
        "registry_module=my_task.registry",
    )
    raw_tok = mock.Mock()
    with (
        mock.patch.dict(
            rollout._SAMPLER_BUILDERS,
            {"inprocess_vllm": mock.Mock(return_value=mock.Mock())},
        ),
        mock.patch.object(
            rollout, "_create_chat_parser", side_effect=AssertionError("unused")
        ),
        mock.patch.object(
            rollout.rollout_worker, "RolloutWorker"
        ) as worker_cls,
    ):
      rollout._create_rollout_worker(hp, "rollout-0", raw_tok)
    self.assertIs(worker_cls.call_args.kwargs["tokenizer"], raw_tok)
    self.assertIsNone(worker_cls.call_args.kwargs["chat_parser"])

  def test_main_rl_session_keeps_start_lazy_and_drains_once_on_error(self):
    rl_argv = [
        "openai_server_config.mode=rl_session",
        "openai_server_config.runner_name=my_runner",
        "weight_sync_config.in_flight_weight_updates=true",
        "data_module=my_task.data",
        "registry_module=my_task.registry",
    ]
    worker_service = mock.MagicMock(trajectory_store=None)
    worker_service.start = mock.AsyncMock()
    worker_service.start_openai_server = mock.AsyncMock()
    worker_service.stop_openai_server = mock.AsyncMock()
    worker_service.sampler.stop = mock.AsyncMock()
    _, serve_worker = self._run_main(rl_argv, worker_service)

    worker_service.start.assert_not_awaited()
    worker_service.start_openai_server.assert_not_awaited()
    serve_worker.assert_awaited_once()
    self.assertEqual(
        serve_worker.call_args.kwargs["extra_metadata"],
        {"trajectory_store_config": None},
    )

    # Port-bind error before `serve_worker`'s drain hook still drains once,
    # stopping the OpenAI HTTP server before worker/sampler teardown.
    drain_order: list[str] = []
    bind_worker = mock.MagicMock(trajectory_store=None)
    bind_worker.stop_openai_server = mock.AsyncMock(
        side_effect=lambda: drain_order.append("stop_openai_server")
    )
    bind_worker.stop.side_effect = lambda: drain_order.append("stop")
    bind_worker.sampler.stop = mock.AsyncMock(
        side_effect=lambda: drain_order.append("sampler_stop")
    )
    with self.assertRaisesRegex(OSError, "port in use"):
      self._run_main(
          rl_argv, bind_worker, serve_side_effect=OSError("port in use")
      )
    self.assertEqual(
        drain_order, ["stop_openai_server", "stop", "sampler_stop"]
    )

    # `SystemExit(1)` after `serve_worker` already called `drain_fn` does not
    # drain a second time.
    abort_worker = mock.MagicMock(trajectory_store=None)
    abort_worker.stop_openai_server = mock.AsyncMock()
    abort_worker.sampler.stop = mock.AsyncMock()

    async def _drain_then_exit(*args, **kwargs):
      del args
      await kwargs["drain_fn"]()
      raise SystemExit(1)

    with self.assertRaises(SystemExit):
      self._run_main(rl_argv, abort_worker, serve_side_effect=_drain_then_exit)
    abort_worker.stop.assert_called_once_with()
    abort_worker.stop_openai_server.assert_awaited_once_with()
    abort_worker.sampler.stop.assert_awaited_once_with()


if __name__ == "__main__":
  absltest.main()
