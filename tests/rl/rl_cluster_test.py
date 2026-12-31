# Copyright 2025 Google LLC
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

import contextlib
import functools
import math
import os
import os
import sys
import threading
import time
import types
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax import numpy as jnp
from jax.interpreters import pxla
import numpy as np
import optax
from transformers import tokenization_utils_base
from tunix.generate import mappings
from tunix.rl.infra.orchestrator import rl_engine_interface
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import mock_rollout
from tunix.rl import utils
from tunix.tests import test_common as tc
from tunix.trajectory import file_store
from tunix.trajectory import in_memory_store

# Some tests relying on vLLM cannot run in run_core environment.
is_run_core = os.environ.get('GITHUB_JOB') == 'run_core'

PreTrainedTokenizerBase = tokenization_utils_base.PreTrainedTokenizerBase
os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=4'

Mesh = jax.sharding.Mesh


def _dummy_export_fn(*args, **kwargs) -> None:
  """Provides a dummy export function for testing."""
  del args, kwargs


class RlEngineTest(parameterized.TestCase):

  def test_rl_cluster_alias(self):
    self.assertIs(rl_engine_lib.RLCluster, rl_engine_lib.RLEngine)

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    cls.num_cpus = int(os.environ.get('DEVICE_COUNTS', 4))
    tc.safe_set_n_cpu_devices(cls.num_cpus)
    print(f'Setting up test with {cls.num_cpus} CPU devices before JAX init')
    cls.device_count = jax.device_count()

  def test_model_loading_with_resharding(self):
    split_index = self.device_count // 2

    actor_mesh = Mesh(
        np.array(jax.devices()[:split_index]).reshape(split_index, 1),
        ('fsdp', 'tp'),
    )
    rollout_mesh = Mesh(
        np.array(jax.devices()[split_index:]).reshape(1, split_index),
        ('fsdp', 'tp'),
    )
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: actor_mesh,
            rl_engine_lib.Role.REFERENCE: actor_mesh,
            rl_engine_lib.Role.ROLLOUT: rollout_mesh,
        },
        rollout_engine='vanilla',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
            gradient_accumulation_steps=None,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            max_prompt_length=256,
            kv_cache_size=1024,
            data_type=jnp.bfloat16,
        ),
    )

    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    ref_model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )

    original_actor_mesh = utils.get_pytree_mesh_info(nnx.state(model))
    self.assertIsNone(original_actor_mesh)

    rl_engine = rl_engine_lib.RLEngine(
        actor=model,
        reference=ref_model,
        tokenizer=vocab,
        cluster_config=cluster_config,
    )
    trainer_actor_mesh = utils.get_pytree_mesh_info(
        nnx.state(rl_engine.actor_trainer.model)
    )
    self.assertEqual(trainer_actor_mesh, actor_mesh)

    rollout_actor_mesh = utils.get_pytree_mesh_info(
        nnx.state(rl_engine.rollout.model())
    )
    rollout_actor_data_type = jax.tree.leaves(
        nnx.state(rl_engine.rollout.model())
    )[0].dtype
    self.assertEqual(rollout_actor_mesh, rollout_mesh)
    self.assertEqual(rollout_actor_data_type, jnp.bfloat16)

    actor_data_type = jax.tree.leaves(nnx.state(rl_engine.actor_trainer.model))[
        0
    ].dtype
    self.assertEqual(actor_data_type, jnp.float32)

    ref_model_mesh = utils.get_pytree_mesh_info(
        nnx.state(rl_engine.inference_worker._models['reference'])
    )
    self.assertEqual(ref_model_mesh, actor_mesh)

  @parameterized.named_parameters(
      dict(
          testcase_name='2d_mesh_perf_v1_only',
          reshape_dims=(-1, 1),
          mesh_axes=('fsdp', 'tp'),
          export_fns_by_version={'v1': _dummy_export_fn},
          expected_perf_type=rl_engine_lib.perf_trace.PerfTracer,
          expected_perf_v2_type=rl_engine_lib.perf_tracer_v2.NoopTracer,
      ),
      dict(
          testcase_name='3d_mesh_perf_v1_only',
          reshape_dims=(1, -1, 1),
          mesh_axes=('data', 'fsdp', 'tp'),
          export_fns_by_version={'v1': _dummy_export_fn},
          expected_perf_type=rl_engine_lib.perf_trace.PerfTracer,
          expected_perf_v2_type=rl_engine_lib.perf_tracer_v2.NoopTracer,
      ),
      dict(
          testcase_name='2d_mesh_perf_v2_only',
          reshape_dims=(-1, 1),
          mesh_axes=('fsdp', 'tp'),
          export_fns_by_version={'v2': _dummy_export_fn},
          expected_perf_type=rl_engine_lib.perf_trace.NoopTracer,
          expected_perf_v2_type=rl_engine_lib.perf_tracer_v2.PerfTracer,
      ),
      dict(
          testcase_name='2d_mesh_both_v1_and_v2',
          reshape_dims=(-1, 1),
          mesh_axes=('fsdp', 'tp'),
          export_fns_by_version={
              'v1': _dummy_export_fn,
              'v2': _dummy_export_fn,
          },
          expected_perf_type=rl_engine_lib.perf_trace.PerfTracer,
          expected_perf_v2_type=rl_engine_lib.perf_tracer_v2.PerfTracer,
      ),
      dict(
          testcase_name='2d_mesh_no_perf',
          reshape_dims=(-1, 1),
          mesh_axes=('fsdp', 'tp'),
          export_fns_by_version={},
          expected_perf_type=rl_engine_lib.perf_trace.NoopTracer,
          expected_perf_v2_type=rl_engine_lib.perf_tracer_v2.NoopTracer,
      ),
  )
  def test_init_with_perf_config(
      self,
      *,
      reshape_dims,
      mesh_axes,
      export_fns_by_version,
      expected_perf_type,
      expected_perf_v2_type,
  ):
    mesh = Mesh(np.array(jax.devices()).reshape(*reshape_dims), mesh_axes)
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: mesh,
            rl_engine_lib.Role.REFERENCE: mesh,
            rl_engine_lib.Role.ROLLOUT: mesh,
        },
        rollout_engine='vanilla',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
            gradient_accumulation_steps=None,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            max_prompt_length=256,
            kv_cache_size=1024,
            data_type=jnp.bfloat16,
        ),
    )
    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    perf_config = rl_engine_lib.perf_metrics.PerfMetricsConfig(
        custom_export_fn=export_fns_by_version.get('v1'),
        custom_export_fn_v2=export_fns_by_version.get('v2'),
    )
    rl_engine = rl_engine_lib.RLEngine(
        actor=model,
        tokenizer=vocab,
        cluster_config=cluster_config,
        perf_config=perf_config,
    )
    self.assertIsInstance(rl_engine.perf, expected_perf_type)
    self.assertIsInstance(rl_engine.perf_v2, expected_perf_v2_type)

  def test_generate_with_chat_template(self):  # pylint: disable=g-doc-args
    mesh = Mesh(
        np.array(jax.devices()).reshape(self.device_count, 1), ('fsdp', 'tp')
    )
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: mesh,
            rl_engine_lib.Role.ROLLOUT: mesh,
        },
        rollout_engine='vanilla',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            critic_optimizer=None,
            eval_every_n_steps=1,
            max_steps=10,
            mini_batch_size=1,
            rollout_micro_batch_size=1,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            max_prompt_length=256,
            kv_cache_size=1024,
        ),
    )

    mock_tokenizer = mock.MagicMock(spec=PreTrainedTokenizerBase)
    mock_tokenizer.apply_chat_template.return_value = 'formatted prompt'
    mock_tokenizer.bos_id = 0
    mock_tokenizer.eos_id = 1
    mock_tokenizer.pad_id = 0

    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )

    rl_engine = rl_engine_lib.RLEngine(
        actor=model,
        tokenizer=mock_tokenizer,
        cluster_config=cluster_config,
    )

    expected_text = 'generated text'
    rl_engine.rollout.generate = mock.MagicMock(
        return_value=base_rollout.RolloutOutput(
            text=[expected_text],
            logits=np.zeros((1, 1, 1)),
            tokens=np.zeros((1, 1)),
            left_padded_prompt_tokens=np.zeros((1, 1)),
            logprobs=None,
            topk_token_ids=[np.array([[3, 4]], dtype=np.int32)],
            topk_logprobs=[np.array([[-0.2, -2.0]], dtype=np.float32)],
        )
    )

    messages = [[{'role': 'user', 'content': 'Hello'}]] * 2
    result = rl_engine.generate(
        prompts=messages,
        apply_chat_template=True,
        mode=rl_engine_lib.Mode.EVAL,
        micro_batch_size=1,
    )

    self.assertEqual(result.text[0], expected_text)
    self.assertLen(result.topk_token_ids, 2)
    np.testing.assert_array_equal(result.topk_token_ids[1], [[3, 4]])
    np.testing.assert_allclose(result.topk_logprobs[1], [[-0.2, -2.0]])
    mock_tokenizer.apply_chat_template.assert_any_call(
        messages[0],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    self.assertEqual(rl_engine.rollout.generate.call_count, 2)
    called_prompts = rl_engine.rollout.generate.call_args[0][0]
    self.assertEqual(called_prompts, ['formatted prompt'])

  def _create_test_rl_engine(
      self,
      rollout_engine: str,
      rollout_config: base_rollout.RolloutConfig,
      colocated: bool = False,
      checkpoint_root_directory: str | None = None,
  ) -> rl_engine_lib.RLEngine:
    split_index = self.device_count // 2
    actor_mesh = Mesh(
        np.array(jax.devices()[:split_index]).reshape(split_index, 1),
        ('fsdp', 'tp'),
    )
    rollout_mesh = Mesh(
        np.array(jax.devices()[split_index:]).reshape(1, split_index),
        ('fsdp', 'tp'),
    )
    if colocated:
      rollout_mesh = actor_mesh
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: actor_mesh,
            rl_engine_lib.Role.REFERENCE: actor_mesh,
            rl_engine_lib.Role.ROLLOUT: rollout_mesh,
        },
        rollout_engine=rollout_engine,
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
            gradient_accumulation_steps=None,
            checkpoint_root_directory=checkpoint_root_directory,
        ),
        rollout_config=rollout_config,
    )
    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    return rl_engine_lib.RLEngine(
        actor=model, tokenizer=vocab, cluster_config=cluster_config
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='enabled_by_default', gc_collect_after_weight_sync=True
      ),
      dict(testcase_name='disabled', gc_collect_after_weight_sync=False),
  )
  def test_sync_weights_gc_collect_after_weight_sync(
      self, gc_collect_after_weight_sync
  ):
    mesh = Mesh(np.array(jax.devices()).reshape(-1, 1), ('fsdp', 'tp'))
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: mesh,
            rl_engine_lib.Role.REFERENCE: mesh,
            rl_engine_lib.Role.ROLLOUT: mesh,
        },
        rollout_engine='vanilla',
        offload_to_cpu=False,
        gc_collect_after_weight_sync=gc_collect_after_weight_sync,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
            gradient_accumulation_steps=None,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            max_prompt_length=256,
            kv_cache_size=1024,
            data_type=jnp.bfloat16,
        ),
    )
    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    rl_engine = rl_engine_lib.RLEngine(
        actor=model, tokenizer=vocab, cluster_config=cluster_config
    )
    with mock.patch.object(rl_engine_lib.gc, 'collect') as mock_collect:
      rl_engine.sync_weights()
    self.assertEqual(mock_collect.called, gc_collect_after_weight_sync)

  def test_sync_weights_can_leave_the_global_step(self):
    rl_engine = self._create_test_rl_engine(
        'vanilla',
        base_rollout.RolloutConfig(
            max_tokens_to_generate=10, max_prompt_length=256, kv_cache_size=1024
        ),
        colocated=True,
    )
    rl_engine.sync_weights(increment_global_steps=False)
    self.assertEqual(rl_engine.global_steps, 0)
    rl_engine.sync_weights()
    self.assertEqual(rl_engine.global_steps, 1)

  def test_init_syncs_restored_actor_weights_to_a_rollout_copy(self):
    # One mesh: on CPU, sync_weights' transfer guard rejects cross-mesh copies.
    # The rollout then shares the actor's weights, so pretend it holds a copy,
    # like vLLM or a vanilla rollout on another mesh.
    self.enter_context(
        mock.patch.object(
            rl_engine_lib.rl_utils, 'is_sharing_weights', return_value=False
        )
    )
    sync = self.enter_context(
        mock.patch.object(
            rl_engine_lib.RLEngine,
            'sync_weights',
            autospec=True,
            side_effect=rl_engine_lib.RLEngine.sync_weights,
        )
    )
    rollout_config = base_rollout.RolloutConfig(
        max_tokens_to_generate=10, max_prompt_length=256, kv_cache_size=1024
    )
    root = self.create_tempdir().full_path
    rl_engine = self._create_test_rl_engine(
        'vanilla',
        rollout_config,
        colocated=True,
        checkpoint_root_directory=root,
    )
    # Nothing was restored, so the rollout already has the actor's weights.
    sync.assert_not_called()
    trainer = rl_engine.actor_trainer
    trained = jax.tree.map(
        lambda x: x + 1.0, nnx.state(trainer.model, nnx.Param)
    )
    nnx.update(trainer.model, trained)
    trainer.checkpoint_manager.save(1, trainer.model, force=True)
    # Closing waits for the save.
    trainer.checkpoint_manager.close()

    # The rollout is built from the actor before the trainer restores it.
    rl_engine = self._create_test_rl_engine(
        'vanilla',
        rollout_config,
        colocated=True,
        checkpoint_root_directory=root,
    )

    sync.assert_called_once_with(rl_engine, increment_global_steps=False)
    jax.tree.map_with_path(
        tc.assert_close,
        trained,
        nnx.state(rl_engine.rollout.model(), nnx.Param),
    )

  @parameterized.parameters('invalid_engine', 'sglang_jax')
  def test_init_engine_invalid_engine_string(self, engine):
    with self.assertRaisesRegex(
        ValueError, '`cluster_config.rollout_engine` should be one of'
    ):
      self._create_test_rl_engine(engine, base_rollout.RolloutConfig())

  @parameterized.parameters('vanilla', 'vanilla_v2', 'vllm')
  def test_init_rollout_engine_missing_config_raises_error(self, engine):
    with self.assertRaisesRegex(
        ValueError, '`cluster_config.rollout_config` cannot be None.'
    ):
      self._create_test_rl_engine(engine, None)

  @parameterized.parameters('vanilla', 'vanilla_v2', 'vllm')
  def test_init_rollout_engine_empty_dict_config_raises_error(self, engine):
    with self.assertRaisesRegex(
        ValueError,
        'Rollout config is a dict but missing a train config.',
    ):
      self._create_test_rl_engine(engine, {})

  @parameterized.named_parameters(
      dict(
          testcase_name='single_config',
          rollout_config=base_rollout.RolloutConfig(
              max_tokens_to_generate=10,
              kv_cache_size=1024,
              data_type=jnp.bfloat16,
          ),
          expected_cache_size=1024,
      ),
      dict(
          testcase_name='dict_config',
          rollout_config={
              rl_engine_lib.Mode.TRAIN: base_rollout.RolloutConfig(
                  max_tokens_to_generate=10,
                  kv_cache_size=1024,
                  data_type=jnp.bfloat16,
              ),
              rl_engine_lib.Mode.EVAL: base_rollout.RolloutConfig(
                  max_tokens_to_generate=10,
                  kv_cache_size=2048,
                  data_type=jnp.bfloat16,
              ),
          },
          expected_cache_size=2048,
      ),
  )
  @mock.patch.object(
      rl_engine_lib.vanilla_rollout, 'VanillaRollout', autospec=True
  )
  def test_init_vanilla_rollout_engine(
      self, mock_vanilla_cls, rollout_config, expected_cache_size
  ):
    rl_engine = self._create_test_rl_engine('vanilla', rollout_config)

    mock_vanilla_cls.assert_called_once()
    self.assertEqual(rl_engine.rollout, mock_vanilla_cls.return_value)
    called_kwargs = mock_vanilla_cls.call_args.kwargs
    self.assertIsInstance(
        called_kwargs['cache_config_or_size'], base_rollout.CacheConfig
    )
    self.assertEqual(
        called_kwargs['cache_config_or_size'].cache_size, expected_cache_size
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='single_config',
          rollout_config=base_rollout.RolloutConfig(
              max_tokens_to_generate=10, max_prompt_length=32
          ),
          expected_max_model_len=42,
      ),
      dict(
          testcase_name='dict_config',
          rollout_config={
              rl_engine_lib.Mode.TRAIN: base_rollout.RolloutConfig(
                  max_tokens_to_generate=10, max_prompt_length=32
              ),
              rl_engine_lib.Mode.EVAL: base_rollout.RolloutConfig(
                  max_tokens_to_generate=20, max_prompt_length=64
              ),
          },
          expected_max_model_len=84,
      ),
  )
  @mock.patch.object(
      rl_engine_lib.vanilla_rollout_v2, 'VanillaRollout', autospec=True
  )
  def test_init_vanilla_v2_rollout_engine(
      self, mock_vanilla_cls, rollout_config, expected_max_model_len
  ):
    rl_engine = self._create_test_rl_engine('vanilla_v2', rollout_config)

    mock_vanilla_cls.assert_called_once()
    self.assertEqual(rl_engine.rollout, mock_vanilla_cls.return_value)
    called_kwargs = mock_vanilla_cls.call_args.kwargs
    # The engine is built from the train config.
    self.assertEqual(called_kwargs['rollout_config'].max_tokens_to_generate, 10)
    self.assertEqual(called_kwargs['max_model_len'], expected_max_model_len)
    self.assertEqual(
        called_kwargs['mesh'], rl_engine.r2m[rl_engine_lib.Role.ROLLOUT]
    )

  def test_init_vanilla_rollout_engine_missing_model_config(self):
    split_index = self.device_count // 2
    actor_mesh = Mesh(
        np.array(jax.devices()[:split_index]).reshape(split_index, 1),
        ('fsdp', 'tp'),
    )
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: actor_mesh,
            rl_engine_lib.Role.REFERENCE: actor_mesh,
            rl_engine_lib.Role.ROLLOUT: actor_mesh,
        },
        rollout_engine='vanilla',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
        ),
        rollout_config=base_rollout.RolloutConfig(),
    )

    # A dummy model without config
    class DummyModel(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(jnp.zeros((1,)))

    with self.assertRaisesRegex(
        ValueError, '`self.rollout_actor` must have a config attribute.'
    ):
      rl_engine_lib.RLEngine(
          actor=DummyModel(),
          tokenizer=tc.MockVocab(),
          cluster_config=cluster_config,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='single_config',
          rollout_config=base_rollout.RolloutConfig(
              max_tokens_to_generate=10, kv_cache_size=1024
          ),
          expected_train_config=base_rollout.RolloutConfig(
              max_tokens_to_generate=10, kv_cache_size=1024
          ),
      ),
      dict(
          testcase_name='dict_config',
          rollout_config={
              rl_engine_lib.Mode.TRAIN: base_rollout.RolloutConfig(
                  max_tokens_to_generate=10, kv_cache_size=1024
              ),
              rl_engine_lib.Mode.EVAL: base_rollout.RolloutConfig(
                  max_tokens_to_generate=20, kv_cache_size=2048
              ),
          },
          expected_train_config=base_rollout.RolloutConfig(
              max_tokens_to_generate=10, kv_cache_size=1024
          ),
      ),
  )
  def test_init_mock_rollout_engine(
      self,
      rollout_config,
      expected_train_config,
  ):
    with mock.patch.object(
        mock_rollout.MockRollout, '__init__', autospec=True, return_value=None
    ) as mock_init:
      rl_engine = self._create_test_rl_engine(
          mock_rollout.MockRollout, rollout_config
      )

      mock_init.assert_called_once()
      self.assertIsInstance(rl_engine.rollout, mock_rollout.MockRollout)
      called_kwargs = mock_init.call_args.kwargs
      self.assertEqual(called_kwargs['rollout_config'], expected_train_config)

  @parameterized.named_parameters(
      dict(
          testcase_name='single_config',
          rollout_config=base_rollout.RolloutConfig(
              max_tokens_to_generate=10,
              kv_cache_size=1024,
              rollout_vllm_model_version='dummy_version',
          ),
          expected_train_config=base_rollout.RolloutConfig(
              max_tokens_to_generate=10,
              kv_cache_size=1024,
              rollout_vllm_model_version='dummy_version',
          ),
          expected_cache_size=1024,
      ),
      dict(
          testcase_name='dict_config',
          rollout_config={
              rl_engine_lib.Mode.TRAIN: base_rollout.RolloutConfig(
                  max_tokens_to_generate=10,
                  kv_cache_size=1024,
                  rollout_vllm_model_version='dummy_version',
              ),
              rl_engine_lib.Mode.EVAL: base_rollout.RolloutConfig(
                  max_tokens_to_generate=20,
                  kv_cache_size=2048,
                  rollout_vllm_model_version='dummy_version',
              ),
          },
          expected_train_config=base_rollout.RolloutConfig(
              max_tokens_to_generate=10,
              kv_cache_size=1024,
              rollout_vllm_model_version='dummy_version',
          ),
          expected_cache_size=2048,
      ),
  )
  @unittest.skipIf(is_run_core, 'Skipping in run_core')
  def test_init_vllm_rollout_engine(
      self,
      rollout_config,
      expected_train_config,
      expected_cache_size,
  ):

    from tunix.rl.rollout import vllm_rollout

    with mock.patch.object(
        vllm_rollout, 'VllmRollout', autospec=True
    ) as mock_vllm_cls:
      rl_engine = self._create_test_rl_engine('vllm', rollout_config)

      mock_vllm_cls.assert_called_once()
      self.assertEqual(rl_engine.rollout, mock_vllm_cls.return_value)
      called_kwargs = mock_vllm_cls.call_args.kwargs
      self.assertEqual(called_kwargs['rollout_config'], expected_train_config)
      self.assertEqual(
          called_kwargs['cache_config_or_size'], expected_cache_size
      )
      self.assertIn('mesh', called_kwargs)

  @unittest.skipIf(is_run_core, 'Skipping in run_core')
  def test_init_vllm_rollout_engine_missing_version_raises(self):
    rollout_config = base_rollout.RolloutConfig(
        rollout_vllm_model_version=None,
    )
    with self.assertRaisesRegex(
        ValueError, 'Rollout vllm model version or path is missing!'
    ):
      self._create_test_rl_engine('vllm', rollout_config)

  def test_init_engine_unsupported_engine_type(self):
    class InvalidEngine:
      pass

    with self.assertRaisesRegex(
        NotImplementedError, 'Rollout engine .* not supported'
    ):
      self._create_test_rl_engine(InvalidEngine, base_rollout.RolloutConfig())

  def test_user_defined_rollout_engine_class(self):
    class CustomRolloutEngine(base_rollout.BaseRollout):

      def __init__(self, my_arg: int = 0, **kwargs):
        self.my_arg = my_arg
        self.config = kwargs['rollout_config']

      def generate(
          self,
          prompts: list[str],
          rollout_config: base_rollout.RolloutConfig,
          **kwargs,
      ) -> base_rollout.RolloutOutput:
        return base_rollout.RolloutOutput(
            text=['generated text'],
            logits=np.zeros((1, 1, 1)),
            tokens=np.zeros((1, 1)),
            left_padded_prompt_tokens=np.zeros((1, 1)),
            logprobs=None,
        )

      def eos_id(self) -> int:
        return 1

      def pad_id(self) -> int:
        return 0

      def get_per_token_logps(
          self,
          prompt_tokens: jax.Array,
          completion_tokens: jax.Array,
          completion_mask: jax.Array | None = None,
      ) -> jax.Array:
        return jax.nn.log_softmax(prompt_tokens)

      def model(self) -> nnx.Module:
        pass

      def update_params(self, params, filter_types):
        pass

      @property
      def mesh(self):
        return Mesh(
            np.array(jax.devices()[:1]).reshape(1, 1),
            ('fsdp', 'tp'),
        )

    split_index = self.device_count // 2

    actor_mesh = Mesh(
        np.array(jax.devices()[:split_index]).reshape(split_index, 1),
        ('fsdp', 'tp'),
    )
    rollout_mesh = Mesh(
        np.array(jax.devices()[split_index:]).reshape(1, split_index),
        ('fsdp', 'tp'),
    )

    def create_cluster_config(rollout_engine):
      return rl_engine_lib.ClusterConfig(
          role_to_mesh={
              rl_engine_lib.Role.ACTOR: actor_mesh,
              rl_engine_lib.Role.REFERENCE: actor_mesh,
              rl_engine_lib.Role.ROLLOUT: rollout_mesh,
          },
          rollout_engine=rollout_engine,
          offload_to_cpu=False,
          training_config=rl_engine_lib.RLTrainingConfig(
              actor_optimizer=optax.sgd(1e-3),
              eval_every_n_steps=1,
              max_steps=10,
              gradient_accumulation_steps=None,
          ),
          rollout_config=base_rollout.RolloutConfig(
              max_tokens_to_generate=10,
              max_prompt_length=256,
              kv_cache_size=1024,
              data_type=jnp.bfloat16,
              rollout_mapping_config=mappings.MappingConfig.build(
                  mapping_obj={
                      'to_hf_mappings': None,
                      'lora_to_hf_mappings': None,
                      'to_hf_hook_fns': None,
                      'to_hf_transpose_keys': None,
                  },
                  model=None,
                  backend=None,
              ),
          ),
      )

    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    ref_model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )

    original_actor_mesh = utils.get_pytree_mesh_info(nnx.state(model))
    self.assertIsNone(original_actor_mesh)

    # 1. partial type
    MyCustomizedRolloutEngine = functools.partial(CustomRolloutEngine, my_arg=1)  # pylint: disable=invalid-name
    cluster_config = create_cluster_config(MyCustomizedRolloutEngine)

    rl_engine = rl_engine_lib.RLEngine(
        actor=model,
        reference=ref_model,
        tokenizer=vocab,
        cluster_config=cluster_config,
    )
    self.assertIsInstance(rl_engine.rollout, CustomRolloutEngine)
    self.assertEqual(rl_engine.rollout.my_arg, 1)
    self.assertEqual(rl_engine.rollout.config, cluster_config.rollout_config)

    # 2. class type
    cluster_config = create_cluster_config(CustomRolloutEngine)
    rl_engine = rl_engine_lib.RLEngine(
        actor=model,
        reference=ref_model,
        tokenizer=vocab,
        cluster_config=cluster_config,
    )
    self.assertIsInstance(rl_engine.rollout, CustomRolloutEngine)
    self.assertEqual(rl_engine.rollout.my_arg, 0)
    self.assertEqual(rl_engine.rollout.config, cluster_config.rollout_config)
    self.assertEqual(
        rl_engine.r2m[rl_engine_lib.Role.ROLLOUT], rl_engine.rollout.mesh
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='no_rule',
          role_to_logical_axis_rules=None,
          expected_logical_axis_rules=(),
      ),
      dict(
          testcase_name='missing_role',
          role_to_logical_axis_rules={
              rl_engine_lib.Role.ACTOR: ['fsdp'],
          },
          expected_logical_axis_rules=(),
      ),
      dict(
          testcase_name='with_rule',
          role_to_logical_axis_rules={
              rl_engine_lib.Role.REFERENCE: ['fsdp'],
          },
          expected_logical_axis_rules=['fsdp'],
      ),
  )
  def test_logical_axis_rules_cm(
      self, role_to_logical_axis_rules, expected_logical_axis_rules
  ):
    mesh = Mesh(np.array(jax.devices()).reshape(1, -1), ('fsdp', 'tp'))
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: mesh,
            rl_engine_lib.Role.REFERENCE: mesh,
            rl_engine_lib.Role.ROLLOUT: mesh,
        },
        role_to_logical_axis_rule=role_to_logical_axis_rules,
        rollout_engine='vanilla',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
            gradient_accumulation_steps=None,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            max_prompt_length=256,
            kv_cache_size=1024,
            data_type=jnp.bfloat16,
        ),
    )
    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    ref_model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    rl_engine = rl_engine_lib.RLEngine(
        actor=model,
        reference=ref_model,
        tokenizer=vocab,
        cluster_config=cluster_config,
    )

    invoked = False

    def mock_fn(*args, **kwargs):  # pylint: disable=unused-argument
      nonlocal invoked
      invoked = True
      self.assertEqual(
          nn_partitioning.get_axis_rules(), expected_logical_axis_rules
      )
      return jnp.zeros((1, 1))

    self.assertEqual(nn_partitioning.get_axis_rules(), ())

    old_fn = rl_engine.inference_worker.get_ref_per_token_logps
    try:
      rl_engine.inference_worker.get_ref_per_token_logps = mock_fn
      rl_engine.get_ref_per_token_logps(
          prompt_tokens=jnp.zeros((1, 1)),
          completion_tokens=jnp.zeros((1, 1)),
          pad_id=0,
          eos_id=1,
          micro_batch_size=1,
      )
    finally:
      rl_engine.inference_worker.get_ref_per_token_logps = old_fn

    self.assertTrue(invoked)
    self.assertEqual(nn_partitioning.get_axis_rules(), ())

  def test_generic_role_primitives_delegate_to_shorthands(self):
    actor_mesh = Mesh(
        np.array(jax.devices()[: self.device_count]).reshape(
            self.device_count, 1
        ),
        ('fsdp', 'tp'),
    )
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: actor_mesh,
            rl_engine_lib.Role.REFERENCE: actor_mesh,
            rl_engine_lib.Role.ROLLOUT: actor_mesh,
        },
        rollout_engine='vanilla',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
            gradient_accumulation_steps=None,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            max_prompt_length=256,
            kv_cache_size=1024,
            data_type=jnp.bfloat16,
        ),
    )
    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    rl_engine = rl_engine_lib.RLEngine(
        actor=model,
        reference=model,
        tokenizer=vocab,
        cluster_config=cluster_config,
    )

    with self.subTest('update_actor'):
      with mock.patch.object(
          rl_engine, 'update_actor'
      ) as mock_update_actor:
        rl_engine.train(
            rl_engine_lib.Role.ACTOR, 'train_ds', 'eval_ds', skip_jit=True
        )
        mock_update_actor.assert_called_once_with(
            'train_ds', 'eval_ds', skip_jit=True
        )

    with self.subTest('update_critic'):
      with mock.patch.object(
          rl_engine, 'update_critic'
      ) as mock_update_critic:
        rl_engine.train(
            rl_engine_lib.Role.CRITIC, 'train_ds', 'eval_ds', skip_jit=False
        )
        mock_update_critic.assert_called_once_with(
            'train_ds', 'eval_ds', skip_jit=False
        )

    with self.subTest('update_unsupported_role'):
      with self.assertRaises(ValueError):
        rl_engine.train(
            rl_engine_lib.Role.REFERENCE, 'train_ds', 'eval_ds'
        )

    with self.subTest('per_token_logps_reference'):
      with mock.patch.object(
          rl_engine, 'get_ref_per_token_logps', return_value='ref_logps'
      ) as mock_ref_logps:
        res_ref = rl_engine.per_token_logps(
            rl_engine_lib.Role.REFERENCE,
            prompt_tokens='p',
            completion_tokens='c',
            pad_id=0,
            eos_id=1,
            segment_ids='s',
        )
        self.assertEqual(res_ref, 'ref_logps')
        mock_ref_logps.assert_called_once_with(
            prompt_tokens='p',
            completion_tokens='c',
            pad_id=0,
            eos_id=1,
            micro_batch_size=None,
            segment_ids='s',
        )

    with self.subTest('per_token_logps_actor'):
      with mock.patch.object(
          rl_engine, 'get_actor_per_token_logps', return_value='actor_logps'
      ) as mock_actor_logps:
        res_actor = rl_engine.per_token_logps(
            rl_engine_lib.Role.ACTOR,
            prompt_tokens='p',
            completion_tokens='c',
            pad_id=0,
            eos_id=1,
            segment_ids='s',
        )
        self.assertEqual(res_actor, 'actor_logps')
        mock_actor_logps.assert_called_once_with(
            prompt_tokens='p',
            completion_tokens='c',
            pad_id=0,
            eos_id=1,
            micro_batch_size=None,
            segment_ids='s',
        )

    with self.subTest('per_token_logps_unsupported_role'):
      with self.assertRaises(ValueError):
        rl_engine.per_token_logps(
            rl_engine_lib.Role.CRITIC,
            prompt_tokens='p',
            completion_tokens='c',
            pad_id=0,
            eos_id=1,
        )

  def test_profiler_lifecycle_in_engine(self):
    rl_engine = self._create_test_rl_engine(
        'vanilla',
        base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            kv_cache_size=1024,
            data_type=jnp.bfloat16,
        ),
    )
    rl_engine.profiler = mock.MagicMock()

    # 1. Verify update_actor profiler calls.
    with mock.patch.object(rl_engine.actor_trainer, 'train'):
      rl_engine.update_actor('dummy_train_ds', 'dummy_eval_ds')
    rl_engine.profiler.maybe_activate.assert_called_once_with(
        rl_engine_lib.Role.ACTOR.value
    )
    rl_engine.profiler.maybe_deactivate.assert_called_once_with(
        rl_engine_lib.Role.ACTOR.value,
        future_output=rl_engine.actor_trainer.model,
    )

    # 2. Verify generate profiler calls.
    rl_engine.profiler.reset_mock()
    rl_engine.generate(['test prompt'])
    rl_engine.profiler.maybe_activate.assert_called_once_with(
        rl_engine_lib.Role.ROLLOUT.value
    )
    rl_engine.profiler.maybe_deactivate.assert_called_once_with(
        rl_engine_lib.Role.ROLLOUT.value,
        future_output=mock.ANY,
    )

    # 3. Verify eval_actor profiler calls.
    rl_engine.profiler.reset_mock()
    with mock.patch.object(
        rl_engine.actor_trainer, '_run_eval', return_value={'loss': 0.1}
    ):
      rl_engine.eval_actor(['dummy_eval_ds'])
    rl_engine.profiler.maybe_activate.assert_called_once_with(
        rl_engine_lib.Role.ACTOR.value
    )
    rl_engine.profiler.maybe_deactivate.assert_called_once_with(
        rl_engine_lib.Role.ACTOR.value,
        future_output=rl_engine.actor_trainer.model,
    )

    # 4. Verify close calls profiler.close().
    rl_engine.close()
    rl_engine.profiler.close.assert_called_once()

  def test_profiler_deactivation_on_update_actor_failure(self):
    rl_engine = self._create_test_rl_engine(
        'vanilla',
        base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            kv_cache_size=1024,
            data_type=jnp.bfloat16,
        ),
    )
    rl_engine.profiler = mock.MagicMock()

    with mock.patch.object(
        rl_engine.actor_trainer,
        'train',
        side_effect=RuntimeError('train crash'),
    ):
      with self.assertRaisesRegex(RuntimeError, 'train crash'):
        rl_engine.update_actor('dummy_train_ds', 'dummy_eval_ds')

    rl_engine.profiler.maybe_activate.assert_called_once_with(
        rl_engine_lib.Role.ACTOR.value
    )
    rl_engine.profiler.maybe_deactivate.assert_called_once_with(
        rl_engine_lib.Role.ACTOR.value,
        future_output=rl_engine.actor_trainer.model,
    )

  def test_profiler_deactivation_on_generate_failure(self):
    rl_engine = self._create_test_rl_engine(
        'vanilla',
        base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            kv_cache_size=1024,
            data_type=jnp.bfloat16,
        ),
    )
    rl_engine.profiler = mock.MagicMock()

    with mock.patch.object(
        rl_engine.rollout, 'generate', side_effect=RuntimeError('rollout crash')
    ):
      with self.assertRaisesRegex(RuntimeError, 'rollout crash'):
        rl_engine.generate(['test prompt'])

    rl_engine.profiler.maybe_activate.assert_called_once_with(
        rl_engine_lib.Role.ROLLOUT.value
    )
    # When generation crashes, outputs is None, so future_output is None.
    rl_engine.profiler.maybe_deactivate.assert_called_once_with(
        rl_engine_lib.Role.ROLLOUT.value,
        future_output=None,
    )

  def test_profiler_deactivation_on_eval_actor_failure(self):
    rl_engine = self._create_test_rl_engine(
        'vanilla',
        base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            kv_cache_size=1024,
            data_type=jnp.bfloat16,
        ),
    )
    rl_engine.profiler = mock.MagicMock()

    with mock.patch.object(
        rl_engine.actor_trainer,
        '_run_eval',
        side_effect=RuntimeError('eval crash'),
    ):
      with self.assertRaisesRegex(RuntimeError, 'eval crash'):
        rl_engine.eval_actor(['dummy_eval_ds'])

    rl_engine.profiler.maybe_activate.assert_called_once_with(
        rl_engine_lib.Role.ACTOR.value
    )
    rl_engine.profiler.maybe_deactivate.assert_called_once_with(
        rl_engine_lib.Role.ACTOR.value,
        future_output=rl_engine.actor_trainer.model,
    )

  def test_close_calls_profiler_close(self):
    rl_engine = self._create_test_rl_engine(
        'vanilla',
        base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            kv_cache_size=1024,
            data_type=jnp.bfloat16,
        ),
    )
    rl_engine.profiler = mock.MagicMock()
    rl_engine.close()
    rl_engine.profiler.close.assert_called_once()

  def test_is_colocated_and_release_rollout_for_training(self):
    if self.device_count < 2:
      self.skipTest('Requires at least 2 devices.')
    devices = np.array(jax.devices()[:2])
    actor_mesh = Mesh(devices.reshape(2, 1), ('fsdp', 'tp'))
    colocated_rollout_mesh = Mesh(devices.reshape(1, 2), ('fsdp', 'tp'))
    disjoint_mesh_a = Mesh(devices[:1].reshape(1, 1), ('fsdp', 'tp'))
    disjoint_mesh_b = Mesh(devices[1:2].reshape(1, 1), ('fsdp', 'tp'))

    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: actor_mesh,
            rl_engine_lib.Role.REFERENCE: actor_mesh,
            rl_engine_lib.Role.ROLLOUT: colocated_rollout_mesh,
        },
        rollout_engine='vanilla',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
            gradient_accumulation_steps=None,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            max_prompt_length=256,
            kv_cache_size=1024,
            data_type=jnp.bfloat16,
        ),
    )
    rl_engine = rl_engine_lib.RLEngine(
        actor=model,
        reference=model,
        tokenizer=vocab,
        cluster_config=cluster_config,
    )
    self.assertTrue(
        rl_engine.is_colocated(
            rl_engine_lib.Role.ACTOR, rl_engine_lib.Role.ROLLOUT
        )
    )
    rl_engine.r2m[rl_engine_lib.Role.ACTOR] = disjoint_mesh_a
    rl_engine.r2m[rl_engine_lib.Role.ROLLOUT] = disjoint_mesh_b
    self.assertFalse(
        rl_engine.is_colocated(
            rl_engine_lib.Role.ACTOR, rl_engine_lib.Role.ROLLOUT
        )
    )
    rl_engine.r2m[rl_engine_lib.Role.ACTOR] = actor_mesh
    rl_engine.r2m[rl_engine_lib.Role.ROLLOUT] = colocated_rollout_mesh

    with (
        mock.patch.object(
            rl_engine.rollout, 'release_for_training'
        ) as mock_release,
        mock.patch.object(
            rl_engine.rollout, 'restore_after_training'
        ) as mock_restore,
        mock.patch.object(
            rl_engine.rollout, 'update_params'
        ) as mock_update_params,
    ):
      rl_engine.release_rollout_for_training()
      mock_release.assert_called_once()
      self.assertTrue(mock_release.call_args.kwargs['free_weights'])
      self.assertTrue(rl_engine._rollout_released_for_training)

      rl_engine.sync_weights()
      mock_update_params.assert_called_once()
      mock_restore.assert_called_once()
      self.assertFalse(rl_engine._rollout_released_for_training)

  def test_colocated_vanilla_v2_actor_and_rollout_swap_weights_in_place(self):
    if self.device_count < 2:
      self.skipTest('Requires at least 2 devices.')
    devices = np.array(jax.devices()[:2])
    actor_mesh = Mesh(devices.reshape(2, 1), ('fsdp', 'tp'))
    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    fsdp_sharding = jax.sharding.NamedSharding(
        actor_mesh, jax.sharding.PartitionSpec('fsdp', 'tp')
    )
    model.lm_head.kernel = nnx.Param(
        jax.device_put(model.lm_head.kernel.value, fsdp_sharding),
        out_sharding=('fsdp', 'tp'),
    )
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: actor_mesh,
            rl_engine_lib.Role.REFERENCE: actor_mesh,
            rl_engine_lib.Role.ROLLOUT: actor_mesh,
        },
        rollout_engine='vanilla_v2',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
            gradient_accumulation_steps=None,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            max_prompt_length=256,
            kv_cache_size=1024,
            data_type=jnp.float32,
        ),
    )
    with mock.patch.object(
        rl_engine_lib.vanilla_rollout_v2,
        'VanillaRollout',
        autospec=True,
    ) as mock_vanilla_cls:
      rollout_instance = mock_vanilla_cls.return_value

      def _init_rollout(rollout_actor, *args, **kwargs):
        del args, kwargs
        rollout_instance.model.return_value = rollout_actor
        return rollout_instance

      mock_vanilla_cls.side_effect = _init_rollout
      rl_engine = rl_engine_lib.RLEngine(
          actor=model,
          reference=model,
          tokenizer=vocab,
          cluster_config=cluster_config,
      )

    rollout_mesh = Mesh(devices.reshape(2, 1), ('dp', 'tp'))
    self.assertEqual(
        rl_engine._physical_r2m[rl_engine_lib.Role.ROLLOUT], actor_mesh
    )
    self.assertEqual(rl_engine.r2m[rl_engine_lib.Role.ROLLOUT], rollout_mesh)
    self.assertNotIn(
        rl_engine_lib.Role.ROLLOUT,
        rl_engine._backbone_sharing_map[rl_engine_lib.Role.ACTOR],
    )
    self.assertIs(
        rl_engine._weight_placement, rl_engine_lib.WeightPlacement.SWAPPED
    )
    self.assertFalse(rl_engine._rollout_released_for_training)
    rollout_kernel = rollout_instance.model.return_value.lm_head.kernel.value
    self.assertEqual(
        rollout_kernel.sharding,
        jax.sharding.NamedSharding(
            rollout_mesh, jax.sharding.PartitionSpec(None, 'tp')
        ),
    )

    # Only one copy of the weights is live: the actor's was donated.
    self.assertTrue(
        rl_engine.actor_trainer.model.lm_head.kernel.value.is_deleted()
    )

    def _update_rollout_model(new_params, filter_types=None):
      del filter_types
      nnx.update(rollout_instance.model.return_value, new_params)

    rollout_instance.update_params.side_effect = _update_rollout_model

    rl_engine.release_rollout_for_training()
    rollout_instance.release_for_training.assert_called_once_with(
        free_weights=False
    )
    self.assertTrue(rl_engine._rollout_released_for_training)
    actor_kernel = rl_engine.actor_trainer.model.lm_head.kernel.value
    self.assertFalse(actor_kernel.is_deleted())
    self.assertEqual(actor_kernel.sharding, fsdp_sharding)
    # The rollout kernel is not checked: on CPU, sharding a replicated array
    # can slice its buffers without copying, so they stay alive.

    rl_engine.sync_weights()
    self.assertTrue(actor_kernel.is_deleted())
    rollout_instance.update_params.assert_called_once()
    self.assertLen(rollout_instance.update_params.call_args.args, 1)
    synced_kernel = rollout_instance.update_params.call_args.args[0]['lm_head'][
        'kernel'
    ].value
    self.assertFalse(synced_kernel.is_deleted())
    self.assertEqual(
        synced_kernel.sharding,
        jax.sharding.NamedSharding(
            rollout_mesh, jax.sharding.PartitionSpec(None, 'tp')
        ),
    )
    self.assertEqual(rollout_instance.restore_after_training.call_count, 1)
    self.assertFalse(rl_engine._rollout_released_for_training)

    # Calling sync_weights() again while weights are already on rollout must
    # not crash on deleted actor buffers.
    rl_engine.sync_weights()
    self.assertEqual(rollout_instance.update_params.call_count, 1)
    self.assertEqual(rollout_instance.restore_after_training.call_count, 2)

    # A second swap reshards onto the shardings of the deleted buffers again.
    rl_engine.release_rollout_for_training()
    actor_kernel = rl_engine.actor_trainer.model.lm_head.kernel.value
    self.assertFalse(actor_kernel.is_deleted())
    self.assertEqual(actor_kernel.sharding, fsdp_sharding)
    rl_engine.sync_weights()
    synced_kernel = rollout_instance.update_params.call_args.args[0]['lm_head'][
        'kernel'
    ].value
    self.assertFalse(synced_kernel.is_deleted())
    self.assertEqual(
        synced_kernel.sharding,
        jax.sharding.NamedSharding(
            rollout_mesh, jax.sharding.PartitionSpec(None, 'tp')
        ),
    )

    # Closing after sync_weights() must stop the rollout driver first, then
    # swap weights back onto actor_trainer before actor_trainer.close() runs.
    teardown_order = []
    closed_with_live_actor = []
    orig_trainer_close = rl_engine.actor_trainer.close
    rollout_instance.close.side_effect = lambda: teardown_order.append(
        'rollout.close'
    )
    rollout_instance.release_for_training.side_effect = (
        lambda **kw: teardown_order.append('rollout.release_for_training')
    )

    def _recording_trainer_close():
      teardown_order.append('actor_trainer.close')
      closed_with_live_actor.append(
          not rl_engine.actor_trainer.model.lm_head.kernel.value.is_deleted()
      )
      orig_trainer_close()

    with mock.patch.object(
        rl_engine.actor_trainer, 'close', side_effect=_recording_trainer_close
    ):
      rl_engine.close()

    self.assertEqual(
        teardown_order,
        [
            'rollout.close',
            'rollout.release_for_training',
            'actor_trainer.close',
        ],
    )
    self.assertEqual(closed_with_live_actor, [True])
    self.assertFalse(
        rl_engine.actor_trainer.model.lm_head.kernel.value.is_deleted()
    )
    rollout_instance.close.assert_called_once()

  def test_colocated_vanilla_v2_reshaped_rollout_mesh_uses_swapped_placement(
      self,
  ):
    if self.device_count < 2:
      self.skipTest('Requires at least 2 devices.')
    devices = np.array(jax.devices()[:2])
    actor_mesh = Mesh(devices.reshape(2, 1), ('fsdp', 'tp'))
    distinct_rollout_mesh = Mesh(devices.reshape(1, 2), ('dp', 'tp'))
    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: actor_mesh,
            rl_engine_lib.Role.REFERENCE: actor_mesh,
            rl_engine_lib.Role.ROLLOUT: distinct_rollout_mesh,
        },
        rollout_engine='vanilla_v2',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            max_prompt_length=256,
            kv_cache_size=1024,
            data_type=jnp.float32,
        ),
    )
    with mock.patch.object(
        rl_engine_lib.vanilla_rollout_v2,
        'VanillaRollout',
        autospec=True,
    ) as mock_vanilla_cls:
      rollout_instance = mock_vanilla_cls.return_value
      mock_vanilla_cls.side_effect = (
          lambda rollout_actor, *a, **kw: setattr(
              rollout_instance.model, 'return_value', rollout_actor
          )
          or rollout_instance
      )
      rl_engine = rl_engine_lib.RLEngine(
          actor=model,
          reference=None,
          tokenizer=vocab,
          cluster_config=cluster_config,
      )

    self.assertIs(
        rl_engine._weight_placement, rl_engine_lib.WeightPlacement.SWAPPED
    )
    self.assertEqual(
        rl_engine.r2m[rl_engine_lib.Role.ROLLOUT], distinct_rollout_mesh
    )

  def test_colocated_vanilla_v2_lora_uses_separate_placement_preserving_ref(
      self,
  ):
    if self.device_count < 2:
      self.skipTest('Requires at least 2 devices.')
    devices = np.array(jax.devices()[:2])
    actor_mesh = Mesh(devices.reshape(2, 1), ('fsdp', 'tp'))
    vocab = tc.MockVocab()
    ref_model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    lora_actor = tc.get_lora_model(
        ref_model, module_path='.*query|.*key|.*value'
    )
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: actor_mesh,
            rl_engine_lib.Role.REFERENCE: actor_mesh,
            rl_engine_lib.Role.ROLLOUT: actor_mesh,
        },
        rollout_engine='vanilla_v2',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            max_prompt_length=256,
            kv_cache_size=1024,
            data_type=jnp.float32,
        ),
    )
    with mock.patch.object(
        rl_engine_lib.vanilla_rollout_v2,
        'VanillaRollout',
        autospec=True,
    ) as mock_vanilla_cls:
      rollout_instance = mock_vanilla_cls.return_value
      mock_vanilla_cls.side_effect = (
          lambda rollout_actor, *a, **kw: setattr(
              rollout_instance.model, 'return_value', rollout_actor
          )
          or rollout_instance
      )
      rl_engine = rl_engine_lib.RLEngine(
          actor=lora_actor,
          reference=ref_model,
          tokenizer=vocab,
          cluster_config=cluster_config,
      )

    self.assertIs(
        rl_engine._weight_placement, rl_engine_lib.WeightPlacement.SEPARATE
    )
    ref_leaves = jax.tree.leaves(
        nnx.state(rl_engine.inference_worker.get_model('reference'), nnx.Param)
    )
    self.assertTrue(all(not x.is_deleted() for x in ref_leaves))

  def _make_vanilla_v2_lora_engine(self, mesh):
    """Returns an RLEngine with a LoRA actor and a mocked vanilla_v2 rollout."""
    vocab = tc.MockVocab()
    ref_model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    lora_actor = tc.get_lora_model(
        ref_model, module_path='.*query|.*key|.*value'
    )
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: mesh,
            rl_engine_lib.Role.REFERENCE: mesh,
            rl_engine_lib.Role.ROLLOUT: mesh,
        },
        rollout_engine='vanilla_v2',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            max_prompt_length=256,
            kv_cache_size=1024,
            data_type=jnp.float32,
        ),
    )
    with mock.patch.object(
        rl_engine_lib.vanilla_rollout_v2,
        'VanillaRollout',
        autospec=True,
    ) as mock_vanilla_cls:
      rollout_instance = mock_vanilla_cls.return_value
      mock_vanilla_cls.side_effect = (
          lambda rollout_actor, *a, **kw: setattr(
              rollout_instance.model, 'return_value', rollout_actor
          )
          or rollout_instance
      )
      rl_engine = rl_engine_lib.RLEngine(
          actor=lora_actor,
          reference=ref_model,
          tokenizer=vocab,
          cluster_config=cluster_config,
      )
    return rl_engine, rollout_instance

  def test_colocated_vanilla_v2_lora_on_one_device_shares_weights(self):
    # On one device the actor's state already has the rollout shardings, so
    # a LoRA actor shares its arrays (frozen base and LoRA) with the rollout
    # instead of loading a second copy.
    actor_mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ('fsdp', 'tp'))
    rl_engine, rollout_instance = self._make_vanilla_v2_lora_engine(actor_mesh)

    self.assertIs(
        rl_engine._weight_placement, rl_engine_lib.WeightPlacement.SHARED
    )
    actor_leaves = jax.tree.leaves(nnx.state(rl_engine.actor_trainer.model))
    rollout_leaves = jax.tree.leaves(
        nnx.state(rollout_instance.model.return_value)
    )
    self.assertLen(rollout_leaves, len(actor_leaves))
    for actor_leaf, rollout_leaf in zip(actor_leaves, rollout_leaves):
      self.assertIs(actor_leaf, rollout_leaf)

    # No sync_weights runs with shared weights, so the engine's cached KV
    # (prefix cache, requests in flight) must be discarded whenever an
    # optimizer step changes them, and only then.
    def train(steps, error=None):
      def fake_train(*args, **kwargs):
        del args, kwargs
        rl_engine.actor_trainer._train_steps += steps
        if error is not None:
          raise error

      return fake_train

    with mock.patch.object(
        rl_engine.actor_trainer, 'train', side_effect=train(0)
    ):
      rl_engine.update_actor([], None, release_rollout=False)
    rollout_instance.reinitialize_cache.assert_not_called()
    with mock.patch.object(
        rl_engine.actor_trainer, 'train', side_effect=train(1)
    ):
      rl_engine.update_actor([], None, release_rollout=False)
    rollout_instance.reinitialize_cache.assert_called_once_with()
    # Also when train() raises after an optimizer step.
    with mock.patch.object(
        rl_engine.actor_trainer,
        'train',
        side_effect=train(1, RuntimeError('boom')),
    ):
      with self.assertRaisesRegex(RuntimeError, 'boom'):
        rl_engine.update_actor([], None, release_rollout=False)
    self.assertEqual(rollout_instance.reinitialize_cache.call_count, 2)

    # Training releases only the KV cache; the weights stay.
    rl_engine.release_rollout_for_training()
    rollout_instance.release_for_training.assert_called_once_with(
        free_weights=False, src_state=None
    )
    ref_leaves = jax.tree.leaves(
        nnx.state(rl_engine.inference_worker.get_model('reference'), nnx.Param)
    )
    self.assertTrue(all(not x.is_deleted() for x in ref_leaves))

  def test_shared_vanilla_v2_lora_rollout_waits_for_training(self):
    # A learner can generate while the actor trains (off_policy_steps > 0);
    # with shared weights a rollout call waits until the step is done.
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ('fsdp', 'tp'))
    rl_engine, _ = self._make_vanilla_v2_lora_engine(mesh)
    self.assertIs(
        rl_engine._weight_placement, rl_engine_lib.WeightPlacement.SHARED
    )
    entered = threading.Event()
    in_training = threading.Event()
    rollout_ran_during_training = []

    def rollout_call():
      with rl_engine._rollout_weights_guard():
        rollout_ran_during_training.append(in_training.is_set())
        entered.set()

    def fake_train(*args, **kwargs):
      del args, kwargs
      in_training.set()
      thread = threading.Thread(target=rollout_call)
      thread.start()
      self.assertFalse(entered.wait(timeout=0.2))
      rl_engine.actor_trainer._train_steps += 1
      in_training.clear()
      fake_train.thread = thread

    with mock.patch.object(
        rl_engine.actor_trainer, 'train', side_effect=fake_train
    ):
      rl_engine.update_actor([], None, release_rollout=False)
    fake_train.thread.join(timeout=10)
    self.assertTrue(entered.is_set())
    self.assertEqual(rollout_ran_during_training, [False])

  def test_shared_vanilla_v2_rollout_calls_run_concurrently(self):
    # Rollout calls hold the lock shared, so single-prompt calls from many
    # threads (agentic server mode) are not serialized to batch 1.
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ('fsdp', 'tp'))
    rl_engine, _ = self._make_vanilla_v2_lora_engine(mesh)
    barrier = threading.Barrier(3, timeout=10)

    def rollout_call():
      with rl_engine._rollout_weights_guard():
        barrier.wait()  # Breaks unless all three hold the lock together.

    threads = [threading.Thread(target=rollout_call) for _ in range(3)]
    for t in threads:
      t.start()
    for t in threads:
      t.join(timeout=10)
    self.assertFalse(barrier.broken)

  def test_shared_exclusive_lock_prefers_waiting_writer(self):
    lock = rl_engine_lib._SharedExclusiveLock()
    order = []
    reader_in = threading.Event()
    release_reader = threading.Event()

    def first_reader():
      with lock.shared():
        reader_in.set()
        release_reader.wait(timeout=10)
        order.append('reader1')

    def writer():
      with lock.exclusive():
        order.append('writer')

    def second_reader():
      with lock.shared():
        order.append('reader2')

    r1 = threading.Thread(target=first_reader)
    r1.start()
    reader_in.wait(timeout=10)
    w = threading.Thread(target=writer)
    w.start()
    while not lock._exclusive_waiting:
      time.sleep(0.01)
    r2 = threading.Thread(target=second_reader)
    r2.start()
    time.sleep(0.1)
    release_reader.set()
    for t in (r1, w, r2):
      t.join(timeout=10)
    # The second reader waited behind the writer that was already waiting.
    self.assertEqual(order, ['reader1', 'writer', 'reader2'])

    # Reentrant per thread; a shared holder cannot upgrade.
    with lock.exclusive():
      with lock.shared(), lock.exclusive():
        pass
    with lock.shared():
      with lock.shared():
        pass
      with self.assertRaises(RuntimeError):
        with lock.exclusive():
          pass

  def test_shared_vanilla_v2_weight_changes_wait_for_rollout_calls(self):
    # release_rollout_for_training, sync_weights and eval_actor change the
    # weights or the KV cache, so they wait for rollout calls in flight.
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ('fsdp', 'tp'))
    rl_engine, rollout_instance = self._make_vanilla_v2_lora_engine(mesh)
    rl_engine.actor_trainer._run_eval = mock.Mock()
    for call in (
        rl_engine.release_rollout_for_training,
        rl_engine.sync_weights,
        lambda: rl_engine.eval_actor([]),
    ):
      in_rollout = threading.Event()
      finish_rollout = threading.Event()
      done = threading.Event()

      def rollout_call():
        with rl_engine._rollout_weights_guard():
          in_rollout.set()
          finish_rollout.wait(timeout=10)

      def change(call=call):
        call()
        done.set()

      reader = threading.Thread(target=rollout_call)
      reader.start()
      in_rollout.wait(timeout=10)
      writer = threading.Thread(target=change)
      writer.start()
      self.assertFalse(done.wait(timeout=0.2))
      finish_rollout.set()
      reader.join(timeout=10)
      writer.join(timeout=10)
      self.assertTrue(done.is_set())
      rl_engine.maybe_restore_rollout_for_generation()
    rollout_instance.restore_after_training.assert_called()

  def test_shared_update_actor_keeps_training_error_if_cache_reset_fails(self):
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ('fsdp', 'tp'))
    rl_engine, rollout_instance = self._make_vanilla_v2_lora_engine(mesh)
    rollout_instance.reinitialize_cache.side_effect = ValueError('reset')

    def fake_train(*args, **kwargs):
      del args, kwargs
      rl_engine.actor_trainer._train_steps += 1
      raise RuntimeError('boom')

    with mock.patch.object(
        rl_engine.actor_trainer, 'train', side_effect=fake_train
    ):
      with self.assertRaisesRegex(RuntimeError, 'boom'):
        rl_engine.update_actor([], None, release_rollout=False)
    rollout_instance.reinitialize_cache.assert_called_once_with()

  def test_vanilla_v2_rollout_shardings_check_handles_non_array_leaves(self):
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ('fsdp', 'tp'))
    rl_engine, _ = self._make_vanilla_v2_lora_engine(mesh)
    actor = rl_engine.actor_trainer.model

    class Extra(nnx.Variable):
      pass

    # An empty variable is skipped.
    actor.empty = Extra(None)
    self.assertTrue(rl_engine._has_vanilla_v2_rollout_shardings(actor))
    # A value that is not an array (e.g. a sown Intermediate tuple) is not
    # checked, so sharing is ruled out instead of crashing.
    actor.sown = nnx.Intermediate((jnp.zeros((2,)), jnp.ones((2,))))
    self.assertFalse(rl_engine._has_vanilla_v2_rollout_shardings(actor))

  def test_vanilla_v2_rollout_shardings_check_covers_non_param_state(self):
    # Every variable the rollout runs counts, not only nnx.Param: a non-Param
    # array that is not on the rollout devices rules sharing out.
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ('fsdp', 'tp'))
    rl_engine, _ = self._make_vanilla_v2_lora_engine(mesh)
    actor = rl_engine.actor_trainer.model
    self.assertTrue(rl_engine._has_vanilla_v2_rollout_shardings(actor))

    class Counter(nnx.Variable):
      pass

    actor.counter = Counter(
        jax.device_put(jnp.zeros((), jnp.int32), jax.devices()[1])
    )
    self.assertFalse(rl_engine._has_vanilla_v2_rollout_shardings(actor))


class RlEngineTokenInputTest(parameterized.TestCase):
  """Explicit token rows through RLEngine.generate and VllmRollout.generate."""

  def _fake_engine(self, rollout_engine='vanilla'):
    import contextlib  # pylint: disable=g-import-not-at-top
    from types import SimpleNamespace  # pylint: disable=g-import-not-at-top
    from tunix.perf import trace  # pylint: disable=g-import-not-at-top
    from tunix.perf.experimental import tracer  # pylint: disable=g-import-not-at-top

    def generate(prompts, cfg, *, prompt_token_ids=None, **kwargs):
      del cfg
      if rollout_engine != 'vanilla_v2':
        self.assertEmpty(kwargs)
      self.assertIsNone(prompts)
      rows = prompt_token_ids
      width = 3  # the sampler pads every microbatch to max_prompt_length
      return base_rollout.RolloutOutput(
          text=['out'] * len(rows),
          logits=None,
          tokens=[np.array([7])] * len(rows),
          logprobs=[np.array([-0.5])] * len(rows),
          left_padded_prompt_tokens=np.array(
              [[0] * (width - len(row)) + list(row) for row in rows]
          ),
          prompt_lengths=np.array(list(map(len, rows))),
      )

    return SimpleNamespace(
        is_host_local_rollout=False,
        rollout=SimpleNamespace(
            generate=mock.Mock(side_effect=generate),
            model=lambda: None,
            pad_id=lambda: 0,
        ),
        cluster_config=SimpleNamespace(
            offload_to_cpu=False,
            rollout_engine=rollout_engine,
            rollout_config=base_rollout.RolloutConfig(max_tokens_to_generate=4),
        ),
        tokenizer=SimpleNamespace(
            apply_chat_template=mock.Mock(
                side_effect=AssertionError('history was templated')
            )
        ),
        _get_mesh_and_logical_axis_rules_cm=lambda _: contextlib.nullcontext(
            (SimpleNamespace(devices=[]), None)
        ),
        maybe_restore_rollout_for_generation=mock.Mock(),
        _rollout_weights_guard=contextlib.nullcontext,
        _maybe_load_model_from_cpu=mock.Mock(),
        _maybe_offload_model_to_cpu=mock.Mock(),
        _perf=trace.NoopTracer(),
        _perf_v2=tracer.NoopTracer(),
    )

  @parameterized.parameters('vanilla', 'vanilla_v2')
  def test_route_key_reaches_only_a_vanilla_v2_rollout(self, rollout_engine):
    engine = self._fake_engine(rollout_engine)

    rl_engine_lib.RLEngine.generate(
        engine, None, prompt_token_ids=[[0, 3]], route_key='g1_p2'
    )

    kwargs = engine.rollout.generate.call_args.kwargs
    if rollout_engine == 'vanilla_v2':
      self.assertEqual(kwargs['route_key'], 'g1_p2')
    else:
      self.assertNotIn('route_key', kwargs)

  def test_token_rows_split_into_microbatches_and_merge_back(self):
    engine = self._fake_engine()
    out = rl_engine_lib.RLEngine.generate(
        engine, None, prompt_token_ids=[[0, 3], [4, 0, 5]], micro_batch_size=1
    )
    self.assertEqual(engine.rollout.generate.call_count, 2)
    engine.tokenizer.apply_chat_template.assert_not_called()
    np.testing.assert_array_equal(out.prompt_lengths, [2, 3])
    np.testing.assert_array_equal(
        out.left_padded_prompt_tokens, [[0, 0, 3], [4, 0, 5]]
    )
    self.assertLen(out.logprobs, 2)

  def test_generate_always_enters_the_rollout_mesh(self):
    engine = self._fake_engine()
    mesh_cm = engine._get_mesh_and_logical_axis_rules_cm
    engine._get_mesh_and_logical_axis_rules_cm = mock.Mock(side_effect=mesh_cm)
    # Under host-local rollout the ROLLOUT mesh is already this process's own.
    out = rl_engine_lib.RLEngine.generate(
        engine, None, prompt_token_ids=[[0, 3]]
    )
    engine._get_mesh_and_logical_axis_rules_cm.assert_called_once_with(
        rl_engine_lib.Role.ROLLOUT
    )
    self.assertEqual(engine.rollout.generate.call_count, 1)
    self.assertLen(out.logprobs, 1)

  @unittest.skipIf(is_run_core, 'Skipping in run_core')
  def test_vllm_rollout_forwards_token_rows_and_returns_own_result(self):
    import threading  # pylint: disable=g-import-not-at-top
    from concurrent.futures import ThreadPoolExecutor  # pylint: disable=g-import-not-at-top
    from tunix.generate import base_sampler  # pylint: disable=g-import-not-at-top
    from tunix.rl.rollout import vllm_rollout  # pylint: disable=g-import-not-at-top

    obj = object.__new__(vllm_rollout.VllmRollout)
    obj._sampler = mock.Mock(
        return_value=base_sampler.SamplerOutput(
            text=['x'],
            logits=None,
            tokens=[np.array([7])],
            padded_prompt_tokens=np.array([[0, 3]]),
            logprobs=[[-0.5]],
            prompt_lengths=np.array([2]),
        )
    )
    out = obj.generate(
        None, base_rollout.RolloutConfig(), prompt_token_ids=[[0, 3]]
    )
    self.assertEqual(
        obj._sampler.call_args.kwargs['prompt_token_ids'], [[0, 3]]
    )
    self.assertIsNone(obj._sampler.call_args.kwargs['input_strings'])
    np.testing.assert_array_equal(out.prompt_lengths, [2])

    # Two overlapping generate() calls must each return their own sampler
    # result rather than whichever one last wrote self.output.
    barrier = threading.Barrier(2)

    class OverlappingRollout(vllm_rollout.VllmRollout):

      def __init__(self):
        self._sampler = lambda input_strings, **kw: base_sampler.SamplerOutput(
            text=input_strings,
            logits=None,
            tokens=[np.array([int(input_strings[0])])],
            padded_prompt_tokens=np.array([[int(input_strings[0])]]),
            logprobs=[[-int(input_strings[0])]],
            prompt_lengths=np.array([1]),
        )

      @property
      def output(self):
        return self._last

      @output.setter
      def output(self, value):
        self._last = value
        barrier.wait(timeout=5)

    overlapping = OverlappingRollout()
    cfg = base_rollout.RolloutConfig(max_tokens_to_generate=4)
    with ThreadPoolExecutor(2) as pool:
      futures = [
          pool.submit(overlapping.generate, [str(i)], cfg) for i in (1, 2)
      ]
      results = [f.result(timeout=10) for f in futures]
    for i, result in enumerate(results, 1):
      np.testing.assert_array_equal(result.tokens[0], [i])
      np.testing.assert_array_equal(result.logprobs[0], [-i])

  @unittest.skipIf(is_run_core, 'Skipping in run_core')
  def test_vllm_rollout_forwards_eos_tokens(self):
    from tunix.generate import mappings  # pylint: disable=g-import-not-at-top
    from tunix.generate import vllm_sampler  # pylint: disable=g-import-not-at-top
    from tunix.rl.rollout import vllm_rollout  # pylint: disable=g-import-not-at-top

    mock_mapping = mock.Mock(spec=mappings.MappingConfig)
    rollout_cfg = base_rollout.RolloutConfig(
        eos_tokens=[151645, 151643],
        rollout_mapping_config=mock_mapping,
    )
    with mock.patch.object(vllm_sampler, 'VllmSampler') as mock_sampler:
      mock_instance = mock.Mock()
      mock_sampler.return_value = mock_instance
      with mock.patch('flax.nnx.state', return_value=mock.Mock()):
        vllm_rollout.VllmRollout(
            model=mock.Mock(),
            tokenizer=mock.Mock(),
            cache_config_or_size=1024,
            mesh=mock.Mock(),
            rollout_config=rollout_cfg,
        )
        self.assertEqual(mock_sampler.call_count, 1)
        vllm_config = mock_sampler.call_args.kwargs['config']
        self.assertEqual(vllm_config.eos_tokens, [151645, 151643])


_CREATE_HOST_LOCAL_MESH = 'tunix.utils.mesh.create_host_local_mesh'


def _fake_create_host_local_mesh(
    axis_shapes, axis_names, *, source_mesh, device_order
):
  """Stands in for `tunix.utils.mesh.create_host_local_mesh` in these tests.

  Takes this process's devices of `source_mesh` in their mesh order, like the
  real function with `device_order='preserve'`.

  Args:
    axis_shapes: The mesh shape.
    axis_names: The mesh axis names.
    source_mesh: The caller's rollout mesh.
    device_order: Ignored.

  Returns:
    The host-local mesh.
  """
  del device_order
  local = [
      d
      for d in source_mesh.devices.flat
      if d.process_index == jax.process_index()
  ]
  return Mesh(
      np.array(local[: math.prod(axis_shapes)]).reshape(axis_shapes),
      axis_names,
  )


@contextlib.contextmanager
def _fake_vllm_rollout_module(rollout_cls):
  """Makes `from tunix.rl.rollout import vllm_rollout` return a fake module.

  Works with and without vLLM installed.

  Args:
    rollout_cls: The fake `VllmRollout`.

  Yields:
    None.
  """
  from tunix.rl import rollout as rollout_pkg  # pylint: disable=g-import-not-at-top

  fake = types.ModuleType('tunix.rl.rollout.vllm_rollout')
  fake.VllmRollout = rollout_cls
  with (
      mock.patch.dict(sys.modules, {'tunix.rl.rollout.vllm_rollout': fake}),
      mock.patch.object(rollout_pkg, 'vllm_rollout', fake, create=True),
  ):
    yield


class _RecordingVllmRollout:
  """A fake `VllmRollout` that records where RLEngine built and loaded it."""

  mesh = None  # Keeps RLEngine's rollout mesh.

  def __init__(
      self,
      model,
      tokenizer,
      *,
      cache_config_or_size,
      mesh,
      rollout_config,
      **kwargs,
  ):
    del tokenizer, cache_config_or_size
    self._model = model
    self.init_mesh = mesh
    self.init_rollout_config = rollout_config
    self.init_kwargs = kwargs
    self.init_context_mesh = pxla.thread_resources.env.physical_mesh
    self.update_params_context_meshes = []

  def update_params(self, params, filter_types=None):
    del params, filter_types
    self.update_params_context_meshes.append(
        pxla.thread_resources.env.physical_mesh
    )

  def model(self):
    return self._model


class HostLocalRolloutTest(parameterized.TestCase):
  """`ClusterConfig.host_local_rollout`: one rollout engine per process."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    tc.safe_set_n_cpu_devices(int(os.environ.get('DEVICE_COUNTS', 4)))

  def _cluster_config(
      self,
      *,
      rollout_engine='vllm',
      rollout_devices=None,
      host_local_rollout=None,
  ):
    """Actor on every device; rollout on `rollout_devices` (default: all)."""
    devices = jax.devices()
    actor_mesh = Mesh(np.array(devices).reshape(-1, 1), ('fsdp', 'tp'))
    rollout_mesh = Mesh(
        np.array(rollout_devices or devices).reshape(1, -1), ('fsdp', 'tp')
    )
    return rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: actor_mesh,
            rl_engine_lib.Role.REFERENCE: actor_mesh,
            rl_engine_lib.Role.ROLLOUT: rollout_mesh,
        },
        rollout_engine=rollout_engine,
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            kv_cache_size=1024,
            rollout_vllm_model_version='dummy_version',
        ),
        host_local_rollout=host_local_rollout,
    )

  def _engine(self, cluster_config):
    vocab = tc.MockVocab()
    model = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    return rl_engine_lib.RLEngine(
        actor=model, tokenizer=vocab, cluster_config=cluster_config
    )

  def test_host_local_rollout_config_is_reexported(self):
    self.assertIs(
        rl_engine_lib.HostLocalRolloutConfig,
        rl_engine_lib.configs.HostLocalRolloutConfig,
    )

  def test_rl_cluster_fails_fast_under_pathways(self):
    with mock.patch(
        'tunix.utils.env_utils.is_pathways_initialized', return_value=True
    ) as is_pathways_initialized:
      # The config is a pure dataclass: it does not query Pathways.
      cluster_config = self._cluster_config(
          host_local_rollout=rl_engine_lib.HostLocalRolloutConfig()
      )
      is_pathways_initialized.assert_not_called()
      with self.assertRaisesRegex(ValueError, 'without Pathways'):
        self._engine(cluster_config)
      is_pathways_initialized.assert_called_once()

  @parameterized.named_parameters(
      dict(
          testcase_name='env_pathways',
          cfg_platforms=None,
          env_platforms='pathways',
      ),
      dict(
          testcase_name='env_proxy',
          cfg_platforms=None,
          env_platforms='proxy,cpu',
      ),
      dict(
          testcase_name='config_pathways',
          cfg_platforms='pathways',
          env_platforms='',
      ),
  )
  def test_resolve_host_local_rollout_mesh_fails_fast_under_borg_pathways(
      self, cfg_platforms, env_platforms
  ):
    prev = jax.config.jax_platforms
    self.addCleanup(jax.config.update, 'jax_platforms', prev)
    jax.config.update('jax_platforms', cfg_platforms)
    mesh = Mesh(np.array(jax.devices()).reshape(1, -1), ('fsdp', 'tp'))
    config = rl_engine_lib.HostLocalRolloutConfig()
    fake_pw = types.SimpleNamespace(is_pathways_backend_used=lambda: False)
    for pw_module in (None, fake_pw):
      with (
          mock.patch.dict(sys.modules, {'pathwaysutils': pw_module}),
          mock.patch.dict(
              os.environ, {'JAX_PLATFORMS': env_platforms}, clear=True
          ),
      ):
        with self.assertRaisesRegex(ValueError, 'without Pathways'):
          rl_engine_lib.resolve_host_local_rollout_mesh(mesh, config)

  def test_is_host_local_rollout_needs_the_config_and_several_processes(self):
    engine = object.__new__(rl_engine_lib.RLEngine)
    engine.cluster_config = types.SimpleNamespace(host_local_rollout=None)
    with mock.patch.object(jax, 'process_count', return_value=2):
      self.assertFalse(engine.is_host_local_rollout)
    engine.cluster_config = types.SimpleNamespace(
        host_local_rollout=rl_engine_lib.HostLocalRolloutConfig()
    )
    self.assertFalse(engine.is_host_local_rollout)  # A single process.
    with mock.patch.object(jax, 'process_count', return_value=2):
      self.assertTrue(engine.is_host_local_rollout)

  @parameterized.named_parameters(
      dict(testcase_name='all_local_devices', sizes={}, want=(8, 1, 1)),
      dict(
          testcase_name='dp', sizes=dict(data_parallel_size=2), want=(4, 2, 1)
      ),
      dict(
          testcase_name='dp_ep',
          sizes=dict(data_parallel_size=2, expert_parallel_size=2),
          want=(2, 2, 2),
      ),
      dict(
          testcase_name='explicit_subset',
          sizes=dict(tensor_parallel_size=4),
          want=(4, 1, 1),
      ),
  )
  def test_resolves_local_parallelism(self, sizes, want):
    config = rl_engine_lib.HostLocalRolloutConfig(**sizes)
    self.assertEqual(
        rl_engine_lib.resolve_host_local_parallelism(config, 8), want
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='indivisible',
          sizes=dict(data_parallel_size=3),
          error='not divisible',
      ),
      dict(
          testcase_name='too_many',
          sizes=dict(tensor_parallel_size=4, data_parallel_size=4),
          error='exceeds the 8 local rollout devices',
      ),
  )
  def test_local_parallelism_must_fit(self, sizes, error):
    config = rl_engine_lib.HostLocalRolloutConfig(**sizes)
    with self.assertRaisesRegex(ValueError, error):
      rl_engine_lib.resolve_host_local_parallelism(config, 8)

  def test_keeps_each_host_rollout_subslice(self):
    # Two hosts with 8 devices each. The rollout mesh holds devices 4-7 of
    # every host (the trainer keeps 0-3), so process 1 must run its engine on
    # its devices 4-7 only: never on the trainer's devices, never remote ones.
    devices = [
        types.SimpleNamespace(id=10 * process + i, process_index=process)
        for process in range(2)
        for i in range(8)
    ]
    rollout_devices = [d for d in devices if d.id % 10 >= 4]
    source_mesh = types.SimpleNamespace(
        devices=np.array(rollout_devices, dtype=object).reshape(2, 4)
    )
    engine = object.__new__(rl_engine_lib.RLEngine)
    engine.cluster_config = types.SimpleNamespace(
        host_local_rollout=rl_engine_lib.HostLocalRolloutConfig(
            device_order='ici_ring'
        )
    )
    engine._physical_r2m = {rl_engine_lib.Role.ROLLOUT: source_mesh}
    engine.r2m = dict(engine._physical_r2m)

    def create(axis_shapes, axis_names, *, source_mesh, device_order):
      del axis_names, device_order
      local = np.array(
          [d for d in source_mesh.devices.flat if d.process_index == 1],
          dtype=object,
      ).reshape(axis_shapes)
      return types.SimpleNamespace(
          devices=local, device_ids=np.vectorize(lambda d: d.id)(local)
      )

    with (
        mock.patch.object(jax, 'process_index', return_value=1),
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch(
            _CREATE_HOST_LOCAL_MESH, side_effect=create, create=True
        ) as create_host_local_mesh,
    ):
      engine._init_host_local_rollout_mesh()

    create_host_local_mesh.assert_called_once_with(
        (1, 4),
        ('data', 'model'),
        source_mesh=source_mesh,
        device_order='ici_ring',
    )
    rollout_mesh = engine.r2m[rl_engine_lib.Role.ROLLOUT]
    self.assertEqual(rollout_mesh.device_ids.tolist(), [[14, 15, 16, 17]])
    self.assertIs(
        engine._physical_r2m[rl_engine_lib.Role.ROLLOUT], rollout_mesh
    )
    self.assertEqual(engine._host_local_parallelism, (4, 1, 1))

  def test_process_without_rollout_devices_fails_fast(self):
    remote = types.SimpleNamespace(id=4, process_index=1)
    engine = object.__new__(rl_engine_lib.RLEngine)
    engine.cluster_config = types.SimpleNamespace(
        host_local_rollout=rl_engine_lib.HostLocalRolloutConfig()
    )
    source_mesh = types.SimpleNamespace(
        devices=np.array([remote], dtype=object)
    )
    engine._physical_r2m = {rl_engine_lib.Role.ROLLOUT: source_mesh}
    engine.r2m = dict(engine._physical_r2m)
    with mock.patch(_CREATE_HOST_LOCAL_MESH, create=True) as create:
      with self.assertRaisesRegex(ValueError, 'process 0 has no device'):
        engine._init_host_local_rollout_mesh()
    create.assert_not_called()

  def test_derives_host_local_rollout_mesh_before_init_engine(self):
    # A rollout mesh on the upper half of the local devices (4 of 8 on an
    # 8-device host), next to the trainer's devices.
    devices = jax.devices()
    rollout_devices = devices[len(devices) // 2 :]
    cluster_config = self._cluster_config(
        rollout_engine=mock_rollout.MockRollout,
        rollout_devices=rollout_devices,
        host_local_rollout=rl_engine_lib.HostLocalRolloutConfig(
            device_order='preserve'
        ),
    )
    caller_rollout_mesh = cluster_config.role_to_mesh[
        rl_engine_lib.Role.ROLLOUT
    ]
    caller_role_to_mesh = dict(cluster_config.role_to_mesh)
    seen = {}

    def init_engine(engine):
      seen['r2m'] = engine.r2m[rl_engine_lib.Role.ROLLOUT]
      seen['physical'] = engine._physical_r2m[rl_engine_lib.Role.ROLLOUT]

    with (
        mock.patch(
            _CREATE_HOST_LOCAL_MESH,
            side_effect=_fake_create_host_local_mesh,
            create=True,
        ) as create_host_local_mesh,
        mock.patch.object(
            rl_engine_lib.RLEngine,
            '_init_engine',
            autospec=True,
            side_effect=init_engine,
        ),
    ):
      engine = self._engine(cluster_config)

    create_host_local_mesh.assert_called_once_with(
        (1, len(rollout_devices)),
        ('data', 'model'),
        source_mesh=caller_rollout_mesh,
        device_order='preserve',
    )
    self.assertIsNot(seen['r2m'], caller_rollout_mesh)
    self.assertIs(seen['physical'], seen['r2m'])
    self.assertEqual(
        seen['r2m'].devices.flatten().tolist(), list(rollout_devices)
    )
    self.assertEqual(seen['r2m'].axis_names, ('data', 'model'))
    self.assertIs(engine.r2m[rl_engine_lib.Role.ROLLOUT], seen['r2m'])
    # The caller's (frozen) config is untouched.
    self.assertEqual(cluster_config.role_to_mesh, caller_role_to_mesh)
    self.assertIs(
        cluster_config.role_to_mesh[rl_engine_lib.Role.ROLLOUT],
        caller_rollout_mesh,
    )

  def test_custom_engine_gets_the_host_local_mesh_and_parallelism(self):
    devices = jax.devices()
    cluster_config = self._cluster_config(
        rollout_engine=mock_rollout.MockRollout,
        host_local_rollout=rl_engine_lib.HostLocalRolloutConfig(
            data_parallel_size=2
        ),
    )
    caller_role_to_mesh = dict(cluster_config.role_to_mesh)
    with (
        mock.patch(
            _CREATE_HOST_LOCAL_MESH,
            side_effect=_fake_create_host_local_mesh,
            create=True,
        ),
        mock.patch.object(
            mock_rollout.MockRollout,
            '__init__',
            autospec=True,
            return_value=None,
        ) as rollout_init,
    ):
      engine = self._engine(cluster_config)

    kwargs = rollout_init.call_args.kwargs
    self.assertIs(kwargs['mesh'], engine.r2m[rl_engine_lib.Role.ROLLOUT])
    self.assertEqual(kwargs['mesh'].devices.shape, (2, len(devices) // 2))
    self.assertEqual(kwargs['rollout_config'].data_parallel_size, 2)
    self.assertEqual(
        kwargs['rollout_config'].tensor_parallel_size, len(devices) // 2
    )
    self.assertEqual(kwargs['rollout_config'].expert_parallel_size, 1)
    self.assertEqual(cluster_config.role_to_mesh, caller_role_to_mesh)

  def test_initial_vllm_load_runs_outside_the_rollout_mesh_context(self):
    cluster_config = self._cluster_config(
        host_local_rollout=rl_engine_lib.HostLocalRolloutConfig(
            device_order='ici_ring', pre_reshard_barrier=False
        ),
    )
    with (
        mock.patch(
            _CREATE_HOST_LOCAL_MESH,
            side_effect=_fake_create_host_local_mesh,
            create=True,
        ),
        _fake_vllm_rollout_module(_RecordingVllmRollout),
    ):
      engine = self._engine(cluster_config)

    rollout = engine.rollout
    rollout_mesh = engine.r2m[rl_engine_lib.Role.ROLLOUT]
    # Built inside the host-local rollout mesh context, from the local sizes.
    self.assertIs(rollout.init_mesh, rollout_mesh)
    self.assertIs(rollout.init_context_mesh, rollout_mesh)
    self.assertEqual(
        rollout.init_rollout_config.tensor_parallel_size, jax.device_count()
    )
    self.assertEqual(rollout.init_rollout_config.data_parallel_size, 1)
    self.assertEqual(rollout.init_rollout_config.expert_parallel_size, 1)
    self.assertEqual(
        rollout.init_kwargs,
        dict(
            device_order='ici_ring',
            pre_reshard_barrier=False,
            load_initial_weights=False,
        ),
    )
    # The initial weights were loaded once, outside any mesh context.
    self.assertLen(rollout.update_params_context_meshes, 1)
    self.assertTrue(rollout.update_params_context_meshes[0].empty)

  def test_stock_vllm_rollout_is_built_and_loaded_as_before(self):
    cluster_config = self._cluster_config()
    with (
        mock.patch(
            _CREATE_HOST_LOCAL_MESH, create=True
        ) as create_host_local_mesh,
        _fake_vllm_rollout_module(_RecordingVllmRollout),
    ):
      engine = self._engine(cluster_config)

    create_host_local_mesh.assert_not_called()
    rollout = engine.rollout
    self.assertIs(
        rollout.init_mesh,
        cluster_config.role_to_mesh[rl_engine_lib.Role.ROLLOUT],
    )
    self.assertIs(rollout.init_rollout_config, cluster_config.rollout_config)
    self.assertEqual(rollout.init_kwargs, {})
    # VllmRollout loads the weights itself, inside the rollout mesh context.
    self.assertEqual(rollout.update_params_context_meshes, [])

  def test_host_local_logps_chunk_the_global_batch_and_keep_local_rows(self):
    engine = object.__new__(rl_engine_lib.RLEngine)
    engine.cluster_config = types.SimpleNamespace(
        host_local_rollout=rl_engine_lib.HostLocalRolloutConfig(),
        training_config=types.SimpleNamespace(data_sharding_axis=('fsdp',)),
    )
    prompt_tokens = np.arange(6, dtype=np.int32).reshape(3, 2)
    completion_tokens = np.arange(12, dtype=np.int32).reshape(3, 4)

    def shard_input(x, data_sharding_axis, *, leading_dim_factor=1):
      # The global batch of 2 processes: this process's rows, then the other's.
      self.assertEqual(data_sharding_axis, ('fsdp',))
      self.assertEqual(leading_dim_factor, 2)
      return jnp.concatenate([jnp.asarray(x), jnp.asarray(x) + 100])

    chunks = []

    def compute(prompt_tokens, completion_tokens, segment_ids):
      self.assertIsNone(segment_ids)
      chunks.append(int(prompt_tokens.shape[0]))
      return completion_tokens.astype(jnp.float32)

    with (
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch.object(
            rl_engine_lib.sharding_utils, 'shard_input', side_effect=shard_input
        ),
        mock.patch.object(
            rl_engine_lib,
            '_process_local_rows',
            side_effect=lambda x, rows_sharding, num_rows: x[:num_rows],
        ) as process_local_rows,
    ):
      logps = engine._compute_chunked_logps(
          compute,
          2,
          prompt_tokens=prompt_tokens,
          completion_tokens=completion_tokens,
          segment_ids=None,
      )

    # Micro-batches of 2 * 2 = 4 global rows, then the 1 * 2 = 2 row tail.
    self.assertEqual(chunks, [4, 2])
    self.assertEqual(process_local_rows.call_args.args[2], 3)
    np.testing.assert_array_equal(logps, completion_tokens)

  @parameterized.named_parameters(
      dict(
          testcase_name='host_local_multi_process',
          host_local=True,
          process_count=2,
          expected=2,
      ),
      dict(
          testcase_name='host_local_single_process',
          host_local=True,
          process_count=1,
          expected=1,
      ),
      dict(
          testcase_name='stock_multi_process',
          host_local=False,
          process_count=2,
          expected=1,
      ),
  )
  def test_init_engine_wires_trainer_data_leading_dim_factor(
      self, host_local, process_count, expected
  ):
    devices = jax.devices()
    actor_mesh = Mesh(np.array(devices).reshape(-1, 1), ('fsdp', 'tp'))
    rollout_mesh = Mesh(np.array(devices).reshape(1, -1), ('fsdp', 'tp'))
    cluster_config = rl_engine_lib.ClusterConfig(
        role_to_mesh={
            rl_engine_lib.Role.ACTOR: actor_mesh,
            rl_engine_lib.Role.CRITIC: actor_mesh,
            rl_engine_lib.Role.REFERENCE: actor_mesh,
            rl_engine_lib.Role.ROLLOUT: rollout_mesh,
        },
        rollout_engine='vllm',
        offload_to_cpu=False,
        training_config=rl_engine_lib.RLTrainingConfig(
            actor_optimizer=optax.sgd(1e-3),
            critic_optimizer=optax.sgd(1e-3),
            eval_every_n_steps=1,
            max_steps=10,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=10,
            kv_cache_size=1024,
            rollout_vllm_model_version='dummy_version',
        ),
        host_local_rollout=(
            rl_engine_lib.HostLocalRolloutConfig() if host_local else None
        ),
    )
    vocab = tc.MockVocab()
    actor = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(0)
    )
    critic = tc.ToyTransformer(
        config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()), rngs=nnx.Rngs(1)
    )
    with (
        mock.patch.object(
            jax, 'process_count', return_value=process_count, autospec=True
        ),
        mock.patch(
            _CREATE_HOST_LOCAL_MESH,
            side_effect=_fake_create_host_local_mesh,
            create=True,
        ),
        _fake_vllm_rollout_module(_RecordingVllmRollout),
    ):
      engine = rl_engine_lib.RLEngine(
          actor=actor,
          critic=critic,
          tokenizer=vocab,
          cluster_config=cluster_config,
      )

    self.assertEqual(engine.actor_trainer._data_leading_dim_factor, expected)
    self.assertEqual(engine.critic_trainer._data_leading_dim_factor, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='stock',
          host_local=False,
          expected_tokens=[[99, 99, 10, 11], [20, 21, 22, 23]],
      ),
      dict(
          testcase_name='host_local',
          host_local=True,
          expected_tokens=[
              [99, 99, 99, 99, 10, 11],
              [99, 99, 20, 21, 22, 23],
          ],
      ),
  )
  def test_generate_aligns_prompt_tokens_across_microbatches_and_hosts(
      self, host_local, expected_tokens
  ):
    out_short = base_rollout.RolloutOutput(
        text=['a'],
        logits=None,
        tokens=[np.array([1])],
        left_padded_prompt_tokens=np.array([[10, 11]]),
        logprobs=None,
    )
    out_mid = base_rollout.RolloutOutput(
        text=['b'],
        logits=None,
        tokens=[np.array([2])],
        left_padded_prompt_tokens=np.array([[20, 21, 22, 23]]),
        logprobs=None,
    )
    engine = object.__new__(rl_engine_lib.RLEngine)
    engine.cluster_config = types.SimpleNamespace(
        offload_to_cpu=False,
        rollout_engine='vanilla',
        rollout_config=base_rollout.RolloutConfig(max_tokens_to_generate=4),
        host_local_rollout=(
            rl_engine_lib.HostLocalRolloutConfig() if host_local else None
        ),
    )
    engine._rollout = types.SimpleNamespace(
        generate=mock.Mock(side_effect=[out_short, out_mid]),
        model=lambda: None,
        pad_id=lambda: 99,
    )
    engine._weight_placement = rl_engine_lib.WeightPlacement.SEPARATE
    engine._perf = rl_engine_lib.perf_trace.NoopTracer()
    engine._perf_v2 = rl_engine_lib.perf_tracer_v2.NoopTracer()
    engine.profiler = None
    engine.maybe_restore_rollout_for_generation = mock.Mock()
    engine._maybe_load_model_from_cpu = mock.Mock()
    engine._maybe_offload_model_to_cpu = mock.Mock()
    engine._get_mesh_and_logical_axis_rules_cm = lambda _: (
        contextlib.nullcontext((types.SimpleNamespace(devices=[]), None))
    )

    with (
        mock.patch.object(jax, 'process_count', return_value=2, autospec=True),
        mock.patch.object(
            rl_engine_lib.multihost_utils,
            'process_allgather',
            return_value=np.array([[4], [6]], dtype=np.int32),
            autospec=True,
        ) as mock_allgather,
    ):
      out = engine.generate(['p1', 'p2'], micro_batch_size=1)

    self.assertEqual(engine._rollout.generate.call_count, 2)
    if host_local:
      mock_allgather.assert_called_once()
      np.testing.assert_array_equal(mock_allgather.call_args.args[0], [4])
    else:
      mock_allgather.assert_not_called()
    np.testing.assert_array_equal(
        out.left_padded_prompt_tokens, expected_tokens
    )

  def test_restore_rollout_runs_outside_rollout_mesh_context(self):
    rollout_mesh = Mesh(
        np.array(jax.devices()).reshape(1, -1), ('data', 'model')
    )
    rollout_rules = (('embed', 'model'),)
    seen_in_restore = []

    def record_restore():
      seen_in_restore.append((
          pxla.thread_resources.env.physical_mesh,
          nn_partitioning.get_axis_rules(),
      ))

    out_item = base_rollout.RolloutOutput(
        text=['a'],
        logits=None,
        tokens=[np.array([1])],
        left_padded_prompt_tokens=np.array([[10, 11]]),
        logprobs=None,
    )
    engine = object.__new__(rl_engine_lib.RLEngine)
    engine.cluster_config = types.SimpleNamespace(
        offload_to_cpu=False,
        rollout_engine='vanilla',
        rollout_config=base_rollout.RolloutConfig(max_tokens_to_generate=4),
        host_local_rollout=rl_engine_lib.HostLocalRolloutConfig(),
        role_to_logical_axis_rule={rl_engine_lib.Role.ROLLOUT: rollout_rules},
    )
    engine.r2m = {rl_engine_lib.Role.ROLLOUT: rollout_mesh}
    engine._rollout = types.SimpleNamespace(
        generate=mock.Mock(return_value=out_item),
        get_per_token_logps=mock.Mock(
            return_value=jnp.zeros((2, 2), dtype=jnp.float32)
        ),
        model=lambda: None,
        pad_id=lambda: 0,
    )
    engine._weight_placement = rl_engine_lib.WeightPlacement.SEPARATE
    engine._perf = rl_engine_lib.perf_trace.NoopTracer()
    engine._perf_v2 = rl_engine_lib.perf_tracer_v2.NoopTracer()
    engine.profiler = None
    engine.maybe_restore_rollout_for_generation = record_restore
    engine._maybe_load_model_from_cpu = mock.Mock()
    engine._maybe_offload_model_to_cpu = mock.Mock()

    engine.generate(['p1'])
    engine.get_old_per_token_logps(
        jnp.ones((2, 2), dtype=jnp.int32),
        jnp.ones((2, 2), dtype=jnp.int32),
    )

    self.assertLen(seen_in_restore, 2)
    for active_mesh, active_rules in seen_in_restore:
      self.assertTrue(active_mesh.empty)
      self.assertEqual(active_rules, ())

  @parameterized.named_parameters(
      dict(testcase_name='values', method='get_values', role='CRITIC'),
      dict(testcase_name='rewards', method='get_rewards', role='REWARD'),
  )
  def test_host_local_scores_keep_local_rows(self, method, role):
    # PPO's critic and reward passes get this process's rows under host-local
    # rollout: sharded with the rows of every process, then taken back.
    engine = object.__new__(rl_engine_lib.RLEngine)
    engine.cluster_config = types.SimpleNamespace(
        host_local_rollout=rl_engine_lib.HostLocalRolloutConfig(),
        training_config=types.SimpleNamespace(data_sharding_axis=('fsdp',)),
    )
    engine._inference_worker = mock.Mock()
    worker_fn = getattr(engine.inference_worker, method)
    worker_fn.side_effect = lambda p, c, pad_id, eos_id: c.astype(jnp.float32)
    prompt_tokens = np.arange(6, dtype=np.int32).reshape(3, 2)
    completion_tokens = np.arange(12, dtype=np.int32).reshape(3, 4)

    def shard_input(x, data_sharding_axis, *, leading_dim_factor=1):
      self.assertEqual(data_sharding_axis, ('fsdp',))
      self.assertEqual(leading_dim_factor, 2)
      return jnp.concatenate([jnp.asarray(x), jnp.asarray(x) + 100])

    meshes = []
    with (
        mock.patch.object(jax, 'process_count', return_value=2),
        mock.patch.object(
            rl_engine_lib.sharding_utils, 'shard_input', side_effect=shard_input
        ),
        mock.patch.object(
            rl_engine_lib,
            '_process_local_rows',
            side_effect=lambda x, rows_sharding, num_rows: x[:num_rows],
        ),
        mock.patch.object(
            rl_engine_lib.RLEngine,
            '_get_mesh_and_logical_axis_rules_cm',
            side_effect=lambda _, r: meshes.append(r)
            or contextlib.nullcontext(),
            autospec=True,
        ),
    ):
      scores = getattr(engine, method)(prompt_tokens, completion_tokens, 0, 1)

    self.assertEqual(meshes, [getattr(rl_engine_lib.Role, role)])
    # One call on the global batch: 3 rows of each of the 2 processes.
    worker_fn.assert_called_once()
    self.assertEqual(worker_fn.call_args.args[0].shape, (6, 2))
    self.assertEqual(worker_fn.call_args.args[2:], (0, 1))
    np.testing.assert_array_equal(scores, completion_tokens)

  @parameterized.named_parameters(
      dict(testcase_name='values', method='get_values'),
      dict(testcase_name='rewards', method='get_rewards'),
  )
  def test_scores_without_host_local_rollout_are_unchanged(self, method):
    engine = object.__new__(rl_engine_lib.RLEngine)
    engine.cluster_config = types.SimpleNamespace(host_local_rollout=None)
    engine._inference_worker = mock.Mock()
    prompt_tokens = np.zeros((3, 2), np.int32)
    completion_tokens = np.ones((3, 4), np.int32)
    with mock.patch.object(
        rl_engine_lib.RLEngine,
        '_get_mesh_and_logical_axis_rules_cm',
        return_value=contextlib.nullcontext(),
    ):
      scores = getattr(engine, method)(prompt_tokens, completion_tokens, 0, 1)

    worker_fn = getattr(engine.inference_worker, method)
    worker_fn.assert_called_once_with(prompt_tokens, completion_tokens, 0, 1)
    self.assertIs(scores, worker_fn.return_value)

  def test_process_local_rows_inverts_shard_input_on_device(self):
    mesh = Mesh(np.array(jax.devices()).reshape(-1, 1), ('fsdp', 'tp'))
    rows = np.arange(2 * jax.device_count() * 3, dtype=np.float32).reshape(
        -1, 3
    )
    rows_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('fsdp')
    )
    sharded = jax.device_put(rows, rows_sharding)
    replicated = jax.device_put(
        rows, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    )
    # One process holds every row; a replicated result is resharded first.
    for x in (sharded, replicated):
      local = rl_engine_lib._process_local_rows(x, rows_sharding, len(rows))
      np.testing.assert_array_equal(local, rows)
      # One fixed device, whichever devices the rows came from.
      self.assertEqual(local.devices(), {jax.local_devices()[0]})
    with self.assertRaisesRegex(RuntimeError, 'not its own 4 rows'):
      rl_engine_lib._process_local_rows(sharded, rows_sharding, 4)


class RlEngineTrajectoryStoreTest(absltest.TestCase):
  """Tests the per-trajectory metrics store owned by RLEngine."""

  def _engine(self, log_dir=None):
    engine = object.__new__(rl_engine_lib.RLEngine)
    engine.cluster_config = mock.Mock()
    engine.cluster_config.training_config.metrics_logging_options = (
        mock.Mock(log_dir=log_dir) if log_dir else None
    )
    engine._trajectory_store = engine._create_trajectory_store()
    return engine

  def test_creates_file_store_under_log_dir(self):
    log_dir = self.create_tempdir().full_path
    engine = self._engine(log_dir)
    self.addCleanup(engine.trajectory_store.close)
    self.assertIsInstance(
        engine.trajectory_store, file_store.FileTrajectoryStore
    )
    engine.log_trajectory_metrics(
        [('traj_0_g0', {'reward': 1.0})], mode=rl_engine_lib.Mode.EVAL, step=5
    )
    engine.trajectory_store.flush()
    self.assertEqual(
        engine.trajectory_store.get_trajectories_metrics()['traj_0_g0'].extra,
        {'reward': 1.0, 'mode': 'eval', 'global_step': 5},
    )
    self.assertTrue(os.path.isdir(os.path.join(log_dir, 'trajectories')))

  def test_no_store_without_log_dir(self):
    engine = self._engine()
    self.assertIsNone(engine.trajectory_store)
    # Without a store, recording trajectory metrics is a no-op.
    engine.log_trajectory_metrics(
        [('traj_0_g0', {'reward': 1.0})], mode=rl_engine_lib.Mode.TRAIN, step=0
    )

  def test_close_closes_trajectory_store(self):
    engine = object.__new__(rl_engine_lib.RLEngine)
    engine._buffered_train_metrics = []
    engine._buffered_eval_metrics = []
    engine._weight_placement = rl_engine_lib.WeightPlacement.SHARED
    engine._rollout = mock.Mock()
    engine._actor_trainer = mock.Mock()
    engine.profiler = None
    store = mock.create_autospec(
        in_memory_store.InMemoryTrajectoryStore, instance=True
    )
    engine._trajectory_store = store
    engine.close()
    store.close.assert_called_once()

  def test_log_trajectory_metrics_failure_is_not_fatal(self):
    engine = object.__new__(rl_engine_lib.RLEngine)
    store = mock.create_autospec(
        in_memory_store.InMemoryTrajectoryStore, instance=True
    )
    store.update_metrics.side_effect = RuntimeError('store is down')
    engine._trajectory_store = store
    with self.assertLogs(level='WARNING'):
      engine.log_trajectory_metrics(
          [('traj_0_g0', {}), ('traj_0_g1', {})],
          mode=rl_engine_lib.Mode.TRAIN,
          step=0,
      )
    self.assertEqual(store.update_metrics.call_count, 2)


if __name__ == '__main__':
  absltest.main()
