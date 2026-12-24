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

"""Tests for PeftTrainer V2 weight sync staging."""

import asyncio
import functools
import json
import os
import types
from unittest import mock
import weakref

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.common import configs as common_configs
from tunix.generate import mappings as mappings_lib
from tunix.generate import utils as gen_utils
from tunix.generate import vllm_hf_manifest
from tunix.models import hf_mapping
from tunix.models.qwen3 import model as qwen3_model
from tunix.rl.common import datatypes
from tunix.rl.rollout import raiden_weight_sync_mixin
from tunix.rl.rollout import vanilla_sampler
from tunix.rl.train import peft_trainer_v2
from tunix.rl.weight_sync import fs_synchronizer
from tunix.rl.weight_sync import raiden_synchronizer
from tunix.rl.weight_sync import weight_utils


class _FakeSynchronizer:
  stages_native_weights = False

  def __init__(self, job_name, state=None, **kwargs):
    self.job_name = job_name
    self.state = state
    self.is_proxy = "proxy" in os.environ.get("JAX_PLATFORMS", "")
    self.kwargs = kwargs
    self.bound_state = None
    self.d2h_calls = 0
    self.bound = False
    self.closed = False

  def bind(self, state):
    self.bound_state = state
    self.bound = True

  def d2h(self, sync_request=None):
    self.d2h_calls += 1
    self.d2h_request = sync_request

  def release(self, sync_request=None):
    self.released = sync_request

  def close(self):
    self.closed = True

  def work_unit_metadata(self):
    return {"unit": self.job_name}

  def metrics(self):
    return {}

  def checksums(self):
    return {}


class _FakeNativeSync:
  """Raiden's native TCP synchronizer, minus its hold on the bound buffers.

  The real one keeps raw buffer references until the next `bind_weights()`
  (b/594146886), so tests built on this fake check only the Python references.
  """

  listener_port = 0
  local_port = 0
  num_shards = 1

  def __init__(self):
    self.bind_weights_calls = 0
    self.d2h_calls = 0

  def bind_weights(self, arrays):
    del arrays
    self.bind_weights_calls += 1

  def d2h(self):
    self.d2h_calls += 1

  def get_local_endpoints(self):
    return []

  def get_metrics(self):
    return {}


class _FakeWsLib:
  """Stands in for Raiden's native module, building `_FakeNativeSync`s."""

  def WeightSynchronizer(self, arrays, **kwargs):  # pylint: disable=invalid-name
    del arrays, kwargs
    return _FakeNativeSync()


class _FakeRaidenFfi:
  """Stands in for Raiden's FFI module, recording each transport init."""

  ENDPOINTS_API_VERSION = 1

  def __init__(self):
    self.started_dtypes = []

  def start_weight_synchronizer(self, arrays, mesh, **kwargs):
    del mesh, kwargs
    # Records dtypes only, so the staged arrays stay collectable.
    self.started_dtypes.append([a.dtype for a in arrays])
    return types.SimpleNamespace(
        hosts=(object(),),
        single_unit_registration=lambda: (
            ["10.0.0.1:8000"],
            "10.128.0.1:9000",
        ),
    )


class _TinyModel(nnx.Module):

  def __init__(self):
    self.w = nnx.Param(jnp.ones((2, 2)))


class WeightSyncStagingTest(absltest.TestCase):

  def _fake_trainer(self, model: nnx.Module | None = None):
    fake = types.SimpleNamespace(
        model=_TinyModel() if model is None else model,
        config=types.SimpleNamespace(),
        _target_state=None,
        _sampler_type="inprocess_vllm",
        _rollout_tp_size=1,
        _lora_enabled=False,
        _hf_converter=None,
        _weight_sync_worker=None,
        _weight_sync_worker_factory=lambda: (
            raiden_synchronizer.RaidenSynchronizer("trainer")
        ),
    )
    fake._bind_mapping_config_state = functools.partial(
        peft_trainer_v2.PeftTrainer._bind_mapping_config_state, fake
    )
    return fake

  def test_prepare_stages_and_returns_metadata(self):
    fake = self._fake_trainer()
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      md = peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
    worker = fake._weight_sync_worker
    self.assertEqual(md, [{"unit": "trainer"}])
    self.assertEqual(worker.d2h_calls, 1)
    self.assertIsNotNone(worker.bound_state)

  def test_prepare_fs_binds_native_state_without_target_state(self):
    self.assertFalse(
        raiden_synchronizer.RaidenSynchronizer.stages_native_weights
    )
    self.assertTrue(fs_synchronizer.FSSynchronizer.stages_native_weights)
    fake = self._fake_trainer()
    worker = mock.create_autospec(
        fs_synchronizer.FSSynchronizer, instance=True
    )
    worker.stages_native_weights = True
    worker.bound = False
    worker.work_unit_metadata.return_value = "md"
    fake._weight_sync_worker_factory = lambda: worker
    # Native-weight synchronizers do not require `_target_state` and do not
    # allocate a TPU HBM cast copy of the model state.
    fake._target_state = None
    req = object()
    md = peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake, sync_request=req)
    self.assertEqual(md, ["md"])
    (bound,), _ = worker.bind.call_args
    self.assertEqual(bound["w"][...].dtype, jnp.float32)
    worker.d2h.assert_called_once_with(sync_request=req)
    worker.unbind.assert_called_once_with()

  def test_prepare_fs_restages_current_weights_each_round(self):
    fake = self._fake_trainer()
    worker = fs_synchronizer.FSSynchronizer(
        "trainer",
        fs_synchronizer.FSSynchronizerConfig(
            staging_dir=self.create_tempdir().full_path,
            max_to_keep=1,
            wire_dtype="bfloat16",
        ),
    )
    fake._weight_sync_worker_factory = lambda: worker
    dst = fs_synchronizer.FSSynchronizer("rollout")
    staged_uris: list[str] = []
    for version in (1, 2):
      # An optimizer step replaces the parameter array between rounds.
      fake.model.w.set_value(
          jnp.full((2, 2), float(version), dtype=jnp.float32)
      )
      req = datatypes.WeightSyncRequest(
          policy_version=version,
          extra_config={"req_id": f"r{version}", "uuid": version},
      )
      md = peft_trainer_v2.PeftTrainer.prepare_weight_sync(
          fake, sync_request=req
      )
      # Trainer must drop bound weight references right after staging so HBM
      # does not hold an extra copy across fwd/bwd.
      self.assertFalse(worker.bound)
      self.assertEqual(worker.arrays, [])
      uri = md[0].artifact_uri
      self.assertIsNotNone(uri)
      staged_uris.append(uri)
      dst.bind({"w": jnp.zeros((2, 2), jnp.bfloat16)})
      dst.h2d(checkpoint_path=uri)
      self.assertEqual(dst._pending_h2d_arrays[0].dtype, jnp.bfloat16)
      self.assertTrue(
          jnp.array_equal(
              dst._pending_h2d_arrays[0],
              fake.model.w.get_value().astype(jnp.bfloat16),
          )
      )
      dst.abort()
      # release_weight_sync still prunes expired checkpoints when unbound.
      self.assertTrue(
          peft_trainer_v2.PeftTrainer.release_weight_sync(
              fake, sync_request=req
          )
      )
    self.assertFalse(os.path.exists(staged_uris[0]))
    self.assertTrue(os.path.exists(staged_uris[1]))

  def test_close_closes_weight_sync_worker(self):
    worker = _FakeSynchronizer("fs")
    fake = types.SimpleNamespace(
        _write_train_metrics=mock.Mock(),
        _save_last_checkpoint=mock.Mock(),
        checkpoint_manager=mock.Mock(),
        metrics_logger=mock.Mock(),
        _pbar=None,
        _weight_sync_worker=worker,
    )
    peft_trainer_v2.PeftTrainer.close(fake)
    self.assertTrue(worker.closed)
    self.assertIsNone(fake._weight_sync_worker)
    fake.checkpoint_manager.close.assert_called_once_with()
    fake.metrics_logger.close.assert_called_once_with()

  def test_prepare_reuses_the_worker(self):
    fake = self._fake_trainer()
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
      first = fake._weight_sync_worker
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
    self.assertIs(fake._weight_sync_worker, first)

  def test_prepare_uses_ffi_under_proxy(self):
    fake = self._fake_trainer()
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      with mock.patch.dict(os.environ, {"JAX_PLATFORMS": "proxy,cpu"}):
        peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
    self.assertTrue(fake._weight_sync_worker.is_proxy)

  def test_prepare_preprocesses_and_passes_rollout_tp_to_mapping(self):
    fake = self._fake_trainer()
    fake._target_state = mock.sentinel.target_state
    fake._rollout_tp_size = 4
    fake.config = types.SimpleNamespace(
        mapping_config=mappings_lib.MappingConfig(
            to_hf_mappings={"w": ("weight", (None, None))},
            to_hf_hook_fns={"w": mock.sentinel.hook},
            to_hf_transpose_keys={"w": (1, 0)},
            preprocess_src_state=mock.Mock(
                return_value=mock.sentinel.preprocessed_state
            ),
        ),
    )

    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ), mock.patch(
        "tunix.generate.utils.transfer_state_with_mappings",
        return_value=mock.sentinel.converted_state,
    ) as transfer:
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)

    fake.config.mapping_config.preprocess_src_state.assert_called_once_with(
        mock.ANY, tp_size=4
    )
    transfer.assert_called_once_with(
        src_state=mock.sentinel.preprocessed_state,
        dst_state=mock.sentinel.target_state,
        key_mappings={"w": ("weight", (None, None))},
        key_mapping_hook_fns={"w": mock.sentinel.hook},
        transpose_keys={"w": (1, 0)},
        reshard_fn=None,
        tp_size=4,
    )
    self.assertIs(
        fake._weight_sync_worker.bound_state, mock.sentinel.converted_state
    )

  def test_injected_factory_stages_and_releases_the_round(self):
    fake = self._fake_trainer()
    fake._weight_sync_worker_factory = lambda: _FakeSynchronizer("fs")
    req = mock.sentinel.sync_request
    md = peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake, sync_request=req)
    worker = fake._weight_sync_worker
    self.assertEqual(md, [{"unit": "fs"}])
    self.assertIs(worker.d2h_request, req)
    self.assertTrue(
        peft_trainer_v2.PeftTrainer.release_weight_sync(fake, sync_request=req)
    )
    self.assertIs(worker.released, req)

  def _stage_then_release(self, fake):
    """Runs one round; returns the worker and a weakref to the staged array."""
    peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
    worker = fake._weight_sync_worker
    (staged,) = worker.arrays
    self.assertEqual(staged.dtype, jnp.bfloat16)
    staged_ref = weakref.ref(staged)
    del staged
    peft_trainer_v2.PeftTrainer.release_weight_sync(fake)
    self.assertFalse(worker.bound)
    return worker, staged_ref

  def test_release_drops_the_cast_copy_reference_on_tcp(self):
    fake = self._fake_trainer()
    fake._sampler_type = "vanilla"
    # A bfloat16 rollout makes the bound state a cast copy of the model.
    peft_trainer_v2.PeftTrainer.set_target_state(
        fake,
        {"w": datatypes.WeightSyncParamSpec(shape=(2, 2), dtype="bfloat16")},
    )
    with mock.patch.object(
        raiden_synchronizer, "_ws_lib", _FakeWsLib(), create=True
    ), mock.patch.object(
        raiden_synchronizer, "_use_ffi_transport", return_value=False
    ):
      worker, staged_ref = self._stage_then_release(fake)

      self.assertIsNone(staged_ref())
      self.assertEqual(fake.model.w.get_value().dtype, jnp.float32)
      # The next round rebinds the same native transport.
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
      self.assertTrue(worker.bound)
      self.assertEqual(worker._sync.bind_weights_calls, 1)
      self.assertEqual(worker._sync.d2h_calls, 2)

  def test_release_drops_the_mapped_copy_and_target_state_stays_a_spec(self):
    fake = self._fake_trainer()
    fake.config = types.SimpleNamespace(
        mapping_config=mappings_lib.MappingConfig(
            to_hf_mappings={"w": ("vllm_model.w", (None, None))}
        )
    )
    peft_trainer_v2.PeftTrainer.set_target_state(
        fake,
        {
            "vllm_model.w": datatypes.WeightSyncParamSpec(
                shape=(2, 2), dtype="bfloat16"
            )
        },
    )
    with mock.patch.object(
        raiden_synchronizer, "_ws_lib", _FakeWsLib(), create=True
    ), mock.patch.object(
        raiden_synchronizer, "_use_ffi_transport", return_value=False
    ):
      _, staged_ref = self._stage_then_release(fake)

    self.assertIsNone(staged_ref())
    self.assertEqual(
        fake._target_state["vllm_model.w"].get_value(),
        jax.ShapeDtypeStruct((2, 2), jnp.bfloat16),
    )

  def test_ffi_release_drops_the_cast_copy_and_reinits_next_round(self):
    fake = self._fake_trainer()
    fake._sampler_type = "vanilla"
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    fake.model.w.set_value(
        jax.device_put(
            jnp.ones((2, 2), jnp.float32),
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
        )
    )
    peft_trainer_v2.PeftTrainer.set_target_state(
        fake,
        {"w": datatypes.WeightSyncParamSpec(shape=(2, 2), dtype="bfloat16")},
    )
    ffi = _FakeRaidenFfi()
    with mock.patch.object(
        raiden_synchronizer, "_raiden_ffi", ffi, create=True
    ), mock.patch.object(
        raiden_synchronizer, "_use_ffi_transport", return_value=True
    ):
      worker, staged_ref = self._stage_then_release(fake)

      # release() drops the staged JAX array references (under
      # RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER=1, the Pathways default, the
      # zero-copy native handler can still retain raw-buffer refs until the
      # next D2H).
      self.assertIsNone(staged_ref())
      # The next round binds the fresh weights and re-enters FFI init.
      md = peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
    self.assertTrue(worker.bound)
    self.assertEqual(ffi.started_dtypes, [[jnp.bfloat16], [jnp.bfloat16]])
    self.assertEqual(md[0].shards, ("10.0.0.1:8000",))

  def test_release_without_prepare_is_a_no_op(self):
    fake = self._fake_trainer()
    self.assertTrue(peft_trainer_v2.PeftTrainer.release_weight_sync(fake))

  def test_prepare_direct_target_state_casts_floating_and_preserves_non_floating(
      self,
  ):
    class _CustomFloatVar(nnx.Variable):
      pass

    class _MixedModel(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(jnp.ones((2, 2), dtype=jnp.float32))
        self.lora = _CustomFloatVar(jnp.ones((2, 1), dtype=jnp.float32))
        self.step = nnx.Variable(jnp.array(7, dtype=jnp.int32))

    fake = self._fake_trainer()
    fake.model = _MixedModel()
    fake._sampler_type = "vanilla"
    fake._target_state = jax.tree.map(
        lambda x: nnx.Param(
            jax.ShapeDtypeStruct(
                shape=x.shape,
                dtype=jnp.bfloat16
                if jnp.issubdtype(x.dtype, jnp.floating)
                else x.dtype,
            )
        ),
        nnx.state(fake.model),
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )

    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)

    bound = fake._weight_sync_worker.bound_state
    self.assertEqual(bound["w"].value.dtype, jnp.bfloat16)
    self.assertIsInstance(bound["lora"], _CustomFloatVar)
    self.assertEqual(bound["lora"].value.dtype, jnp.bfloat16)
    self.assertEqual(bound["step"].value.dtype, jnp.int32)
    self.assertEqual(fake.model.w.value.dtype, jnp.float32)
    self.assertEqual(fake.model.lora.value.dtype, jnp.float32)

  def test_prepare_direct_target_state_raises_on_path_or_shape_mismatch(self):
    fake = self._fake_trainer()
    fake._sampler_type = "vanilla"

    with self.subTest("missing_in_source"):
      fake._target_state = nnx.State({
          "w": nnx.Param(jax.ShapeDtypeStruct((2, 2), jnp.bfloat16)),
          "extra": nnx.Param(jax.ShapeDtypeStruct((2, 2), jnp.bfloat16)),
      })
      with mock.patch.object(
          raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
      ):
        with self.assertRaisesRegex(ValueError, "missing_in_source"):
          peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)

    with self.subTest("extra_in_source"):
      fake._target_state = nnx.State({})
      with mock.patch.object(
          raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
      ):
        with self.assertRaisesRegex(ValueError, "extra_in_source"):
          peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)

    with self.subTest("shape_mismatch"):
      fake._target_state = nnx.State({
          "w": nnx.Param(jax.ShapeDtypeStruct((2, 3), jnp.bfloat16)),
      })
      with mock.patch.object(
          raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
      ):
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
          peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)

  def test_set_target_state_converts_weight_sync_param_spec_dict(self):
    fake = self._fake_trainer()
    serialized = {
        "w": datatypes.WeightSyncParamSpec(shape=(2, 2), dtype="bfloat16"),
        "nested": {
            "b": datatypes.WeightSyncParamSpec(shape=(2,), dtype="float32"),
        },
    }
    peft_trainer_v2.PeftTrainer.set_target_state(fake, serialized)
    self.assertIsInstance(fake._target_state, nnx.State)
    self.assertIsInstance(fake._target_state["w"], nnx.Param)
    self.assertEqual(
        fake._target_state["w"].value,
        jax.ShapeDtypeStruct((2, 2), jnp.bfloat16),
    )
    self.assertIsInstance(fake._target_state["nested"], nnx.State)
    self.assertEqual(
        fake._target_state["nested"]["b"].value,
        jax.ShapeDtypeStruct((2,), jnp.float32),
    )

    peft_trainer_v2.PeftTrainer.set_target_state(fake, {})
    self.assertIsInstance(fake._target_state, nnx.State)
    self.assertEmpty(fake._target_state)

    # Round-trip through prepare_weight_sync casts model weights to bfloat16.
    peft_trainer_v2.PeftTrainer.set_target_state(
        fake,
        {"w": datatypes.WeightSyncParamSpec(shape=(2, 2), dtype="bfloat16")},
    )
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
    self.assertEqual(
        fake._weight_sync_worker.bound_state["w"].value.dtype, jnp.bfloat16
    )

  def test_set_target_state_mapped_prepare_weight_sync_round_trip(self):
    fake = self._fake_trainer()
    fake.config = types.SimpleNamespace(
        mapping_config=mappings_lib.MappingConfig(
            to_hf_mappings={"w": ("vllm_model.w", (None, None))}
        )
    )
    peft_trainer_v2.PeftTrainer.set_target_state(
        fake,
        {
            "vllm_model.w": datatypes.WeightSyncParamSpec(
                shape=(2, 2), dtype="bfloat16"
            )
        },
    )
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
    bound_leaf = fake._weight_sync_worker.bound_state["vllm_model.w"].value
    self.assertEqual(bound_leaf.shape, (2, 2))
    self.assertEqual(bound_leaf.dtype, jnp.bfloat16)

  def test_set_target_state_accepts_none_and_nnx_state_and_rejects_invalid_inputs(
      self,
  ):
    fake = self._fake_trainer()
    peft_trainer_v2.PeftTrainer.set_target_state(fake, None)
    self.assertIsNone(fake._target_state)

    direct_state = nnx.State(
        {"w": nnx.Param(jax.ShapeDtypeStruct((2, 2), jnp.bfloat16))}
    )
    peft_trainer_v2.PeftTrainer.set_target_state(fake, direct_state)
    self.assertIs(fake._target_state, direct_state)

    for bad_target in (
        [1, 2],
        {"w": 1},
        {"w": [datatypes.WeightSyncParamSpec((2, 2), "float32")]},
    ):
      with self.assertRaises(TypeError):
        peft_trainer_v2.PeftTrainer.set_target_state(fake, bad_target)

  def test_set_target_metadata_round_trips(self):
    fake = self._fake_trainer()
    serialized = {
        "w": datatypes.WeightSyncParamSpec(shape=(2, 2), dtype="bfloat16"),
    }
    peft_trainer_v2.PeftTrainer.set_target_metadata(
        fake, datatypes.WeightSyncTargetMetadata(state=serialized)
    )
    self.assertIsInstance(fake._target_state, nnx.State)
    self.assertEqual(
        fake._target_state["w"].value,
        jax.ShapeDtypeStruct((2, 2), jnp.bfloat16),
    )

    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
    self.assertEqual(
        fake._weight_sync_worker.bound_state["w"].value.dtype, jnp.bfloat16
    )

    peft_trainer_v2.PeftTrainer.set_target_metadata(
        fake, datatypes.WeightSyncTargetMetadata(state=None)
    )
    self.assertIsNone(fake._target_state)

    direct_state = nnx.State(
        {"w": nnx.Param(jax.ShapeDtypeStruct((2, 2), jnp.bfloat16))}
    )
    with self.assertRaisesRegex(TypeError, "deprecated set_target_state"):
      peft_trainer_v2.PeftTrainer.set_target_metadata(
          fake, datatypes.WeightSyncTargetMetadata(state=direct_state)  # pyrefly: ignore[bad-argument-type]
      )
    self.assertIsNone(fake._target_state)

    with self.assertRaisesRegex(
        TypeError, "Expected metadata to be a WeightSyncTargetMetadata"
    ):
      peft_trainer_v2.PeftTrainer.set_target_metadata(fake, {"w": 1})  # pyrefly: ignore[bad-argument-type]

    with self.assertRaises(TypeError):
      peft_trainer_v2.PeftTrainer.set_target_metadata(
          fake, datatypes.WeightSyncTargetMetadata(state=[1, 2])  # pyrefly: ignore[bad-argument-type]
      )

  def test_hf_mapping_compiles_once_and_runs_without_target_state(self):
    class _TinyManifestModel(_TinyModel):

      def to_hf_manifest(self):
        return {
            "rules": [{
                "source_keys": ["w"],
                "target_keys": ["hf.w"],
                "ops": [{"transpose": {"axes": [1, 0]}}],
            }]
        }

    fake = self._fake_trainer(model=_TinyManifestModel())
    fake.model.w.set_value(jnp.arange(4, dtype=jnp.float32).reshape(2, 2))

    def set_destination(dtype: str):
      manifest = json.dumps({
          "rules": [{
              "source_keys": ["hf.w"],
              "target_keys": ["model.dst.w"],
              "ops": [{"reshape": {"src_shape": [2, 2], "dst_shape": [4]}}],
          }],
      })
      peft_trainer_v2.PeftTrainer.set_target_metadata(
          fake,
          datatypes.WeightSyncTargetMetadata(
              state=None,
              hf_manifest=manifest,
              param_dtypes=(("dst.w", dtype),),
          ),
      )

    with (
        mock.patch.object(
            raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
        ),
        mock.patch.object(
            hf_mapping, "to_hf_impl", wraps=hf_mapping.to_hf_impl
        ) as traced,
    ):
      set_destination("bfloat16")
      self.assertIsNone(fake._target_state)
      for _ in range(2):
        peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
      self.assertEqual(traced.call_count, 1)
      # Re-setting identical metadata preserves the compiled converter.
      set_destination("bfloat16")
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
      self.assertEqual(traced.call_count, 1)
      bound = fake._weight_sync_worker.bound_state
      self.assertEqual(bound["dst.w"].dtype, jnp.bfloat16)
      self.assertEqual(bound["dst.w"].tolist(), [0.0, 2.0, 1.0, 3.0])

      # A new destination rebuilds, and recompiles, the converter.
      set_destination("float32")
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
      self.assertEqual(traced.call_count, 2)
      self.assertEqual(
          fake._weight_sync_worker.bound_state["dst.w"].dtype, jnp.float32
      )

      # LoRA fails fast with NotImplementedError on set_target_metadata.
      fake._lora_enabled = True
      with self.assertRaisesRegex(NotImplementedError, "LoRA"):
        set_destination("float32")

  def test_set_target_metadata_rejects_lora_and_converter_errors_atomically(
      self,
  ):
    fake = self._fake_trainer()
    prior_state = nnx.State(
        {"w": nnx.Param(jax.ShapeDtypeStruct((2, 2), jnp.bfloat16))}
    )
    prior_converter = mock.Mock()
    prior_converter.matches.return_value = False
    fake._target_state = prior_state
    fake._hf_converter = prior_converter

    valid_manifest = json.dumps({
        "rules": [{
            "source_keys": ["hf.w"],
            "target_keys": ["model.dst.w"],
            "ops": [],
        }]
    })

    with self.subTest("lora_rejected_without_mutating_state"):
      fake._lora_enabled = True
      with self.assertRaisesRegex(NotImplementedError, "LoRA"):
        peft_trainer_v2.PeftTrainer.set_target_metadata(
            fake,
            datatypes.WeightSyncTargetMetadata(
                state=None,
                hf_manifest=valid_manifest,
                param_dtypes=(("dst.w", "bfloat16"),),
            ),
        )
      self.assertIs(fake._target_state, prior_state)
      self.assertIs(fake._hf_converter, prior_converter)

    with self.subTest("converter_construction_error_preserves_prior_state"):
      fake._lora_enabled = False
      with (
          mock.patch.object(
              peft_trainer_v2.hf_manifest_converter,
              "HFManifestConverter",
              side_effect=ValueError("invalid manifest"),
          ),
          self.assertRaisesRegex(ValueError, "invalid manifest"),
      ):
        peft_trainer_v2.PeftTrainer.set_target_metadata(
            fake,
            datatypes.WeightSyncTargetMetadata(
                state=None,
                hf_manifest=valid_manifest,
                param_dtypes=(("dst.w", "bfloat16"),),
            ),
        )
      self.assertIs(fake._target_state, prior_state)
      self.assertIs(fake._hf_converter, prior_converter)

    with self.subTest("lora_still_accepts_non_hf_metadata"):
      fake._lora_enabled = True
      peft_trainer_v2.PeftTrainer.set_target_metadata(
          fake,
          datatypes.WeightSyncTargetMetadata(
              state={
                  "w": datatypes.WeightSyncParamSpec(
                      shape=(2, 2), dtype="float32"
                  )
              },
          ),
      )
      self.assertEqual(
          fake._target_state["w"].value,
          jax.ShapeDtypeStruct((2, 2), jnp.float32),
      )
      self.assertIsNone(fake._hf_converter)

  def test_set_target_state_clears_prior_hf_manifest_converter(self):
    class _TinyManifestModel(_TinyModel):

      def to_hf_manifest(self):
        return {
            "rules": [{
                "source_keys": ["w"],
                "target_keys": ["hf.w"],
                "ops": [],
            }]
        }

    fake = self._fake_trainer(model=_TinyManifestModel())
    fake._sampler_type = "vanilla"
    manifest = json.dumps({
        "rules": [{
            "source_keys": ["hf.w"],
            "target_keys": ["model.dst.w"],
            "ops": [],
        }]
    })
    peft_trainer_v2.PeftTrainer.set_target_metadata(
        fake,
        datatypes.WeightSyncTargetMetadata(
            state=None,
            hf_manifest=manifest,
            param_dtypes=(("dst.w", "bfloat16"),),
        ),
    )
    self.assertIsNotNone(fake._hf_converter)

    # Falling back to deprecated set_target_state must clear _hf_converter so
    # prepare_weight_sync does not invoke the stale HF converter.
    peft_trainer_v2.PeftTrainer.set_target_state(
        fake,
        {"w": datatypes.WeightSyncParamSpec(shape=(2, 2), dtype="bfloat16")},
    )
    self.assertIsNone(fake._hf_converter)
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)
    bound = fake._weight_sync_worker.bound_state
    self.assertIsInstance(bound, nnx.State)
    self.assertEqual(bound["w"].value.dtype, jnp.bfloat16)


def _qwen3_config(
    *,
    tied: bool,
    num_layers: int = 2,
    vocab_size: int = 32,
    embed_dim: int = 64,
    hidden_dim: int = 128,
    num_heads: int = 4,
    head_dim: int = 64,
    num_kv_heads: int = 2,
) -> qwen3_model.ModelConfig:
  return qwen3_model.ModelConfig(
      num_layers=num_layers,
      vocab_size=vocab_size,
      embed_dim=embed_dim,
      hidden_dim=hidden_dim,
      num_heads=num_heads,
      head_dim=head_dim,
      num_kv_heads=num_kv_heads,
      rope_theta=10000,
      norm_eps=1e-6,
      use_tied_embedding=tied,
  )


def _qwen3_hf_config(cfg: qwen3_model.ModelConfig) -> types.SimpleNamespace:
  return types.SimpleNamespace(
      model_type="qwen3",
      vocab_size=cfg.vocab_size,
      hidden_size=cfg.embed_dim,
      intermediate_size=cfg.hidden_dim,
      num_hidden_layers=cfg.num_layers,
      num_attention_heads=cfg.num_heads,
      num_key_value_heads=cfg.num_kv_heads,
      head_dim=cfg.head_dim,
      tie_word_embeddings=cfg.use_tied_embedding,
      attention_bias=False,
  )


class _FakeRolloutMixin(
    raiden_weight_sync_mixin.RaidenDestinationWeightSyncMixin
):

  def __init__(self, state, manifest_fn):
    self.server_id = "rollout-0"
    self.config = common_configs.RolloutConfig(
        weight_sync_mode="raiden", weight_sync_use_hf_mapping=True
    )
    self.enable_raiden = True
    self.raiden_sync_delegate = None
    self._state = state
    self._manifest_fn = manifest_fn

  @property
  def transformer_state(self):
    return self._state

  def from_hf_manifest(self):
    return self._manifest_fn()


def _nest(flat: dict[str, jax.Array]) -> dict[str | int, object]:
  """Nests dotted keys into an integer-indexed layer tree like live state."""
  tree: dict[str | int, object] = {}
  for key, value in flat.items():
    *parents, leaf = key.split(".")
    node: dict[str | int, object] = tree
    for part in parents:
      idx = int(part) if part.isdigit() else part
      nxt = node.setdefault(idx, {})
      assert isinstance(nxt, dict)
      node = nxt
    node[leaf] = value
  return tree


def _vllm_jax_flat_target(
    cfg: qwen3_model.ModelConfig, dtype: jax.typing.DTypeLike
) -> dict[str, jax.Array]:
  """Mimics a `tpu_inference` Qwen3 state: `model.`-rooted, `.weight` leaves."""
  d, n, k, h, f = (
      cfg.embed_dim,
      cfg.num_heads,
      cfg.num_kv_heads,
      cfg.head_dim,
      cfg.hidden_dim,
  )
  shapes = {
      "embed_tokens.weight": (cfg.vocab_size, d),
      "norm.weight": (d,),
  }
  if not cfg.use_tied_embedding:
    shapes["lm_head.weight"] = (d, cfg.vocab_size)
  for i in range(cfg.num_layers):
    layer = f"layers.{i}"
    shapes |= {
        f"{layer}.input_layernorm.weight": (d,),
        f"{layer}.post_attention_layernorm.weight": (d,),
        f"{layer}.self_attn.q_norm.weight": (h,),
        f"{layer}.self_attn.k_norm.weight": (h,),
        f"{layer}.self_attn.q_proj.weight": (d, n, h),
        f"{layer}.self_attn.k_proj.weight": (d, k, h),
        f"{layer}.self_attn.v_proj.weight": (d, k, h),
        f"{layer}.self_attn.o_proj.weight": (n, h, d),
        f"{layer}.mlp.gate_proj.weight": (d, f),
        f"{layer}.mlp.up_proj.weight": (d, f),
        f"{layer}.mlp.down_proj.weight": (f, d),
    }
  return {
      (key if key == "lm_head.weight" else f"model.{key}"): jnp.zeros(
          shape, dtype
      )
      for key, shape in shapes.items()
  }


def _vllm_jax_target_state(
    cfg: qwen3_model.ModelConfig, dtype: jax.typing.DTypeLike
) -> nnx.State:
  return nnx.State(_nest(_vllm_jax_flat_target(cfg, dtype)))


def _randomized_qwen3(cfg: qwen3_model.ModelConfig) -> qwen3_model.Qwen3:
  """Returns a Qwen3 with distinct values in every weight, norms included."""
  model = qwen3_model.Qwen3(cfg, rngs=nnx.Rngs(params=0))
  state = nnx.state(model, nnx.Param)
  keys = iter(jax.random.split(jax.random.key(1), len(jax.tree.leaves(state))))
  nnx.update(
      model,
      jax.tree.map(
          lambda x: jax.random.normal(next(keys), x.shape, x.dtype), state
      ),
  )
  return model


def _legacy_vllm_jax(
    model: qwen3_model.Qwen3,
    cfg: qwen3_model.ModelConfig,
    dtype: jax.typing.DTypeLike,
) -> dict[str, jax.Array]:
  """`MappingConfig`'s vLLM-JAX conversion, keyed by `param_key`."""
  mapping = mappings_lib.MappingConfig.build(model=model, backend="vllm_jax")
  legacy = gen_utils.transfer_state_with_mappings(
      src_state=nnx.state(model),
      dst_state=_vllm_jax_flat_target(cfg, dtype),
      key_mappings=mapping.to_hf_mappings,
      key_mapping_hook_fns=mapping.to_hf_hook_fns,
      transpose_keys=mapping.to_hf_transpose_keys,
      reshard_fn=None,
      tp_size=1,
  )
  return {weight_utils.param_key(k): v for k, v in legacy.items()}


class HfManifestWeightSyncParityTest(parameterized.TestCase):
  """Parity and ordering tests for target_state-free HF-manifest weight sync."""

  def _fake_qwen3_trainer(self, model: qwen3_model.Qwen3):
    return types.SimpleNamespace(
        model=model,
        config=types.SimpleNamespace(),
        _target_state=None,
        _sampler_type="inprocess_vllm",
        _rollout_tp_size=1,
        _lora_enabled=False,
        _hf_converter=None,
        _weight_sync_worker=None,
        _weight_sync_worker_factory=lambda: (
            raiden_synchronizer.RaidenSynchronizer("trainer")
        ),
    )

  @parameterized.named_parameters(
      ("tied_bf16", True, jnp.bfloat16),
      ("untied_bf16", False, jnp.bfloat16),
      ("untied_f32", False, jnp.float32),
  )
  def test_vllm_jax_matches_mapping_config_bit_exactly(self, tied, dtype):
    cfg = _qwen3_config(tied=tied, head_dim=64, vocab_size=32)
    model = _randomized_qwen3(cfg)
    target = _vllm_jax_target_state(cfg, dtype)
    hf_cfg = _qwen3_hf_config(cfg)
    rollout = _FakeRolloutMixin(
        target,
        lambda: vllm_hf_manifest.build_from_hf_manifest(
            hf_cfg, tp_size=1, head_sharding_size=1, vocab_size=cfg.vocab_size
        ),
    )
    metadata = asyncio.run(rollout.get_target_metadata())

    fake = self._fake_qwen3_trainer(model)
    peft_trainer_v2.PeftTrainer.set_target_metadata(fake, metadata)
    self.assertIsNone(fake._target_state)
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)

    names, arrays = weight_utils.flatten_weights(
        fake._weight_sync_worker.bound_state
    )
    converted = {
        weight_utils.param_key(n): a for n, a in zip(names, arrays, strict=True)
    }
    expected = _legacy_vllm_jax(model, cfg, dtype)
    self.assertEqual(set(converted), set(expected))
    for key, value in converted.items():
      with self.subTest(key=key):
        self.assertEqual(value.dtype, dtype)
        np.testing.assert_array_equal(value, expected[key])

  def test_vllm_jax_padded_and_replicated_round_trip(self):
    """Tests padded vocab/head_dim & replicated KV heads through HF manifest."""
    cfg = _qwen3_config(
        tied=False,
        num_layers=2,
        vocab_size=1003,
        embed_dim=64,
        hidden_dim=128,
        num_heads=4,
        head_dim=32,
        num_kv_heads=1,
    )
    model = _randomized_qwen3(cfg)
    hf_cfg = _qwen3_hf_config(cfg)

    # tp_size=2, head_sharding_size=2 -> vocab 1003->1004, head_dim 32->128,
    # kv 1->2.
    def _build_manifest():
      return vllm_hf_manifest.build_from_hf_manifest(
          hf_cfg, tp_size=2, head_sharding_size=2, vocab_size=cfg.vocab_size
      )

    # Build target state whose shapes match the padded/replicated vLLM layout.
    d, h_pad, f, v_pad = 64, 128, 128, 1004
    padded_flat = {
        "model.embed_tokens.weight": jnp.zeros((v_pad, d), jnp.bfloat16),
        "model.norm.weight": jnp.zeros((d,), jnp.bfloat16),
        "lm_head.weight": jnp.zeros((d, v_pad), jnp.bfloat16),
    }
    for i in range(cfg.num_layers):
      p = f"model.layers.{i}"
      padded_flat |= {
          f"{p}.input_layernorm.weight": jnp.zeros((d,), jnp.bfloat16),
          f"{p}.post_attention_layernorm.weight": jnp.zeros((d,), jnp.bfloat16),
          f"{p}.self_attn.q_norm.weight": jnp.zeros((h_pad,), jnp.bfloat16),
          f"{p}.self_attn.k_norm.weight": jnp.zeros((h_pad,), jnp.bfloat16),
          f"{p}.self_attn.q_proj.weight": jnp.zeros(
              (d, 4, h_pad), jnp.bfloat16
          ),
          f"{p}.self_attn.k_proj.weight": jnp.zeros(
              (d, 2, h_pad), jnp.bfloat16
          ),
          f"{p}.self_attn.v_proj.weight": jnp.zeros(
              (d, 2, h_pad), jnp.bfloat16
          ),
          f"{p}.self_attn.o_proj.weight": jnp.zeros(
              (4, h_pad, d), jnp.bfloat16
          ),
          f"{p}.mlp.gate_proj.weight": jnp.zeros((d, f), jnp.bfloat16),
          f"{p}.mlp.up_proj.weight": jnp.zeros((d, f), jnp.bfloat16),
          f"{p}.mlp.down_proj.weight": jnp.zeros((f, d), jnp.bfloat16),
      }
    target = nnx.State(_nest(padded_flat))

    rollout = _FakeRolloutMixin(target, _build_manifest)
    metadata = asyncio.run(rollout.get_target_metadata())

    fake = self._fake_qwen3_trainer(model)
    peft_trainer_v2.PeftTrainer.set_target_metadata(fake, metadata)
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)

    bound = fake._weight_sync_worker.bound_state
    self.assertIsInstance(bound, weight_utils.OrderedWeights)
    names, arrays = weight_utils.flatten_weights(bound)
    keys = [weight_utils.param_key(n) for n in names]
    assert metadata.param_dtypes is not None
    self.assertEqual(tuple(keys), tuple(k for k, _ in metadata.param_dtypes))
    by_key = dict(zip(keys, arrays, strict=True))
    for arr in arrays:
      self.assertEqual(arr.dtype, jnp.bfloat16)

    v, h = cfg.vocab_size, cfg.head_dim
    embed = by_key["embed_tokens.weight"]
    self.assertEqual(embed.shape, (v_pad, d))
    np.testing.assert_array_equal(
        embed[:v, :],
        model.embedder.input_embedding.value.astype(jnp.bfloat16),
    )
    np.testing.assert_array_equal(
        embed[v:, :], jnp.zeros((v_pad - v, d), jnp.bfloat16)
    )

    lm_head = by_key["lm_head.weight"]
    self.assertEqual(lm_head.shape, (d, v_pad))
    np.testing.assert_array_equal(
        lm_head[:, :v], model.lm_head.w.value.astype(jnp.bfloat16)
    )
    np.testing.assert_array_equal(
        lm_head[:, v:], jnp.zeros((d, v_pad - v), jnp.bfloat16)
    )

    for i, layer in enumerate(model.layers):
      p = f"layers.{i}.self_attn"

      q_proj = by_key[f"{p}.q_proj.weight"]
      self.assertEqual(q_proj.shape, (d, 4, h_pad))
      np.testing.assert_array_equal(
          q_proj[:, :, :h], layer.attn.q_proj.w.value.astype(jnp.bfloat16)
      )
      np.testing.assert_array_equal(
          q_proj[:, :, h:], jnp.zeros((d, 4, h_pad - h), jnp.bfloat16)
      )

      for proj_name in ("k_proj", "v_proj"):
        proj = by_key[f"{p}.{proj_name}.weight"]
        self.assertEqual(proj.shape, (d, 2, h_pad))
        src_kv = (
            getattr(layer.attn, proj_name).w.value[:, 0, :].astype(jnp.bfloat16)
        )
        np.testing.assert_array_equal(proj[:, 0, :h], src_kv)
        np.testing.assert_array_equal(proj[:, 1, :h], src_kv)
        np.testing.assert_array_equal(
            proj[:, :, h:], jnp.zeros((d, 2, h_pad - h), jnp.bfloat16)
        )

      o_proj = by_key[f"{p}.o_proj.weight"]
      self.assertEqual(o_proj.shape, (4, h_pad, d))
      np.testing.assert_array_equal(
          o_proj[:, :h, :], layer.attn.o_proj.w.value.astype(jnp.bfloat16)
      )
      np.testing.assert_array_equal(
          o_proj[:, h:, :], jnp.zeros((4, h_pad - h, d), jnp.bfloat16)
      )

      for norm_name in ("q_norm", "k_norm"):
        norm = by_key[f"{p}.{norm_name}.weight"]
        self.assertEqual(norm.shape, (h_pad,))
        np.testing.assert_array_equal(
            norm[:h],
            getattr(layer.attn, norm_name).w.value.astype(jnp.bfloat16),
        )
        np.testing.assert_array_equal(
            norm[h:], jnp.zeros((h_pad - h,), jnp.bfloat16)
        )

  def test_vanilla_round_trip_is_the_direct_dtype_cast(self):
    cfg = _qwen3_config(tied=False)
    model = _randomized_qwen3(cfg)
    src_state = nnx.state(model, nnx.Param)
    target = jax.tree.map(
        lambda x: nnx.Param(jnp.zeros(x.shape, jnp.bfloat16)),
        src_state,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )
    vanilla = object.__new__(vanilla_sampler.VanillaSampler)
    vanilla.server_id = "vanilla-0"
    vanilla.config = common_configs.RolloutConfig(
        weight_sync_mode="raiden", weight_sync_use_hf_mapping=True
    )
    vanilla.enable_raiden = True
    vanilla.raiden_sync_delegate = None
    with (
        mock.patch.object(
            vanilla_sampler.VanillaSampler,
            "transformer",
            new_callable=mock.PropertyMock,
            return_value=model,
        ),
        mock.patch.object(
            vanilla_sampler.VanillaSampler,
            "transformer_state",
            new_callable=mock.PropertyMock,
            return_value=target,
        ),
    ):
      metadata = asyncio.run(vanilla.get_target_metadata())

    fake = self._fake_qwen3_trainer(model)
    peft_trainer_v2.PeftTrainer.set_target_metadata(fake, metadata)
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)

    names, arrays = weight_utils.flatten_weights(
        fake._weight_sync_worker.bound_state
    )
    converted = {
        weight_utils.param_key(n): a for n, a in zip(names, arrays, strict=True)
    }

    expected_names, expected_arrays = weight_utils.flatten_weights(
        peft_trainer_v2._cast_state_to_target_dtypes(  # pylint: disable=protected-access
            src_state, target
        )
    )
    expected = {
        weight_utils.param_key(n): a
        for n, a in zip(expected_names, expected_arrays, strict=True)
    }
    self.assertEqual(set(converted), set(expected))
    for key, value in converted.items():
      with self.subTest(key=key):
        self.assertEqual(value.dtype, jnp.bfloat16)
        np.testing.assert_array_equal(value, expected[key])

  def test_converted_tree_flattens_in_the_destination_order(self):
    """Pins the bind order Raiden's positional pairing depends on."""
    cfg = _qwen3_config(tied=False, num_layers=12, head_dim=64, vocab_size=32)
    model = _randomized_qwen3(cfg)
    target = _vllm_jax_target_state(cfg, jnp.bfloat16)
    hf_cfg = _qwen3_hf_config(cfg)
    rollout = _FakeRolloutMixin(
        target,
        lambda: vllm_hf_manifest.build_from_hf_manifest(
            hf_cfg, tp_size=1, head_sharding_size=1, vocab_size=cfg.vocab_size
        ),
    )
    metadata = asyncio.run(rollout.get_target_metadata())
    assert metadata.param_dtypes is not None
    param_order = tuple(k for k, _ in metadata.param_dtypes)

    fake = self._fake_qwen3_trainer(model)
    peft_trainer_v2.PeftTrainer.set_target_metadata(fake, metadata)
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)

    bound = fake._weight_sync_worker.bound_state
    names, arrays = weight_utils.flatten_weights(bound)
    keys = [weight_utils.param_key(n) for n in names]
    self.assertEqual(keys, list(param_order))
    self.assertLess(
        keys.index("layers.2.mlp.down_proj.weight"),
        keys.index("layers.10.mlp.down_proj.weight"),
    )
    # The lexicographic flat-dict order that this test must tell apart.
    self.assertNotEqual(sorted(keys), keys)

    # Verify ordering via RaidenSynchronizer.bind() and work_unit_metadata().
    sync = raiden_synchronizer.RaidenSynchronizer("trainer")
    sync.bind(bound)
    meta = sync.work_unit_metadata()
    self.assertEqual([v.name for v in meta.variables], list(param_order))

    expected = _legacy_vllm_jax(model, cfg, jnp.bfloat16)
    for key, value in zip(keys, arrays, strict=True):
      with self.subTest(key=key):
        np.testing.assert_array_equal(value, expected[key])

  def test_rejects_weights_the_destination_does_not_have(self):
    cfg = _qwen3_config(tied=True, head_dim=64, vocab_size=32)
    model = _randomized_qwen3(cfg)
    target = _vllm_jax_target_state(cfg, jnp.bfloat16)
    hf_cfg = _qwen3_hf_config(cfg)
    rollout = _FakeRolloutMixin(
        target,
        lambda: vllm_hf_manifest.build_from_hf_manifest(
            hf_cfg, tp_size=1, head_sharding_size=1, vocab_size=cfg.vocab_size
        ),
    )
    metadata = asyncio.run(rollout.get_target_metadata())
    assert metadata.param_dtypes is not None
    truncated_dtypes = tuple(
        (k, d) for k, d in metadata.param_dtypes if k != "norm.weight"
    )

    fake = self._fake_qwen3_trainer(model)
    peft_trainer_v2.PeftTrainer.set_target_metadata(
        fake,
        datatypes.WeightSyncTargetMetadata(
            state=None,
            hf_manifest=metadata.hf_manifest,
            param_dtypes=truncated_dtypes,
        ),
    )
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      with self.assertRaisesRegex(ValueError, "no destination counterpart"):
        peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)

  def test_vllm_jax_mixed_precision_per_key_dtypes(self):
    cfg = _qwen3_config(tied=False, head_dim=64, vocab_size=32)
    model = _randomized_qwen3(cfg)
    flat_target = _vllm_jax_flat_target(cfg, jnp.bfloat16)
    # Keep norm weights in float32 while projections stay in bfloat16.
    for key in list(flat_target):
      if "norm" in key:
        flat_target[key] = flat_target[key].astype(jnp.float32)
    target = nnx.State(_nest(flat_target))
    hf_cfg = _qwen3_hf_config(cfg)
    rollout = _FakeRolloutMixin(
        target,
        lambda: vllm_hf_manifest.build_from_hf_manifest(
            hf_cfg, tp_size=1, head_sharding_size=1, vocab_size=cfg.vocab_size
        ),
    )
    metadata = asyncio.run(rollout.get_target_metadata())
    assert metadata.param_dtypes is not None
    dtype_by_key = dict(metadata.param_dtypes)
    self.assertEqual(dtype_by_key["norm.weight"], "float32")
    self.assertEqual(dtype_by_key["embed_tokens.weight"], "bfloat16")

    fake = self._fake_qwen3_trainer(model)
    peft_trainer_v2.PeftTrainer.set_target_metadata(fake, metadata)
    with mock.patch.object(
        raiden_synchronizer, "RaidenSynchronizer", _FakeSynchronizer
    ):
      peft_trainer_v2.PeftTrainer.prepare_weight_sync(fake)

    names, arrays = weight_utils.flatten_weights(
        fake._weight_sync_worker.bound_state
    )
    converted = {
        weight_utils.param_key(n): a for n, a in zip(names, arrays, strict=True)
    }
    expected_f32 = _legacy_vllm_jax(model, cfg, jnp.float32)
    expected_bf16 = _legacy_vllm_jax(model, cfg, jnp.bfloat16)
    self.assertEqual(set(converted), set(expected_bf16))
    for key, value in converted.items():
      with self.subTest(key=key):
        expected_dtype = jnp.float32 if "norm" in key else jnp.bfloat16
        expected_val = (
            expected_f32[key]
            if expected_dtype == jnp.float32
            else expected_bf16[key]
        )
        self.assertEqual(value.dtype, expected_dtype)
        np.testing.assert_array_equal(value, expected_val)


if __name__ == "__main__":
  absltest.main()
