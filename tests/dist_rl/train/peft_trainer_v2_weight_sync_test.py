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

import os
import types
from unittest import mock
import weakref

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.train import abstract_trainer
from tunix.dist_rl.train import peft_trainer_v2
from tunix.dist_rl.weight_sync import fs_synchronizer
from tunix.dist_rl.weight_sync import raiden_synchronizer
from tunix.generate import mappings as mappings_lib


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

  def _fake_trainer(self):
    return types.SimpleNamespace(
        model=_TinyModel(),
        config=types.SimpleNamespace(),
        _target_state=None,
        _sampler_type="inprocess_vllm",
        _rollout_tp_size=1,
        _weight_sync_worker=None,
        _weight_sync_worker_factory=lambda: (
            raiden_synchronizer.RaidenSynchronizer("trainer")
        ),
    )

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

  def test_set_target_metadata_conforms_and_round_trips(self):
    spec_trainer = mock.create_autospec(
        peft_trainer_v2.PeftTrainer, instance=True
    )
    self.assertIsInstance(spec_trainer, abstract_trainer.TargetMetadataTrainer)

    fake = self._fake_trainer()
    serialized = {
        "w": datatypes.WeightSyncParamSpec(shape=(2, 2), dtype="bfloat16"),
    }
    peft_trainer_v2.PeftTrainer.set_target_metadata(
        fake, datatypes.TargetMetadata(state=serialized)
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
        fake, datatypes.TargetMetadata(state=None)
    )
    self.assertIsNone(fake._target_state)

    direct_state = nnx.State(
        {"w": nnx.Param(jax.ShapeDtypeStruct((2, 2), jnp.bfloat16))}
    )
    peft_trainer_v2.PeftTrainer.set_target_metadata(
        fake, datatypes.TargetMetadata(state=direct_state)
    )
    self.assertIs(fake._target_state, direct_state)

    with self.assertRaisesRegex(
        TypeError, "Expected metadata to be a TargetMetadata"
    ):
      peft_trainer_v2.PeftTrainer.set_target_metadata(fake, {"w": 1})  # pyrefly: ignore[bad-argument-type]

    with self.assertRaises(TypeError):
      peft_trainer_v2.PeftTrainer.set_target_metadata(
          fake, datatypes.TargetMetadata(state=[1, 2])
      )


if __name__ == "__main__":
  absltest.main()
