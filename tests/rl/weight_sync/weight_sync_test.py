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

"""Unit and integration tests for weight synchronization contract and execution."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import inspect
import math
import multiprocessing
from multiprocessing import connection
import threading
import time
from typing import Any, Optional

from absl.testing import absltest
from flax import nnx
import jax.numpy as jnp
import numpy as np
import optax
from tunix.generate import base_sampler
from tunix.generate import utils as gen_utils
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import fault_tolerance_manager
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import abstract_worker
from tunix.rl.infra.worker import rollout_worker
from tunix.rl.infra.worker import trainer_worker
from tunix.rl.rollout import inprocess_vllm_sampler
from tunix.rl.rollout import sampler as base_sampler_lib
from tunix.rl.rollout import vanilla_sampler
from tunix.rl.train import peft_trainer_v2
from tunix.rl.weight_sync import raiden_handler
from tunix.rl.weight_sync import raiden_synchronizer
from tunix.rl.weight_sync import raiden_weight_sync_delegate
from tunix.rl.weight_sync import weight_sync
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.tests import test_common
from tunix.tests.rl import worker_registry_testing
from tunix.utils import reshard

TrainingConfig = peft_trainer_v2.TrainingConfig
PeftTrainer = peft_trainer_v2.PeftTrainer
TrainerWorker = trainer_worker.TrainerWorker
RolloutConfig = rollout_worker.RolloutConfig
WeightSyncMode = weight_sync.WeightSyncMode

# How long a worker process gets to answer one request. The first request also
# covers starting the interpreter and importing JAX; the toy model answers every
# later request in well under a second.
_WORKER_REPLY_TIMEOUT_SECS = 180.0
# How often a pending request checks that the worker process is still alive.
_WORKER_LIVENESS_POLL_SECS = 1.0
# How long a worker gets to exit after "stop" before it is terminated.
_WORKER_STOP_GRACE_SECS = 5.0


def _tensor(**overrides) -> weight_sync.TensorMetadata:
  fields = dict(
      name="w",
      shape=(8, 4),
      mesh_shape=(1, 2),
      layout=(1, 0),
      item_size=4,
      sharding_spec=("", "tp"),
  )
  fields.update(overrides)
  return weight_sync.TensorMetadata(**fields)


class WorkUnitIdTest(absltest.TestCase):

  def test_preserves_the_complete_transport_neutral_identity(self):
    unit = weight_sync.WorkUnitId(
        job_name="trainer",
        job_replica_id="host-2",
        data_name="model.layers.0.mlp.weight",
        data_replica_idx=3,
    )

    self.assertEqual(unit.job_name, "trainer")
    self.assertEqual(unit.job_replica_id, "host-2")
    self.assertEqual(unit.data_name, "model.layers.0.mlp.weight")
    self.assertEqual(unit.data_replica_idx, 3)

  def test_rejects_an_empty_job_or_negative_replica(self):
    with self.assertRaisesRegex(ValueError, "job_name"):
      weight_sync.WorkUnitId(job_name="")
    with self.assertRaisesRegex(ValueError, "non-negative"):
      weight_sync.WorkUnitId(job_name="trainer", data_replica_idx=-1)


class TensorMetadataTest(absltest.TestCase):

  def test_accepts_partial_layout_and_replicated_dimensions(self):
    tensor = _tensor(layout=(-1, 0))

    self.assertEqual(tensor.layout, (-1, 0))
    self.assertEqual(tensor.sharding_spec, ("", "tp"))

  def test_accepts_global_shard_indices(self):
    tensor = _tensor(global_shard_indices=(0, 2))
    self.assertEqual(tensor.global_shard_indices, (0, 2))

  def test_rejects_an_empty_name_or_invalid_shape(self):
    with self.assertRaisesRegex(ValueError, "name"):
      _tensor(name="")
    for shape in ((), (8, 0), (-1, 4), (True, 4)):
      with self.subTest(shape=shape):
        with self.assertRaisesRegex(ValueError, "invalid shape"):
          _tensor(shape=shape)

  def test_rejects_invalid_mesh_or_layout_rank(self):
    with self.assertRaisesRegex(ValueError, "mesh_shape"):
      _tensor(mesh_shape=(2,))
    with self.assertRaisesRegex(ValueError, "positive dimensions"):
      _tensor(mesh_shape=(1, 0))
    with self.assertRaisesRegex(ValueError, "layout"):
      _tensor(layout=(0,))

  def test_rejects_invalid_item_size_or_layer_index(self):
    for bad_item_size in (0, -2, True, False):
      with self.subTest(item_size=bad_item_size):
        with self.assertRaisesRegex(ValueError, "item_size"):
          _tensor(item_size=bad_item_size)
    with self.assertRaisesRegex(ValueError, "layer_idx"):
      _tensor(layer_idx=-1)

  def test_rejects_invalid_sharding_spec(self):
    with self.assertRaisesRegex(ValueError, "sharding_spec"):
      _tensor(sharding_spec=("tp",))
    with self.assertRaisesRegex(ValueError, "may not shard two"):
      _tensor(sharding_spec=("tp", "tp"))

  def test_patch_tensor_metadata_builds_source_and_destination_patches(self):
    src_w = _tensor(
        name="moe/wi",
        shape=(16, 64),
        mesh_shape=(2, 4),
        sharding_spec=("e", "f"),
        global_shard_indices=tuple(range(8)),
    )
    src_patch = weight_sync.patch_tensor_metadata(
        src_w, segment_words=40, layer_idx=2, patch_capacity=23
    )
    self.assertEqual(src_patch.name, "moe/wi#delta_patch")
    self.assertEqual(src_patch.shape, (2, 4, 40))
    self.assertEqual(src_patch.mesh_shape, (2, 4, 1))
    self.assertEqual(src_patch.layout, (2, 1, 0))
    self.assertEqual(src_patch.item_size, weight_sync.PATCH_ITEM_SIZE)
    self.assertEqual(src_patch.layer_idx, 2)
    self.assertEqual(src_patch.sharding_spec, ("e", "f", ""))
    self.assertEqual(src_patch.global_shard_indices, src_w.global_shard_indices)
    self.assertEqual(src_patch.patch_capacity, 23)

    dst_w = _tensor(
        name="moe/wi",
        shape=(16, 64),
        mesh_shape=(2, 1),
        sharding_spec=(),
        global_shard_indices=(0, 1),
    )
    dst_patch = weight_sync.patch_tensor_metadata(
        dst_w, source_mesh_shape=(2, 4), segment_words=40, layer_idx=2
    )
    self.assertEqual(dst_patch.shape, (2, 4, 40))
    self.assertEqual(dst_patch.mesh_shape, (2, 1, 1))
    self.assertEqual(dst_patch.sharding_spec, ())
    self.assertIsNone(dst_patch.patch_capacity)

    with self.assertRaisesRegex(ValueError, "source_mesh_shape"):
      weight_sync.patch_tensor_metadata(
          dst_w, source_mesh_shape=(2,), segment_words=40, layer_idx=2
      )


class NeutralContractTest(absltest.TestCase):

  def test_work_unit_metadata_carries_a_multi_tensor_manifest(self):
    tensors = (_tensor(name="w0"), _tensor(name="w1", layer_idx=1))
    metadata = weight_sync.WorkUnitMetadata(
        unit=weight_sync.WorkUnitId("trainer"),
        variables=tensors,
        mesh_shape=(1, 2),
        mesh_axes=("fsdp", "tp"),
    )

    self.assertEqual(metadata.variables, tensors)
    self.assertEqual(metadata.mesh_axes, ("fsdp", "tp"))

  def test_from_dict_preserves_global_shard_indices(self):
    d = {
        "unit": {"job_name": "rollout", "job_replica_id": "0"},
        "shards": ["10.0.0.1:8000"],
        "variables": [{
            "name": "layer0",
            "shape": [1024, 1024],
            "mesh_shape": [4, 1],
            "layout": [1, 0],
            "item_size": 4,
            "layer_idx": 0,
            "sharding_spec": ["x", ""],
            "global_shard_indices": [0, 2],
        }],
    }
    meta = weight_sync.dict_to_metadata(d)
    self.assertLen(meta.variables, 1)
    self.assertEqual(meta.variables[0].global_shard_indices, (0, 2))

  def test_handler_boundary_exposes_no_raiden_types(self):
    with self.assertRaises(TypeError):
      weight_sync.WeightSyncHandler()
    for method_name in ("register_work_unit", "transfer"):
      signature = inspect.signature(
          getattr(weight_sync.WeightSyncHandler, method_name)
      )
      self.assertNotIn("Raiden", str(signature))
    self.assertFalse(hasattr(weight_sync.TensorMetadata, "to_proto"))

  def test_module_does_not_expose_the_raiden_implementation(self):
    self.assertFalse(hasattr(weight_sync, "RaidenHandler"))
    self.assertFalse(hasattr(weight_sync, "RaidenTransferOptions"))
    self.assertFalse(hasattr(weight_sync, "raiden_controller"))
    self.assertFalse(hasattr(weight_sync, "create_weight_synchronizer"))

  def test_fs_mode_and_artifact_metadata_roundtrip(self):
    self.assertEqual(weight_sync.WeightSyncMode.FS.value, "fs")
    with self.assertRaisesRegex(ValueError, "artifact_uri"):
      weight_sync.WorkUnitMetadata(
          unit=weight_sync.WorkUnitId("trainer"), artifact_uri="   "
      )

    meta = weight_sync.dict_to_metadata({
        "unit": {"job_name": "trainer"},
        "artifact_uri": "gs://bucket/step_1_r1",
        "checksums": {"w": 2.0, "__grand_total__": 2.0, "__tensor_count__": 1},
    })
    self.assertEqual(meta.artifact_uri, "gs://bucket/step_1_r1")
    self.assertEqual(meta.checksums["__tensor_count__"], 1)
    self.assertIsInstance(hash(meta), int)
    # A dict-valued `checksums` must not make the frozen metadata unhashable.
    without_checksums = dataclasses.replace(meta, checksums=None)
    self.assertEqual(hash(meta), hash(without_checksums))
    self.assertNotEqual(meta, without_checksums)

  def test_work_unit_metadata_auto_h2d_roundtrip_and_validation(self):
    default_meta = weight_sync.WorkUnitMetadata(
        unit=weight_sync.WorkUnitId("rollout")
    )
    self.assertIsNone(default_meta.auto_h2d)

    for value in (None, False, True):
      with self.subTest(auto_h2d=value):
        raw = {"unit": {"job_name": "rollout"}}
        if value is not None:
          raw["auto_h2d"] = value
        meta = weight_sync.dict_to_metadata(raw)
        self.assertIs(meta.auto_h2d, value)
        self.assertIsInstance(hash(meta), int)

    for bad_value in ("false", 0, 1):
      with self.subTest(bad_value=bad_value):
        with self.assertRaisesRegex(TypeError, "auto_h2d"):
          weight_sync.WorkUnitMetadata(
              unit=weight_sync.WorkUnitId("rollout"),
              auto_h2d=bad_value,
          )
        with self.assertRaisesRegex(TypeError, "auto_h2d"):
          weight_sync.dict_to_metadata(
              {"unit": {"job_name": "rollout"}, "auto_h2d": bad_value}
          )

  def test_work_unit_metadata_delta_device_statuses_roundtrip_and_validation(
      self,
  ):
    default_meta = weight_sync.WorkUnitMetadata(
        unit=weight_sync.WorkUnitId("trainer")
    )
    self.assertEqual(default_meta.delta_device_statuses, ())
    self.assertIsInstance(hash(default_meta), int)
    self.assertEqual(
        weight_sync.WorkUnitMetadata.from_dict(
            dataclasses.asdict(default_meta)
        ),
        default_meta,
    )

    for raw_statuses, expected in (
        (None, ()),
        ([], ()),
        (["ok", "overflow"], ("ok", "overflow")),
        (("no_base",), ("no_base",)),
    ):
      with self.subTest(raw_statuses=raw_statuses):
        raw = {"unit": {"job_name": "trainer"}}
        if raw_statuses is not None:
          raw["delta_device_statuses"] = raw_statuses
        meta = weight_sync.dict_to_metadata(raw)
        self.assertEqual(meta.delta_device_statuses, expected)
        self.assertIsInstance(hash(meta), int)
        self.assertEqual(
            weight_sync.WorkUnitMetadata.from_dict(dataclasses.asdict(meta)),
            meta,
        )

    explicit_none = weight_sync.dict_to_metadata(
        {"unit": {"job_name": "trainer"}, "delta_device_statuses": None}
    )
    self.assertEqual(explicit_none.delta_device_statuses, ())

    for bad_direct in (["ok"], "ok", (1,), (None,)):
      with self.subTest(bad_direct=bad_direct):
        with self.assertRaisesRegex(TypeError, "delta_device_statuses"):
          weight_sync.WorkUnitMetadata(
              unit=weight_sync.WorkUnitId("trainer"),
              delta_device_statuses=bad_direct,
          )

    for bad_dict_val in (
        "",
        "ok",
        b"",
        b"ok",
        bytearray(b""),
        bytearray(b"ok"),
        1,
        {"ok": True},
        [1],
    ):
      with self.subTest(bad_dict_val=bad_dict_val):
        with self.assertRaisesRegex(TypeError, "delta_device_statuses"):
          weight_sync.dict_to_metadata({
              "unit": {"job_name": "trainer"},
              "delta_device_statuses": bad_dict_val,
          })

    for empty_entry in (("",), ("  ",)):
      with self.subTest(empty_entry=empty_entry):
        with self.assertRaisesRegex(ValueError, "delta_device_statuses"):
          weight_sync.WorkUnitMetadata(
              unit=weight_sync.WorkUnitId("trainer"),
              delta_device_statuses=empty_entry,
          )

  def test_work_unit_metadata_d2h_s_roundtrip_validation_and_equality(self):
    default_meta = weight_sync.WorkUnitMetadata(
        unit=weight_sync.WorkUnitId("trainer")
    )
    self.assertIsNone(default_meta.d2h_s)
    self.assertIsInstance(hash(default_meta), int)
    self.assertTrue(
        any(
            f.name == "d2h_s" and f.init
            for f in dataclasses.fields(default_meta)
        )
    )

    for raw_val, expected in (
        (None, None),
        (0, 0.0),
        (0.0, 0.0),
        (-0.0, 0.0),
        (2, 2.0),
        (1.25, 1.25),
        (np.float32(0.5), 0.5),
        (np.int64(3), 3.0),
    ):
      with self.subTest(d2h_s=raw_val):
        raw = {"unit": {"job_name": "trainer"}}
        if raw_val is not None:
          raw["d2h_s"] = raw_val
        meta = weight_sync.dict_to_metadata(raw)
        if expected is None:
          self.assertIsNone(meta.d2h_s)
        else:
          self.assertIsInstance(meta.d2h_s, float)
          self.assertEqual(meta.d2h_s, expected)
          if expected == 0.0:
            self.assertEqual(math.copysign(1.0, meta.d2h_s), 1.0)
        self.assertEqual(meta, default_meta)
        self.assertEqual(hash(meta), hash(default_meta))
        roundtripped = weight_sync.WorkUnitMetadata.from_dict(
            dataclasses.asdict(meta)
        )
        self.assertEqual(roundtripped, meta)
        self.assertEqual(roundtripped.d2h_s, meta.d2h_s)

    replaced = dataclasses.replace(default_meta, d2h_s=0.42)
    self.assertEqual(replaced.d2h_s, 0.42)
    self.assertEqual(replaced, default_meta)
    self.assertEqual(hash(replaced), hash(default_meta))
    other_timing = dataclasses.replace(default_meta, d2h_s=1.75)
    self.assertEqual(replaced, other_timing)
    self.assertEqual(hash(replaced), hash(other_timing))

    for bad_val in (
        True,
        False,
        np.bool_(True),
        "1.5",
        [0.1],
        -0.01,
        -1,
        10**400,
        float("nan"),
        float("inf"),
        float("-inf"),
    ):
      with self.subTest(bad_val=bad_val):
        with self.assertLogs(weight_sync._logger, level="WARNING") as logs:
          direct = weight_sync.WorkUnitMetadata(
              unit=weight_sync.WorkUnitId("trainer"),
              d2h_s=bad_val,
          )
        self.assertIsNone(direct.d2h_s)
        self.assertEqual(direct, default_meta)
        self.assertTrue(any("d2h_s" in line for line in logs.output))

        with self.assertLogs(weight_sync._logger, level="WARNING") as dict_logs:
          from_dict = weight_sync.dict_to_metadata({
              "unit": {"job_name": "trainer"},
              "d2h_s": bad_val,
          })
        self.assertIsNone(from_dict.d2h_s)
        self.assertEqual(from_dict, default_meta)
        self.assertTrue(any("d2h_s" in line for line in dict_logs.output))

  def test_tensor_metadata_patch_capacity_roundtrip_and_validation(self):
    default_var = weight_sync.TensorMetadata(
        name="w",
        shape=(4, 8),
        mesh_shape=(2, 2),
        layout=(1, 0),
        item_size=2,
    )
    self.assertIsNone(default_var.patch_capacity)
    self.assertIsInstance(hash(default_var), int)

    patch_var = weight_sync.TensorMetadata(
        name="w" + weight_sync.PATCH_NAME_SUFFIX,
        shape=(2, 2, 128),
        mesh_shape=(2, 2, 1),
        layout=(2, 1, 0),
        item_size=4,
        layer_idx=1,
        patch_capacity=64,
    )
    meta = weight_sync.WorkUnitMetadata(
        unit=weight_sync.WorkUnitId("trainer"),
        variables=(default_var, patch_var),
    )
    self.assertEqual(
        weight_sync.WorkUnitMetadata.from_dict(dataclasses.asdict(meta)),
        meta,
    )
    self.assertIsInstance(hash(meta), int)

    with self.assertRaisesRegex(ValueError, "patch_capacity"):
      weight_sync.TensorMetadata(
          name="w",
          shape=(4, 8),
          mesh_shape=(2, 2),
          layout=(1, 0),
          item_size=2,
          patch_capacity=64,
      )

    for bad_cap in (0, -1, True, False, 1.5, "64"):
      with self.subTest(bad_cap=bad_cap):
        with self.assertRaisesRegex(ValueError, "patch_capacity"):
          weight_sync.TensorMetadata(
              name="w#delta_patch",
              shape=(2, 2, 128),
              mesh_shape=(2, 2, 1),
              layout=(2, 1, 0),
              item_size=4,
              patch_capacity=bad_cap,
          )

  def test_work_unit_metadata_validates_global_shape_and_item_size(self):
    for bad_shape in ((), (-4,), (4, 0), (True,), (2.0,)):
      with self.subTest(global_shape=bad_shape):
        with self.assertRaisesRegex(ValueError, "global_shape"):
          weight_sync.WorkUnitMetadata(
              unit=weight_sync.WorkUnitId("trainer"),
              global_shape=bad_shape,
          )
        with self.assertRaisesRegex(ValueError, "global_shape"):
          weight_sync.dict_to_metadata(
              {"unit": {"job_name": "trainer"}, "global_shape": list(bad_shape)}
          )

    for bad_item_size in (0, -4, True, False, 2.5, "4"):
      with self.subTest(item_size=bad_item_size):
        with self.assertRaisesRegex(ValueError, "item_size"):
          weight_sync.WorkUnitMetadata(
              unit=weight_sync.WorkUnitId("trainer"),
              item_size=bad_item_size,
          )
        with self.assertRaisesRegex(ValueError, "item_size"):
          weight_sync.dict_to_metadata(
              {"unit": {"job_name": "trainer"}, "item_size": bad_item_size}
          )
        with self.assertRaisesRegex(ValueError, "item_size"):
          weight_sync.dict_to_metadata({
              "unit": {"job_name": "trainer"},
              "variables": [{
                  "name": "layer0",
                  "shape": [4, 4],
                  "mesh_shape": [1, 1],
                  "layout": [1, 0],
                  "item_size": bad_item_size,
              }],
          })
        fake_var = type(
            "_FakeVar",
            (),
            {
                "name": "layer0",
                "shape": (4, 4),
                "mesh_shape": (1, 1),
                "layout": (1, 0),
                "item_size": bad_item_size,
            },
        )()
        with self.assertRaisesRegex(ValueError, "item_size"):
          weight_sync.dict_to_metadata(
              {"unit": {"job_name": "trainer"}, "variables": [fake_var]}
          )


class MockVllmSampler(base_sampler.BaseSampler):
  """Mock vLLM sampler exposing VllmToyTransformer state and update_params."""

  model_runner = None

  def __init__(self, config: test_common.ModelConfig, *, rngs: nnx.Rngs):
    self._transformer = test_common.VllmToyTransformer(config, rngs=rngs)
    self._transformer_state = nnx.state(self._transformer)
    self.mesh = None

  @property
  def transformer(self) -> nnx.Module:
    return self._transformer

  @property
  def transformer_state(self) -> Any:
    return self._transformer_state

  @transformer_state.setter
  def transformer_state(self, state: Any) -> None:
    self._transformer_state = state

  def update_params(
      self,
      params: Any,
      filter_types: Optional[tuple[Any, ...]] = None,
  ) -> None:
    del filter_types
    converted = gen_utils.transfer_state_with_mappings(
        src_state=params,
        dst_state=self._transformer_state,
        key_mappings=test_common.TOY_TRANSFORMER_TO_HF_MAPPINGS,
        reshard_fn=reshard.reshard_pytree,
    )
    self._transformer_state = converted

  def __call__(self, *args, **kwargs):
    return base_sampler.SamplerOutput(
        text=["mock completion"],
        logits=None,
        tokens=np.array([1, 2, 3], dtype=np.int32),
        padded_prompt_tokens=np.array([[1]], dtype=np.int32),
        logprobs=None,
    )

  def tokenize(self, input_string: str) -> np.ndarray:
    del input_string
    return np.array([1, 2], dtype=np.int32)

  def pause(self, mode: str = "keep", *, clear_cache: bool = False) -> None:
    del mode, clear_cache

  def resume(self) -> None:
    pass

  def stop(self) -> None:
    pass


def _to_flat_dict(state: Any) -> dict[str, Any]:
  if hasattr(state, "flat_state"):
    return {
        ".".join(str(p) for p in path): var for path, var in state.flat_state()
    }
  return dict(state)


def _trainer_process_fn(
    conn,
    model_config_kwargs: dict[str, Any],
    sampler_type: str,
    target_state: Any,
):
  model_config = test_common.ModelConfig(**model_config_kwargs)
  toy_trainer_model = test_common.ToyTransformer(model_config, rngs=nnx.Rngs(0))
  # Initialize any lazy module parameters
  toy_trainer_model(
      jnp.zeros((1, 4), dtype=jnp.int32), jnp.zeros((1, 4), dtype=jnp.int32)
  )
  trainer_config = TrainingConfig(
      eval_every_n_steps=2,
      max_steps=10,
  )
  trainer = PeftTrainer(
      model=toy_trainer_model,
      optimizer=optax.sgd(1e-3),
      training_config=trainer_config,
      sampler_type=sampler_type,
  )
  if target_state is not None:
    trainer.set_target_state(target_state)
  while True:
    try:
      msg = conn.recv()
    except EOFError:
      break
    cmd = msg[0]
    if cmd == "prepare_weight_sync":
      try:
        res = trainer.prepare_weight_sync(sync_request=msg[1])
        conn.send(("ok", res))
      except Exception as e:  # pylint: disable=broad-exception-caught
        conn.send(("error", str(e)))
    elif cmd == "release_weight_sync":
      try:
        res = trainer.release_weight_sync(sync_request=msg[1])
        conn.send(("ok", res))
      except Exception as e:  # pylint: disable=broad-exception-caught
        conn.send(("error", str(e)))
    elif cmd == "set_embedding_fill":
      val = float(msg[1])
      toy_trainer_model.emb.embedding.value = (
          jnp.ones_like(toy_trainer_model.emb.embedding.value) * val
      )
      conn.send(("ok", np.array(toy_trainer_model.emb.embedding.value)))
    elif cmd == "stop":
      break
    else:
      conn.send(("error", f"unknown command {cmd!r}"))


def _rollout_process_fn(
    conn,
    model_config_kwargs: dict[str, Any],
    sampler_type: str,
    adapter_config_kwargs: dict[str, Any],
    server_id: str | None = None,
    auto_h2d: bool = True,
):
  model_config = test_common.ModelConfig(**model_config_kwargs)
  if server_id is None:
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        auto_h2d=auto_h2d
    )
  else:
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        server_id=server_id,
        auto_h2d=auto_h2d,
    )
  adapter_config = RolloutConfig(**adapter_config_kwargs)

  if sampler_type == "vanilla":
    vanilla_model = test_common.ToyTransformer(model_config, rngs=nnx.Rngs(1))
    vanilla_model(
        jnp.zeros((1, 4), dtype=jnp.int32), jnp.zeros((1, 4), dtype=jnp.int32)
    )
    adapter = vanilla_sampler.VanillaSampler(
        server_id=server_id or "vanilla_sampler_coord_0",
        transformer=vanilla_model,
        tokenizer=test_common.MockVocab(),
        config=adapter_config,
        raiden_sync_delegate=delegate,
    )
  else:
    mock_vllm_sampler = MockVllmSampler(model_config, rngs=nnx.Rngs(1))
    adapter = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id=server_id or "vllm_sampler_coord_0",
        tokenizer=test_common.MockVocab(),
        config=adapter_config,
        raiden_sync_delegate=delegate,
    )
    adapter.vllm_sampler = mock_vllm_sampler

  while True:
    try:
      msg = conn.recv()
    except EOFError:
      break
    cmd = msg[0]
    if cmd == "get_target_state":
      conn.send(("ok", adapter.get_target_state()))
    elif cmd == "bind_weight_sync":
      try:
        res = asyncio.run(adapter.bind_weight_sync())
        conn.send(("ok", res))
      except Exception as e:  # pylint: disable=broad-exception-caught
        conn.send(("error", str(e)))
    elif cmd == "get_weight_sync_metadata":
      try:
        res = asyncio.run(adapter.get_weight_sync_metadata())
        conn.send(("ok", res))
      except Exception as e:  # pylint: disable=broad-exception-caught
        conn.send(("error", str(e)))
    elif cmd == "pre_weight_sync":
      try:
        res = asyncio.run(adapter.pre_weight_sync(msg[1]))
        conn.send(("ok", res))
      except Exception as e:  # pylint: disable=broad-exception-caught
        conn.send(("error", str(e)))
    elif cmd == "weight_sync":
      try:
        res = asyncio.run(adapter.weight_sync(msg[1]))
        conn.send(("ok", res))
      except Exception as e:  # pylint: disable=broad-exception-caught
        conn.send(("error", str(e)))
    elif cmd == "post_weight_sync":
      try:
        res = asyncio.run(adapter.post_weight_sync(msg[1]))
        conn.send(("ok", res))
      except Exception as e:  # pylint: disable=broad-exception-caught
        conn.send(("error", str(e)))
    elif cmd == "abort_weight_sync":
      try:
        res = asyncio.run(adapter.abort_weight_sync(msg[1]))
        conn.send(("ok", res))
      except Exception as e:  # pylint: disable=broad-exception-caught
        conn.send(("error", str(e)))
    elif cmd == "get_weight_sync_status":
      try:
        res = asyncio.run(adapter.get_weight_sync_status())
        conn.send(("ok", res))
      except Exception as e:  # pylint: disable=broad-exception-caught
        conn.send(("error", str(e)))
    elif cmd == "is_bounded":
      conn.send(("ok", delegate.is_bounded()))
    elif cmd == "get_embedding":
      conn.send(("ok", np.array(adapter.transformer.emb.embedding.value)))
    elif cmd == "stop":
      break
    else:
      conn.send(("error", f"unknown command {cmd!r}"))


def _spawn_context() -> multiprocessing.context.SpawnContext:
  """Returns the context that starts each worker in a fresh interpreter."""
  return multiprocessing.get_context("spawn")


class _WorkerProcess:
  """A worker in a spawned process, driven by blocking request/reply messages.

  No wait for a reply is unbounded, so a worker that crashes or wedges fails
  the test promptly instead of hanging it until the CI job is killed:

  * Only the child keeps its end of the pipe, so a worker that exits shows up
    as a closed connection rather than as a reply that never comes.
  * Every reply has a deadline, and a pending request notices within
    `_WORKER_LIVENESS_POLL_SECS` that the worker process has died.
  * After a failed request the worker refuses further requests: the failed
    request may still be in flight, and its late reply would otherwise be read
    as the answer to the next one.
  * `shutdown()` escalates to SIGTERM and then SIGKILL. A worker left running
    would otherwise hang the interpreter at exit, where `multiprocessing` joins
    non-daemon children without a timeout.

  Requests block the calling thread, including the event loop when the async
  proxies below issue them. That suits these tests, whose coordinator drives
  one source and one destination through one phase at a time, but it also
  means the coordinator's own asyncio phase deadlines cannot fire while a
  request is pending; the reply deadline is what bounds it.
  """

  def __init__(
      self, name: str, target: Callable[..., None], *args: Any
  ) -> None:
    """Starts `target(conn, *args)` in a spawned process.

    Args:
      name: Name of the process, also used in error messages.
      target: Module-level request loop to run in the child. It receives the
        child's end of the pipe followed by `args`.
      *args: Picklable arguments forwarded to `target`.
    """
    ctx = _spawn_context()
    self._name = name
    self._failure: Optional[str] = None
    self._conn, child_conn = ctx.Pipe()
    self._process = ctx.Process(
        target=target, args=(child_conn, *args), name=name
    )
    try:
      self._process.start()
    finally:
      child_conn.close()

  @property
  def name(self) -> str:
    return self._name

  @property
  def process(self) -> multiprocessing.process.BaseProcess:
    """The underlying process, for tests that observe or kill it directly."""
    return self._process

  def request(
      self,
      command: str,
      *payload: Any,
      timeout: float = _WORKER_REPLY_TIMEOUT_SECS,
  ) -> Any:
    """Sends one request to the worker and returns the result it replies with.

    Args:
      command: Name of the request, as understood by the worker's loop.
      *payload: Picklable request arguments.
      timeout: Seconds to wait for the reply.

    Returns:
      The result in the worker's ("ok", result) reply.

    Raises:
      RuntimeError: The worker replied with an error, exited before replying,
        or is unusable because an earlier request failed.
      TimeoutError: No reply arrived within `timeout` seconds.
    """
    if self._failure is not None:
      raise RuntimeError(
          f"{self._name} is unusable after an earlier failed request:"
          f" {self._failure}"
      )
    try:
      status, result = self._round_trip(command, payload, timeout)
    except BaseException as e:
      self._failure = f"{command!r}: {e}"
      raise
    if status != "ok":
      raise RuntimeError(f"{self._name} failed {command!r}: {result}")
    return result

  def _round_trip(
      self, command: str, payload: tuple[Any, ...], timeout: float
  ) -> tuple[str, Any]:
    try:
      self._conn.send((command, *payload))
    except (BrokenPipeError, ConnectionResetError) as e:
      raise self._exit_error(command) from e
    deadline = time.monotonic() + timeout
    while not self._conn.poll(
        min(_WORKER_LIVENESS_POLL_SECS, max(0.0, deadline - time.monotonic()))
    ):
      if not self._process.is_alive() and not self._conn.poll(0):
        raise self._exit_error(command)
      if time.monotonic() >= deadline:
        raise TimeoutError(
            f"{self._name} did not answer {command!r} within {timeout:g}s"
        )
    try:
      return self._conn.recv()
    except (EOFError, OSError) as e:
      # EOF, a reset, or a message cut short: the worker died while answering.
      raise self._exit_error(command) from e

  def _exit_error(self, command: str) -> RuntimeError:
    self._process.join(_WORKER_STOP_GRACE_SECS)
    return RuntimeError(
        f"{self._name} exited with code {self._process.exitcode} before"
        f" answering {command!r}"
    )

  def shutdown(self) -> None:
    """Stops the worker, escalating to SIGTERM and SIGKILL if it lingers.

    Safe to call more than once.
    """
    try:
      if self._failure is None and self._process.is_alive():
        try:
          self._conn.send(("stop",))
        except OSError:
          pass  # The worker already exited; there is nothing left to stop.
        self._process.join(_WORKER_STOP_GRACE_SECS)
      if self._process.is_alive():
        self._process.terminate()
        self._process.join(_WORKER_STOP_GRACE_SECS)
      if self._process.is_alive():
        self._process.kill()
        self._process.join(_WORKER_STOP_GRACE_SECS)
    finally:
      self._conn.close()


def _never_answer(conn: connection.Connection) -> None:
  """Request loop of a worker stuck in a native call: it never replies."""
  del conn
  threading.Event().wait()


class _RemoteWorkerProxy(abstract_worker.Worker):
  """Base proxy for a worker running in a separate test process."""

  def __init__(self, worker: _WorkerProcess, role: datatypes.Role):
    self._worker = worker
    self._info = datatypes.WorkerInfo(
        worker_id=worker.name,
        instance_id=f"{worker.name}-1",
        roles=frozenset({role.value}),
    )

  def info(self) -> datatypes.WorkerInfo:
    return self._info

  def initialize(self) -> datatypes.Response:
    raise NotImplementedError(
        "Lifecycle methods are not used in WeightSyncE2ETest."
    )

  def compile(self, dummy_data: Any) -> datatypes.Response:
    raise NotImplementedError(
        "Lifecycle methods are not used in WeightSyncE2ETest."
    )

  def start(self) -> datatypes.Response:
    raise NotImplementedError(
        "Lifecycle methods are not used in WeightSyncE2ETest."
    )

  def stop(self, *, abort: bool = False) -> datatypes.Response:
    del abort
    raise NotImplementedError(
        "Lifecycle methods are not used in WeightSyncE2ETest."
    )

  def heartbeat(self) -> datatypes.HealthReport:
    raise NotImplementedError(
        "Lifecycle methods are not used in WeightSyncE2ETest."
    )


class RemoteTrainerWorker(_RemoteWorkerProxy):
  """Proxy to communicate with TrainerWorker running in a separate process."""

  def __init__(self, worker: _WorkerProcess):
    super().__init__(worker, datatypes.Role.ACTOR)
    self.prepare_calls = 0
    self.release_calls = 0

  async def prepare_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> Sequence[weight_sync.WorkUnitMetadata]:
    del kwargs  # Unused.
    self.prepare_calls += 1
    return self._worker.request("prepare_weight_sync", sync_request)

  async def release_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> Any:
    del kwargs  # Unused.
    self.release_calls += 1
    return self._worker.request("release_weight_sync", sync_request)


class RemoteRolloutWorker(_RemoteWorkerProxy):
  """Proxy to communicate with RolloutWorker running in a separate process."""

  def __init__(self, worker: _WorkerProcess):
    super().__init__(worker, datatypes.Role.ROLLOUT)
    self.bind_calls = 0
    self.metadata_calls = 0
    self.status_calls = 0

  async def bind_weight_sync(self) -> None:
    self.bind_calls += 1
    self._worker.request("bind_weight_sync")

  async def get_weight_sync_metadata(
      self,
  ) -> Sequence[weight_sync.WorkUnitMetadata]:
    self.metadata_calls += 1
    return self._worker.request("get_weight_sync_metadata")

  async def pre_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> Any:
    del kwargs  # Unused.
    return self._worker.request("pre_weight_sync", sync_request)

  async def weight_sync(self, sync_request: Any = None, **kwargs: Any) -> Any:
    del kwargs  # Unused.
    return self._worker.request("weight_sync", sync_request)

  async def post_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> Any:
    del kwargs  # Unused.
    return self._worker.request("post_weight_sync", sync_request)

  async def abort_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> Any:
    del kwargs  # Unused.
    return self._worker.request("abort_weight_sync", sync_request)

  async def get_weight_sync_status(self) -> Mapping[str, Any]:
    self.status_calls += 1
    return self._worker.request("get_weight_sync_status")


class WorkerProcessTest(absltest.TestCase):
  """A broken worker fails the request quickly instead of hanging the test."""

  def test_request_to_exited_worker_fails_fast(self):
    worker = _WorkerProcess("exited_worker", _never_answer)
    self.addCleanup(worker.shutdown)
    worker.process.kill()
    worker.process.join()
    start = time.monotonic()

    with self.assertRaisesRegex(
        RuntimeError, "exited_worker exited with code -9 before answering"
    ):
      worker.request("ping", timeout=600)

    self.assertLess(time.monotonic() - start, 60)
    with self.assertRaisesRegex(RuntimeError, "unusable after an earlier"):
      worker.request("ping")

  def test_worker_dying_mid_request_fails_fast(self):
    worker = _WorkerProcess("dying_worker", _never_answer)
    self.addCleanup(worker.shutdown)
    # The request is sent and left unanswered, then the worker dies: the
    # crash-while-a-request-is-pending case. Were the kill to land before the
    # send, the send would fail with the same error.
    killer = threading.Timer(0.5, worker.process.kill)
    self.addCleanup(killer.cancel)
    killer.start()

    with self.assertRaisesRegex(
        RuntimeError, "dying_worker exited with code -9 before answering 'ping'"
    ):
      worker.request("ping", timeout=600)

  def test_unanswered_request_times_out_and_shutdown_stops_worker(self):
    worker = _WorkerProcess("wedged_worker", _never_answer)
    self.addCleanup(worker.shutdown)

    with self.assertRaisesRegex(
        TimeoutError, "wedged_worker did not answer 'ping' within 0.2s"
    ):
      worker.request("ping", timeout=0.2)
    worker.shutdown()

    self.assertFalse(worker.process.is_alive())


class WeightSyncE2ETest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.model_config = test_common.ModelConfig(
        num_layers=2,
        vocab_size=128,
    )
    self.toy_trainer_model = test_common.ToyTransformer(
        self.model_config, rngs=nnx.Rngs(0)
    )
    self.mock_vllm_sampler = MockVllmSampler(
        self.model_config, rngs=nnx.Rngs(1)
    )

  def test_in_memory_mode_weight_sync_with_vanilla_adapter(self):
    """Verifies IN_MEMORY mode weight transfer from PeftTrainer to VanillaSampler."""
    adapter_config = RolloutConfig(
        kv_cache_size=64,
        weight_sync_mode=WeightSyncMode.IN_MEMORY,
    )
    vanilla_model = test_common.ToyTransformer(
        self.model_config, rngs=nnx.Rngs(2)
    )
    adapter = vanilla_sampler.VanillaSampler(
        server_id="vanilla_sampler_in_memory_0",
        config=adapter_config,
        transformer=vanilla_model,
        tokenizer=test_common.MockVocab(),
    )

    trainer_config = TrainingConfig(
        eval_every_n_steps=2,
        max_steps=10,
    )
    trainer = PeftTrainer(
        model=self.toy_trainer_model,
        optimizer=optax.sgd(1e-3),
        training_config=trainer_config,
        sampler_type="vanilla",
    )

    # Mutate trainer model weights
    new_embedding = (
        jnp.ones_like(self.toy_trainer_model.emb.embedding.value) * 99.0
    )
    self.toy_trainer_model.emb.embedding.value = new_embedding

    # Execute weight sync in IN_MEMORY mode
    sync_request = base_sampler_lib.WeightSyncRequest(
        weights=nnx.state(trainer.model),
    )
    result = asyncio.run(adapter.weight_sync(sync_request))
    self.assertIsNone(result)

    # Verify sampler received the updated weights directly
    tgt_flat = _to_flat_dict(adapter.transformer_state)
    np.testing.assert_allclose(
        np.array(tgt_flat["emb.embedding"].value),
        np.array(new_embedding),
    )

  def test_in_memory_mode_weight_sync_with_vllm_adapter(self):
    """Verifies IN_MEMORY mode weight transfer from PeftTrainer to InprocessVllmSampler."""
    adapter_config = RolloutConfig(
        weight_sync_mode=WeightSyncMode.IN_MEMORY,
    )
    adapter = inprocess_vllm_sampler.InprocessVllmSampler(
        server_id="vllm_sampler_in_memory_0",
        tokenizer=test_common.MockVocab(),
        config=adapter_config,
    )
    adapter.vllm_sampler = self.mock_vllm_sampler

    trainer_config = TrainingConfig(
        eval_every_n_steps=2,
        max_steps=10,
    )
    trainer = PeftTrainer(
        model=self.toy_trainer_model,
        optimizer=optax.sgd(1e-3),
        training_config=trainer_config,
        sampler_type="inprocess_vllm",
    )

    # Mutate trainer model weights
    new_embedding = (
        jnp.ones_like(self.toy_trainer_model.emb.embedding.value) * 42.0
    )
    self.toy_trainer_model.emb.embedding.value = new_embedding

    # Execute weight sync in IN_MEMORY mode
    sync_request = base_sampler_lib.WeightSyncRequest(
        weights=nnx.state(trainer.model),
    )
    result = asyncio.run(adapter.weight_sync(sync_request))
    self.assertIsNone(result)

    # Verify mock_vllm_sampler received the converted parameter under the vLLM key
    tgt_flat = _to_flat_dict(self.mock_vllm_sampler.transformer_state)
    np.testing.assert_allclose(
        np.array(tgt_flat["model.embed_tokens.embedding"].value),
        np.array(new_embedding),
    )

  @absltest.skipIf(
      raiden_synchronizer._ws_lib is None,
      "Requires TPU Raiden C++ extension (_ws_lib)",
  )
  def test_raiden_mode_multiprocess_weight_sync_with_vanilla_sampler(self):
    """Verifies end-to-end Raiden weight sync with VanillaSampler across separate processes."""
    model_config_dict = dataclasses.asdict(self.model_config)
    sampler_type = "vanilla"
    adapter_config = RolloutConfig(
        kv_cache_size=64,
        weight_sync_mode=WeightSyncMode.RAIDEN,
    )
    adapter_config_dict = dataclasses.asdict(adapter_config)

    # 1. Start Rollout Process
    rollout_proc = _WorkerProcess(
        "rollout_proc_0",
        _rollout_process_fn,
        model_config_dict,
        sampler_type,
        adapter_config_dict,
    )
    self.addCleanup(rollout_proc.shutdown)

    # Extract target state structure from Rollout Process
    target_state = rollout_proc.request("get_target_state")

    # 2. Start Trainer Process
    trainer_proc = _WorkerProcess(
        "trainer_proc_0",
        _trainer_process_fn,
        model_config_dict,
        sampler_type,
        target_state,
    )
    self.addCleanup(trainer_proc.shutdown)

    # 3. Register remote workers in orchestrator registry
    trainer_worker_proxy = RemoteTrainerWorker(trainer_proc)
    rollout_worker_proxy = RemoteRolloutWorker(rollout_proc)

    registry = worker_registry.WorkerRegistry()
    self.addCleanup(registry.close)
    registry.register(trainer_worker_proxy)
    registry.register(rollout_worker_proxy)
    for wid in registry.worker_ids():
      worker_registry_testing.set_status(
          registry, wid, worker_registry.AdmissionStatus.ACTIVE
      )
    # 4. Run real RaidenHandler and WeightSyncCoordinator across two rounds.
    self._assert_two_round_cached_raiden_sync(
        registry, trainer_worker_proxy, rollout_worker_proxy
    )

  def _assert_two_round_cached_raiden_sync(
      self,
      registry: worker_registry.WorkerRegistry,
      trainer_worker_proxy: RemoteTrainerWorker,
      rollout_worker_proxy: RemoteRolloutWorker,
  ) -> None:
    """Runs two rounds to pin steady-state caching and handler source dedup."""
    handler = raiden_handler.RaidenHandler(port=0)
    self.addCleanup(handler.close)
    controller = handler._transport._controller
    orig_register = controller.register_work_unit
    controller_register_calls = 0

    def _counting_register(*args: Any, **kwargs: Any) -> Any:
      nonlocal controller_register_calls
      controller_register_calls += 1
      return orig_register(*args, **kwargs)

    controller.register_work_unit = _counting_register
    coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=registry,
        handler=handler,
    )
    try:
      result = asyncio.run(coordinator.sync(policy_version=1))
      self.assertTrue(result.success)
      self.assertEqual(coordinator.last_committed_version, 1)
      self.assertEqual(rollout_worker_proxy.bind_calls, 1)
      self.assertEqual(rollout_worker_proxy.metadata_calls, 1)
      self.assertEqual(rollout_worker_proxy.status_calls, 0)
      self.assertEqual(trainer_worker_proxy.release_calls, 1)
      r1_controller_calls = controller_register_calls
      self.assertGreaterEqual(r1_controller_calls, 2)

      result2 = asyncio.run(coordinator.sync(policy_version=2))
      self.assertTrue(result2.success)
      self.assertEqual(coordinator.last_committed_version, 2)
      self.assertEqual(rollout_worker_proxy.bind_calls, 1)
      self.assertEqual(rollout_worker_proxy.metadata_calls, 1)
      self.assertEqual(rollout_worker_proxy.status_calls, 1)
      self.assertEqual(trainer_worker_proxy.release_calls, 2)
      self.assertEqual(controller_register_calls, r1_controller_calls)
    except weight_sync_coordinator.WeightSyncError as e:
      self.fail(f"WeightSync failed with issues: {e.result.failures}")

  @absltest.skipIf(
      raiden_synchronizer._ws_lib is None,
      "Requires TPU Raiden C++ extension (_ws_lib)",
  )
  def test_raiden_mode_multiprocess_weight_sync_with_vllm_sampler(self):
    """Verifies end-to-end Raiden weight sync with vLLM Sampler across separate processes."""
    model_config_dict = dataclasses.asdict(self.model_config)
    sampler_type = "inprocess_vllm"
    adapter_config = RolloutConfig(
        kv_cache_size=64,
        weight_sync_mode=WeightSyncMode.RAIDEN,
    )
    adapter_config_dict = dataclasses.asdict(adapter_config)

    # 1. Start Rollout Process
    rollout_proc = _WorkerProcess(
        "rollout_proc_0",
        _rollout_process_fn,
        model_config_dict,
        sampler_type,
        adapter_config_dict,
    )
    self.addCleanup(rollout_proc.shutdown)

    # Extract target state structure from Rollout Process
    target_state = rollout_proc.request("get_target_state")

    # 2. Start Trainer Process
    trainer_proc = _WorkerProcess(
        "trainer_proc_0",
        _trainer_process_fn,
        model_config_dict,
        sampler_type,
        target_state,
    )
    self.addCleanup(trainer_proc.shutdown)

    # 3. Register remote workers in orchestrator registry
    trainer_worker_proxy = RemoteTrainerWorker(trainer_proc)
    rollout_worker_proxy = RemoteRolloutWorker(rollout_proc)

    registry = worker_registry.WorkerRegistry()
    self.addCleanup(registry.close)
    registry.register(trainer_worker_proxy)
    registry.register(rollout_worker_proxy)
    for wid in registry.worker_ids():
      worker_registry_testing.set_status(
          registry, wid, worker_registry.AdmissionStatus.ACTIVE
      )
    # 4. Run real RaidenHandler and WeightSyncCoordinator across two rounds.
    self._assert_two_round_cached_raiden_sync(
        registry, trainer_worker_proxy, rollout_worker_proxy
    )

  def _start_two_rollout_host_staged_raiden_cluster(self):
    """Starts 2 host-staged Raiden rollouts + 1 trainer and commits round 1."""
    model_config_dict = dataclasses.asdict(self.model_config)
    adapter_config_dict = dataclasses.asdict(
        RolloutConfig(kv_cache_size=64, weight_sync_mode=WeightSyncMode.RAIDEN)
    )
    rollout_0 = _WorkerProcess(
        "rollout_proc_0",
        _rollout_process_fn,
        model_config_dict,
        "vanilla",
        adapter_config_dict,
        "rollout_proc_0",
        False,
    )
    self.addCleanup(rollout_0.shutdown)
    rollout_1 = _WorkerProcess(
        "rollout_proc_1",
        _rollout_process_fn,
        model_config_dict,
        "vanilla",
        adapter_config_dict,
        "rollout_proc_1",
        False,
    )
    self.addCleanup(rollout_1.shutdown)

    target_state = rollout_0.request("get_target_state")
    trainer_proc = _WorkerProcess(
        "trainer_proc_0",
        _trainer_process_fn,
        model_config_dict,
        "vanilla",
        target_state,
    )
    self.addCleanup(trainer_proc.shutdown)

    trainer_proxy = RemoteTrainerWorker(trainer_proc)
    r0_proxy = RemoteRolloutWorker(rollout_0)
    r1_proxy = RemoteRolloutWorker(rollout_1)

    registry = worker_registry.WorkerRegistry()
    self.addCleanup(registry.close)
    for worker in (trainer_proxy, r0_proxy, r1_proxy):
      registry.register(worker)
    for wid in registry.worker_ids():
      worker_registry_testing.set_status(
          registry, wid, worker_registry.AdmissionStatus.ACTIVE
      )
    # Mirror GrpcRemoteActorHandle: raise a transport error at the handle
    # boundary once the subprocess is SIGKILLed (InProcessActorHandle otherwise
    # wraps inner proxy pipe errors into RemoteCallError).
    r1_handle = registry.handle("rollout_proc_1")
    orig_r1_asubmit = r1_handle.asubmit

    async def _r1_transport_asubmit(name, *args, **kwargs):
      if not rollout_1.process.is_alive():
        raise ConnectionResetError("rollout_proc_1 process exited")
      return await orig_r1_asubmit(name, *args, **kwargs)

    r1_handle.asubmit = _r1_transport_asubmit

    ftm = fault_tolerance_manager.FaultToleranceManager(
        registry,
        config=datatypes.FaultToleranceConfig(enabled=True),
    )
    handler = raiden_handler.RaidenHandler(
        port=0,
        transfer_options=raiden_handler.make_host_staged_transfer_options(),
    )
    self.addCleanup(handler.close)
    coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=registry,
        handler=handler,
        auto_h2d=False,
        timeouts=weight_sync_coordinator.PhaseTimeouts(
            pre=30.0, transfer=30.0, h2d=30.0, post=30.0, abort=30.0
        ),
        on_destination_failed=ftm.on_weight_sync_destination_failed,
    )

    # Round 1 succeeds across both rollout workers (warming _ControlPlaneCache).
    expected_v1 = trainer_proc.request("set_embedding_fill", 11.5)
    r1 = asyncio.run(coordinator.sync(policy_version=1))
    self.assertTrue(r1.success)
    np.testing.assert_array_equal(
        rollout_0.request("get_embedding"), expected_v1
    )
    np.testing.assert_array_equal(
        rollout_1.request("get_embedding"), expected_v1
    )
    return (
        rollout_0,
        rollout_1,
        trainer_proc,
        trainer_proxy,
        registry,
        handler,
        coordinator,
    )

  @absltest.skipIf(
      raiden_synchronizer._ws_lib is None,
      "Requires TPU Raiden C++ extension (_ws_lib)",
  )
  def test_raiden_host_staged_sigkill_pre_quiesce_recovers_and_mid_transfer_fails_closed(
      self,
  ):
    """Real Raiden multiprocess SIGKILL: pre-quiesce recovers; mid-transfer fails closed."""
    (
        rollout_0,
        rollout_1,
        trainer_proc,
        trainer_proxy,
        registry,
        handler,
        coordinator,
    ) = self._start_two_rollout_host_staged_raiden_cluster()

    # Round 2: SIGKILL rollout_1 before sync (cached _ControlPlaneCache path).
    # get_weight_sync_status fails on rollout_1 before transfer; coordinator
    # evicts rollout_1 from WorkerRegistry + _ControlPlaneCache, keeps
    # single-stage source weights, and commits round 2 cleanly on rollout_0.
    expected_v2 = trainer_proc.request("set_embedding_fill", 42.25)
    rollout_1.process.kill()
    rollout_1.process.join(timeout=10)

    r2 = asyncio.run(coordinator.sync(policy_version=2))

    self.assertTrue(r2.success)
    self.assertIsNone(coordinator.poisoned)
    self.assertNotIn("rollout_proc_1", registry.worker_ids())
    self.assertIn("rollout_proc_0", registry.worker_ids())
    self.assertEqual(trainer_proxy.prepare_calls, 2)
    self.assertEqual(trainer_proxy.release_calls, 2)
    np.testing.assert_array_equal(
        rollout_0.request("get_embedding"), expected_v2
    )

    # Round 3: SIGKILL rollout_0 right before RaidenHandler.transfer().
    # Until tpu_raiden guarantees push-drain / TransferSession fencing,
    # RaidenHandler fails closed with TransferOutcomeUnknownError, poisoning
    # the coordinator and retaining source staging (no release_weight_sync).
    trainer_proc.request("set_embedding_fill", 99.0)
    orig_transfer = handler.transfer
    killed = False

    def _kill_then_transfer(*args: Any, **kwargs: Any) -> Any:
      nonlocal killed
      if not killed:
        killed = True
        rollout_0.process.kill()
        rollout_0.process.join(timeout=10)
      return orig_transfer(*args, **kwargs)

    handler.transfer = _kill_then_transfer

    with self.assertRaisesRegex(
        weight_sync_coordinator.WeightSyncError,
        "unknown_transfer_state",
    ):
      asyncio.run(coordinator.sync(policy_version=3))

    self.assertIsNotNone(coordinator.poisoned)
    self.assertEqual(trainer_proxy.prepare_calls, 3)
    self.assertEqual(trainer_proxy.release_calls, 2)

  @absltest.skipIf(
      raiden_synchronizer._ws_lib is None,
      "Requires TPU Raiden C++ extension (_ws_lib)",
  )
  def test_raiden_host_staged_sigkill_post_transfer_pre_evicts_and_commits(
      self,
  ):
    """Real Raiden multiprocess SIGKILL after transfer evicts in pre_weight_sync."""
    (
        rollout_0,
        rollout_1,
        trainer_proc,
        trainer_proxy,
        registry,
        handler,
        coordinator,
    ) = self._start_two_rollout_host_staged_raiden_cluster()

    # Round 2: transfer completes cleanly into host staging DRAM on both
    # workers, then rollout_1 is SIGKILLed before post-transfer pre_weight_sync.
    # Coordinator evicts rollout_1 in-place and commits round 2 on rollout_0.
    expected_v2 = trainer_proc.request("set_embedding_fill", 42.25)
    orig_transfer = handler.transfer
    killed = False

    def _transfer_then_kill(*args: Any, **kwargs: Any) -> Any:
      nonlocal killed
      res = orig_transfer(*args, **kwargs)
      if not killed:
        killed = True
        self.assertTrue(res.success)
        rollout_1.process.kill()
        rollout_1.process.join(timeout=10)
      return res

    handler.transfer = _transfer_then_kill

    r2 = asyncio.run(coordinator.sync(policy_version=2))

    self.assertTrue(r2.success)
    self.assertIsNone(coordinator.poisoned)
    self.assertNotIn("rollout_proc_1", registry.worker_ids())
    self.assertIn("rollout_proc_0", registry.worker_ids())
    self.assertEqual(trainer_proxy.prepare_calls, 2)
    self.assertEqual(trainer_proxy.release_calls, 2)
    np.testing.assert_array_equal(
        rollout_0.request("get_embedding"), expected_v2
    )

    # Round 3 continues cleanly on the surviving worker.
    expected_v3 = trainer_proc.request("set_embedding_fill", 99.0)
    r3 = asyncio.run(coordinator.sync(policy_version=3))
    self.assertTrue(r3.success)
    self.assertIsNone(coordinator.poisoned)
    np.testing.assert_array_equal(
        rollout_0.request("get_embedding"), expected_v3
    )


if __name__ == "__main__":
  absltest.main()
