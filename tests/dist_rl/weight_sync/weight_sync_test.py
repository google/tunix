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
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.orchestrator import worker_registry
from tunix.dist_rl.rollout import inprocess_vllm_sampler
from tunix.dist_rl.rollout import sampler as base_sampler_lib
from tunix.dist_rl.rollout import vanilla_sampler
from tunix.dist_rl.testing import worker_registry_testing
from tunix.dist_rl.train import peft_trainer_v2
from tunix.dist_rl.weight_sync import raiden_handler
from tunix.dist_rl.weight_sync import raiden_synchronizer
from tunix.dist_rl.weight_sync import raiden_weight_sync_delegate
from tunix.dist_rl.weight_sync import weight_sync
from tunix.dist_rl.weight_sync import weight_sync_coordinator
from tunix.dist_rl.worker import abstract_worker
from tunix.dist_rl.worker import rollout_worker
from tunix.dist_rl.worker import trainer_worker
from tunix.generate import base_sampler
from tunix.generate import utils as gen_utils
from tunix.tests import test_common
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
    elif cmd == "get_params":
      flat = _to_flat_dict(nnx.state(trainer.model))
      conn.send(("ok", {k: np.asarray(v.value) for k, v in flat.items()}))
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
  delegate_kwargs: dict[str, Any] = {"auto_h2d": auto_h2d}
  if server_id is not None:
    delegate_kwargs["server_id"] = server_id
  delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
      **delegate_kwargs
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
    elif cmd == "get_params":
      flat = _to_flat_dict(adapter.transformer_state)
      conn.send(("ok", {k: np.asarray(v.value) for k, v in flat.items()}))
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
  proxies below issue them. That suits these tests, where the coordinator
  drives small toy worker processes one phase at a time, but it also means the
  coordinator's own asyncio phase deadlines cannot fire while a request is
  pending; the reply deadline is what bounds it.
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

  async def prepare_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> Sequence[weight_sync.WorkUnitMetadata]:
    del kwargs  # Unused.
    return self._worker.request("prepare_weight_sync", sync_request)

  async def release_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> Any:
    del kwargs  # Unused.
    return self._worker.request("release_weight_sync", sync_request)


class RemoteRolloutWorker(_RemoteWorkerProxy):
  """Proxy to communicate with RolloutWorker running in a separate process."""

  def __init__(self, worker: _WorkerProcess):
    super().__init__(worker, datatypes.Role.ROLLOUT)

  async def bind_weight_sync(self) -> None:
    self._worker.request("bind_weight_sync")

  async def get_weight_sync_metadata(
      self,
  ) -> Sequence[weight_sync.WorkUnitMetadata]:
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

    # 4. Run real RaidenHandler and WeightSyncCoordinator in main process
    handler = raiden_handler.RaidenHandler(port=0)
    self.addCleanup(handler.close)
    coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=registry,
        handler=handler,
    )
    try:
      result = asyncio.run(coordinator.sync(policy_version=1))
      self.assertTrue(result.success)
      self.assertEqual(coordinator.last_committed_version, 1)
    except weight_sync_coordinator.WeightSyncError as e:
      self.fail(f"WeightSync failed with issues: {e.result.failures}")

  @absltest.skipIf(
      raiden_synchronizer._ws_lib is None,
      "Requires TPU Raiden C++ extension (_ws_lib)",
  )
  def test_raiden_mode_multiprocess_transfer_failure_evicts_and_retries(self):
    """Kills a rollout process before Raiden transfer and verifies recovery."""
    model_config_dict = dataclasses.asdict(self.model_config)
    sampler_type = "vanilla"
    adapter_config = RolloutConfig(
        kv_cache_size=64,
        weight_sync_mode=WeightSyncMode.RAIDEN,
    )
    adapter_config_dict = dataclasses.asdict(adapter_config)

    rollout_proc_0 = _WorkerProcess(
        "rollout_proc_0",
        _rollout_process_fn,
        model_config_dict,
        sampler_type,
        adapter_config_dict,
        "vanilla_sampler_ft_0",
        False,  # auto_h2d
    )
    self.addCleanup(rollout_proc_0.shutdown)
    rollout_proc_1 = _WorkerProcess(
        "rollout_proc_1",
        _rollout_process_fn,
        model_config_dict,
        sampler_type,
        adapter_config_dict,
        "vanilla_sampler_ft_1",
        False,  # auto_h2d
    )
    self.addCleanup(rollout_proc_1.shutdown)

    target_state = rollout_proc_0.request("get_target_state")
    trainer_proc = _WorkerProcess(
        "trainer_proc_0",
        _trainer_process_fn,
        model_config_dict,
        sampler_type,
        target_state,
    )
    self.addCleanup(trainer_proc.shutdown)

    trainer_proxy = RemoteTrainerWorker(trainer_proc)
    rollout_proxy_0 = RemoteRolloutWorker(rollout_proc_0)
    rollout_proxy_1 = RemoteRolloutWorker(rollout_proc_1)

    prepare_calls = 0
    release_calls = 0
    orig_prepare = trainer_proxy.prepare_weight_sync
    orig_release = trainer_proxy.release_weight_sync

    async def spy_prepare(*args, **kwargs):
      nonlocal prepare_calls
      prepare_calls += 1
      return await orig_prepare(*args, **kwargs)

    async def spy_release(*args, **kwargs):
      nonlocal release_calls
      release_calls += 1
      return await orig_release(*args, **kwargs)

    trainer_proxy.prepare_weight_sync = spy_prepare
    trainer_proxy.release_weight_sync = spy_release

    registry = worker_registry.WorkerRegistry()
    self.addCleanup(registry.close)
    registry.register(trainer_proxy)
    registry.register(rollout_proxy_0)
    registry.register(rollout_proxy_1)
    for wid in registry.worker_ids():
      worker_registry_testing.set_status(
          registry, wid, worker_registry.AdmissionStatus.ACTIVE
      )

    handler = raiden_handler.RaidenHandler(
        port=0,
        transfer_options=raiden_handler.make_host_staged_transfer_options(),
    )
    self.addCleanup(handler.close)

    transfer_results: list[weight_sync.TransferResult] = []
    orig_transfer = handler.transfer

    def kill_worker_1_before_first_transfer(*args, **kwargs):
      if not transfer_results:
        rollout_proc_1.process.kill()
        rollout_proc_1.process.join(_WORKER_STOP_GRACE_SECS)
      res = orig_transfer(*args, **kwargs)
      transfer_results.append(res)
      return res

    handler.transfer = kill_worker_1_before_first_transfer

    evicted: list[str] = []

    def evict(handle, exc):
      del exc
      wid = registry.unregister_handle(handle)
      if wid is not None:
        evicted.append(wid)

    coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=registry,
        handler=handler,
        auto_h2d=False,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=evict,
        ),
    )

    trainer_params = trainer_proc.request("get_params")
    initial_rollout_params = rollout_proc_0.request("get_params")
    self.assertEqual(set(initial_rollout_params), set(trainer_params))
    self.assertGreater(len(trainer_params), 1)
    self.assertTrue(
        any(
            not np.array_equal(initial_rollout_params[k], trainer_params[k])
            for k in trainer_params
        )
    )
    result = asyncio.run(coordinator.sync(policy_version=1))
    self.assertIs(result.state, weight_sync_coordinator.RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(coordinator.last_committed_version, 1)
    self.assertIsNone(coordinator.poisoned)
    self.assertEqual(evicted, ["rollout_proc_1"])
    self.assertIn("rollout_proc_0", registry)
    self.assertNotIn("rollout_proc_1", registry)
    self.assertLen(transfer_results, 2)
    self.assertFalse(transfer_results[0].success)
    self.assertRegex(transfer_results[0].message, r"STATUS_FAILED: \S")
    self.assertTrue(transfer_results[1].success)
    self.assertEqual(prepare_calls, 1)
    self.assertEqual(release_calls, 1)
    synced_rollout_params = rollout_proc_0.request("get_params")
    self.assertEqual(set(synced_rollout_params), set(trainer_params))
    for name, expected in trainer_params.items():
      np.testing.assert_array_equal(synced_rollout_params[name], expected)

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

    # 4. Run real RaidenHandler and WeightSyncCoordinator in main process
    handler = raiden_handler.RaidenHandler(port=0)
    self.addCleanup(handler.close)
    coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=registry,
        handler=handler,
    )
    try:
      result = asyncio.run(coordinator.sync(policy_version=1))
      self.assertTrue(result.success)
      self.assertEqual(coordinator.last_committed_version, 1)
    except weight_sync_coordinator.WeightSyncError as e:
      self.fail(f"WeightSync failed with issues: {e.result.failures}")


if __name__ == "__main__":
  absltest.main()
