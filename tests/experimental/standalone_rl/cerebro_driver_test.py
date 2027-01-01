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

"""Hermetic tests for Cerebro disaggregated and colocated RL drivers.

Exercises real Cerebro in-process CPU workers (2 workers x 2 devices = 4
Cerebro devices) to verify:
  1. Slice/device partitioning for disaggregated and colocated topologies.
  2. Real cross-mesh weight transfer via `jax.device_put` (Cerebro
     `IfrtClient::ReshardArrays`) between trainer devices and rollout devices.
  3. End-to-end disaggregated RL loop (`cerebro_driver.run_cerebro_driver`)
     including off-policy overlap, partial rollout pause/resume, sequence
     packing, GRPO payload assembly, and live Cerebro weight sync.
  4. End-to-end colocated RL loop (`cerebro_colocated_driver`) sharing the same
     Cerebro devices with `pinned_host` offload/restore and
     `release_for_training(free_weights=True)` lifecycle ordering.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import gc
import os
import types
from typing import Any
from unittest import mock

# Configure 2 in-process Cerebro CPU workers x 2 devices = 4 Cerebro devices
# before absl/JAX initializes the backend.
os.environ.setdefault("JAX_PLATFORMS", "cerebro")

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tunix.experimental.standalone_rl import cerebro_colocated_driver
from tunix.experimental.standalone_rl import cerebro_driver
from tunix.experimental.standalone_rl import cerebro_runtime
from tunix.experimental.standalone_rl import config as config_lib
from tunix.rl.common import datatypes
from tunix.rl.rollout import manager as manager_lib
from tunix.rl.rollout import sampler as sampler_lib
from tunix.utils import reshard


class _ToyModule(nnx.Module):
  """Minimal NNX module with a sharded Cerebro weight tensor."""

  def __init__(self, init_val: float, sharding: jax.sharding.NamedSharding):
    arr = jax.device_put(
        jnp.full((4, 4), init_val, dtype=jnp.float32), sharding
    )
    self.weight = nnx.Param(arr)


class _ToyOptimizer(nnx.Module):
  """Minimal NNX optimizer module holding a moment tensor on Cerebro."""

  def __init__(self, sharding: jax.sharding.Sharding):
    opt_arr = jax.device_put(jnp.zeros((4, 4), dtype=jnp.float32), sharding)
    self.m = nnx.Variable(opt_arr)


class _ToyTrainState(nnx.Module):
  """Minimal NNX train state holding model + optimizer moment on Cerebro."""

  def __init__(
      self,
      init_val: float,
      sharding: jax.sharding.NamedSharding,
      *,
      optimizer_offload: bool = False,
  ):
    self.model = _ToyModule(init_val, sharding)
    if optimizer_offload:
      opt_sharding = jax.sharding.NamedSharding(
          sharding.mesh, sharding.spec, memory_kind="pinned_host"
      )
      self.optimizer = _ToyOptimizer(opt_sharding)
    else:
      opt_arr = jax.device_put(jnp.zeros((4, 4), dtype=jnp.float32), sharding)
      self.opt_m = nnx.Variable(opt_arr)


class _CerebroFakeTrainer:
  """Trainer backed by real Cerebro `jax.Array`s on `trainer_mesh`."""

  def __init__(
      self,
      trainer_mesh: jax.sharding.Mesh,
      *,
      optimizer_offload: bool = False,
  ) -> None:
    self.mesh = trainer_mesh
    self.sharding = jax.sharding.NamedSharding(
        trainer_mesh, jax.sharding.PartitionSpec("x", None)
    )
    self._optimizer_offload = optimizer_offload
    self.state = _ToyTrainState(
        1.0, self.sharding, optimizer_offload=optimizer_offload
    )
    self.model = self.state.model
    self.loss_fn: Any = None
    self.gen_model_input_fn: Any = None
    self.compiled_dummy: Any = None
    self._compiled = False
    self._state_pure: nnx.State | None = None
    self.fwd_bwd_payloads: list[datatypes.RLTrainerPayload] = []
    self.updates = 0
    self.events: list[str] = []

  def _optimizer_offload_enabled(self) -> bool:
    return self._optimizer_offload

  def _invalidate_pure_state(self) -> None:
    self._state_pure = None

  def _refresh_pure_state(self) -> None:
    self._state_pure = nnx.state(self.state)

  def with_loss_fn(self, loss_fn: Any, has_aux: bool = False):
    del has_aux
    self.loss_fn = loss_fn
    return self

  def with_gen_model_input_fn(self, fn: Any):
    self.gen_model_input_fn = fn
    return self

  def compile(self, dummy_data: Any = None) -> None:
    self.compiled_dummy = dummy_data
    self._compiled = True
    self._refresh_pure_state()
    self.events.append("compile")

  def fwd_bwd(self, payload: datatypes.RLTrainerPayload) -> None:
    # Verify trainer weights are on device memory before running a train step.
    w = self.state.model.weight[...]
    if w.sharding.memory_kind == "pinned_host":
      raise AssertionError("Trainer weights were still on pinned_host!")
    if self._optimizer_offload:
      opt_m = self.state.optimizer.m[...]
      if opt_m.sharding.memory_kind != "pinned_host":
        raise AssertionError(
            "Offloaded optimizer state was pulled onto"
            f" {opt_m.sharding.memory_kind!r} before fwd_bwd!"
        )
      if self._state_pure is not None:
        cached_m = self._state_pure["optimizer"]["m"][...]
        if cached_m.sharding.memory_kind != "pinned_host":
          raise AssertionError(
              "Cached pure optimizer state was pulled onto"
              f" {cached_m.sharding.memory_kind!r}!"
          )
    self.fwd_bwd_payloads.append(payload)
    self.events.append("fwd_bwd")

  def update(self) -> int:
    self.updates += 1
    if self._optimizer_offload:
      opt_m = self.state.optimizer.m[...]
      if opt_m.sharding.memory_kind != "pinned_host":
        raise AssertionError(
            "Offloaded optimizer state was pulled onto"
            f" {opt_m.sharding.memory_kind!r} before update!"
        )
      if self._state_pure is not None:
        cached_m = self._state_pure["optimizer"]["m"][...]
        if cached_m.sharding.memory_kind != "pinned_host":
          raise AssertionError(
              "Compiled update requires cached pure optimizer state on"
              f" 'pinned_host', got {cached_m.sharding.memory_kind!r}!"
          )
    new_w = self.state.model.weight[...] + 1.0
    self.state.model.weight[...] = jax.device_put(new_w, self.sharding)
    if self._optimizer_offload:
      host_sharding = jax.sharding.NamedSharding(
          self.mesh, self.sharding.spec, memory_kind="pinned_host"
      )
      self.state.optimizer.m[...] = jax.device_put(
          self.state.optimizer.m[...] + 0.5, host_sharding
      )
    else:
      self.state.opt_m[...] = jax.device_put(
          self.state.opt_m[...] + 0.5, self.sharding
      )
    self._refresh_pure_state()
    self.events.append(f"update:{self.updates}")
    return self.updates

  def get_metrics(self) -> datatypes.MetricsBuffer:
    val = 1.0 / max(1, self.updates)
    wm = types.SimpleNamespace(
        unreduced_sum=np.asarray([val, val]),
        denominator=np.asarray([1.0, 1.0]),
    )
    return datatypes.MetricsBuffer(
        id=self.updates,
        weighted_metrics={"loss": wm},  # type: ignore[dict-item]
    )


class _CerebroFakeSampler:
  """In-process sampler backed by real Cerebro `jax.Array`s on `rollout_mesh`."""

  def __init__(
      self,
      server_id: str,
      rollout_mesh: jax.sharding.Mesh,
      *,
      events: list[str],
      routed_experts_shape: tuple[int, int] | None = None,
  ) -> None:
    self.server_id = server_id
    self.mesh = rollout_mesh
    self.sharding = jax.sharding.NamedSharding(
        rollout_mesh, jax.sharding.PartitionSpec(None, "tp")
    )
    self.weights = jax.device_put(
        jnp.zeros((4, 4), dtype=jnp.bfloat16), self.sharding
    )
    self.events = events
    self.pause_count = 0
    self.resume_count = 0
    self.release_count = 0
    self.release_calls: list[tuple[bool, Any]] = []
    self.sync_count = 0
    self.stopped = False
    self.vllm_sampler = self
    self._routed_experts_shape = routed_experts_shape

  def routed_experts_shape(self) -> tuple[int, int] | None:
    return self._routed_experts_shape

  def current_weight_mean(self) -> float:
    return float(
        np.asarray(jax.device_get(self.weights), dtype=np.float32).mean()
    )

  def release_for_training(
      self, free_weights: bool = True, src_state: Any = None
  ) -> None:
    self.release_count += 1
    self.release_calls.append((free_weights, src_state))
    self.events.append(f"{self.server_id}:release(free_weights={free_weights})")
    if free_weights and not self.weights.is_deleted():
      self.weights.delete()

  def update_params(
      self,
      updated_weights: Any,
      *,
      preserve_active_kv_cache: bool | None = None,
  ) -> None:
    del preserve_active_kv_cache
    src_leaf = updated_weights["weight"][...]
    # Exercise real Cerebro ReshardArrays via Tunix's reshard_pytree!
    if not self.weights.is_deleted():
      self.weights.delete()
    self.weights = reshard.reshard_pytree(src_leaf, self.sharding)
    self.sync_count += 1
    self.events.append(f"{self.server_id}:sync:{self.sync_count}")

  async def start(self, **kwargs) -> bool:
    del kwargs
    return True

  async def stop(self, **kwargs) -> bool:
    del kwargs
    self.stopped = True
    return True

  async def pause(self, mode: str = "keep", **kwargs) -> bool:
    del kwargs
    self.pause_count += 1
    self.events.append(f"{self.server_id}:pause({mode})")
    return True

  async def resume(self, **kwargs) -> bool:
    del kwargs
    self.resume_count += 1
    self.events.append(f"{self.server_id}:resume")
    return True

  async def get_mesh(self, **kwargs) -> Any:
    del kwargs
    return self.mesh

  async def sample(self, sampling_requests: Any) -> Any:
    del sampling_requests
    raise NotImplementedError("Use _FakeRolloutManager in unit test.")

  async def get_transfer_status(self, req_id: Any, **kwargs) -> str:
    del req_id, kwargs
    return "SUCCESS"

  async def migrate_kv_cache(
      self,
      source_server_id: str,
      target_server_id: str,
      token_ids: list[int],
      **kwargs,
  ) -> bool:
    del source_server_id, target_server_id, token_ids, kwargs
    return True

  async def get_load_info(self, **kwargs) -> sampler_lib.LoadInfo:
    del kwargs
    return sampler_lib.LoadInfo()


class _FakeTrafficGate:
  """Minimal stand-in for `RolloutManager._traffic`."""

  def __init__(self) -> None:
    self.syncing = False

  def transition_to_syncing(self) -> None:
    self.syncing = True

  async def drain(self, timeout_s: float) -> None:
    del timeout_s
    await asyncio.sleep(0)

  def reopen(self) -> None:
    self.syncing = False


class _FakeRolloutManager:
  """Minimal stand-in for `RolloutManager` producing real `TrajectoryItem`s."""

  def __init__(self, sampler: _CerebroFakeSampler) -> None:
    self.sampler = sampler
    self._policy_version = 0
    self._traffic = _FakeTrafficGate()
    self._drain_timeout_s = 5.0
    self.active_tasks: set[asyncio.Task[Any]] = set()
    self.seen_weight_means: list[float] = []

  def pause_all(self) -> None:
    pass

  def resume_all(self) -> None:
    pass

  def cancel_all(self) -> None:
    pass

  async def generate(
      self, request: datatypes.RolloutRequest
  ) -> datatypes.TrajectoryItem:
    await asyncio.sleep(0.002)
    w_mean = self.sampler.current_weight_mean()
    self.seen_weight_means.append(w_mean)
    reward = 1.0 if request.group_index % 2 == 0 else 0.0
    prompt_toks = np.asarray([10, 11, 12], dtype=np.int32)
    conv_toks = np.asarray([10, 11, 12, 20, 21], dtype=np.int32)
    conv_masks = np.asarray([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    old_logps = np.asarray([0.0, 0.0, 0.0, -0.5, -0.4], dtype=np.float32)
    return datatypes.TrajectoryItem(
        prompt_id=request.prompt_id,
        group_index=request.group_index,
        start_step=self._policy_version,
        traj={
            "prompt_tokens": prompt_toks,
            "conversation_tokens": conv_toks,
            "conversation_masks": conv_masks,
            "old_logprobs": old_logps,
            "trajectory_reward": reward,
            "policy_version": self._policy_version,
            "policy_versions": [self._policy_version],
            "status": datatypes.TrajectoryStatus.SUCCEEDED,
        },
        metadata={
            "prompt_id": request.prompt_id,
            "group_index": request.group_index,
            "policy_version": self._policy_version,
            "weight_mean": w_mean,
        },
        is_valid=True,
    )


def _make_test_config(
    *,
    max_steps: int = 3,
    off_policy_steps: int = 1,
    in_flight_weight_updates: bool = True,
) -> config_lib.StandaloneRLConfig:
  return config_lib.StandaloneRLConfig(
      run_name="cerebro-unit-test",
      model=config_lib.ModelConfig(
          model_name="qwen3-0.6b",
          model_id="Qwen/Qwen3-0.6B",
          maxtext_model_name="qwen3-0.6b",
          model_path="/unused",
      ),
      trainer=config_lib.TrainerConfig(
          mesh_fsdp=2,
          mesh_tp=1,
          train_micro_batch_size=2,
          precompile_trainer=True,
      ),
      rollout=config_lib.RolloutConfig(
          replicas=1,
          tensor_parallel_size=2,
          data_parallel_size=1,
          max_prompt_length=16,
          max_response_length=16,
          max_model_len=32,
          max_concurrency=8,
      ),
      algo=config_lib.AlgoConfig(
          batch_size=2,
          num_generations=2,
          max_steps=max_steps,
          off_policy_steps=off_policy_steps,
      ),
      weight_sync=config_lib.WeightSyncConfig(
          mode="cerebro",
          in_flight_weight_updates=in_flight_weight_updates,
      ),
      task=config_lib.TaskConfig(
          data_module="unused",
          registry_module="unused",
          env_name="unused",
          agent_name="unused",
      ),
  )


class CerebroDriversTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.devices = cerebro_runtime.init_cerebro_jax()

  def test_partition_devices_disaggregated_and_colocated(self):
    fake_slices = [
        types.SimpleNamespace(id=i, slice_index=i // 4) for i in range(8)
    ]
    tr, ros = cerebro_runtime.partition_devices(
        fake_slices,
        mode="disaggregated",
        trainer_slices=1,
        rollout_replicas=1,
    )
    self.assertEqual([d.id for d in tr], [0, 1, 2, 3])
    self.assertEqual([[d.id for d in g] for g in ros], [[4, 5, 6, 7]])

    col_tr, col_ros = cerebro_runtime.partition_devices(
        fake_slices[:4],
        mode="colocated",
        rollout_replicas=2,
    )
    self.assertEqual([d.id for d in col_tr], [0, 1, 2, 3])
    self.assertEqual([[d.id for d in g] for g in col_ros], [[0, 1], [2, 3]])

  def test_partition_devices_heterogeneous_largest_slice_first(self):
    # Small rollout slices registered before the larger trainer slice.
    small_0 = [types.SimpleNamespace(id=i, slice_index=0) for i in range(4)]
    small_1 = [types.SimpleNamespace(id=4 + i, slice_index=1) for i in range(4)]
    large = [types.SimpleNamespace(id=8 + i, slice_index=2) for i in range(16)]
    tr, ros = cerebro_runtime.partition_devices(
        small_0 + small_1 + large,
        mode="disaggregated",
        trainer_slices=1,
        rollout_replicas=2,
    )
    self.assertEqual([d.id for d in tr], [8 + i for i in range(16)])
    self.assertEqual(
        [[d.id for d in g] for g in ros],
        [[0, 1, 2, 3], [4, 5, 6, 7]],
    )

  def test_configure_routed_experts(self):
    rollout_mesh = jax.sharding.Mesh(np.asarray(self.devices[:2]), ("tp",))
    cfg = dataclasses.replace(
        _make_test_config(),
        rollout=dataclasses.replace(
            _make_test_config().rollout,
            return_routed_experts=True,
            routed_experts_num_experts=64,
        ),
    )
    assembler = config_lib.build_batch_assembler(cfg, pad_id=0)
    sampler_with = _CerebroFakeSampler(
        "r0", rollout_mesh, events=[], routed_experts_shape=(12, 4)
    )
    cerebro_runtime.configure_routed_experts(
        cfg, assembler, [_FakeRolloutManager(sampler_with)]  # type: ignore[list-item]
    )
    dummy = assembler.build_dummy_payload(
        with_old_per_token_logps=True,
        with_ref_per_token_logps=False,
        with_routed_experts=True,
        routed_experts_encode_mode=cfg.rollout.routed_experts_encode_mode,
    )
    self.assertIsNotNone(dummy.routed_experts)

    sampler_none = _CerebroFakeSampler("r1", rollout_mesh, events=[])
    with self.assertRaisesRegex(RuntimeError, "routed_experts_shape"):
      cerebro_runtime.configure_routed_experts(
          cfg, assembler, [_FakeRolloutManager(sampler_none)]  # type: ignore[list-item]
      )

  def test_extract_uses_weight_converter_and_sync_checks_key_overlap(self):
    raw_arr = jax.device_put(
        jnp.ones((2, 2), dtype=jnp.float32), self.devices[0]
    )
    conv_arr = jax.device_put(
        jnp.ones((2, 2), dtype=jnp.bfloat16), self.devices[0]
    )
    converter = mock.Mock()
    converter.convert.return_value = {
        "decoder": {"layers_0": nnx.Param(conv_arr)}
    }
    fake_trainer = types.SimpleNamespace(
        _get_trainable_params_state=lambda: {"base": {"scanned": raw_arr}},
        _use_weight_converter=True,
        _weight_converter=converter,
    )
    out = cerebro_runtime.extract_rollout_weights(
        fake_trainer, rollout_dtype="bfloat16"
    )
    converter.convert.assert_called_once()
    self.assertIn("decoder", out)

    mismatched_weights = {f"wrong_{i}": conv_arr for i in range(12)}
    fake_sampler = mock.Mock()
    fake_sampler.transformer_state = {
        "model": {f"right_{i}": conv_arr for i in range(12)}
    }
    with self.assertRaisesRegex(RuntimeError, "matched only 0/12"):
      cerebro_runtime.sync_weights_to_samplers(
          mismatched_weights, [fake_sampler]
      )

    s0, s1 = mock.Mock(), mock.Mock()
    s0.transformer_state = None
    s1.transformer_state = None
    cerebro_runtime.sync_weights_to_samplers(
        {"w": conv_arr}, [s0, s1], preserve_active_kv_cache=True
    )
    s0.vllm_sampler.update_params.assert_called_once_with(
        {"w": conv_arr}, preserve_active_kv_cache=True
    )
    s1.vllm_sampler.update_params.assert_called_once_with(
        {"w": conv_arr}, preserve_active_kv_cache=True
    )

  def test_extract_preserves_converter_dtypes_and_casts_without_converter(self):
    raw_arr = jax.device_put(
        jnp.array([[1.25, -2.5], [3.1415927, 0.0]], dtype=jnp.float32),
        self.devices[0],
    )
    fp8_weight = jax.device_put(
        jnp.array([[1.0, -2.0], [4.0, 0.0]], dtype=jnp.float8_e4m3fn),
        self.devices[0],
    )
    # Non-zero lower 16 mantissa bits ensure truncation to bfloat16 is detected.
    fp32_scale = jax.device_put(
        jnp.array([1.0 / 448.0, 0.12345679], dtype=jnp.float32),
        self.devices[0],
    )
    converter = mock.Mock()
    converter.convert.return_value = {
        "decoder": {
            "layers_0": {
                "mlp": {
                    "wi_0": nnx.Param(fp8_weight),
                    "wi_0_scale": nnx.Param(fp32_scale),
                }
            }
        }
    }
    conv_trainer = types.SimpleNamespace(
        _get_trainable_params_state=lambda: {"base": {"scanned": raw_arr}},
        _use_weight_converter=True,
        _weight_converter=converter,
    )
    out_conv = cerebro_runtime.extract_rollout_weights(
        conv_trainer, rollout_dtype="bfloat16", detach=False
    )
    out_fp8 = out_conv["decoder"]["layers_0"]["mlp"]["wi_0"].value
    out_scale = out_conv["decoder"]["layers_0"]["mlp"]["wi_0_scale"].value
    self.assertEqual(out_fp8.dtype, jnp.float8_e4m3fn)
    self.assertEqual(out_scale.dtype, jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(out_fp8, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(fp8_weight, jnp.uint8)),
    )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(out_scale, jnp.uint32)),
        np.asarray(jax.lax.bitcast_convert_type(fp32_scale, jnp.uint32)),
    )

    out_detached = cerebro_runtime.extract_rollout_weights(
        conv_trainer, rollout_dtype="bfloat16", detach=True
    )
    det_fp8 = out_detached["decoder"]["layers_0"]["mlp"]["wi_0"].value
    det_scale = out_detached["decoder"]["layers_0"]["mlp"]["wi_0_scale"].value
    self.assertEqual(det_fp8.dtype, jnp.float8_e4m3fn)
    self.assertEqual(det_scale.dtype, jnp.float32)
    self.assertIsNot(det_fp8, fp8_weight)
    self.assertIsNot(det_scale, fp32_scale)
    fp8_bits = np.asarray(jax.lax.bitcast_convert_type(fp8_weight, jnp.uint8))
    scale_bits = np.asarray(
        jax.lax.bitcast_convert_type(fp32_scale, jnp.uint32)
    )
    fp8_weight.delete()
    fp32_scale.delete()
    self.assertFalse(det_fp8.is_deleted())
    self.assertFalse(det_scale.is_deleted())
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(det_fp8, jnp.uint8)),
        fp8_bits,
    )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(det_scale, jnp.uint32)),
        scale_bits,
    )

    raw_trainer = types.SimpleNamespace(
        _get_trainable_params_state=lambda: {"w": raw_arr},
        _use_weight_converter=False,
        _weight_converter=None,
    )
    out_raw = cerebro_runtime.extract_rollout_weights(
        raw_trainer, rollout_dtype="bfloat16"
    )
    self.assertEqual(out_raw["w"].dtype, jnp.bfloat16)

  def test_init_cerebro_jax_supports_proxy_platform(self):
    fake_backend = types.SimpleNamespace(
        platform="tpu", runtime_type="proxy/pathways"
    )
    fake_devs = [types.SimpleNamespace(id=i, slice_index=0) for i in range(4)]
    with (
        mock.patch.object(cerebro_runtime, "_cerebro_client", None),
        mock.patch.dict(
            os.environ,
            {
                "JAX_PLATFORMS": "proxy",
                "JAX_BACKEND_TARGET": "grpc://127.0.0.1:29000",
            },
            clear=False,
        ),
        mock.patch.object(jax.config, "update") as mock_update,
        mock.patch.object(
            cerebro_runtime.driver_lib, "_init_jax_runtime"
        ) as mock_init_runtime,
        mock.patch.object(
            jax.extend.backend, "get_backend", return_value=fake_backend
        ) as mock_get_backend,
        mock.patch.object(jax, "devices", return_value=fake_devs),
    ):
      got = cerebro_runtime.init_cerebro_jax()
    self.assertEqual(got, fake_devs)
    mock_update.assert_called_once_with("jax_platforms", "proxy")
    mock_init_runtime.assert_called_once_with()
    mock_get_backend.assert_called_once_with("proxy")

    with (
        mock.patch.object(cerebro_runtime, "_cerebro_client", None),
        mock.patch.dict(
            os.environ,
            {"JAX_PLATFORMS": "", "JAX_BACKEND_TARGET": ""},
            clear=False,
        ),
        self.assertRaises(ImportError),
    ):
      cerebro_runtime.init_cerebro_jax()

  def test_cerebro_disaggregated_driver_e2e_with_real_reshard(self):
    self.assertGreaterEqual(len(self.devices), 4)
    trainer_devs, rollout_groups = cerebro_runtime.partition_devices(
        self.devices[:4],
        mode="disaggregated",
        trainer_device_count=2,
        rollout_replicas=1,
    )
    self.assertTrue(
        set(d.id for d in trainer_devs).isdisjoint(
            d.id for d in rollout_groups[0]
        )
    )
    trainer_mesh = jax.sharding.Mesh(np.asarray(trainer_devs), ("x",))
    rollout_mesh = jax.sharding.Mesh(np.asarray(rollout_groups[0]), ("tp",))

    trainer = _CerebroFakeTrainer(trainer_mesh)
    sampler = _CerebroFakeSampler(
        "rollout-0", rollout_mesh, events=trainer.events
    )
    mgr = _FakeRolloutManager(sampler)
    cfg = _make_test_config(
        max_steps=3, off_policy_steps=1, in_flight_weight_updates=True
    )
    dataset = [{"prompt": f"Solve {i}", "metadata": {}} for i in range(20)]

    results = asyncio.run(
        cerebro_driver.run_cerebro_driver(
            cfg,
            trainer=trainer,  # type: ignore[arg-type]
            samplers=[sampler],
            managers=[mgr],  # type: ignore[list-item]
            dataset=dataset,
            pad_id=0,
            eos_id=1,
        )
    )

    self.assertLen(results, 3)
    self.assertEqual([r.step for r in results], [1, 2, 3])
    self.assertEqual([r.policy_version for r in results], [1, 2, 3])
    self.assertEqual(trainer.updates, 3)
    # Initial sync (v=0) + 3 post-step syncs (v=1, 2, 3) = 4 syncs.
    self.assertEqual(sampler.sync_count, 4)
    self.assertEqual(sampler.pause_count, 4)
    self.assertEqual(sampler.resume_count, 4)
    self.assertTrue(sampler.stopped)
    # Final rollout weights on slice 1 must equal trainer weights (1.0 + 3*1.0).
    self.assertAlmostEqual(sampler.current_weight_mean(), 4.0, places=2)
    self.assertEqual(sampler.weights.dtype, jnp.bfloat16)
    self.assertEqual(
        {d.id for d in sampler.weights.devices()},
        {d.id for d in rollout_groups[0]},
    )

  def test_cerebro_colocated_driver_e2e_with_offload_and_shared_devices(self):
    shared_devs = self.devices[:2]
    trainer_devs, rollout_groups = cerebro_runtime.partition_devices(
        shared_devs, mode="colocated", rollout_replicas=1
    )
    self.assertEqual(
        [d.id for d in trainer_devs], [d.id for d in rollout_groups[0]]
    )

    trainer_mesh = jax.sharding.Mesh(np.asarray(trainer_devs), ("x",))
    rollout_mesh = jax.sharding.Mesh(np.asarray(rollout_groups[0]), ("tp",))
    trainer = _CerebroFakeTrainer(trainer_mesh)
    sampler = _CerebroFakeSampler(
        "rollout-0", rollout_mesh, events=trainer.events
    )
    mgr = _FakeRolloutManager(sampler)
    cfg = _make_test_config(
        max_steps=3, off_policy_steps=0, in_flight_weight_updates=False
    )
    dataset = [{"prompt": f"Solve {i}", "metadata": {}} for i in range(20)]

    results = asyncio.run(
        cerebro_colocated_driver.run_cerebro_colocated_driver(
            cfg,
            trainer=trainer,  # type: ignore[arg-type]
            samplers=[sampler],
            managers=[mgr],  # type: ignore[list-item]
            dataset=dataset,
            pad_id=0,
            eos_id=1,
            offload_trainer=True,
        )
    )

    self.assertLen(results, 3)
    self.assertEqual([r.step for r in results], [1, 2, 3])
    self.assertEqual([r.policy_version for r in results], [1, 2, 3])
    self.assertEqual(trainer.updates, 3)
    # Initial sync (v=0) + 3 post-step syncs = 4 syncs.
    self.assertEqual(sampler.sync_count, 4)
    # Precompile release + 3 pre-train releases = 4 releases.
    self.assertEqual(sampler.release_count, 4)
    self.assertTrue(sampler.stopped)
    # Rollout saw strictly advancing policy weights: 1.0 -> 2.0 -> 3.0.
    self.assertEqual(
        sorted(set(round(m, 1) for m in mgr.seen_weight_means)), [1.0, 2.0, 3.0]
    )
    # After the final handoff, trainer state is offloaded to pinned_host and
    # rollout holds v=3 weights (4.0) on the shared devices.
    self.assertEqual(
        trainer.state.model.weight[...].sharding.memory_kind, "pinned_host"
    )
    self.assertEqual(
        trainer.state.opt_m[...].sharding.memory_kind, "pinned_host"
    )
    self.assertAlmostEqual(sampler.current_weight_mean(), 4.0, places=2)

  def test_partition_devices_colocated_is_host_aligned_by_virtual_task(self):
    # Interleaved across 2 hosts (virtual_task_index 0 and 1) with identical
    # single-controller process_index=0.
    interleaved = [
        types.SimpleNamespace(
            id=i, slice_index=0, process_index=0, virtual_task_index=i % 2
        )
        for i in [5, 0, 7, 2, 1, 6, 3, 4]
    ]
    trainer_devs, rollout_groups = cerebro_runtime.partition_devices(
        interleaved, mode="colocated", rollout_replicas=2
    )
    # Trainer preserves original device order; rollout groups stay host-local.
    self.assertEqual([d.id for d in trainer_devs], [5, 0, 7, 2, 1, 6, 3, 4])
    self.assertEqual(
        [[d.id for d in g] for g in rollout_groups],
        [[0, 2, 4, 6], [1, 3, 5, 7]],
    )

  def test_move_trainer_state_preserves_offloaded_optimizer_on_device_restore(
      self,
  ):
    trainer_devs = self.devices[:2]
    trainer_mesh = jax.sharding.Mesh(np.asarray(trainer_devs), ("x",))
    trainer = _CerebroFakeTrainer(trainer_mesh, optimizer_offload=True)
    opt_before = trainer.state.optimizer.m[...]
    self.assertEqual(opt_before.sharding.memory_kind, "pinned_host")
    self.assertEqual(
        trainer.state.model.weight[...].sharding.memory_kind, "device"
    )

    # Pre-compile offload + restore (colocated main() startup sequence).
    cerebro_runtime.move_trainer_state_memory_kind(trainer, "pinned_host")
    self.assertEqual(
        trainer.state.model.weight[...].sharding.memory_kind, "pinned_host"
    )
    self.assertIs(trainer.state.optimizer.m[...], opt_before)
    self.assertFalse(opt_before.is_deleted())

    cerebro_runtime.move_trainer_state_memory_kind(trainer, "device")
    self.assertEqual(
        trainer.state.model.weight[...].sharding.memory_kind, "device"
    )
    self.assertEqual(
        trainer.state.optimizer.m[...].sharding.memory_kind, "pinned_host"
    )
    self.assertIs(trainer.state.optimizer.m[...], opt_before)

    # Compiled step offload + restore (colocated step loop sequence).
    trainer.compile()
    cerebro_runtime.move_trainer_state_memory_kind(trainer, "pinned_host")
    cerebro_runtime.move_trainer_state_memory_kind(trainer, "device")
    self.assertEqual(
        trainer.state.model.weight[...].sharding.memory_kind, "device"
    )
    self.assertEqual(
        trainer.state.optimizer.m[...].sharding.memory_kind, "pinned_host"
    )
    self.assertIs(trainer.state.optimizer.m[...], opt_before)
    self.assertIsNotNone(trainer._state_pure)
    self.assertEqual(
        trainer._state_pure["model"]["weight"][...].sharding.memory_kind,
        "device",
    )
    self.assertEqual(
        trainer._state_pure["optimizer"]["m"][...].sharding.memory_kind,
        "pinned_host",
    )

  def test_move_trainer_state_raises_when_offloaded_optimizer_subtree_missing(
      self,
  ):
    trainer_devs = self.devices[:2]
    trainer_mesh = jax.sharding.Mesh(np.asarray(trainer_devs), ("x",))
    trainer = _CerebroFakeTrainer(trainer_mesh, optimizer_offload=False)
    trainer._optimizer_offload = True
    with self.assertRaisesRegex(KeyError, "optimizer"):
      cerebro_runtime.move_trainer_state_memory_kind(trainer, "device")

  def test_cerebro_colocated_driver_e2e_preserves_optimizer_host_offload(self):
    shared_devs = self.devices[:2]
    trainer_devs, rollout_groups = cerebro_runtime.partition_devices(
        shared_devs, mode="colocated", rollout_replicas=1
    )
    trainer_mesh = jax.sharding.Mesh(np.asarray(trainer_devs), ("x",))
    rollout_mesh = jax.sharding.Mesh(np.asarray(rollout_groups[0]), ("tp",))
    trainer = _CerebroFakeTrainer(trainer_mesh, optimizer_offload=True)
    sampler = _CerebroFakeSampler(
        "rollout-0", rollout_mesh, events=trainer.events
    )
    mgr = _FakeRolloutManager(sampler)
    cfg = _make_test_config(
        max_steps=2, off_policy_steps=0, in_flight_weight_updates=False
    )
    dataset = [{"prompt": f"Solve {i}", "metadata": {}} for i in range(10)]

    results = asyncio.run(
        cerebro_colocated_driver.run_cerebro_colocated_driver(
            cfg,
            trainer=trainer,  # type: ignore[arg-type]
            samplers=[sampler],
            managers=[mgr],  # type: ignore[list-item]
            dataset=dataset,
            pad_id=0,
            eos_id=1,
            offload_trainer=True,
        )
    )

    self.assertLen(results, 2)
    self.assertEqual(trainer.updates, 2)
    self.assertEqual(
        sorted(set(round(m, 1) for m in mgr.seen_weight_means)), [1.0, 2.0]
    )
    self.assertEqual(
        trainer.state.model.weight[...].sharding.memory_kind, "pinned_host"
    )
    self.assertEqual(
        trainer.state.optimizer.m[...].sharding.memory_kind, "pinned_host"
    )
    self.assertAlmostEqual(sampler.current_weight_mean(), 3.0, places=2)

  def test_sync_weights_pre_reshards_colocated_same_order(self):
    src_devs = self.devices[:2]
    src_mesh = jax.sharding.Mesh(np.asarray(src_devs), ("fsdp",))
    tgt_mesh = jax.sharding.Mesh(np.asarray(src_devs), ("ep",))
    src_sh = jax.sharding.NamedSharding(
        src_mesh, jax.sharding.PartitionSpec("fsdp", None)
    )
    tgt_sh = jax.sharding.NamedSharding(
        tgt_mesh, jax.sharding.PartitionSpec(None, "ep")
    )
    expected = np.arange(16, dtype=np.float32).reshape(4, 4)
    src_w = {"base": {"w": jax.device_put(expected, src_sh)}}
    old_dst = jax.device_put(np.zeros((4, 4), dtype=np.float32), tgt_sh)
    dst_state = nnx.State({"model": {"w": nnx.Param(old_dst)}})
    ctx_calls: list[bool | None] = []
    update_called = False

    class _FakeVllm:
      to_hf_key_mappings = None
      transformer_state = dst_state

      @contextlib.contextmanager
      def _weight_update_context(self, *, preserve_active_kv_cache=None):
        ctx_calls.append(preserve_active_kv_cache)
        yield

      def update_params(self, *args, **kwargs):
        nonlocal update_called
        del args, kwargs
        update_called = True

    sampler = types.SimpleNamespace(
        vllm_sampler=_FakeVllm(), transformer_state=dst_state
    )
    cerebro_runtime.sync_weights_to_samplers(
        src_w, [sampler], preserve_active_kv_cache=False
    )
    self.assertFalse(update_called)
    self.assertEqual(ctx_calls, [False])
    updated = dst_state["model"]["w"][...]
    self.assertEqual(updated.sharding.spec, tgt_sh.spec)
    self.assertEqual(
        [d.id for d in updated.sharding.mesh.devices.flat],
        [d.id for d in src_devs],
    )
    np.testing.assert_allclose(np.asarray(updated), expected)

  def test_sync_weights_compact_first_colocated_reordered_mesh(self):
    src_devs = self.devices[:2]
    tgt_devs = [src_devs[1], src_devs[0]]
    src_mesh = jax.sharding.Mesh(np.asarray(src_devs), ("fsdp",))
    tgt_mesh = jax.sharding.Mesh(np.asarray(tgt_devs), ("dp",))
    src_sh = jax.sharding.NamedSharding(
        src_mesh, jax.sharding.PartitionSpec("fsdp", None)
    )
    tgt_sh = jax.sharding.NamedSharding(
        tgt_mesh, jax.sharding.PartitionSpec(None, None)
    )
    expected = np.arange(16, dtype=np.float32).reshape(4, 4)
    src_w = {"base": {"w": jax.device_put(expected, src_sh)}}
    old_dst = jax.device_put(np.zeros((4, 4), dtype=np.float32), tgt_sh)
    dst_state = nnx.State({"model": {"w": nnx.Param(old_dst)}})
    events: list[str] = []
    compact_outs: list[jax.Array] = []
    copied_targets: list[jax.sharding.NamedSharding] = []

    class _FakeVllm:
      to_hf_key_mappings = None
      transformer_state = dst_state

      @contextlib.contextmanager
      def _weight_update_context(self, *, preserve_active_kv_cache=None):
        events.append(f"enter:{preserve_active_kv_cache}")
        yield
        events.append(
            f"exit_deleted={all(a.is_deleted() for a in compact_outs)}"
        )

    def _recording_reshard(source, target):
      out = tuple(
          jax.device_put(a, s) for a, s in zip(source, target, strict=True)
      )
      compact_outs.extend(out)
      copied_targets.extend(target)
      events.append("copy_compact")
      return out

    sampler = types.SimpleNamespace(
        vllm_sampler=_FakeVllm(), transformer_state=dst_state
    )
    with mock.patch("tunix.utils.reshard.reshard_pytree", _recording_reshard):
      cerebro_runtime.sync_weights_to_samplers(
          src_w, [sampler], preserve_active_kv_cache=False
      )
    self.assertEqual(
        events, ["copy_compact", "enter:False", "exit_deleted=True"]
    )
    self.assertLen(copied_targets, 1)
    self.assertEqual(copied_targets[0].spec, src_sh.spec)
    self.assertEqual(
        [d.id for d in copied_targets[0].mesh.devices.flat],
        [d.id for d in tgt_devs],
    )
    updated = dst_state["model"]["w"][...]
    self.assertEqual(updated.sharding.spec, tgt_sh.spec)
    self.assertEqual(
        [d.id for d in updated.sharding.mesh.devices.flat],
        [d.id for d in tgt_devs],
    )
    np.testing.assert_allclose(np.asarray(updated), expected)

  def test_sync_weights_compact_first_disaggregated_homogeneous(self):
    src_devs = self.devices[:2]
    tgt_devs = [self.devices[3], self.devices[2]]
    src_mesh = jax.sharding.Mesh(np.asarray(src_devs), ("fsdp",))
    tgt_mesh = jax.sharding.Mesh(np.asarray(tgt_devs), ("ep",))
    src_sh = jax.sharding.NamedSharding(
        src_mesh, jax.sharding.PartitionSpec("fsdp", None)
    )
    tgt_sh = jax.sharding.NamedSharding(
        tgt_mesh, jax.sharding.PartitionSpec(None, "ep")
    )
    expected = np.arange(16, dtype=np.float32).reshape(4, 4)
    src_w = {"base": {"w": jax.device_put(expected, src_sh)}}
    dst_state = nnx.State({
        "model": {
            "w": nnx.Param(jax.device_put(np.zeros((4, 4), np.float32), tgt_sh))
        }
    })
    compact_outs: list[jax.Array] = []
    copied_targets: list[jax.sharding.NamedSharding] = []
    ctx_flags: list[bool | None] = []

    class _FakeVllm:
      to_hf_key_mappings = None
      transformer_state = dst_state

      @contextlib.contextmanager
      def _weight_update_context(self, *, preserve_active_kv_cache=None):
        ctx_flags.append(preserve_active_kv_cache)
        yield
        self.exited_with_deleted = all(a.is_deleted() for a in compact_outs)

    vllm = _FakeVllm()

    def _recording_reshard(source, target):
      out = tuple(
          jax.device_put(a, s) for a, s in zip(source, target, strict=True)
      )
      compact_outs.extend(out)
      copied_targets.extend(target)
      return out

    sampler = types.SimpleNamespace(
        vllm_sampler=vllm, transformer_state=dst_state
    )
    with mock.patch("tunix.utils.reshard.reshard_pytree", _recording_reshard):
      cerebro_runtime.sync_weights_to_samplers(
          src_w, [sampler], preserve_active_kv_cache=True
      )
    self.assertEqual(ctx_flags, [True])
    self.assertTrue(vllm.exited_with_deleted)
    self.assertEqual(copied_targets[0].spec, src_sh.spec)
    self.assertEqual(
        [d.id for d in copied_targets[0].mesh.devices.flat],
        [d.id for d in tgt_devs],
    )
    updated = dst_state["model"]["w"][...]
    self.assertEqual(updated.sharding.spec, tgt_sh.spec)
    np.testing.assert_allclose(np.asarray(updated), expected)

  def test_sync_weights_pre_reshards_reverse_replicated_source(self):
    src_devs = self.devices[:2]
    tgt_devs = [self.devices[3], self.devices[2]]
    src_mesh = jax.sharding.Mesh(np.asarray(src_devs), ("dp",))
    tgt_mesh = jax.sharding.Mesh(np.asarray(tgt_devs), ("ep",))
    src_sh = jax.sharding.NamedSharding(
        src_mesh, jax.sharding.PartitionSpec(None, None)
    )
    tgt_sh = jax.sharding.NamedSharding(
        tgt_mesh, jax.sharding.PartitionSpec(None, "ep")
    )
    expected = np.arange(16, dtype=np.float32).reshape(4, 4)
    src_w = {"base": {"w": jax.device_put(expected, src_sh)}}
    dst_state = nnx.State({
        "model": {
            "w": nnx.Param(jax.device_put(np.zeros((4, 4), np.float32), tgt_sh))
        }
    })
    received: list[jax.Array] = []

    class _FakeVllm:
      to_hf_key_mappings = None
      transformer_state = dst_state

      def update_params(self, weights, *, preserve_active_kv_cache=None):
        del preserve_active_kv_cache
        arr = weights["w"]
        received.append(arr)
        np.testing.assert_allclose(np.asarray(arr), expected)

    sampler = types.SimpleNamespace(
        vllm_sampler=_FakeVllm(), transformer_state=dst_state
    )
    cerebro_runtime.sync_weights_to_samplers(
        src_w, [sampler], preserve_active_kv_cache=True
    )
    self.assertLen(received, 1)
    self.assertIsInstance(received[0].sharding, jax.sharding.NamedSharding)
    assert isinstance(received[0].sharding, jax.sharding.NamedSharding)
    self.assertEqual(received[0].sharding.spec, tgt_sh.spec)
    self.assertEqual(
        [d.id for d in received[0].sharding.mesh.devices.flat],
        [d.id for d in src_devs],
    )
    self.assertTrue(received[0].is_deleted())

  def test_colocated_driver_pauses_and_drains_batch_queue_before_release(self):
    shared_devs = self.devices[:2]
    trainer_mesh = jax.sharding.Mesh(np.asarray(shared_devs), ("x",))
    rollout_mesh = jax.sharding.Mesh(np.asarray(shared_devs), ("tp",))
    trainer = _CerebroFakeTrainer(trainer_mesh, optimizer_offload=True)
    sampler = _CerebroFakeSampler(
        "rollout-0", rollout_mesh, events=trainer.events
    )
    queued = ["inflight-step"]

    class _FakeEngine:

      def __init__(self):
        self.engine_core = types.SimpleNamespace(batch_queue=queued)

      def step(self):
        queued.pop()
        trainer.events.append("rollout-0:drain_step")

    setattr(sampler, "_driver", types.SimpleNamespace(llm_engine=_FakeEngine()))
    mgr = _FakeRolloutManager(sampler)
    cfg = _make_test_config(
        max_steps=1, off_policy_steps=0, in_flight_weight_updates=False
    )
    dataset = [{"prompt": "Solve 1", "metadata": {}} for _ in range(4)]

    asyncio.run(
        cerebro_colocated_driver.run_cerebro_colocated_driver(
            cfg,
            trainer=trainer,  # type: ignore[arg-type]
            samplers=[sampler],
            managers=[mgr],  # type: ignore[list-item]
            dataset=dataset,
            pad_id=0,
            eos_id=1,
            offload_trainer=True,
        )
    )
    self.assertEmpty(queued)
    pause_idx = trainer.events.index("rollout-0:pause(keep)")
    drain_idx = trainer.events.index("rollout-0:drain_step")
    resume_idx = trainer.events.index("rollout-0:resume")
    release_indices = [
        i for i, e in enumerate(trainer.events) if ":release(" in e
    ]
    self.assertLess(pause_idx, drain_idx)
    self.assertTrue(any(drain_idx < r < resume_idx for r in release_indices))

  def test_get_sampler_device_order_reads_transformer_state_mesh(self):
    ordered = [
        self.devices[2],
        self.devices[0],
        self.devices[3],
        self.devices[1],
    ]
    mesh = jax.sharding.Mesh(np.asarray(ordered).reshape(2, 2), ("dp", "ep"))
    sh = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("dp", None)
    )
    state = nnx.State({"w": nnx.Param(jax.device_put(np.zeros((2, 2)), sh))})
    sampler = types.SimpleNamespace(
        vllm_sampler=types.SimpleNamespace(transformer_state=state)
    )
    got = cerebro_runtime.get_sampler_device_order(sampler)
    self.assertIsNotNone(got)
    assert got is not None
    self.assertEqual([d.id for d in got], [d.id for d in ordered])

  def test_sync_weights_multi_sampler_stages_and_fans_out_raw_copies(self):
    src_devs = self.devices[:2]
    src_mesh = jax.sharding.Mesh(np.asarray(src_devs), ("fsdp",))
    src_sh = jax.sharding.NamedSharding(
        src_mesh, jax.sharding.PartitionSpec("fsdp", None)
    )
    expected = np.arange(16, dtype=np.float32).reshape(4, 4)
    src_w = {"base": {"w": jax.device_put(expected, src_sh)}}

    copied_pairs: list[tuple[list[int], list[int]]] = []
    samplers = []
    dst_states = []
    for dev in self.devices[2:]:
      r_mesh = jax.sharding.Mesh(np.asarray([dev]), ("tp",))
      r_sh = jax.sharding.NamedSharding(
          r_mesh, jax.sharding.PartitionSpec(None, None)
      )
      dst_state = nnx.State({
          "model": {
              "w": nnx.Param(jax.device_put(np.zeros((4, 4), np.float32), r_sh))
          }
      })
      dst_states.append(dst_state)

      class _FakeVllm:
        to_hf_key_mappings = None

        def __init__(self, st):
          self.transformer_state = st
          self.update_params_called = False

        @contextlib.contextmanager
        def _weight_update_context(self, *, preserve_active_kv_cache=None):
          del preserve_active_kv_cache
          yield

        def update_params(self, *args, **kwargs):
          del args, kwargs
          self.update_params_called = True

      vllm = _FakeVllm(dst_state)
      samplers.append(
          types.SimpleNamespace(vllm_sampler=vllm, transformer_state=dst_state)
      )

    def _recording_reshard(source, target):
      src_arr = source["w"]
      tgt_sh = target["w"]
      copied_pairs.append((
          [d.id for d in src_arr.sharding.mesh.devices.flat],
          [d.id for d in tgt_sh.mesh.devices.flat],
      ))
      return {"w": jax.device_put(src_arr, tgt_sh)}

    with mock.patch("tunix.utils.reshard.reshard_pytree", _recording_reshard):
      cerebro_runtime.sync_weights_to_samplers(
          src_w, samplers, preserve_active_kv_cache=True
      )
    self.assertLen(copied_pairs, 2)
    self.assertEqual(
        sorted(copied_pairs),
        [
            ([self.devices[0].id], [self.devices[2].id]),
            ([self.devices[1].id], [self.devices[3].id]),
        ],
    )
    for st, s in zip(dst_states, samplers, strict=True):
      self.assertFalse(s.vllm_sampler.update_params_called)
      np.testing.assert_allclose(np.asarray(st["model"]["w"][...]), expected)

  def test_build_weight_key_mask_matches_raw_paths_and_skips_unmatched(self):
    weights = {"base": {"w": 1.0, "layers": {0: {"k": 2.0}}}}
    transformer_state = nnx.State({
        "model": {
            "w": nnx.Param(0.0),
            "layers": {0: {"k": nnx.Param(0.0), "cos_sin_cache": nnx.Param(0)}},
            "aux_idx": nnx.Param(0),
        }
    })
    mask = cerebro_runtime.build_weight_key_mask(weights, transformer_state)
    self.assertEqual(mask, {"model": {"w": None, "layers": {"0": {"k": None}}}})

  def test_suspend_cyclic_gc_disables_collects_and_restores(self):
    was_enabled = gc.isenabled()
    gc.enable()
    try:
      with mock.patch.object(gc, "collect") as mock_collect:
        with cerebro_runtime.suspend_cyclic_gc():
          self.assertFalse(gc.isenabled())
          mock_collect.assert_not_called()
        self.assertTrue(gc.isenabled())
        mock_collect.assert_called_once_with()
      gc.disable()
      with mock.patch.object(gc, "collect") as mock_collect:
        with cerebro_runtime.suspend_cyclic_gc():
          self.assertFalse(gc.isenabled())
        self.assertFalse(gc.isenabled())
        mock_collect.assert_not_called()
    finally:
      if was_enabled:
        gc.enable()
      else:
        gc.disable()

  def test_colocated_driver_passes_weight_key_mask_to_release(self):
    shared_devs = self.devices[:2]
    trainer_mesh = jax.sharding.Mesh(np.asarray(shared_devs), ("x",))
    rollout_mesh = jax.sharding.Mesh(np.asarray(shared_devs), ("tp",))
    trainer = _CerebroFakeTrainer(trainer_mesh, optimizer_offload=True)
    sampler = _CerebroFakeSampler(
        "rollout-0", rollout_mesh, events=trainer.events
    )
    setattr(
        sampler,
        "transformer_state",
        nnx.State(
            {"model": {"weight": nnx.Param(0.0), "cos_sin_cache": nnx.Param(0)}}
        ),
    )
    setattr(sampler, "to_hf_key_mappings", None)
    mgr = _FakeRolloutManager(sampler)
    cfg = _make_test_config(
        max_steps=1, off_policy_steps=0, in_flight_weight_updates=False
    )
    dataset = [{"prompt": "Solve 1", "metadata": {}} for _ in range(4)]

    asyncio.run(
        cerebro_colocated_driver.run_cerebro_colocated_driver(
            cfg,
            trainer=trainer,  # type: ignore[arg-type]
            samplers=[sampler],
            managers=[mgr],  # type: ignore[list-item]
            dataset=dataset,
            pad_id=0,
            eos_id=1,
            offload_trainer=True,
        )
    )
    self.assertNotEmpty(sampler.release_calls)
    for free_weights, src_state in sampler.release_calls:
      self.assertTrue(free_weights)
      self.assertEqual(src_state, {"model": {"weight": None}})


if __name__ == "__main__":
  absltest.main()
