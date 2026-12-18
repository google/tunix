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

"""Unit tests for `tunix.rl.rollout.vllm_torchtpu_worker_extension`."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from typing import Any
from unittest import mock

_FORBIDDEN_LAZY_PREFIXES = (
    "torch",
    "jax",
    "flax",
    "orbax",
    "tpu_sync",
    "vllm",
    "vllm_torchtpu",
    "tunix.experimental",
)


def _find_forbidden_imports() -> list[str]:
  return sorted(
      m
      for m in sys.modules
      if any(m == p or m.startswith(f"{p}.") for p in _FORBIDDEN_LAZY_PREFIXES)
  )


if os.environ.get("_VLLM_TORCHTPU_EXT_LAZY_SUBPROCESS") == "1":
  import tunix.rl.rollout.vllm_torchtpu_worker_extension  # pylint: disable=g-import-not-at-top,unused-import

  bad = _find_forbidden_imports()
  if bad:
    raise AssertionError(f"Unexpected eager imports: {bad}")
  sys.exit(0)

from absl.testing import absltest  # pylint: disable=g-import-not-at-top
from absl.testing import parameterized  # pylint: disable=g-import-not-at-top
import torch  # pylint: disable=g-import-not-at-top
from tunix.rl.rollout import vllm_sampler  # pylint: disable=g-import-not-at-top
from tunix.rl.rollout import vllm_torchtpu_worker_extension as ext_lib  # pylint: disable=g-import-not-at-top
from tunix.rl.weight_sync import weight_sync  # pylint: disable=g-import-not-at-top


class _FakeWeightSynchronizer:
  """In-memory CPU fake for `tpu_sync.api.torch.weight_synchronizer`."""

  instances: list[_FakeWeightSynchronizer] = []

  def __init__(
      self,
      device_tensors: list[list[torch.Tensor]],
      *,
      local_port: int = 0,
      parallelism: int = 4,
      listener_port: int = 0,
      bind_ip: str | None = None,
      auto_h2d: bool = True,
      global_shard_indices: list[int] | None = None,
  ) -> None:
    self.device_tensors = device_tensors
    self.local_port = local_port
    self.parallelism = parallelism
    self.listener_port = listener_port or 41002
    self.bind_ip = bind_ip
    self.auto_h2d = auto_h2d
    self.global_shard_indices = list(global_shard_indices or [])
    self.unique_dummy_ids = {id(slot[0]) for slot in device_tensors}
    self.unbind_called = False
    self.h2d_called = False
    self.shutdown_called = False
    self.waited_uuids: list[int] = []
    self._host_buffers: list[torch.Tensor] = [
        torch.empty(slot[0].numel() * slot[0].element_size(), dtype=torch.uint8)
        for slot in device_tensors
    ]
    _FakeWeightSynchronizer.instances.append(self)

  def unbind_weights(self) -> None:
    self.unbind_called = True

  def get_local_endpoints(self) -> list[dict[str, str]]:
    host = self.bind_ip or "127.0.0.1"
    return [{"endpoint": f"{host}:41001"}]

  def wait_for_transfer_completion(self, uuid: int) -> None:
    self.waited_uuids.append(uuid)

  def h2d(self) -> None:
    self.h2d_called = True
    raise AssertionError("WeightSynchronizer.h2d() must never be called")

  def get_host_buffer(self, layer_idx: int, shard_idx: int) -> torch.Tensor:
    if shard_idx != 0:
      raise IndexError(f"Unexpected shard_idx={shard_idx}")
    return self._host_buffers[layer_idx]

  def stage_tensor(self, layer_idx: int, tensor: torch.Tensor) -> None:
    raw = tensor.contiguous().view(torch.uint8).reshape(-1)
    self._host_buffers[layer_idx][: raw.numel()].copy_(raw)

  def shutdown(self) -> None:
    self.shutdown_called = True


class _FakeLinear(torch.nn.Module):
  """Minimal linear module mimicking `vllm-torchtpu` weight layout attrs."""

  def __init__(
      self,
      in_features: int,
      out_features: int,
      *,
      dtype: torch.dtype = torch.bfloat16,
      flipped: bool = True,
      output_sizes: list[int] | None = None,
      num_kv_head_replicas: int = 1,
      tp_size: int | None = None,
      tp_rank: int | None = None,
  ) -> None:
    super().__init__()
    self.weight = torch.nn.Parameter(
        torch.zeros((in_features, out_features), dtype=dtype),
        requires_grad=False,
    )
    if flipped:
      setattr(self, ext_lib._WEIGHT_FLIPPED_ATTR, True)
    if output_sizes is not None:
      self.output_sizes = output_sizes
    self.num_kv_head_replicas = num_kv_head_replicas
    if tp_size is not None:
      self.tp_size = tp_size
    if tp_rank is not None:
      self.tp_rank = tp_rank


class _FakeEmbedding(torch.nn.Module):
  """Minimal sharded embedding / LM head module."""

  def __init__(
      self,
      local_vocab: int,
      hidden: int,
      tp_size: int,
      *,
      padded_vocab: int | None = None,
      dtype: torch.dtype = torch.bfloat16,
      shared_weight: torch.nn.Parameter | None = None,
  ) -> None:
    super().__init__()
    self.num_embeddings = local_vocab * tp_size
    self.num_embeddings_padded = (
        self.num_embeddings if padded_vocab is None else padded_vocab
    )
    if shared_weight is not None:
      self.weight = shared_weight
    else:
      self.weight = torch.nn.Parameter(
          torch.zeros((local_vocab, hidden), dtype=dtype),
          requires_grad=False,
      )


class _FakeRMSNorm(torch.nn.Module):
  """Minimal 1D norm layer."""

  def __init__(
      self, hidden: int, *, dtype: torch.dtype = torch.bfloat16
  ) -> None:
    super().__init__()
    self.weight = torch.nn.Parameter(
        torch.zeros((hidden,), dtype=dtype), requires_grad=False
    )


class _FakeAttn(torch.nn.Module):

  def __init__(
      self,
      hidden: int,
      q_out: int,
      k_out: int,
      v_out: int,
      tp_size: int,
      *,
      dtype: torch.dtype = torch.bfloat16,
      flip_qkv: bool = True,
      flip_o: bool = True,
      num_kv_head_replicas: int = 1,
  ) -> None:
    super().__init__()
    self.qkv_proj = _FakeLinear(
        hidden,
        q_out + k_out + v_out,
        dtype=dtype,
        flipped=flip_qkv,
        output_sizes=[q_out * tp_size, k_out * tp_size, v_out * tp_size],
        num_kv_head_replicas=num_kv_head_replicas,
    )
    self.o_proj = _FakeLinear(
        q_out, hidden, dtype=dtype, flipped=flip_o
    )


class _FakeMLP(torch.nn.Module):

  def __init__(
      self,
      hidden: int,
      inter: int,
      tp_size: int,
      *,
      dtype: torch.dtype = torch.bfloat16,
      flip_gate_up: bool = True,
      flip_down: bool = True,
  ) -> None:
    super().__init__()
    self.gate_up_proj = _FakeLinear(
        hidden,
        inter * 2,
        dtype=dtype,
        flipped=flip_gate_up,
        output_sizes=[inter * tp_size, inter * tp_size],
    )
    self.down_proj = _FakeLinear(
        inter, hidden, dtype=dtype, flipped=flip_down
    )


class _FakeDecoderLayer(torch.nn.Module):

  def __init__(
      self,
      hidden: int,
      q_out: int,
      k_out: int,
      v_out: int,
      inter: int,
      tp_size: int,
      *,
      dtype: torch.dtype = torch.bfloat16,
      flip_qkv: bool = True,
      flip_o: bool = True,
      flip_gate_up: bool = True,
      flip_down: bool = True,
      num_kv_head_replicas: int = 1,
  ) -> None:
    super().__init__()
    self.input_layernorm = _FakeRMSNorm(hidden, dtype=dtype)
    self.self_attn = _FakeAttn(
        hidden,
        q_out,
        k_out,
        v_out,
        tp_size,
        dtype=dtype,
        flip_qkv=flip_qkv,
        flip_o=flip_o,
        num_kv_head_replicas=num_kv_head_replicas,
    )
    self.mlp = _FakeMLP(
        hidden,
        inter,
        tp_size,
        dtype=dtype,
        flip_gate_up=flip_gate_up,
        flip_down=flip_down,
    )


class _FakeQwenInner(torch.nn.Module):

  def __init__(
      self,
      local_vocab: int,
      hidden: int,
      q_out: int,
      k_out: int,
      v_out: int,
      inter: int,
      tp_size: int,
      *,
      num_layers: int = 1,
      dtype: torch.dtype = torch.bfloat16,
      padded_vocab: int | None = None,
      flip_qkv: bool = True,
      flip_o: bool = True,
      flip_gate_up: bool = True,
      flip_down: bool = True,
      num_kv_head_replicas: int = 1,
  ) -> None:
    super().__init__()
    self.embed_tokens = _FakeEmbedding(
        local_vocab,
        hidden,
        tp_size,
        padded_vocab=padded_vocab,
        dtype=dtype,
    )
    self.layers = torch.nn.ModuleList([
        _FakeDecoderLayer(
            hidden,
            q_out,
            k_out,
            v_out,
            inter,
            tp_size,
            dtype=dtype,
            flip_qkv=flip_qkv,
            flip_o=flip_o,
            flip_gate_up=flip_gate_up,
            flip_down=flip_down,
            num_kv_head_replicas=num_kv_head_replicas,
        )
        for _ in range(num_layers)
    ])


class _FakeQwenForCausalLM(torch.nn.Module):

  def __init__(
      self,
      *,
      local_vocab: int = 8,
      hidden: int = 4,
      q_out: int = 4,
      k_out: int = 2,
      v_out: int = 2,
      inter: int = 6,
      tp_size: int = 1,
      num_layers: int = 1,
      tied: bool = False,
      dtype: torch.dtype = torch.bfloat16,
      padded_vocab: int | None = None,
      flip_qkv: bool = True,
      flip_o: bool = True,
      flip_gate_up: bool = True,
      flip_down: bool = True,
      num_kv_head_replicas: int = 1,
  ) -> None:
    super().__init__()
    self.model = _FakeQwenInner(
        local_vocab,
        hidden,
        q_out,
        k_out,
        v_out,
        inter,
        tp_size,
        num_layers=num_layers,
        dtype=dtype,
        padded_vocab=padded_vocab,
        flip_qkv=flip_qkv,
        flip_o=flip_o,
        flip_gate_up=flip_gate_up,
        flip_down=flip_down,
        num_kv_head_replicas=num_kv_head_replicas,
    )
    shared = self.model.embed_tokens.weight if tied else None
    self.lm_head = _FakeEmbedding(
        local_vocab,
        hidden,
        tp_size,
        padded_vocab=padded_vocab,
        dtype=dtype,
        shared_weight=shared,
    )


class _DummyWorker(ext_lib.VllmTorchTpuWorkerExtension):
  """Minimal host worker carrying attributes read by the extension."""

  def __init__(
      self,
      model: torch.nn.Module | None,
      *,
      tp_size: int = 1,
      rank: int = 0,
      dp_rank: int | None = 0,
      supports_processed_logprobs: bool = False,
  ) -> None:
    self.rank = rank
    self.parallel_config = types.SimpleNamespace(
        tensor_parallel_size=tp_size,
        data_parallel_rank=dp_rank,
    )
    self.cache_config = types.SimpleNamespace(num_gpu_blocks=128, block_size=16)
    self.model_runner = types.SimpleNamespace(
        get_model=lambda: model,
        supports_processed_logprobs=supports_processed_logprobs,
        xla_compile_count=3,
    )


def _stage_expected_weights(
    ws: _FakeWeightSynchronizer,
    meta: dict[str, Any],
    seed_offset: int = 1,
) -> dict[str, torch.Tensor]:
  """Populates `ws` host buffers with deterministic `bfloat16` tensors."""
  staged: dict[str, torch.Tensor] = {}
  tp_size = meta["mesh_shape"][0]
  for idx, var in enumerate(meta["variables"]):
    layer_idx = var["layer_idx"]
    global_shape = tuple(var["shape"])
    sharding = tuple(var["sharding_spec"])
    local_shape = tuple(
        dim // tp_size if axis == "tp" else dim
        for dim, axis in zip(global_shape, sharding)
    )
    numel = 1
    for d in local_shape:
      numel *= d
    tensor = (
        torch.arange(numel, dtype=torch.float32) + float(idx + seed_offset)
    ).to(torch.bfloat16).reshape(local_shape)
    ws.stage_tensor(layer_idx, tensor)
    staged[var["name"]] = tensor
  return staged


class VllmTorchTpuWorkerExtensionTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    _FakeWeightSynchronizer.instances.clear()
    self._ws_patcher = mock.patch.object(
        ext_lib,
        "_get_weight_synchronizer_cls",
        return_value=_FakeWeightSynchronizer,
    )
    self._ws_patcher.start()
    self.addCleanup(self._ws_patcher.stop)

  def test_lazy_import_does_not_pull_ml_frameworks(self) -> None:
    if sys.executable:
      code = (
          "import sys; "
          f"sys.path[:] = {sys.path!r}; "
          "import tunix.rl.rollout.vllm_torchtpu_worker_extension; "
          f"prefixes = {_FORBIDDEN_LAZY_PREFIXES!r}; "
          "bad = [m for m in sys.modules "
          "if any(m == p or m.startswith(p + '.') for p in prefixes)]; "
          "assert not bad, f'Unexpected eager imports: {bad}'"
      )
      cmd = [sys.executable, "-c", code]
      env = os.environ
    else:
      cmd = [sys.argv[0]]
      env = {**os.environ, "_VLLM_TORCHTPU_EXT_LAZY_SUBPROCESS": "1"}
    proc = subprocess.run(
        cmd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    self.assertEqual(
        proc.returncode,
        0,
        msg=f"stdout={proc.stdout}\nstderr={proc.stderr}",
    )

  def test_lazy_helpers_resolve_weight_synchronizer_and_attr(self) -> None:
    self._ws_patcher.stop()
    fake_ws_mod = types.SimpleNamespace(
        WeightSynchronizer=_FakeWeightSynchronizer
    )
    with mock.patch.object(
        ext_lib.importlib, "import_module", return_value=fake_ws_mod
    ) as mock_import:
      cls = ext_lib._get_weight_synchronizer_cls()
    self.assertIs(cls, _FakeWeightSynchronizer)
    mock_import.assert_called_once_with(
        "tpu_sync.api.torch.weight_synchronizer"
    )

    with mock.patch.object(
        ext_lib.importlib,
        "import_module",
        side_effect=ImportError("no vllm_torchtpu"),
    ):
      self.assertEqual(
          ext_lib._weight_flipped_attr(), ext_lib._WEIGHT_FLIPPED_ATTR
      )

    fake_linear_mod = types.SimpleNamespace(
        WEIGHT_FLIPPED_ATTR="_custom_flipped"
    )
    with mock.patch.object(
        ext_lib.importlib, "import_module", return_value=fake_linear_mod
    ):
      self.assertEqual(ext_lib._weight_flipped_attr(), "_custom_flipped")

  def test_full_lifecycle_untied_and_deduplicated_dummies(self) -> None:
    model = _FakeQwenForCausalLM(num_layers=2, tied=False, tp_size=2)
    worker = _DummyWorker(model, tp_size=2, rank=1, dp_rank=0)

    meta = worker.bind_raiden_sync(
        worker_index=0,
        parallelism=2,
        job_name="rollout_test",
        auto_h2d=False,
    )
    self.assertEqual(worker.get_raiden_metadata(), meta)
    self.assertLen(_FakeWeightSynchronizer.instances, 1)
    ws = _FakeWeightSynchronizer.instances[0]
    self.assertTrue(ws.unbind_called)
    self.assertFalse(ws.auto_h2d)
    self.assertEqual(ws.parallelism, 2)
    self.assertEqual(ws.global_shard_indices, [1])
    # 2 layers share identical shapes -> unique dummy count < total slot count.
    self.assertLess(len(ws.unique_dummy_ids), len(ws.device_tensors))

    # Metadata variable names are already canonical and sorted by canonical name
    # so `layer_idx` matches the trainer exporter's Raiden buffer indices.
    var_names = [v["name"] for v in meta["variables"]]
    self.assertEqual(var_names, sorted(var_names))
    self.assertEqual(
        [v["layer_idx"] for v in meta["variables"]],
        list(range(len(meta["variables"]))),
    )
    self.assertEqual(var_names[0], "embed_tokens.weight")
    self.assertEqual(var_names[-1], "lm_head.weight")
    canonical = weight_sync.canonicalize_variable_names(meta)
    self.assertEqual(canonical, meta)
    parsed = weight_sync.WorkUnitMetadata.from_dict(canonical)
    self.assertIs(parsed.auto_h2d, False)
    self.assertEqual(
        parsed.unit,
        weight_sync.WorkUnitId(
            job_name="rollout_test",
            job_replica_id="1",
            data_name="",
            data_replica_idx=0,
        ),
    )
    self.assertEqual(parsed.mesh_shape, (2,))
    self.assertEqual(parsed.mesh_axes, ("tp",))
    self.assertEqual(parsed.transport_mode, "tcp")
    self.assertIs(parsed.use_ffi, False)
    # embed_tokens + lm_head + 2 * (norm, q, k, v, o, gate, up, down) = 18.
    self.assertLen(parsed.variables, 18)

    worker.start_weight_update(free_kv_cache=False)
    self.assertTrue(worker._weight_update_active)
    assert worker._raiden_state is not None
    self.assertTrue(worker._raiden_state.update_active)

    staged = _stage_expected_weights(ws, meta)
    h2d_result = worker.raiden_h2d(uuid=1)
    self.assertEqual(ws.waited_uuids, [1])
    self.assertFalse(ws.h2d_called)
    self.assertCountEqual(h2d_result.keys(), ["__raiden_metrics__"])
    metrics = h2d_result["__raiden_metrics__"]
    self.assertGreaterEqual(metrics["wait_ms"], 0.0)
    self.assertGreaterEqual(metrics["copy_ms"], 0.0)
    self.assertGreaterEqual(metrics["total_ms"], 0.0)

    # Verify standalone and stitched fused weights bit-for-bit.
    self.assertTrue(
        torch.equal(
            model.model.embed_tokens.weight,
            staged["embed_tokens.weight"],
        )
    )
    self.assertTrue(
        torch.equal(model.lm_head.weight, staged["lm_head.weight"])
    )
    for layer_idx in range(2):
      layer = model.model.layers[layer_idx]
      p = f"layers.{layer_idx}"
      self.assertTrue(
          torch.equal(
              layer.input_layernorm.weight,
              staged[f"{p}.input_layernorm.weight"],
          )
      )
      expected_qkv = torch.cat(
          [
              staged[f"{p}.self_attn.q_proj.weight"],
              staged[f"{p}.self_attn.k_proj.weight"],
              staged[f"{p}.self_attn.v_proj.weight"],
          ],
          dim=1,
      )
      self.assertTrue(
          torch.equal(layer.self_attn.qkv_proj.weight, expected_qkv)
      )
      self.assertTrue(
          torch.equal(
              layer.self_attn.o_proj.weight,
              staged[f"{p}.self_attn.o_proj.weight"],
          )
      )
      expected_gate_up = torch.cat(
          [
              staged[f"{p}.mlp.gate_proj.weight"],
              staged[f"{p}.mlp.up_proj.weight"],
          ],
          dim=1,
      )
      self.assertTrue(
          torch.equal(layer.mlp.gate_up_proj.weight, expected_gate_up)
      )
      self.assertTrue(
          torch.equal(
              layer.mlp.down_proj.weight,
              staged[f"{p}.mlp.down_proj.weight"],
          )
      )

    self.assertIsNone(worker.refresh_model_state_leaves())
    worker.finish_weight_update()
    self.assertFalse(worker._weight_update_active)
    assert worker._raiden_state is not None
    self.assertFalse(worker._raiden_state.update_active)
    self.assertEqual(worker.raiden_metrics(), metrics)

    # Payload without VERIFY_WEIGHTS yields no checksums and keeps metrics.
    checksums, merged = vllm_sampler._extract_raiden_h2d_payload([h2d_result])
    self.assertEqual(checksums, [])
    self.assertEqual(merged, metrics)

    worker.close_raiden_weight_sync()
    self.assertTrue(ws.shutdown_called)
    self.assertIsNone(worker._raiden_state)
    self.assertEqual(worker.raiden_metrics(), {})
    with self.assertRaises(RuntimeError):
      worker.get_raiden_metadata()

  def test_tied_lm_head_is_deduplicated(self) -> None:
    model = _FakeQwenForCausalLM(num_layers=1, tied=True, tp_size=1)
    worker = _DummyWorker(model, tp_size=1, rank=0)
    meta = worker.bind_raiden_sync(job_name="tied_job")

    var_names = [v["name"] for v in meta["variables"]]
    self.assertIn("embed_tokens.weight", var_names)
    self.assertNotIn("lm_head.weight", var_names)

    ws = _FakeWeightSynchronizer.instances[0]
    staged = _stage_expected_weights(ws, meta)
    worker.raiden_h2d(uuid=7)
    self.assertTrue(
        torch.equal(
            model.model.embed_tokens.weight,
            staged["embed_tokens.weight"],
        )
    )
    self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)

  def test_verify_weights_and_vllm_sampler_payload_extraction(self) -> None:
    model = _FakeQwenForCausalLM(num_layers=1, tied=True)
    worker = _DummyWorker(model)
    meta = worker.bind_raiden_sync(job_name="verify_job")
    ws = _FakeWeightSynchronizer.instances[0]
    staged = _stage_expected_weights(ws, meta)

    with mock.patch.dict(os.environ, {"VERIFY_WEIGHTS": "true"}):
      h2d_result = worker.raiden_h2d(uuid=3)

    self.assertIn("__raiden_metrics__", h2d_result)
    self.assertIn("__grand_total__", h2d_result)
    for name, tensor in staged.items():
      expected_sum = float(tensor.float().abs().sum().item())
      self.assertAlmostEqual(h2d_result[name], expected_sum, places=5)

    checksums, merged = vllm_sampler._extract_raiden_h2d_payload([h2d_result])
    self.assertLen(checksums, 1)
    self.assertIn("embed_tokens.weight", checksums[0])
    self.assertIn("__grand_total__", checksums[0])
    self.assertNotIn("__raiden_metrics__", checksums[0])
    self.assertEqual(merged, worker.raiden_metrics())

  def test_multi_dp_tp_guarantees_unique_work_unit_ids(self) -> None:
    parsed_units: list[weight_sync.WorkUnitMetadata] = []
    for dp_rank in (0, 1):
      for tp_rank in (0, 1):
        model = _FakeQwenForCausalLM(num_layers=1, tied=True, tp_size=2)
        worker = _DummyWorker(model, tp_size=2, rank=tp_rank, dp_rank=dp_rank)
        meta = worker.bind_raiden_sync(job_name="dp_rollout")
        parsed = weight_sync.WorkUnitMetadata.from_dict(
            weight_sync.canonicalize_variable_names(meta)
        )
        parsed_units.append(parsed)
        self.assertEqual(parsed.unit.data_replica_idx, dp_rank)
        self.assertEqual(parsed.unit.job_replica_id, str(tp_rank))
        sharded_vars = [v for v in parsed.variables if "tp" in v.sharding_spec]
        self.assertNotEmpty(sharded_vars)
        for v in sharded_vars:
          self.assertEqual(v.global_shard_indices, (tp_rank,))

    self.assertLen({u.unit for u in parsed_units}, 4)

  def test_idempotent_and_conflicting_rebind(self) -> None:
    model = _FakeQwenForCausalLM(num_layers=1, tied=True)
    worker = _DummyWorker(model)

    first = worker.bind_raiden_sync(worker_index=2, job_name="rollout_a")
    second = worker.bind_raiden_sync(worker_index=2, job_name="rollout_a")
    self.assertIs(first, second)
    self.assertLen(_FakeWeightSynchronizer.instances, 1)

    with self.assertRaisesRegex(ValueError, "already bound"):
      worker.bind_raiden_sync(worker_index=2, job_name="rollout_b")
    with self.assertRaisesRegex(ValueError, "already bound"):
      worker.bind_raiden_sync(worker_index=3, job_name="rollout_a")

  def test_bind_argument_validation_rejections(self) -> None:
    model = _FakeQwenForCausalLM(num_layers=1, tied=True)
    worker = _DummyWorker(model)

    with self.assertRaisesRegex(ValueError, "auto_h2d=False"):
      worker.bind_raiden_sync(auto_h2d=True)
    with self.assertRaisesRegex(TypeError, "auto_h2d"):
      worker.bind_raiden_sync(auto_h2d="false")  # type: ignore[arg-type]
    with self.assertRaisesRegex(NotImplementedError, "Delta weight sync"):
      worker.bind_raiden_sync(delta_layers={"w": {"capacity": 4}})
    with self.assertRaisesRegex(TypeError, "delta_layers"):
      worker.bind_raiden_sync(delta_layers=["w"])  # type: ignore[arg-type]
    for bad_parallelism in (0, -1, True, "4"):
      with self.assertRaisesRegex(ValueError, "parallelism"):
        worker.bind_raiden_sync(
            parallelism=bad_parallelism  # type: ignore[arg-type]
        )

  @parameterized.named_parameters(
      dict(testcase_name="unflipped_qkv", flip_qkv=False),
      dict(testcase_name="unflipped_o", flip_o=False),
      dict(testcase_name="unflipped_gate_up", flip_gate_up=False),
      dict(testcase_name="unflipped_down", flip_down=False),
  )
  def test_unflipped_linear_layers_rejected(self, **flags: bool) -> None:
    model = _FakeQwenForCausalLM(num_layers=1, tied=True, **flags)
    worker = _DummyWorker(model)
    with self.assertRaisesRegex(RuntimeError, "_tpu_weight_flipped=True"):
      worker.bind_raiden_sync()

  def test_model_invariant_rejections(self) -> None:
    bad_kv_model = _FakeQwenForCausalLM(
        num_layers=1, tied=True, num_kv_head_replicas=2
    )
    with self.assertRaisesRegex(ValueError, "num_kv_head_replicas=2"):
      _DummyWorker(bad_kv_model).bind_raiden_sync()

    padded_vocab_model = _FakeQwenForCausalLM(
        num_layers=1, tied=True, local_vocab=8, padded_vocab=16
    )
    with self.assertRaisesRegex(ValueError, "vocab padding"):
      _DummyWorker(padded_vocab_model).bind_raiden_sync()

    uncovered_model = _FakeQwenForCausalLM(num_layers=1, tied=True)
    uncovered_model.extra_proj = _FakeLinear(4, 4, flipped=True)
    with self.assertRaisesRegex(RuntimeError, "Uncovered vLLM model"):
      _DummyWorker(uncovered_model).bind_raiden_sync()

    empty_model = torch.nn.Module()
    with self.assertRaisesRegex(RuntimeError, "No parameters found"):
      _DummyWorker(empty_model).bind_raiden_sync()

  def test_unbound_invalid_uuid_and_free_kv_cache_rejections(self) -> None:
    model = _FakeQwenForCausalLM(num_layers=1, tied=True)
    worker = _DummyWorker(model)

    with self.assertRaisesRegex(RuntimeError, "bind_raiden_sync"):
      worker.get_raiden_metadata()
    with self.assertRaisesRegex(RuntimeError, "bind_raiden_sync"):
      worker.raiden_h2d(uuid=1)

    worker.bind_raiden_sync()
    for bad_uuid in (None, 0, -1, True, "1"):
      with self.assertRaisesRegex(ValueError, "positive int uuid"):
        worker.raiden_h2d(uuid=bad_uuid)  # type: ignore[arg-type]

    with self.assertRaisesRegex(NotImplementedError, "free_kv_cache=True"):
      worker.start_weight_update(free_kv_cache=True)

  def test_supports_processed_logprobs_and_compile_stats(self) -> None:
    model = _FakeQwenForCausalLM(num_layers=1, tied=True)
    worker_true = _DummyWorker(
        model, rank=2, supports_processed_logprobs=True
    )
    self.assertTrue(worker_true.supports_processed_logprobs())

    worker_false = _DummyWorker(
        model, rank=0, supports_processed_logprobs=False
    )
    self.assertFalse(worker_false.supports_processed_logprobs())

    bare_ext = ext_lib.VllmTorchTpuWorkerExtension()
    self.assertFalse(bare_ext.supports_processed_logprobs())

    stats = worker_true.get_compile_stats()
    self.assertEqual(stats["rank"], 2)
    self.assertEqual(stats["xla_compile_count"], 3)
    self.assertEqual(stats["num_gpu_blocks"], 128)
    self.assertEqual(stats["block_size"], 16)
    self.assertEqual(stats["kv_cache_capacity_tokens"], 2048)
    self.assertIn("frames_compiled", stats)


if __name__ == "__main__":
  absltest.main()
