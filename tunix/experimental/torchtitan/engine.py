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

"""TorchTitan Training Engine for distributed policy training."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import contextlib
import dataclasses
import inspect
import math
import os
import tempfile
from typing import Any, Final, TYPE_CHECKING

from etils import epath
import numpy as np
import safetensors.torch
import torch
import torch._dynamo
import torch.distributed as dist
from torch.distributed import checkpoint as dcp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import _random as dtensor_random
from torch.distributed.tensor import distribute_tensor
from torch.distributed.tensor import DTensor
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.components.optimizer.utils import get_flat_optim_state_dict
from torchtitan.components.optimizer.utils import init_optim_state
from torchtitan.components.optimizer.utils import load_flat_optim_state_dict
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.distributed.utils import clip_grad_norm_ as titan_clip_grad_norm_
from torchtitan.experiments.graph_trainer.simple_fsdp import data_parallel as simple_fsdp_data_parallel
from torchtitan.experiments.graph_trainer.simple_fsdp import disable_active_parametrization
from torchtitan.experiments.graph_trainer.simple_fsdp import MixedPrecisionPolicy
from torchtitan.experiments.tpu import utils as tpu_utils
from torchtitan.experiments.tpu import workarounds as tpu_workarounds
from torchtitan.experiments.tpu.components import unflatten_shim
from torchtitan.experiments.tpu.distributed import spmd_utils as tpu_spmd_utils
from torchtitan.experiments.tpu.graph_trainer.simple_fsdp import install_tpu_replicate_computation
from torchtitan.experiments.tpu.tpu_job_config import SplashAttentionKernelConfig
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.linear import Linear as TitanLinear
from torchtitan.models.common.moe import MoE
from tunix.experimental.torchtitan import grpo_loss
from tunix.experimental.torchtitan import model_registry
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes

if TYPE_CHECKING:
  import jax  # pylint: disable=g-import-not-at-top


_DEFAULT_DTENSOR_RNG_SEED: Final[int] = 42
_HF_EXPORT_SYNC_CHUNK_SIZE: Final[int] = 8
_TPU_DEVICE_KIND_BY_NAME: Final[Mapping[str, tuple[str, int]]] = {
    "TPU v5e": ("TPU v5 lite", 1),
    "TPU v5p": ("TPU v5", 2),
    "TPU v6e": ("TPU v6 lite", 1),
    "TPU v7": ("TPU7x", 1),
    "TPU v8i": ("TPU8i", 1),
    "TPU v8t": ("TPU8t", 1),
}


def round_up_to_bucket(length: int, bucket_size: int) -> int:
  """Rounds `length` up to the nearest multiple of `bucket_size`."""
  if bucket_size <= 0:
    raise ValueError(f"bucket_size must be positive, got {bucket_size}.")
  return ((length + bucket_size - 1) // bucket_size) * bucket_size


def reject_unsupported_payload(
    payload: datatypes.RLTrainerPayload,
) -> None:
  """Rejects packed, routed-expert, top-k, or malformed payloads."""
  if payload.segment_ids is not None or payload.segment_positions is not None:
    raise ValueError(
        "TorchTitanEngine does not support packed payloads (segment_ids and"
        " segment_positions must be None)."
    )
  if (
      payload.old_per_token_logps is not None
      and payload.old_per_token_logps.shape != payload.completion_mask.shape
  ):
    raise ValueError(
        "RLTrainerPayload.old_per_token_logps shape"
        f" {payload.old_per_token_logps.shape} must match completion_mask"
        f" shape {payload.completion_mask.shape}."
    )
  if (
      payload.ref_per_token_logps is not None
      and payload.ref_per_token_logps.shape != payload.completion_mask.shape
  ):
    raise ValueError(
        "RLTrainerPayload.ref_per_token_logps shape"
        f" {payload.ref_per_token_logps.shape} must match completion_mask"
        f" shape {payload.completion_mask.shape}."
    )
  if (
      payload.sampler_is_weights is not None
      and payload.sampler_is_weights.shape != payload.completion_mask.shape
  ):
    raise ValueError(
        "RLTrainerPayload.sampler_is_weights shape"
        f" {payload.sampler_is_weights.shape} must match completion_mask shape"
        f" {payload.completion_mask.shape}."
    )
  if payload.routed_experts is not None:
    raise ValueError(
        "TorchTitanEngine does not support non-None routed_experts."
    )
  if (
      payload.old_topk_token_ids is not None
      or payload.old_topk_logps is not None
  ):
    raise ValueError(
        "TorchTitanEngine does not yet support Score Centering payloads"
        " (old_topk_token_ids and old_topk_logps must be None)."
    )


def _validate_custom_torch_policy_loss_fn(
    loss_fn: algorithm_config.PolicyLossFn,
    algo_config: algorithm_config.AlgorithmConfig,
) -> None:
  """Runs a minimal CPU tensor dry-run verifying a custom `PolicyLossFn`."""
  dummy_logps = torch.full(
      (2, 4), -0.5, dtype=torch.float32, device="cpu", requires_grad=True
  )
  dummy_inputs = algorithm_config.PolicyLossInputs(
      per_token_logps=dummy_logps,
      completion_mask=torch.ones((2, 4), dtype=torch.float32, device="cpu"),
      advantages=torch.tensor([1.0, -1.0], dtype=torch.float32, device="cpu"),
      old_per_token_logps=(
          dummy_logps.detach() if algo_config.use_rollout_logps else None
      ),
      ref_per_token_logps=(
          dummy_logps.detach() if algo_config.requires_reference_kl else None
      ),
  )
  out = loss_fn(dummy_inputs, algo_config)
  if not isinstance(out, algorithm_config.PolicyLossOutput):
    raise TypeError(
        "Custom PolicyLossFn must return algorithm_config.PolicyLossOutput,"
        f" got {type(out).__name__}."
    )
  if not isinstance(out.loss_sum, torch.Tensor):
    raise TypeError(
        "PolicyLossOutput.loss_sum must be a torch.Tensor, got"
        f" {type(out.loss_sum).__name__}."
    )
  if not out.loss_sum.requires_grad:
    raise ValueError(
        "PolicyLossOutput.loss_sum must retain the autograd graph"
        " (requires_grad=True) with respect to per_token_logps."
    )
  if out.loss_sum.ndim != 0:
    raise ValueError(
        "PolicyLossOutput.loss_sum must be a 0D scalar torch.Tensor, got shape"
        f" {tuple(out.loss_sum.shape)}."
    )
  if not isinstance(out.denominator, torch.Tensor):
    raise TypeError(
        "PolicyLossOutput.denominator must be a torch.Tensor, got"
        f" {type(out.denominator).__name__}."
    )
  if out.denominator.ndim != 0:
    raise ValueError(
        "PolicyLossOutput.denominator must be a 0D scalar torch.Tensor, got"
        f" shape {tuple(out.denominator.shape)}."
    )
  if out.token_denom is not None:
    if not isinstance(out.token_denom, torch.Tensor):
      raise TypeError(
          "PolicyLossOutput.token_denom must be a torch.Tensor or None, got"
          f" {type(out.token_denom).__name__}."
      )
    if out.token_denom.ndim != 0:
      raise ValueError(
          "PolicyLossOutput.token_denom must be a 0D scalar torch.Tensor, got"
          f" shape {tuple(out.token_denom.shape)}."
      )
  for metric_name, metric_val in out.metrics.items():
    if not isinstance(metric_val, torch.Tensor):
      raise TypeError(
          f"PolicyLossOutput.metrics[{metric_name!r}] must be a torch.Tensor,"
          f" got {type(metric_val).__name__}."
      )
    if metric_val.ndim != 0:
      raise ValueError(
          f"PolicyLossOutput.metrics[{metric_name!r}] must be a 0D scalar"
          f" torch.Tensor, got shape {tuple(metric_val.shape)}."
      )


def _warmup_cosine_decay_lambda(
    step: int,
    warmup_steps: int,
    decay_steps: int,
    init_lr: float,
    peak_lr: float,
    end_lr: float,
) -> float:
  """Computes learning rate multiplier for linear warmup + cosine decay."""
  if peak_lr <= 0.0:
    return 0.0
  if step < warmup_steps:
    if warmup_steps == 0:
      return 1.0
    alpha = step / float(warmup_steps)
    lr = init_lr + alpha * (peak_lr - init_lr)
    return lr / peak_lr
  else:
    if decay_steps <= warmup_steps:
      return end_lr / peak_lr
    progress = (step - warmup_steps) / float(decay_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    lr = end_lr + (peak_lr - end_lr) * cosine_decay
    return lr / peak_lr


def _parse_torch_dtype(field_name: str, value: str) -> torch.dtype:
  """Parses a TorchTitanEngineConfig dtype string into a `torch.dtype`."""
  if value == "bfloat16":
    return torch.bfloat16
  if value == "float32":
    return torch.float32
  raise ValueError(
      f"TorchTitanEngine supports {field_name} 'bfloat16' or 'float32', got"
      f" {value!r}."
  )


def compute_fused_linear_logps(
    hidden: torch.Tensor,
    target_ids: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    temperature: float = 1.0,
    b_block_size: int = 1024,
    h_block_size: int = 512,
    v_block_size: int = 2048,
    fused_ce_fn: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
  """Computes completion log-probabilities via fused linear cross-entropy.

  Projects completion hidden states with `lm_head_weight` inside the Pallas
  fused linear softmax cross-entropy kernel (`reduction="none"`) so full
  `[B, R, V]` logits are never materialized.

  Args:
    hidden: `[B, R, H]` completion hidden states (before `lm_head`).
    target_ids: `[B, R]` target token IDs.
    lm_head_weight: `[V, H]` output projection weight matrix.
    temperature: Positive finite softmax scaling temperature.
    b_block_size: Token tile size for the Pallas kernel.
    h_block_size: Hidden dimension tile size for the Pallas kernel.
    v_block_size: Vocabulary tile size for the Pallas kernel.
    fused_ce_fn: Optional override callable matching
      `linear_softmax_cross_entropy_loss` for unit testing.

  Returns:
    `[B, R]` float32 log-probabilities for `target_ids`.
  """
  if not math.isfinite(temperature) or temperature <= 0:
    raise ValueError(
        f"temperature must be finite and > 0, got {temperature!r}."
    )
  if min(b_block_size, h_block_size, v_block_size) <= 0:
    raise ValueError(
        "Block sizes must all be positive, got"
        f" {(b_block_size, h_block_size, v_block_size)}."
    )
  if hidden.ndim != 3:
    raise ValueError(
        f"hidden must be a 3D [B, R, H] tensor, got shape {hidden.shape}."
    )
  if target_ids.shape != hidden.shape[:2]:
    raise ValueError(
        f"target_ids shape {target_ids.shape} must match hidden[:2] shape"
        f" {hidden.shape[:2]}."
    )
  if lm_head_weight.ndim != 2 or lm_head_weight.shape[1] != hidden.shape[2]:
    raise ValueError(
        f"lm_head_weight must be [V, {hidden.shape[2]}], got shape"
        f" {lm_head_weight.shape}."
    )

  batch_size, comp_width, hidden_dim = hidden.shape
  num_tokens = batch_size * comp_width
  if num_tokens == 0:
    return (
        hidden.sum(dim=-1).to(torch.float32) * 0.0
        + lm_head_weight[:0, :].sum().to(torch.float32)
    )

  x = hidden.reshape(num_tokens, hidden_dim)
  labels = target_ids.reshape(num_tokens).to(torch.int32)
  weights_hv = lm_head_weight.to(dtype=hidden.dtype).transpose(0, 1)

  rem = num_tokens % b_block_size
  pad = (b_block_size - rem) if rem != 0 else 0
  if pad > 0:
    x = torch.nn.functional.pad(x, (0, 0, 0, pad), value=0.0)
    labels = torch.nn.functional.pad(labels, (0, pad), value=0)

  if fused_ce_fn is None:
    from torchtitan.experiments.tpu.kernels import linear_softmax_cross_entropy_loss  # pylint: disable=g-import-not-at-top

    ce_fn = linear_softmax_cross_entropy_loss.linear_softmax_cross_entropy_loss
  else:
    ce_fn = fused_ce_fn

  ce = ce_fn(
      x,
      labels,
      weights_hv,
      reduction="none",
      implementation="mosaic_tpu",
      b_block_size=b_block_size,
      h_block_size=h_block_size,
      v_block_size=v_block_size,
      output_multiplier=1.0 / temperature,
  )
  return -ce[:num_tokens].reshape(batch_size, comp_width).to(torch.float32)


def _retie_embeddings_if_needed(model: torch.nn.Module) -> None:
  """Restores tok_embeddings <-> lm_head weight tying after sharding/init."""
  if (
      isinstance(model, Decoder)
      and model.enable_weight_tying
      and model.tok_embeddings is not None
      and model.lm_head is not None
  ):
    with disable_active_parametrization():
      model.tok_embeddings.weight = model.lm_head.weight


@dataclasses.dataclass(frozen=True, kw_only=True)
class TorchTitanEngineConfig:
  """Configuration for TorchTitanEngine."""

  model_name: str = "qwen3"
  flavor: str = "debugmodel"
  hf_assets_path: str = ""
  checkpoint_dir: str = ""
  save_interval_steps: int = 0
  max_to_keep: int | None = None
  seq_bucket_size: int = 0
  dtype: str = "float32"
  mixed_precision_param: str = "bfloat16"
  learning_rate: float = 1e-5
  init_lr: float = 0.0
  end_lr: float = 0.0
  weight_decay: float = 0.01
  beta1: float = 0.9
  beta2: float = 0.999
  eps: float = 1e-8
  max_grad_norm: float = 1.0
  warmup_steps: int = 10
  decay_steps: int = 1000
  max_context_length: int = 512
  device_type: str = "cpu"
  load_hf_weights: bool = True
  use_fused_ce: bool = True
  remat_config: str = "none"
  use_flash_attention: bool = False
  flash_attention_block_size: int = 1024
  enable_layer_compile: bool = False


class TorchTitanEngine:
  """TorchTitan-based training engine for autoregressive language models."""

  def __init__(
      self,
      config: TorchTitanEngineConfig,
      model: torch.nn.Module | None = None,
      device: torch.device | None = None,
      dp_mesh: DeviceMesh | None = None,
  ):
    self.config = config
    self.device = device or torch.device(config.device_type)
    self.dp_mesh = dp_mesh
    self.algo_config: algorithm_config.AlgorithmConfig | None = None
    self._loss_fn: (
        algorithm_config.PolicyLossFn | grpo_loss.TorchPolicyLoss | None
    ) = None
    self.pad_id = 0

    self._metrics = grpo_loss.StepMetricAccumulator()
    self.train_step = 0
    self.policy_version = 0
    self._tpu_pallas_abstract_mesh: jax.sharding.AbstractMesh | None = None

    self.master_dtype = _parse_torch_dtype("dtype", config.dtype)
    self.compute_dtype = _parse_torch_dtype(
        "mixed_precision_param", config.mixed_precision_param
    )

    remat_mode = (config.remat_config or "none").lower()
    if remat_mode not in ("none", "decoder"):
      raise ValueError(
          "TorchTitanEngine supports remat_config in ('none', 'decoder', ''),"
          f" got {config.remat_config!r}."
      )
    if config.use_flash_attention:
      block_size = config.flash_attention_block_size
      if (
          isinstance(block_size, bool)
          or not isinstance(block_size, int)
          or block_size <= 0
          or block_size % 128 != 0
      ):
        raise ValueError(
            "TorchTitanEngine requires flash_attention_block_size to be a"
            f" positive multiple of 128, got {block_size!r}."
        )
      if self.device.type != "tpu":
        raise ValueError(
            "Tokamax SplashAttention (use_flash_attention=True) is only"
            f" supported on TPU devices, got device.type={self.device.type!r}."
        )
    if config.enable_layer_compile and self.device.type != "tpu":
      raise ValueError(
          "Per-layer torch.compile (enable_layer_compile=True) is only"
          f" supported on TPU devices, got device.type={self.device.type!r}."
      )

    is_sharded = dp_mesh is not None and dp_mesh.size() > 1
    self._is_sharded = is_sharded

    if config.use_flash_attention:
      effective_max_context_length = round_up_to_bucket(
          config.max_context_length, config.flash_attention_block_size
      )
    else:
      effective_max_context_length = config.max_context_length
    model_name, flavor = model_registry.resolve_model_name_and_flavor(
        config.model_name, config.flavor
    )
    self.model_config = model_registry.resolve_model_config(
        model_name,
        flavor,
        attn_backend="sdpa",
        max_context_length=effective_max_context_length,
        hf_assets_path=config.hf_assets_path,
    )
    if (
        effective_max_context_length > 0
        and effective_max_context_length > self.model_config.max_context_length
    ):
      raise ValueError(
          f"Effective max_context_length ({effective_max_context_length})"
          " exceeds model_config.max_context_length"
          f" ({self.model_config.max_context_length}) for"
          f" {model_name}/{flavor}."
      )

    if model is not None:
      self.model = model
      self.model.to(self.master_dtype)
      model_cfg = getattr(model, "config", self.model_config)
      adapter_cls = getattr(type(self.model), "state_dict_adapter_cls", None)
      if adapter_cls is not None:
        self.state_dict_adapter = adapter_cls(
            model_cfg, config.hf_assets_path or None
        )
      else:
        self.state_dict_adapter = None
      self.model = self._apply_model_transforms(
          self.model, dp_mesh=dp_mesh, remat_mode=remat_mode
      )
      _retie_embeddings_if_needed(self.model)
    else:
      if is_sharded:
        with torch.device("meta"):
          built_model = self.model_config.build()
        if not isinstance(built_model, Decoder):
          raise TypeError(
              "Expected Decoder model for SimpleFSDP sharding, got"
              f" {type(built_model)}"
          )
        self.model = self._apply_model_transforms(
            built_model, dp_mesh=dp_mesh, remat_mode=remat_mode
        )
        with disable_active_parametrization():
          self.model.to_empty(device=self.device)
          # TODO(b/498659628): Wire from actor_model_config.rng_seed once
          # resolve_config supports it. Seeding DTensor RNG explicitly avoids
          # multi-chip TPU broadcast deadlocks during lazy _rng_tracker
          # creation.
          if self.device.type == "tpu" and dp_mesh is not None:
            dtensor_random.manual_seed(_DEFAULT_DTENSOR_RNG_SEED, dp_mesh)
          with torch.no_grad():
            self.model.init_states(buffer_device=self.device)
          self.model.to(self.master_dtype)
        _retie_embeddings_if_needed(self.model)
      else:
        self.model = self.model_config.build().to(
            device=self.device, dtype=self.master_dtype
        )
        self.model = self._apply_model_transforms(
            self.model, dp_mesh=dp_mesh, remat_mode=remat_mode
        )
        _retie_embeddings_if_needed(self.model)

      adapter_cls = getattr(type(self.model), "state_dict_adapter_cls", None)
      if adapter_cls is not None:
        self.state_dict_adapter = adapter_cls(
            self.model_config, config.hf_assets_path or None
        )
      else:
        self.state_dict_adapter = None

      if config.load_hf_weights and config.hf_assets_path:
        self.load_hf_weights_from_dir(config.hf_assets_path)

    # Use canonical FQN parameter names so FullAC wrapper prefixes do not leak
    # into DCP optimizer state keys.
    self.optimizer = torch.optim.AdamW(
        [
            (canonical_fqn(name), param)
            for name, param in self.model.named_parameters()
        ],
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        weight_decay=config.weight_decay,
        foreach=True,
    )
    self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        self.optimizer,
        lr_lambda=lambda step: _warmup_cosine_decay_lambda(
            step=step,
            warmup_steps=self.config.warmup_steps,
            decay_steps=self.config.decay_steps,
            init_lr=self.config.init_lr,
            peak_lr=self.config.learning_rate,
            end_lr=self.config.end_lr,
        ),
    )

  def _forward_precision_context(
      self,
  ) -> contextlib.AbstractContextManager[None]:
    """Enables autocast on single-device paths where FSDP2 is inactive."""
    if not self._is_sharded and self.compute_dtype == torch.bfloat16:
      return torch.autocast(
          device_type=self.device.type, dtype=self.compute_dtype
      )
    return contextlib.nullcontext()

  def _get_tpu_pallas_abstract_mesh(self) -> jax.sharding.AbstractMesh:
    """Builds and caches a 1-device TPU AbstractMesh for Pallas lowering."""
    if self._tpu_pallas_abstract_mesh is not None:
      return self._tpu_pallas_abstract_mesh

    import jax  # pylint: disable=g-import-not-at-top

    prop_name = torch.tpu.get_device_properties().name  # pyrefly: ignore[missing-attribute]
    if prop_name not in _TPU_DEVICE_KIND_BY_NAME:
      raise ValueError(
          f"Unsupported TPU device property name {prop_name!r}; expected one"
          f" of {sorted(_TPU_DEVICE_KIND_BY_NAME)}."
      )
    device_kind, num_cores = _TPU_DEVICE_KIND_BY_NAME[prop_name]

    abstract_device_cls = jax.sharding.AbstractDevice
    if "platform" in inspect.signature(abstract_device_cls).parameters:
      abstract_device = abstract_device_cls(device_kind, num_cores, "tpu")
    else:
      abstract_device = abstract_device_cls(device_kind, num_cores)  # pyrefly: ignore[missing-argument]

    self._tpu_pallas_abstract_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=abstract_device,
    )
    return self._tpu_pallas_abstract_mesh

  @contextlib.contextmanager
  def _tpu_pallas_mesh_ctx(self) -> Iterator[None]:
    """Sets TPU Pallas AbstractMesh and disables multithreaded autograd."""
    if self.device.type != "tpu":
      yield
      return

    import jax  # pylint: disable=g-import-not-at-top

    abstract_mesh = self._get_tpu_pallas_abstract_mesh()
    with contextlib.ExitStack() as stack:
      stack.enter_context(torch.autograd.set_multithreading_enabled(False))
      prev_mesh = jax.sharding.get_abstract_mesh()
      if not prev_mesh.empty and prev_mesh.size != abstract_mesh.size:
        stack.enter_context(
            jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((), ()))
        )
      stack.enter_context(jax.sharding.use_abstract_mesh(abstract_mesh))
      yield

  def _should_use_fused_ce(self) -> bool:
    """Returns whether completion log-probs should use TPU fused linear CE."""
    if not (
        self.config.use_fused_ce
        and self.device.type == "tpu"
        and isinstance(self.model, Decoder)
    ):
      return False
    lm_head = self.model.lm_head
    # Decoder.Config.lm_head is a TorchTitan Linear, whose forward only
    # flattens/unflattens stacked projections (num_linears > 1); for
    # num_linears == 1 with no subclass override (e.g., CastLinear), it is
    # plain F.linear.
    return (
        isinstance(lm_head, TitanLinear)
        and lm_head.bias is None
        and type(lm_head).forward is TitanLinear.forward
        and type(lm_head)._linear is TitanLinear._linear
        and lm_head.num_linears == 1
        and (not self._is_sharded or "SimpleFSDP" in type(lm_head).__name__)
    )

  def _apply_model_transforms(
      self,
      model: torch.nn.Module,
      *,
      dp_mesh: DeviceMesh | None,
      remat_mode: str,
  ) -> torch.nn.Module:
    """Applies SplashAttention, SPMD-safe, FullAC, compile, and SimpleFSDP."""
    if (
        remat_mode == "decoder" or self.config.enable_layer_compile
    ) and not isinstance(model, Decoder):
      raise TypeError(
          "TorchTitanEngine requires a Decoder model when remat_config="
          f"{self.config.remat_config!r} or"
          f" enable_layer_compile={self.config.enable_layer_compile!r}, got"
          f" {type(model).__name__}."
      )

    if self.config.use_flash_attention:
      b = self.config.flash_attention_block_size
      sa_config = SplashAttentionKernelConfig(
          use_tokamax_splash_attention_kernel=True,
          sa_use_document_aware_block_skipping=False,
          sa_block_q=b,
          sa_block_kv=b,
          sa_block_dkv=b,
          sa_block_kv_compute=b,
          sa_block_q_dkv=b,
          sa_block_kv_dkv=b,
          sa_block_kv_dkv_compute=b,
          sa_block_q_dq=b,
          sa_block_kv_dq=b,
      )
      tpu_workarounds.use_tokamax_splash_attention_patch(model, sa_config)

    if self.config.enable_layer_compile and isinstance(model, Decoder):
      tpu_workarounds.raise_dynamo_recompile_limits_for_num_layers(
          len(model.layers)
      )
      for layer in model.layers.values():
        if not any(isinstance(m, MoE) for m in layer.modules()):
          tpu_spmd_utils.apply_spmd_safe(layer)

    if remat_mode == "decoder" and isinstance(model, Decoder):
      FullAC.Config().build().apply(model)

    if self.config.enable_layer_compile and isinstance(model, Decoder):
      torch._dynamo.config.capture_scalar_outputs = True  # pylint: disable=protected-access
      torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = (  # pylint: disable=protected-access
          True  # pyrefly: ignore[bad-assignment]
      )
      for layer in model.layers.values():
        layer.compile(backend="tpu", fullgraph=True)

    if dp_mesh is not None and dp_mesh.size() > 1:
      first_param = next(model.parameters(), None)
      if (
          first_param is not None
          and not isinstance(first_param, DTensor)
          and isinstance(model, Decoder)
      ):
        mp_policy = MixedPrecisionPolicy(
            param_dtype=self.compute_dtype,
            reduce_dtype=torch.float32,
        )
        model = simple_fsdp_data_parallel(
            model,
            dp_mesh,
            mode="fully_shard",
            mp_policy=mp_policy,
        )
        if self.device.type == "tpu":
          install_tpu_replicate_computation(model)

    return model

  def load_hf_weights_from_dir(self, hf_dir: str) -> None:
    """Loads weights from HuggingFace .safetensors files in `hf_dir` into model."""
    hf_path = epath.Path(hf_dir)
    safetensors_files = sorted(hf_path.glob("*.safetensors"))
    if not safetensors_files:
      raise FileNotFoundError(
          f"No .safetensors files found in hf_dir: {hf_dir}"
      )

    hf_sd = {}
    for st_path in safetensors_files:
      if not os.path.exists(str(st_path)):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
          tmp.write(st_path.read_bytes())
          tmp.flush()
          hf_sd.update(safetensors.torch.load_file(tmp.name, device="cpu"))
      else:
        hf_sd.update(safetensors.torch.load_file(str(st_path), device="cpu"))

    if self.state_dict_adapter is None:
      raise RuntimeError(
          "Cannot load HuggingFace weights without a state_dict_adapter"
          " configured."
      )
    titan_sd = self.state_dict_adapter.from_hf(hf_sd)

    # TorchTitan modules that fuse parameters (Q/K/V into `wqkv`, the
    # feed-forward gate and up projections into `w13`) keep the unfused
    # checkpoint keys and merge them in a `load_state_dict` pre-hook. The
    # weights are copied into the parameters directly below, so run the same
    # merges here, through TorchTitan's own helper.
    merge_into_fused_parameters = getattr(
        tpu_utils, "merge_into_fused_parameters", None
    )
    if merge_into_fused_parameters is not None:
      titan_sd = merge_into_fused_parameters(self.model, titan_sd)
    else:
      # TODO(jeremiahhsu): Remove this fallback once the TorchTitan sync that
      # adds `merge_into_fused_parameters` (and the `w13` fusion) has landed.
      for mod_name, module in self.model.named_modules():
        if hasattr(module, "_merge_qkv_on_load"):
          canon_mod = canonical_fqn(mod_name)
          prefix = f"{canon_mod}." if canon_mod else ""
          module._merge_qkv_on_load(module, titan_sd, prefix)  # pylint: disable=protected-access

    if getattr(self.model, "enable_weight_tying", False):
      if (
          "tok_embeddings.weight" not in titan_sd
          and "lm_head.weight" in titan_sd
      ):
        titan_sd["tok_embeddings.weight"] = titan_sd["lm_head.weight"]
      elif (
          "lm_head.weight" not in titan_sd
          and "tok_embeddings.weight" in titan_sd
      ):
        titan_sd["lm_head.weight"] = titan_sd["tok_embeddings.weight"]

    named_params = {
        canonical_fqn(k): p for k, p in self.model.named_parameters()
    }
    missing = set(named_params.keys()) - set(titan_sd.keys())
    if missing:
      raise KeyError(
          f"Missing parameter keys from HuggingFace checkpoint: {missing}"
      )
    with torch.no_grad():
      for name, param in named_params.items():
        val = titan_sd[name].to(dtype=param.dtype)
        if isinstance(param, DTensor):
          sharded = distribute_tensor(
              val.to(device=self.device),
              param.device_mesh,
              param.placements,
              src_data_rank=None,
          )
          param.to_local().copy_(sharded.to_local())
          del sharded
        else:
          param.copy_(val.to(device=self.device))

  def configure(
      self,
      algo_config: algorithm_config.AlgorithmConfig,
      *,
      loss_fn: str | algorithm_config.PolicyLossFn | None = None,
      role: datatypes.Role = datatypes.Role.ACTOR,
      pad_id: int = 0,
  ) -> None:
    """Validates and installs the policy loss kernel and algorithm config."""
    # TODO(yangmu): Move pad_id onto RLTrainerPayload (as a static field,
    # matching LogprobsScoringPayload) so configure() only carries
    # algorithm/loss configuration.
    if not isinstance(algo_config, algorithm_config.AlgorithmConfig):
      raise TypeError(
          "TorchTitanEngine.configure requires AlgorithmConfig, got"
          f" {type(algo_config).__name__}."
      )
    if role != datatypes.Role.ACTOR:
      raise ValueError(
          f"TorchTitanEngine only supports Role.ACTOR, got {role!r}."
      )
    grpo_loss.validate_supported_algo_options(algo_config)

    effective_loss_fn = (
        algo_config.policy_loss_fn if loss_fn is None else loss_fn
    )
    resolved_loss_fn: algorithm_config.PolicyLossFn | grpo_loss.TorchPolicyLoss
    if isinstance(effective_loss_fn, str):
      plugin = grpo_loss.get_torch_policy_loss(effective_loss_fn)
      plugin.validate(algo_config)
      resolved_loss_fn = plugin
    elif callable(effective_loss_fn):
      if isinstance(effective_loss_fn, algorithm_config.PolicyLossPlugin):
        effective_loss_fn.validate(algo_config)
      _validate_custom_torch_policy_loss_fn(effective_loss_fn, algo_config)
      resolved_loss_fn = effective_loss_fn
    else:
      raise TypeError(
          "TorchTitanEngine.configure requires a registered loss name (str),"
          " PolicyLossFn callable, or None, got"
          f" {type(effective_loss_fn).__name__}."
      )

    self._loss_fn = resolved_loss_fn
    self.algo_config = algo_config
    self.pad_id = int(pad_id)

  def compile(
      self, dummy_payload: datatypes.RLTrainerPayload | None = None
  ) -> None:
    """Warmup compilation without mutating weights or optimizer state."""
    if dummy_payload is not None:
      reject_unsupported_payload(dummy_payload)
    return None

  def _bucket_lengths(
      self, prompt_len: int, completion_len: int
  ) -> tuple[int, int]:
    """Returns `(completion_pad, total_length)` for static sequence bucketing."""
    bucket_size = self.config.seq_bucket_size
    if bucket_size > 0:
      p_bucket = round_up_to_bucket(max(prompt_len, 1), bucket_size)
      c_bucket = round_up_to_bucket(completion_len, bucket_size)
      c_pad = c_bucket - completion_len
      total_length = p_bucket + c_bucket
    else:
      c_pad = 0
      total_length = max(prompt_len, 1) + completion_len
    if self.config.use_flash_attention:
      total_length = round_up_to_bucket(
          total_length, self.config.flash_attention_block_size
      )
    return c_pad, total_length

  def _compute_completion_logps(
      self,
      *,
      prompt_ids: np.ndarray,
      prompt_mask: np.ndarray,
      completion_ids: np.ndarray,
      pad_id: int,
      temperature: float,
      total_length: int | None,
      completion_mask: np.ndarray | None = None,
      compute_entropy: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compacts a batch, runs model forward, and returns `[B, R]` log-probs."""
    compact_tokens_np, positions_np, prompt_lens_np = (
        grpo_loss.compact_left_padded_batch_np(
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            completion_ids=completion_ids,
            pad_id=pad_id,
            total_length=total_length,
            completion_mask=completion_mask,
        )
    )
    batch_size = compact_tokens_np.shape[0]
    eff_total = compact_tokens_np.shape[1]
    tokens_1d = torch.from_numpy(compact_tokens_np.reshape(-1)).to(self.device)
    positions = torch.from_numpy(positions_np).to(self.device)
    prompt_lens = torch.from_numpy(prompt_lens_np).to(self.device)
    completion_ids_t = torch.from_numpy(completion_ids).to(self.device)

    if self._should_use_fused_ce():
      assert isinstance(self.model, Decoder) and self.model.lm_head is not None
      prev_skip = self.model._skip_lm_head  # pylint: disable=protected-access
      self.model._skip_lm_head = True  # pylint: disable=protected-access
      try:
        with (
            self._forward_precision_context(),
            unflatten_shim.set_unflatten_seq_len(eff_total),
        ):
          out = self.model(tokens_1d, positions=positions)
      finally:
        self.model._skip_lm_head = prev_skip  # pylint: disable=protected-access
      hidden_flat = out[0] if isinstance(out, (tuple, list)) else out
      hidden = hidden_flat.reshape(batch_size, eff_total, -1)
      comp_hidden = grpo_loss.extract_completion_logits(
          logits=hidden,
          prompt_lens=prompt_lens,
          completion_width=completion_ids.shape[1],
      )
      comp_hidden = comp_hidden.to(dtype=self.compute_dtype)
      lm_head_weight = self.model.lm_head.weight
      logps = compute_fused_linear_logps(
          comp_hidden,
          completion_ids_t,
          lm_head_weight,
          temperature=temperature,
      )
      return logps, None

    with (
        self._forward_precision_context(),
        unflatten_shim.set_unflatten_seq_len(eff_total),
    ):
      out = self.model(tokens_1d, positions=positions)
    logits_flat = out[0] if isinstance(out, (tuple, list)) else out
    logits = logits_flat.reshape(batch_size, eff_total, -1)
    extracted_logits = grpo_loss.extract_completion_logits(
        logits=logits,
        prompt_lens=prompt_lens,
        completion_width=completion_ids.shape[1],
    )
    if compute_entropy:
      return grpo_loss.compute_selective_log_softmax_and_entropy(
          logits=extracted_logits,
          target_ids=completion_ids_t,
          temperature=temperature,
      )
    logps = grpo_loss.compute_selective_log_softmax(
        logits=extracted_logits,
        target_ids=completion_ids_t,
        temperature=temperature,
    )
    return logps, None

  def fwd_bwd(
      self,
      local_payload: datatypes.RLTrainerPayload,
  ) -> None:
    """Runs forward and backward passes on local slice of RLTrainerPayload."""
    if self.algo_config is None or self._loss_fn is None:
      raise RuntimeError(
          "TorchTitanEngine.configure must be called before fwd_bwd."
      )

    reject_unsupported_payload(local_payload)

    self.model.train()

    prompt_ids = local_payload.prompt_ids
    prompt_mask = local_payload.prompt_mask
    completion_ids = local_payload.completion_ids
    # `completion_attention_mask` needs no handling: completion tokens are
    # placed by position after the prompt, so real tokens equal to `pad_id`
    # stay in context and causal attention never reaches the right padding.
    completion_mask = local_payload.completion_mask
    advantages = local_payload.advantages
    old_logps = local_payload.old_per_token_logps
    ref_logps = local_payload.ref_per_token_logps
    sampler_is_weights = local_payload.sampler_is_weights

    pad_id = self.pad_id
    c_pad, total_length = self._bucket_lengths(
        prompt_ids.shape[1], completion_ids.shape[1]
    )
    if c_pad > 0:
      completion_ids = np.pad(
          completion_ids, ((0, 0), (0, c_pad)), constant_values=pad_id
      )
      completion_mask = np.pad(
          completion_mask, ((0, 0), (0, c_pad)), constant_values=0
      )
      if advantages.ndim == 2:
        advantages = np.pad(
            advantages, ((0, 0), (0, c_pad)), constant_values=0.0
        )
      if old_logps is not None:
        old_logps = np.pad(
            old_logps, ((0, 0), (0, c_pad)), constant_values=0.0
        )
      if ref_logps is not None:
        ref_logps = np.pad(
            ref_logps, ((0, 0), (0, c_pad)), constant_values=0.0
        )
      if sampler_is_weights is not None:
        sampler_is_weights = np.pad(
            sampler_is_weights, ((0, 0), (0, c_pad)), constant_values=0.0
        )

    temperature = (
        1.0
        if self.algo_config.temperature is None
        else float(self.algo_config.temperature)
    )
    with (
        self._tpu_pallas_mesh_ctx(),
        unflatten_shim.set_unflatten_seq_len(total_length),
    ):
      per_token_logps, token_entropy = self._compute_completion_logps(
          prompt_ids=prompt_ids,
          prompt_mask=prompt_mask,
          completion_ids=completion_ids,
          pad_id=pad_id,
          temperature=temperature,
          total_length=total_length,
          completion_mask=completion_mask,
          compute_entropy=True,
      )
      completion_mask_t = torch.from_numpy(completion_mask).to(self.device)
      advantages_t = torch.from_numpy(advantages).to(self.device)
      old_logps_t = (
          torch.from_numpy(old_logps).to(self.device)
          if old_logps is not None
          else None
      )
      ref_logps_t = (
          torch.from_numpy(ref_logps).to(self.device)
          if ref_logps is not None
          else None
      )
      sampler_is_weights_t = (
          torch.from_numpy(sampler_is_weights).to(self.device)
          if sampler_is_weights is not None
          else None
      )

      loss_inputs = algorithm_config.PolicyLossInputs(
          per_token_logps=per_token_logps,
          completion_mask=completion_mask_t,
          advantages=advantages_t,
          old_per_token_logps=old_logps_t,
          ref_per_token_logps=ref_logps_t,
          sampler_is_weights=sampler_is_weights_t,
          sampler_agreement_applied=local_payload.sampler_agreement_applied,
      )
      if isinstance(self._loss_fn, grpo_loss.GRPOPolicyLoss):
        loss_out, aux_stats = self._loss_fn._compute_with_aux(  # pylint: disable=protected-access
            loss_inputs, self.algo_config
        )
      else:
        loss_out = self._loss_fn(loss_inputs, self.algo_config)
        aux_stats = None

      token_denom = (
          loss_out.token_denom
          if loss_out.token_denom is not None
          else torch.sum(completion_mask_t.to(torch.float32))
      )
      entropy_sum: torch.Tensor | None = None
      entropy_denom: torch.Tensor | None = None
      if token_entropy is not None:
        if (
            isinstance(self.algo_config, algorithm_config.GRPOConfig)
            and self.algo_config.loss_agg_mode == "token-mean"
        ):
          loss_agg_mode = "token-mean"
        else:
          loss_agg_mode = "sequence-mean-token-mean"
        entropy_mask = (completion_mask_t > 0) & torch.isfinite(token_entropy)
        entropy_sum, entropy_denom = grpo_loss.aggregate_per_token_metric(
            token_entropy,
            completion_mask_t,
            loss_agg_mode,
            active_mask=entropy_mask,
        )

      if self.device.type == "tpu":
        try:
          from torch_tpu._internal.sync import synchronize  # pylint: disable=g-import-not-at-top

          synchronize(loss_out.loss_sum, wait=False)
        except ImportError:
          pass

      loss_out.loss_sum.backward()

    self._metrics.add(
        loss_out,
        token_denom=token_denom,
        entropy_sum=entropy_sum,
        entropy_denom=entropy_denom,
        aux_stats=aux_stats,
    )

  def update(
      self,
      dp_group: dist.ProcessGroup | None = None,
  ) -> tuple[int, dict[str, float]]:
    """Applies accumulated gradients, steps optimizer, and returns step metrics."""
    if self._metrics.is_empty:
      return self.train_step, {}

    global_loss_sum, global_denom, aux_metrics = self._metrics.reduce(
        device=self.device, dp_group=dp_group
    )

    eff_denom = max(global_denom, 1.0)
    for p in self.model.parameters():
      if p.grad is not None:
        p.grad.div_(eff_denom)

    grad_norm = titan_clip_grad_norm_(
        self.model.parameters(), max_norm=self.config.max_grad_norm
    )
    current_lr = self.optimizer.param_groups[0]["lr"]
    self.optimizer.step()
    self.lr_scheduler.step()
    self.optimizer.zero_grad()

    metrics_buffer: dict[str, float] = {
        "loss": global_loss_sum / eff_denom,
        "learning_rate": current_lr,
        "grad_norm": float(
            grad_norm.item() if hasattr(grad_norm, "item") else grad_norm
        ),
    }
    metrics_buffer.update(aux_metrics)

    self._metrics.reset()

    self.train_step += 1
    return self.train_step, metrics_buffer

  def per_token_logps(
      self,
      prompt_tokens: np.ndarray,
      completion_tokens: np.ndarray,
      pad_id: int,
      temperature: float = 1.0,
      *,
      prompt_mask: np.ndarray,
      completion_mask: np.ndarray | None = None,
  ) -> np.ndarray:
    """Computes per-token log-probabilities under current weights.

    Args:
      prompt_tokens: `[B, P]` left-padded prompt token IDs.
      completion_tokens: `[B, C]` right-padded completion token IDs.
      pad_id: Pad token ID used to fill the compacted sequence.
      temperature: Sampling temperature the logits are divided by.
      prompt_mask: `[B, P]` boolean validity of `prompt_tokens`.
      completion_mask: Optional `[B, C]` boolean validity of
        `completion_tokens`; defaults to `completion_tokens != pad_id`.

    Returns:
      `[B, C]` log-probabilities of the completion tokens.
    """
    self.model.eval()
    with torch.no_grad():
      orig_c_width = completion_tokens.shape[1]
      c_ids = completion_tokens
      if completion_mask is not None:
        c_mask = np.asarray(completion_mask, dtype=np.bool_)
        if c_mask.shape != c_ids.shape:
          raise ValueError(
              f"completion_mask shape {c_mask.shape} does not match"
              f" completion_tokens shape {c_ids.shape}."
          )
      else:
        c_mask = c_ids != pad_id
      c_pad, total_length = self._bucket_lengths(
          prompt_tokens.shape[1], c_ids.shape[1]
      )
      if c_pad > 0:
        c_ids = np.pad(c_ids, ((0, 0), (0, c_pad)), constant_values=pad_id)
        c_mask = np.pad(c_mask, ((0, 0), (0, c_pad)), constant_values=False)
      with self._tpu_pallas_mesh_ctx():
        logps, _ = self._compute_completion_logps(
            prompt_ids=prompt_tokens,
            prompt_mask=prompt_mask,
            completion_ids=c_ids,
            pad_id=pad_id,
            temperature=temperature,
            total_length=total_length,
            completion_mask=c_mask,
            compute_entropy=False,
        )
      return logps.cpu().numpy()[:, :orig_c_width]

  def export_hf_state_dict(
      self,
      *,
      is_rank_zero: bool = True,
  ) -> dict[str, torch.Tensor]:
    """Exports model weights to HF schema CPU tensors in lockstep chunks."""
    state_dict = self.model.state_dict()
    unsharded_state_dict: dict[str, torch.Tensor] = {}
    sorted_keys = sorted(state_dict.keys())

    for i in range(0, len(sorted_keys), _HF_EXPORT_SYNC_CHUNK_SIZE):
      chunk_keys = sorted_keys[i : i + _HF_EXPORT_SYNC_CHUNK_SIZE]
      chunk_tensors: list[tuple[str, torch.Tensor]] = []
      for k in chunk_keys:
        v = state_dict[k]
        full_tensor = (
            v.full_tensor().detach() if isinstance(v, DTensor) else v.detach()
        )
        cast_tensor = full_tensor.to(dtype=self.compute_dtype)
        del full_tensor
        chunk_tensors.append((k, cast_tensor))

      if self.device.type != "cpu" and torch.accelerator.is_available():
        torch.accelerator.synchronize()

      if is_rank_zero:
        for k, cast_tensor in chunk_tensors:
          unsharded_state_dict[k] = cast_tensor.to(device="cpu").contiguous()
      del chunk_tensors

    if not is_rank_zero:
      return {}

    if self.state_dict_adapter is None:
      raise RuntimeError(
          "Cannot export HuggingFace weights without a state_dict_adapter"
          " configured."
      )
    hf_sd = self.state_dict_adapter.to_hf(unsharded_state_dict)
    del unsharded_state_dict

    return {
        k: v.to(dtype=self.compute_dtype, device="cpu").contiguous()
        for k, v in hf_sd.items()
    }

  def save_dcp_checkpoint(
      self,
      local_dir: str,
      process_group: dist.ProcessGroup | None = None,
  ) -> dict[str, Any]:
    """Flushes devices, initializes optim state, and saves model+optim state using DCP."""
    if self.device.type != "cpu" and torch.accelerator.is_available():
      torch.accelerator.synchronize()
    init_optim_state(self.optimizer)
    state = {
        "model": self.model.state_dict(),
        "optimizer": get_flat_optim_state_dict(self.optimizer),
    }
    dcp.save(
        state,
        storage_writer=dcp.FileSystemWriter(local_dir, sync_files=False),
        process_group=process_group,
        no_dist=(process_group is None),
    )
    return self.lr_scheduler.state_dict()

  def load_dcp_checkpoint(
      self,
      local_dir: str,
      *,
      train_step: int,
      policy_version: int,
      lr_scheduler_state: Mapping[str, Any] | None = None,
      process_group: dist.ProcessGroup | None = None,
  ) -> None:
    """Loads model+optim state from DCP checkpoint and updates counters and lr scheduler."""
    init_optim_state(self.optimizer)
    ckpt_state = {
        "model": self.model.state_dict(),
        "optimizer": get_flat_optim_state_dict(self.optimizer),
    }
    dcp.load(
        ckpt_state,
        checkpoint_id=local_dir,
        process_group=process_group,
        no_dist=(process_group is None),
    )
    self.model.load_state_dict(ckpt_state["model"])
    load_flat_optim_state_dict(self.optimizer, ckpt_state["optimizer"])
    if lr_scheduler_state is not None:
      self.lr_scheduler.load_state_dict(dict(lr_scheduler_state))
    self.train_step = train_step
    self.policy_version = policy_version
    if self.device.type != "cpu" and torch.accelerator.is_available():
      torch.accelerator.synchronize()
