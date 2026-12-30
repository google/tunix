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

"""Common configuration classes for Tunix."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import math
from typing import Any, Literal, Optional, TYPE_CHECKING, Tuple, TypeAlias

import numpy as np
from tunix.common import datatypes
from tunix.generate import mappings

if TYPE_CHECKING:
  import flax  # pyrefly: ignore[missing-import]
  import jax  # pyrefly: ignore[missing-import]
  from jax import numpy as jnp  # pyrefly: ignore[missing-import]
  from jax.sharding import Mesh  # pyrefly: ignore[missing-import]
  import optax  # pyrefly: ignore[missing-import]
  from tunix.perf import metrics as perf_metrics  # pyrefly: ignore[missing-import]
  from tunix.rl.rollout import base_rollout  # pyrefly: ignore[missing-import]
  from tunix.sft import checkpoint_options  # pyrefly: ignore[missing-import]
  from tunix.sft import metrics_logger as sft_metrics_logger  # pyrefly: ignore[missing-import]
  from tunix.sft import profiler  # pyrefly: ignore[missing-import]

  MetricsLoggerOptions = sft_metrics_logger.MetricsLoggerOptions

# For rl_utils calls inside RLTrainingConfig
# For base_rollout typing inside ClusterConfig

_VALID_WEIGHT_SYNC_MODES = tuple(
    mode.value for mode in datatypes.WeightSyncMode
)
Mode = datatypes.Mode
Role = datatypes.Role


def _is_positive_integer(value: int | None, name: str):
  if value is None:
    return
  if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
    raise ValueError(f"{name} must be a positive integer. Got: {value}")
  if value <= 0:
    raise ValueError(f"{name} must be a positive integer. Got: {value}")


def _check_divisibility(small_size, big_size, small_size_name, big_size_name):
  if big_size % small_size != 0:
    raise ValueError(
        f"{big_size_name} must be a multiple of {small_size_name}."
    )


def validate_routed_experts_encode_config(
    encode_mode: str,
    num_experts: int | None,
) -> None:
  """Validates `routed_experts_encode_mode` and `routed_experts_num_experts`."""
  if encode_mode not in datatypes.ROUTED_EXPERTS_ENCODE_MODES:
    raise ValueError(
        "routed_experts_encode_mode must be one of"
        f" {datatypes.ROUTED_EXPERTS_ENCODE_MODES}. Received: {encode_mode!r}"
    )
  if num_experts is not None and (
      isinstance(num_experts, bool)
      or not isinstance(num_experts, int)
      or int(num_experts) <= 0
  ):
    raise ValueError(
        "routed_experts_num_experts must be a positive int or None."
        f" Received: {num_experts!r}"
    )


def validate_rollout_weight_sync_config(
    weight_sync_mode: str,
    weight_sync_auto_h2d: bool,
    weight_sync_use_hf_mapping: bool = False,
) -> None:
  """Validates `weight_sync_mode`, `weight_sync_auto_h2d`, and `weight_sync_use_hf_mapping`."""
  if weight_sync_mode not in _VALID_WEIGHT_SYNC_MODES:
    raise ValueError(
        f"weight_sync_mode must be one of {_VALID_WEIGHT_SYNC_MODES}, got"
        f" {weight_sync_mode!r}."
    )
  if not isinstance(weight_sync_auto_h2d, bool):
    raise TypeError(
        "weight_sync_auto_h2d must be a bool, got"
        f" {weight_sync_auto_h2d!r}."
    )
  if not isinstance(weight_sync_use_hf_mapping, bool):
    raise TypeError(
        "weight_sync_use_hf_mapping must be a bool, got"
        f" {weight_sync_use_hf_mapping!r}."
    )
  if (
      not weight_sync_auto_h2d
      and weight_sync_mode != datatypes.WeightSyncMode.RAIDEN.value
  ):
    raise ValueError(
        "weight_sync_auto_h2d=False requires weight_sync_mode="
        f"{datatypes.WeightSyncMode.RAIDEN.value!r}, got"
        f" {weight_sync_mode!r}."
    )
  if weight_sync_use_hf_mapping and weight_sync_mode not in (
      datatypes.WeightSyncMode.RAIDEN.value,
      datatypes.WeightSyncMode.NOOP.value,
  ):
    raise ValueError(
        "weight_sync_use_hf_mapping=True requires weight_sync_mode in"
        f" ({datatypes.WeightSyncMode.RAIDEN.value!r},"
        f" {datatypes.WeightSyncMode.NOOP.value!r}), got"
        f" {weight_sync_mode!r}."
    )


def resolve_seq_tokens_budget(
    per_device: int | None,
    per_tpu: int | None,
) -> int | None:
  """Validates and resolves `max_seq_tokens_per_device` and `max_seq_token_per_tpu`."""
  for field_name, val in (
      ("max_seq_tokens_per_device", per_device),
      ("max_seq_token_per_tpu", per_tpu),
  ):
    if val is not None and (
        isinstance(val, bool) or not isinstance(val, int) or val < 0
    ):
      raise ValueError(
          f"{field_name} must be a non-negative integer or None, got {val!r}."
      )
  per_device = per_device or None
  per_tpu = per_tpu or None
  if per_device is not None and per_tpu is not None and per_device != per_tpu:
    raise ValueError(
        "max_seq_tokens_per_device and max_seq_token_per_tpu must match when"
        f" both are set, got {per_device} vs {per_tpu}."
    )
  return per_device if per_device is not None else per_tpu


# Where a packed row's padding goes (`pack_pad_position` / `pad_position`).
#
# "end" writes the row's segments from position 0 and leaves the padding at the
# end of the row. "start" places the row's trailing padding rounded down to a
# multiple of `pad_align` at the start of the row, leaving fewer than
# `pad_align` padding tokens at the end.
#
# Under load-balanced context parallelism (e.g., DUAL_CHUNK_SWAP: context rank
# r holds sequence chunks r and 2 * cp - 1 - r), the last chunk of a row is
# rank 0's. With padding at the end, only rank 0 gets lighter while ranks
# 1..cp-1 still attend every real query to earlier positions. An attention
# kernel that skips tiles whose query and key segment-id ranges do not overlap
# skips the padding's key tiles for every real query once the padding comes
# first, spreading work more evenly across ranks.
PadPosition: TypeAlias = Literal["end", "start"]
PAD_POSITIONS: tuple[PadPosition, ...] = ("end", "start")
DEFAULT_PAD_POSITION: PadPosition = "end"
# Default attention block alignment (`sa_block_kv` up to 4096) used when
# deriving start-padding alignment without an explicit `sa_block_kv` override.
DEFAULT_PAD_ALIGN = 4096


def validate_positive_int(value: object, name: str) -> int:
  """Validates `value` is a positive non-bool integer and returns `int`."""
  if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
    raise ValueError(f"{name} must be a positive int, got {value!r}.")
  int_value = int(value)
  if int_value <= 0:
    raise ValueError(f"{name} must be positive, got {int_value}.")
  return int_value


def resolve_pack_pad_align(
    sa_block_kv: object,
    segment_alignment_boundary: object,
) -> int:
  """Derives start-padding alignment from `sa_block_kv` and segment alignment.

  Returns `math.lcm(base_align, segment_alignment_boundary)`, where `base_align`
  is `sa_block_kv` when set or `DEFAULT_PAD_ALIGN` (4096) when `None`.

  Args:
    sa_block_kv: MaxText Splash Attention `sa_block_kv` value, or `None` when
      unset.
    segment_alignment_boundary: Positive segment alignment boundary.

  Returns:
    The derived positive alignment multiple.

  Raises:
    ValueError: If `segment_alignment_boundary` is not a positive int, or if
      `sa_block_kv` is neither `None` nor a positive int.
  """
  sam = validate_positive_int(
      segment_alignment_boundary, "segment_alignment_boundary"
  )
  base_align = (
      DEFAULT_PAD_ALIGN
      if sa_block_kv is None
      else validate_positive_int(sa_block_kv, "sa_block_kv")
  )
  return math.lcm(base_align, sam)


def validate_pack_padding_config(
    pad_position: object,
    pad_align: object = None,
    *,
    segment_alignment_boundary: object = 1,
    max_packed_len: int | None = None,
    packing_enabled: bool = True,
) -> tuple[PadPosition, int | None]:
  """Validates and resolves packed-row padding position and alignment.

  Shared by launch-time config resolution, orchestrator batch assembly, and
  `packing.pack_chunk` so every layer enforces one contract:
  - When `packing_enabled=False`, only `pad_position="end"` with
    `pad_align=None` is accepted.
  - When `pad_position="end"`, `pad_align` must be `None` (returns `("end",
    None)`).
  - When `pad_position="start"`, `pad_align=None` resolves to
    `math.lcm(DEFAULT_PAD_ALIGN, segment_alignment_boundary)`; otherwise
    `pad_align` must be a positive multiple of `segment_alignment_boundary`,
    and smaller than `max_packed_len` when `max_packed_len` is given (returns
    `("start", resolved_align)`).

  Args:
    pad_position: Candidate pad position (`"end"` or `"start"`).
    pad_align: Candidate pad alignment (positive int) or `None`.
    segment_alignment_boundary: Positive segment alignment boundary.
    max_packed_len: Packed row length budget (`max_seq_tokens_per_device`), or
      `None` when no budget upper bound is checked.
    packing_enabled: Whether sequence packing is active. When `False` (packing
      is disabled), non-default padding settings are rejected.

  Returns:
    `(validated_pad_position, resolved_pad_align)` where `resolved_pad_align`
    is `None` for `"end"` and a positive multiple of
    `segment_alignment_boundary` for `"start"`.

  Raises:
    ValueError: If any field or cross-field packing constraint is violated.
  """
  sam = validate_positive_int(
      segment_alignment_boundary, "segment_alignment_boundary"
  )
  if pad_position == "end":
    validated_position: PadPosition = "end"
  elif pad_position == "start":
    validated_position = "start"
  else:
    raise ValueError(
        f"pack_pad_position must be one of {PAD_POSITIONS}, got"
        f" {pad_position!r}."
    )
  if validated_position == "end" and pad_align is None:
    return validated_position, None
  if not packing_enabled:
    raise ValueError(
        "Non-default packed-row padding requires sequence packing, which is"
        " disabled (does not pack): enable sequence packing or leave"
        " pack_pad_position='end'."
    )
  if validated_position == "end":
    raise ValueError(
        f"pack_pad_align={pad_align!r} only applies with"
        " pack_pad_position='start', got pack_pad_position='end'."
    )
  resolved_align = (
      math.lcm(DEFAULT_PAD_ALIGN, sam)
      if pad_align is None
      else validate_positive_int(pad_align, "pack_pad_align")
  )
  if resolved_align % sam != 0:
    raise ValueError(
        "pack_pad_align must be a positive multiple of"
        f" segment_alignment_boundary ({sam}) with pack_pad_position='start',"
        f" got {pad_align!r}."
    )
  if max_packed_len is not None and resolved_align >= max_packed_len:
    raise ValueError(
        "pack_pad_position='start' with effective pad alignment"
        f" {resolved_align} >= max_packed_len={max_packed_len} never moves a"
        " row; increase max_packed_len or use a smaller pad alignment."
    )
  return validated_position, resolved_align


def replica_seed(seed: int | None, replica_index: int) -> int | None:
  """Derives a 32-bit seed for `replica_index`, or `None` when unseeded."""
  if (
      isinstance(replica_index, bool)
      or not isinstance(replica_index, int)
      or replica_index < 0
  ):
    raise ValueError(
        f"replica_index must be a non-negative int, got {replica_index!r}."
    )
  if seed is None:
    return None
  if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
    raise ValueError(f"seed must be a non-negative int or None, got {seed!r}.")
  if replica_index == 0:
    return seed % (2**32)
  return int(
      np.random.SeedSequence(seed, spawn_key=(replica_index,)).generate_state(
          1, dtype=np.uint32
      )[0]
  )


CacheConfig = datatypes.CacheConfig


@dataclasses.dataclass(kw_only=True)
class RolloutConfig:
  """Configuration for the rollout worker.

  Fields should be mapped to a subset of vLLM sampling knobs
  https://docs.vllm.ai/en/v0.6.4/dev/sampling_params.html
  """

  # Maximum number of tokens to generate per single-turn output sequence.
  max_tokens_to_generate: int = 64

  # Optional cumulative response token budget across all turns of a rollout
  # trajectory.
  max_response_length: int | None = None

  # Float that controls the randomness of the sampling.
  # Lower values make the model more deterministic, while higher values make the
  # model more random. Zero means greedy sampling.
  temperature: float = 0.9

  # Float that controls the cumulative probability of the top tokens to
  # consider. Must be in (0, 1]. Set to 1 to consider all tokens.
  top_p: float | None = 1.0

  # Integer that controls the number of top tokens to consider. Set to -1 to
  # consider all tokens.
  top_k: int | None = None

  # Random seed to use for the generation.
  seed: int | jax.Array | None = None

  # TODO(yatlas): Beam_size is currently only wired into the Vanilla Sampler.
  # It should be wired into the vLLM sampler as well.
  # Beam width for beam search decoding.
  beam_size: int | None = None

  # Maximum length of the prompt. The prompt will be padded/truncated to this
  # length.
  max_prompt_length: int = 64

  # TODO(yatlas): Deprecate this field. Switch to
  # rollout_vanilla_kv_cache_size, and require
  # rollout_vllm_kwargs['max_model_len'] in the vLLM sampler.

  # KV cache size of the vanilla rollout engine. `VllmRollout` and
  # `InprocessVllmSampler` use it as vLLM's `max_model_len` unless
  # `rollout_vllm_kwargs` sets one.
  kv_cache_size: int = 1024

  # data type of the rollout model.
  data_type: jnp.dtype | None = None

  # EOS tokens to stop the generation. If not defined, eos_id from tokenizer
  # will be used.
  eos_tokens: list[int] | None = None

  # Weights mapping config for the rollout model. If None, derived from the
  # rollout model when supported.
  rollout_mapping_config: mappings.MappingConfig | None = None

  # Parallelism configs.
  tensor_parallel_size: int = -1
  data_parallel_size: int = -1
  expert_parallel_size: int = 1

  # Whether to return logprobs from the sampler.
  return_logprobs: bool = False

  # Number of most likely tokens whose logprobs the vLLM sampler returns per
  # generated token. Values > 1 also return the `[gen_len, k]` top-k token ids
  # and log probs used by Score Centering.
  num_logprobs: int = 1

  # Whether to return output logits from the sampler.
  return_logits: bool = False

  # Whether to capture the MoE experts each token was routed through, so the
  # trainer can replay them instead of re-running its own router. MoE models on
  # a backend that supports capture only; a no-op otherwise.
  return_routed_experts: bool = False

  # Whether to persist captured prefill MoE routed_experts into the trajectory
  # store alongside each agent step. Defaults to False to avoid multi-megabyte
  # tensor writes unless explicitly opted in.
  store_routed_experts: bool = False

  # Compact encoding mode for captured MoE routed_experts ("auto", "uint8",
  # "uint10", or "int16").
  routed_experts_encode_mode: datatypes.RoutedExpertsEncodeMode = "auto"

  # Optional total number of MoE experts per layer (`E > 0`). When set with
  # `routed_experts_encode_mode="auto"`, selects a deterministic compact tier
  # (`uint8` for E <= 255, `uint10` for 256 <= E <= 1023, `int16` for E >= 1024)
  # across all trajectories and validates that captured expert IDs are < E.
  # Leaving this None when 256 <= E <= 1023 infers the tier per-trajectory from
  # the observed max expert ID, which can flip batches between 4D uint8 and 5D
  # uint10 across steps and trigger extra XLA compilations.
  routed_experts_num_experts: int | None = None

  # Continuous batching engine configs (`rollout_engine='vanilla_v2'`).

  # Whether to run the engine on a background loop, so that prompts submitted
  # by separate callers share a continuous batch.
  rollout_vanilla_v2_server_mode: bool = False

  # Only hand queued requests to the engine once at least this many have
  # accumulated. 0 disables the threshold. Server mode only.
  rollout_vanilla_v2_server_mode_submission_threshold: int = 0

  # Hand a partial batch to the engine anyway once this many seconds have
  # elapsed since its first request arrived. 0 disables the timeout. Server
  # mode only.
  rollout_vanilla_v2_server_mode_submission_timeout_s: float = 0.0

  # Allocated HBM fraction for the rollout engine, in (0, 1].
  rollout_vanilla_v2_hbm_utilization: float = 0.2

  # The maximum number of GiB of KV cache to allocate on the host.
  rollout_vanilla_v2_host_size_gib: float = 0.0

  # The number of tokens per KV cache page.
  rollout_vanilla_v2_kv_cache_page_size: int = 16

  # Whether requests with a common prefix may share KV cache pages.
  rollout_vanilla_v2_enable_prefix_caching: bool = True

  # The maximum number of sequences in a batch.
  rollout_vanilla_v2_max_num_seqs: int = 32

  # The maximum number of tokens in a batch.
  rollout_vanilla_v2_max_num_batched_tokens: int = 2048

  # The number of prompt tokens prefilled per chunk. Must be a power of 2, at
  # most `rollout_vanilla_v2_max_num_batched_tokens`.
  rollout_vanilla_v2_chunked_prefill_length: int = 512

  # The number of model forward passes per engine step.
  rollout_vanilla_v2_num_scheduler_steps: int = 1

  # How many of the most likely tokens to return logprobs for at each position,
  # besides the sampled token, when `return_logprobs` is set. -1 returns every
  # token.
  # TODO(yatlas): Merge with `num_logprobs`, which the vLLM rollout reads with
  # different semantics.
  rollout_vanilla_v2_num_top_logprobs: int = 0

  # Whether sliding-window caches get as many device pages as global-attention
  # caches. When False, they are capped at the device pages the active windows
  # of `rollout_vanilla_v2_max_num_seqs` sequences need, and global-attention
  # caches split the remaining device budget. Their device prefix cache then
  # holds fewer pages, so fewer prefix hits reach full length.
  rollout_vanilla_v2_use_full_kv_cache_for_sliding_window: bool = True

  # Trajectory execution configs.
  episode_timeout: float = 600.0
  overlong_filter: bool = False

  # vLLM specific rollout configs.

  # Whether to run rollout in vLLM server mode or batch inference mode.
  rollout_vllm_server_mode: bool = False

  # Only drain the vLLM server-mode submission queue once at least this many
  # requests have accumulated. 0 disables the threshold.
  rollout_vllm_server_mode_submission_threshold: int = 0

  # Flush the vLLM server-mode submission queue after this many seconds have
  # elapsed since the first request of the current window arrived, even if the
  # submission threshold has not been reached. This bounds latency when fewer
  # than the threshold accumulate. 0 disables the timeout.
  rollout_vllm_server_mode_submission_timeout_s: float = 0.0

  # Model version for vLLM rollout engine.
  rollout_vllm_model_version: str = ""

  # LoRA config for vLLM rollout engine.
  rollout_vllm_lora_config: dict[str, Any] | None = None

  # TODO(yatlas): Once the HBM usage fixes land, make this non-optional and
  # consolidate on a single default here instead of per-sampler defaults.
  # Allocated HBM fraction for vLLM rollout engine. `None` falls back to each
  # sampler's default (`0.2` in colocated `VllmRollout`, `0.5` in distributed
  # RL's `InprocessVllmSampler`, and vLLM's own default in distributed RL's
  # `VllmSampler`).
  rollout_vllm_hbm_utilization: float | None = None

  # Whether to initialize vLLM model with random weights or huggingface weights.
  rollout_vllm_init_with_random_weights: bool = True

  # TPU backend type for vLLM rollout engine, "jax" or "torchax", default to "jax".
  rollout_vllm_tpu_backend_type: str = "jax"

  # Whether to enable asynchronous scheduling for vLLM rollout engine.
  rollout_vllm_async_scheduling: bool = False

  # Mode for processing logprobs from vLLM.
  rollout_vllm_logprobs_mode: str = "processed_logprobs"

  # Configs for MaxText/Custom Model support in vLLM rollout engine.
  rollout_vllm_hf_config_path: str | None = None
  rollout_vllm_additional_config: dict[str, Any] | None = None

  # Whether to enable data parallel in attention for vLLM rollout engine.
  # The "attn_dp" mesh axis is used when the degree of tensor parallelism
  # specified is more than the number of KV heads in the model. Enabling this
  # allows for non-attention tensors to be sharded across "attn_dp" and "model"
  # axes, which can help reduce memory usage for large models with few KV heads.
  rollout_vllm_enable_dp_attention: bool = False

  # Whether to delete destination buffers when synchronizing weights between
  # trainer and vLLM model. Default to True to ensure old weights are deleted
  # to free up HBM memory.
  rollout_vllm_delete_dst_buffers: bool = True

  # Maximum number of batched tokens allowed in vLLM. This allows for pending prefill requests
  # to be batched along with decode requests if enough tokens are available. Only used when
  # chunked prefill is enabled.
  rollout_vllm_max_num_batched_tokens: Optional[int] = None

  # Maximum number of concurrent sequences allowed to be processed in vLLM.
  rollout_vllm_max_num_seqs: Optional[int] = None

  # Number of flat keys to reshard at a time when synchronizing weights between
  # trainer and vLLM model. None (default) reshards the whole model in one call.
  # Set to a smaller value to reduce peak HBM pressure on large models.
  rollout_vllm_reshard_chunk_size: Optional[int] = None

  # Whether to free the vLLM KV cache before each weight sync and re-allocate
  # it afterwards. The sync holds a second copy of the sampler weights on HBM
  # while resharding; keep True unless that copy fits next to the KV pool, in
  # which case False skips the two collective RPCs and the re-allocation.
  rollout_vllm_free_kv_cache_during_weight_sync: bool = True

  # Whether to freeze in-flight trajectories in-place during weight
  # synchronization instead of draining them to completion first.
  partial_rollout: bool = False

  # Decode text / extract logprobs of each finished request in a thread pool
  # while vLLM keeps decoding the rest of the batch (offline and server mode).
  # Outputs are identical; False post-processes after generation as before.
  rollout_vllm_overlap_postprocessing: bool = True

  # Additional keyword arguments forwarded directly to the vLLM engine constructor.
  rollout_vllm_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)

  # Additional keyword arguments forwarded directly to the vLLM sampling params.
  rollout_vllm_sampling_kwargs: dict[str, Any] = dataclasses.field(
      default_factory=dict
  )

  # Distributed rollout worker & sampler orchestration configs.
  weight_sync_mode: str = "none"

  # Whether Raiden destinations pipeline H2D into live device HBM as chunks
  # arrive (`True`, default) or stage them in host DRAM for an explicit
  # deferred H2D after `pre_weight_sync` (`False`, allowing H2H transfer to
  # overlap with rollout generation). `False` is only valid with
  # `weight_sync_mode="raiden"`.
  weight_sync_auto_h2d: bool = True

  # Whether rollout emits its declarative HF-to-sampler weight-mapping manifest
  # and bind order via `get_target_metadata()` instead of raw target state.
  # Valid only with `weight_sync_mode` in ("raiden", "noop").
  weight_sync_use_hf_mapping: bool = False

  def __post_init__(self):
    _is_positive_integer(self.max_response_length, "max_response_length")
    validate_routed_experts_encode_config(
        self.routed_experts_encode_mode, self.routed_experts_num_experts
    )
    if (
        isinstance(self.episode_timeout, bool)
        or not isinstance(self.episode_timeout, (int, float))
        or not math.isfinite(self.episode_timeout)
        or self.episode_timeout <= 0
    ):
      raise ValueError(
          "episode_timeout must be a positive finite number, got"
          f" {self.episode_timeout!r}."
      )
    self.episode_timeout = float(self.episode_timeout)
    validate_rollout_weight_sync_config(
        self.weight_sync_mode,
        self.weight_sync_auto_h2d,
        self.weight_sync_use_hf_mapping,
    )
    if self.num_logprobs < 1:
      raise ValueError(f"num_logprobs must be >= 1, got {self.num_logprobs}.")
    if self.rollout_vanilla_v2_num_top_logprobs < -1:
      raise ValueError(
          "rollout_vanilla_v2_num_top_logprobs must be >= -1, got"
          f" {self.rollout_vanilla_v2_num_top_logprobs}."
      )
    if not math.isfinite(self.temperature) or self.temperature < 0:
      raise ValueError(
          f"temperature must be a finite number >= 0, got {self.temperature!r}."
      )
    if self.top_p is not None and not 0 < self.top_p <= 1:
      raise ValueError(f"top_p must be in (0, 1], got {self.top_p!r}.")
    if self.top_k is not None and self.top_k < -1:
      raise ValueError(f"top_k must be >= -1, got {self.top_k!r}.")
    _is_positive_integer(self.max_tokens_to_generate, "max_tokens_to_generate")


@dataclasses.dataclass(slots=True, kw_only=True)
class RLProfileConfig:
  """Configuration for targeted Reinforcement Learning profiling.

  This profiler captures discrete execution traces across disaggregated Trainer
  and Sampler hosts. Unlike monolithic SFT step profiling, it fences execution
  windows based on discrete function invocations per role (`generate` on
  samplers,
  `update_actor` on trainers).

  Attributes:
    start_invocation: The zero-indexed function call count at which to start
      profiling for each role. Defaults to 2.
    num_invocations: The number of function calls to profile for each role once
      start_invocation is reached. Defaults to 1.
    output_dir: Location to save raw JAX `.xplane.pb` traces.
    mldiagnostics_dir: Explicit GCS output directory for ML Diagnostics tracing.
    managed_mldiagnostics: If True, securely streams traces to the ML
      Diagnostics visual UI unified under a single MLRun, bypassing local
      output_dir dumps.
    timeout_secs: Timeout in seconds for joining background trace deactivation
      or upload threads. Defaults to 60.0.
  """

  start_invocation: int = 2
  num_invocations: int = 1
  output_dir: str = ""
  mldiagnostics_dir: str = ""
  managed_mldiagnostics: bool = False
  timeout_secs: float = 60.0

  def __post_init__(self):
    if self.start_invocation < 0:
      raise ValueError(
          f"start_invocation must be >= 0. Got: {self.start_invocation}"
      )
    if self.num_invocations <= 0:
      raise ValueError(
          f"num_invocations must be > 0. Got: {self.num_invocations}"
      )
    if math.isnan(self.timeout_secs) or self.timeout_secs <= 0:
      raise ValueError(f"timeout_secs must be > 0. Got: {self.timeout_secs}")


@dataclasses.dataclass(slots=True, kw_only=True)
class TrainingConfig:
  """Configuration for the trainer."""

  eval_every_n_steps: int
  max_steps: int | None = None
  gradient_accumulation_steps: int | None = None

  # If set, the checkpoints will be saved to this path. Checkpoints
  # contains the model params and the train data iterator state.
  checkpoint_root_directory: str | None = None
  # Checkpoint configurations. If None, the default options will be used.
  checkpointing_options: checkpoint_options.CheckpointingOptions | None = None
  # Whether the `__init__` restores from the latest checkpoint on its own.
  # True to resume from the latest checkpoint. Disabling is only supported in Peft Trainer v2.
  resume_from_checkpoint_on_init: bool = True

  # Configs for the metrics logger.
  metrics_logging_options: MetricsLoggerOptions | None = None

  # Configs for the profiler.
  profiler_options: profiler.ProfilerOptions | None = None

  # Configs for performance metrics.
  perf_metrics_options: perf_metrics.PerfMetricsOptions | None = None

  data_sharding_axis: Tuple[str, ...] = ("fsdp",)

  # Controls how many train_steps can be scheduled ahead of time.
  max_inflight_computations: int = 2

  # Prefix for metric names for logging. Not sticking it in
  # `metrics_logging_options` because the latter is optional.
  metrics_prefix: str = ""

  # Progress bar description.
  pbar_description: str | None = "Training"

  # Sequence packing configuration.
  max_seq_tokens_per_device: int | None = None
  # TODO(b/583675740): Deprecate max_seq_token_per_tpu in favor of
  # max_seq_tokens_per_device.
  # Note: because both fields are synced in `__post_init__`, callers using
  # `dataclasses.replace` to change one must also pass or clear the other.
  max_seq_token_per_tpu: int | None = None
  # Static upper bound on real segments (sequences) per packed row, used to size
  # the segment-aware loss buckets (num_segments = this + 1 for the padding
  # bucket). ``None`` defaults to ``max_seq_tokens_per_device`` -- provably safe
  # (a pack of ``budget`` tokens holds at most ``budget`` unit-length segments)
  # and needs no tuning. Set a smaller value only to shrink the loss buckets at
  # very large budgets; ``pack_sequences`` raises if a pack exceeds it.
  max_segments_per_packed_row: int | None = None

  # Guard against NaN/Inf gradients poisoning model weights and optimizer
  # state. When True, updates are skipped if the gradient norm is non-finite.
  # Note: enabling this syncs the `step_skipped` flag to host on each update.
  skip_step_on_nan: bool = False

  def __post_init__(self):
    resolved = resolve_seq_tokens_budget(
        self.max_seq_tokens_per_device,
        self.max_seq_token_per_tpu,
    )
    self.max_seq_tokens_per_device = resolved
    self.max_seq_token_per_tpu = resolved
    if not isinstance(self.skip_step_on_nan, bool):
      raise TypeError(
          f"skip_step_on_nan must be a bool, got {self.skip_step_on_nan!r}."
      )

  @property
  def sequence_packing_enabled(self) -> bool:
    """Returns True if sequence packing (`max_seq_tokens_per_device > 0`) is enabled."""
    return is_sequence_packing_enabled(self)

  def get_with_default(self, key: str, default: Any) -> Any:
    val = getattr(self, key)
    if val is None:
      return default
    return val


def is_sequence_packing_enabled(
    config: Any,
) -> bool:
  """Returns True if sequence packing (`max_seq_tokens_per_device > 0`) is enabled."""
  budget = getattr(config, "max_seq_tokens_per_device", None)
  return isinstance(budget, int) and not isinstance(budget, bool) and budget > 0


@dataclasses.dataclass(slots=True, kw_only=True)
class RLTrainingConfig(TrainingConfig):
  """RLTraining config.

  Attributes:
    actor_optimizer: Optimizer for the actor model.
    critic_optimizer: Optimizer for the critic model. If None, the critic model
      will be trained in the same optimizer as the actor model.
    mini_batch_size: The mini-batch size used for policy weight updates. One
      mini-batch corresponds to one optimizer update. `mini_batch_size` must be
      divisible by the global batch size.
    train_micro_batch_size: The micro-batch size used for gradient accumulation
      at training time. `train_micro_batch_size` must be divisible by
      `mini_batch_size`.
    rollout_micro_batch_size: The micro-batch size used for model rollouts.
    compute_logps_micro_batch_size: The micro-batch size used for computing log
      probabilities (e.g. for reference and old policy models).
    compute_logps_chunk_size: The chunk size used for computing log
      probabilities. Instead of using final logits from model, where size is [B,
      T, V], this will use the last hidden output with size [B, T, D] from model
      and compute logps in a chunked manner. Good values to pick are like 256,
      512, etc. When value is 0, it means this feature is disabled. This also
      requires model to support `skip_lm_head` in its `__call__` method and have
      a `compute_final_logits` method.
    rl_profiler_config: Configuration for targeted Reinforcement Learning
      profiling.
    num_generations: Trajectories per prompt (agentic RL); required by
      `train_trajectory_micro_batch_size`.
    train_trajectory_micro_batch_size: Optional agentic training micro-batch
      size in trajectories instead of prompt groups, so that a prompt group can
      span several micro-batches. Must divide `train_micro_batch_size *
      num_generations` (or `mini_batch_size * num_generations` if
      `train_micro_batch_size` is `None`). Not supported with sequence packing.
  """

  actor_optimizer: optax.GradientTransformation
  critic_optimizer: optax.GradientTransformation | None = None
  mini_batch_size: int | None = None
  train_micro_batch_size: int | None = None
  rollout_micro_batch_size: int | None = None
  compute_logps_micro_batch_size: int | None = None
  compute_logps_chunk_size: int = 0
  rl_profiler_config: Optional[RLProfileConfig] = None
  num_generations: int | None = None
  train_trajectory_micro_batch_size: int | None = None

  def __post_init__(self):
    """Validates the configuration after initialization."""
    # Call TrainingConfig.__post_init__(self) explicitly instead of
    # super().__post_init__(): in Python <= 3.12, @dataclass(slots=True)
    # recreates the class without updating the implicit __class__ closure cell
    # used by zero-arg super() (CPython gh-90562).
    TrainingConfig.__post_init__(self)
    if (
        self.profiler_options is not None
        and self.rl_profiler_config is not None
    ):
      raise ValueError(
          "Cannot supply both SFT profiler_options and targeted"
          " rl_profiler_config. Choose one."
      )

    for name in [
        "mini_batch_size",
        "train_micro_batch_size",
        "rollout_micro_batch_size",
        "compute_logps_micro_batch_size",
        "num_generations",
        "train_trajectory_micro_batch_size",
        "max_segments_per_packed_row",
    ]:
      _is_positive_integer(getattr(self, name, None), name)

    if self.gradient_accumulation_steps is not None:
      raise ValueError(
          "For RL training, gradient_accumulation_steps should be None. It is "
          "automatically derived from: "
          "`mini_batch_size // train_micro_batch_size`."
      )

    self._init_gradient_accumulation()

  def _init_gradient_accumulation(self) -> None:
    """Validates micro-batch sizes and derives `gradient_accumulation_steps`."""
    if (
        self.train_micro_batch_size is not None
        and not self.sequence_packing_enabled
    ):
      if self.mini_batch_size is None:
        raise ValueError(
            "For RL training, `mini_batch_size` must be set when"
            " `train_micro_batch_size` is set."
        )
      _check_divisibility(
          self.train_micro_batch_size,
          self.mini_batch_size,
          f"{self.train_micro_batch_size=}",
          f"{self.mini_batch_size=}",
      )

    if self.train_trajectory_micro_batch_size is not None:
      if self.num_generations is None or self.mini_batch_size is None:
        raise ValueError(
            "`train_trajectory_micro_batch_size` requires `num_generations`"
            " and `mini_batch_size`."
        )
      if self.sequence_packing_enabled:
        raise ValueError(
            "`train_trajectory_micro_batch_size` is not supported with"
            " sequence packing."
        )
      # Also divides `mini_batch_size * num_generations`, since a streamed
      # micro-batch divides the mini-batch (checked above).
      stream_field = (
          "train_micro_batch_size"
          if self.train_micro_batch_size is not None
          else "mini_batch_size"
      )
      stream_trajectories = (
          self.train_micro_batch_size or self.mini_batch_size
      ) * self.num_generations
      _check_divisibility(
          self.train_trajectory_micro_batch_size,
          stream_trajectories,
          f"{self.train_trajectory_micro_batch_size=}",
          f"{stream_field} * num_generations={stream_trajectories}",
      )
      self.gradient_accumulation_steps = (
          self.mini_batch_size
          * self.num_generations
          // self.train_trajectory_micro_batch_size
      )
    elif (
        self.train_micro_batch_size is not None
        and not self.sequence_packing_enabled
    ):
      assert self.mini_batch_size is not None
      self.gradient_accumulation_steps = (
          self.mini_batch_size // self.train_micro_batch_size
      )


_HOST_LOCAL_DEVICE_ORDERS = ("preserve", "auto", "ici_ring")
_PROMPT_SHARDINGS = ("stride", "length_balanced", "calibrated")


@dataclasses.dataclass(frozen=True)
class PerHostRoutingConfig:
  """Calibrated per-host prompt routing, and recording its calibration data.

  With `HostLocalRolloutConfig.prompt_sharding="calibrated"` the per-host
  learner places every prompt group on a process by its predicted rollout cost
  (`tunix.rl.per_host_routing`), using a frozen calibration that is built
  offline from recorded runs (`tunix.rl.per_host_routing_calibration`). The
  workflow: record two or more runs with `record_dir` set (with any
  `prompt_sharding`), build the calibration with
  `python -m tunix.rl.per_host_routing_calibration --observations <record_dir>
  --output <calibration.json>`, then train with `prompt_sharding="calibrated"`
  and `calibration_path=<calibration.json>`. Every process plans the same
  partition on its own, so set this config identically on all processes.

  Attributes:
    calibration_path: The calibration JSON that `prompt_sharding="calibrated"`
      routes with; that setting requires it. Every process reads it once, on
      its first batch. If it cannot be read or used, every batch gets the
      length-balanced shard, with a warning.
    seed: Seed of the calibrated planner's deterministic tie-breaks, an int
      >= 0.
    record_dir: If set, the GRPO learner appends one JSON line per prompt group
      of every train rollout of this process to
      `<record_dir>/routing_observations.p<process_index>.jsonl`, the input of
      the calibration builder. Recording only reads the rollout outputs; an
      error disables it with a warning and never stops training.
    run_id: The run id of recorded observations. None uses
      "<hostname>-<pid>-<start time>", fixed once per process; under the
      per-host learner every process records the run id of process 0.
  """

  calibration_path: str | None = None
  seed: int = 0
  record_dir: str | None = None
  run_id: str | None = None

  def __post_init__(self):
    for name in ("calibration_path", "record_dir", "run_id"):
      value = getattr(self, name)
      if value is not None and (
          not isinstance(value, str) or not value.strip()
      ):
        raise ValueError(
            f"{name} must be None or a non-empty string, got {value!r}."
        )
    if (
        isinstance(self.seed, bool)
        or not isinstance(self.seed, (int, np.integer))
        or self.seed < 0
    ):
      raise ValueError(f"seed must be an int >= 0, got {self.seed!r}.")


def _per_host_routing_config(
    routing: Mapping[Any, Any],
) -> PerHostRoutingConfig:
  """`PerHostRoutingConfig(**routing)`, for a mapping of its fields.

  Args:
    routing: `PerHostRoutingConfig` field names and values.

  Returns:
    The `PerHostRoutingConfig`.

  Raises:
    ValueError: `routing` has a key that is not a `PerHostRoutingConfig` field,
      or a value that `PerHostRoutingConfig` rejects.
  """
  fields = sorted(f.name for f in dataclasses.fields(PerHostRoutingConfig))
  unknown = sorted(set(routing) - set(fields), key=str)
  if unknown:
    raise ValueError(
        f"Unknown routing keys {unknown}; the allowed keys are {fields}."
    )
  return PerHostRoutingConfig(**routing)


@dataclasses.dataclass(frozen=True)
class HostLocalRolloutConfig:
  """Enables per-host rollout engines under multi-controller JAX.

  With multi-controller JAX (one process per host, `jax.distributed`, no
  Pathways), every process runs its own rollout engine on its own devices of
  the rollout mesh, while training and the trainer-side logprob passes keep
  running on the global meshes. Before it builds the rollout engine,
  `RLCluster` replaces the rollout mesh by a host-local one: this process's
  devices of `ClusterConfig.role_to_mesh[Role.ROLLOUT]`, so that a rollout
  mesh on a subset of each host's devices keeps that subset, shaped
  `(data_parallel_size, tensor_parallel_size * expert_parallel_size)` with the
  axes `("data", "model")`.

  Attributes:
    tensor_parallel_size: Tensor parallelism of each host-local engine. None
      uses all of this process's rollout devices: their number divided by
      `data_parallel_size * expert_parallel_size`.
    data_parallel_size: Data parallelism of each host-local engine.
    expert_parallel_size: Expert parallelism of each host-local engine.
    device_order: Order of the devices in the host-local mesh, see
      `tunix.utils.mesh.create_mesh`: "preserve" keeps the order of the rollout
      mesh, "ici_ring" orders a single-row (`data_parallel_size == 1`)
      host-scale chip face up to 2x2 along a closed one-hop ICI ring (and
      rejects multi-row meshes or larger chip faces), and "auto" picks a
      topology-aware order. With `data_parallel_size > 1` the vLLM TPU backend
      builds its own mesh and does not keep this order.
    pre_reshard_barrier: Whether all processes synchronize once before the first
      trainer -> rollout weight publish, so that a host that starts late cannot
      abort that first collective for everyone.
    prompt_sharding: How the per-host learner splits every global prompt batch
      over the processes; each process rolls out its rows on its own engine,
      and every prompt group stays on one process. "stride" (default) gives
      process p the rows `[p::jax.process_count()]`. "length_balanced" deals
      the rows by prompt length (longest first, reversing the direction every
      round), so that every process gets as many rows and nearly the same
      total prompt length, and the per-host rollouts end closer together.
      "calibrated" places the prompt groups by their predicted rollout cost
      (see `PerHostRoutingConfig`; requires `routing.calibration_path`) and
      falls back to the "length_balanced" shard for a batch it cannot plan
      with the calibration.
    routing: Settings of the "calibrated" prompt sharding, and recording of
      its calibration data (see `PerHostRoutingConfig`). A mapping of its
      fields (e.g. from a config built of nested dicts) is converted to a
      `PerHostRoutingConfig`.
  """

  tensor_parallel_size: int | None = None
  data_parallel_size: int = 1
  expert_parallel_size: int = 1
  device_order: Literal["preserve", "auto", "ici_ring"] = "auto"
  pre_reshard_barrier: bool = True
  prompt_sharding: Literal["stride", "length_balanced", "calibrated"] = "stride"
  routing: PerHostRoutingConfig = dataclasses.field(
      default_factory=PerHostRoutingConfig
  )

  def __post_init__(self):
    _is_positive_integer(self.tensor_parallel_size, "tensor_parallel_size")
    for name in ("data_parallel_size", "expert_parallel_size"):
      value = getattr(self, name)
      if value is None:
        raise ValueError(f"{name} must be a positive integer. Got: None")
      _is_positive_integer(value, name)
    if self.device_order not in _HOST_LOCAL_DEVICE_ORDERS:
      raise ValueError(
          f"device_order must be one of {_HOST_LOCAL_DEVICE_ORDERS}, got"
          f" {self.device_order!r}."
      )
    if self.device_order == "ici_ring" and self.data_parallel_size > 1:
      raise ValueError(
          "device_order='ici_ring' requires data_parallel_size == 1, got"
          f" data_parallel_size={self.data_parallel_size}."
      )
    if not isinstance(self.pre_reshard_barrier, bool):
      raise ValueError(
          "pre_reshard_barrier must be a bool, got"
          f" {self.pre_reshard_barrier!r}."
      )
    if self.prompt_sharding not in _PROMPT_SHARDINGS:
      raise ValueError(
          f"prompt_sharding must be one of {_PROMPT_SHARDINGS}, got"
          f" {self.prompt_sharding!r}."
      )
    if isinstance(self.routing, Mapping):
      # E.g. MaxText's train_rl passes host_local_rollout as nested dicts.
      object.__setattr__(
          self, "routing", _per_host_routing_config(self.routing)
      )
    if not isinstance(self.routing, PerHostRoutingConfig):
      raise ValueError(
          "routing must be a PerHostRoutingConfig or a mapping of its fields,"
          f" got {type(self.routing).__name__}."
      )
    if (
        self.prompt_sharding == "calibrated"
        and self.routing.calibration_path is None
    ):
      raise ValueError(
          'prompt_sharding="calibrated" requires routing.calibration_path.'
      )


@dataclasses.dataclass(kw_only=True, frozen=True)
class ClusterConfig:
  """Cluster config.

  Attributes:
    role_to_mesh: Mapping from model role to mesh. Key config for colocated vs
      disaggregated setup.
    role_to_logical_axis_rule: Mapping from model role to logical axis rule.
      This is used when models are sharded with logical axis and expects a
      logical to physical axis mapping at runtime.
    rollout_engine: Rollout engine to use. E.g. "vanilla", "vanilla_v2", "vllm".
      Alternatively, if a subclass of `BaseRollout` is provided, it will be used
      as the rollout engine.
    offload_to_cpu: Whether to offload models to CPU at each step..
    gc_collect_after_weight_sync: Whether to run `gc.collect()` after each
      weight sync. A weight sync creates another copy of the weights on HBM, and
      that copy is only freed once Python's garbage collector releases it; if
      the collector does not run, the copies accumulate and the run can OOM over
      time. Collecting right after the sync frees the copy promptly. A full
      collection costs about one second per step on a colocated setup, so it can
      be disabled for performance, provided the memory headroom is there.
    training_config: RL training config.
    rollout_config: Rollout config. It may be different for different modes,
      e.g. TRAIN vs EVAL.
    rollout_vllm_model_version: Model version for vllm rollout engine.
    rollout_vllm_lora_config: LoRA config for vllm rollout engine.
    rollout_vllm_hbm_utilization: The percentage of TPU/GPU HBM allocated the
      vllm rollout engine.
    rollout_vllm_init_with_random_weights: Init the vllm TPU backend model with
      random weights instead of loading from the given path.
    rollout_vllm_tpu_backend_type: The TPU Jax backend type for vllm rollout
      engine, E.g. "jax", "torchax" or "pytorch_xla".
    host_local_rollout: If set, every process of a multi-controller JAX job runs
      its own rollout engine on its own devices of the rollout mesh (see
      `HostLocalRolloutConfig`). Not supported with Pathways (`RLCluster`
      raises). None (default) keeps a single rollout engine over the whole
      rollout mesh.
  """

  role_to_mesh: dict[Role, Mesh]
  role_to_logical_axis_rule: dict[Role, flax.typing.LogicalRules] | None = None
  rollout_engine: str | type["base_rollout.BaseRollout"] = "vanilla"
  offload_to_cpu: bool = False
  gc_collect_after_weight_sync: bool = True

  training_config: RLTrainingConfig
  rollout_config: dict[Mode, RolloutConfig] | RolloutConfig
  host_local_rollout: HostLocalRolloutConfig | None = None

  def __post_init__(self):
    if self.host_local_rollout is None:
      return
    if not isinstance(self.host_local_rollout, HostLocalRolloutConfig):
      raise ValueError(
          "host_local_rollout must be a HostLocalRolloutConfig or None, got"
          f" {type(self.host_local_rollout).__name__}."
      )
