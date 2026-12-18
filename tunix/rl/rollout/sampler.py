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

"""Sampler abstractions for Distributed-RL."""

from collections.abc import Mapping
import dataclasses
import math
from typing import Any, Protocol, Sequence, TypedDict, runtime_checkable
import numpy as np

from tunix.rl.common import datatypes


def _validate_stop_strings(stop: Any) -> None:
  """Validates that `stop` is a tuple of non-empty strings."""
  if not isinstance(stop, tuple):
    raise TypeError(
        "SamplingRequest.stop must be a tuple of non-empty strings or None,"
        f" got {type(stop).__name__}."
    )
  for idx, stop_str in enumerate(stop):
    if not isinstance(stop_str, str):
      raise TypeError(
          f"SamplingRequest.stop[{idx}] must be a str, got"
          f" {type(stop_str).__name__}."
      )
    if not stop_str:
      raise ValueError(
          f"SamplingRequest.stop[{idx}] must be a non-empty str."
      )


def _coerce_finite_float(value: Any, *, field_name: str) -> float:
  """Validates and coerces a non-bool real scalar to a finite Python `float`."""
  if isinstance(value, (bool, np.bool_)) or not isinstance(
      value, (int, float, np.integer, np.floating)
  ):
    raise TypeError(
        f"SamplingRequest.{field_name} must be a real number or None, got"
        f" {type(value).__name__}."
    )
  coerced = float(value)
  if not math.isfinite(coerced):
    raise ValueError(
        f"SamplingRequest.{field_name} must be finite, got {value!r}."
    )
  return coerced


@dataclasses.dataclass(kw_only=True)
class SamplingRequest(datatypes.Request):
  """Request to generate completions for a single prompt from a Sampler.

  Attributes:
    prompt: The source prompt to sample from (formatted string, token array, or
      chat dictionary).
    max_tokens: Maximum number of tokens to generate, or None for
      `RolloutConfig.max_tokens_to_generate`.
    cache_salt: Optional salt string for isolating KV prefix cache entries
      (e.g., pinned to Turn-1 policy version during partial rollout).
    routed_experts_prompt_start: Token index in prompt from which to start
      returning routing data. In multi-turn rollouts, set to the cumulative
      length of previously processed tokens to return only newly prefilled
      environment tokens and completion.
    route_key: Optional sticky routing affinity key (e.g. `traj_id` across
      multi-turn episodes), assumed unique among concurrently active episodes.
      When set on a multi-DP sampler, turns sharing `route_key` pin to the same
      DP engine rank until released via `Sampler.release_route(route_key)`.
    stop: Optional tuple of non-empty per-request stop strings. `None` inherits
      the sampler's configured stop strings and an empty tuple clears them.
      Honored only by samplers where `Sampler.supports_stop_strings` is True.
      For a non-empty `stop`, vLLM samplers force
      `include_stop_str_in_output=True`, so the matched stop string stays in
      `SamplingResponse.text` and `token_ids`. OpenAI-compatible callers must
      strip it.
    temperature: Optional per-request sampling temperature override (finite
      `>= 0.0`), intended for evaluation. Honored only by samplers where
      `Sampler.supports_sampling_overrides` is True, which apply it
      unconditionally. RL training callers must leave it `None` so that
      `RolloutConfig.temperature` stays authoritative.
    top_p: Optional per-request nucleus sampling threshold override (finite
      `0.0 < top_p <= 1.0`), intended for evaluation. Follows the same caller
      contract as `temperature`, with `RolloutConfig.top_p` as the training
      value.
    images: Optional image input(s) associated with this prompt.
    audios: Optional audio waveform input(s) associated with this prompt.
  """

  prompt: Any
  max_tokens: int | None = None
  cache_salt: str | None = None
  routed_experts_prompt_start: int = 0
  route_key: str | None = None
  stop: tuple[str, ...] | None = None
  temperature: float | None = None
  top_p: float | None = None
  images: Any = None
  audios: Any = None

  def __post_init__(self) -> None:
    if self.stop is not None:
      _validate_stop_strings(self.stop)
    if self.temperature is not None:
      temp = _coerce_finite_float(self.temperature, field_name="temperature")
      if temp < 0.0:
        raise ValueError(
            "SamplingRequest.temperature must be >= 0.0, got"
            f" {self.temperature!r}."
        )
      self.temperature = 0.0 if temp == 0.0 else temp
    if self.top_p is not None:
      top_p = _coerce_finite_float(self.top_p, field_name="top_p")
      if not 0.0 < top_p <= 1.0:
        raise ValueError(
            f"SamplingRequest.top_p must be in (0.0, 1.0], got {self.top_p!r}."
        )
      self.top_p = top_p


@dataclasses.dataclass(kw_only=True)
class SamplingResponse(datatypes.Response):
  """Serializable result of a single sampling/completion request from a Sampler.

  Attributes:
    text: Detokenized completion text string generated by the model.
    prompt_token_ids: Array of prompt token IDs as tokenized by the sampler
      backend, with backend padding removed.
    token_ids: Array of generated token IDs (unpadded, or right-padded when
      pad_output=True).
    logprobs: Array of per-token log-probabilities under the sampling policy
      (required for RL), or None if not requested.
    topk_token_ids: Optional `[len(token_ids), k]` top-k candidate token IDs.
    topk_logprobs: Optional `[len(token_ids), k]` log probs (`-inf` padded).
    logits: Array of per-token output logits when return_logits=True, else None.
    finish_reason: Reason generation terminated (e.g., "stop", "length",
      "cancelled", "error").
    error: Structured failure details when sampling failed for this prompt, else
      None (inherited from datatypes.Response).
    routed_experts: Per-token MoE expert ids for this one completion, shaped
      `[Length, Layers, Top K]` to match what the backend reports. Covers the
      prompt as well as the generated tokens. None if not requested, or if the
      model is dense.
  """

  text: str = ""
  prompt_token_ids: np.ndarray = dataclasses.field(
      default_factory=lambda: np.zeros(0, dtype=np.int32)
  )
  token_ids: np.ndarray = dataclasses.field(
      default_factory=lambda: np.zeros(0, dtype=np.int32)
  )
  logprobs: np.ndarray | None = None
  topk_token_ids: np.ndarray | None = None
  topk_logprobs: np.ndarray | None = None
  logits: np.ndarray | None = None
  finish_reason: str = "stop"
  routed_experts: np.ndarray | None = None

  def __post_init__(self):
    if (
        self.logprobs is not None
        and self.logprobs.shape != self.token_ids.shape
    ):
      raise ValueError(
          f"logprobs shape {self.logprobs.shape} != token_ids shape"
          f" {self.token_ids.shape}"
      )
    for name in ("topk_token_ids", "topk_logprobs"):
      topk = getattr(self, name)
      if topk is not None and len(topk) != len(self.token_ids):
        raise ValueError(
            f"{name} has {len(topk)} rows for {len(self.token_ids)} token_ids"
        )


# Sampler finish reasons representing aborted/errored/cancelled generation
# rather than a valid model completion (`stop` / `length` / `tool_calls`).
_FAILED_FINISH_REASONS = frozenset(
    {"abort", "aborted", "canceled", "cancelled", "error"}
)


def sampling_response_error_message(
    response: SamplingResponse,
) -> str | None:
  """Returns an error description if `response` failed or aborted, else None."""
  if response.error is not None:
    return (
        f"Sampler returned error ({response.error.error_type}):"
        f" {response.error.message}"
    )
  finish_reason = response.finish_reason.strip().lower()
  if finish_reason in _FAILED_FINISH_REASONS:
    return (
        "Sampler terminated abnormally with"
        f" finish_reason={response.finish_reason!r}"
    )
  return None


# Alias canonical DTO from datatypes module for backwards compatibility.
WeightSyncRequest = datatypes.WeightSyncRequest


class WeightSyncMetricsPayload(TypedDict):
  """Optional receiver-side latency metrics returned by `Sampler.weight_sync`.

  Keys under `weight_sync_metrics` are millisecond durations reported by rollout
  workers for the round.
  """

  weight_sync_metrics: Mapping[str, float]


@dataclasses.dataclass(kw_only=True)
class LoadInfo(datatypes.Response):
  """Load information for a Sampler."""
  num_requests_waiting: int = 0
  num_requests_running: int = 0
  kv_cache_usage_perc: float = 0.0


@runtime_checkable
class Sampler(Protocol):
  """Protocol defining standard lifecycle, sampling, and weight-sync interface for worker slices."""

  # --- Lifecycle & Topology ---
  def initialize(self) -> None:
    """Initializes backend resources before serving requests."""
    ...

  async def start(self, **kwargs) -> str | None | Any:
    """Starts the sampling server engine or local loop."""
    ...

  async def stop(self, **kwargs) -> str | None | Any:
    """Terminates sampler execution and closes local connections."""
    ...

  async def pause(self, **kwargs) -> str | None | Any:
    """Pauses inference processing on this worker slice."""
    ...

  async def resume(self, **kwargs) -> str | None | Any:
    """Resumes inference processing on this worker slice."""
    ...

  async def get_mesh(self, **kwargs) -> Any:
    """Returns the underlying device mesh topology."""
    ...

  def routed_experts_shape(self) -> tuple[int, int] | None:
    """Returns `(num_layers, top_k)` when MoE routing capture is enabled, else None."""
    ...

  # --- Declared Capabilities ---
  @property
  def supports_stop_strings(self) -> bool:
    """Whether `sample()` honors per-request `SamplingRequest.stop` strings."""
    return False

  @property
  def supports_sampling_overrides(self) -> bool:
    """Whether `sample()` honors `SamplingRequest.temperature` and `top_p`."""
    return False

  @property
  def routed_experts_excludes_last_token(self) -> bool:
    """Whether captured `routed_experts` omit the final generated token.

    When True (e.g., vLLM backends), each turn captures `P + max(0, G - 1)`
    routing rows rather than `P + G`.
    """
    return False

  # --- Inference ---
  async def sample(
      self,
      sampling_requests: SamplingRequest | Sequence[SamplingRequest],
  ) -> SamplingResponse | Sequence[SamplingResponse]:
    """Generates completions for a batch of prompt conversations concurrently."""
    ...

  def release_route(self, route_key: str) -> None:
    """Releases any sticky routing affinity associated with `route_key`.

    Default no-op for samplers without stateful multi-turn routing. Multi-DP
    samplers override this to release per-episode rank pins once an episode
    completes or aborts.

    Args:
      route_key: Sticky routing affinity key previously passed on a
        `SamplingRequest`.
    """
    del route_key

  # --- Weight Synchronization ---
  def get_target_state(self) -> Any:
    """Returns target state shape/dtype pytree for weight conversion."""
    ...

  async def get_weight_mesh_shapes(self) -> dict[str, list[int]] | None:
    """Returns rollout per-weight mesh shapes for trainer ICI alignment.

    Default returns None for samplers that do not expose rollout mesh shapes.
    """
    return None

  def get_weight_mapping_manifest(self) -> str | None:
    """Returns the serialized `HF -> sampler` manifest, or None if unset."""
    return None

  def get_target_param_order(self) -> tuple[str, ...] | None:
    """Returns bind-ordered canonical parameter keys, or None if unset."""
    return None

  async def get_weight_sync_metadata(self, **kwargs) -> Any:
    """Returns the sharding specs and layout metadata across devices for policy model weights."""
    ...

  async def bind_weight_sync(
      self,
      sync_request: WeightSyncRequest | Any = None,
      **kwargs,
  ) -> Any:
    """Binds destination-side transport resources. Idempotent per round."""
    ...

  async def pre_weight_sync(
      self, sync_request: WeightSyncRequest, **kwargs
  ) -> str | None | Any:
    """Prepares staging handshake prior to policy weight update from the specified controller."""
    ...

  async def weight_sync(
      self, sync_request: WeightSyncRequest, **kwargs
  ) -> int | WeightSyncMetricsPayload | None:
    """Updates model weights in-place from the specified controller."""
    ...

  async def post_weight_sync(
      self, sync_request: WeightSyncRequest, **kwargs
  ) -> str | None | Any:
    """Finalizes and switches active policy weights after transfer completion."""
    ...

  async def abort_weight_sync(
      self, sync_request: WeightSyncRequest, **kwargs
  ) -> str | None | Any:
    """Discards staging and restores serving the previous policy weights."""
    ...

  async def get_transfer_status(
      self, req_id: str | Any, **kwargs
  ) -> str | Any:
    """Queries the status of an ongoing weight transfer or KV-cache migration request."""
    ...

  async def migrate_kv_cache(
      self,
      source_server_id: str,
      target_server_id: str,
      token_ids: list[int],
      **kwargs,
  ) -> bool:
    """Triggers KV-cache migration from source to target slice."""
    ...

  async def get_load_info(self, **kwargs) -> LoadInfo | Any:
    """Returns the current load information for this sampler."""
    ...
