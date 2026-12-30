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

"""Tunix RL extensions for ATIF trajectory types and MoE expert arrays."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence, Set
import dataclasses
import datetime
from typing import Annotated, Any, ClassVar, Final, Literal, Self, TypeGuard, TypedDict, cast

import numpy as np
import pydantic
from tunix.rl.common import packing
from tunix.trajectory import trajectory as trajectory_lib

_INT3D_DTYPE: Final[np.dtype[np.int16]] = np.dtype("<i2")
_UINT8_DTYPE: Final[np.dtype[np.uint8]] = np.dtype("uint8")
_INT3D_DTYPE_NAME: Final[Literal["int16"]] = "int16"
_UINT8_DTYPE_NAME: Final[Literal["uint8"]] = "uint8"
_INT3D_DTYPE_BY_NAME: Final[Mapping[str, np.dtype[Any]]] = {
    _INT3D_DTYPE_NAME: _INT3D_DTYPE,
    _UINT8_DTYPE_NAME: _UINT8_DTYPE,
}


class SerializedInt3DArray(TypedDict):
  """JSON-serializable base64 binary representation of MoE routed experts.

  Supported layouts:
  - 3D `int16` `(T, L, K)`: raw expert IDs (`0 <= id < E`), `-1` for unset. Raw
    unshifted expert IDs must be passed as `int16`.
  - 3D `uint8` `(T, L, K)`: `+1`-shifted expert IDs (`id + 1`), `0` for unset
    (any `uint8` array is interpreted as already `+1`-shifted).
  - 4D `uint8` `(T, L, K // 4, 5)` (or `(T, L, 1, ceil(10 * K / 8))` when
    `K % 4 != 0`): `uint10` packing `+1`-shifted 10-bit values (`id + 1`, `0`
    for unset) into little-endian bytes.

  Note: Offline readers or older binaries consuming a `TrajectoryStore` written
  with `dtype="uint8"` blobs must include this schema version (otherwise older
  readers fail with `Unsupported Int3DArray dtype 'uint8'`).
  """

  shape: list[int]
  dtype: Literal["int16", "uint8"]
  data: str


def _is_valid_uint8_routed_shape(shape: Sequence[int]) -> bool:
  """Returns True if `shape` is a valid 3D uint8 or 4D uint10-packed shape."""
  return len(shape) == 3 or (
      len(shape) == 4
      and packing.uint10_logical_k(shape[2], shape[3]) is not None
  )


def _validate_int_3d_blob_shape(
    shape: tuple[int, ...], dtype_name: str
) -> None:
  """Validates 3D int16/uint8 or 4D uint10-packed uint8 blob shapes."""
  valid_rank = (dtype_name == _INT3D_DTYPE_NAME and len(shape) == 3) or (
      dtype_name == _UINT8_DTYPE_NAME and _is_valid_uint8_routed_shape(shape)
  )
  if not valid_rank:
    raise ValueError(
        f"Invalid Int3DArray shape {list(shape)!r} for dtype {dtype_name!r};"
        " expected 3 non-negative integers (or 4D uint10 shape for uint8)."
    )


def _is_valid_contiguous_int_3d_array(value: Any) -> TypeGuard[np.ndarray]:
  """Returns True if `value` is already a C-contiguous valid Int3DArray ndarray."""
  return (
      isinstance(value, np.ndarray)
      and value.flags.c_contiguous
      and (
          (value.dtype == _INT3D_DTYPE and value.ndim == 3)
          or (
              value.dtype == _UINT8_DTYPE
              and _is_valid_uint8_routed_shape(value.shape)
          )
      )
  )


def _validate_int_3d_array(
    value: np.ndarray | list[list[list[int]]] | Mapping[str, Any] | None,
) -> np.ndarray | None:
  """Validates a 3D int16/uint8 or 4D uint10-packed uint8 array or blob."""
  if value is None:
    return None
  if _is_valid_contiguous_int_3d_array(value):
    return value
  if isinstance(value, Mapping):
    return trajectory_lib.decode_base64_array(
        value,
        type_label="Int3DArray",
        dtype_by_name=_INT3D_DTYPE_BY_NAME,
        validate_shape=_validate_int_3d_blob_shape,
    )
  if not isinstance(value, (np.ndarray, list)):
    raise ValueError(
        f"Unsupported type for Int3DArray: {type(value).__name__}."
    )
  arr = np.asarray(value)
  if isinstance(value, np.ndarray) and arr.dtype == np.uint8:
    if _is_valid_uint8_routed_shape(arr.shape):
      return np.ascontiguousarray(arr, dtype=np.uint8)
    raise ValueError(
        "Expected a 3D uint8 array or 4D uint10-packed uint8 array for"
        f" Int3DArray, got shape {arr.shape}."
    )
  if arr.ndim != 3:
    raise ValueError(
        f"Expected a 3D array for Int3DArray, got shape {arr.shape}."
    )
  if arr.size == 0:
    return np.zeros(arr.shape, dtype=np.int16)
  if not np.issubdtype(arr.dtype, np.integer) or np.issubdtype(
      arr.dtype, np.bool_
  ):
    raise ValueError(
        f"Expected an integer array for Int3DArray, got dtype {arr.dtype}."
    )
  if arr.dtype != np.int16:
    info = np.iinfo(np.int16)
    min_val, max_val = int(arr.min()), int(arr.max())
    if min_val < info.min or max_val > info.max:
      raise ValueError(
          f"Int3DArray values [{min_val}, {max_val}] exceed int16 range"
          f" [{info.min}, {info.max}]."
      )
  return np.ascontiguousarray(arr, dtype=np.int16)


def _serialize_int_3d_array(
    value: np.ndarray | list[list[list[int]]] | Mapping[str, Any] | None,
) -> SerializedInt3DArray | None:
  """Serializes a 3D int16/uint8 or 4D uint10-packed uint8 array into base64."""
  if value is None:
    return None
  if _is_valid_contiguous_int_3d_array(value):
    contig = value
  else:
    arr = _validate_int_3d_array(value)
    if arr is None:
      return None
    contig = np.ascontiguousarray(
        arr,
        dtype=_UINT8_DTYPE if arr.dtype == np.uint8 else _INT3D_DTYPE,
    )
  return cast(SerializedInt3DArray, trajectory_lib.encode_base64_array(contig))


Int3DArray = Annotated[
    np.ndarray | list[list[list[int]]] | None,
    pydantic.BeforeValidator(_validate_int_3d_array),
    pydantic.PlainSerializer(
        _serialize_int_3d_array,
        return_type=SerializedInt3DArray | None,
        when_used="always",
    ),
]


TUNIX_EXTENSIONS_KEY: Final[str] = "_tunix_extensions"


class TunixAgentStep(trajectory_lib.Step):
  """A single turn/interaction agent step with Tunix RL extensions."""

  model_config = pydantic.ConfigDict(
      arbitrary_types_allowed=True,
      extra="forbid",
      ser_json_inf_nan="strings",
  )

  EXTENSIONS_KEY: ClassVar[str] = TUNIX_EXTENSIONS_KEY

  EXCLUDABLE_ARRAY_FIELDS: ClassVar[frozenset[str]] = frozenset({
      "assistant_tokens",
      "assistant_masks",
      "logprobs",
      "prefill_routed_experts",
  })

  # Scalars that must be all set or all None with `prefill_routed_experts` (see
  # `validate_agent_source`), so they are dropped along with it.
  _PREFILL_COMPANION_FIELDS: ClassVar[frozenset[str]] = frozenset({
      "prefill_start",
      "prefill_num_context",
  })

  assistant_tokens: trajectory_lib.IntArray = pydantic.Field(
      default=None,
      description="Token IDs generated by the assistant for this step.",
  )
  assistant_masks: trajectory_lib.IntArray = pydantic.Field(
      default=None,
      description="Masks for assistant tokens.",
  )
  logprobs: trajectory_lib.FloatArray = pydantic.Field(
      default=None,
      description="Log probabilities for assistant tokens.",
  )
  policy_version: int | None = pydantic.Field(
      default=None,
      description="Policy/weight version used to generate this step.",
  )
  prefill_routed_experts: Int3DArray = pydantic.Field(
      default=None,
      description=(
          "MoE routed expert IDs returned by this step's model call, covering"
          " sequence positions [prefill_start, prefill_start + T). Stored in"
          " one of three layouts (decode with"
          " tunix.rl.common.packing.decode_routed_experts): (1) 3D int16"
          " (T, L, K)"
          " holding raw expert IDs with -1 for unset (raw IDs must be written"
          " as int16); (2) 3D uint8 (T, L, K) holding +1-shifted expert IDs"
          " (id + 1) with 0 for unset; or (3) 4D uint8 (T, L, K // 4, 5) (or"
          " (T, L, 1, ceil(10 * K / 8)) when K % 4 != 0) packing +1-shifted"
          " 10-bit values (id + 1, 0 for unset) into bytes. The last sampled"
          " token of a turn (plus any chat-parser"
          " suffix tokens appended to assistant_tokens) is only routed by the"
          " next turn's prefill, so rows are: turn 0 = prompt + this turn's"
          " routed assistant prefix; turn t > 0 = previous turn's unrouted"
          " assistant tail + previous env tokens + this turn's routed"
          " assistant prefix. Written once and never rewritten."
      ),
  )
  prefill_start: int | None = pydantic.Field(
      default=None,
      description=(
          "Position of the first `prefill_routed_experts` row in the unpadded"
          " prompt + conversation token sequence."
      ),
  )
  prefill_num_context: int | None = pydantic.Field(
      default=None,
      description=(
          "Number of leading `prefill_routed_experts` rows that cover tokens"
          " before this step's generation (turn 0: the prompt; turn t > 0:"
          " the previous assistant tail + previous env tokens)."
      ),
  )

  @pydantic.model_validator(mode="after")
  def validate_agent_source(self) -> TunixAgentStep:
    """Validate source and prefill routing invariants for TunixAgentStep."""
    if self.source != trajectory_lib.Source.AGENT:
      raise ValueError(
          "TunixAgentStep is only applicable when source is 'agent', but source"
          f" is '{self.source}'"
      )
    prefill_fields = (
        self.prefill_routed_experts,
        self.prefill_start,
        self.prefill_num_context,
    )
    if any(x is not None for x in prefill_fields) and not all(
        x is not None for x in prefill_fields
    ):
      raise ValueError(
          "prefill_routed_experts, prefill_start, and prefill_num_context must"
          " be either all None or all set"
      )
    if self.prefill_routed_experts is not None:
      assert self.prefill_start is not None
      assert self.prefill_num_context is not None
      if self.prefill_start < 0:
        raise ValueError(
            f"prefill_start must be >= 0, got {self.prefill_start}"
        )
      if not (
          0 <= self.prefill_num_context <= len(self.prefill_routed_experts)
      ):
        raise ValueError(
            "prefill_num_context must be in"
            f" [0, {len(self.prefill_routed_experts)}], got"
            f" {self.prefill_num_context}"
        )
    return self

  def without_excluded_fields(self, exclude: Set[str]) -> Self:
    """Drops `exclude` fields, clearing prefill scalars with routed experts.

    Args:
      exclude: Names of fields to drop.

    Returns:
      A shallow copy with the fields dropped, or `self` if nothing was dropped.
    """
    if "prefill_routed_experts" in exclude:
      exclude = exclude | self._PREFILL_COMPANION_FIELDS
    return super().without_excluded_fields(exclude)

  @pydantic.model_validator(mode="after")
  def validate_assistant_tokens_match_logprobs(self) -> TunixAgentStep:
    """Validate that `assistant_tokens` and `logprobs` have equal lengths."""
    if (
        self.assistant_tokens is not None
        and self.logprobs is not None
        and len(self.assistant_tokens) != len(self.logprobs)
    ):
      raise ValueError(
          f"Length of assistant_tokens ({len(self.assistant_tokens)}) must"
          f" match length of logprobs ({len(self.logprobs)})."
      )
    return self

  def to_atif_step(self, step_id_offset: int = 1) -> trajectory_lib.Step:
    """Converts this 0-indexed Tunix step to a 1-indexed base ATIF Step."""
    return super().to_atif_step(step_id_offset=step_id_offset)

  @classmethod
  def from_atif_step(
      cls, step: trajectory_lib.Step, step_id_offset: int = 1
  ) -> Self:
    """Rehydrates a 1-indexed ATIF Step into a 0-indexed TunixAgentStep."""
    return super().from_atif_step(step, step_id_offset=step_id_offset)


class TunixEnvStep(trajectory_lib.Step):
  """A single turn/interaction environment step with Tunix RL extensions."""

  model_config = pydantic.ConfigDict(
      arbitrary_types_allowed=True,
      extra="forbid",
      ser_json_inf_nan="strings",
  )

  EXTENSIONS_KEY: ClassVar[str] = TUNIX_EXTENSIONS_KEY

  # Note: `converter.to_tunix_trajectory` uses the previous step's
  # `env_tokens` length to split `prefill_num_context` when reconstructing
  # multi-turn MoE routing, so keep `env_tokens` when `prefill_routed_experts`
  # is retained and that reconstruction is needed.
  EXCLUDABLE_ARRAY_FIELDS: ClassVar[frozenset[str]] = frozenset({
      "env_tokens",
      "env_masks",
  })

  reward: float | None = pydantic.Field(
      default=None,
      description="Immediate reward signal from the environment.",
  )
  done: bool | None = pydantic.Field(
      default=None,
      description="Terminal state flag indicating if the episode ended.",
  )
  env_tokens: trajectory_lib.IntArray = pydantic.Field(
      default=None,
      description="Token IDs generated by the environment for this step.",
  )
  env_masks: trajectory_lib.IntArray = pydantic.Field(
      default=None,
      description="Masks for environment tokens.",
  )

  @pydantic.model_validator(mode="after")
  def validate_env_source(self) -> TunixEnvStep:
    """Validate that source is 'system' or 'user' for TunixEnvStep."""
    if self.source not in (
        trajectory_lib.Source.SYSTEM,
        trajectory_lib.Source.USER,
    ):
      raise ValueError(
          "TunixEnvStep is only applicable when source is 'system' or 'user',"
          f" but source is '{self.source}'"
      )
    return self

  def to_atif_step(self, step_id_offset: int = 1) -> trajectory_lib.Step:
    """Converts this 0-indexed Tunix step to a 1-indexed base ATIF Step."""
    return super().to_atif_step(step_id_offset=step_id_offset)

  @classmethod
  def from_atif_step(
      cls, step: trajectory_lib.Step, step_id_offset: int = 1
  ) -> Self:
    """Rehydrates a 1-indexed ATIF Step into a 0-indexed TunixEnvStep."""
    return super().from_atif_step(step, step_id_offset=step_id_offset)


def _upcast_atif_step(
    step: trajectory_lib.Step,
) -> TunixAgentStep | TunixEnvStep:
  """Rehydrates a 1-indexed ATIF Step into the Tunix subclass for its source.

  Args:
    step: A Tunix step (returned as-is) or a 1-indexed base ATIF step.

  Returns:
    The step as a `TunixAgentStep` or `TunixEnvStep`.

  Raises:
    ValueError: If `step.source` has no matching Tunix step subclass.
  """
  if isinstance(step, (TunixAgentStep, TunixEnvStep)):
    return step
  match step.source:
    case trajectory_lib.Source.AGENT:
      return TunixAgentStep.from_atif_step(step)
    case trajectory_lib.Source.USER | trajectory_lib.Source.SYSTEM:
      return TunixEnvStep.from_atif_step(step)
    case _:
      raise ValueError(f"Unsupported step source: {step.source}")


class TunixTrajectoryMetadata(trajectory_lib.TrajectoryMetadata):
  """Tunix-specific trajectory metadata extending base ATIF TrajectoryMetadata."""

  EXTENSIONS_KEY: ClassVar[str] = TUNIX_EXTENSIONS_KEY

  STEP_CLASSES: ClassVar[tuple[type[trajectory_lib.Step], ...]] = (
      TunixAgentStep,
      TunixEnvStep,
  )

  prompt_id: str | None = pydantic.Field(
      default=None,
      description="Identifier for the initial prompt/task.",
  )
  group_index: int = pydantic.Field(
      default=0,
      description="Sample index within group for rollouts.",
  )
  target_policy_versions: list[int] | None = pydantic.Field(
      default=None,
      description="List of policy versions for each step in the trajectory.",
  )
  gamma: float | None = pydantic.Field(
      default=None,
      description="Discount factor for Monte Carlo return calculation.",
  )
  masked_out: bool | None = pydantic.Field(
      default=None,
      description=(
          "True if the overlong filter zeroed this trajectory's training"
          " masks; None until the episode is post-processed."
      ),
  )
  hyperparams: trajectory_lib.MetadataDict = pydantic.Field(
      default=None,
      description="Hyperparameters / generation kwargs.",
  )
  env_time: trajectory_lib.MetadataDict = pydantic.Field(
      default=None,
      description="Timing information for environment operations.",
  )
  reward_time: trajectory_lib.MetadataDict = pydantic.Field(
      default=None,
      description="Timing information for reward operations.",
  )
  final_reward: float | None = pydantic.Field(
      default=None,
      description=(
          "Terminal reward computed by `env.final_reward_fn` and folded into"
          " the last step on rehydration so emitted steps are never upserted."
      ),
  )
  step_min_policy_version: int | None = pydantic.Field(
      default=None,
      description=(
          "Minimum policy version observed across persisted agent steps in"
          " this trajectory attempt, for O(1) metadata startup filtering."
      ),
  )
  step_max_policy_version: int | None = pydantic.Field(
      default=None,
      description=(
          "Maximum policy version observed across persisted agent steps in"
          " this trajectory attempt, for O(1) metadata startup filtering."
      ),
  )
  env_handle: trajectory_lib.MetadataDict = pydantic.Field(
      default=None,
      description=(
          "Opaque environment/sandbox identity recorded for recovery ladder"
          " takeover (serialized under `_tunix_extensions`)."
      ),
  )

  def get_prompt_id(self) -> str | None:
    """Returns the prompt identifier for this trajectory."""
    return self.prompt_id

  def _record_step_summary(self, step: trajectory_lib.Step) -> None:
    """Expands `step_min_policy_version`/`step_max_policy_version` from `step`."""
    if not isinstance(step, TunixAgentStep) or step.policy_version is None:
      return
    pv = step.policy_version
    self.step_min_policy_version = (
        pv
        if self.step_min_policy_version is None
        else min(self.step_min_policy_version, pv)
    )
    self.step_max_policy_version = (
        pv
        if self.step_max_policy_version is None
        else max(self.step_max_policy_version, pv)
    )

  def _recompute_step_summaries(
      self, steps: Iterable[trajectory_lib.Step]
  ) -> None:
    """Recomputes policy-version bounds from the full sequence of attempt steps."""
    self.step_min_policy_version = None
    self.step_max_policy_version = None
    for step in steps:
      self._record_step_summary(step)

  def _preserve_store_derived_fields(
      self, existing: trajectory_lib.TrajectoryMetadata
  ) -> None:
    """Preserves store-maintained policy-version bounds across metadata updates."""
    if isinstance(existing, TunixTrajectoryMetadata):
      self.step_min_policy_version = existing.step_min_policy_version
      self.step_max_policy_version = existing.step_max_policy_version

  def _reset_incomplete_outcome(
      self,
      trajectory: trajectory_lib.Trajectory[Any],
      *,
      num_input_steps: int,
      is_incomplete: bool,
  ) -> None:
    """Clears completion fields, including `final_reward`, when incomplete."""
    super()._reset_incomplete_outcome(
        trajectory,
        num_input_steps=num_input_steps,
        is_incomplete=is_incomplete,
    )
    if trajectory.is_incomplete and isinstance(trajectory, TunixTrajectory):
      trajectory.final_reward = None

  def create_trajectory(
      self,
      steps: Sequence[trajectory_lib.Step] | None = None,
      subagent_trajectories: (
          Sequence[trajectory_lib.Trajectory[Any]] | None
      ) = None,
      *,
      strict: bool = True,
      is_incomplete: bool = False,
  ) -> TunixTrajectory:
    """Creates a TunixTrajectory, rehydrating 1-indexed ATIF inputs.

    Args:
      steps: Tunix steps (kept as-is) or 1-indexed ATIF steps (rehydrated into
        the Tunix subclass for their source), or None.
      subagent_trajectories: Embedded Tunix subagent trajectories (kept as-is)
        or 1-indexed ATIF trajectories (rehydrated recursively), or None.
      strict: Whether to enforce sequential step IDs and raise on step or
        subagent rehydration errors. When False, skips corrupted items, retains
        the longest contiguous prefix from `STEP_ID_START`, and, when
        incomplete, resets `status` and `total_reward` to `None` and sets
        `Trajectory.is_incomplete`.
      is_incomplete: Whether any step was already skipped as corrupted before
        calling this method.

    Returns:
      The constructed TunixTrajectory.
    """
    return self._create_paired_trajectory(
        TunixTrajectory,
        steps,
        subagent_trajectories,
        step_rehydrator=_upcast_atif_step,
        subagent_rehydrator=TunixTrajectory.from_atif_trajectory,
        strict=strict,
        is_incomplete=is_incomplete,
    )


class TunixTrajectory(
    TunixTrajectoryMetadata,
    trajectory_lib.Trajectory[TunixAgentStep | TunixEnvStep],
):
  """Tunix-specific trajectory object containing the interaction history."""

  STEP_ID_START: ClassVar[int] = 0

  subagent_trajectories: list[TunixTrajectory] | None = pydantic.Field(
      default=None,
      description="Array of embedded subagent trajectories.",
  )

  def add_step(
      self,
      source: trajectory_lib.Source,
      message: str,
      *,
      timestamp: datetime.datetime | None = None,
      reasoning_content: str | None = None,
      tool_calls: list[trajectory_lib.ToolCall] | None = None,
      observation: trajectory_lib.Observation | None = None,
      metrics: trajectory_lib.Metrics | None = None,
      model_name: str | None = None,
      reasoning_effort: str | float | None = None,
      is_copied_context: bool | None = None,
      llm_call_count: int | None = None,
      reward: float | None = None,
      done: bool | None = None,
      assistant_tokens: list[int] | np.ndarray | None = None,
      assistant_masks: list[int] | np.ndarray | None = None,
      env_tokens: list[int] | np.ndarray | None = None,
      env_masks: list[int] | np.ndarray | None = None,
      logprobs: list[float] | np.ndarray | None = None,
      policy_version: int | None = None,
      prefill_routed_experts: list[list[list[int]]] | np.ndarray | None = None,
      prefill_start: int | None = None,
      prefill_num_context: int | None = None,
      extra: dict[str, Any] | None = None,
  ) -> TunixAgentStep | TunixEnvStep:
    """Helper to create and append a step, automatically assigning step_id."""
    step_id = len(self.steps) + self.STEP_ID_START
    ts = timestamp or datetime.datetime.now(datetime.timezone.utc)
    if source == trajectory_lib.Source.AGENT:
      new_step = TunixAgentStep(
          step_id=step_id,
          timestamp=ts,
          source=source,
          message=message,
          reasoning_content=reasoning_content,
          tool_calls=tool_calls,
          observation=observation,
          metrics=metrics,
          model_name=model_name,
          reasoning_effort=reasoning_effort,
          is_copied_context=is_copied_context,
          llm_call_count=llm_call_count,
          assistant_tokens=assistant_tokens,
          assistant_masks=assistant_masks,
          logprobs=logprobs,
          policy_version=policy_version,
          prefill_routed_experts=prefill_routed_experts,
          prefill_start=prefill_start,
          prefill_num_context=prefill_num_context,
          extra=extra,
      )
    else:
      if (
          prefill_routed_experts is not None
          or prefill_start is not None
          or prefill_num_context is not None
      ):
        raise ValueError(
            "prefill_routed_experts, prefill_start, and prefill_num_context"
            f" are only valid when source is 'agent', got '{source}'"
        )
      new_step = TunixEnvStep(
          step_id=step_id,
          timestamp=ts,
          source=source,
          message=message,
          observation=observation,
          reward=reward,
          done=done,
          env_tokens=env_tokens,
          env_masks=env_masks,
          extra=extra,
      )
    self.steps.append(new_step)
    return new_step

  def get_metadata(self) -> TunixTrajectoryMetadata:
    """Returns trajectory metadata (excluding steps and sub-trajectories)."""
    data = self.model_dump(exclude={"steps", "subagent_trajectories"})
    return TunixTrajectoryMetadata(**data)

  @classmethod
  def from_atif_trajectory(
      cls,
      atif_trajectory: trajectory_lib.Trajectory[Any],
      *,
      strict: bool = True,
  ) -> TunixTrajectory:
    """Rehydrates a 1-indexed ATIF Trajectory to a 0-indexed TunixTrajectory."""
    if isinstance(atif_trajectory, cls):
      return atif_trajectory

    return TunixTrajectoryMetadata.from_atif_metadata(
        atif_trajectory
    ).create_trajectory(
        steps=atif_trajectory.steps,
        subagent_trajectories=atif_trajectory.subagent_trajectories,
        strict=strict,
    )


@dataclasses.dataclass
class TrajectoryError:
  """Structured error payload returned over streams or futures on failure."""

  trajectory_id: str
  prompt_id: str
  error_message: str
  error_type: str = "RuntimeError"
  metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
