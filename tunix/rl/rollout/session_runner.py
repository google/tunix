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

"""Session runner contracts, registry, and outcome resolution for OpenAI RL."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import enum
import math
import threading
import types
from typing import Protocol, TypeAlias, TypeVar, overload, runtime_checkable

from tunix.rl.agentic.agents import agent_types
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.rl.rollout import openai_wire
from tunix.trajectory import trajectory as trajectory_lib

ScalarDiagnostic: TypeAlias = str | int | float | bool
_TermReason = openai_wire.SessionTerminalReason
_TrajStatus = agent_types.TrajectoryStatus
_ValT = TypeVar("_ValT")


def _require_type(
    value: object, expected: type[object] | tuple[type[object], ...], name: str
) -> None:
  if not isinstance(value, expected):
    exp = (
        " or ".join(t.__name__ for t in expected)
        if isinstance(expected, tuple)
        else expected.__name__
    )
    raise TypeError(f"{name} must be {exp}, got {type(value).__name__}.")


def _require_non_empty_str(value: object, name: str) -> None:
  _require_type(value, str, name)
  if not isinstance(value, str) or not value.strip():
    raise ValueError(f"{name} must be a non-empty string.")


def _require_finite_real(value: object, name: str) -> float:
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise TypeError(
        f"{name} must be a finite real (not bool), got {type(value).__name__}."
    )
  coerced = float(value)
  if not math.isfinite(coerced):
    raise ValueError(f"{name} must be finite, got {value!r}.")
  return coerced


def _require_scalar_diagnostic(value: object, name: str) -> ScalarDiagnostic:
  if not isinstance(value, (str, int, float, bool)):
    raise TypeError(
        f"{name} must be str, int, float, or bool, got {type(value).__name__}."
    )
  if isinstance(value, float) and not math.isfinite(value):
    raise ValueError(f"{name} must be finite, got {value!r}.")
  return value


def _freeze_validated_map(
    raw: Mapping[str, object],
    name: str,
    validate_value: Callable[[object, str], _ValT],
) -> Mapping[str, _ValT]:
  _require_type(raw, Mapping, name)
  validated: dict[str, _ValT] = {}
  for key, value in raw.items():
    _require_non_empty_str(key, f"{name} key")
    validated[key] = validate_value(value, f"{name}[{key!r}]")
  return types.MappingProxyType(validated)


@runtime_checkable
class RolloutEpisodeDriver(Protocol):
  """Common lifecycle and observability contract managed by `RolloutManager`."""

  @property
  def traj_id(self) -> str:
    ...

  @property
  def route_key(self) -> str:
    ...

  @property
  def is_done(self) -> bool:
    ...

  @property
  def is_paused(self) -> bool:
    ...

  @property
  def inflight_phase(self) -> otel_registry.RolloutInflightPhase:
    ...

  async def run_episode(
      self,
  ) -> agent_types.TrajectoryItem | trajectory_lib.TrajectoryError:
    ...

  def pause(self) -> None:
    ...

  def resume(self) -> None:
    ...

  def cancel(self) -> None:
    ...

  def get_accumulated_token_ids(self) -> list[int]:
    ...


class RunnerExitReason(enum.Enum):
  """Runner-observed episode exit category (never a `TrajectoryStatus`)."""

  # Harness completed normally; gradable with >= 1 committed turn.
  COMPLETED = "completed"
  # Agent harness failed; gradable only when sealed by context/step limit,
  # otherwise resolved as `RunnerHarnessError`.
  HARNESS_ERROR = "harness_error"
  # Sandbox, transport, or orchestration infrastructure failed; always
  # ungradable (`RunnerInfraError`), never silently scored 0.0.
  INFRA_ERROR = "infra_error"
  # Verifier or reward computation failed; always ungradable
  # (`RunnerVerifierError`), never silently scored 0.0.
  VERIFIER_ERROR = "verifier_error"
  # Episode wall-clock budget expired; resolves to `TrajectoryStatus.TIMEOUT`
  # when >= 1 turn committed, else `EmptySessionError`.
  TIMEOUT = "timeout"


_NON_GRADABLE_ERROR_TYPES: Mapping[RunnerExitReason, str] = (
    types.MappingProxyType({
        RunnerExitReason.INFRA_ERROR: "RunnerInfraError",
        RunnerExitReason.VERIFIER_ERROR: "RunnerVerifierError",
    })
)
_ABORTED_REASONS = frozenset(
    {_TermReason.FATAL_PROTOCOL_ERROR, _TermReason.CANCELLED}
)
_SEALED_TO_STATUS: Mapping[_TermReason, _TrajStatus] = types.MappingProxyType({
    _TermReason.MAX_CONTEXT_LIMIT_REACHED: (
        _TrajStatus.MAX_CONTEXT_LIMIT_REACHED
    ),
    _TermReason.MAX_STEPS_REACHED: _TrajStatus.MAX_STEPS_REACHED,
})
_SEALED_GRADABLE_EXITS = frozenset(
    {RunnerExitReason.COMPLETED, RunnerExitReason.HARNESS_ERROR}
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class SessionEndpoint:
  """Connection coordinates and lifecycle hooks handed to an `AgentSessionRunner`.

  Attributes:
    base_url: Non-empty OpenAI-compatible `/v1` base URL scoped to this session.
    model: Non-empty served model identifier expected in completion requests.
    api_key: Non-empty per-session bearer token (omitted from `repr`).
    session_id: Non-empty random identifier for the active session.
    get_terminal_reason: Zero-arg callback returning the current session-side
      `SessionTerminalReason` if sealed or aborted, or `None` while open
      (omitted from `repr`).
    end_generation: Idempotent zero-arg callback that seals generation, releases
      sticky DP routing, and triggers the driver's `on_generation_ended` hook
      (backed by `RolloutManager`'s worker-side inference concurrency semaphore
      when wired) ahead of slow post-generation grading (omitted from `repr`).
      Must be invoked on the rollout worker's asyncio event loop because it
      mutates non-thread-safe server state, releases routes, and triggers
      callbacks.
  """

  base_url: str
  model: str
  api_key: str = dataclasses.field(repr=False)
  session_id: str
  get_terminal_reason: Callable[[], _TermReason | None] = dataclasses.field(
      repr=False
  )
  end_generation: Callable[[], None] = dataclasses.field(repr=False)

  def __post_init__(self) -> None:
    _require_non_empty_str(self.base_url, "SessionEndpoint.base_url")
    _require_non_empty_str(self.model, "SessionEndpoint.model")
    _require_non_empty_str(self.api_key, "SessionEndpoint.api_key")
    _require_non_empty_str(self.session_id, "SessionEndpoint.session_id")
    for attr, fn in (
        ("get_terminal_reason", self.get_terminal_reason),
        ("end_generation", self.end_generation),
    ):
      if not callable(fn):
        raise TypeError(
            f"SessionEndpoint.{attr} must be callable, got {type(fn).__name__}."
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class SessionOutcome:
  """Terminal result reported by an `AgentSessionRunner` after episode exit.

  Attributes:
    exit_reason: Runner-observed `RunnerExitReason`.
    reward: Optional finite real scalar (coerced to `float`; `bool`, `NaN`, and
      `Inf` are rejected). Forbidden (must be `None`) when `exit_reason` is
      `INFRA_ERROR` or `VERIFIER_ERROR`.
    metrics: Read-only mapping of non-empty metric names to finite real floats
      (`bool`, `NaN`, and `Inf` are rejected; copied into an immutable proxy).
    diagnostics: Read-only mapping of non-empty diagnostic keys to scalar values
      (`str`, `int`, `float`, or `bool`; non-finite floats are rejected; copied
      into an immutable proxy).
  """

  exit_reason: RunnerExitReason
  reward: float | None = None
  metrics: Mapping[str, float] = dataclasses.field(default_factory=dict)
  diagnostics: Mapping[str, ScalarDiagnostic] = dataclasses.field(
      default_factory=dict
  )

  def __post_init__(self) -> None:
    _require_type(
        self.exit_reason, RunnerExitReason, "SessionOutcome.exit_reason"
    )
    if self.reward is not None:
      coerced = _require_finite_real(self.reward, "SessionOutcome.reward")
      if self.exit_reason in _NON_GRADABLE_ERROR_TYPES:
        raise ValueError(
            f"Non-gradable exit_reason {self.exit_reason.value!r} forbids a"
            " reward."
        )
      object.__setattr__(self, "reward", coerced)
    metrics = _freeze_validated_map(
        self.metrics, "SessionOutcome.metrics", _require_finite_real
    )
    diags = _freeze_validated_map(
        self.diagnostics,
        "SessionOutcome.diagnostics",
        _require_scalar_diagnostic,
    )
    object.__setattr__(self, "metrics", metrics)
    object.__setattr__(self, "diagnostics", diags)


@runtime_checkable
class AgentSessionRunner(Protocol):
  """Runs one agentic episode against a Tunix OpenAI session endpoint.

  Contract invariants:
    - Registered in `SESSION_RUNNER_REGISTRY` and instantiated by worker config.
    - Non-blocking on the rollout worker's asyncio event loop (offload blocking
      I/O, subprocesses, or container APIs to threads/async clients).
    - Cancellation-safe: the session driver enforces `episode_timeout_s` and
      worker cancellation by cancelling `run(...)`; on `asyncio.CancelledError`,
      release external sandboxes/containers within `teardown_timeout_s` and
      re-raise `asyncio.CancelledError`.
    - Call `endpoint.end_generation()` on the worker event loop as soon as model
      generation finishes and before slow post-generation grading (`pytest`,
      judge, etc.) so DP routes and inference slots are freed immediately.
    - If the agent harness exits non-zero after an HTTP 400 from the session
      server, inspect `endpoint.get_terminal_reason()`: when sealed with
      `MAX_CONTEXT_LIMIT_REACHED` or `MAX_STEPS_REACHED`, still run the verifier
      and report the resulting reward (gradable under `COMPLETED` or
      `HARNESS_ERROR`).
    - Return a validated `SessionOutcome`. Use `HARNESS_ERROR` for harness
      failures (gradable only if sealed by context/step limits, error when
      unsealed); use `INFRA_ERROR` or `VERIFIER_ERROR` for infrastructure or
      grading failures (always ungradable errors, never silently scored 0.0).
  """

  async def run(
      self,
      *,
      request: datatypes.RolloutRequest,
      endpoint: SessionEndpoint,
      episode_timeout_s: float,
      teardown_timeout_s: float,
  ) -> SessionOutcome:
    ...


SessionRunnerFactory: TypeAlias = Callable[..., AgentSessionRunner]
_FactoryT = TypeVar("_FactoryT", bound=SessionRunnerFactory)


class SessionRunnerRegistry:
  """Thread-safe registry mapping names to `AgentSessionRunner` factories."""

  def __init__(self, name: str = "SessionRunnerRegistry") -> None:
    _require_non_empty_str(name, "name")
    self.name = name
    self._lock = threading.Lock()
    self._factories: dict[str, SessionRunnerFactory] = {}

  @overload
  def register(
      self, name: str, factory: None = None, *, overwrite: bool = False
  ) -> Callable[[_FactoryT], _FactoryT]:
    ...

  @overload
  def register(
      self, name: str, factory: _FactoryT, *, overwrite: bool = False
  ) -> _FactoryT:
    ...

  def register(
      self,
      name: str,
      factory: _FactoryT | None = None,
      *,
      overwrite: bool = False,
  ) -> _FactoryT | Callable[[_FactoryT], _FactoryT]:
    """Registers a factory under `name` (decorator or direct call)."""
    _require_non_empty_str(name, "runner name")
    _require_type(overwrite, bool, "overwrite")

    def _bind(candidate: _FactoryT) -> _FactoryT:
      if not callable(candidate):
        raise TypeError(
            f"Runner factory for {name!r} must be callable, got"
            f" {type(candidate).__name__}."
        )
      with self._lock:
        if not overwrite and name in self._factories:
          raise KeyError(
              f"Session runner {name!r} is already registered in {self.name}."
          )
        self._factories[name] = candidate
      return candidate

    return _bind if factory is None else _bind(factory)

  def get(self, name: str) -> SessionRunnerFactory:
    """Returns the registered factory for `name`."""
    _require_non_empty_str(name, "runner name")
    with self._lock:
      if name in self._factories:
        return self._factories[name]
      available = sorted(self._factories)
    raise KeyError(
        f"Session runner {name!r} is not registered in {self.name}."
        f" Available runners: {available}."
    )

  def unregister(self, name: str) -> SessionRunnerFactory:
    """Removes and returns the registered factory for `name`."""
    _require_non_empty_str(name, "runner name")
    with self._lock:
      if name not in self._factories:
        raise KeyError(
            f"Session runner {name!r} is not registered in {self.name}."
        )
      return self._factories.pop(name)

  def list_names(self) -> tuple[str, ...]:
    """Returns a sorted snapshot of registered runner names."""
    with self._lock:
      return tuple(sorted(self._factories))

  def __contains__(self, name: object) -> bool:
    if not isinstance(name, str):
      return False
    with self._lock:
      return name in self._factories


SESSION_RUNNER_REGISTRY = SessionRunnerRegistry()
register_session_runner = SESSION_RUNNER_REGISTRY.register
get_session_runner = SESSION_RUNNER_REGISTRY.get
unregister_session_runner = SESSION_RUNNER_REGISTRY.unregister
list_session_runners = SESSION_RUNNER_REGISTRY.list_names


@dataclasses.dataclass(frozen=True, kw_only=True)
class GradableResolution:
  """Resolved trajectory status and scalar reward for a finished session.

  Attributes:
    status: Canonical `TrajectoryStatus` for the recorded episode.
    reward: Finite scalar reward (coerced to `float`; `bool`, `NaN`, and `Inf`
      are rejected).
  """

  status: _TrajStatus
  reward: float

  def __post_init__(self) -> None:
    _require_type(self.status, _TrajStatus, "GradableResolution.status")
    coerced = _require_finite_real(self.reward, "GradableResolution.reward")
    object.__setattr__(self, "reward", coerced)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ErrorResolution:
  """Resolved structured error mapping to a `TrajectoryError`.

  Attributes:
    error_type: Non-empty error classifier for `TrajectoryError.error_type`.
    error_message: Non-empty diagnostic message for
      `TrajectoryError.error_message`.
  """

  error_type: str
  error_message: str

  def __post_init__(self) -> None:
    _require_non_empty_str(self.error_type, "ErrorResolution.error_type")
    _require_non_empty_str(self.error_message, "ErrorResolution.error_message")


SessionResolution: TypeAlias = GradableResolution | ErrorResolution


def _validate_resolution_inputs(
    outcome: SessionOutcome,
    terminal_reason: _TermReason | None,
    committed_turns: int,
    runner_provides_reward: bool,
    fatal_error: Exception | None,
) -> int:
  """Validates `resolve_session_outcome` inputs and returns turn count."""
  _require_type(outcome, SessionOutcome, "outcome")
  if terminal_reason is not None:
    _require_type(terminal_reason, _TermReason, "terminal_reason")
  turns = openai_wire.require_int(
      committed_turns, "committed_turns", min_value=0
  )
  _require_type(runner_provides_reward, bool, "runner_provides_reward")
  if fatal_error is not None:
    _require_type(fatal_error, Exception, "fatal_error")
  return turns


def _resolve_aborted_error(
    terminal_reason: _TermReason | None,
    fatal_error: Exception | None,
) -> ErrorResolution:
  """Builds an `ErrorResolution` for an aborted or cancelled session."""
  if terminal_reason == _TermReason.CANCELLED and fatal_error is None:
    return ErrorResolution(
        error_type="SessionCancelledError",
        error_message="Session was cancelled before completion.",
    )
  if fatal_error is not None:
    err_type = type(fatal_error).__name__
    msg = str(fatal_error).strip() or f"Session aborted ({err_type})."
  else:
    err_type = "SessionFatalError"
    msg = "Session aborted due to a fatal protocol error."
  return ErrorResolution(error_type=err_type, error_message=msg)


def _resolve_gradable_outcome(
    status: _TrajStatus,
    outcome: SessionOutcome,
    *,
    runner_provides_reward: bool,
) -> SessionResolution:
  """Enforces reward requirements for a gradable `TrajectoryStatus`."""
  if not runner_provides_reward:
    return GradableResolution(status=status, reward=0.0)
  if outcome.reward is None:
    return ErrorResolution(
        error_type="MissingRewardError",
        error_message=(
            f"Missing reward (status={status.name},"
            f" exit={outcome.exit_reason.value!r})."
        ),
    )
  return GradableResolution(status=status, reward=outcome.reward)


def resolve_session_outcome(
    *,
    outcome: SessionOutcome,
    terminal_reason: _TermReason | None,
    committed_turns: int,
    runner_provides_reward: bool,
    fatal_error: Exception | None = None,
) -> SessionResolution:
  """Resolves a finished session into `GradableResolution` or `ErrorResolution`.

  Precedence (after driver-level `asyncio.CancelledError` re-raise):
  aborted/fatal -> infra/verifier error -> zero turns -> sealed context/step
  limit (`COMPLETED` or `HARNESS_ERROR`) -> unsealed `HARNESS_ERROR` ->
  `TIMEOUT` -> `SUCCEEDED`.

  Args:
    outcome: Validated `SessionOutcome` returned by the `AgentSessionRunner`.
    terminal_reason: Session-side `SessionTerminalReason`, or `None` if open.
    committed_turns: Number of assistant turns committed to the token stream.
    runner_provides_reward: Whether the runner must supply a scalar reward for
      gradable outcomes.
    fatal_error: Optional `Exception` recorded when a fatal protocol error
      aborted the session.

  Returns:
    A `GradableResolution` (`status`, `reward`) or `ErrorResolution`
    (`error_type`, `error_message`).
  """
  turns = _validate_resolution_inputs(
      outcome,
      terminal_reason,
      committed_turns,
      runner_provides_reward,
      fatal_error,
  )
  if terminal_reason in _ABORTED_REASONS or fatal_error is not None:
    return _resolve_aborted_error(terminal_reason, fatal_error)
  if outcome.exit_reason in _NON_GRADABLE_ERROR_TYPES:
    return ErrorResolution(
        error_type=_NON_GRADABLE_ERROR_TYPES[outcome.exit_reason],
        error_message=f"Session runner failed ({outcome.exit_reason.value!r}).",
    )
  if turns == 0:
    return ErrorResolution(
        error_type="EmptySessionError",
        error_message=f"Zero committed turns ({outcome.exit_reason.value!r}).",
    )
  if (
      terminal_reason is not None
      and terminal_reason in _SEALED_TO_STATUS
      and outcome.exit_reason in _SEALED_GRADABLE_EXITS
  ):
    return _resolve_gradable_outcome(
        _SEALED_TO_STATUS[terminal_reason],
        outcome,
        runner_provides_reward=runner_provides_reward,
    )
  if outcome.exit_reason == RunnerExitReason.HARNESS_ERROR:
    return ErrorResolution(
        error_type="RunnerHarnessError",
        error_message="Agent harness exited with an error before session seal.",
    )
  if outcome.exit_reason == RunnerExitReason.TIMEOUT:
    return GradableResolution(
        status=_TrajStatus.TIMEOUT,
        reward=(
            outcome.reward
            if runner_provides_reward and outcome.reward is not None
            else 0.0
        ),
    )
  return _resolve_gradable_outcome(
      _TrajStatus.SUCCEEDED,
      outcome,
      runner_provides_reward=runner_provides_reward,
  )
