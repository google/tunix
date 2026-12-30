# Copyright 2025 Google LLC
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

"""Base classes for reinforcement learning environments.

This module defines:

* `BaseEnv`: the minimal abstract base class that provides a standard
  interface for environments used in reinforcement learning tasks.

* `BaseTaskEnv`: a higher-level template environment that implements
  common episode management logic for task-based environments, including
  `max_steps` and step counting. Most single-turn and multi-turn task
  environments should subclass this instead of `BaseEnv` directly.
"""

import abc
import asyncio
from collections.abc import Sequence
import dataclasses
import enum
from typing import Any, Callable, Dict


abstractmethod = abc.abstractmethod


class RecoveryOutcome(enum.StrEnum):
  """Outcome returned by `BaseTaskEnv.recover()`."""

  RECOVERED = "recovered"
  CLEAN_RESET = "clean_reset"
  SUPERSEDED = "superseded"


@dataclasses.dataclass(frozen=True, kw_only=True)
class RecoverResult:
  """Result of attempting to recover environment state for a resumed rollout.

  Attributes:
    outcome: Whether recovery succeeded (`RECOVERED`), fell back to a fresh
      episode (`CLEAN_RESET`), or observed a higher attempt lease
      (`SUPERSEDED`).
    keep_steps: Number of leading steps (`len(prefix)`) retained on recovery
      (`0` when `outcome != RecoveryOutcome.RECOVERED`).
    env_handle: Opaque sandbox identity to persist in `metadata.env_handle`
      (serialized under `_tunix_extensions`), or `None` for stateless
      environments.
    rung: Name of the recovery ladder rung that succeeded (for telemetry and
      diagnostics). Defaults to `outcome.value` when omitted or empty.
    initial_observation: Optional initial observation already produced by
      `recover()` on `CLEAN_RESET` (when `None`, callers invoke `env.reset()`).
    initial_info: Optional info dict paired with `initial_observation`.
  """

  outcome: RecoveryOutcome
  keep_steps: int = 0
  env_handle: Dict[str, Any] | None = None
  rung: str = ""
  initial_observation: Any = None
  initial_info: Dict[str, Any] | None = None

  def __post_init__(self) -> None:
    if not self.rung:
      object.__setattr__(self, "rung", self.outcome.value)
    if (
        isinstance(self.keep_steps, bool)
        or not isinstance(self.keep_steps, int)
        or self.keep_steps < 0
    ):
      raise ValueError(
          f"keep_steps must be an int >= 0, got {self.keep_steps!r}."
      )
    if self.outcome != RecoveryOutcome.RECOVERED and self.keep_steps != 0:
      raise ValueError(
          f"keep_steps must be 0 when outcome={self.outcome.value!r}, got"
          f" {self.keep_steps}."
      )


@dataclasses.dataclass
class EnvStepResult:
  """Container for the result of a single environment step.

  This is used internally by `BaseTaskEnv`'s `_step_impl` template method,
  so that concrete environments only need to implement their own per-step
  logic, without worrying about step counters or max_steps truncation.

  Attributes:
    observation: The resulting observation after this step.
    reward: Numerical reward signal for this step.
    done: Whether the episode has terminated at this step.
    info: Additional metadata, debug info, or metrics.
  """

  observation: Any
  reward: float
  done: bool
  info: Dict[str, Any]


class BaseEnv(abc.ABC):
  """Abstract base class for reinforcement learning environments.

  This class defines the minimal standard interface for environments used in
  both single-turn and multi-turn RL tasks. All environments must implement
  the `reset` and `step` methods, and may optionally override `step_async`,
  `close`, and `from_dict`.

  Higher-level templates such as `BaseTaskEnv` can build on top of this
  to provide shared logic for common patterns (task + reward_fn + max_steps).
  """

  def __init__(self):
    """Initialize the base environment.

    Sets up the environment index as None, which can be assigned later
    for coordination in multi-environment batched rollout scenarios.
    """
    # Environment index for batched rollout coordination and identification.
    self._idx = None

  @property
  def idx(self) -> Any:
    """Get the environment's assigned index.

    The index is used to identify this environment instance within a batch
    of environments during parallel rollouts or distributed training.

    Returns:
      Any: The environment's index, can be int, string, or any identifier type.
    """
    return self._idx

  @idx.setter
  def idx(self, value: Any):
    """Set the environment's index.

    This setter allows external systems (like rollout managers) to assign
    an identifier to this environment instance for tracking and coordination.

    Args:
      value (Any): The index value to assign to this environment.
    """
    self._idx = value

  @abstractmethod
  def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reset the environment to its initial state for a new episode.

    This method should restore the environment to a clean starting condition,
    clear any episode-specific state, and return the initial observation that
    the agent will use to begin interaction.

    Returns:
      tuple[dict[str, Any], dict[str, Any]]: A tuple containing:
        - initial_observation (dict): The starting state/observation for
          the agent.
        - info_dict (dict): Additional metadata about the reset (debug info,
          metrics, etc.).
    """
    raise NotImplementedError

  @abstractmethod
  def step(self, action: Any) -> tuple[Any, float, bool, Dict[str, Any]]:
    """Execute one interaction step in the environment.

    Takes an action from the agent (typically a model response or tool call),
    processes it within the environment's dynamics, and returns the resulting
    state transition information following the standard RL interface.

    Args:
      action (Any): The agent's action to execute. Can be a string response,
        structured tool call, or any action format specific to the environment.

    Returns:
      tuple[Any, float, bool, dict]: A tuple containing:
        - next_observation (Any): The resulting state/observation after the
          action.
        - reward (float): Numerical reward signal for the action taken.
        - done (bool): Whether the episode has terminated (success, failure,
          or limit reached).
        - info (dict): Additional step information (metrics, debug data,
          intermediate results).
    """
    raise NotImplementedError

  async def step_async(
      self, action: Any
  ) -> tuple[Any, float, bool, Dict[str, Any]]:
    """Asynchronous version of the step method.

    Provides non-blocking execution of environment steps by wrapping the
    synchronous step() method in an executor. This is useful for environments
    that perform I/O operations or when running multiple environments
    concurrently.

    Args:
      action (Any): The agent's action to execute, same format as step().

    Returns:
      tuple[Any, float, bool, dict]: Same return format as step() method.
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, self.step, action)

  def close(self):
    """Clean up environment resources.

    Override this method in subclasses to perform any necessary cleanup
    such as closing files, network connections, releasing memory, or
    shutting down external processes. The base implementation does nothing.
    """
    # Default implementation: nothing to clean up.
    return

  @classmethod
  def from_dict(cls, env_args: Dict[str, Any]) -> "BaseEnv":
    """Create an environment instance from a configuration dictionary.

    This factory method enables environment creation from configuration files
    (YAML, JSON) and supports dynamic instantiation in distributed or
    parallelized training scenarios where environments need to be created
    from serialized parameters.

    The default implementation assumes that the environment's constructor
    accepts the configuration keys as keyword arguments:

      env = MyEnv.from_dict({"foo": 1, "bar": 2})
      # is equivalent to:
      env = MyEnv(foo=1, bar=2)

    Subclasses that need custom behavior (e.g., splitting task vs env
    arguments) should override this method.

    Args:
      env_args (dict): Dictionary containing all necessary parameters for
        environment initialization. The structure and required keys are specific
        to each environment subclass.

    Returns:
      BaseEnv: A new instance of the environment subclass, fully initialized
        with the provided parameters.
    """
    return cls(**env_args)


class BaseTaskEnv(BaseEnv):
  """Template base class for task-based RL environments.

  This class extends `BaseEnv` with common episode management logic for
  task-based environments, including:

  * A `task` dictionary holding problem specification and metadata.
  * An optional `reward_fn` that can be used by subclasses.
  * An optional zero-argument `final_reward_fn` invoked once at episode end by
    `TrajectoryCollectEngine` and added to the terminal step's reward.
  * `max_steps` and `step_count` to control and track episode length.

  Subclasses should implement `_initial_observation()` and `_step_impl()`
  instead of overriding `reset()` and `step()` directly. This provides a
  structured pattern for implementing both single-turn and multi-turn
  environments.

  Typical usage:

    class MyEnv(BaseTaskEnv):
      def _initial_observation(self):
        ...

      def _step_impl(self, action):
        # compute observation, reward, done, info
        return EnvStepResult(...)

  The outer `step()` implementation in `BaseTaskEnv` will handle step
  counting and max_steps truncation.
  """

  task: Dict[str, Any]
  # TODO(tsbao): Consider pushing `reward_fn` down to subclasses that evaluate
  # action text in `_step_impl` (such as `TaskEnvironment` and
  # `ToolEnvironment`), since `BaseTaskEnv` and `TrajectoryCollectEngine` only
  # consume `final_reward_fn`.
  reward_fn: Callable[..., Any] | None = None
  final_reward_fn: Callable[[], float] | None = None
  max_steps: int = 1
  step_count: int = 0
  extra_kwargs: Dict[str, Any]

  def __init__(
      self,
      task: Dict[str, Any] | None = None,
      *,
      reward_fn: Callable[..., Any] | None = None,
      final_reward_fn: Callable[[], float] | None = None,
      max_steps: int = 1,
      **kwargs,
  ):
    """Initialize the task-based environment.

    Args:
      task: Task specification containing problem description, ground truth, or
        other task-specific parameters. If None, defaults to empty dict.
      reward_fn: Optional reward function that subclasses may use to compute
        rewards. The exact signature is defined by the environment.
      final_reward_fn: Optional zero-argument episode-end grading callback
        invoked once after the episode terminates and folded into the terminal
        step's reward by `TrajectoryCollectEngine`.
      max_steps: Maximum number of interaction steps before forced termination.
        Prevents infinite loops and controls episode length.
      **kwargs: Additional arguments that subclasses may use and store.

    Raises:
      TypeError: If `final_reward_fn` is neither None nor callable.
    """
    if final_reward_fn is not None and not callable(final_reward_fn):
      raise TypeError(
          "final_reward_fn must be callable or None, got"
          f" {type(final_reward_fn).__name__}"
      )
    super().__init__()
    self.task = task or {}
    self.reward_fn = reward_fn
    self.final_reward_fn = final_reward_fn
    self.max_steps = max_steps
    self.step_count = 0
    # Allow subclasses to store any extra initialization arguments if needed.
    self.extra_kwargs = kwargs

  # ---------- Template methods to be implemented by subclasses ----------

  def _initial_observation(self) -> Any:
    """Return the initial observation for a new episode.

    Subclasses must override this to provide the observation returned
    by `reset()`.

    Returns:
      Any: The observation for the agent at the beginning of the episode.
    """
    raise NotImplementedError

  def _step_impl(self, action: Any) -> EnvStepResult:
    """Per-step environment logic.

    Subclasses must override this to implement a single logical step given
    an action from the agent. This method should NOT manage `step_count`
    or `max_steps`; that is handled by `BaseTaskEnv.step()`.

    Args:
      action: The action from the agent.

    Returns:
      EnvStepResult: The outcome of this logical step, including observation,
        reward, done flag, and info.
    """
    raise NotImplementedError

  # --------------------- Public BaseEnv interface -----------------------

  def reset(self) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Reset the environment and return the initial observation.

    This implementation resets the internal step counter and delegates
    construction of the initial observation to `_initial_observation()`.

    Returns:
      A tuple of (observation, info_dict).
    """
    self.step_count = 0
    obs = self._initial_observation()
    return obs, {}

  is_stateless: bool = False

  def recover(
      self,
      *,
      env_handle: Dict[str, Any] | None,
      steps_prefix: Sequence[Any],
      own_attempt: int,
  ) -> RecoverResult:
    """Recovers environment state from a stored prefix for a resumed attempt.

    Defaults fail-safe to `RecoveryOutcome.CLEAN_RESET` so stateful subclasses
    that have not overridden `recover()` never silently resume against a fresh
    or mismatched environment state. Stateless environments opt in by setting
    `is_stateless = True` to retain the full prefix without acquiring an
    external sandbox. Stateful or sandboxed environments override this method
    to walk the hashed recovery ladder (Live Takeover -> Snapshot Restore +
    Tail Replay -> Full Action Replay -> Clean Reset) and return
    `RecoveryOutcome.SUPERSEDED` if an in-sandbox lease rejects `own_attempt`.

    Step-count ownership: callers (such as `TrajectoryCollectEngine` prefix
    hydration) restore `self.step_count` from the hydrated turn count on
    `RECOVERED`; stateful `recover()` overrides may also set `self.step_count`
    to match the recovered environment turn count.

    Args:
      env_handle: Previous attempt's opaque `metadata.env_handle`, or `None`.
      steps_prefix: Contiguous stored prefix ending on a complete environment
        step.
      own_attempt: Monotonic attempt ID of the worker performing recovery.

    Returns:
      A `RecoverResult` describing the recovered state and retained step count.
    """
    del env_handle, own_attempt
    if self.is_stateless and steps_prefix:
      return RecoverResult(
          outcome=RecoveryOutcome.RECOVERED,
          keep_steps=len(steps_prefix),
          rung="stateless",
      )
    return RecoverResult(
        outcome=RecoveryOutcome.CLEAN_RESET,
        keep_steps=0,
        rung="clean_reset",
    )

  def sweep_stale_sandboxes(
      self,
      *,
      own_attempt: int,
      own_env_handle: Dict[str, Any] | None,
  ) -> int:
    """Sweeps older sandboxes for this trajectory after durable Stage 3b commit.

    Stateless environments perform no cleanup and return `0`. Sandboxed
    subclasses override this to list and lease-delete older sandboxes
    (`attempt < own_attempt`) while excluding `own_env_handle`.

    Args:
      own_attempt: Durable attempt ID committed in Stage 3b.
      own_env_handle: Own active sandbox handle to exclude from deletion.

    Returns:
      Number of stale sandboxes deleted.
    """
    del own_attempt, own_env_handle
    return 0

  def step(self, action: Any) -> tuple[Any, float, bool, Dict[str, Any]]:
    """Execute one interaction step in the environment.

    This implementation increments the step counter, delegates the per-step
    logic to `_step_impl()`, and enforces the `max_steps` limit by truncating
    the episode if necessary.

    Args:
      action: The agent's action to execute.

    Returns:
      A tuple of (observation, reward, done, info). When `max_steps` forces
      termination on a non-terminal `_step_impl` result, `info["truncated"]` is
      set to True.
    """
    self.step_count += 1
    result = self._step_impl(action)

    # Enforce maximum episode length; if _step_impl has already finished
    # the episode, keep done=True without marking truncation.
    truncated = not result.done and self.step_count >= self.max_steps
    done = result.done or truncated
    raw_info = result.info or {}
    if truncated:
      info = {**raw_info, "truncated": True}
    elif result.done and "truncated" in raw_info:
      info = {**raw_info, "truncated": False}
    else:
      info = raw_info if result.info is not None else {}
    return result.observation, result.reward, done, info

  @classmethod
  def from_dict(cls, env_args: Dict[str, Any]) -> "BaseTaskEnv":
    """Create a task-based environment from a configuration dictionary.

    The default implementation assumes that `env_args` can be passed directly
    to the constructor:

      env = MyTaskEnv.from_dict({"task": {...}, "max_steps": 5})
      # is equivalent to:
      env = MyTaskEnv(task={...}, max_steps=5)

    Subclasses that need to split parameters (e.g., separating `task` and
    environment configuration) should override this method.

    Args:
      env_args: Configuration dictionary for this environment.

    Returns:
      BaseTaskEnv: A new environment instance.
    """
    return cls(**env_args)
