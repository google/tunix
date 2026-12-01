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
"""Checkpointing options for Tunix."""

from collections.abc import Mapping
import dataclasses
from typing import Any, Protocol
from absl import logging

import orbax.checkpoint as ocp_v0
from orbax.checkpoint import v1 as ocp

# The subset of config options that are used to allow for configuration of
# save_decision_policy and preservation_policy.
CONFIG_OPTIONS = frozenset([
    "save_interval_steps",
    "max_to_keep",
    "enable_async_checkpointing",
    "timeout_secs",
])


SaveDecisionPolicyType = (
    ocp_v0.checkpoint_managers.SaveDecisionPolicy
    | ocp.training.save_decision_policies.SaveDecisionPolicy
)
PreservationPolicyType = (
    ocp_v0.checkpoint_managers.PreservationPolicy
    | ocp.training.preservation_policies.PreservationPolicy
)
StepNameFormatType = (
    ocp_v0.path.step.NameFormat
    | ocp.path.step.NameFormat
)
AsyncOptionsType = (
    ocp_v0.AsyncOptions
    | ocp.options.AsyncOptions
)


class CheckpointingOptions(Protocol):
  """Structural protocol for representing checkpointing options.

  Any configuration object that fulfills this protocol (such as legacy v0
  `ocp.CheckpointManagerOptions`, Tunix `TunixCheckpointingOptions`, or a custom
  implementation) is supported and can be supplied directly to the Checkpointer.
  """

  @property
  def save_decision_policy(self) -> SaveDecisionPolicyType | None:
    """Returns the policy that defines when to save a checkpoint."""
    ...

  @property
  def preservation_policy(self) -> PreservationPolicyType | None:
    """Returns the policy that defines when to preserve a checkpoint."""
    ...

  @property
  def step_name_format(self) -> StepNameFormatType | None:
    """Returns the format for step names."""
    ...

  @property
  def enable_async_checkpointing(self) -> bool | None:
    """Returns whether to use async checkpointing."""
    ...

  @property
  def async_options(self) -> AsyncOptionsType | None:
    """Returns the options for async operations."""
    ...


def validate_device_host_concurrent_gb(gb: int | None) -> int | None:
  """Validates an optional device-to-host concurrent GB cap.

  Args:
    gb: Maximum GB to copy from device to host concurrently, or None.

  Returns:
    The validated `gb` value.

  Raises:
    TypeError: If `gb` is not an int or None (booleans are rejected).
    ValueError: If `gb` is not positive.
  """
  if gb is None:
    return None
  if isinstance(gb, bool) or not isinstance(gb, int):
    raise TypeError(
        f"device_host_concurrent_gb must be an int or None, got {gb!r}."
    )
  if gb <= 0:
    raise ValueError(f"device_host_concurrent_gb must be positive, got {gb}.")
  return gb


@dataclasses.dataclass(frozen=True)
class TunixCheckpointingOptions:
  """Concrete implementation of checkpointing options for Tunix."""

  save_decision_policy: SaveDecisionPolicyType | None = None
  preservation_policy: PreservationPolicyType | None = None
  step_name_format: StepNameFormatType | None = None
  enable_async_checkpointing: bool | None = None
  async_options: AsyncOptionsType | None = None
  # Caps the GB a save copies from device to host at once; None: no cap.
  device_host_concurrent_gb: int | None = None
  # JAX process indices participating in checkpointing when running inside a
  # shared multi-process JAX world (e.g. ICI weight sync); None uses all.
  active_processes: frozenset[int] | None = None

  def __post_init__(self) -> None:
    if self.active_processes is not None and not self.active_processes:
      raise ValueError("active_processes must be non-empty when provided.")
    validate_device_host_concurrent_gb(self.device_host_concurrent_gb)


# Default checkpointing options for Tunix:
# - Save every 180 seconds.
# - Keep the latest 3 checkpoints.
# - Use simple integer step names.
# - Use async checkpointing.
# - Timeout for async operations is 1200 seconds.
DEFAULT_CHECKPOINTING_OPTIONS = TunixCheckpointingOptions(
    save_decision_policy=ocp.training.save_decision_policies.ContinuousCheckpointingPolicy(
        minimum_interval_secs=180,
    ),
    preservation_policy=ocp.training.preservation_policies.LatestN(n=3),
    step_name_format=ocp.path.step.standard_name_format(),
    enable_async_checkpointing=True,
    async_options=ocp.options.AsyncOptions(timeout_secs=1200),
)


def create_checkpointing_options(
    *,
    save_decision_policy: SaveDecisionPolicyType | None = None,
    preservation_policy: PreservationPolicyType | None = None,
    step_name_format: StepNameFormatType | None = None,
    enable_async_checkpointing: bool | None = None,
    async_options: AsyncOptionsType | None = None,
    device_host_concurrent_gb: int | None = None,
    active_processes: frozenset[int] | None = None,
) -> TunixCheckpointingOptions:
  """Creates a TunixCheckpointingOptions instance."""
  return TunixCheckpointingOptions(
      save_decision_policy=save_decision_policy,
      preservation_policy=preservation_policy,
      step_name_format=step_name_format,
      enable_async_checkpointing=enable_async_checkpointing,
      async_options=async_options,
      device_host_concurrent_gb=device_host_concurrent_gb,
      active_processes=active_processes,
  )


def resolve_checkpointing_defaults(
    options: CheckpointingOptions | None = None,
) -> TunixCheckpointingOptions:
  """Resolves options adhering to CheckpointingOptions protocol.

  This function accepts any object fulfilling the `CheckpointingOptions`
  protocol and cleanly extracts fields essential for Tunix. Legacy v0 fields
  (`save_interval_steps` or `max_to_keep`) are applied strictly as second-tier
  fallbacks, matching the explicit internal configuration logic used by Orbax V1
  for backwards compatibility. `device_host_concurrent_gb` is kept from a
  `TunixCheckpointingOptions`; other options carry no such cap.

  Args:
    options: The options object to resolve.

  Returns:
    A resolved `TunixCheckpointingOptions` instance.
  """
  if options is None:
    return DEFAULT_CHECKPOINTING_OPTIONS

  if (save_policy := options.save_decision_policy) is None:
    # save_interval_steps is a v0 CheckpointManagerOptions construct only. We
    # fall back to it for backward compatibility if v1 policies are not set.
    # TODO(b/497926314): Remove this fallback once we no longer support v0.
    if (
        save_interval := getattr(options, "save_interval_steps", None)
    ) is not None:
      logging.warning(
          "Using v0 ocp.CheckpointManagerOptions is deprecated, along with"
          " save_interval_steps. Please use a checkpointing_options with"
          " save_decision_policy instead."
      )
      save_policy = ocp.training.save_decision_policies.FixedIntervalPolicy(
          save_interval
      )
    else:
      save_policy = DEFAULT_CHECKPOINTING_OPTIONS.save_decision_policy

  if (preserve_policy := options.preservation_policy) is None:
    # max_to_keep is a v0 CheckpointManagerOptions construct only. We fall
    # back to it for backward compatibility if v1 policies are not set.
    # TODO(b/497926314): Remove this fallback once we no longer support v0.
    if (max_to_keep := getattr(options, "max_to_keep", None)) is not None:
      logging.warning(
          "Using v0 ocp.CheckpointManagerOptions is deprecated, along with"
          " max_to_keep. Please use a checkpointing_options with"
          " preservation_policy instead."
      )
      preserve_policy = ocp.training.preservation_policies.LatestN(max_to_keep)
    else:
      preserve_policy = DEFAULT_CHECKPOINTING_OPTIONS.preservation_policy

  if (step_name_format := options.step_name_format) is None:
    step_name_format = DEFAULT_CHECKPOINTING_OPTIONS.step_name_format

  if (
      enable_async := options.enable_async_checkpointing
  ) is None:
    enable_async = DEFAULT_CHECKPOINTING_OPTIONS.enable_async_checkpointing

  timeout_secs = getattr(options.async_options, "timeout_secs", None)
  if timeout_secs is not None:
    # We want to only allow configuration of timeout_secs, and not the entire
    # async_options, so we create a new AsyncOptions object here.
    async_options = ocp.options.AsyncOptions(timeout_secs=timeout_secs)
  else:
    async_options = DEFAULT_CHECKPOINTING_OPTIONS.async_options

  # The cap and sub-world process set are Tunix extensions:
  # `CheckpointingOptions` has no such fields, and v0 options do not set them.
  if isinstance(options, TunixCheckpointingOptions):
    device_host_concurrent_gb = options.device_host_concurrent_gb
    active_processes = options.active_processes
  else:
    device_host_concurrent_gb = None
    active_processes = None

  return create_checkpointing_options(
      save_decision_policy=save_policy,
      preservation_policy=preserve_policy,
      step_name_format=step_name_format,
      enable_async_checkpointing=enable_async,
      async_options=async_options,
      device_host_concurrent_gb=device_host_concurrent_gb,
      active_processes=active_processes,
  )


def checkpointing_options_from_dict(
    options: Mapping[str, Any],
) -> TunixCheckpointingOptions:
  """Converts a mapping of options to Tunix CheckpointingOptions.

  This functionality enforces that we use Tunix defaults for all options except
  for those explicitly provided in the mapping. It also validates that no
  unsupported options are provided.

  Args:
    options: The options to convert.

  Returns:
    The Tunix CheckpointingOptions derived from the input mapping.

  Raises:
    ValueError: If any of the options are not supported.
  """
  invalid_options = set(options) - CONFIG_OPTIONS
  if invalid_options:
    raise ValueError(
        f"The following options {invalid_options!r} are not supported for"
        " Checkpointing, please refer to the following set of configurable"
        f" options: {CONFIG_OPTIONS!r}, alongside documentation found at"
        " https://tunix.readthedocs.io/en/latest/launching.html#training-configuration-training-config."
    )

  save_interval_steps = options.get("save_interval_steps")
  max_to_keep = options.get("max_to_keep")

  if save_interval_steps is not None:
    save_decision_policy = (
        ocp.training.save_decision_policies.FixedIntervalPolicy(
            save_interval_steps
        )
    )
  else:
    save_decision_policy = None

  if max_to_keep is not None:
    preservation_policy = ocp.training.preservation_policies.LatestN(
        max_to_keep
    )
  else:
    preservation_policy = None

  timeout_secs = options.get("timeout_secs")
  async_options = (
      ocp.options.AsyncOptions(timeout_secs=timeout_secs)
      if timeout_secs is not None
      else None
  )

  return create_checkpointing_options(
      save_decision_policy=save_decision_policy,
      preservation_policy=preservation_policy,
      enable_async_checkpointing=options.get("enable_async_checkpointing"),
      async_options=async_options,
  )
