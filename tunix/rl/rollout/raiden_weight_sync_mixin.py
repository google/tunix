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

"""Mixin providing destination-side Raiden weight sync for rollout samplers."""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Mapping
import json
from typing import Any, Protocol, TYPE_CHECKING, runtime_checkable

from flax import nnx
import jax.numpy as jnp
from tunix.common import configs
from tunix.models import hf_mapping
from tunix.rl.common import datatypes
from tunix.rl.rollout import sampler as base_sampler_lib
from tunix.rl.weight_sync import weight_utils


def validate_manifest_coverage(
    raw_manifest: Mapping[str, Any],
    expected_keys: Collection[str],
) -> dict[str, Any]:
  """Validates manifest coverage of live weights without rewriting keys."""
  spec = hf_mapping.parse_manifest(raw_manifest)
  dropped = set(spec["dropped_keys"])
  canon_to_raw: dict[str, str] = {}
  raw_rule_targets: set[str] = set()
  covered: set[str] = set()
  for rule in spec["rules"]:
    if dropped.intersection((*rule["source_keys"], *rule["target_keys"])):
      continue
    for tgt in rule["target_keys"]:
      key = weight_utils.param_key(tgt)
      if not key:
        raise ValueError(
            f"Manifest target key {tgt!r} canonicalized to an empty key."
        )
      if key in canon_to_raw and canon_to_raw[key] != tgt:
        raise ValueError(
            f"Manifest target keys {canon_to_raw[key]!r} and {tgt!r} collide"
            f" on canonical key {key!r}."
        )
      canon_to_raw[key] = tgt
      raw_rule_targets.add(tgt)
      covered.add(key)

  for src, dst in spec["tied_keys"]:
    if src in dropped or dst in dropped:
      continue
    canon_src = weight_utils.param_key(src)
    canon_dst = weight_utils.param_key(dst)
    if not canon_src or not canon_dst:
      raise ValueError(
          f"Manifest tied_keys pair {(src, dst)!r} canonicalized to an empty"
          " key."
      )
    if src not in raw_rule_targets:
      raise ValueError(
          f"Manifest tied_keys source {src!r} is not produced by any active"
          " rule."
      )
    if canon_dst in canon_to_raw and canon_to_raw[canon_dst] != dst:
      raise ValueError(
          f"Manifest target keys {canon_to_raw[canon_dst]!r} and {dst!r}"
          f" collide on canonical key {canon_dst!r}."
      )
    canon_to_raw[canon_dst] = dst
    covered.add(canon_dst)

  expected = set(expected_keys)
  if covered != expected:
    missing = sorted(expected - covered)
    unexpected = sorted(covered - expected)
    raise ValueError(
        "HF manifest target keys do not match bindable rollout weights:"
        f" missing={missing[:5]!r} ({len(missing)} total),"
        f" unexpected={unexpected[:5]!r} ({len(unexpected)} total)."
    )

  return spec


def _to_weight_sync_param_specs(
    state: Any,
) -> datatypes.WeightSyncTargetState:
  """Converts an NNX/array mapping tree to WeightSyncParamSpec dicts."""
  if not isinstance(state, Mapping):
    raise TypeError(
        "Expected transformer_state to be a Mapping, got"
        f" {type(state).__name__}."
    )

  def _convert(node: Any) -> Any:
    if isinstance(node, Mapping):
      return {k: _convert(v) for k, v in node.items()}
    raw = node.value if isinstance(node, nnx.Variable) else node
    if hasattr(raw, "shape") and hasattr(raw, "dtype"):
      return datatypes.WeightSyncParamSpec(
          shape=tuple(int(d) for d in raw.shape),
          dtype=jnp.dtype(raw.dtype).name,
      )
    raise TypeError(
        "Expected Mapping, nnx.Variable, or array leaf in"
        f" transformer_state, got {type(node).__name__}."
    )

  return _convert(state)


if TYPE_CHECKING:
  from tunix.rl.weight_sync import weight_sync  # pylint: disable=g-import-not-at-top


@runtime_checkable
class DestinationWeightSyncDelegate(Protocol):
  """Protocol for destination-side weight sync delegates (Raiden, basic, etc.)."""

  @property
  def serving_corrupted(self) -> bool:
    ...

  @property
  def has_uncommitted_mutation(self) -> bool:
    ...

  def is_bounded(self) -> bool:
    ...

  def close(self) -> None:
    ...

  async def get_weight_sync_metadata(
      self, **kwargs: Any
  ) -> list[weight_sync.WorkUnitMetadata]:
    ...

  async def bind_weight_sync(self, **kwargs: Any) -> Any:
    ...

  async def pre_weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      **kwargs: Any,
  ) -> Any:
    ...

  async def weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      **kwargs: Any,
  ) -> Any:
    ...

  async def post_weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      **kwargs: Any,
  ) -> Any:
    ...

  async def abort_weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      **kwargs: Any,
  ) -> Any:
    ...

  def get_weight_sync_status(self) -> Mapping[str, Any]:
    ...


class DestinationWeightSyncMixin:
  """Mixin providing destination-side weight sync hooks for samplers."""

  server_id: str
  config: configs.RolloutConfig
  enable_raiden: bool = False
  raiden_sync_delegate: Any = None
  _sync_delegate: DestinationWeightSyncDelegate | None = None

  def _get_active_delegate(self) -> DestinationWeightSyncDelegate | None:
    if self._sync_delegate is not None:
      return self._sync_delegate
    if self.enable_raiden:
      return self.raiden_sync_delegate
    return None

  @property
  def transformer_state(self) -> Any:
    """Returns the sampler's transformer state."""
    raise NotImplementedError(
        f"{self.__class__.__name__} [{self.server_id}] does not expose"
        " transformer_state."
    )

  def update_params(
      self,
      updated_weights: Any,
      filter_types: tuple[Any, ...] | None = None,
  ) -> None:
    """Updates model parameters in the sampler."""
    del updated_weights, filter_types
    raise NotImplementedError(
        f"{self.__class__.__name__} [{self.server_id}] does not implement"
        " update_params."
    )

  def delete_cache(self) -> None:
    """Deletes the KV cache before weight sync."""
    raise NotImplementedError(
        f"{self.__class__.__name__} [{self.server_id}] does not implement"
        " delete_cache."
    )

  def reset_prefix_cache(self) -> None:
    """Resets the prefix cache before weight sync."""
    raise NotImplementedError(
        f"{self.__class__.__name__} [{self.server_id}] does not implement"
        " reset_prefix_cache."
    )

  def reinitialize_cache(self) -> None:
    """Reallocates the KV cache after weight sync."""
    raise NotImplementedError(
        f"{self.__class__.__name__} [{self.server_id}] does not implement"
        " reinitialize_cache."
    )

  def refresh_state_leaves(self) -> None:
    """Refreshes cached state leaves after weight sync."""
    raise NotImplementedError(
        f"{self.__class__.__name__} [{self.server_id}] does not implement"
        " refresh_state_leaves."
    )

  def _check_weight_sync_boundness(self) -> None:
    """Verifies that the weight sync delegate has been bound before executing sync phases."""
    delegate = self._get_active_delegate()
    if delegate is None:
      return

    if not delegate.is_bounded():
      raise RuntimeError(
          f"{self.__class__.__name__} [{self.server_id}] weight sync delegate"
          " is not bounded."
      )

  async def get_weight_sync_metadata(self, **kwargs) -> Any:
    """Returns sharding specs and layout metadata across devices for weights."""
    self._check_weight_sync_boundness()

    delegate = self._get_active_delegate()
    if delegate is not None:
      return await delegate.get_weight_sync_metadata(**kwargs)

    raise NotImplementedError(
        f"{self.__class__.__name__} [{self.server_id}] does not support"
        " get_weight_sync_metadata when weight sync is disabled."
    )

  async def bind_weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest | Any = None,
      **kwargs,
  ) -> Any:
    """Binds destination-side transport resources for weight transfer."""
    delegate = self._get_active_delegate()
    if delegate is None:
      return None
    if delegate.is_bounded():
      return True
    state = self.transformer_state if self.enable_raiden else None
    return await delegate.bind_weight_sync(
        sync_request=sync_request,
        state=state,
        sampler=self,
        **kwargs,
    )

  def get_target_state(self) -> datatypes.WeightSyncTargetState:
    """Returns a framework-neutral shape/dtype tree for weight conversion."""
    return _to_weight_sync_param_specs(self.transformer_state)

  def from_hf_manifest(self) -> dict[str, Any]:
    """Returns the declarative `HF -> sampler` weight-mapping manifest."""
    raise NotImplementedError(
        f"{self.__class__.__name__} [{self.server_id}] does not implement"
        " from_hf_manifest."
    )

  async def get_target_metadata(self) -> datatypes.WeightSyncTargetMetadata:
    """Returns target metadata (`state`, or `hf_manifest` + `param_dtypes`)."""
    if not self.config.weight_sync_use_hf_mapping:
      return datatypes.WeightSyncTargetMetadata(state=self.get_target_state())
    param_dtypes = weight_utils.bindable_param_dtypes(self.transformer_state)
    manifest = validate_manifest_coverage(
        self.from_hf_manifest(), [k for k, _ in param_dtypes]
    )
    return datatypes.WeightSyncTargetMetadata(
        state=None,
        hf_manifest=json.dumps(manifest, sort_keys=True),
        param_dtypes=param_dtypes,
    )

  # TODO(tunix-dev): Make `pause`/`resume` abstract (or type the host sampler
  # with a Protocol) so a sampler that forgets to override them fails loudly
  # instead of silently skipping the pause around in-place weight writes.
  async def pause(self, **kwargs) -> str | None | Any:
    """Pauses inference processing on this worker slice."""
    del kwargs
    return True

  async def resume(self, **kwargs) -> str | None | Any:
    """Resumes inference processing on this worker slice."""
    del kwargs
    return True

  async def pre_weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> str | None | Any:
    """Prepares staging handshake prior to policy weight update."""
    self._check_weight_sync_boundness()
    # TODO(tunix-dev): Hold a per-sampler lock across pause -> delegate here
    # and delegate -> resume in post/abort. The coordinator requires
    # destinations to serialize whole phase bodies, because a timed-out phase
    # (e.g. a long pause drain) can still be running when the abort arrives.
    raw_partial = (
        kwargs["partial_rollout"] if "partial_rollout" in kwargs else None
    )
    use_partial = (
        bool(self.config.partial_rollout)
        if raw_partial is None
        else bool(raw_partial)
    )
    await self.pause(
        mode="keep" if use_partial else "wait",
        clear_cache=not use_partial,
    )

    delegate = self._get_active_delegate()
    if delegate is not None:
      return await delegate.pre_weight_sync(sync_request=sync_request, **kwargs)
    return True

  async def weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> int | None:
    """Updates model weights in-place from the specified controller or request."""
    self._check_weight_sync_boundness()

    delegate = self._get_active_delegate()
    if delegate is not None:
      return await delegate.weight_sync(sync_request=sync_request, **kwargs)
    if sync_request is None:
      raise ValueError(
          f"{self.__class__.__name__} [{self.server_id}] weight_sync:"
          " sync_request is None."
      )
    weights = sync_request.weights
    if weights is None:
      raise ValueError(
          f"{self.__class__.__name__} [{self.server_id}] weight_sync:"
          " weights not found in sync_request."
      )
    self.update_params(weights)
    return None

  def _is_safe_to_resume(self) -> bool:
    delegate = self._get_active_delegate()
    if delegate is None:
      return True
    return not (
        bool(delegate.serving_corrupted)
        or bool(delegate.has_uncommitted_mutation)
    )

  async def post_weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> str | None | Any:
    """Finalizes and switches active policy weights after transfer completion."""
    cancelled = False
    try:
      delegate = self._get_active_delegate()
      if delegate is not None:
        return await delegate.post_weight_sync(
            sync_request=sync_request, **kwargs
        )
      return True
    except asyncio.CancelledError:
      cancelled = True
      raise
    finally:
      if not cancelled and self._is_safe_to_resume():
        await self.resume()

  async def abort_weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> str | None | Any:
    """Safely aborts weight sync round."""
    cancelled = False
    try:
      delegate = self._get_active_delegate()
      if delegate is not None:
        return await delegate.abort_weight_sync(
            sync_request=sync_request, **kwargs
        )
      return True
    except asyncio.CancelledError:
      cancelled = True
      raise
    finally:
      if not cancelled and self._is_safe_to_resume():
        await self.resume()

  async def get_weight_sync_status(self) -> Any:
    """Reports worker-side round status for coordinator recovery checks."""
    delegate = self._get_active_delegate()
    if delegate is not None:
      return delegate.get_weight_sync_status()
    return {}


# Backward compatibility alias
RaidenDestinationWeightSyncMixin = DestinationWeightSyncMixin
