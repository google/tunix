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

"""Instrumented trajectory store and invariant checker for CPU recovery tests."""

from __future__ import annotations

import collections
from collections.abc import Sequence

from tunix.rl.infra.orchestrator import distributed_rl_engine
from tunix.tests.rl import fake_sandbox_runtime
from tunix.tests.rl import fault_injection
from tunix.trajectory import in_memory_store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types


class TrackingTrajectoryStore(
    in_memory_store.InMemoryTrajectoryStore[
        trajectory_types.TunixTrajectoryMetadata
    ]
):
  """Instrumented `InMemoryTrajectoryStore` with FaultGate hooks & stats."""

  def __init__(self) -> None:
    super().__init__()
    self.metadata_writes: collections.Counter[tuple[str, int]] = (
        collections.Counter()
    )
    self.step_overwrites: list[tuple[str, int, int]] = []
    self._written_step_ids: dict[tuple[str, int], set[int]] = (
        collections.defaultdict(set)
    )
    self.step_gates: dict[tuple[str, int], fault_injection.FaultGate] = {}
    self.transient_epoch_read_failures: int = 0
    self._in_add_step_depth: int = 0

  def get_latest_orch_epoch(self, run_id: str = "default") -> int | None:
    with self._lock:
      if self.transient_epoch_read_failures > 0:
        self.transient_epoch_read_failures -= 1
        raise RuntimeError("Simulated transient store epoch read error")
      return super().get_latest_orch_epoch(run_id)

  def update_metadata(
      self, metadata: trajectory_types.TunixTrajectoryMetadata
  ) -> None:
    key = (str(metadata.trajectory_id), int(metadata.attempt))
    with self._lock:
      super().update_metadata(metadata)
      if self._in_add_step_depth == 0:
        self.metadata_writes[key] += 1

  def add_step(
      self,
      step: trajectory_lib.Step,
      metadata: trajectory_types.TunixTrajectoryMetadata,
  ) -> None:
    key = (str(metadata.trajectory_id), int(metadata.attempt))
    gate = self.step_gates.pop(key, None)
    if gate is not None:
      gate.wait_sync(timeout=15.0)
    with self._lock:
      is_new_attempt = key[1] not in self._metadata_by_attempt.get(key[0], {})
      self._in_add_step_depth += 1
      try:
        super().add_step(step, metadata)
      finally:
        self._in_add_step_depth -= 1
      if step.step_id in self._written_step_ids[key]:
        self.step_overwrites.append((key[0], key[1], int(step.step_id)))
      self._written_step_ids[key].add(int(step.step_id))
      if is_new_attempt:
        self.metadata_writes[key] += 1

  def resume_attempt(
      self,
      metadata: trajectory_types.TunixTrajectoryMetadata,
      *,
      parent_attempt: int | None = None,
      keep_steps: int = 0,
  ) -> None:
    key = (str(metadata.trajectory_id), int(metadata.attempt))
    with self._lock:
      super().resume_attempt(
          metadata, parent_attempt=parent_attempt, keep_steps=keep_steps
      )
      self.metadata_writes[key] += 1

  def corrupt_store_artifact(
      self,
      traj_id: str,
      attempt: int,
      *,
      kind: str,
  ) -> None:
    """Injects deterministic crash-tear corruption for FaultGate Case 7."""
    with self._lock:
      if kind == "metadata_json":
        self._metadata_by_attempt[traj_id][attempt] = "CORRUPT_JSON"  # type: ignore[assignment]
      elif kind == "tail_step":
        steps = self._steps_by_attempt[traj_id][attempt]
        if steps:
          gap_sid = max(s.step_id for s in steps.values()) + 2
          # InMemoryTrajectoryStore keys Tunix steps by ordinal (step_id + 1).
          steps[gap_sid + 1] = trajectory_types.TunixEnvStep(
              step_id=gap_sid,
              source=trajectory_lib.Source.SYSTEM,
              message="corrupt_gap_tail",
          )
      elif kind == "unpaired_agent":
        steps = self._steps_by_attempt[traj_id][attempt]
        next_sid = (max(s.step_id for s in steps.values()) + 1) if steps else 1
        steps[next_sid + 1] = trajectory_types.TunixAgentStep(
            step_id=next_sid,
            source=trajectory_lib.Source.AGENT,
            message="unpaired_agent_tail",
        )
      elif kind == "missing_arrays":
        steps = self._steps_by_attempt[traj_id][attempt]
        for sid, step in list(steps.items()):
          if isinstance(step, trajectory_types.TunixAgentStep):
            steps[sid] = step.model_copy(
                update={"logprobs": None, "prefill_routed_experts": None}
            )
      else:
        raise ValueError(f"Unsupported corruption kind: {kind!r}")


def assert_recovery_invariants(
    *,
    store: TrackingTrajectoryStore,
    sandbox_runtime: fake_sandbox_runtime.FakeSandboxRuntime | None = None,
    expected_traj_ids: Sequence[str] = (),
    engine: distributed_rl_engine.DistributedRLEngine | None = None,
    max_meta_writes_per_attempt: int = 2,
) -> None:
  """Asserts Gates 1-4 against `InMemoryTrajectoryStore` and `FakeSandboxRuntime`.

  Production `FileTrajectoryStore`/`SqlTrajectoryStore` cross-backend parity
  tests land once those backends implement the per-attempt contract.

  Args:
    store: Instrumented trajectory store used by the test.
    sandbox_runtime: Optional simulated sandbox runtime to check for leaks.
    expected_traj_ids: Trajectory IDs that must exist in `store`.
    engine: Optional `DistributedRLEngine` checked for empty in-flight maps.
    max_meta_writes_per_attempt: Upper bound on metadata writes per attempt.
  """
  # Gate 1: Bitwise conservation & <= 2 metadata writes per attempt.
  # pylint: disable=protected-access
  with store._lock:
    meta_writes_snapshot = dict(store.metadata_writes)
    step_overwrites_snapshot = list(store.step_overwrites)
  # pylint: enable=protected-access
  for key, count in meta_writes_snapshot.items():
    if count > max_meta_writes_per_attempt:
      raise AssertionError(
          f"Gate 1 failed: {key} had {count} metadata writes"
          f" (> {max_meta_writes_per_attempt})."
      )
  for traj_id in expected_traj_ids:
    if not store.get_attempt_ids(traj_id):
      raise AssertionError(
          f"Gate 1 failed: trajectory {traj_id!r} missing from store."
      )
  # Gate 2: Single-writer & zero step overwrites.
  if step_overwrites_snapshot:
    raise AssertionError(
        f"Gate 2 failed: step overwrites detected: {step_overwrites_snapshot}"
    )
  # Gate 3: Accounting & liveness convergence.
  # pylint: disable=protected-access
  if engine is not None and engine._dispatched_requests:
    raise AssertionError(
        "Gate 3 failed: leaked _dispatched_requests:"
        f" {list(engine._dispatched_requests)}"
    )
  # pylint: enable=protected-access
  # Gate 4: Zero sandbox & lease-bypass leaks.
  if sandbox_runtime is not None:
    active = sandbox_runtime.active_sandbox_count()
    if active != 0:
      raise AssertionError(
          f"Gate 4 failed: {active} leaked active sandbox(es)."
      )
    if sandbox_runtime.lease_bypass_deletions != 0:
      raise AssertionError(
          "Gate 4 failed:"
          f" {sandbox_runtime.lease_bypass_deletions} lease-bypass"
          " deletion(s)."
      )
