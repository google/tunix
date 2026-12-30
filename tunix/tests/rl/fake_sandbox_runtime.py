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

"""In-memory K8s sandbox & external snapshot simulator for CPU recovery tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import hashlib
import threading
from typing import Any, Literal
import uuid

from tunix.rl.agentic.environments import base_environment
from tunix.rl.common import registry
from tunix.rl.rollout import attempt_recovery
from tunix.trajectory import base_store as store_lib
from tunix.trajectory import trajectory as trajectory_lib

SIMULATED_SANDBOXED_ENV_NAME = "simulated_sandboxed_env"


def compute_state_hash(history: Sequence[str]) -> str:
  """Computes a deterministic workspace digest from applied mutating actions."""
  payload = "\n".join(history).encode("utf-8")
  return hashlib.sha256(payload).hexdigest()[:16]


@dataclasses.dataclass
class SandboxRecord:
  """Simulated sandbox pod state tracked by `FakeSandboxRuntime`."""

  claim_uid: str
  run_id: str
  traj_id: str
  attempt: int
  lease_attempt: int
  history: list[str] = dataclasses.field(default_factory=list)
  fs_state_hash: str = ""
  grading_tainted: bool = False
  active_tmux_jobs: int = 0
  status: Literal["running", "crashed", "deleted"] = "running"

  @property
  def alive(self) -> bool:
    """Whether the sandbox record still occupies cluster resources."""
    return self.status != "deleted"

  def to_handle(self) -> dict[str, Any]:
    return {
        "backend": "fake_k8s",
        "claim_id": f"claim-{self.claim_uid}",
        "claim_uid": self.claim_uid,
        "pod_uid": f"pod-{self.claim_uid}",
        "restart_count": 0,
    }


@dataclasses.dataclass
class SnapshotRecord:
  """Simulated external durable snapshot stored under `{snapshot_root}`."""

  uri: str
  traj_id: str
  attempt: int
  at_step: int
  history: list[str]
  state_hash: str
  manifest_committed: bool = False
  corrupt_hash: bool = False
  fail_503: bool = False


class FakeSandboxRuntime:
  """Thread-safe in-memory K8s pod & snapshot store simulator.

  Enforces monotonic in-sandbox `lease_attempt`, lease-guarded deletions,
  manifest-last durable snapshot publishing, and invariant counters.
  """

  def __init__(self, snapshot_root: str = "gs://fake-snapshots") -> None:
    self.snapshot_root = snapshot_root
    self._lock = threading.RLock()
    self.sandboxes: dict[str, SandboxRecord] = {}
    self.snapshots: dict[str, SnapshotRecord] = {}
    self.lease_bypass_deletions: int = 0
    self.lease_fenced_rejections: int = 0
    self.deleted_snapshots: list[str] = []
    self.non_deterministic_replay: bool = False
    self.on_after_acquire: Callable[[str, int, SandboxRecord], None] | None = (
        None
    )
    self.last_recover_rung_by_traj: dict[str, str] = {}

  def create_sandbox(
      self, *, run_id: str, traj_id: str, attempt: int
  ) -> SandboxRecord:
    """Creates a fresh labeled sandbox with `lease_attempt == attempt`."""
    with self._lock:
      uid = uuid.uuid4().hex[:10]
      rec = SandboxRecord(
          claim_uid=uid,
          run_id=run_id,
          traj_id=traj_id,
          attempt=attempt,
          lease_attempt=attempt,
          fs_state_hash=compute_state_hash(()),
      )
      self.sandboxes[uid] = rec
      return rec

  def acquire_lease(
      self,
      claim_uid: str,
      *,
      own_attempt: int,
      check_tmux: bool = False,
  ) -> str:
    """Runs the 0-wait in-sandbox Live Takeover barrier."""
    with self._lock:
      rec = self.sandboxes.get(claim_uid)
      if rec is None or rec.status != "running":
        return "UNAVAILABLE"
      if rec.lease_attempt > own_attempt:
        return "REJECTED_HIGHER_LEASE"
      if rec.grading_tainted:
        return "TAINTED"
      if check_tmux and rec.active_tmux_jobs > 0:
        return "UNQUIESCENT_SESSION"
      rec.lease_attempt = own_attempt
      return "ACCEPTED"

  def delete_sandbox(
      self,
      claim_uid: str,
      *,
      lease_attempt: int | None,
  ) -> bool:
    """Deletes a sandbox if `lease_attempt` is valid and `>= rec.lease_attempt`."""
    with self._lock:
      rec = self.sandboxes.get(claim_uid)
      if rec is None or rec.status == "deleted":
        return False
      if lease_attempt is None:
        self.lease_bypass_deletions += 1
        return False
      if lease_attempt < rec.lease_attempt:
        self.lease_fenced_rejections += 1
        return False
      rec.status = "deleted"
      return True

  def list_sandboxes(self, *, run_id: str, traj_id: str) -> list[SandboxRecord]:
    """Consistent LIST of live sandboxes matching `(run_id, traj_id)`."""
    with self._lock:
      return [
          rec
          for rec in self.sandboxes.values()
          if rec.alive and rec.run_id == run_id and rec.traj_id == traj_id
      ]

  def active_sandbox_count(self) -> int:
    with self._lock:
      return sum(1 for rec in self.sandboxes.values() if rec.alive)

  def upload_snapshot(
      self,
      *,
      traj_id: str,
      attempt: int,
      at_step: int,
      history: Sequence[str],
      commit_manifest: bool = True,
  ) -> str | None:
    """Uploads an external snapshot; returns URI only if manifest commits."""
    uri = (
        f"{self.snapshot_root}/traj_{traj_id}/attempt_{attempt}/step_{at_step}"
    )
    rec = SnapshotRecord(
        uri=uri,
        traj_id=traj_id,
        attempt=attempt,
        at_step=at_step,
        history=list(history),
        state_hash=compute_state_hash(history),
        manifest_committed=commit_manifest,
    )
    with self._lock:
      self.snapshots[uri] = rec
    return uri if commit_manifest else None

  def fetch_snapshot(self, uri: str) -> SnapshotRecord | None:
    """Fetches a committed snapshot, returning None on NotFound or 503."""
    with self._lock:
      rec = self.snapshots.get(uri)
      if rec is None or not rec.manifest_committed or rec.fail_503:
        return None
      return rec

  def gc_own_snapshots(
      self,
      *,
      trajectory_store: store_lib.TrajectoryStore[Any],
      traj_id: str,
      own_attempt: int,
  ) -> int:
    """Deletes snapshots strictly under `attempt_{own_attempt}/` if still active."""
    latest = attempt_recovery.max_stored_attempt(trajectory_store, traj_id)
    if latest != own_attempt:
      return 0
    prefix = f"{self.snapshot_root}/traj_{traj_id}/attempt_{own_attempt}/"
    removed = 0
    with self._lock:
      for uri in list(self.snapshots):
        if uri.startswith(prefix):
          self.snapshots.pop(uri)
          self.deleted_snapshots.append(uri)
          removed += 1
    return removed


def _extract_prefix_actions(
    steps_prefix: Sequence[trajectory_lib.Step],
) -> list[str]:
  """Extracts mutating actions from a stored step prefix."""
  actions: list[str] = []
  for step in steps_prefix:
    extra = step.extra or {}
    raw = extra.get("raw_action")
    if isinstance(raw, str) and not raw.startswith("read:"):
      actions.append(raw)
  return actions


def _extract_target_hash(
    steps_prefix: Sequence[trajectory_lib.Step],
) -> str | None:
  if not steps_prefix:
    return None
  extra = steps_prefix[-1].extra or {}
  return extra.get("state_hash")


def _extract_snapshot_refs(
    steps_prefix: Sequence[trajectory_lib.Step],
) -> list[tuple[int, str]]:
  """Returns `(ordinal, snapshot_ref)` pairs sorted newest-first."""
  refs: list[tuple[int, str]] = []
  for idx, step in enumerate(steps_prefix):
    extra = step.extra or {}
    snap = extra.get("snapshot_ref")
    if isinstance(snap, str):
      refs.append((idx + 1, snap))
  return list(reversed(refs))


@registry.register_env(SIMULATED_SANDBOXED_ENV_NAME)
class SimulatedSandboxedTaskEnv(base_environment.BaseTaskEnv):
  """`BaseTaskEnv` backed by `FakeSandboxRuntime` implementing all 5 ladder rungs."""

  def __init__(
      self,
      *,
      runtime: FakeSandboxRuntime,
      run_id: str = "default",
      traj_id: str = "traj_0",
      own_attempt: int = 1,
      max_steps: int = 4,
      stateless: bool = False,
      persistent_tmux: bool = False,
      snapshot_every_turn: bool = True,
      final_reward_fn: Callable[[], float] | None = None,
      **kwargs: Any,
  ) -> None:
    super().__init__(
        task={"prompts": [f"Solve {traj_id}"]},
        max_steps=max_steps,
        final_reward_fn=final_reward_fn,
        **kwargs,
    )
    self._runtime = runtime
    self._run_id = run_id
    self._traj_id = traj_id
    self._own_attempt = own_attempt
    self._stateless = stateless
    self._persistent_tmux = persistent_tmux
    self._snapshot_every_turn = snapshot_every_turn
    self._sandbox: SandboxRecord | None = None
    self.last_recover_rung: str = "none"

  @property
  def env_handle(self) -> dict[str, Any] | None:
    return self._sandbox.to_handle() if self._sandbox is not None else None

  def _acquire_fresh(self, attempt: int) -> SandboxRecord:
    self._own_attempt = attempt
    self._sandbox = self._runtime.create_sandbox(
        run_id=self._run_id, traj_id=self._traj_id, attempt=attempt
    )
    if callable(self._runtime.on_after_acquire):
      self._runtime.on_after_acquire(self._traj_id, attempt, self._sandbox)
    return self._sandbox

  def _initial_observation(self) -> str:
    if not self._stateless and self._sandbox is None:
      self._acquire_fresh(self._own_attempt)
    return f"init:{self._traj_id}"

  def _step_impl(self, action: Any) -> base_environment.EnvStepResult:
    act = str(action)
    info: dict[str, Any] = {}
    if self._sandbox is not None:
      if not act.startswith("read:"):
        self._sandbox.history.append(act)
      self._sandbox.fs_state_hash = compute_state_hash(self._sandbox.history)
      info["state_hash"] = self._sandbox.fs_state_hash
      if self._snapshot_every_turn:
        uri = self._runtime.upload_snapshot(
            traj_id=self._traj_id,
            attempt=self._own_attempt,
            at_step=2 * self.step_count,
            history=self._sandbox.history,
        )
        if uri is not None:
          info["snapshot_ref"] = uri
    return base_environment.EnvStepResult(
        observation=f"obs_{self.step_count}",
        reward=1.0,
        done=(self.step_count >= self.max_steps),
        info=info,
    )

  def _try_live_takeover(
      self,
      env_handle: dict[str, Any] | None,
      target_hash: str | None,
      own_attempt: int,
  ) -> str:
    """Attempts Rung 2 Live Takeover; returns `'OK'`, `'SUPERSEDED'`, or `'FALLBACK'`."""
    if not env_handle or "claim_uid" not in env_handle:
      return "FALLBACK"
    uid = str(env_handle["claim_uid"])
    status = self._runtime.acquire_lease(
        uid, own_attempt=own_attempt, check_tmux=self._persistent_tmux
    )
    if status == "REJECTED_HIGHER_LEASE":
      return "SUPERSEDED"
    if status in ("TAINTED", "UNQUIESCENT_SESSION"):
      self._runtime.delete_sandbox(uid, lease_attempt=own_attempt)
      return "FALLBACK"
    if status != "ACCEPTED":
      return "FALLBACK"
    rec = self._runtime.sandboxes[uid]
    if target_hash is not None and rec.fs_state_hash != target_hash:
      self._runtime.delete_sandbox(uid, lease_attempt=own_attempt)
      return "FALLBACK"
    self._sandbox = rec
    self._own_attempt = own_attempt
    return "OK"

  def _try_snapshot_or_replay(
      self,
      steps_prefix: Sequence[trajectory_lib.Step],
      target_hash: str | None,
      own_attempt: int,
  ) -> str | None:
    """Attempts Rung 3 Snapshot Restore + Tail Replay, then Rung 4 Full Replay."""
    actions = _extract_prefix_actions(steps_prefix)
    # Rung 3: Snapshot Restore + Tail Replay.
    for _, uri in _extract_snapshot_refs(steps_prefix):
      snap = self._runtime.fetch_snapshot(uri)
      if snap is None:
        continue
      sb = self._acquire_fresh(own_attempt)
      sb.history = list(snap.history) + actions[len(snap.history) :]
      sb.fs_state_hash = (
          "corrupt_hash"
          if snap.corrupt_hash
          else compute_state_hash(sb.history)
      )
      if target_hash is None or sb.fs_state_hash == target_hash:
        return "snapshot_restore"
      self._runtime.delete_sandbox(sb.claim_uid, lease_attempt=own_attempt)
      self._sandbox = None
    # Rung 4: Full Action Replay.
    if actions:
      sb = self._acquire_fresh(own_attempt)
      sb.history = list(actions)
      sb.fs_state_hash = (
          "diverged_replay"
          if self._runtime.non_deterministic_replay
          else compute_state_hash(sb.history)
      )
      if target_hash is None or sb.fs_state_hash == target_hash:
        return "action_replay"
      self._runtime.delete_sandbox(sb.claim_uid, lease_attempt=own_attempt)
      self._sandbox = None
    return None

  def _record_rung(self, rung: str) -> None:
    self.last_recover_rung = rung
    self._runtime.last_recover_rung_by_traj[self._traj_id] = rung

  def recover(
      self,
      *,
      env_handle: dict[str, Any] | None,
      steps_prefix: Sequence[trajectory_lib.Step],
      own_attempt: int,
  ) -> base_environment.RecoverResult:
    """Walks all 5 hashed recovery ladder rungs with 0-wait barriers."""
    self._own_attempt = own_attempt
    if not steps_prefix:
      if not self._stateless:
        self._acquire_fresh(own_attempt)
      self._record_rung("clean_reset")
      return base_environment.RecoverResult(
          outcome=base_environment.RecoveryOutcome.CLEAN_RESET,
          keep_steps=0,
          env_handle=self.env_handle,
          rung="clean_reset",
      )
    if self._stateless:
      self.step_count = (len(steps_prefix) - 1) // 2
      self._record_rung("stateless")
      return base_environment.RecoverResult(
          outcome=base_environment.RecoveryOutcome.RECOVERED,
          keep_steps=len(steps_prefix),
          env_handle=None,
          rung="stateless",
      )
    target_hash = _extract_target_hash(steps_prefix)
    takeover = self._try_live_takeover(env_handle, target_hash, own_attempt)
    if takeover == "SUPERSEDED":
      self._record_rung("superseded")
      return base_environment.RecoverResult(
          outcome=base_environment.RecoveryOutcome.SUPERSEDED,
          keep_steps=0,
          rung="live_takeover",
      )
    if takeover == "OK":
      self.step_count = (len(steps_prefix) - 1) // 2
      self._record_rung("live_takeover")
      return base_environment.RecoverResult(
          outcome=base_environment.RecoveryOutcome.RECOVERED,
          keep_steps=len(steps_prefix),
          env_handle=self.env_handle,
          rung="live_takeover",
      )
    rung = self._try_snapshot_or_replay(steps_prefix, target_hash, own_attempt)
    if rung is not None:
      self.step_count = (len(steps_prefix) - 1) // 2
      self._record_rung(rung)
      return base_environment.RecoverResult(
          outcome=base_environment.RecoveryOutcome.RECOVERED,
          keep_steps=len(steps_prefix),
          env_handle=self.env_handle,
          rung=rung,
      )
    # Rung 5: Clean Reset.
    self._acquire_fresh(own_attempt)
    self._record_rung("clean_reset")
    return base_environment.RecoverResult(
        outcome=base_environment.RecoveryOutcome.CLEAN_RESET,
        keep_steps=0,
        env_handle=self.env_handle,
        rung="clean_reset",
    )

  def sweep_stale_sandboxes(
      self,
      *,
      own_attempt: int,
      own_env_handle: dict[str, Any] | None,
  ) -> int:
    """Consistent LIST + lease-guarded delete of older sandboxes (self-excluded)."""
    own_uid = (own_env_handle or {}).get("claim_uid")
    deleted = 0
    for rec in self._runtime.list_sandboxes(
        run_id=self._run_id, traj_id=self._traj_id
    ):
      if rec.claim_uid == own_uid:
        continue
      if rec.attempt < own_attempt:
        if self._runtime.delete_sandbox(
            rec.claim_uid, lease_attempt=own_attempt
        ):
          deleted += 1
    return deleted

  def close(self) -> None:
    if self._sandbox is not None:
      self._runtime.delete_sandbox(
          self._sandbox.claim_uid, lease_attempt=self._own_attempt
      )
      self._sandbox = None
