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

from concurrent import futures
import threading
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from tunix.trajectory import client as trajectory_client
from tunix.trajectory import in_memory_store
from tunix.trajectory import store_testing
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types


class InMemoryTrajectoryReaderTest(store_testing.TrajectoryReaderTestCase):
  """Contract tests for InMemoryTrajectoryStore's TrajectoryReader implementation."""

  def _create_reader(
      self,
      initial_data: (
          list[
              tuple[
                  trajectory_lib.TrajectoryMetadata, list[trajectory_lib.Step]
              ]
          ]
          | None
      ) = None,
  ) -> trajectory_client.TrajectoryReader:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    if initial_data:
      for meta, steps in initial_data:
        if not steps:
          mem_store.update_metadata(meta)
        for step in steps:
          mem_store.add_step(step, meta)
      mem_store.flush()
    return mem_store


class InMemoryTrajectoryWriterTest(store_testing.TrajectoryWriterTestCase):
  """Contract tests for InMemoryTrajectoryStore's TrajectoryWriter implementation."""

  def _create_reader_and_writer(
      self,
  ) -> tuple[
      trajectory_client.TrajectoryReader, trajectory_client.TrajectoryWriter
  ]:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    return mem_store, mem_store

  def test_update_metadata(self) -> None:
    """Verifies that updating metadata in-memory updates the stored metadata."""
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta = trajectory_lib.TrajectoryMetadata(
        trajectory_id="t1",
        agent=trajectory_lib.Agent(name="a1", version="1.0"),
        extra={"status": "RUNNING"},
    )
    step = trajectory_lib.Step(
        step_id=1, source=trajectory_lib.Source.AGENT, message="m1"
    )
    mem_store.add_step(step, meta)
    meta.extra["status"] = "SUCCEEDED"
    mem_store.update_metadata(meta)
    read_meta = mem_store.get_trajectories_metadata()["t1"]
    self.assertEqual(read_meta.extra["status"], "SUCCEEDED")

  def test_metadata_mutation_isolation(self) -> None:
    """Verifies that mutating returned metadata does not alter internal store state."""
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta = trajectory_lib.TrajectoryMetadata(
        trajectory_id="iso_1",
        agent=trajectory_lib.Agent(name="a1", version="1.0"),
        notes="initial notes",
        extra={"count": 1},
    )
    step = trajectory_lib.Step(
        step_id=1, source=trajectory_lib.Source.AGENT, message="m1"
    )
    mem_store.add_step(step, meta)

    # Caller mutates the returned metadata
    read_meta = mem_store.get_trajectories_metadata()["iso_1"]
    read_meta.notes = "mutated notes"
    read_meta.extra["count"] = 99

    # Re-reading from store should still reflect original state
    stored_meta = mem_store.get_trajectories_metadata()["iso_1"]
    self.assertEqual(stored_meta.notes, "initial notes")
    self.assertEqual(stored_meta.extra["count"], 1)

  def test_metrics_mutation_isolation(self) -> None:
    """Verifies that mutating returned metrics does not alter internal store state."""
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    metrics = trajectory_lib.TrajectoryMetrics(extra={"tags": ["a", "b"]})
    mem_store.update_metrics("t1", metrics)

    retrieved = mem_store.get_trajectories_metrics(["t1"])["t1"]
    self.assertIsNotNone(retrieved.extra)
    retrieved.extra["tags"].append("c")

    re_read = mem_store.get_trajectories_metrics(["t1"])["t1"]
    self.assertEqual(re_read.extra["tags"], ["a", "b"])

  def test_add_step_when_caller_mutates_step_preserves_stored_step(
      self,
  ) -> None:
    """Verifies mutating input step after add_step keeps stored step intact."""
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta = trajectory_lib.TrajectoryMetadata(
        trajectory_id="step_iso_1",
        agent=trajectory_lib.Agent(name="a1", version="1.0"),
    )
    step = trajectory_lib.Step(
        step_id=1,
        source=trajectory_lib.Source.AGENT,
        message="initial message",
        extra={"nested": ["v1"]},
    )

    mem_store.add_step(step, meta)
    step.message = "mutated message"
    assert step.extra is not None
    step.extra["nested"].append("v2")

    stored_traj = mem_store.get_trajectories(["step_iso_1"])["step_iso_1"]
    self.assertEqual(stored_traj.steps[0].message, "initial message")
    self.assertEqual(stored_traj.steps[0].extra, {"nested": ["v1"]})


class InMemoryTrajectoryStoreMetadataClsTest(
    store_testing.TrajectoryStoreMetadataClsTestCase
):
  """Contract tests for InMemoryTrajectoryStore metadata_cls handling."""

  def _create_store(self) -> trajectory_client.TrajectoryStore[Any]:
    return in_memory_store.InMemoryTrajectoryStore()


class InMemoryTrajectoryStoreConfigTest(
    store_testing.TrajectoryStoreConfigTestCase
):
  """Config contract tests for InMemoryTrajectoryStore."""

  def _create_config(self) -> dict[str, Any]:
    return {
        "backend": "memory",
    }


def _make_tunix_meta(
    traj_id: str,
    attempt: int = 1,
    status: str = "RUNNING",
    prompt_id: str | None = None,
) -> trajectory_types.TunixTrajectoryMetadata:
  return trajectory_types.TunixTrajectoryMetadata(
      trajectory_id=traj_id,
      attempt=attempt,
      prompt_id=prompt_id,
      agent=trajectory_lib.Agent(name="a", version="1"),
      status=status,
  )


def _make_tunix_step(
    step_id: int, label: str, *, policy_version: int | None = None
) -> trajectory_lib.Step:
  if step_id == 0:
    return trajectory_types.TunixEnvStep(
        step_id=0, source=trajectory_lib.Source.USER, message=label
    )
  if step_id % 2 == 1:
    return trajectory_types.TunixAgentStep(
        step_id=step_id,
        source=trajectory_lib.Source.AGENT,
        message=label,
        policy_version=policy_version,
    )
  return trajectory_types.TunixEnvStep(
      step_id=step_id, source=trajectory_lib.Source.SYSTEM, message=label
  )


class PerAttemptInMemoryStoreTest(parameterized.TestCase):
  """Tests per-attempt caps, orch_epoch, atomic collision, and error paths."""

  def test_allocate_orch_epoch_empty_legacy_and_concurrent(self) -> None:
    empty_store = in_memory_store.InMemoryTrajectoryStore()
    self.assertIsNone(empty_store.get_latest_orch_epoch("run1"))
    barrier = threading.Barrier(4)

    def _alloc(_: int) -> int:
      barrier.wait()
      return empty_store.allocate_orch_epoch("run1")

    with futures.ThreadPoolExecutor(max_workers=4) as pool:
      epochs = sorted(pool.map(_alloc, range(4)))
    self.assertEqual(epochs, [0, 1, 2, 3])
    self.assertEqual(empty_store.get_latest_orch_epoch("run1"), 3)
    self.assertIsNone(empty_store.get_latest_orch_epoch("other_run"))
    with self.assertRaisesRegex(ValueError, "bound to run_id='run1'"):
      empty_store.allocate_orch_epoch("other_run")

    legacy_store = in_memory_store.InMemoryTrajectoryStore()
    legacy_store.update_metadata(_make_tunix_meta("t_legacy", attempt=1))
    self.assertEqual(legacy_store.allocate_orch_epoch("run_legacy"), 1)
    self.assertEqual(legacy_store.allocate_orch_epoch("run_legacy"), 2)

  def test_resume_attempt_atomic_collision_under_concurrency(self) -> None:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta1 = _make_tunix_meta("t_col", attempt=1)
    for sid in range(3):
      mem_store.add_step(_make_tunix_step(sid, f"a1_s{sid}"), meta1)
    barrier = threading.Barrier(4)

    def _try_resume(_: int) -> str:
      barrier.wait()
      try:
        mem_store.resume_attempt(
            _make_tunix_meta("t_col", attempt=2),
            parent_attempt=1,
            keep_steps=3,
        )
        return "ok"
      except trajectory_client.AttemptCollisionError:
        return "collision"

    with futures.ThreadPoolExecutor(max_workers=4) as pool:
      outcomes = list(pool.map(_try_resume, range(4)))
    self.assertEqual(outcomes.count("ok"), 1)
    self.assertEqual(outcomes.count("collision"), 3)

  def test_toctou_parent_hijack_and_mtime_inversion(self) -> None:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta1 = _make_tunix_meta("t_race", attempt=1)
    for sid in range(5):
      mem_store.add_step(_make_tunix_step(sid, f"a1_s{sid}"), meta1)

    # Attempt 2 flushes clean-reset 7 steps BEFORE attempt 3 commits,
    # and finishes AFTER attempt 3 finishes (mtime inversion).
    meta2 = _make_tunix_meta("t_race", attempt=2)
    mem_store.resume_attempt(meta2, parent_attempt=None, keep_steps=0)
    for sid in range(7):
      mem_store.add_step(_make_tunix_step(sid, f"a2_s{sid}"), meta2)

    meta3 = _make_tunix_meta("t_race", attempt=3, status="SUCCEEDED")
    mem_store.resume_attempt(meta3, parent_attempt=1, keep_steps=5)
    mem_store.add_step(_make_tunix_step(5, "a3_s5"), meta3)
    mem_store.add_step(_make_tunix_step(6, "a3_s6"), meta3)

    # Zombie attempt 2 completes later; highest integer attempt (3) still wins.
    mem_store.update_metadata(
        _make_tunix_meta("t_race", attempt=2, status="SUCCEEDED")
    )

    self.assertEqual(mem_store.get_attempt_ids("t_race"), [1, 2, 3])
    self.assertEqual(mem_store.get_attempt_caps("t_race", 3), [(1, 5)])
    latest = mem_store.get_trajectories(["t_race"])["t_race"]
    self.assertEqual(latest.attempt, 3)
    self.assertEqual(
        [s.message for s in latest.steps],
        ["a1_s0", "a1_s1", "a1_s2", "a1_s3", "a1_s4", "a3_s5", "a3_s6"],
    )
    # Historical attempt 2 remains inspectable by attempt=.
    hist2 = mem_store.get_trajectories(["t_race"], attempt=2)["t_race"]
    self.assertEqual(hist2.attempt, 2)
    self.assertEqual(
        [s.message for s in hist2.steps], [f"a2_s{i}" for i in range(7)]
    )

  def test_multihop_caps_zero_step_collapse_stray_mask_and_clean_reset(
      self,
  ) -> None:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta1 = _make_tunix_meta("t_chain", attempt=1)
    for sid in range(5):
      mem_store.add_step(_make_tunix_step(sid, f"a1_s{sid}"), meta1)

    # Attempt 2 inherits 5 steps from 1 and writes 0 own steps.
    mem_store.resume_attempt(
        _make_tunix_meta("t_chain", attempt=2), parent_attempt=1, keep_steps=5
    )
    self.assertEqual(mem_store.get_attempt_caps("t_chain", 2), [(1, 5)])

    # Attempt 3 resumes from 0-step attempt 2 (collapses 2), writes 4 steps +
    # a stray 10th step (step_id=9).
    meta3 = _make_tunix_meta("t_chain", attempt=3)
    mem_store.resume_attempt(meta3, parent_attempt=2, keep_steps=5)
    self.assertEqual(mem_store.get_attempt_caps("t_chain", 3), [(1, 5)])
    for sid in range(5, 10):
      mem_store.add_step(_make_tunix_step(sid, f"a3_s{sid}"), meta3)

    # Attempt 1_000_001 resumes from 3 with keep_steps=9, masking stray step 9.
    meta4 = _make_tunix_meta("t_chain", attempt=1_000_001, status="SUCCEEDED")
    mem_store.resume_attempt(meta4, parent_attempt=3, keep_steps=9)
    self.assertEqual(
        mem_store.get_attempt_caps("t_chain", 1_000_001), [(1, 5), (3, 9)]
    )
    for sid in range(9, 12):
      mem_store.add_step(_make_tunix_step(sid, f"a4_s{sid}"), meta4)

    traj = mem_store.get_trajectories(["t_chain"])["t_chain"]
    self.assertEqual(
        [s.message for s in traj.steps],
        [
            "a1_s0",
            "a1_s1",
            "a1_s2",
            "a1_s3",
            "a1_s4",
            "a3_s5",
            "a3_s6",
            "a3_s7",
            "a3_s8",
            "a4_s9",
            "a4_s10",
            "a4_s11",
        ],
    )

    # Clean reset (caps=[]) with 0 steps never resurrects attempt 1.
    meta_c1 = _make_tunix_meta("t_clean", attempt=1)
    for sid in range(5):
      mem_store.add_step(_make_tunix_step(sid, f"c1_s{sid}"), meta_c1)
    mem_store.resume_attempt(
        _make_tunix_meta("t_clean", attempt=2),
        parent_attempt=None,
        keep_steps=0,
    )
    self.assertEqual(mem_store.get_attempt_caps("t_clean", 2), [])
    clean_traj = mem_store.get_trajectories(["t_clean"], strict=False)[
        "t_clean"
    ]
    self.assertEqual(clean_traj.attempt, 2)
    self.assertEmpty(clean_traj.steps)

  def test_encode_and_decode_attempt_bijection_and_overflow_guard(self) -> None:
    self.assertEqual(trajectory_client.encode_attempt(0, 0), 1)
    self.assertEqual(trajectory_client.decode_attempt(1), (0, 0))
    self.assertEqual(trajectory_client.encode_attempt(0, 1), 2)
    self.assertEqual(trajectory_client.decode_attempt(2), (0, 1))
    max_rollout = trajectory_client.ATTEMPT_EPOCH_RADIX - 1
    self.assertEqual(
        trajectory_client.encode_attempt(0, max_rollout),
        trajectory_client.ATTEMPT_EPOCH_RADIX,
    )
    self.assertEqual(
        trajectory_client.decode_attempt(trajectory_client.ATTEMPT_EPOCH_RADIX),
        (0, max_rollout),
    )
    self.assertEqual(
        trajectory_client.encode_attempt(1, 0),
        trajectory_client.ATTEMPT_EPOCH_RADIX + 1,
    )
    self.assertEqual(
        trajectory_client.decode_attempt(
            trajectory_client.ATTEMPT_EPOCH_RADIX + 1
        ),
        (1, 0),
    )

    # Overflow guard: rollout_attempt == ATTEMPT_EPOCH_RADIX cannot spill into
    # orch_epoch + 1.
    with self.assertRaises(ValueError):
      trajectory_client.encode_attempt(0, trajectory_client.ATTEMPT_EPOCH_RADIX)
    with self.assertRaises(ValueError):
      trajectory_client.encode_attempt(-1, 0)
    with self.assertRaises(ValueError):
      trajectory_client.encode_attempt(0, -1)
    with self.assertRaises(ValueError):
      trajectory_client.encode_attempt(trajectory_client.ORCH_EPOCH_LIMIT, 0)
    max_attempt = trajectory_client.encode_attempt(
        trajectory_client.ORCH_EPOCH_LIMIT - 1, max_rollout
    )
    self.assertEqual(
        trajectory_client.decode_attempt(max_attempt),
        (trajectory_client.ORCH_EPOCH_LIMIT - 1, max_rollout),
    )
    with self.assertRaises(ValueError):
      trajectory_client.decode_attempt(max_attempt + 1)
    with self.assertRaises(TypeError):
      trajectory_client.encode_attempt(True, 0)  # pyrefly: ignore[bad-argument-type]
    with self.assertRaisesRegex(TypeError, r"orch_epoch must be an int"):
      # Intentionally pass float to verify runtime type validation.
      trajectory_client.encode_attempt(1.5, 0)  # pyrefly: ignore[bad-argument-type]
    with self.assertRaisesRegex(TypeError, r"attempt must be an int"):
      # Intentionally pass float to verify runtime type validation.
      trajectory_client.decode_attempt(1.5)  # pyrefly: ignore[bad-argument-type]
    with self.assertRaises(ValueError):
      trajectory_client.decode_attempt(0)

  def test_step_policy_version_bounds_and_active_written_query(self) -> None:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta_a = _make_tunix_meta("traj_p0_g0", attempt=1, prompt_id="p0")
    mem_store.add_step(_make_tunix_step(0, "u0"), meta_a)
    mem_store.add_step(_make_tunix_step(1, "a0", policy_version=2), meta_a)
    mem_store.add_step(_make_tunix_step(2, "e0"), meta_a)
    mem_store.add_step(_make_tunix_step(3, "a1", policy_version=4), meta_a)

    # Even without terminal update_metadata, crashed RUNNING trajectory tracks
    # exact step_min/max_policy_version in O(1) metadata.
    active = mem_store.get_active_written_trajectories()
    self.assertEqual(active["traj_p0_g0"].step_min_policy_version, 2)
    self.assertEqual(active["traj_p0_g0"].step_max_policy_version, 4)

    # Resumed attempt inherits bounds strictly from kept prefix steps
    # (truncating step 3 pv=4 leaves bounds [2, 2]).
    meta_a2 = _make_tunix_meta("traj_p0_g0", attempt=2, prompt_id="p0")
    mem_store.resume_attempt(meta_a2, parent_attempt=1, keep_steps=3)
    resumed_meta = mem_store.get_trajectories_metadata(["traj_p0_g0"])[
        "traj_p0_g0"
    ]
    self.assertEqual(resumed_meta.step_min_policy_version, 2)
    self.assertEqual(resumed_meta.step_max_policy_version, 2)

    # Exclusion filters omit committed/dropped prompt_ids and traj_ids, and
    # run_id mismatches against a bound store return empty.
    mem_store.allocate_orch_epoch("run_x")
    mem_store.update_metadata(
        _make_tunix_meta(
            "traj_p1_g0", attempt=1, status="SUCCEEDED", prompt_id="p1"
        )
    )
    mem_store.update_metadata(
        _make_tunix_meta(
            "traj_p2_g0", attempt=1, status="RUNNING", prompt_id="p2"
        )
    )
    filtered = mem_store.get_active_written_trajectories(
        run_id="run_x",
        exclude_prompt_ids={"p1"},
        exclude_traj_ids={"traj_p2_g0"},
    )
    self.assertEqual(list(filtered.keys()), ["traj_p0_g0"])
    self.assertEqual(
        mem_store.get_active_written_trajectories(run_id="other_run"), {}
    )

  def test_resume_attempt_resets_stale_step_policy_version_bounds(self) -> None:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta1 = _make_tunix_meta("traj_stale_bounds", attempt=1, prompt_id="p0")
    mem_store.add_step(_make_tunix_step(0, "u0"), meta1)
    mem_store.add_step(_make_tunix_step(1, "a0", policy_version=2), meta1)
    mem_store.add_step(_make_tunix_step(2, "e0"), meta1)
    mem_store.add_step(_make_tunix_step(3, "a1", policy_version=5), meta1)

    prior_meta = mem_store.get_trajectories_metadata(["traj_stale_bounds"])[
        "traj_stale_bounds"
    ]
    self.assertEqual(prior_meta.step_min_policy_version, 2)
    self.assertEqual(prior_meta.step_max_policy_version, 5)

    # Truncated resume cloning prior metadata drops discarded step pv=5, and
    # subsequent update_metadata/add_step with the same stale caller object
    # never re-introduces pv=5.
    truncated_meta = prior_meta.model_copy(update={"attempt": 2})
    mem_store.resume_attempt(truncated_meta, parent_attempt=1, keep_steps=3)
    mem_store.update_metadata(truncated_meta)
    mem_store.add_step(
        _make_tunix_step(3, "a1_same", policy_version=2), truncated_meta
    )
    resumed_trunc = mem_store.get_trajectories_metadata(["traj_stale_bounds"])[
        "traj_stale_bounds"
    ]
    self.assertEqual(resumed_trunc.step_min_policy_version, 2)
    self.assertEqual(resumed_trunc.step_max_policy_version, 2)

    # Clean reset cloning prior metadata clears step policy-version bounds,
    # even when the caller reuses the stale metadata object on update_metadata
    # and add_step.
    clean_meta = prior_meta.model_copy(update={"attempt": 3})
    mem_store.resume_attempt(clean_meta, parent_attempt=None, keep_steps=0)
    mem_store.update_metadata(clean_meta)
    mem_store.add_step(_make_tunix_step(0, "u0_clean"), clean_meta)
    resumed_clean = mem_store.get_trajectories_metadata(["traj_stale_bounds"])[
        "traj_stale_bounds"
    ]
    self.assertIsNone(resumed_clean.step_min_policy_version)
    self.assertIsNone(resumed_clean.step_max_policy_version)

  def test_resume_attempt_concurrent_metadata_type_binding(self) -> None:
    def _call(
        target_store: in_memory_store.InMemoryTrajectoryStore[Any],
        start_barrier: threading.Barrier,
        meta: trajectory_lib.TrajectoryMetadata,
    ) -> str:
      start_barrier.wait()
      try:
        target_store.resume_attempt(meta, parent_attempt=None, keep_steps=0)
        return "ok"
      except TypeError:
        return "type_error"

    for i in range(10):
      mem_store: in_memory_store.InMemoryTrajectoryStore[Any] = (
          in_memory_store.InMemoryTrajectoryStore()
      )
      barrier = threading.Barrier(2)
      base_meta = trajectory_lib.TrajectoryMetadata(
          trajectory_id=f"t_base_{i}",
          attempt=1,
          agent=trajectory_lib.Agent(name="a", version="1"),
      )
      tunix_meta = _make_tunix_meta(f"t_tunix_{i}", attempt=1)

      with futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_call, mem_store, barrier, base_meta)
        f2 = pool.submit(_call, mem_store, barrier, tunix_meta)
        outcomes = sorted((f1.result(), f2.result()))
      self.assertEqual(outcomes, ["ok", "type_error"])
      self.assertLen(mem_store.get_trajectories_metadata(), 1)

  @parameterized.named_parameters(
      (
          "missing_parent_nonzero",
          2,
          1,
          3,
          trajectory_client.TrajectoryNotFoundError,
      ),
      (
          "missing_parent_zero",
          2,
          1,
          0,
          trajectory_client.TrajectoryNotFoundError,
      ),
      ("parent_ge_attempt", 1, 1, 0, ValueError),
      ("parent_gt_attempt", 1, 2, 0, ValueError),
      ("none_parent_positive_keep", 2, None, 1, ValueError),
      ("negative_keep_steps", 2, 1, -1, ValueError),
      ("bool_keep_steps", 2, 1, True, ValueError),
      (
          "overflow_metadata_attempt",
          trajectory_client.ORCH_EPOCH_LIMIT
          * trajectory_client.ATTEMPT_EPOCH_RADIX
          + 1,
          None,
          0,
          ValueError,
      ),
      ("zero_parent_attempt", 2, 0, 0, ValueError),
      ("bool_parent_attempt", 2, True, 0, TypeError),
  )
  def test_resume_attempt_rejects_invalid_inputs_without_ghost_key(
      self,
      attempt: int,
      parent_attempt: int | None,
      keep_steps: Any,
      expected_exc: type[Exception],
  ) -> None:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    with self.assertRaises(expected_exc):
      mem_store.resume_attempt(
          _make_tunix_meta("t_ghost", attempt=attempt),
          parent_attempt=parent_attempt,
          keep_steps=keep_steps,
      )
    self.assertEqual(mem_store.get_attempt_ids("t_ghost"), [])
    self.assertEqual(mem_store.get_trajectories_metadata(), {})
    self.assertNotIn("t_ghost", mem_store._metadata_by_attempt)

  def test_resume_attempt_rejects_over_keep_parent_gap_and_prefix_overwrite(
      self,
  ) -> None:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta1 = _make_tunix_meta("t_val", attempt=1)
    mem_store.add_step(_make_tunix_step(0, "u0"), meta1)
    mem_store.add_step(_make_tunix_step(1, "a0", policy_version=2), meta1)
    mem_store.add_step(_make_tunix_step(2, "e0"), meta1)

    # Over-keep (including huge keep_steps) fails fast in O(1).
    for bad_keep in (5, 10**9):
      with self.assertRaisesRegex(ValueError, "missing step ordinals"):
        mem_store.resume_attempt(
            _make_tunix_meta("t_val", attempt=2),
            parent_attempt=1,
            keep_steps=bad_keep,
        )
    self.assertEqual(mem_store.get_attempt_ids("t_val"), [1])

    # Parent with step gap {0, 2, 3} (ordinals {1, 3, 4}: count == 3 passes
    # the O(1) length check) still fails the exact missing-ordinal scan.
    meta_gap = _make_tunix_meta("t_gap", attempt=1)
    mem_store.add_step(_make_tunix_step(0, "u0"), meta_gap)
    mem_store.add_step(_make_tunix_step(2, "e0"), meta_gap)
    mem_store.add_step(_make_tunix_step(3, "a1"), meta_gap)
    with self.assertRaisesRegex(ValueError, r"missing step ordinals \[2\]"):
      mem_store.resume_attempt(
          _make_tunix_meta("t_gap", attempt=2),
          parent_attempt=1,
          keep_steps=3,
      )

    # Valid resume followed by write inside frozen prefix (both strictly inside
    # and at exact boundary ordinal == last_cap) raises ValueError without
    # widening step policy-version bounds.
    meta2 = _make_tunix_meta("t_val", attempt=2)
    mem_store.resume_attempt(meta2, parent_attempt=1, keep_steps=3)
    for blocked_sid in (1, 2):
      with self.assertRaisesRegex(ValueError, "frozen ancestor prefix"):
        mem_store.add_step(
            _make_tunix_step(blocked_sid, "overwrite", policy_version=9), meta2
        )
    # Zombie write overwriting an ancestor step pinned in attempt 2's frozen
    # prefix is rejected, while writing beyond the pinned cap still succeeds
    # without altering attempt 2.
    for pinned_sid in (1, 2):
      with self.assertRaisesRegex(ValueError, "descendant frozen prefix"):
        mem_store.add_step(
            _make_tunix_step(pinned_sid, "zombie_mutate", policy_version=9),
            meta1,
        )
    mem_store.add_step(
        _make_tunix_step(3, "a1_tail_unpinned", policy_version=8), meta1
    )
    meta2_read = mem_store.get_trajectories_metadata(["t_val"])["t_val"]
    self.assertEqual(meta2_read.step_min_policy_version, 2)
    self.assertEqual(meta2_read.step_max_policy_version, 2)
    traj2 = mem_store.get_trajectories(["t_val"])["t_val"]
    self.assertEqual([s.message for s in traj2.steps], ["u0", "a0", "e0"])

  def test_resume_attempt_one_indexed_atif_steps_under_tunix_metadata(
      self,
  ) -> None:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta1 = _make_tunix_meta("t_atif", attempt=1)
    mem_store.add_step(
        trajectory_lib.Step(
            step_id=1, source=trajectory_lib.Source.USER, message="u1"
        ),
        meta1,
    )
    mem_store.add_step(
        trajectory_lib.Step(
            step_id=2, source=trajectory_lib.Source.AGENT, message="a1"
        ),
        meta1,
    )
    meta2 = _make_tunix_meta("t_atif", attempt=2)
    mem_store.resume_attempt(meta2, parent_attempt=1, keep_steps=2)
    mem_store.add_step(
        trajectory_lib.Step(
            step_id=3, source=trajectory_lib.Source.SYSTEM, message="e1"
        ),
        meta2,
    )
    traj = mem_store.get_trajectories(["t_atif"])["t_atif"]
    self.assertEqual([s.message for s in traj.steps], ["u1", "a1", "e1"])

    # 0-indexed Tunix step and 1-indexed ATIF step share 1-based ordinal key
    # within an unpinned attempt and deduplicate rather than colliding.
    meta_dedup = _make_tunix_meta("t_ord_dedup", attempt=1)
    mem_store.add_step(_make_tunix_step(0, "tunix_u0"), meta_dedup)
    mem_store.add_step(
        trajectory_lib.Step(
            step_id=1, source=trajectory_lib.Source.USER, message="atif_u1"
        ),
        meta_dedup,
    )
    dedup_traj = mem_store.get_trajectories(["t_ord_dedup"])["t_ord_dedup"]
    self.assertEqual([s.message for s in dedup_traj.steps], ["atif_u1"])

  def test_add_step_overwrite_recomputes_step_policy_version_bounds(
      self,
  ) -> None:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta = _make_tunix_meta("t_ow_bounds", attempt=1)
    mem_store.add_step(_make_tunix_step(0, "u0"), meta)
    mem_store.add_step(_make_tunix_step(1, "a0", policy_version=2), meta)
    mem_store.add_step(_make_tunix_step(2, "e0"), meta)
    mem_store.add_step(_make_tunix_step(3, "a1", policy_version=7), meta)
    read = mem_store.get_trajectories_metadata(["t_ow_bounds"])["t_ow_bounds"]
    self.assertEqual(
        (read.step_min_policy_version, read.step_max_policy_version), (2, 7)
    )

    # Overwriting extremum step with narrower policy_version shrinks max bound.
    mem_store.add_step(_make_tunix_step(3, "a1_narrow", policy_version=4), meta)
    read = mem_store.get_trajectories_metadata(["t_ow_bounds"])["t_ow_bounds"]
    self.assertEqual(
        (read.step_min_policy_version, read.step_max_policy_version), (2, 4)
    )

    # Overwriting with None drops that step from bounds; overwriting the last
    # remaining agent step with a non-agent step clears both bounds to None.
    mem_store.add_step(
        _make_tunix_step(3, "a1_none", policy_version=None), meta
    )
    read = mem_store.get_trajectories_metadata(["t_ow_bounds"])["t_ow_bounds"]
    self.assertEqual(
        (read.step_min_policy_version, read.step_max_policy_version), (2, 2)
    )
    mem_store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=1, source=trajectory_lib.Source.SYSTEM, message="env_sub"
        ),
        meta,
    )
    read = mem_store.get_trajectories_metadata(["t_ow_bounds"])["t_ow_bounds"]
    self.assertEqual(
        (read.step_min_policy_version, read.step_max_policy_version),
        (None, None),
    )

  def test_attempt_validation_missing_attempt_and_empty_metrics_merge(
      self,
  ) -> None:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta1 = _make_tunix_meta("t_edge", attempt=1)
    mem_store.add_step(_make_tunix_step(0, "u0"), meta1)

    # Invalid attempt= arguments fail loud on read paths.
    with self.assertRaises(TypeError):
      mem_store.get_trajectories(["t_edge"], attempt=True)  # pyrefly: ignore[bad-argument-type]
    with self.assertRaises(ValueError):
      mem_store.get_trajectories(["t_edge"], attempt=0)
    with self.assertRaises(ValueError):
      mem_store.get_trajectories(["t_edge"], attempt=-1)
    with self.assertRaises(ValueError):
      mem_store.get_attempt_caps("t_edge", 0)

    # Requesting a non-existent valid attempt returns missing.
    self.assertEqual(
        mem_store.get_trajectories(["t_edge"], attempt=99, ignore_missing=True),
        {},
    )
    with self.assertRaises(trajectory_client.TrajectoryNotFoundError):
      mem_store.get_trajectories(["t_edge"], attempt=99)

    # Merging two TrajectoryMetrics(extra=None) preserves extra=None.
    mem_store.update_metrics("t_edge", trajectory_lib.TrajectoryMetrics())
    mem_store.update_metrics("t_edge", trajectory_lib.TrajectoryMetrics())
    self.assertIsNone(
        mem_store.get_trajectories_metrics(["t_edge"])["t_edge"].extra
    )

  def test_corrupt_highest_attempt_fallback_keeps_metadata_and_reads_consistent(
      self,
  ) -> None:
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta1 = _make_tunix_meta("t_corrupt_fb", attempt=1)
    mem_store.add_step(_make_tunix_step(0, "u0"), meta1)

    # Inject corrupt highest-attempt metadata (modeling crash-torn metadata).
    corrupt_entry: Any = "CORRUPT_JSON"
    mem_store._metadata_by_attempt["t_corrupt_fb"][5] = corrupt_entry

    # `get_attempt_ids` still sees attempt 5 for attempt fencing, while both
    # metadata and trajectory reads fall back consistently to attempt 1.
    self.assertEqual(mem_store.get_attempt_ids("t_corrupt_fb"), [1, 5])
    self.assertEqual(
        mem_store.get_trajectories_metadata(["t_corrupt_fb"])[
            "t_corrupt_fb"
        ].attempt,
        1,
    )
    self.assertEqual(
        mem_store.get_trajectories(["t_corrupt_fb"], strict=False)[
            "t_corrupt_fb"
        ].attempt,
        1,
    )
    self.assertEqual(
        mem_store.get_trajectories(
            ["t_corrupt_fb"], attempt=5, ignore_missing=True
        ),
        {},
    )
    # When all stored attempts are corrupt, both readers treat it as missing.
    mem_store._metadata_by_attempt["t_all_corrupt"][1] = corrupt_entry
    self.assertEqual(
        mem_store.get_trajectories_metadata(
            ["t_all_corrupt"], ignore_missing=True
        ),
        {},
    )
    self.assertEqual(
        mem_store.get_trajectories(
            ["t_all_corrupt"], strict=False, ignore_missing=True
        ),
        {},
    )

  def test_non_tunix_zero_indexed_subclass_resume_and_prompt_id_filter(
      self,
  ) -> None:
    """Verifies schema-agnostic step ordinals and prompt_id filtering."""
    mem_store = in_memory_store.InMemoryTrajectoryStore()
    meta_a1 = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="t_custom_ft",
        attempt=1,
        prompt_id="p_keep",
        agent=trajectory_lib.Agent(name="custom", version="1"),
    )
    meta_excluded = trajectory_testing.CustomTrajectoryMetadata(
        trajectory_id="t_custom_excl",
        attempt=1,
        prompt_id="p_excl",
        agent=trajectory_lib.Agent(name="custom", version="1"),
    )
    mem_store.add_step(
        trajectory_testing.CustomEnvStep(
            step_id=0, source=trajectory_lib.Source.USER, message="u0"
        ),
        meta_a1,
    )
    mem_store.add_step(
        trajectory_testing.CustomAgentStep(
            step_id=1, source=trajectory_lib.Source.AGENT, message="a1"
        ),
        meta_a1,
    )
    mem_store.add_step(
        trajectory_testing.CustomEnvStep(
            step_id=0, source=trajectory_lib.Source.USER, message="excl0"
        ),
        meta_excluded,
    )

    meta_a2 = meta_a1.model_copy(update={"attempt": 2})
    mem_store.resume_attempt(meta_a2, parent_attempt=1, keep_steps=2)

    # Frozen prefix [0, 1] (ordinals 1..2) rejects step_id=1, allows step_id=2.
    with self.assertRaisesRegex(ValueError, "frozen ancestor prefix"):
      mem_store.add_step(
          trajectory_testing.CustomAgentStep(
              step_id=1, source=trajectory_lib.Source.AGENT, message="bad"
          ),
          meta_a2,
      )
    mem_store.add_step(
        trajectory_testing.CustomEnvStep(
            step_id=2, source=trajectory_lib.Source.SYSTEM, message="e2"
        ),
        meta_a2,
    )
    traj = mem_store.get_trajectories(["t_custom_ft"])["t_custom_ft"]
    self.assertEqual([s.step_id for s in traj.steps], [0, 1, 2])
    self.assertEqual([s.message for s in traj.steps], ["u0", "a1", "e2"])

    # Non-Tunix subclass overriding `get_prompt_id()` is honored by
    # exclude_prompt_ids.
    active = mem_store.get_active_written_trajectories(
        exclude_prompt_ids={"p_excl"}
    )
    self.assertEqual(list(active.keys()), ["t_custom_ft"])


if __name__ == "__main__":
  absltest.main()
