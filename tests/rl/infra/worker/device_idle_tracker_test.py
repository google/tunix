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

import threading
import time

from absl.testing import absltest
from tunix.rl.infra.worker import device_idle_tracker


class _FakeClock:
  """Thread-safe monotonic fake clock for deterministic tracker tests."""

  def __init__(self, initial: float = 0.0) -> None:
    self._cond = threading.Condition()
    self._now = initial
    self._observer_reads = 0

  def __call__(self) -> float:
    with self._cond:
      if threading.current_thread().name == "device_idle_tracker":
        self._observer_reads += 1
        self._cond.notify_all()
      return self._now

  def observer_reads(self) -> int:
    with self._cond:
      return self._observer_reads

  def wait_for_observer_reads(self, target: int) -> None:
    with self._cond:
      ok = self._cond.wait_for(
          lambda: self._observer_reads >= target, timeout=5.0
      )
      if not ok:
        raise TimeoutError(
            f"Timed out waiting for observer clock reads >= {target}"
        )

  def set(self, value: float) -> None:
    with self._cond:
      self._now = value

  def advance_to(self, value: float) -> None:
    with self._cond:
      if value > self._now:
        self._now = value


class _ControlledToken:
  """Deterministic device computation synchronized via `threading.Event`s."""

  def __init__(
      self,
      completion_time: float,
      clock: _FakeClock,
      *,
      block: bool = False,
      error: Exception | None = None,
  ) -> None:
    self._completion_time = completion_time
    self._clock = clock
    self._block = block
    self._error = error
    self.entered_wait = threading.Event()
    self.release = threading.Event()
    self.completed = threading.Event()

  def block_until_ready(self) -> "_ControlledToken":
    self.entered_wait.set()
    if self._block:
      self.release.wait()
    self._clock.advance_to(self._completion_time)
    self.completed.set()
    if self._error is not None:
      raise self._error
    return self


class DeviceIdleTrackerTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.clock = _FakeClock(initial=0.5)
    self.tracker = device_idle_tracker.DeviceIdleTracker(
        clock=self.clock, armed=True, initial_phase="default"
    )
    self.addCleanup(lambda: self.tracker.close(wait=False))

  def _dispatch(
      self,
      wait_until_done,
      *,
      dispatch_at: float | None = None,
  ) -> None:
    with self.tracker.busy_scope() as set_wait:
      if dispatch_at is not None:
        self.clock.set(dispatch_at)
      set_wait(wait_until_done)

  def test_async_overlap_reports_zero_intra_step_starvation(self) -> None:
    self.clock.set(0.8)
    self.tracker.reset()

    self.clock.set(1.0)
    tok_0 = _ControlledToken(1.500, self.clock, block=True)
    self.addCleanup(tok_0.release.set)
    self._dispatch(tok_0.block_until_ready, dispatch_at=1.002)
    self.assertTrue(tok_0.entered_wait.wait(timeout=5.0))

    # mb_1 arrives at t=1.120 while device is still executing mb_0 until 1.500.
    self.clock.set(1.120)
    tok_1 = _ControlledToken(1.800, self.clock)
    self._dispatch(tok_1.block_until_ready, dispatch_at=1.123)

    tok_0.release.set()
    waits = self.tracker.flush()

    self.assertLen(waits, 2)
    self.assertAlmostEqual(waits[0], 0.2)
    self.assertAlmostEqual(waits[1], 0.0)

  def test_true_intra_step_starvation_accumulates_gap(self) -> None:
    self.clock.set(1.0)
    self.tracker.reset()

    reads_before = self.clock.observer_reads()
    self.clock.set(1.100)
    self._dispatch(
        _ControlledToken(1.500, self.clock).block_until_ready,
        dispatch_at=1.102,
    )
    self.clock.wait_for_observer_reads(reads_before + 1)

    tok_1_done = _ControlledToken(2.100, self.clock)
    self.clock.set(1.850)
    self._dispatch(tok_1_done.block_until_ready, dispatch_at=1.853)

    waits = self.tracker.flush()
    self.assertLen(waits, 2)
    self.assertAlmostEqual(waits[0], 0.100)
    self.assertAlmostEqual(waits[1], 0.350)

  def test_single_microbatch_and_per_update_reset(self) -> None:
    self.clock.set(2.0)
    self.tracker.reset()

    self.clock.set(2.25)
    self._dispatch(
        _ControlledToken(2.60, self.clock).block_until_ready,
        dispatch_at=2.26,
    )

    step1 = self.tracker.flush()
    self.assertLen(step1, 1)
    self.assertAlmostEqual(step1[0], 0.25)

    # Empty flush right after step 1 returns ().
    self.assertEqual(self.tracker.flush(), ())

    # Step 2 starts after a synchronous RPC [2.8, 3.0] and neither includes
    # step 1's waits nor regresses cumulative idle seconds ([0.5, 2.0] +
    # [2.0, 2.25] + [2.6, 2.8] = 1.95s).
    self.clock.set(2.8)
    snap = self.tracker.idle_snapshot()
    self.assertAlmostEqual(snap.current_sec, 0.2)
    self.assertAlmostEqual(snap.total_sec, 1.95)
    with self.tracker.busy_scope():
      snap = self.tracker.idle_snapshot()
      self.assertEqual(snap.current_sec, 0.0)
      self.assertAlmostEqual(snap.total_sec, 1.95)
      self.clock.set(3.0)
    snap = self.tracker.idle_snapshot()
    self.assertEqual(snap.current_sec, 0.0)
    self.assertAlmostEqual(snap.total_sec, 1.95)
    self.clock.set(3.05)
    self._dispatch(
        _ControlledToken(3.40, self.clock).block_until_ready,
        dispatch_at=3.06,
    )

    step2 = self.tracker.flush()
    self.assertLen(step2, 1)
    self.assertAlmostEqual(step2[0], 0.05)
    self.assertAlmostEqual(self.tracker.idle_snapshot().total_sec, 2.00)

  def test_reset_queued_behind_unresolved_token_clears_idle_times(
      self,
  ) -> None:
    self.clock.set(1.0)
    self.tracker.reset()

    self.clock.set(1.3)
    tok_0 = _ControlledToken(1.8, self.clock, block=True)
    self.addCleanup(tok_0.release.set)
    self._dispatch(tok_0.block_until_ready)
    self.assertTrue(tok_0.entered_wait.wait(timeout=5.0))

    reset_done = threading.Event()

    def _run_reset() -> None:
      self.clock.advance_to(2.0)
      self.tracker.reset()
      reset_done.set()

    reset_thread = threading.Thread(target=_run_reset)
    reset_thread.start()
    tok_0.release.set()
    reset_thread.join(timeout=5.0)
    self.assertTrue(reset_done.is_set())
    self.assertEqual(self.tracker.flush(), ())

  def test_observer_error_latches_short_circuits_and_reraises_on_flush(
      self,
  ) -> None:
    self.clock.set(1.0)
    self.tracker.reset()

    bad_tok = _ControlledToken(
        1.2, self.clock, error=RuntimeError("device poison")
    )
    self._dispatch(bad_tok.block_until_ready)

    # Subsequent microbatch in the broken step is short-circuited without
    # hanging even if its token would block.
    never_tok = _ControlledToken(9.9, self.clock, block=True)
    self.addCleanup(never_tok.release.set)
    self._dispatch(never_tok.block_until_ready)

    with self.assertRaisesWithLiteralMatch(RuntimeError, "device poison"):
      self.tracker.flush()
    self.assertFalse(never_tok.entered_wait.is_set())

    # Advancing the clock verifies the short-circuited errored path decremented
    # `_async_in_flight` back to 0 so live `current_sec` resumes ticking.
    self.clock.set(2.2)
    self.assertAlmostEqual(self.tracker.idle_snapshot().current_sec, 1.0)

    # Tracker recovers cleanly after reset().
    self.clock.set(3.0)
    self.tracker.reset()
    self.clock.set(3.1)
    self._dispatch(_ControlledToken(3.5, self.clock).block_until_ready)
    waits = self.tracker.flush()
    self.assertLen(waits, 1)
    self.assertAlmostEqual(waits[0], 0.1)

  def test_close_with_wait_joins_observer_thread(self) -> None:
    self.clock.set(1.0)
    tok_0 = _ControlledToken(1.5, self.clock, block=True)
    self.addCleanup(tok_0.release.set)
    self._dispatch(tok_0.block_until_ready)
    self.assertTrue(tok_0.entered_wait.wait(timeout=5.0))

    # Queue a second token while tok_0 is blocked, then call close(wait=True):
    # cumulative idle total stays frozen at its pre-close value (0.5s).
    self.clock.set(2.0)
    tok_1 = _ControlledToken(2.5, self.clock)
    self._dispatch(tok_1.block_until_ready)
    before_close = self.tracker.idle_snapshot()
    self.assertEqual(
        (before_close.current_sec, before_close.total_sec),
        (0.0, 0.5),
    )

    close_thread = threading.Thread(
        target=lambda: self.tracker.close(wait=True)
    )
    close_thread.start()
    tok_0.release.set()
    close_thread.join(timeout=5.0)
    self.assertTrue(tok_0.completed.is_set())
    self.assertTrue(tok_1.completed.is_set())
    self.assertIsNotNone(self.tracker._thread)
    self.assertFalse(self.tracker._thread.is_alive())
    self.clock.set(10.0)
    after_close = self.tracker.idle_snapshot()
    self.assertEqual(
        (after_close.current_sec, after_close.total_sec),
        (0.0, 0.5),
    )

  def test_close_without_wait_returns_immediately_and_fails_calls(self) -> None:
    wedged_tok = _ControlledToken(5.0, self.clock, block=True)
    self.addCleanup(wedged_tok.release.set)
    self._dispatch(wedged_tok.block_until_ready)
    self.assertTrue(wedged_tok.entered_wait.wait(timeout=5.0))

    flush_errors = []

    def _flush_behind_wedged_token() -> None:
      try:
        self.tracker.flush()
      except RuntimeError as exc:
        flush_errors.append(exc)

    flush_thread = threading.Thread(target=_flush_behind_wedged_token)
    flush_thread.start()
    # `close` only fails calls that are already queued.
    while self.tracker._tasks.empty():
      time.sleep(0.001)
    start = time.monotonic()
    self.tracker.close(wait=False)
    self.assertLess(time.monotonic() - start, 1.0)
    flush_thread.join(timeout=5.0)

    self.assertFalse(flush_thread.is_alive())
    self.assertLen(flush_errors, 1)
    self.assertIn("closed before", str(flush_errors[0]))
    with self.assertRaisesWithLiteralMatch(
        RuntimeError, "DeviceIdleTracker is closed."
    ):
      self.tracker.flush()
    with self.assertRaisesWithLiteralMatch(
        RuntimeError, "DeviceIdleTracker is closed."
    ):
      self.tracker.reset()

  def test_idle_snapshot_unarmed_busy_scope_monotonicity_and_nonblocking(
      self,
  ) -> None:
    tracker = device_idle_tracker.DeviceIdleTracker(
        clock=self.clock, armed=False, initial_phase="warmup"
    )
    self.addCleanup(lambda: tracker.close(wait=False))

    # 1. Cold-start before arming emits armed=False and 0.0 current/total.
    self.clock.set(5.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=False,
            phase="warmup",
            current_sec=0.0,
            total_sec=0.0,
        ),
    )

    # 2. reset() arms the tracker at t=10.0; open idle ticks live under warmup.
    self.clock.set(10.0)
    tracker.reset()
    self.clock.set(15.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True,
            phase="warmup",
            current_sec=5.0,
            total_sec=5.0,
        ),
    )

    # 3. Sync busy_scope [20.0 -> 50.0] banks [10.0, 20.0]=10.0 on entry and
    # reports 0.0 current idle mid-RPC without counter regression.
    self.clock.set(20.0)
    with tracker.busy_scope():
      self.clock.set(35.0)
      self.assertEqual(
          tracker.idle_snapshot(),
          device_idle_tracker.IdleSnapshot(
              armed=True,
              phase="warmup",
              current_sec=0.0,
              total_sec=10.0,
          ),
      )
      self.clock.set(50.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True,
            phase="warmup",
            current_sec=0.0,
            total_sec=10.0,
        ),
    )

    # 4. Async token handoff from busy_scope stays non-blocking while observer
    # thread blocks inside `block_until_ready()`.
    self.clock.set(52.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True,
            phase="warmup",
            current_sec=2.0,
            total_sec=12.0,
        ),
    )
    self.clock.set(55.0)
    wedged_tok = _ControlledToken(60.0, self.clock, block=True)
    self.addCleanup(wedged_tok.release.set)
    with tracker.busy_scope() as set_wait:
      self.clock.set(55.1)
      set_wait(wedged_tok.block_until_ready)
    self.assertTrue(wedged_tok.entered_wait.wait(timeout=5.0))

    snap = tracker.idle_snapshot()
    self.assertEqual(snap.current_sec, 0.0)
    self.assertAlmostEqual(snap.total_sec, 15.0)

    reads_before = self.clock.observer_reads()
    wedged_tok.release.set()
    self.clock.wait_for_observer_reads(reads_before + 1)
    # Advance the clock before flush(next_phase="steady") so the phase flip
    # advances `_free_at` past the open [60.0, 62.0]=2.0s warmup interval
    # instead of leaking it into "steady".
    self.clock.set(62.0)
    self.assertEqual(tracker.flush(next_phase="steady"), (5.0,))

    # 5. After flush(next_phase="steady"), steady starts cleanly at 0.0 from
    # t=62.0; reset()/close() never regress totals.
    self.clock.set(64.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True,
            phase="steady",
            current_sec=2.0,
            total_sec=2.0,
        ),
    )
    self.clock.set(65.0)
    tracker.reset()
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True,
            phase="steady",
            current_sec=0.0,
            total_sec=3.0,
        ),
    )
    self.clock.set(68.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True,
            phase="steady",
            current_sec=3.0,
            total_sec=6.0,
        ),
    )
    tracker.close(wait=True)
    self.clock.set(99.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True,
            phase="steady",
            current_sec=0.0,
            total_sec=6.0,
        ),
    )

  def test_phase_reentry_preserves_monotonic_totals_and_resets_current_idle(
      self,
  ) -> None:
    self.clock.set(10.0)
    tracker = device_idle_tracker.DeviceIdleTracker(
        clock=self.clock, armed=False, initial_phase="warmup"
    )
    self.addCleanup(lambda: tracker.close(wait=False))

    # Arm in warmup, accumulate 5s idle + 2s open idle before flushing to steady
    # so the open idle must be banked into warmup prior to switching.
    tracker.reset()
    self.clock.set(15.0)
    with tracker.busy_scope():
      self.clock.set(18.0)
    self.clock.set(20.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True, phase="warmup", current_sec=2.0, total_sec=7.0
        ),
    )
    tracker.flush(next_phase="steady")

    # Steady starts at 0.0 and accumulates 4s idle before restart re-entry.
    self.clock.set(24.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True, phase="steady", current_sec=4.0, total_sec=4.0
        ),
    )

    # Restart re-enters warmup: current_sec resets to 0.0 while warmup total_sec
    # continues monotonically from 7.0 without regressing.
    tracker.reset(next_phase="warmup")
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True, phase="warmup", current_sec=0.0, total_sec=7.0
        ),
    )
    self.clock.set(27.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True, phase="warmup", current_sec=3.0, total_sec=10.0
        ),
    )

    # Repeated reset(next_phase="warmup") while already in warmup keeps
    # cumulative total monotonic and resets current_sec.
    tracker.reset(next_phase="warmup")
    self.clock.set(29.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True, phase="warmup", current_sec=2.0, total_sec=12.0
        ),
    )

    # Returning to steady resets current_sec to 0.0 and resumes steady total
    # monotonically from 4.0.
    tracker.flush(next_phase="steady")
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True, phase="steady", current_sec=0.0, total_sec=4.0
        ),
    )
    self.clock.set(34.0)
    self.assertEqual(
        tracker.idle_snapshot(),
        device_idle_tracker.IdleSnapshot(
            armed=True, phase="steady", current_sec=5.0, total_sec=9.0
        ),
    )

  def test_phase_transition_credits_pipelined_waits_and_holds_on_error(
      self,
  ) -> None:
    tracker = device_idle_tracker.DeviceIdleTracker(
        clock=self.clock, armed=False, initial_phase="warmup"
    )
    self.addCleanup(lambda: tracker.close(wait=False))

    # Failed async computation before flush(next_phase="steady") must NOT flip
    # the phase out of "warmup".
    self.clock.set(1.0)
    tracker.reset()
    self.clock.set(2.0)
    bad_tok = _ControlledToken(
        2.5, self.clock, error=RuntimeError("warmup boom")
    )
    with tracker.busy_scope() as set_wait:
      set_wait(bad_tok.block_until_ready)
    with self.assertRaisesWithLiteralMatch(RuntimeError, "warmup boom"):
      tracker.flush(next_phase="steady")
    snap_after_err = tracker.idle_snapshot()
    self.assertEqual(snap_after_err.phase, "warmup")
    self.assertAlmostEqual(snap_after_err.total_sec, 1.0)

    # Multi-microbatch warmup step (including a real gap + pipelined overlap)
    # drains every queued token under "warmup" before flipping to "steady".
    self.clock.set(3.0)
    tracker.reset()
    reads_before = self.clock.observer_reads()
    self.clock.set(4.0)
    tok_0 = _ControlledToken(4.5, self.clock)
    with tracker.busy_scope() as set_wait:
      set_wait(tok_0.block_until_ready)
    self.clock.wait_for_observer_reads(reads_before + 1)

    # Gap [4.5, 4.75] = 0.25s before tok_1, then tok_2 pipelines behind tok_1
    # while tok_1 is still blocked on device.
    self.clock.set(4.75)
    tok_1 = _ControlledToken(5.0, self.clock, block=True)
    self.addCleanup(tok_1.release.set)
    with tracker.busy_scope() as set_wait:
      set_wait(tok_1.block_until_ready)
    self.assertTrue(tok_1.entered_wait.wait(timeout=5.0))

    self.clock.set(4.85)
    tok_2 = _ControlledToken(5.2, self.clock)
    with tracker.busy_scope() as set_wait:
      set_wait(tok_2.block_until_ready)

    tok_1.release.set()
    waits = tracker.flush(next_phase="steady")
    self.assertLen(waits, 3)
    self.assertAlmostEqual(waits[0], 1.0)
    self.assertAlmostEqual(waits[1], 0.25)
    self.assertAlmostEqual(waits[2], 0.0)

    # Steady starts cleanly at 0.0 at t=5.2.
    self.clock.set(6.7)
    snap = tracker.idle_snapshot()
    self.assertEqual(snap.phase, "steady")
    self.assertAlmostEqual(snap.current_sec, 1.5)
    self.assertAlmostEqual(snap.total_sec, 1.5)

  def test_concurrent_scrapes_and_busy_scopes_never_regress_total(self) -> None:
    tick_lock = threading.Lock()
    now = [0.0]

    def _tick_clock() -> float:
      with tick_lock:
        now[0] += 0.01
        return now[0]

    tracker = device_idle_tracker.DeviceIdleTracker(
        clock=_tick_clock, armed=True, initial_phase="warmup"
    )
    self.addCleanup(lambda: tracker.close(wait=False))

    stop = threading.Event()
    regressions: list[tuple[str, float, float]] = []

    def _scraper() -> None:
      prev: dict[str, float] = {}
      while not stop.is_set():
        snap = tracker.idle_snapshot()
        if snap.total_sec < prev.get(snap.phase, 0.0):
          regressions.append((snap.phase, prev[snap.phase], snap.total_sec))
        prev[snap.phase] = snap.total_sec

    scraper_thread = threading.Thread(target=_scraper)
    scraper_thread.start()
    try:
      for i in range(200):
        if i == 60:
          tracker.flush(next_phase="steady")
        elif i == 120:
          tracker.reset(next_phase="warmup")
        elif i == 160:
          tracker.flush(next_phase="steady")
        if i % 2 == 0:
          with tracker.busy_scope():
            pass
        else:
          with tracker.busy_scope() as set_wait:
            set_wait(lambda: None)
      tracker.flush(next_phase="steady")
      tracker.reset()
    finally:
      stop.set()
      scraper_thread.join(timeout=5.0)

    self.assertEmpty(regressions)
    tracker.close(wait=True)

  def test_busy_scope_handoff_after_close_is_ignored_without_starting_thread(
      self,
  ) -> None:
    self.clock.set(2.0)
    tracker = device_idle_tracker.DeviceIdleTracker(
        clock=self.clock, armed=True, initial_phase="warmup"
    )
    self.clock.set(5.0)
    tracker.close(wait=True)
    self.assertIsNone(tracker._thread)
    frozen = tracker.idle_snapshot()
    self.assertEqual(
        frozen,
        device_idle_tracker.IdleSnapshot(
            armed=True,
            phase="warmup",
            current_sec=0.0,
            total_sec=3.0,
        ),
    )

    tok = _ControlledToken(9.0, self.clock, block=True)
    self.addCleanup(tok.release.set)
    self.clock.set(7.0)
    with tracker.busy_scope() as set_wait:
      set_wait(tok.block_until_ready)

    self.assertFalse(tok.entered_wait.is_set())
    self.assertIsNone(tracker._thread)
    self.clock.set(12.0)
    self.assertEqual(tracker.idle_snapshot(), frozen)

  def test_async_hooks_wait_for_pending_and_error_isolation(self) -> None:
    self.clock.set(1.0)
    self.tracker.reset()

    events: list[tuple[str, object]] = []
    tok_0 = _ControlledToken(1.5, self.clock, block=True)
    self.addCleanup(tok_0.release.set)

    def _on_mb0_done(win: device_idle_tracker.DeviceWindow) -> None:
      events.append(("mb0_done", win))
      # Simulate slow OTel export I/O advancing clock during `on_done`:
      # `_free_at` must stay anchored at `1.5`, not `1.7`.
      self.clock.advance_to(1.7)

    with self.tracker.busy_scope() as set_wait:
      set_wait(
          tok_0.block_until_ready,
          on_start=lambda t: events.append(("mb0_start", t)),
          on_done=_on_mb0_done,
      )
    self.assertTrue(tok_0.entered_wait.wait(timeout=5.0))

    # Callback exceptions must not break `_async_in_flight` or latch `_error`.
    def _boom_callback(arg: object = None) -> None:
      del arg
      raise ValueError("callback boom")

    tok_1 = _ControlledToken(1.8, self.clock)
    with self.tracker.busy_scope() as set_wait:
      set_wait(
          tok_1.block_until_ready,
          on_start=_boom_callback,
          on_done=_boom_callback,
      )

    sync_events: list[tuple[str, object]] = []
    with self.assertLogs(device_idle_tracker.__name__, level="WARNING"):
      with self.tracker.sync_window(
          on_start=lambda t: sync_events.append(("sync_start", t)),
          on_done=lambda w: sync_events.append(("sync_done", w)),
      ):
        # Deferred sync_window must not emit `on_start` while async is running.
        self.assertEmpty(sync_events)
        tok_0.release.set()
    self.assertEqual(
        events,
        [
            ("mb0_start", 1.0),
            (
                "mb0_done",
                device_idle_tracker.DeviceWindow(
                    enter_s=1.0,
                    start_s=1.0,
                    done_s=1.5,
                    ok=True,
                    device_tracked=True,
                ),
            ),
        ],
    )
    self.assertLen(sync_events, 2)
    self.assertEqual(sync_events[0], ("sync_start", 1.8))
    # `sync_window()` draining must leave `_idle_times` intact for `flush()`.
    self.assertLen(self.tracker.flush(), 2)

    # Verify `_free_at` is unaffected by `on_done` latency on a fresh idle gap.
    self.clock.set(2.0)
    self.tracker.reset()
    tok_io = _ControlledToken(2.5, self.clock)
    with self.tracker.busy_scope() as set_wait:
      set_wait(
          tok_io.block_until_ready,
          on_done=lambda w: self.clock.advance_to(2.9),
      )
    with self.tracker.sync_window():
      pass
    self.clock.set(3.0)
    self.assertAlmostEqual(self.tracker.idle_snapshot().current_sec, 0.5)
    self.tracker.flush()

    # Device error triggers `DeviceWindow(ok=False, device_tracked=True)` and
    # short-circuits queued ops with `device_tracked=False` without awaiting.
    err_events: list[tuple[str, bool | None, bool | None]] = []
    bad_tok = _ControlledToken(
        3.2, self.clock, error=RuntimeError("device fault")
    )
    never_tok = _ControlledToken(9.0, self.clock, block=True)
    self.addCleanup(never_tok.release.set)
    with self.tracker.busy_scope() as set_wait:
      set_wait(
          bad_tok.block_until_ready,
          on_start=lambda t: err_events.append(("bad_start", None, None)),
          on_done=lambda w: err_events.append(
              ("bad_done", w.ok, w.device_tracked)
          ),
      )
    with self.tracker.busy_scope() as set_wait:
      set_wait(
          never_tok.block_until_ready,
          on_start=lambda t: err_events.append(("skip_start", None, None)),
          on_done=lambda w: err_events.append(
              ("skip_done", w.ok, w.device_tracked)
          ),
      )

    with self.tracker.sync_window():
      pass
    self.assertFalse(never_tok.entered_wait.is_set())
    self.assertEqual(
        err_events,
        [
            ("bad_start", None, None),
            ("bad_done", False, True),
            ("skip_start", None, None),
            ("skip_done", False, False),
        ],
    )
    # Latched device error still surfaces on `flush()`.
    with self.assertRaisesWithLiteralMatch(RuntimeError, "device fault"):
      self.tracker.flush()

    # After `close()`, `busy_scope()` invokes `on_start`/`on_done` directly
    # with `device_tracked=False` instead of silently dropping callbacks.
    self.tracker.close(wait=True)
    closed_events: list[tuple[str, object]] = []
    self.clock.set(4.0)
    with self.tracker.busy_scope() as set_wait:
      set_wait(
          lambda: None,
          on_start=lambda t: closed_events.append(("closed_start", t)),
          on_done=lambda w: closed_events.append(
              ("closed_done", w.ok, w.device_tracked)
          ),
      )
      self.clock.set(4.05)
    self.assertEqual(
        closed_events, [("closed_start", 4.0), ("closed_done", True, False)]
    )

  def test_elapsed_sec_monotonic_across_busy_idle_phase_and_close(
      self,
  ) -> None:
    self.clock.set(10.0)
    tracker = device_idle_tracker.DeviceIdleTracker(
        clock=self.clock, armed=False, initial_phase="warmup"
    )
    self.addCleanup(lambda: tracker.close(wait=False))
    self.assertIsNone(tracker.elapsed_sec())

    self.clock.set(20.0)
    tracker.reset()
    self.clock.set(25.0)
    self.assertEqual(tracker.elapsed_sec(), (5.0, 0.0))
    with tracker.busy_scope():
      self.clock.set(30.0)
      self.assertEqual(tracker.elapsed_sec(), (10.0, 5.0))
      self.clock.set(35.0)
    self.clock.set(38.0)
    tracker.flush(next_phase="steady")
    self.assertEqual(tracker.elapsed_sec(), (18.0, 10.0))
    with tracker.busy_scope():
      self.clock.set(42.0)
    self.clock.set(45.0)
    tracker.close(wait=True)
    self.clock.set(100.0)
    self.assertEqual(tracker.elapsed_sec(), (25.0, 14.0))

  def test_elapsed_sec_stays_monotonic_during_on_done_and_short_circuit(
      self,
  ) -> None:
    self.clock.set(10.0)
    self.tracker.reset()
    tok = _ControlledToken(12.0, self.clock, block=False)
    during_cb: list[tuple[float, float] | None] = []

    def _scrape_in_on_done(_: device_idle_tracker.DeviceWindow) -> None:
      self.clock.advance_to(14.0)
      during_cb.append(self.tracker.elapsed_sec())

    with self.tracker.busy_scope() as set_wait:
      set_wait(tok.block_until_ready, on_done=_scrape_in_on_done)
    self.tracker.flush()
    after_normal = self.tracker.elapsed_sec()
    self.assertLen(during_cb, 1)
    assert during_cb[0] is not None and after_normal is not None
    self.assertEqual(during_cb[0][1], 2.0)
    self.assertEqual(after_normal[1], 2.0)

    self.clock.set(15.0)
    tok_fail = _ControlledToken(
        17.0, self.clock, block=True, error=RuntimeError("boom")
    )
    tok_queued = _ControlledToken(18.0, self.clock, block=False)
    short_circuit_cb: list[tuple[float, float] | None] = []

    def _scrape_short_circuit(_: device_idle_tracker.DeviceWindow) -> None:
      self.clock.advance_to(20.0)
      short_circuit_cb.append(self.tracker.elapsed_sec())

    self._dispatch(tok_fail.block_until_ready)
    self.assertTrue(tok_fail.entered_wait.wait(timeout=5.0))
    self.clock.set(16.0)
    with self.tracker.busy_scope() as set_wait:
      set_wait(tok_queued.block_until_ready, on_done=_scrape_short_circuit)
    tok_fail.release.set()
    with self.assertRaisesRegex(RuntimeError, "boom"):
      self.tracker.flush()
    after_short = self.tracker.elapsed_sec()
    self.assertLen(short_circuit_cb, 1)
    assert short_circuit_cb[0] is not None and after_short is not None
    self.assertEqual(short_circuit_cb[0][1], after_short[1])


if __name__ == "__main__":
  absltest.main()
