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

import asyncio
import dataclasses
from absl.testing import absltest
from tunix.rl.common import dispatch_window


@dataclasses.dataclass
class _FakeItem:
  prompt_id: int | str


@dataclasses.dataclass
class _FakeTrajItem:
  prompt_id: str
  group_index: int

  @property
  def traj_id(self) -> str:
    return f"traj_{self.prompt_id}_g{self.group_index}"


class DispatchWindowTest(absltest.TestCase):

  def test_rejects_negative_max_staleness_or_non_positive_batch_size(self):
    with self.assertRaises(ValueError):
      dispatch_window.DispatchWindow(max_staleness=-1, next_batch_fn=lambda: 0)
    with self.assertRaises(ValueError):
      dispatch_window.DispatchWindow(
          max_staleness=0, next_batch_fn=lambda: 0, full_batch_size=0
      )
    window = dispatch_window.DispatchWindow(
        max_staleness=0, next_batch_fn=lambda: 0
    )
    with self.assertRaises(ValueError):
      asyncio.run(window.admit(""))
    with self.assertRaises(ValueError):
      asyncio.run(window.admit(None))
    self.assertEqual(window.in_flight_prompts, 0)

  def test_admits_batches_within_max_staleness_and_parks_beyond(self):
    async def _run():
      cursor = 0
      window = dispatch_window.DispatchWindow(
          max_staleness=1, next_batch_fn=lambda: cursor
      )
      admitted: list[int] = []

      async def _dispatch_all():
        for batch_idx in range(4):
          await window.admit(f"prompt_{batch_idx}")
          admitted.append(batch_idx)

      task = asyncio.create_task(_dispatch_all())
      await asyncio.sleep(0.01)
      # cursor=0, max_staleness=1 -> batches 0 and 1 admitted; batch 2 parked.
      self.assertEqual(admitted, [0, 1])

      cursor = 1
      window.release()
      await asyncio.sleep(0.01)
      self.assertEqual(admitted, [0, 1, 2])

      cursor = 2
      window.release()
      await asyncio.wait_for(task, timeout=1.0)
      self.assertEqual(admitted, [0, 1, 2, 3])

    asyncio.run(_run())

  def test_skipping_holes_opens_multiple_batches_on_single_release(self):
    async def _run():
      cursor = 0
      window = dispatch_window.DispatchWindow(
          max_staleness=0, next_batch_fn=lambda: cursor
      )
      admitted: list[int] = []

      async def _dispatch_all():
        for batch_idx in range(4):
          await window.admit(f"prompt_{batch_idx}")
          admitted.append(batch_idx)

      task = asyncio.create_task(_dispatch_all())
      await asyncio.sleep(0.01)
      self.assertEqual(admitted, [0])

      # Cursor jumps from 0 to 3 (batches 1 and 2 were empty holes).
      cursor = 3
      window.release()
      await asyncio.wait_for(task, timeout=1.0)
      self.assertEqual(admitted, [0, 1, 2, 3])

    asyncio.run(_run())

  def test_on_group_filtered_records_skipped_ids_and_releases(self):
    step = 0
    window = dispatch_window.DispatchWindow(
        max_staleness=1,
        next_batch_fn=lambda: step,
        full_batch_size=2,
        out_of_order_resume=True,
    )
    self.assertEqual(window.next_batch, 0)
    window.on_group_filtered([_FakeItem("p1")])
    self.assertEqual(window.next_batch, 0)
    self.assertEqual(window.skipped_prompt_ids, {"p1"})
    self.assertTrue(window.is_released)

    window.on_group_filtered([])
    window.on_group_filtered([_FakeItem("")])
    window.on_group_filtered([_FakeItem("p2")])
    self.assertEqual(window.skipped_prompt_ids, {"p1", "p2"})

  def test_checkpoint_metadata_and_out_of_order_resume_admit(self):
    async def _run():
      step = 1
      window = dispatch_window.DispatchWindow(
          max_staleness=0,
          next_batch_fn=lambda: step,
          full_batch_size=2,
          out_of_order_resume=True,
      )
      self.assertEqual(window.checkpoint_metadata(), {})
      window.on_group_filtered([_FakeItem("prompt_1")])
      window.record_committed_groups([[], [_FakeItem("")], [_FakeItem(0)]])
      ckpt = window.checkpoint_metadata(
          pending_groups=[[], [_FakeItem("")], [_FakeItem("prompt_3")]]
      )
      self.assertEqual(
          ckpt,
          {
              "committed_prompt_ids": ["0", "prompt_3"],
              "skipped_prompt_ids": ["prompt_1"],
          },
      )

      # Construct at cursor=0 and advance cursor=1 before first admit, matching
      # StandardRLProgram.__init__ -> _resume_from_checkpoint.
      cursor = 0
      resumed = dispatch_window.DispatchWindow(
          max_staleness=0,
          next_batch_fn=lambda: cursor,
          full_batch_size=2,
          out_of_order_resume=True,
      )
      cursor = 1
      self.assertEqual(resumed.in_flight_prompts, 0)
      self.assertFalse(resumed.restore_checkpoint_metadata(None))
      self.assertFalse(resumed.restore_checkpoint_metadata({}))
      self.assertTrue(
          resumed.restore_checkpoint_metadata(
              {"committed_prompt_ids": "not_a_list", "skipped_prompt_ids": 123}
          )
      )
      self.assertEqual(resumed.committed_prompt_ids, set())
      self.assertEqual(resumed.skipped_prompt_ids, set())
      self.assertTrue(resumed.restore_checkpoint_metadata(ckpt))
      self.assertEqual(resumed.dataset_skip_count, 0)

      admitted: list[int] = []

      async def _dispatch():
        for idx in range(6):
          pid: int | str = 0 if idx == 0 else f"prompt_{idx}"
          if await resumed.admit(pid):
            admitted.append(idx)

      task = asyncio.create_task(_dispatch())
      await asyncio.sleep(0.01)
      # Step 1 (max_staleness=0) admits 2 non-skipped prompts (prompt_2,
      # prompt_4) into batch_idx=1, then parks prompt_5 (batch_idx=2).
      self.assertEqual(admitted, [2, 4])
      self.assertEqual(resumed.in_flight_prompts, 2)

      cursor = 2
      resumed.release()
      await asyncio.wait_for(task, timeout=1.0)
      self.assertEqual(admitted, [2, 4, 5])
      self.assertEqual(resumed.in_flight_prompts, 1)

    asyncio.run(_run())

  def test_in_order_prefix_resume_anchors_start_step_on_first_admit(self):
    async def _run():
      # StandardRLProgram.__init__ constructs DispatchWindow at cursor=0, and
      # _resume_from_checkpoint advances cursor before the first admit().
      cursor = 0
      window = dispatch_window.DispatchWindow(
          max_staleness=1,
          next_batch_fn=lambda: cursor,
          full_batch_size=2,
          out_of_order_resume=False,
      )
      cursor = 2
      self.assertEqual(window.dataset_skip_count, 4)

      admitted: list[int] = []

      async def _dispatch():
        for idx in range(4, 10):
          if await window.admit(f"prompt_{idx}"):
            admitted.append(idx)

      task = asyncio.create_task(_dispatch())
      await asyncio.sleep(0.01)
      # Capacity is (max_staleness + 1) * full_batch_size = 4 prompts (4..7);
      # prompt 8 must park until cursor advances from 2 to 3.
      self.assertEqual(admitted, [4, 5, 6, 7])
      self.assertEqual(window.in_flight_prompts, 4)

      cursor = 3
      window.release()
      await asyncio.wait_for(task, timeout=1.0)
      self.assertEqual(admitted, [4, 5, 6, 7, 8, 9])
      self.assertEqual(window.in_flight_prompts, 4)

    asyncio.run(_run())

  def test_fresh_run_recording_commits_does_not_flip_uses_prompt_id_resume(
      self,
  ):
    async def _run():
      step = 0
      window = dispatch_window.DispatchWindow(
          max_staleness=1,
          next_batch_fn=lambda: step,
          full_batch_size=2,
          out_of_order_resume=True,
      )
      admitted: list[int] = []

      async def _dispatch():
        for idx in range(8):
          if await window.admit(f"prompt_{idx}"):
            admitted.append(idx)

      task = asyncio.create_task(_dispatch())
      await asyncio.sleep(0.01)
      # Step 0 with max_staleness=1 admits batches 0 and 1 (prompts 0..3).
      self.assertEqual(admitted, [0, 1, 2, 3])
      self.assertFalse(window.uses_prompt_id_resume)

      # Recording committed groups at Step 0 must not flip uses_prompt_id_resume
      # or admit 2 * max_staleness + 1 batches.
      window.record_committed_groups(
          [[_FakeItem("prompt_0")], [_FakeItem("prompt_1")]]
      )
      self.assertFalse(window.uses_prompt_id_resume)
      step = 1
      window.release()
      await asyncio.sleep(0.01)
      # Only batch 2 (prompts 4, 5) should be admitted; batch 3 (prompts 6, 7)
      # remains parked.
      self.assertEqual(admitted, [0, 1, 2, 3, 4, 5])

      step = 2
      window.release()
      await asyncio.wait_for(task, timeout=1.0)
      self.assertEqual(admitted, [0, 1, 2, 3, 4, 5, 6, 7])

    asyncio.run(_run())

  def test_in_order_resume_skips_checkpoint_metadata(self):
    window = dispatch_window.DispatchWindow(
        max_staleness=2,
        next_batch_fn=lambda: 1,
        full_batch_size=2,
        out_of_order_resume=False,
    )
    window.record_committed_groups([[_FakeItem("prompt_0")]])
    self.assertEqual(window.committed_prompt_ids, set())
    self.assertEqual(
        window.checkpoint_metadata(pending_groups=[[_FakeItem("prompt_1")]]),
        {},
    )
    self.assertFalse(
        window.restore_checkpoint_metadata(
            {"committed_prompt_ids": ["prompt_0"], "skipped_prompt_ids": []}
        )
    )
    self.assertFalse(window.uses_prompt_id_resume)
    self.assertEqual(window.dataset_skip_count, 2)

  def test_admit_replenishes_one_prompt_per_filtered_group(self):
    async def _run():
      step = 0
      window = dispatch_window.DispatchWindow(
          max_staleness=1,
          next_batch_fn=lambda: step,
          full_batch_size=4,
          out_of_order_resume=True,
      )
      admitted: list[int] = []

      async def _dispatch():
        for idx in range(12):
          if await window.admit(f"prompt_{idx}"):
            admitted.append(idx)

      self.assertTrue(window.can_admit)
      task = asyncio.create_task(_dispatch())
      await asyncio.sleep(0.01)
      # Step 0 with max_staleness=1 and full_batch_size=4 admits 8 prompts
      # (0..7).
      self.assertEqual(admitted, list(range(8)))
      self.assertEqual(window.in_flight_prompts, 8)
      self.assertFalse(window.can_admit)

      # Filtering 1 group must replenish exactly 1 prompt (idx=8), NOT an entire
      # batch of 4 prompts (8..11).
      window.on_group_filtered([_FakeItem("prompt_0")])
      await asyncio.sleep(0.01)
      self.assertEqual(admitted, list(range(9)))
      self.assertEqual(window.in_flight_prompts, 8)
      self.assertFalse(window.can_admit)

      window.on_group_filtered([_FakeItem("prompt_1")])
      await asyncio.sleep(0.01)
      self.assertEqual(admitted, list(range(10)))
      self.assertEqual(window.in_flight_prompts, 8)

      step = 1
      self.assertTrue(window.can_admit)
      window.release()
      await asyncio.wait_for(task, timeout=1.0)
      self.assertEqual(admitted, list(range(12)))
      self.assertEqual(window.in_flight_prompts, 6)
      self.assertTrue(window.can_admit)

    asyncio.run(_run())

  def test_prefix_resume_then_filtered_drop_preserves_skip_count_across_restarts(
      self,
  ):
    async def _run():
      # Run 1 (max_staleness=0, full_batch_size=2): Step 0 commits prompt_0 and
      # prompt_1 with zero drops, so checkpoint metadata stays empty ({}).
      step_run1 = 0
      run1 = dispatch_window.DispatchWindow(
          max_staleness=0,
          next_batch_fn=lambda: step_run1,
          full_batch_size=2,
          out_of_order_resume=True,
      )
      self.assertTrue(await run1.admit("prompt_0"))
      self.assertTrue(await run1.admit("prompt_1"))
      ckpt1 = run1.checkpoint_metadata(
          pending_groups=[[_FakeItem("prompt_0")], [_FakeItem("prompt_1")]]
      )
      self.assertEqual(ckpt1, {})

      # Run 2 resumes at step=1 from prefix-only ckpt1: skips leading 2 items
      # (prompt_0, prompt_1), drops prompt_2, and commits prompt_3, prompt_4.
      step_run2 = 0
      run2 = dispatch_window.DispatchWindow(
          max_staleness=0,
          next_batch_fn=lambda: step_run2,
          full_batch_size=2,
          out_of_order_resume=True,
      )
      step_run2 = 1
      self.assertFalse(run2.restore_checkpoint_metadata(ckpt1))
      self.assertFalse(run2.uses_prompt_id_resume)
      self.assertEqual(run2.dataset_skip_count, 2)

      self.assertTrue(await run2.admit("prompt_2"))
      self.assertTrue(await run2.admit("prompt_3"))
      run2.on_group_filtered([_FakeItem("prompt_2")])
      self.assertTrue(await run2.admit("prompt_4"))
      ckpt2 = run2.checkpoint_metadata(
          pending_groups=[[_FakeItem("prompt_3")], [_FakeItem("prompt_4")]]
      )
      self.assertEqual(
          ckpt2,
          {
              "committed_prompt_ids": ["prompt_3", "prompt_4"],
              "skipped_prompt_ids": ["prompt_2"],
              "resume_skip_count": 2,
          },
      )

      # Run 3 resumes at step=2 from prompt-ID ckpt2: must still skip leading 2
      # items (prompt_0, prompt_1) via dataset_skip_count=2, reject prompt_2..4
      # via admit(), and admit prompt_5, prompt_6 for step 2.
      step_run3 = 0
      run3 = dispatch_window.DispatchWindow(
          max_staleness=0,
          next_batch_fn=lambda: step_run3,
          full_batch_size=2,
          out_of_order_resume=True,
      )
      step_run3 = 2
      self.assertTrue(run3.restore_checkpoint_metadata(ckpt2))
      self.assertTrue(run3.uses_prompt_id_resume)
      self.assertEqual(run3.dataset_skip_count, 2)

      admitted_run3: list[int] = []
      for idx in range(run3.dataset_skip_count, 7):
        if await run3.admit(f"prompt_{idx}"):
          admitted_run3.append(idx)
      self.assertEqual(admitted_run3, [5, 6])
      self.assertEqual(run3.in_flight_prompts, 2)

      # Subsequent checkpoints preserve resume_skip_count=2 alongside new IDs.
      ckpt3 = run3.checkpoint_metadata(
          pending_groups=[[_FakeItem("prompt_5")], [_FakeItem("prompt_6")]]
      )
      self.assertEqual(
          ckpt3,
          {
              "committed_prompt_ids": [
                  "prompt_3",
                  "prompt_4",
                  "prompt_5",
                  "prompt_6",
              ],
              "skipped_prompt_ids": ["prompt_2"],
              "resume_skip_count": 2,
          },
      )

    asyncio.run(_run())

  def test_restore_checkpoint_metadata_rejects_invalid_resume_skip_count(self):
    window = dispatch_window.DispatchWindow(
        max_staleness=0,
        next_batch_fn=lambda: 1,
        full_batch_size=2,
        out_of_order_resume=True,
    )
    with self.assertRaisesRegex(
        ValueError, "resume_skip_count must be non-negative"
    ):
      window.restore_checkpoint_metadata({
          "committed_prompt_ids": ["prompt_0"],
          "skipped_prompt_ids": [],
          "resume_skip_count": -1,
      })
    for bad_skip in (True, "2", 1.5):
      with self.subTest(bad_skip=bad_skip):
        with self.assertRaisesRegex(
            TypeError, "resume_skip_count must be an int"
        ):
          window.restore_checkpoint_metadata({
              "committed_prompt_ids": ["prompt_0"],
              "skipped_prompt_ids": [],
              "resume_skip_count": bad_skip,
          })

  def test_persist_checkpoint_state_on_policy_and_watermark_pruning_bounded(
      self,
  ):
    async def _run():
      step = 0
      window = dispatch_window.DispatchWindow(
          max_staleness=0,
          next_batch_fn=lambda: step,
          full_batch_size=2,
          out_of_order_resume=True,
          persist_checkpoint_state=True,
      )
      # Even at max_staleness=0 with 0 drops, checkpoint_metadata persists.
      self.assertEqual(
          window.checkpoint_metadata(),
          {
              "committed_prompt_ids": [],
              "skipped_prompt_ids": [],
              "committed_traj_ids": [],
              "permanently_dropped_traj_ids": [],
              "resume_skip_count": 0,
          },
      )
      # Run 12 steps (24 prompts, G=2 => 48 trajectories): watermark advances
      # monotonically and keeps active-window ID sets empty after every step!
      for s in range(12):
        p0, p1 = f"p{2 * s}", f"p{2 * s + 1}"
        self.assertTrue(await window.admit(p0, prompt_idx=2 * s))
        self.assertTrue(await window.admit(p1, prompt_idx=2 * s + 1))
        pending = [
            [_FakeTrajItem(p0, 0), _FakeTrajItem(p0, 1)],
            [_FakeTrajItem(p1, 0), _FakeTrajItem(p1, 1)],
        ]
        ckpt = window.checkpoint_metadata(pending_groups=pending)
        self.assertEqual(ckpt["resume_skip_count"], 2 * (s + 1))
        self.assertEqual(ckpt["committed_prompt_ids"], [])
        self.assertEqual(ckpt["committed_traj_ids"], [])
        self.assertEqual(ckpt["permanently_dropped_traj_ids"], [])
        window.record_committed_groups(pending)
        step = s + 1
        window.release()
      self.assertEqual(window.resume_skip_count, 24)
      self.assertEmpty(window.committed_prompt_ids)
      self.assertEmpty(window.committed_traj_ids)

    asyncio.run(_run())

  def test_out_of_order_watermark_bounds_traj_ids_and_prunes_after_restart(
      self,
  ):
    async def _run():
      step = 0
      window = dispatch_window.DispatchWindow(
          max_staleness=1,
          next_batch_fn=lambda: step,
          full_batch_size=2,
          out_of_order_resume=True,
          persist_checkpoint_state=True,
      )
      for idx in range(4):
        self.assertTrue(await window.admit(f"p{idx}", prompt_idx=idx))
      # Out-of-order: p2 and p3 commit while p0 and p1 are still in flight.
      g2 = [_FakeTrajItem("p2", 0), _FakeTrajItem("p2", 1)]
      g3 = [_FakeTrajItem("p3", 0), _FakeTrajItem("p3", 1)]
      # Partial-group poison pill on p1_g0 before p1 finishes!
      window.record_permanently_dropped_traj(_FakeTrajItem("p1", 0))
      ckpt = window.checkpoint_metadata(pending_groups=[g2, g3])
      self.assertEqual(ckpt["resume_skip_count"], 0)
      self.assertEqual(ckpt["committed_prompt_ids"], ["p2", "p3"])
      self.assertEqual(
          ckpt["committed_traj_ids"],
          ["traj_p2_g0", "traj_p2_g1", "traj_p3_g0", "traj_p3_g1"],
      )
      self.assertEqual(ckpt["permanently_dropped_traj_ids"], ["traj_p1_g0"])

      # Crash & restart from ckpt: p1_g0 stays in permanently_dropped_traj_ids,
      # p2/p3 are skipped by admit(), and once p0+p1 complete, watermark jumps
      # to 4 and prunes p0..p3 + all their traj_ids!
      resumed_step = 1
      resumed = dispatch_window.DispatchWindow(
          max_staleness=1,
          next_batch_fn=lambda: resumed_step,
          full_batch_size=2,
          out_of_order_resume=True,
          persist_checkpoint_state=True,
      )
      self.assertTrue(resumed.restore_checkpoint_metadata(ckpt))
      self.assertEqual(resumed.permanently_dropped_traj_ids, {"traj_p1_g0"})
      self.assertEqual(
          resumed.committed_traj_ids,
          {"traj_p2_g0", "traj_p2_g1", "traj_p3_g0", "traj_p3_g1"},
      )
      self.assertTrue(await resumed.admit("p0", prompt_idx=0))
      self.assertTrue(await resumed.admit("p1", prompt_idx=1))
      self.assertFalse(await resumed.admit("p2", prompt_idx=2))
      self.assertFalse(await resumed.admit("p3", prompt_idx=3))
      resumed.record_committed_groups([
          [_FakeTrajItem("p0", 0), _FakeTrajItem("p0", 1)],
          [_FakeTrajItem("p1", 0), _FakeTrajItem("p1", 1)],
      ])
      self.assertEqual(resumed.resume_skip_count, 4)
      self.assertEmpty(resumed.committed_prompt_ids)
      self.assertEmpty(resumed.committed_traj_ids)
      self.assertEmpty(resumed.permanently_dropped_traj_ids)

    asyncio.run(_run())

  def test_watermark_pruning_ignores_prefix_colliding_prompt_ids(self):
    async def _run():
      step = 0
      window = dispatch_window.DispatchWindow(
          max_staleness=1,
          next_batch_fn=lambda: step,
          full_batch_size=2,
          out_of_order_resume=False,
          persist_checkpoint_state=True,
      )
      ckpt = {
          "resume_skip_count": 0,
          "committed_prompt_ids": ["p_g0"],
          "skipped_prompt_ids": [],
          "committed_traj_ids": ["traj_p_g0", "traj_p_g0_g0"],
          "permanently_dropped_traj_ids": ["traj_p_g0_g1"],
      }
      self.assertTrue(window.restore_checkpoint_metadata(ckpt))
      # Draining prompt_id="p" must NOT prune "traj_p_g0_g0" or "traj_p_g0_g1".
      self.assertTrue(await window.admit("p", prompt_idx=0))
      window.record_committed_groups([[_FakeTrajItem("p", 0)]])
      self.assertEqual(window.resume_skip_count, 1)
      self.assertEqual(window.committed_traj_ids, {"traj_p_g0_g0"})
      self.assertEqual(window.permanently_dropped_traj_ids, {"traj_p_g0_g1"})
      # PROMPT_ARRIVAL (out_of_order_resume=False, persist_checkpoint_state)
      # still skips already-committed "p_g0" on admit() and drains watermark.
      self.assertFalse(await window.admit("p_g0", prompt_idx=1))
      self.assertEqual(window.resume_skip_count, 2)
      self.assertEmpty(window.committed_traj_ids)
      self.assertEmpty(window.permanently_dropped_traj_ids)

    asyncio.run(_run())


if __name__ == "__main__":
  absltest.main()
