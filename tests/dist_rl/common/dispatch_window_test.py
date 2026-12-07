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
from tunix.dist_rl.common import dispatch_window


@dataclasses.dataclass
class _FakeItem:
  prompt_id: int | str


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

  def test_rejects_negative_max_dispatch_ahead_batches(self):
    with self.assertRaisesRegex(ValueError, "max_dispatch_ahead_batches"):
      dispatch_window.DispatchWindow(
          max_staleness=2,
          next_batch_fn=lambda: 0,
          max_dispatch_ahead_batches=-1,
      )

  def test_max_dispatch_ahead_batches_defaults_to_and_rejects_above_staleness(
      self,
  ):
    unset = dispatch_window.DispatchWindow(
        max_staleness=2, next_batch_fn=lambda: 0
    )
    self.assertEqual(unset.max_dispatch_ahead_batches, 2)
    with self.assertRaisesRegex(
        ValueError, "max_dispatch_ahead_batches must be <= max_staleness"
    ):
      dispatch_window.DispatchWindow(
          max_staleness=2, next_batch_fn=lambda: 0, max_dispatch_ahead_batches=5
      )

  def test_max_dispatch_ahead_batches_caps_window_capacity(self):
    async def _run():
      step = 0
      window = dispatch_window.DispatchWindow(
          max_staleness=4,
          next_batch_fn=lambda: step,
          full_batch_size=3,
          out_of_order_resume=True,
          max_dispatch_ahead_batches=1,
      )
      admitted: list[int] = []

      async def _dispatch():
        for idx in range(9):
          if await window.admit(f"p_{idx}"):
            admitted.append(idx)

      task = asyncio.create_task(_dispatch())
      await asyncio.sleep(0.01)
      # (max_dispatch_ahead_batches + 1) * full_batch_size = 6 prompts (0..5),
      # not the (max_staleness + 1) * full_batch_size = 15 allowed without it.
      self.assertEqual(admitted, [0, 1, 2, 3, 4, 5])

      window.on_group_filtered([_FakeItem("p_0")])
      await asyncio.sleep(0.01)
      self.assertEqual(admitted, [0, 1, 2, 3, 4, 5, 6])

      step = 1
      window.release()
      await asyncio.wait_for(task, timeout=1.0)
      self.assertEqual(admitted, [0, 1, 2, 3, 4, 5, 6, 7, 8])

    asyncio.run(_run())


if __name__ == "__main__":
  absltest.main()
