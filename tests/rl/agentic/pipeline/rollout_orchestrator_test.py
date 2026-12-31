"""Tests for rollout_orchestrator."""

import asyncio
from collections.abc import Mapping
import math
import threading
import time
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from tunix.rl.agentic import utils
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.agents import base_agent
from tunix.rl.agentic.environments import base_environment
from tunix.rl.agentic.pipeline import rollout_orchestrator


# Mock classes for dependencies
class MockAgent(base_agent.ConversationAgentBase):
  """A mock agent."""

  def __init__(self):
    super().__init__('')

  def update_from_model(self, response: str, **kwargs) -> agent_types.Action:
    return agent_types.Action()


class MockEnv(base_environment.BaseTaskEnv):
  """A mock environment."""

  def __init__(
      self, task: Mapping[str, Any] | None = None, env_id: int = 0, **kwargs
  ):
    super().__init__(task=task, **kwargs)
    self.env_id = env_id

  def _initial_observation(self):
    return {'obs': f'initial_obs_{self.env_id}'}

  def _step_impl(self, action):
    return base_environment.EnvStepResult(
        observation={'obs': f'next_obs_{self.env_id}'},
        reward=1.0,
        done=False,
        info={},
    )


class RolloutOrchestratorTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.collect_patcher = mock.patch.object(
        rollout_orchestrator.RolloutOrchestrator,
        '_collect_trajectory',
        new_callable=mock.AsyncMock,
    )
    self.mock_collect = self.collect_patcher.start()
    self.addCleanup(self.collect_patcher.stop)

  @parameterized.named_parameters(
      dict(
          testcase_name='num_generations_1_batch_size_2',
          num_pairs=3,
          num_generations=1,
          batch_size=2,
      ),
      dict(
          testcase_name='num_generations_2_batch_size_2',
          num_pairs=4,
          num_generations=2,
          batch_size=2,
      ),
      dict(
          testcase_name='num_generations_1_batch_size_5',
          num_pairs=5,
          num_generations=1,
          batch_size=5,
      ),
      dict(
          testcase_name='num_generations_3_batch_size_3',
          num_pairs=6,
          num_generations=3,
          batch_size=3,
      ),
      dict(
          testcase_name='num_generations_2_batch_size_4',
          num_pairs=6,
          num_generations=2,
          batch_size=4,
      ),
  )
  def test_streaming_successful_run(
      self, num_pairs, num_generations, batch_size
  ):
    asyncio.run(
        self._test_streaming_successful_run(
            num_pairs, num_generations, batch_size
        )
    )

  async def _test_streaming_successful_run(
      self, num_pairs, num_generations, batch_size
  ):
    orchestrator = rollout_orchestrator.RolloutOrchestrator(
        max_concurrency=2,
        rollout_sync_lock=utils.RolloutSyncLock(),
    )

    def pair_generator():
      for i in range(num_pairs):
        yield MockAgent(), MockEnv(env_id=i, group_id=0, pair_index=i)

    async def side_effect_fn(*args, **kwargs):
      env = args[1]
      return {'trajectory': [f'traj_for_env_{env.env_id}']}

    self.mock_collect.side_effect = side_effect_fn

    producer_task = asyncio.create_task(
        orchestrator.run_producers_from_stream(
            pairs_stream=pair_generator(),
            num_generations=num_generations,
            group_key_fn=lambda i, env, traj: i // num_generations,
        )
    )
    await asyncio.sleep(0)

    batches = []
    async for batch in orchestrator.yield_batches(batch_size=batch_size):
      batches.append(batch)
    await producer_task

    # Check if the orchestrator yields the correct number of batches.
    self.assertLen(batches, math.ceil(num_pairs / batch_size))
    for batch in batches:
      self.assertLessEqual(len(batch), batch_size)
      if num_generations > 1 and batch_size <= num_generations:
        # If num_generations > 1 and batch_size <= num_generations, items in a
        # batch are expected to come from the same group.
        group_ids = set(item.prompt_id for item in batch)
        self.assertLen(group_ids, 1)

    all_items = []
    for batch in batches:
      all_items.extend(batch)

    self.assertLen(all_items, num_pairs)

    pair_indices = sorted([item.group_index for item in all_items])
    self.assertEqual(pair_indices, list(range(num_pairs)))

    items_by_group = {}
    for item in all_items:
      self.assertEqual(
          item.traj, {'trajectory': [f'traj_for_env_{item.group_index}']}
      )
      self.assertEqual(item.prompt_id, item.group_index // num_generations)
      if item.prompt_id not in items_by_group:
        items_by_group[item.prompt_id] = []
      items_by_group[item.prompt_id].append(item)

    self.assertLen(items_by_group, num_pairs // num_generations)
    for group_id in items_by_group:
      self.assertLen(items_by_group[group_id], num_generations)
      pair_indices_in_group = sorted(
          [item.group_index for item in items_by_group[group_id]]
      )
      expected_pair_indices = list(
          range(
              group_id * num_generations,
              group_id * num_generations + num_generations,
          )
      )
      self.assertEqual(pair_indices_in_group, expected_pair_indices)

  def test_streaming_producer_runner_exception(self):
    asyncio.run(self._test_streaming_producer_runner_exception())

  async def _test_streaming_producer_runner_exception(self):
    orchestrator = rollout_orchestrator.RolloutOrchestrator(
        max_concurrency=2,
        rollout_sync_lock=utils.RolloutSyncLock(),
    )
    num_pairs = 5
    failing_pair_index = 2

    def pair_generator():
      for i in range(num_pairs):
        yield MockAgent(), MockEnv(env_id=i, group_id=0, pair_index=i)

    async def failing_side_effect(*args, **kwargs):
      env = args[1]
      if env.env_id == failing_pair_index:
        raise ValueError('Collection failed!')
      return {'trajectory': [f'traj_for_env_{env.env_id}']}

    self.mock_collect.side_effect = failing_side_effect

    producer_task = asyncio.create_task(
        orchestrator.run_producers_from_stream(
            pairs_stream=pair_generator(),
            num_generations=1,
            group_key_fn=lambda i, *_: i,
        )
    )
    await asyncio.sleep(0)
    with self.assertRaisesRegex(ValueError, 'Collection failed!'):
      # Consumer loop.
      async for _ in orchestrator.yield_batches(batch_size=1):
        pass
      # Await producer to get the exception if not raised during consumption.
      await producer_task

  def test_streaming_generator_exception(self):
    asyncio.run(self._test_streaming_generator_exception())

  async def _test_streaming_generator_exception(self):
    orchestrator = rollout_orchestrator.RolloutOrchestrator(
        max_concurrency=2,
        rollout_sync_lock=utils.RolloutSyncLock(),
    )
    failing_pair_index = 2

    def faulty_generator():
      for i in range(5):
        if i == failing_pair_index:
          raise ValueError('Generator failed!')
        yield MockAgent(), MockEnv(env_id=i, group_id=0, pair_index=i)

    self.mock_collect.side_effect = None
    self.mock_collect.return_value = {'trajectory': ['mock_traj']}

    producer_task = asyncio.create_task(
        orchestrator.run_producers_from_stream(
            pairs_stream=faulty_generator(),
            num_generations=1,
            group_key_fn=lambda i, *_: i,
        )
    )
    await asyncio.sleep(0)
    with self.assertRaisesRegex(ValueError, 'Generator failed!'):
      async for _ in orchestrator.yield_batches(batch_size=1):
        pass
      await producer_task

  async def _wait_until(self, predicate, msg, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
      if time.monotonic() > deadline:
        raise TimeoutError(msg)
      await asyncio.sleep(0.001)

  @parameterized.named_parameters(
      dict(testcase_name='concurrency_2', max_concurrency=2),
      dict(testcase_name='concurrency_32', max_concurrency=32),
  )
  def test_weight_sync_does_not_deadlock_with_concurrency(
      self, max_concurrency
  ):
    lock = utils.RolloutSyncLock()
    num_pairs = max_concurrency * 2
    first_rollout_entered = threading.Event()
    sync_errors: list[BaseException] = []
    sync_count = 0

    def trainer_loop():
      nonlocal sync_count
      try:
        if not first_rollout_entered.wait(timeout=10.0):
          raise TimeoutError('Timed out waiting for first rollout to start.')
        for _ in range(2):
          lock.acquire_weight_sync()
          try:
            if lock._rollouts != 0 or lock._weight_syncs != 1:
              raise AssertionError(
                  'Invalid lock state during weight sync:'
                  f' _rollouts={lock._rollouts},'
                  f' _weight_syncs={lock._weight_syncs}'
              )
            sync_count += 1
          finally:
            lock.release_weight_sync()
      except BaseException as exc:  # pylint: disable=broad-except
        sync_errors.append(exc)

    async def run_orchestrator():
      orchestrator = rollout_orchestrator.RolloutOrchestrator(
          max_concurrency=max_concurrency,
          rollout_sync_lock=lock,
      )
      pair0_can_finish = asyncio.Event()
      pair1_yielding = asyncio.Event()
      mutual_exclusion_violations: list[tuple[int, int]] = []

      async def pair_generator():
        yield MockAgent(), MockEnv(env_id=0, group_id=0, pair_index=0)
        await self._wait_until(
            lambda: lock._weight_syncs_waiting > 0,
            'Timed out waiting for weight sync request.',
        )
        pair1_yielding.set()
        for i in range(1, num_pairs):
          yield MockAgent(), MockEnv(env_id=i, group_id=0, pair_index=i)

      async def release_pair0_after_waiter_blocks():
        await pair1_yielding.wait()
        # Wait deterministically until a subsequent runner blocks on the lock
        # while the trainer thread is waiting in acquire_weight_sync().
        await self._wait_until(
            lambda: bool(lock._async_rollout_waiters),
            'Timed out waiting for async rollout waiter.',
        )
        pair0_can_finish.set()

      async def side_effect_fn(*args, **kwargs):
        del kwargs
        env = args[1]
        if lock._weight_syncs != 0:
          mutual_exclusion_violations.append(
              (lock._rollouts, lock._weight_syncs)
          )
        if env.env_id == 0:
          first_rollout_entered.set()
          await pair0_can_finish.wait()
        else:
          await asyncio.sleep(0)
        return {'trajectory': [f'traj_for_env_{env.env_id}']}

      self.mock_collect.side_effect = side_effect_fn

      trainer_thread = threading.Thread(target=trainer_loop, daemon=True)
      trainer_thread.start()
      release_task = asyncio.create_task(release_pair0_after_waiter_blocks())
      producer_task = asyncio.create_task(
          orchestrator.run_producers_from_stream(
              pairs_stream=pair_generator(),
              num_generations=1,
              group_key_fn=lambda i, *_: i,
          )
      )
      await asyncio.sleep(0)

      batches = []
      async for batch in orchestrator.yield_batches(batch_size=max_concurrency):
        batches.append(batch)
      await producer_task
      await release_task
      trainer_thread.join(timeout=10.0)
      self.assertFalse(trainer_thread.is_alive())
      self.assertEmpty(mutual_exclusion_violations)
      return batches

    result_holder: list[Any] = []
    loop_errors: list[BaseException] = []

    def run_loop():
      try:
        result_holder.append(asyncio.run(run_orchestrator()))
      except BaseException as exc:  # pylint: disable=broad-except
        loop_errors.append(exc)

    loop_thread = threading.Thread(target=run_loop, daemon=True)
    loop_thread.start()
    loop_thread.join(timeout=15.0)
    self.assertFalse(
        loop_thread.is_alive(),
        f'RolloutOrchestrator deadlocked with max_concurrency={max_concurrency}'
        f' (_rollouts={lock._rollouts},'
        f' _weight_syncs_waiting={lock._weight_syncs_waiting})',
    )
    self.assertEmpty(loop_errors)
    self.assertEmpty(sync_errors)
    self.assertEqual(sync_count, 2)
    collected_indices = []
    for batch in result_holder[0]:
      for item in batch:
        collected_indices.append(item.group_index)
    collected_indices.sort()
    self.assertEqual(collected_indices, list(range(num_pairs)))
    self.assertEqual(lock._rollouts, 0)
    self.assertEqual(lock._weight_syncs, 0)

  def test_runner_cancellation_unblocks_weight_sync(self):
    asyncio.run(self._test_runner_cancellation_unblocks_weight_sync())

  async def _test_runner_cancellation_unblocks_weight_sync(self):
    lock = utils.RolloutSyncLock()
    orchestrator = rollout_orchestrator.RolloutOrchestrator(
        max_concurrency=2,
        rollout_sync_lock=lock,
    )
    episode_started = asyncio.Event()
    trainer_acquired = threading.Event()
    trainer_errors: list[BaseException] = []

    async def pair_generator():
      yield MockAgent(), MockEnv(env_id=0, group_id=0, pair_index=0)
      await self._wait_until(
          lambda: lock._weight_syncs_waiting > 0,
          'Trainer did not enter acquire_weight_sync().',
          timeout=5.0,
      )
      # Yield a second runner while the trainer waits so pair 1 blocks inside
      # acquire_rollout_async() while pair 0 is mid-episode.
      yield MockAgent(), MockEnv(env_id=1, group_id=0, pair_index=1)

    async def blocking_side_effect(*args, **kwargs):
      del args, kwargs
      episode_started.set()
      await asyncio.Future()

    self.mock_collect.side_effect = blocking_side_effect

    def trainer_sync():
      try:
        lock.acquire_weight_sync()
        try:
          if lock._rollouts != 0 or lock._weight_syncs != 1:
            raise AssertionError(
                f'Unexpected lock state: _rollouts={lock._rollouts}, '
                f'_weight_syncs={lock._weight_syncs}'
            )
          trainer_acquired.set()
        finally:
          lock.release_weight_sync()
      except BaseException as exc:  # pylint: disable=broad-except
        trainer_errors.append(exc)

    producer_task = asyncio.create_task(
        orchestrator.run_producers_from_stream(
            pairs_stream=pair_generator(),
            num_generations=1,
            group_key_fn=lambda i, *_: i,
        )
    )
    await asyncio.sleep(0)
    consumer_gen = orchestrator.yield_batches(batch_size=1)
    consumer_task = asyncio.create_task(consumer_gen.__anext__())

    await asyncio.wait_for(episode_started.wait(), timeout=5.0)
    trainer_thread = threading.Thread(target=trainer_sync, daemon=True)
    trainer_thread.start()
    await self._wait_until(
        lambda: len(lock._async_rollout_waiters) == 1,
        'Second runner did not block in acquire_rollout_async().',
        timeout=5.0,
    )

    consumer_task.cancel()
    with self.assertRaises(StopAsyncIteration):
      await consumer_task
    await consumer_gen.aclose()
    producer_task.cancel()
    with self.assertRaises(asyncio.CancelledError):
      await producer_task

    trainer_thread.join(timeout=5.0)
    self.assertFalse(trainer_thread.is_alive())
    self.assertTrue(trainer_acquired.is_set())
    self.assertEmpty(trainer_errors)
    self.assertEmpty(lock._async_rollout_waiters)
    self.assertEqual(lock._rollouts, 0)
    self.assertEqual(lock._weight_syncs, 0)


if __name__ == '__main__':
  absltest.main()
