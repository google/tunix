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

"""Tests for agentic utility functions."""

import asyncio
import gc
import threading
import time
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.rl.agentic import utils


class RecentMessagesTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          'empty_list',
          [],
          (None, []),
      ),
      (
          'no_assistant_message',
          [
              {'role': 'user', 'content': 'Hello'},
              {'role': 'tool', 'content': 'Tool output'},
          ],
          (
              None,
              [
                  {'role': 'user', 'content': 'Hello'},
                  {'role': 'tool', 'content': 'Tool output'},
              ],
          ),
      ),
      (
          'only_assistant_message',
          [{'role': 'assistant', 'content': 'Hi there'}],
          ({'role': 'assistant', 'content': 'Hi there'}, []),
      ),
      (
          'multiple_turns',
          [
              {'role': 'user', 'content': 'Hi'},
              {'role': 'assistant', 'content': 'Hello!'},
              {'role': 'user', 'content': 'How are you?'},
              {'role': 'assistant', 'content': 'I am fine.'},
              {'role': 'user', 'content': 'Good.'},
          ],
          (
              {'role': 'assistant', 'content': 'I am fine.'},
              [{'role': 'user', 'content': 'Good.'}],
          ),
      ),
      (
          'multiple_env_messages_after_last_assistant',
          [
              {'role': 'assistant', 'content': 'Thinking...'},
              {'role': 'user', 'content': 'Query'},
              {'role': 'tool', 'content': 'Result'},
              {'role': 'user', 'content': 'Another query'},
          ],
          (
              {'role': 'assistant', 'content': 'Thinking...'},
              [
                  {'role': 'user', 'content': 'Query'},
                  {'role': 'tool', 'content': 'Result'},
                  {'role': 'user', 'content': 'Another query'},
              ],
          ),
      ),
      (
          'no_env_messages_after_last_assistant',
          [
              {'role': 'user', 'content': 'Hi'},
              {'role': 'assistant', 'content': 'Hello!'},
          ],
          ({'role': 'assistant', 'content': 'Hello!'}, []),
      ),
  )
  def test_get_recent_assistant_user_messages(self, messages, expected_output):
    self.assertEqual(
        utils.get_recent_assistant_user_messages(messages), expected_output
    )
    self.assertEqual(
        utils.get_recent_assistant_message(messages), expected_output[0]
    )
    self.assertEqual(
        utils.get_recent_env_messages(messages), expected_output[1]
    )


class ConvertMessagesToStringTest(parameterized.TestCase):

  def test_convert_messages_to_string_with_numpy_array_string(self):
    message = {'role': 'user', 'content': np.array(['hello'])}
    expected_output = {'role': 'user', 'content': 'hello'}
    self.assertEqual(utils.convert_messages_to_string(message), expected_output)

  def test_convert_messages_to_string_with_none_content(self):
    message = {'role': 'system', 'content': None}
    expected_output = {'role': 'system', 'content': ''}
    self.assertEqual(utils.convert_messages_to_string(message), expected_output)

  def test_convert_messages_to_string_with_numpy_array_int_fails(self):
    message = {'role': 'user', 'content': np.array([1])}
    with self.assertRaisesRegex(
        ValueError,
        'Message field content must be a string after preprocessing, got <class'
        " 'int'>.",
    ):
      utils.convert_messages_to_string(message)


class MessagesToTokensTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.mock_tokenizer = mock.Mock(spec=['encode', 'dedup_bos_ids'])
    self.mock_parser = mock.Mock(spec=['parse', 'assistant_token'])
    self.mock_parser.assistant_token = ''

    # Simple tokenizer mock: returns list of char codes
    self.mock_tokenizer.encode.side_effect = lambda s, add_special_tokens: [
        ord(c) for c in s
    ]
    self.mock_tokenizer.dedup_bos_ids.side_effect = lambda x: x

    # Simple parser mock: returns a formatted string
    def parse_side_effect(messages, add_generation_prompt, is_first_msg):
      msg = messages[0]
      text = f'role:{msg["role"]} content:{msg["content"]}'
      if is_first_msg:
        text = f'first:{text}'
      if add_generation_prompt:
        text = f'{text}:gen'
      return text

    self.mock_parser.parse.side_effect = parse_side_effect

  def test_empty_messages(self):
    tokens, masks = utils.tokenize_and_generate_masks(
        messages=[],
        tokenizer=self.mock_tokenizer,
        parser=self.mock_parser,
    )
    self.assertEqual(tokens, [])
    self.assertEqual(masks, [])

  def test_single_user_message(self):
    messages = [{'role': 'user', 'content': 'hi'}]
    expected_text = 'role:user content:hi'
    expected_tokens = [ord(c) for c in expected_text]

    tokens, masks = utils.tokenize_and_generate_masks(
        messages=messages,
        tokenizer=self.mock_tokenizer,
        parser=self.mock_parser,
    )

    self.assertEqual(tokens, expected_tokens)
    self.assertEqual(masks, [0] * len(expected_tokens))
    self.mock_parser.parse.assert_called_once_with(
        messages=[messages[0]], add_generation_prompt=False, is_first_msg=False
    )

  def test_single_assistant_message(self):
    messages = [{'role': 'assistant', 'content': 'hello'}]
    expected_text = 'role:assistant content:hello'
    expected_tokens = [ord(c) for c in expected_text]

    tokens, masks = utils.tokenize_and_generate_masks(
        messages=messages,
        tokenizer=self.mock_tokenizer,
        parser=self.mock_parser,
    )

    self.assertEqual(tokens, expected_tokens)
    self.assertEqual(masks, [1] * len(expected_tokens))
    self.mock_parser.parse.assert_called_once_with(
        messages=[messages[0]], add_generation_prompt=False, is_first_msg=False
    )

  def test_multiple_messages(self):
    messages = [
        {'role': 'user', 'content': 'hi'},
        {'role': 'assistant', 'content': 'hello'},
    ]
    text1 = 'role:user content:hi'
    tokens1 = [ord(c) for c in text1]
    masks1 = [0] * len(tokens1)

    text2 = 'role:assistant content:hello'
    tokens2 = [ord(c) for c in text2]
    masks2 = [1] * len(tokens2)

    tokens, masks = utils.tokenize_and_generate_masks(
        messages=messages,
        tokenizer=self.mock_tokenizer,
        parser=self.mock_parser,
    )

    self.assertEqual(tokens, tokens1 + tokens2)
    self.assertEqual(masks, masks1 + masks2)
    self.assertEqual(self.mock_parser.parse.call_count, 2)

  def test_with_contains_first_msg(self):
    messages = [
        {'role': 'user', 'content': 'hi'},
        {'role': 'assistant', 'content': 'hello'},
    ]
    utils.tokenize_and_generate_masks(
        messages=messages,
        tokenizer=self.mock_tokenizer,
        parser=self.mock_parser,
        contains_first_msg=True,
    )
    calls = self.mock_parser.parse.call_args_list
    self.assertEqual(len(calls), 2)
    self.assertEqual(
        calls[0],
        mock.call(
            messages=[messages[0]],
            add_generation_prompt=False,
            is_first_msg=True,
        ),
    )
    self.assertEqual(
        calls[1],
        mock.call(
            messages=[messages[1]],
            add_generation_prompt=False,
            is_first_msg=False,
        ),
    )

  def test_with_contains_generation_msg(self):
    messages = [
        {'role': 'user', 'content': 'hi'},
        {'role': 'assistant', 'content': 'hello'},
    ]
    utils.tokenize_and_generate_masks(
        messages=messages,
        tokenizer=self.mock_tokenizer,
        parser=self.mock_parser,
        contains_generation_msg=True,
    )
    calls = self.mock_parser.parse.call_args_list
    self.assertEqual(len(calls), 2)
    self.assertEqual(
        calls[0],
        mock.call(
            messages=[messages[0]],
            add_generation_prompt=False,
            is_first_msg=False,
        ),
    )
    self.assertEqual(
        calls[1],
        mock.call(
            messages=[messages[1]],
            add_generation_prompt=True,
            is_first_msg=False,
        ),
    )

  def test_with_assistant_token_stripping(self):
    self.mock_parser.assistant_token = '<|asst|>'

    def parse_side_effect_with_token(messages, **kwargs):
      del kwargs
      msg = messages[0]
      text = f'content:{msg["content"]}'
      if msg['role'] == 'assistant':
        text = f'<|asst|>{text}'
      return text

    self.mock_parser.parse.side_effect = parse_side_effect_with_token

    messages = [{'role': 'assistant', 'content': 'hi'}]
    expected_text = 'content:hi'  # The token should be stripped
    expected_tokens = [ord(c) for c in expected_text]

    tokens, masks = utils.tokenize_and_generate_masks(
        messages=messages,
        tokenizer=self.mock_tokenizer,
        parser=self.mock_parser,
    )

    self.assertEqual(tokens, expected_tokens)
    self.assertEqual(masks, [1] * len(expected_tokens))
    self.mock_tokenizer.encode.assert_called_once_with(
        expected_text, add_special_tokens=False
    )

  def test_with_preprocess_messages(self):
    mock_parser_with_preprocess = mock.Mock(
        spec=['parse', 'assistant_token', 'preprocess_messages']
    )
    mock_parser_with_preprocess.assistant_token = ''
    mock_parser_with_preprocess.parse.side_effect = (
        self.mock_parser.parse.side_effect
    )
    messages = [
        {'role': 'system', 'content': 'system'},
        {'role': 'user', 'content': 'user'},
    ]
    processed_messages = [{'role': 'user', 'content': 'processed'}]
    mock_parser_with_preprocess.preprocess_messages.return_value = (
        processed_messages
    )

    utils.tokenize_and_generate_masks(
        messages=messages,
        tokenizer=self.mock_tokenizer,
        parser=mock_parser_with_preprocess,
    )

    mock_parser_with_preprocess.preprocess_messages.assert_called_once_with(
        messages
    )
    # Check that parse was called on the preprocessed message.
    calls = mock_parser_with_preprocess.parse.call_args_list
    self.assertEqual(len(calls), 1)
    self.assertEqual(
        calls[0],
        mock.call(
            messages=[processed_messages[0]],
            add_generation_prompt=False,
            is_first_msg=False,
        ),
    )

  def test_with_tokenizer_without_add_special_tokens_arg(self):
    mock_tokenizer_simple = mock.Mock(spec=['encode', 'dedup_bos_ids'])
    # Simple tokenizer mock: returns list of char codes
    mock_tokenizer_simple.encode.side_effect = lambda s: [ord(c) for c in s]
    mock_tokenizer_simple.dedup_bos_ids.side_effect = lambda x: x

    messages = [{'role': 'user', 'content': 'hi'}]
    expected_text = 'role:user content:hi'
    expected_tokens = [ord(c) for c in expected_text]

    tokens, masks = utils.tokenize_and_generate_masks(
        messages=messages,
        tokenizer=mock_tokenizer_simple,
        parser=self.mock_parser,
    )

    self.assertEqual(tokens, expected_tokens)
    self.assertEqual(masks, [0] * len(expected_tokens))
    mock_tokenizer_simple.encode.assert_called_with(expected_text)


class TokenContinuityTest(absltest.TestCase):
  """The later-turn prompt is the owned first prompt plus every recorded turn."""

  @staticmethod
  def _step(sampled, suffix, env):
    from tunix.rl.agentic.agents import agent_types  # pylint: disable=g-import-not-at-top

    return agent_types.Step(
        assistant_tokens=np.array(sampled + suffix, dtype=np.int32),
        env_tokens=np.array(env, dtype=np.int32),
    )

  def test_continuation_is_prompt_plus_assistant_suffix_and_environment(self):
    from types import SimpleNamespace  # pylint: disable=g-import-not-at-top

    trajectory = SimpleNamespace(
        prompt_tokens=np.array([0, 0, 0, 100, 101]),  # left padded
        prompt_length=3,
        steps=[
            self._step([10, 11], [90], [20, 21]),
            self._step([12], [90], [22]),
        ],
    )
    expected = [0, 100, 101, 10, 11, 90, 20, 21, 12, 90, 22]
    result = utils.continuation_prompt_tokens(trajectory)
    np.testing.assert_array_equal(result, expected)
    trajectory.steps[0].assistant_tokens[0] += 1  # result must not alias steps
    np.testing.assert_array_equal(result, expected)

  def test_parser_may_only_append_to_sampled_tokens(self):
    np.testing.assert_array_equal(
        utils.assistant_with_suffix([0, 7], [0, 7, 9], 1), [0, 7, 9]
    )
    with self.assertRaisesRegex(ValueError, 'only append'):
      utils.assistant_with_suffix([1], [2, 9], 1)  # prefix changed
    with self.assertRaisesRegex(ValueError, 'only append'):
      utils.assistant_with_suffix([1], [1, 9], 0)  # miscounted suffix

  def test_continuation_prompt_tokens_handles_none_env_tokens(self):
    from types import SimpleNamespace  # pylint: disable=g-import-not-at-top
    from tunix.rl.agentic.agents import agent_types  # pylint: disable=g-import-not-at-top

    trajectory = SimpleNamespace(
        prompt_tokens=np.array([0, 0, 100, 101]),
        prompt_length=2,
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([10, 11, 90], dtype=np.int32),
                env_tokens=None,
            )
        ],
    )
    result = utils.continuation_prompt_tokens(trajectory)
    np.testing.assert_array_equal(result, [100, 101, 10, 11, 90])

  def test_tokenize_and_generate_masks_dedup_bos_slices_masks(self):
    mock_tokenizer = mock.MagicMock()
    mock_tokenizer.encode.side_effect = [
        [2, 2, 10, 11],  # two leading BOS tokens (id=2)
        [20, 21],
    ]
    mock_tokenizer.dedup_bos_ids.side_effect = lambda toks: toks[1:]
    mock_parser = mock.MagicMock()
    mock_parser.preprocess_messages.side_effect = lambda m: m
    mock_parser.assistant_token = '<assistant>'
    mock_parser.parse.return_value = 'parsed'

    messages = [
        {'role': 'user', 'content': 'hello'},
        {'role': 'assistant', 'content': 'world'},
    ]
    tokens, masks = utils.tokenize_and_generate_masks(
        messages,
        tokenizer=mock_tokenizer,
        parser=mock_parser,
        contains_first_msg=True,
        contains_generation_msg=False,
    )
    self.assertEqual(tokens, [2, 10, 11, 20, 21])
    self.assertEqual(masks, [0, 0, 0, 1, 1])


class RolloutSyncLockTest(absltest.TestCase):

  async def _wait_until(self, predicate, msg, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
      if time.monotonic() > deadline:
        self.fail(msg)
      await asyncio.sleep(0.001)

  @staticmethod
  def _start_worker(
      target, errors: list[BaseException], *args
  ) -> threading.Thread:
    def _wrapped():
      try:
        target(*args)
      except BaseException as exc:  # pylint: disable=broad-except
        # Capture any worker-thread failure (including AssertionError and
        # unexpected BaseException) so the main thread asserts it after join().
        errors.append(exc)

    thread = threading.Thread(target=_wrapped, daemon=True)
    thread.start()
    return thread

  def test_acquire_rollout_async_writer_preference_back_to_back_syncs(self):
    async def _run():
      lock = utils.RolloutSyncLock()
      events: list[str] = []
      worker_errors: list[BaseException] = []
      w1_acquired = threading.Event()
      w1_release = threading.Event()
      w2_acquired = threading.Event()
      w2_release = threading.Event()
      self.addCleanup(w1_release.set)
      self.addCleanup(w2_release.set)

      def run_sync(name, acquired_evt, release_evt):
        lock.acquire_weight_sync()
        try:
          self.assertEqual(lock._rollouts, 0)
          self.assertEqual(lock._weight_syncs, 1)
          events.append(f'{name}_enter')
          acquired_evt.set()
          self.assertTrue(release_evt.wait(timeout=5.0))
          events.append(f'{name}_exit')
        finally:
          lock.release_weight_sync()

      await lock.acquire_rollout_async()
      self.assertEqual(lock._rollouts, 1)

      w1_thread = self._start_worker(
          run_sync, worker_errors, 'w1', w1_acquired, w1_release
      )
      await self._wait_until(
          lambda: lock._weight_syncs_waiting >= 1,
          'Timed out waiting for w1 to wait on lock.',
      )

      r2_task = asyncio.create_task(lock.acquire_rollout_async())
      await asyncio.sleep(0)
      self.assertFalse(r2_task.done())
      self.assertLen(lock._async_rollout_waiters, 1)
      r2_waiter = lock._async_rollout_waiters[0][1]

      w2_thread = self._start_worker(
          run_sync, worker_errors, 'w2', w2_acquired, w2_release
      )
      await self._wait_until(
          lambda: lock._weight_syncs_waiting >= 2,
          'Timed out waiting for w2 to wait on lock.',
      )

      lock.release_rollout()
      self.assertTrue(w1_acquired.wait(timeout=5.0))
      await asyncio.sleep(0)
      self.assertFalse(r2_task.done())
      self.assertFalse(r2_waiter.done())
      self.assertEqual(lock._rollouts, 0)
      self.assertEqual(lock._weight_syncs, 1)

      w1_release.set()
      w1_thread.join(timeout=5.0)
      self.assertFalse(w1_thread.is_alive())

      self.assertTrue(w2_acquired.wait(timeout=5.0))
      await asyncio.sleep(0)
      self.assertFalse(r2_task.done())
      # Releasing w1 while w2 is queued must not wake r2's waiter future.
      self.assertFalse(r2_waiter.done())
      self.assertLen(lock._async_rollout_waiters, 1)
      self.assertIs(lock._async_rollout_waiters[0][1], r2_waiter)
      self.assertEqual(lock._rollouts, 0)
      self.assertEqual(lock._weight_syncs, 1)

      w2_release.set()
      w2_thread.join(timeout=5.0)
      self.assertFalse(w2_thread.is_alive())
      self.assertEmpty(worker_errors)

      await asyncio.wait_for(r2_task, timeout=5.0)
      events.append('r2_acquired')
      self.assertEqual(lock._rollouts, 1)
      self.assertEqual(lock._weight_syncs, 0)
      lock.release_rollout()
      self.assertEqual(lock._rollouts, 0)
      self.assertEqual(
          events,
          ['w1_enter', 'w1_exit', 'w2_enter', 'w2_exit', 'r2_acquired'],
      )

    asyncio.run(_run())

  def test_acquire_rollout_async_rechecks_after_wake_when_new_sync_acquires(
      self,
  ):
    async def _run():
      lock = utils.RolloutSyncLock()
      lock.acquire_weight_sync()

      r_task = asyncio.create_task(lock.acquire_rollout_async())
      await asyncio.sleep(0)
      self.assertFalse(r_task.done())
      self.assertLen(lock._async_rollout_waiters, 1)
      first_waiter = lock._async_rollout_waiters[0][1]

      # Release queues _resolve_waiter(first_waiter), then a new sync grabs
      # the lock in the same tick before r_task resumes. First sleep(0) runs
      # _resolve_waiter; second sleep(0) resumes r_task to re-check and re-wait.
      lock.release_weight_sync()
      lock.acquire_weight_sync()
      await asyncio.sleep(0)
      await asyncio.sleep(0)

      self.assertTrue(first_waiter.done())
      self.assertFalse(r_task.done())
      self.assertEqual(lock._rollouts, 0)
      self.assertEqual(lock._weight_syncs, 1)
      self.assertLen(lock._async_rollout_waiters, 1)
      self.assertIsNot(lock._async_rollout_waiters[0][1], first_waiter)

      lock.release_weight_sync()
      await asyncio.wait_for(r_task, timeout=5.0)
      self.assertEqual(lock._rollouts, 1)
      lock.release_rollout()
      self.assertEqual(lock._rollouts, 0)
      self.assertEqual(lock._weight_syncs, 0)
      self.assertEmpty(lock._async_rollout_waiters)

    asyncio.run(_run())

  def test_acquire_rollout_async_cancellation_leaves_zero_rollouts(self):
    async def _run():
      loop = asyncio.get_running_loop()
      loop_errors: list[dict[str, object]] = []
      loop.set_exception_handler(lambda _, ctx: loop_errors.append(ctx))

      lock = utils.RolloutSyncLock()
      sync_acquired = threading.Event()
      sync_errors: list[BaseException] = []

      await lock.acquire_rollout_async()
      self.assertEqual(lock._rollouts, 1)

      def run_sync():
        try:
          lock.acquire_weight_sync()
          try:
            if lock._rollouts != 0 or lock._weight_syncs != 1:
              raise AssertionError(
                  f'Invalid state: _rollouts={lock._rollouts}, '
                  f'_weight_syncs={lock._weight_syncs}'
              )
            sync_acquired.set()
          finally:
            lock.release_weight_sync()
        except BaseException as exc:  # pylint: disable=broad-except
          sync_errors.append(exc)

      sync_thread = threading.Thread(target=run_sync, daemon=True)
      sync_thread.start()
      await self._wait_until(
          lambda: lock._weight_syncs_waiting > 0,
          'Timed out waiting for sync thread.',
      )

      waiter_task = asyncio.create_task(lock.acquire_rollout_async())
      await asyncio.sleep(0)
      self.assertLen(lock._async_rollout_waiters, 1)

      waiter_task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await waiter_task
      self.assertEmpty(lock._async_rollout_waiters)
      self.assertEqual(lock._rollouts, 1)

      lock.release_rollout()
      sync_thread.join(timeout=5.0)
      self.assertFalse(sync_thread.is_alive())
      self.assertTrue(sync_acquired.is_set())
      self.assertEmpty(sync_errors)
      self.assertEqual(lock._rollouts, 0)
      self.assertEqual(lock._weight_syncs, 0)

      # Race 1: cancel before the queued _resolve_waiter callback runs;
      # draining the loop verifies _resolve_waiter checks waiter.done().
      lock.acquire_weight_sync()
      raced_task = asyncio.create_task(lock.acquire_rollout_async())
      await asyncio.sleep(0)
      lock.release_weight_sync()
      raced_task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await raced_task
      await asyncio.sleep(0)
      self.assertEmpty(loop_errors)
      self.assertEmpty(lock._async_rollout_waiters)
      self.assertEqual(lock._rollouts, 0)

      # Race 2: _resolve_waiter resolves the future first, then the task is
      # cancelled on the same tick before resuming.
      lock.acquire_weight_sync()
      raced_task_post_wake = asyncio.create_task(lock.acquire_rollout_async())
      await asyncio.sleep(0)
      lock.release_weight_sync()
      loop.call_soon(raced_task_post_wake.cancel)
      with self.assertRaises(asyncio.CancelledError):
        await raced_task_post_wake
      await asyncio.sleep(0)
      self.assertEmpty(loop_errors)
      self.assertEmpty(lock._async_rollout_waiters)
      self.assertEqual(lock._rollouts, 0)

      # Verify a subsequent weight sync is not blocked by leaked _rollouts.
      lock.acquire_weight_sync()
      lock.release_weight_sync()

    asyncio.run(_run())

  def test_release_weight_sync_closed_loop_safety_and_error_propagation(self):
    lock = utils.RolloutSyncLock()
    lock.acquire_weight_sync()

    closed_loop = asyncio.new_event_loop()
    stale_task = closed_loop.create_task(lock.acquire_rollout_async())
    closed_loop.run_until_complete(asyncio.sleep(0))
    self.assertLen(lock._async_rollout_waiters, 1)
    stale_task.cancel()
    closed_loop.close()

    # Releasing while a registered loop is closed must not raise.
    lock.release_weight_sync()
    self.assertEmpty(lock._async_rollout_waiters)

    # GC of an abandoned waiter while another thread holds _mutex must not
    # re-enter _mutex and self-deadlock.
    lock.acquire_weight_sync()
    abandoned_loop = asyncio.new_event_loop()
    abandoned_loop.set_exception_handler(lambda *_: None)
    abandoned_task = abandoned_loop.create_task(lock.acquire_rollout_async())
    abandoned_loop.run_until_complete(asyncio.sleep(0))
    abandoned_loop.close()
    lock.release_weight_sync()
    del abandoned_task
    del abandoned_loop
    with lock._mutex:
      gc.collect()

    # Concurrent close during call_soon_threadsafe is ignored, while non-close
    # RuntimeErrors wake remaining healthy waiters before propagating.
    lock.acquire_weight_sync()
    concurrently_closed_loop = mock.create_autospec(
        asyncio.AbstractEventLoop, instance=True
    )
    concurrently_closed_loop.is_closed.return_value = True
    concurrently_closed_loop.call_soon_threadsafe.side_effect = RuntimeError(
        'Event loop is closed'
    )
    live_waiter = mock.create_autospec(asyncio.Future, instance=True)
    lock._async_rollout_waiters.append((concurrently_closed_loop, live_waiter))
    lock.release_weight_sync()

    lock.acquire_weight_sync()
    broken_loop = mock.create_autospec(asyncio.AbstractEventLoop, instance=True)
    broken_loop.is_closed.return_value = False
    broken_loop.call_soon_threadsafe.side_effect = RuntimeError(
        'Unexpected loop error'
    )
    healthy_loop = mock.create_autospec(
        asyncio.AbstractEventLoop, instance=True
    )
    healthy_loop.is_closed.return_value = False
    healthy_waiter = mock.create_autospec(asyncio.Future, instance=True)
    lock._async_rollout_waiters.append((broken_loop, live_waiter))
    lock._async_rollout_waiters.append((healthy_loop, healthy_waiter))
    with self.assertRaisesRegex(RuntimeError, 'Unexpected loop error'):
      lock.release_weight_sync()
    healthy_loop.call_soon_threadsafe.assert_called_once_with(
        lock._resolve_waiter, healthy_waiter
    )

  def test_acquire_weight_sync_interrupt_unblocks_waiting_rollouts(self):
    async def _run():
      lock = utils.RolloutSyncLock()
      worker_errors: list[BaseException] = []
      wait_entered = threading.Event()
      trigger_interrupt = threading.Event()
      sync_r3_acquired = threading.Event()
      sync_r3_release = threading.Event()
      caught_interrupt = threading.Event()
      self.addCleanup(trigger_interrupt.set)
      self.addCleanup(sync_r3_release.set)

      await lock.acquire_rollout_async()

      def interrupting_wait():
        wait_entered.set()
        lock._mutex.release()
        try:
          if not trigger_interrupt.wait(timeout=5.0):
            raise AssertionError('Timed out waiting for trigger_interrupt.')
        finally:
          lock._mutex.acquire()
        raise KeyboardInterrupt('simulated interrupt')

      def sync_worker():
        try:
          lock.acquire_weight_sync()
        except KeyboardInterrupt:
          caught_interrupt.set()

      def blocked_sync_rollout():
        lock.acquire_rollout()
        try:
          sync_r3_acquired.set()
          self.assertTrue(sync_r3_release.wait(timeout=5.0))
        finally:
          lock.release_rollout()

      with mock.patch.object(
          lock._can_weight_sync,
          'wait',
          autospec=True,
          side_effect=interrupting_wait,
      ):
        sync_thread = self._start_worker(sync_worker, worker_errors)
        self.assertTrue(wait_entered.wait(timeout=5.0))

        r2_task = asyncio.create_task(lock.acquire_rollout_async())
        await asyncio.sleep(0)
        self.assertFalse(r2_task.done())
        self.assertLen(lock._async_rollout_waiters, 1)

        r3_thread = self._start_worker(blocked_sync_rollout, worker_errors)
        await asyncio.sleep(0.01)
        self.assertFalse(sync_r3_acquired.is_set())

        trigger_interrupt.set()
        sync_thread.join(timeout=5.0)
        self.assertFalse(sync_thread.is_alive())
        self.assertTrue(caught_interrupt.is_set())

      # Both async and sync rollout waiters must unblock even while r1 is held.
      await asyncio.wait_for(r2_task, timeout=5.0)
      self.assertTrue(sync_r3_acquired.wait(timeout=5.0))
      self.assertEqual(lock._weight_syncs_waiting, 0)
      self.assertEqual(lock._weight_syncs, 0)

      sync_r3_release.set()
      r3_thread.join(timeout=5.0)
      self.assertFalse(r3_thread.is_alive())
      self.assertEmpty(worker_errors)
      lock.release_rollout()
      lock.release_rollout()
      self.assertEqual(lock._rollouts, 0)

    asyncio.run(_run())

  def test_acquire_weight_sync_interrupt_preserves_original_exception_on_wake_error(
      self,
  ):
    lock = utils.RolloutSyncLock()
    lock.acquire_rollout()

    broken_loop = mock.create_autospec(asyncio.AbstractEventLoop, instance=True)
    broken_loop.is_closed.return_value = False
    broken_loop.call_soon_threadsafe.side_effect = RuntimeError(
        'Unexpected loop error'
    )
    broken_waiter = mock.create_autospec(asyncio.Future, instance=True)
    healthy_loop = mock.create_autospec(
        asyncio.AbstractEventLoop, instance=True
    )
    healthy_loop.is_closed.return_value = False
    healthy_waiter = mock.create_autospec(asyncio.Future, instance=True)
    lock._async_rollout_waiters.append((broken_loop, broken_waiter))
    lock._async_rollout_waiters.append((healthy_loop, healthy_waiter))

    with (
        mock.patch.object(
            lock._can_weight_sync,
            'wait',
            autospec=True,
            side_effect=KeyboardInterrupt('original interrupt'),
        ),
        self.assertLogs(level='ERROR') as captured_logs,
        self.assertRaisesRegex(KeyboardInterrupt, 'original interrupt'),
    ):
      lock.acquire_weight_sync()

    self.assertIn(
        'Failed to wake async rollout waiters', '\n'.join(captured_logs.output)
    )
    healthy_loop.call_soon_threadsafe.assert_called_once_with(
        lock._resolve_waiter, healthy_waiter
    )
    self.assertEqual(lock._weight_syncs_waiting, 0)
    self.assertEqual(lock._weight_syncs, 0)
    self.assertEmpty(lock._async_rollout_waiters)
    lock.release_rollout()
    self.assertEqual(lock._rollouts, 0)

  def test_acquire_weight_sync_interrupt_relays_notify_to_next_sync(self):
    async def _run():
      lock = utils.RolloutSyncLock()
      worker_errors: list[BaseException] = []
      w1_interrupted = threading.Event()
      w2_acquired = threading.Event()
      w2_release = threading.Event()
      self.addCleanup(w2_release.set)
      orig_wait = lock._can_weight_sync.wait
      w1_thread_id: list[int] = []

      await lock.acquire_rollout_async()

      def wait_with_w1_interrupt(*args, **kwargs):
        orig_wait(*args, **kwargs)
        if threading.get_ident() == w1_thread_id[0]:
          raise KeyboardInterrupt('w1 interrupted on wakeup')

      def w1_worker():
        w1_thread_id.append(threading.get_ident())
        try:
          lock.acquire_weight_sync()
        except KeyboardInterrupt:
          w1_interrupted.set()

      def w2_worker():
        lock.acquire_weight_sync()
        try:
          self.assertEqual(lock._rollouts, 0)
          self.assertEqual(lock._weight_syncs, 1)
          w2_acquired.set()
          self.assertTrue(w2_release.wait(timeout=5.0))
        finally:
          lock.release_weight_sync()

      with mock.patch.object(
          lock._can_weight_sync,
          'wait',
          autospec=True,
          side_effect=wait_with_w1_interrupt,
      ):
        w1_thread = self._start_worker(w1_worker, worker_errors)
        await self._wait_until(
            lambda: lock._weight_syncs_waiting >= 1,
            'Timed out waiting for w1.',
        )

        w2_thread = self._start_worker(w2_worker, worker_errors)
        await self._wait_until(
            lambda: lock._weight_syncs_waiting >= 2,
            'Timed out waiting for w2.',
        )

        r2_task = asyncio.create_task(lock.acquire_rollout_async())
        await asyncio.sleep(0)
        self.assertFalse(r2_task.done())

        # Releasing r1 wakes w1, which interrupts and must relay notify to w2.
        lock.release_rollout()
        w1_thread.join(timeout=5.0)
        self.assertFalse(w1_thread.is_alive())
        self.assertTrue(w1_interrupted.is_set())
        self.assertTrue(w2_acquired.wait(timeout=5.0))
        await asyncio.sleep(0)
        self.assertFalse(r2_task.done())

        w2_release.set()
        w2_thread.join(timeout=5.0)
        self.assertFalse(w2_thread.is_alive())
        self.assertEmpty(worker_errors)

      await asyncio.wait_for(r2_task, timeout=5.0)
      lock.release_rollout()
      self.assertEqual(lock._rollouts, 0)
      self.assertEqual(lock._weight_syncs, 0)
      self.assertEqual(lock._weight_syncs_waiting, 0)

    asyncio.run(_run())

  def test_acquire_weight_sync_interrupt_while_sync_active_keeps_waiters_blocked(
      self,
  ):
    async def _run():
      lock = utils.RolloutSyncLock()
      worker_errors: list[BaseException] = []
      wait_entered = threading.Event()
      trigger_interrupt = threading.Event()
      caught_interrupt = threading.Event()
      sync_rollout_acquired = threading.Event()
      sync_rollout_release = threading.Event()
      self.addCleanup(trigger_interrupt.set)
      self.addCleanup(sync_rollout_release.set)

      # Hold an active weight sync (_weight_syncs == 1).
      lock.acquire_weight_sync()

      def interrupting_wait():
        wait_entered.set()
        lock._mutex.release()
        try:
          if not trigger_interrupt.wait(timeout=5.0):
            raise AssertionError('Timed out waiting for trigger_interrupt.')
        finally:
          lock._mutex.acquire()
        raise KeyboardInterrupt('simulated interrupt while sync active')

      def second_sync_worker():
        try:
          lock.acquire_weight_sync()
        except KeyboardInterrupt:
          caught_interrupt.set()

      def blocked_sync_rollout():
        lock.acquire_rollout()
        try:
          sync_rollout_acquired.set()
          self.assertTrue(sync_rollout_release.wait(timeout=5.0))
        finally:
          lock.release_rollout()

      with mock.patch.object(
          lock._can_weight_sync,
          'wait',
          autospec=True,
          side_effect=interrupting_wait,
      ):
        w2_thread = self._start_worker(second_sync_worker, worker_errors)
        self.assertTrue(wait_entered.wait(timeout=5.0))

        r_async_task = asyncio.create_task(lock.acquire_rollout_async())
        await asyncio.sleep(0)
        self.assertFalse(r_async_task.done())
        self.assertLen(lock._async_rollout_waiters, 1)
        initial_waiter = lock._async_rollout_waiters[0][1]

        r_sync_thread = self._start_worker(blocked_sync_rollout, worker_errors)
        await asyncio.sleep(0.01)
        self.assertFalse(sync_rollout_acquired.is_set())

        # Interrupting w2 while w1 still holds the lock must not wake waiters.
        trigger_interrupt.set()
        w2_thread.join(timeout=5.0)
        self.assertFalse(w2_thread.is_alive())
        self.assertTrue(caught_interrupt.is_set())

      await asyncio.sleep(0)
      self.assertFalse(initial_waiter.done())
      self.assertLen(lock._async_rollout_waiters, 1)
      self.assertIs(lock._async_rollout_waiters[0][1], initial_waiter)
      self.assertFalse(r_async_task.done())
      self.assertFalse(sync_rollout_acquired.is_set())
      self.assertEqual(lock._weight_syncs, 1)
      self.assertEqual(lock._weight_syncs_waiting, 0)
      self.assertEqual(lock._rollouts, 0)

      # Releasing the active weight sync wakes both async and sync rollouts.
      lock.release_weight_sync()
      await asyncio.wait_for(r_async_task, timeout=5.0)
      self.assertTrue(sync_rollout_acquired.wait(timeout=5.0))
      sync_rollout_release.set()
      r_sync_thread.join(timeout=5.0)
      self.assertFalse(r_sync_thread.is_alive())
      self.assertEmpty(worker_errors)
      lock.release_rollout()
      self.assertEqual(lock._rollouts, 0)
      self.assertEqual(lock._weight_syncs, 0)
      self.assertEqual(lock._weight_syncs_waiting, 0)
      self.assertEmpty(lock._async_rollout_waiters)

    asyncio.run(_run())

  def test_sync_api_compatibility_and_mutual_exclusion(self):
    lock = utils.RolloutSyncLock()
    order: list[str] = []
    worker_errors: list[BaseException] = []
    sync_waiting = threading.Event()
    sync_acquired = threading.Event()
    sync_release = threading.Event()
    self.addCleanup(sync_release.set)

    lock.acquire_rollout()
    self.assertEqual(lock._rollouts, 1)

    def sync_worker():
      sync_waiting.set()
      lock.acquire_weight_sync()
      try:
        self.assertEqual(lock._rollouts, 0)
        self.assertEqual(lock._weight_syncs, 1)
        order.append('sync_enter')
        sync_acquired.set()
        self.assertTrue(sync_release.wait(timeout=5.0))
        order.append('sync_exit')
      finally:
        lock.release_weight_sync()

    def blocked_sync_rollout():
      lock.acquire_rollout()
      try:
        self.assertEqual(lock._weight_syncs, 0)
        order.append('rollout2')
      finally:
        lock.release_rollout()

    sync_thread = self._start_worker(sync_worker, worker_errors)
    self.assertTrue(sync_waiting.wait(timeout=5.0))
    deadline = time.monotonic() + 5.0
    while lock._weight_syncs_waiting == 0:
      if time.monotonic() > deadline:
        self.fail('Timed out waiting for sync_worker.')
      time.sleep(0.001)

    rollout2_thread = self._start_worker(blocked_sync_rollout, worker_errors)
    time.sleep(0.02)
    self.assertEmpty(order)

    lock.release_rollout()
    self.assertTrue(sync_acquired.wait(timeout=5.0))
    self.assertEqual(order, ['sync_enter'])
    sync_release.set()

    sync_thread.join(timeout=5.0)
    rollout2_thread.join(timeout=5.0)
    self.assertFalse(sync_thread.is_alive())
    self.assertFalse(rollout2_thread.is_alive())
    self.assertEmpty(worker_errors)
    self.assertEqual(order, ['sync_enter', 'sync_exit', 'rollout2'])
    self.assertEqual(lock._rollouts, 0)
    self.assertEqual(lock._weight_syncs, 0)


if __name__ == '__main__':
  absltest.main()
