# Copyright 2026 The Tunix Authors.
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

import threading
import time
from unittest import mock

from absl.testing import absltest
from flax import nnx
from tunix.experimental.generate import driver as driver_lib
from tunix.experimental.generate import request as request_lib
from tunix.experimental.generate import testing_utils

# Generous, so that a slow test machine never flakes.
_TIMEOUT_S = 60.0


def run_on_engine(
    *requests: request_lib.EngineRequest,
    transformer: nnx.Module | None = None,
) -> dict[str, request_lib.EngineResponse]:
  """Returns the outputs a fresh engine produces for `requests`."""
  engine = testing_utils.make_engine(transformer)
  for request in requests:
    engine.add_request(request)
  outputs = {}
  while engine.has_unfinished_requests():
    for output in engine.step():
      outputs[output.request_id] = output
  return outputs


def assert_output_equal(
    test: absltest.TestCase,
    actual: request_lib.EngineResponse,
    expected: request_lib.EngineResponse,
):
  test.assertEqual(actual.request_id, expected.request_id)
  test.assertEqual(actual.token_ids.tolist(), expected.token_ids.tolist())
  test.assertEqual(actual.finish_reason, expected.finish_reason)


class VanillaInProcessDriverTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.engine = testing_utils.make_engine()

  def make_driver(self, **kwargs) -> driver_lib.VanillaInProcessDriver:
    driver = driver_lib.VanillaInProcessDriver(self.engine, **kwargs)
    self.addCleanup(driver.shutdown)
    return driver

  def test_non_positive_poll_interval_raises(self):
    with self.assertRaisesRegex(ValueError, 'poll_interval_s'):
      driver_lib.VanillaInProcessDriver(self.engine, poll_interval_s=0.0)

  def test_exposes_the_engine(self):
    self.assertIs(self.make_driver().engine, self.engine)

  def test_submit_request_resolves_to_the_output(self):
    driver = self.make_driver()
    driver.start()
    request = testing_utils.make_request('0', [1, 2, 3])

    output = driver.submit_request(request).result(timeout=_TIMEOUT_S)

    assert_output_equal(self, output, run_on_engine(request)['0'])

  def test_submit_requests_returns_futures_in_order(self):
    driver = self.make_driver()
    driver.start()
    requests = [
        testing_utils.make_request('a', [5]),
        testing_utils.make_request('b', [1, 2, 3, 4, 5], max_tokens=3),
        testing_utils.make_request('c', [9, 8, 7]),
    ]

    outputs = [
        future.result(timeout=_TIMEOUT_S)
        for future in driver.submit_requests(requests)
    ]

    expected = run_on_engine(*requests)
    for output, request in zip(outputs, requests):
      assert_output_equal(self, output, expected[request.request_id])

  def test_requests_submitted_before_start_resolve_once_started(self):
    driver = self.make_driver()
    future = driver.submit_request(testing_utils.make_request('0', [1, 2]))
    self.assertFalse(future.done())

    driver.start()

    self.assertEqual(future.result(timeout=_TIMEOUT_S).request_id, '0')

  def test_stop_leaves_requests_pending(self):
    driver = self.make_driver()
    driver.start()
    driver.stop()
    future = driver.submit_request(testing_utils.make_request('0', [1, 2]))

    self.assertFalse(future.done())
    driver.start()
    self.assertEqual(future.result(timeout=_TIMEOUT_S).request_id, '0')

  def test_pending_request_id_raises(self):
    driver = self.make_driver()
    driver.submit_request(testing_utils.make_request('0', [1, 2]))

    with self.assertRaisesRegex(ValueError, 'still pending'):
      driver.submit_request(testing_utils.make_request('0', [3]))

  def test_duplicate_ids_in_a_batch_raise_without_submitting(self):
    driver = self.make_driver()

    with self.assertRaisesRegex(ValueError, 'unique'):
      driver.submit_requests([
          testing_utils.make_request('0', [1]),
          testing_utils.make_request('0', [2]),
      ])

    # Nothing was submitted, so the id is still free.
    driver.submit_request(testing_utils.make_request('0', [1]))

  def test_pending_id_in_a_batch_raises_without_submitting(self):
    driver = self.make_driver()
    driver.submit_request(testing_utils.make_request('0', [1]))

    with self.assertRaisesRegex(ValueError, 'still pending'):
      driver.submit_requests([
          testing_utils.make_request('1', [2]),
          testing_utils.make_request('0', [3]),
      ])

    # Request '1' was not submitted, so its id is still free.
    driver.submit_request(testing_utils.make_request('1', [2]))

  def test_context_manager_starts_and_shuts_down(self):
    with self.make_driver() as driver:
      kept = driver.submit_request(testing_utils.make_request('0', [1, 2]))
      self.assertEqual(kept.result(timeout=_TIMEOUT_S).request_id, '0')

    after = driver.submit_request(testing_utils.make_request('1', [1]))
    self.assertFalse(after.done())

  def test_shutdown_fails_pending_requests(self):
    driver = self.make_driver()
    future = driver.submit_request(testing_utils.make_request('0', [1, 2]))

    driver.shutdown()

    with self.assertRaisesRegex(RuntimeError, 'shut down'):
      future.result(timeout=_TIMEOUT_S)

  def test_stop_from_done_callback_does_not_raise(self):
    driver = self.make_driver()
    future = driver.submit_request(testing_utils.make_request('0', [1, 2]))
    callback_errors = []
    callback_done = threading.Event()

    def on_done(_):
      try:
        driver.stop()
      except RuntimeError as e:
        callback_errors.append(e)
      finally:
        callback_done.set()

    future.add_done_callback(on_done)
    driver.start()
    self.assertEqual(future.result(timeout=_TIMEOUT_S).request_id, '0')
    self.assertTrue(callback_done.wait(timeout=_TIMEOUT_S))
    self.assertEmpty(callback_errors)

  def test_externally_cancelled_future_does_not_stop_loop(self):
    driver = self.make_driver()
    cancelled = driver.submit_request(
        testing_utils.make_request('cancelled', [1, 2])
    )
    cancelled.cancel()
    kept = driver.submit_request(testing_utils.make_request('kept', [3]))

    driver.start()

    self.assertEqual(kept.result(timeout=_TIMEOUT_S).request_id, 'kept')

  def test_rejected_request_fails_all_pending_futures_and_stops_loop(self):
    driver = self.make_driver()
    bad = driver.submit_request(testing_utils.make_request('bad', []))
    other = driver.submit_request(testing_utils.make_request('other', [1, 2]))
    driver.start()

    with self.assertRaisesRegex(ValueError, 'empty'):
      bad.result(timeout=_TIMEOUT_S)
    with self.assertRaisesRegex(ValueError, 'empty'):
      other.result(timeout=_TIMEOUT_S)


class SubmissionBatchingTest(absltest.TestCase):

  def make_driver(self, **kwargs) -> driver_lib.VanillaInProcessDriver:
    driver = driver_lib.VanillaInProcessDriver(
        testing_utils.make_engine(), **kwargs
    )
    self.addCleanup(driver.shutdown)
    return driver

  def test_negative_threshold_raises(self):
    with self.assertRaisesRegex(ValueError, 'submission_threshold'):
      self.make_driver(submission_threshold=-1)

  def test_negative_timeout_raises(self):
    with self.assertRaisesRegex(ValueError, 'submission_timeout_s'):
      self.make_driver(submission_timeout_s=-1.0)

  def test_requests_wait_for_the_threshold(self):
    driver = self.make_driver(submission_threshold=2)
    driver.start()
    first = driver.submit_request(testing_utils.make_request('0', [1, 2]))
    time.sleep(0.2)
    self.assertFalse(first.done())

    second = driver.submit_request(testing_utils.make_request('1', [3]))

    self.assertEqual(first.result(timeout=_TIMEOUT_S).request_id, '0')
    self.assertEqual(second.result(timeout=_TIMEOUT_S).request_id, '1')

  def test_a_batch_reaching_the_threshold_is_submitted(self):
    driver = self.make_driver(submission_threshold=2)
    driver.start()

    futures = driver.submit_requests([
        testing_utils.make_request('0', [1, 2]),
        testing_utils.make_request('1', [3]),
    ])

    for future in futures:
      future.result(timeout=_TIMEOUT_S)

  def test_timeout_submits_a_partial_batch(self):
    driver = self.make_driver(
        submission_threshold=100, submission_timeout_s=0.05
    )
    driver.start()

    future = driver.submit_request(testing_utils.make_request('0', [1, 2]))

    self.assertEqual(future.result(timeout=_TIMEOUT_S).request_id, '0')


class CancelTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.driver = driver_lib.VanillaInProcessDriver(testing_utils.make_engine())
    self.addCleanup(self.driver.shutdown)

  def test_cancelling_a_queued_request_withdraws_it(self):
    cancelled = self.driver.submit_request(
        testing_utils.make_request('cancelled', [1, 2])
    )
    kept = self.driver.submit_request(testing_utils.make_request('kept', [3]))

    self.driver.cancel('cancelled')
    self.driver.start()

    self.assertTrue(cancelled.cancelled())
    self.assertEqual(kept.result(timeout=_TIMEOUT_S).request_id, 'kept')

  def test_cancelling_a_running_request_aborts_it(self):
    future = self.driver.submit_request(
        testing_utils.make_request('0', [1, 2])
    )
    # Hands the request to the engine and runs a step, without the loop.
    self.driver._step_engine()  # pylint: disable=protected-access
    self.assertTrue(self.driver.engine.has_unfinished_requests())

    self.driver.cancel('0')

    self.assertTrue(future.cancelled())
    self.assertFalse(self.driver.engine.has_unfinished_requests())

  def test_cancelling_an_unknown_request_does_nothing(self):
    future = self.driver.submit_request(testing_utils.make_request('0', [1]))

    self.driver.cancel('unknown')
    self.driver.start()

    self.assertEqual(future.result(timeout=_TIMEOUT_S).request_id, '0')

  def test_cancelling_a_resolved_request_does_nothing(self):
    self.driver.start()
    future = self.driver.submit_request(testing_utils.make_request('0', [1]))
    output = future.result(timeout=_TIMEOUT_S)

    self.driver.cancel('0')

    self.assertIs(future.result(), output)


class UpdateParamsTest(absltest.TestCase):

  def test_requests_run_under_the_new_weights(self):
    driver = driver_lib.VanillaInProcessDriver(testing_utils.make_engine())
    self.addCleanup(driver.shutdown)
    driver.start()
    request = testing_utils.make_request('0', [1, 2, 3])

    driver.update_params(
        nnx.variables(testing_utils.PagedSumTransformer(offset=1.0), nnx.Param)
    )
    output = driver.submit_request(request).result(timeout=_TIMEOUT_S)

    reference = testing_utils.make_engine(
        testing_utils.PagedSumTransformer(offset=1.0)
    )
    reference.add_request(request)
    expected = []
    while reference.has_unfinished_requests():
      expected.extend(reference.step())
    self.assertEqual(output.token_ids.tolist(), expected[0].token_ids.tolist())

  def test_delete_kv_caches_resolves_requests_finished_in_flight(self):
    driver = driver_lib.VanillaInProcessDriver(testing_utils.make_engine())
    self.addCleanup(driver.shutdown)
    future = driver.submit_request(
        testing_utils.make_request('0', [1, 2, 3], max_tokens=2)
    )
    self.assertEmpty(driver._step_engine())  # pylint: disable=protected-access
    self.assertFalse(future.done())

    driver.delete_kv_caches()

    self.assertTrue(future.done())
    self.assertEqual(future.result(timeout=_TIMEOUT_S).request_id, '0')

  def test_delete_kv_caches_pauses_running_loop_until_reset(self):
    driver = driver_lib.VanillaInProcessDriver(
        testing_utils.make_engine(), poll_interval_s=0.005
    )
    self.addCleanup(driver.shutdown)
    first_req = testing_utils.make_request('first', [1, 2, 3], max_tokens=1)
    second_req = testing_utils.make_request('second', [1, 2, 3], max_tokens=6)
    first = driver.submit_request(first_req)
    second = driver.submit_request(second_req)

    first_done = threading.Event()
    proceed = threading.Event()
    self.addCleanup(proceed.set)

    def on_first_done(_):
      first_done.set()
      proceed.wait(timeout=_TIMEOUT_S)

    first.add_done_callback(on_first_done)
    driver.start()
    self.assertTrue(first_done.wait(timeout=_TIMEOUT_S))
    self.assertTrue(driver.engine.has_unfinished_requests())

    driver.delete_kv_caches()
    self.assertTrue(driver.engine.kv_caches_deleted)

    step_calls_while_deleted = 0
    real_step_engine = driver._step_engine  # pylint: disable=protected-access

    def counting_step_engine():
      nonlocal step_calls_while_deleted
      if driver.engine.kv_caches_deleted:
        step_calls_while_deleted += 1
      return real_step_engine()

    with mock.patch.object(
        driver, '_step_engine', side_effect=counting_step_engine
    ):
      proceed.set()
      # Let the background loop poll multiple times while KV caches are deleted.
      time.sleep(0.05)
      self.assertTrue(driver.is_running)
      self.assertEqual(step_calls_while_deleted, 0)
      self.assertFalse(second.done())
      self.assertTrue(driver.engine.has_unfinished_requests())

      driver.reset_kv_caches()
      self.assertFalse(driver.engine.kv_caches_deleted)
      assert_output_equal(
          self,
          second.result(timeout=_TIMEOUT_S),
          run_on_engine(second_req)['second'],
      )

  def test_step_engine_is_noop_while_kv_caches_deleted(self):
    driver = driver_lib.VanillaInProcessDriver(testing_utils.make_engine())
    self.addCleanup(driver.shutdown)
    active_req = testing_utils.make_request('active', [1, 2, 3], max_tokens=4)
    queued_req = testing_utils.make_request('queued', [4, 5], max_tokens=2)
    active_future = driver.submit_request(active_req)
    # Run one step so `active` is in the engine before deleting KV caches.
    self.assertEmpty(driver._step_engine())  # pylint: disable=protected-access
    driver.delete_kv_caches()
    queued_future = driver.submit_request(queued_req)

    # Covers the race where `_wait_for_work` returned before `delete_kv_caches`
    # acquired `_engine_lock`.
    self.assertEmpty(driver._step_engine())  # pylint: disable=protected-access
    self.assertEqual(
        [r.request_id for r in driver._submission_queue],  # pylint: disable=protected-access
        ['queued'],
    )
    self.assertFalse(active_future.done())
    self.assertFalse(queued_future.done())

    driver.reset_kv_caches()
    driver.start()
    expected = run_on_engine(active_req, queued_req)
    assert_output_equal(
        self, active_future.result(timeout=_TIMEOUT_S), expected['active']
    )
    assert_output_equal(
        self, queued_future.result(timeout=_TIMEOUT_S), expected['queued']
    )

  def test_update_params_resumes_paused_loop_after_delete_kv_caches(self):
    driver = driver_lib.VanillaInProcessDriver(
        testing_utils.make_engine(), poll_interval_s=30.0
    )
    self.addCleanup(driver.shutdown)
    prompt = [1, 2, 3]
    request = testing_utils.make_request('0', prompt, max_tokens=4)
    future = driver.submit_request(request)
    # Run one step so the request is active in the engine before deleting KV.
    self.assertEmpty(driver._step_engine())  # pylint: disable=protected-access
    self.assertTrue(driver.engine.has_unfinished_requests())

    driver.delete_kv_caches()
    parked = threading.Event()
    woke = threading.Event()
    real_wait = driver._work_event.wait  # pylint: disable=protected-access

    def wait_and_signal(timeout=None):
      parked.set()
      res = real_wait(timeout=timeout)
      woke.set()
      return res

    with mock.patch.object(
        driver._work_event, 'wait', side_effect=wait_and_signal  # pylint: disable=protected-access
    ):
      driver.start()
      self.assertTrue(parked.wait(timeout=_TIMEOUT_S))
      self.assertTrue(driver.is_running)
      self.assertFalse(woke.is_set())
      self.assertFalse(future.done())

      # A failed update leaves KV caches deleted and the loop safely paused.
      bad_offset = driver.engine.transformer_state['offset'][...][None]
      with self.assertRaises(ValueError):
        driver.update_params(
            nnx.variables(
                testing_utils.PagedSumTransformer(offset=bad_offset), nnx.Param
            )
        )
      self.assertTrue(driver.engine.kv_caches_deleted)
      self.assertTrue(driver.is_running)
      self.assertFalse(woke.is_set())
      self.assertFalse(future.done())

      # Valid update (with `filter_types`) reallocates KV caches and wakes the
      # loop immediately without waiting for the 30s `poll_interval_s`.
      driver.update_params(
          nnx.variables(
              testing_utils.PagedSumTransformer(offset=1.0), nnx.Param
          ),
          filter_types=(nnx.Param,),
      )
      self.assertTrue(woke.wait(timeout=5.0))
      output = future.result(timeout=_TIMEOUT_S)
    # Two tokens were sampled before `delete_kv_caches()` drained the in-flight
    # decode step under offset=0.0; the remaining two run under offset=1.0.
    before_update = run_on_engine(
        testing_utils.make_request('0', prompt, max_tokens=2)
    )['0'].token_ids.tolist()
    after_update = run_on_engine(
        testing_utils.make_request('0', prompt + before_update, max_tokens=2),
        transformer=testing_utils.PagedSumTransformer(offset=1.0),
    )['0'].token_ids.tolist()
    self.assertEqual(output.request_id, '0')
    self.assertEqual(output.token_ids.tolist(), before_update + after_update)

  def test_reset_kv_caches_wakes_paused_loop_immediately(self):
    driver = driver_lib.VanillaInProcessDriver(
        testing_utils.make_engine(), poll_interval_s=30.0
    )
    self.addCleanup(driver.shutdown)
    driver.delete_kv_caches()
    req = testing_utils.make_request('0', [1, 2, 3], max_tokens=2)
    future = driver.submit_request(req)

    parked = threading.Event()
    woke = threading.Event()
    real_wait = driver._work_event.wait  # pylint: disable=protected-access

    def wait_and_signal(timeout=None):
      parked.set()
      res = real_wait(timeout=timeout)
      woke.set()
      return res

    with mock.patch.object(
        driver._work_event, 'wait', side_effect=wait_and_signal  # pylint: disable=protected-access
    ):
      driver.start()
      self.assertTrue(parked.wait(timeout=_TIMEOUT_S))
      self.assertTrue(driver.is_running)
      self.assertFalse(woke.is_set())
      self.assertFalse(future.done())

      driver.reset_kv_caches()
      self.assertTrue(woke.wait(timeout=5.0))
      assert_output_equal(
          self, future.result(timeout=_TIMEOUT_S), run_on_engine(req)['0']
      )

  def test_delete_kv_caches_is_idempotent(self):
    driver = driver_lib.VanillaInProcessDriver(
        testing_utils.make_engine(), poll_interval_s=0.005
    )
    self.addCleanup(driver.shutdown)
    req = testing_utils.make_request('0', [1, 2, 3], max_tokens=4)
    future = driver.submit_request(req)
    self.assertEmpty(driver._step_engine())  # pylint: disable=protected-access

    driver.delete_kv_caches()
    driver.delete_kv_caches()
    driver.start()

    time.sleep(0.05)
    self.assertTrue(driver.is_running)
    self.assertTrue(driver.engine.kv_caches_deleted)
    self.assertFalse(future.done())

    driver.reset_kv_caches()
    assert_output_equal(
        self, future.result(timeout=_TIMEOUT_S), run_on_engine(req)['0']
    )

  def test_driver_pauses_when_engine_kv_caches_deleted_before_start(self):
    engine = testing_utils.make_engine()
    engine.delete_kv_caches()
    driver = driver_lib.VanillaInProcessDriver(engine, poll_interval_s=0.005)
    self.addCleanup(driver.shutdown)
    req = testing_utils.make_request('0', [1, 2, 3], max_tokens=2)
    future = driver.submit_request(req)
    driver.start()

    time.sleep(0.05)
    self.assertTrue(driver.is_running)
    self.assertFalse(future.done())

    driver.reset_kv_caches()
    assert_output_equal(
        self, future.result(timeout=_TIMEOUT_S), run_on_engine(req)['0']
    )

  def test_submit_while_kv_caches_deleted_parks_until_reset(self):
    driver = driver_lib.VanillaInProcessDriver(
        testing_utils.make_engine(),
        poll_interval_s=0.005,
        submission_threshold=2,
        submission_timeout_s=0.02,
    )
    self.addCleanup(driver.shutdown)
    driver.start()
    driver.delete_kv_caches()

    single_req = testing_utils.make_request('single', [1, 2, 3], max_tokens=3)
    single_future = driver.submit_request(single_req)

    # Exceed `submission_timeout_s` while KV caches remain deleted.
    time.sleep(0.05)
    self.assertTrue(driver.is_running)
    self.assertFalse(single_future.done())

    batch_reqs = [
        testing_utils.make_request('batch-0', [4, 5], max_tokens=2),
        testing_utils.make_request('batch-1', [6, 7], max_tokens=2),
    ]
    batch_futures = driver.submit_requests(batch_reqs)

    time.sleep(0.05)
    self.assertTrue(driver.is_running)
    self.assertFalse(single_future.done())
    for future in batch_futures:
      self.assertFalse(future.done())

    driver.reset_kv_caches()
    expected = run_on_engine(single_req, *batch_reqs)
    assert_output_equal(
        self, single_future.result(timeout=_TIMEOUT_S), expected['single']
    )
    for req, future in zip(batch_reqs, batch_futures):
      assert_output_equal(
          self, future.result(timeout=_TIMEOUT_S), expected[req.request_id]
      )

  def test_cancel_while_kv_caches_deleted_aborts_active_and_queued(self):
    driver = driver_lib.VanillaInProcessDriver(
        testing_utils.make_engine(), poll_interval_s=0.005
    )
    self.addCleanup(driver.shutdown)
    active = driver.submit_request(
        testing_utils.make_request('active', [1, 2, 3], max_tokens=4)
    )
    self.assertEmpty(driver._step_engine())  # pylint: disable=protected-access
    driver.delete_kv_caches()
    driver.start()
    queued = driver.submit_request(
        testing_utils.make_request('queued', [4, 5], max_tokens=2)
    )

    driver.cancel('active')
    driver.cancel('queued')

    self.assertTrue(active.cancelled())
    self.assertTrue(queued.cancelled())
    self.assertTrue(driver.is_running)
    self.assertFalse(driver.engine.has_unfinished_requests())

  def test_shutdown_while_kv_caches_deleted_fails_pending_requests(self):
    driver = driver_lib.VanillaInProcessDriver(
        testing_utils.make_engine(), poll_interval_s=0.005
    )
    self.addCleanup(driver.shutdown)
    driver.start()
    driver.delete_kv_caches()
    future = driver.submit_request(
        testing_utils.make_request('0', [1, 2, 3], max_tokens=2)
    )

    driver.shutdown()

    self.assertFalse(driver.is_running)
    with self.assertRaisesRegex(RuntimeError, 'shut down'):
      future.result(timeout=_TIMEOUT_S)


if __name__ == '__main__':
  absltest.main()
