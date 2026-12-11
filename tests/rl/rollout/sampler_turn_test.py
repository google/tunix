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

"""Unit tests for SamplerTurnExecutor in rl/rollout/sampler_turn.py."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
import dataclasses
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.rl.common import otel_registry
from tunix.rl.rollout import sampler as sampler_lib
from tunix.rl.rollout import sampler_turn
from tunix.tests.rl import test_utils


class _FakeSampler(test_utils.MockBaseSamplerImpl):
  """Minimal typed Sampler fake recording SamplingRequests and route releases."""

  def __init__(
      self,
      *,
      on_sample: (
          Callable[
              [sampler_lib.SamplingRequest],
              asyncio.Future[sampler_lib.SamplingResponse] | None,
          ]
          | None
      ) = None,
      fail_with: BaseException | None = None,
      return_raw: object | None = None,
  ) -> None:
    super().__init__(default_delay=0.0)
    self.requests: list[sampler_lib.SamplingRequest] = []
    self.released_routes: list[str] = []
    self._on_sample = on_sample
    self._fail_with = fail_with
    self._return_raw = return_raw
    self._release_lock = threading.Lock()

  def release_route(self, route_key: str) -> None:
    with self._release_lock:
      self.released_routes.append(route_key)

  async def sample(
      self,
      sampling_requests: (
          sampler_lib.SamplingRequest | Sequence[sampler_lib.SamplingRequest]
      ),
  ) -> sampler_lib.SamplingResponse | list[sampler_lib.SamplingResponse]:
    assert isinstance(sampling_requests, sampler_lib.SamplingRequest)
    self.requests.append(sampling_requests)
    if self._on_sample is not None:
      fut = self._on_sample(sampling_requests)
      if fut is not None:
        return await fut
    if self._fail_with is not None:
      raise self._fail_with
    if self._return_raw is not None:
      return self._return_raw  # pyrefly: ignore[bad-return]
    prompt_toks = (
        np.asarray(sampling_requests.prompt, dtype=np.int32)
        if isinstance(sampling_requests.prompt, np.ndarray)
        else np.array([1, 2], dtype=np.int32)
    )
    return sampler_lib.SamplingResponse(
        request_id=sampling_requests.request_id,
        text=f"reply_{len(self.requests)}",
        prompt_token_ids=prompt_toks,
        token_ids=np.array([10, 11], dtype=np.int32),
        logprobs=np.array([-0.1, -0.2], dtype=np.float32),
    )


class _StructuralSamplerWithoutReleaseRoute:
  """Duck-typed Sampler test double deliberately omitting `release_route`."""

  def __init__(self) -> None:
    self.requests: list[sampler_lib.SamplingRequest] = []

  async def sample(
      self,
      sampling_requests: sampler_lib.SamplingRequest,
  ) -> sampler_lib.SamplingResponse:
    self.requests.append(sampling_requests)
    return sampler_lib.SamplingResponse(
        request_id=sampling_requests.request_id,
        text="ok",
        prompt_token_ids=np.array([1], dtype=np.int32),
        token_ids=np.array([2], dtype=np.int32),
    )


class FormatTurnRequestIdTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("default_attempt", "traj_1", 0, 0, "traj_1:t0:a0"),
      ("later_turn_retry", "traj_42_g1", 3, 2, "traj_42_g1:t3:a2"),
      (
          "numpy_int64",
          "traj_np",
          np.int64(2),
          np.int64(1),
          "traj_np:t2:a1",
      ),
  )
  def test_formats_expected_id(
      self,
      traj_id: str,
      turn_idx: sampler_turn.IntLike,
      attempt: sampler_turn.IntLike,
      expected: str,
  ) -> None:
    self.assertEqual(
        sampler_turn.format_turn_request_id(traj_id, turn_idx, attempt),
        expected,
    )

  def test_default_attempt_is_zero(self) -> None:
    self.assertEqual(
        sampler_turn.format_turn_request_id("ep_0", 4), "ep_0:t4:a0"
    )

  @parameterized.named_parameters(
      ("empty_traj_id", "", 0, 0),
      ("negative_turn", "t1", -1, 0),
      ("bool_turn", "t1", True, 0),
      ("np_bool_turn", "t1", np.bool_(True), 0),
      ("float_turn", "t1", 1.5, 0),
      ("negative_attempt", "t1", 0, -1),
      ("bool_attempt", "t1", 0, False),
      ("float_attempt", "t1", 0, 0.5),
  )
  def test_rejects_invalid_arguments(
      self, traj_id: str, turn_idx: Any, attempt: Any
  ) -> None:
    with self.assertRaises(ValueError):
      sampler_turn.format_turn_request_id(traj_id, turn_idx, attempt)


class SamplerTurnExecutorValidationTest(parameterized.TestCase):

  def test_init_validation(self) -> None:
    sampler = _FakeSampler()
    with self.assertRaisesRegex(ValueError, "traj_id"):
      sampler_turn.SamplerTurnExecutor(traj_id="", sampler=sampler)
    with self.assertRaisesRegex(ValueError, "sampler"):
      sampler_turn.SamplerTurnExecutor(
          traj_id="t1",
          sampler=None,  # pyrefly: ignore[bad-argument-type]
      )
    with self.assertRaisesRegex(TypeError, "policy_version_fn"):
      sampler_turn.SamplerTurnExecutor(
          traj_id="t1",
          sampler=sampler,
          policy_version_fn=123,  # pyrefly: ignore[bad-argument-type]
      )
    with self.assertRaisesRegex(TypeError, "partial_rollout"):
      sampler_turn.SamplerTurnExecutor(
          traj_id="t1",
          sampler=sampler,
          partial_rollout=1,  # pyrefly: ignore[bad-argument-type]
      )
    with self.assertRaisesRegex(ValueError, "route_key"):
      sampler_turn.SamplerTurnExecutor(
          traj_id="t1", sampler=sampler, route_key=""
      )
    with self.assertRaisesRegex(TypeError, "clock"):
      sampler_turn.SamplerTurnExecutor(
          traj_id="t1",
          sampler=sampler,
          clock=123,  # pyrefly: ignore[bad-argument-type]
      )
    with self.assertRaisesRegex(TypeError, "pause_clock"):
      sampler_turn.SamplerTurnExecutor(
          traj_id="t1",
          sampler=sampler,
          pause_clock=123,  # pyrefly: ignore[bad-argument-type]
      )
    with self.assertRaisesRegex(TypeError, "on_policy_version"):
      sampler_turn.SamplerTurnExecutor(
          traj_id="t1",
          sampler=sampler,
          on_policy_version=123,  # pyrefly: ignore[bad-argument-type]
      )

  @parameterized.named_parameters(
      ("neg_target_pv", -1),
      ("bool_target_pv", True),
      ("np_bool_target_pv", np.bool_(True)),
      ("float_target_pv", 2.0),
      ("neg_np_int64_target_pv", np.int64(-1)),
  )
  def test_init_rejects_invalid_target_policy_version(
      self, bad_target_pv: Any
  ) -> None:
    with self.assertRaisesRegex(ValueError, "target_policy_version"):
      sampler_turn.SamplerTurnExecutor(
          traj_id="t1",
          sampler=_FakeSampler(),
          target_policy_version=bad_target_pv,
      )

  @parameterized.named_parameters(
      ("zero_max_tokens", {"max_tokens": 0}, "max_tokens"),
      ("neg_max_tokens", {"max_tokens": -4}, "max_tokens"),
      ("bool_max_tokens", {"max_tokens": True}, "max_tokens"),
      ("np_bool_max_tokens", {"max_tokens": np.bool_(True)}, "max_tokens"),
      ("float_max_tokens", {"max_tokens": 4.5}, "max_tokens"),
      (
          "neg_prompt_start",
          {"routed_experts_prompt_start": -1},
          "routed_experts_prompt_start",
      ),
      (
          "bool_prompt_start",
          {"routed_experts_prompt_start": False},
          "routed_experts_prompt_start",
      ),
      (
          "float_prompt_start",
          {"routed_experts_prompt_start": 1.0},
          "routed_experts_prompt_start",
      ),
      ("empty_request_id", {"request_id": ""}, "request_id"),
      (
          "request_id_with_turn_idx",
          {"request_id": "r1", "turn_idx": 0},
          "Cannot specify explicit request_id",
      ),
      (
          "request_id_with_attempt",
          {"request_id": "r1", "attempt": 1},
          "Cannot specify explicit request_id",
      ),
      ("neg_turn_idx", {"turn_idx": -1}, "turn_idx"),
      ("float_turn_idx", {"turn_idx": 1.0}, "turn_idx"),
      ("neg_attempt", {"attempt": -1}, "attempt"),
      ("float_attempt", {"attempt": 0.5}, "attempt"),
  )
  def test_sample_turn_rejects_invalid_args_before_pause_gate(
      self, kwargs: dict[str, Any], pattern: str
  ) -> None:
    sampler = _FakeSampler()
    executor = sampler_turn.SamplerTurnExecutor(traj_id="t1", sampler=sampler)
    # Pause executor to prove input validation fails fast before blocking.
    executor.pause()

    with self.assertRaisesRegex(ValueError, pattern):
      asyncio.run(executor.sample_turn(prompt="hi", **kwargs))
    self.assertEmpty(sampler.requests)
    self.assertEqual(executor.inflight_phase, "env")

  def test_non_sampling_response_raises_type_error_and_restores_phase(
      self,
  ) -> None:
    ticks = iter([5.0, 5.25])
    sampler = _FakeSampler(return_raw=[sampler_lib.SamplingResponse()])
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="t_bad_resp",
        sampler=sampler,
        clock=lambda: next(ticks),
    )

    with self.assertRaisesRegex(TypeError, "must return a SamplingResponse"):
      asyncio.run(executor.sample_turn(prompt="hi", max_tokens=8))

    self.assertEqual(executor.inflight_phase, "env")
    self.assertAlmostEqual(executor.sampler_time_s, 0.25)


class SamplerTurnExecutorBehaviorTest(parameterized.TestCase):

  def test_pause_resume_and_inflight_phase_transitions(self) -> None:
    async def _run() -> None:
      entered = [asyncio.Event(), asyncio.Event()]
      release = [asyncio.Event(), asyncio.Event()]
      turn_counter = [0]

      def _on_sample(
          req: sampler_lib.SamplingRequest,
      ) -> asyncio.Future[sampler_lib.SamplingResponse]:
        idx = turn_counter[0]
        turn_counter[0] += 1
        entered[idx].set()

        async def _finish() -> sampler_lib.SamplingResponse:
          await release[idx].wait()
          return sampler_lib.SamplingResponse(
              request_id=req.request_id,
              text=f"t{idx}",
              token_ids=np.array([10 + idx], dtype=np.int32),
          )

        return asyncio.ensure_future(_finish())

      sampler = _FakeSampler(on_sample=_on_sample)
      executor = sampler_turn.SamplerTurnExecutor(
          traj_id="traj_phase",
          sampler=sampler,
      )
      self.assertEqual(executor.traj_id, "traj_phase")
      self.assertFalse(executor.is_paused)
      self.assertEqual(executor.inflight_phase, "env")

      with mock.patch.object(
          executor,
          "_set_inflight_phase",
          wraps=executor._set_inflight_phase,
      ) as set_phase_spy:
        # Turn 0 unpaused: never transitions through "paused".
        task0 = asyncio.create_task(
            executor.sample_turn(prompt="p0", max_tokens=16, turn_idx=0)
        )
        await asyncio.wait_for(entered[0].wait(), timeout=5.0)
        self.assertEqual(executor.inflight_phase, "sampling")
        # Pause while sampling keeps executor phase as "sampling".
        executor.pause()
        self.assertTrue(executor.is_paused)
        await asyncio.sleep(0.01)
        self.assertEqual(executor.inflight_phase, "sampling")
        release[0].set()
        res0 = await asyncio.wait_for(task0, timeout=5.0)
        self.assertEqual(res0.request_id, "traj_phase:t0:a0")
        self.assertEqual(executor.inflight_phase, "env")

        # Turn 1 parks at pause gate in "paused" until resumed.
        task1 = asyncio.create_task(
            executor.sample_turn(prompt="p1", max_tokens=16, turn_idx=1)
        )
        await test_utils.wait_until(lambda: executor.inflight_phase == "paused")
        self.assertFalse(entered[1].is_set())

        # Resume immediately followed by pause before task wakes keeps it
        # paused.
        executor.resume()
        executor.pause()
        await asyncio.sleep(0.01)
        self.assertEqual(executor.inflight_phase, "paused")
        self.assertFalse(entered[1].is_set())

        executor.resume()
        self.assertFalse(executor.is_paused)
        await asyncio.wait_for(entered[1].wait(), timeout=5.0)
        self.assertEqual(executor.inflight_phase, "sampling")
        release[1].set()
        res1 = await asyncio.wait_for(task1, timeout=5.0)
        self.assertEqual(res1.request_id, "traj_phase:t1:a0")
        self.assertEqual(executor.inflight_phase, "env")

      self.assertEqual(
          [call.args[0] for call in set_phase_spy.call_args_list],
          ["sampling", "env", "paused", "env", "sampling", "env"],
      )

    asyncio.run(_run())

  def test_unpaused_wait_unpaused_never_transitions_through_paused(
      self,
  ) -> None:
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_no_blip",
        sampler=_FakeSampler(),
    )

    async def _run() -> list[otel_registry.RolloutInflightPhase]:
      with mock.patch.object(
          executor,
          "_set_inflight_phase",
          wraps=executor._set_inflight_phase,
      ) as set_phase_spy:
        await executor.wait_unpaused()
        await executor.sample_turn(prompt="hi", max_tokens=4)
      return [call.args[0] for call in set_phase_spy.call_args_list]

    self.assertEqual(asyncio.run(_run()), ["sampling", "env"])

  def test_cancellation_in_pause_and_sampling_restores_env_and_accounting(
      self,
  ) -> None:
    async def _run() -> None:
      # 1. Cancel while parked in wait_unpaused: restores env, never calls
      #    sampler or clock, and does not advance auto turn index.
      ticks = iter([10.0, 10.4, 20.0, 20.1])
      entered_sample = asyncio.Event()

      def _blocking_sample(
          req: sampler_lib.SamplingRequest,
      ) -> asyncio.Future[sampler_lib.SamplingResponse]:
        del req
        entered_sample.set()
        return asyncio.get_running_loop().create_future()

      sampler = _FakeSampler(on_sample=_blocking_sample)
      executor = sampler_turn.SamplerTurnExecutor(
          traj_id="traj_cancel",
          sampler=sampler,
          clock=lambda: next(ticks),
      )
      executor.pause()
      paused_task = asyncio.create_task(
          executor.sample_turn(prompt="p0", max_tokens=8)
      )
      await test_utils.wait_until(lambda: executor.inflight_phase == "paused")
      paused_task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await paused_task
      self.assertEqual(executor.inflight_phase, "env")
      self.assertEmpty(sampler.requests)
      self.assertEqual(executor.sampler_time_s, 0.0)

      # 2. Resume and cancel inside sampler.sample(): restores env and
      #    accumulates elapsed time; auto turn index starts at 0.
      executor.resume()
      sampling_task = asyncio.create_task(
          executor.sample_turn(prompt="p0", max_tokens=8)
      )
      await asyncio.wait_for(entered_sample.wait(), timeout=5.0)
      self.assertEqual(executor.inflight_phase, "sampling")
      self.assertEqual(sampler.requests[0].request_id, "traj_cancel:t0:a0")
      sampling_task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await sampling_task
      self.assertEqual(executor.inflight_phase, "env")
      self.assertAlmostEqual(executor.sampler_time_s, 0.4)

      # 3. Exception inside sampler.sample(): restores env and accumulates time.
      failing_sampler = _FakeSampler(fail_with=RuntimeError("boom"))
      failing_executor = sampler_turn.SamplerTurnExecutor(
          traj_id="traj_err",
          sampler=failing_sampler,
          clock=lambda: next(ticks),
      )
      with self.assertRaisesRegex(RuntimeError, "boom"):
        await failing_executor.sample_turn(prompt="p", max_tokens=8)
      self.assertEqual(failing_executor.inflight_phase, "env")
      self.assertAlmostEqual(failing_executor.sampler_time_s, 0.1)

    asyncio.run(_run())

  def test_inflight_phase_thread_safe_under_concurrent_reader(self) -> None:
    valid_phases = frozenset(otel_registry.ROLLOUT_INFLIGHT_PHASES)
    observed: list[otel_registry.RolloutInflightPhase] = []
    stop_reader = threading.Event()
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_threadsafe",
        sampler=_FakeSampler(),
    )

    def _reader() -> None:
      while not stop_reader.is_set():
        observed.append(executor.inflight_phase)

    async def _run() -> None:
      reader = threading.Thread(target=_reader, daemon=True)
      reader.start()
      try:
        for i in range(25):
          if i % 3 == 0:
            executor.pause()
            wait_task = asyncio.create_task(executor.wait_unpaused())
            await asyncio.sleep(0)
            executor.resume()
            await wait_task
          await executor.sample_turn(prompt="p", max_tokens=4, turn_idx=i)
      finally:
        stop_reader.set()
        reader.join(timeout=5.0)

    asyncio.run(_run())
    self.assertNotEmpty(observed)
    self.assertTrue(set(observed).issubset(valid_phases))
    self.assertEqual(executor.inflight_phase, "env")

  def test_policy_version_resolution_and_start_of_turn_capture(self) -> None:
    live_version = [1]

    def _advance_during_sample(
        req: sampler_lib.SamplingRequest,
    ) -> asyncio.Future[sampler_lib.SamplingResponse] | None:
      del req
      # Weight sync completes mid-turn: must not alter the active turn's
      # policy_version, only subsequent turns.
      live_version[0] += 3
      return None

    sampler = _FakeSampler(on_sample=_advance_during_sample)
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_pv",
        sampler=sampler,
        target_policy_version=2,
        policy_version_fn=lambda: live_version[0],
    )

    async def _run() -> list[int]:
      # Turn 0: live=1 < target=2 -> max(2, 1) = 2; sample advances live -> 4.
      r0 = await executor.sample_turn(prompt="p0", max_tokens=4, turn_idx=0)
      # Turn 1: live=4 > target=2 -> max(2, 4) = 4; sample advances live -> 7.
      r1 = await executor.sample_turn(prompt="p1", max_tokens=4, turn_idx=1)
      # Turn 2: live=7 > target=2 -> max(2, 7) = 7.
      r2 = await executor.sample_turn(prompt="p2", max_tokens=4, turn_idx=2)
      return [r0.policy_version, r1.policy_version, r2.policy_version]

    self.assertEqual(asyncio.run(_run()), [2, 4, 7])

  @parameterized.named_parameters(
      ("negative", -1, ValueError),
      ("negative_np_int64", np.int64(-2), ValueError),
      ("bool", True, TypeError),
      ("np_bool", np.bool_(True), TypeError),
      ("float", 2.5, TypeError),
      ("str", "2", TypeError),
  )
  def test_policy_version_fn_invalid_return_fails_fast(
      self, bad_val: Any, exc_cls: type[Exception]
  ) -> None:
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_bad_pv",
        sampler=_FakeSampler(),
        partial_rollout=True,
        policy_version_fn=lambda: bad_val,
    )
    with self.assertRaises(exc_cls):
      asyncio.run(executor.sample_turn(prompt="p", max_tokens=4))
    self.assertIsNone(executor.episode_cache_salt)

  def test_policy_version_fn_transient_error_leaves_state_unmodified(
      self,
  ) -> None:
    should_fail = [True]
    sampler = _FakeSampler()

    def _flaky_pv() -> int:
      if should_fail[0]:
        raise RuntimeError("transient pv error")
      return 3

    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_flaky_pv",
        sampler=sampler,
        partial_rollout=True,
        policy_version_fn=_flaky_pv,
    )
    with self.assertRaisesRegex(RuntimeError, "transient pv error"):
      asyncio.run(executor.sample_turn(prompt="p", max_tokens=4))
    self.assertIsNone(executor.episode_cache_salt)

    should_fail[0] = False
    res = asyncio.run(executor.sample_turn(prompt="p", max_tokens=4))
    self.assertEqual(res.request_id, "traj_flaky_pv:t0:a0")
    self.assertEqual(res.policy_version, 3)
    self.assertEqual(executor.episode_cache_salt, "policy_v3")

  def test_on_policy_version_fires_before_sample_on_success_error_and_cancel(
      self,
  ) -> None:
    async def _run() -> None:
      # 1. Success: callback fires strictly before sampler.sample() starts.
      events: list[str] = []

      def _record_sample(
          req: sampler_lib.SamplingRequest,
      ) -> asyncio.Future[sampler_lib.SamplingResponse] | None:
        del req
        events.append("sample:start")
        return None

      executor = sampler_turn.SamplerTurnExecutor(
          traj_id="traj_pv_hook",
          sampler=_FakeSampler(on_sample=_record_sample),
          target_policy_version=2,
          policy_version_fn=lambda: 5,
          on_policy_version=lambda v: events.append(f"pv:{v}"),
      )
      res = await executor.sample_turn(prompt="p", max_tokens=4, turn_idx=0)
      self.assertEqual(res.policy_version, 5)
      self.assertEqual(events, ["pv:5", "sample:start"])

      # 2. Sampler error: callback already fired before failure.
      err_versions: list[int] = []
      err_executor = sampler_turn.SamplerTurnExecutor(
          traj_id="traj_pv_err",
          sampler=_FakeSampler(fail_with=RuntimeError("boom")),
          target_policy_version=1,
          policy_version_fn=lambda: 7,
          on_policy_version=err_versions.append,
      )
      with self.assertRaisesRegex(RuntimeError, "boom"):
        await err_executor.sample_turn(prompt="p", max_tokens=4)
      self.assertEqual(err_versions, [7])

      # 3. Cancellation inside sample(): callback already fired before cancel.
      cancel_versions: list[int] = []
      entered = asyncio.Event()

      def _hang(
          req: sampler_lib.SamplingRequest,
      ) -> asyncio.Future[sampler_lib.SamplingResponse]:
        del req
        entered.set()
        return asyncio.get_running_loop().create_future()

      cancel_executor = sampler_turn.SamplerTurnExecutor(
          traj_id="traj_pv_cancel",
          sampler=_FakeSampler(on_sample=_hang),
          target_policy_version=4,
          policy_version_fn=lambda: 9,
          on_policy_version=cancel_versions.append,
      )
      task = asyncio.create_task(
          cancel_executor.sample_turn(prompt="p", max_tokens=4)
      )
      await asyncio.wait_for(entered.wait(), timeout=5.0)
      self.assertEqual(cancel_versions, [9])
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task
      self.assertEqual(cancel_versions, [9])

    asyncio.run(_run())

  @parameterized.named_parameters(
      (
          "np_int64",
          np.int64(3),
          np.int64(7),
          np.int64(16),
          np.int64(2),
          np.int64(1),
          np.int64(5),
      ),
      (
          "np_int32",
          np.int32(4),
          np.int32(2),
          np.int32(8),
          np.int32(0),
          np.int32(0),
          np.int32(0),
      ),
  )
  def test_numpy_integers_accepted_and_coerced_to_builtin_int(
      self,
      target_pv: np.integer,
      live_pv: np.integer,
      max_tokens: np.integer,
      turn_idx: np.integer,
      attempt: np.integer,
      prompt_start: np.integer,
  ) -> None:
    observed_pv: list[int] = []
    sampler = _FakeSampler()
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_np",
        sampler=sampler,
        target_policy_version=target_pv,
        policy_version_fn=lambda: live_pv,
        partial_rollout=True,
        on_policy_version=observed_pv.append,
    )
    res = asyncio.run(
        executor.sample_turn(
            prompt="p",
            max_tokens=max_tokens,
            turn_idx=turn_idx,
            attempt=attempt,
            routed_experts_prompt_start=prompt_start,
        )
    )
    expected_pv = max(int(target_pv), int(live_pv))
    self.assertIs(type(res.policy_version), int)
    self.assertEqual(res.policy_version, expected_pv)
    self.assertEqual(observed_pv, [expected_pv])
    self.assertIs(type(observed_pv[0]), int)
    req = sampler.requests[0]
    self.assertIs(type(req.max_tokens), int)
    self.assertEqual(req.max_tokens, int(max_tokens))
    self.assertIs(type(req.routed_experts_prompt_start), int)
    self.assertEqual(req.routed_experts_prompt_start, int(prompt_start))
    self.assertEqual(
        res.request_id, f"traj_np:t{int(turn_idx)}:a{int(attempt)}"
    )

  def test_partial_rollout_pins_turn0_cache_salt(self) -> None:
    live_version = [4]
    sampler = _FakeSampler()
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_salt",
        sampler=sampler,
        target_policy_version=2,
        policy_version_fn=lambda: live_version[0],
        partial_rollout=True,
    )

    async def _run() -> None:
      self.assertIsNone(executor.episode_cache_salt)
      r0 = await executor.sample_turn(prompt="p0", max_tokens=4, turn_idx=0)
      self.assertEqual(r0.policy_version, 4)
      self.assertEqual(executor.episode_cache_salt, "policy_v4")

      live_version[0] = 9
      r1 = await executor.sample_turn(prompt="p1", max_tokens=4, turn_idx=1)
      self.assertEqual(r1.policy_version, 9)
      self.assertEqual(executor.episode_cache_salt, "policy_v4")

    asyncio.run(_run())
    self.assertEqual(
        [req.cache_salt for req in sampler.requests],
        ["policy_v4", "policy_v4"],
    )

    # partial_rollout=False leaves cache_salt=None.
    s_off = _FakeSampler()
    ex_off = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_no_salt",
        sampler=s_off,
        partial_rollout=False,
    )
    asyncio.run(ex_off.sample_turn(prompt="p0", max_tokens=4, turn_idx=0))
    self.assertIsNone(ex_off.episode_cache_salt)
    self.assertIsNone(s_off.requests[0].cache_salt)

  def test_reset_clears_episode_state_and_preserves_pause(self) -> None:
    ticks = iter([10.0, 10.5, 20.0, 20.25])
    live_version = [2]
    sampler = _FakeSampler()
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_reset",
        sampler=sampler,
        target_policy_version=1,
        policy_version_fn=lambda: live_version[0],
        partial_rollout=True,
        route_key="route_reset",
        clock=lambda: next(ticks),
    )

    async def _run() -> None:
      r0 = await executor.sample_turn(prompt="p0", max_tokens=4)
      self.assertEqual(r0.request_id, "route_reset:t0:a0")
      self.assertEqual(executor.episode_cache_salt, "policy_v2")
      self.assertAlmostEqual(executor.sampler_time_s, 0.5)
      executor.release_route()
      self.assertEqual(sampler.released_routes, ["route_reset"])

      # Pause before reset() must stay active across reset().
      executor.pause()
      live_version[0] = 6
      executor.reset()
      self.assertTrue(executor.is_paused)
      self.assertEqual(executor.sampler_time_s, 0.0)
      self.assertIsNone(executor.episode_cache_salt)

      # Release is re-armed after reset() even before any turn runs.
      executor.release_route()
      self.assertEqual(sampler.released_routes, ["route_reset", "route_reset"])

      executor.resume()
      r1 = await executor.sample_turn(prompt="p1", max_tokens=4)
      self.assertEqual(r1.request_id, "route_reset:t0:a0")
      self.assertEqual(executor.episode_cache_salt, "policy_v6")
      self.assertAlmostEqual(executor.sampler_time_s, 0.25)

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("while_paused", "paused"),
      ("while_sampling", "sampling"),
  )
  def test_reset_mid_turn_raises_runtime_error(
      self, active_phase: otel_registry.RolloutInflightPhase
  ) -> None:
    async def _run() -> None:
      if active_phase == "paused":
        executor = sampler_turn.SamplerTurnExecutor(
            traj_id="traj_reset_paused", sampler=_FakeSampler()
        )
        executor.pause()
        wait_task = asyncio.create_task(executor.wait_unpaused())
        try:
          await test_utils.wait_until(
              lambda: executor.inflight_phase == "paused"
          )
          with self.assertRaisesRegex(RuntimeError, "Cannot reset.*paused"):
            executor.reset()
        finally:
          executor.resume()
          await wait_task
      else:
        entered = asyncio.Event()
        release = asyncio.Event()

        def _on_sample(
            req: sampler_lib.SamplingRequest,
        ) -> asyncio.Future[sampler_lib.SamplingResponse]:
          entered.set()

          async def _finish() -> sampler_lib.SamplingResponse:
            await release.wait()
            return sampler_lib.SamplingResponse(
                request_id=req.request_id,
                text="ok",
                token_ids=np.array([1], dtype=np.int32),
            )

          return asyncio.ensure_future(_finish())

        executor = sampler_turn.SamplerTurnExecutor(
            traj_id="traj_reset_sampling",
            sampler=_FakeSampler(on_sample=_on_sample),
        )
        sample_task = asyncio.create_task(
            executor.sample_turn(prompt="p", max_tokens=4)
        )
        try:
          await asyncio.wait_for(entered.wait(), timeout=5.0)
          self.assertEqual(executor.inflight_phase, "sampling")
          with self.assertRaisesRegex(RuntimeError, "Cannot reset.*sampling"):
            executor.reset()
        finally:
          release.set()
          await asyncio.wait_for(sample_task, timeout=5.0)

    asyncio.run(_run())

  def test_route_key_forwarding_and_idempotent_release_including_errors(
      self,
  ) -> None:
    # Calling release_route() before any sample_turn() releases exactly once.
    pre_sampler = _FakeSampler()
    pre_executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_pre_release",
        sampler=pre_sampler,
        route_key="sess_pre_sample",
    )
    pre_executor.release_route()
    pre_executor.release_route()
    self.assertEqual(pre_sampler.released_routes, ["sess_pre_sample"])

    sampler = _FakeSampler()
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_route",
        sampler=sampler,
        route_key="sess_abc123",
    )
    self.assertEqual(executor.route_key, "sess_abc123")

    async def _run() -> None:
      await executor.sample_turn(prompt="p0", max_tokens=4, turn_idx=0)
      await executor.sample_turn(prompt="p1", max_tokens=4, turn_idx=1)

    asyncio.run(_run())
    self.assertEqual(
        [req.route_key for req in sampler.requests],
        ["sess_abc123", "sess_abc123"],
    )

    # Concurrent and repeated release_route calls invoke sampler.release_route
    # once.
    barrier = threading.Barrier(4)

    def _release() -> None:
      barrier.wait()
      executor.release_route()

    threads = [threading.Thread(target=_release) for _ in range(4)]
    for t in threads:
      t.start()
    for t in threads:
      t.join(timeout=5.0)
    executor.release_route()
    self.assertEqual(sampler.released_routes, ["sess_abc123"])

    # Error path still releases route cleanly.
    err_sampler = _FakeSampler(fail_with=RuntimeError("sampler err"))
    err_executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_route_err",
        sampler=err_sampler,
        route_key="sess_err",
    )
    with self.assertRaisesRegex(RuntimeError, "sampler err"):
      try:
        asyncio.run(err_executor.sample_turn(prompt="p", max_tokens=4))
      finally:
        err_executor.release_route()
        err_executor.release_route()
    self.assertEqual(err_sampler.requests[0].route_key, "sess_err")
    self.assertEqual(err_sampler.released_routes, ["sess_err"])

    # Re-sampling after release re-arms release_route so subsequent cleanup
    # works.
    asyncio.run(executor.sample_turn(prompt="p2", max_tokens=4, turn_idx=2))
    executor.release_route()
    executor.release_route()
    self.assertEqual(sampler.released_routes, ["sess_abc123", "sess_abc123"])

    # Unpinned executor (route_key=None) forwards None and release_route is a
    # no-op.
    unpinned_sampler = _FakeSampler()
    unpinned = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_unpinned", sampler=unpinned_sampler
    )
    asyncio.run(unpinned.sample_turn(prompt="p0", max_tokens=4))
    unpinned.release_route()
    self.assertIsNone(unpinned_sampler.requests[0].route_key)
    self.assertEmpty(unpinned_sampler.released_routes)

    # Structural mock sampler omitting release_route is handled safely.
    structural = _StructuralSamplerWithoutReleaseRoute()
    structural_exec = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_struct",
        sampler=structural,  # pyrefly: ignore[bad-argument-type]
        route_key="sess_struct",
    )
    asyncio.run(structural_exec.sample_turn(prompt="p", max_tokens=4))
    structural_exec.release_route()
    self.assertEqual(structural.requests[0].route_key, "sess_struct")

  def test_unique_request_ids_and_explicit_override(self) -> None:
    sampler = _FakeSampler()
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="ep_reqid", sampler=sampler
    )

    async def _run() -> list[str]:
      r0 = await executor.sample_turn(prompt="p0", max_tokens=4)
      r1 = await executor.sample_turn(prompt="p1", max_tokens=4)
      r2 = await executor.sample_turn(
          prompt="p2", max_tokens=4, turn_idx=5, attempt=0
      )
      r3 = await executor.sample_turn(
          prompt="p2", max_tokens=4, turn_idx=5, attempt=1
      )
      r4 = await executor.sample_turn(
          prompt="p3", max_tokens=4, request_id="ep_reqid"
      )
      return [
          r0.request_id,
          r1.request_id,
          r2.request_id,
          r3.request_id,
          r4.request_id,
      ]

    result_ids = asyncio.run(_run())
    expected = [
        "ep_reqid:t0:a0",
        "ep_reqid:t1:a0",
        "ep_reqid:t5:a0",
        "ep_reqid:t5:a1",
        "ep_reqid",
    ]
    self.assertEqual(result_ids, expected)
    self.assertEqual([req.request_id for req in sampler.requests], expected)

  def test_mixed_explicit_and_implicit_turn_idx_never_collides(self) -> None:
    sampler = _FakeSampler()
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="ep_mix", sampler=sampler
    )

    async def _run() -> list[str]:
      # Explicit turn 0 advances implicit counter to 1.
      r0 = await executor.sample_turn(prompt="p0", max_tokens=4, turn_idx=0)
      r1 = await executor.sample_turn(prompt="p1", max_tokens=4)
      # Explicit jump to turn 2 advances implicit counter to 3.
      r2 = await executor.sample_turn(prompt="p2", max_tokens=4, turn_idx=2)
      r3 = await executor.sample_turn(prompt="p3", max_tokens=4)
      # Explicit retry on an earlier turn does not regress the implicit counter.
      r4 = await executor.sample_turn(
          prompt="p2", max_tokens=4, turn_idx=2, attempt=1
      )
      r5 = await executor.sample_turn(prompt="p4", max_tokens=4)
      return [
          r0.request_id,
          r1.request_id,
          r2.request_id,
          r3.request_id,
          r4.request_id,
          r5.request_id,
      ]

    result_ids = asyncio.run(_run())
    expected = [
        "ep_mix:t0:a0",
        "ep_mix:t1:a0",
        "ep_mix:t2:a0",
        "ep_mix:t3:a0",
        "ep_mix:t2:a1",
        "ep_mix:t4:a0",
    ]
    self.assertEqual(result_ids, expected)
    self.assertEqual([req.request_id for req in sampler.requests], expected)
    self.assertLen(set(result_ids), len(result_ids))

  def test_sampler_time_accounting_and_frozen_result(self) -> None:
    ticks = iter([100.0, 100.35, 200.0, 200.65])
    sampler = _FakeSampler()
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_time",
        sampler=sampler,
        clock=lambda: next(ticks),
    )

    async def _run() -> (
        tuple[sampler_turn.SamplerTurnResult, sampler_turn.SamplerTurnResult]
    ):
      r0 = await executor.sample_turn(
          prompt=np.array([1, 2, 3], dtype=np.int32),
          max_tokens=12,
          turn_idx=0,
          routed_experts_prompt_start=0,
      )
      r1 = await executor.sample_turn(
          prompt=np.array([1, 2, 3, 4, 5], dtype=np.int32),
          max_tokens=8,
          turn_idx=1,
          routed_experts_prompt_start=3,
      )
      return r0, r1

    r0, r1 = asyncio.run(_run())
    self.assertAlmostEqual(r0.elapsed_s, 0.35)
    self.assertAlmostEqual(r1.elapsed_s, 0.65)
    self.assertAlmostEqual(executor.sampler_time_s, 1.00)
    self.assertEqual(sampler.requests[0].routed_experts_prompt_start, 0)
    self.assertEqual(sampler.requests[1].routed_experts_prompt_start, 3)
    self.assertEqual(sampler.requests[0].max_tokens, 12)
    self.assertEqual(sampler.requests[1].max_tokens, 8)
    with self.assertRaises(dataclasses.FrozenInstanceError):
      r0.elapsed_s = 0.0  # pyrefly: ignore[read-only]

  @parameterized.named_parameters(
      ("while_sampling", False),
      ("while_paused", True),
  )
  def test_release_route_during_active_turn_re_releases_on_exit(
      self, release_while_paused: bool
  ) -> None:
    async def _run() -> None:
      entered = asyncio.Event()
      release = asyncio.Event()

      def _on_sample(
          req: sampler_lib.SamplingRequest,
      ) -> asyncio.Future[sampler_lib.SamplingResponse]:
        entered.set()

        async def _finish() -> sampler_lib.SamplingResponse:
          await release.wait()
          return sampler_lib.SamplingResponse(
              request_id=req.request_id,
              text="ok",
              token_ids=np.array([1], dtype=np.int32),
          )

        return asyncio.ensure_future(_finish())

      sampler = _FakeSampler(on_sample=_on_sample)
      executor = sampler_turn.SamplerTurnExecutor(
          traj_id="traj_race", sampler=sampler, route_key="sess_race"
      )
      if release_while_paused:
        executor.pause()
      task = asyncio.create_task(executor.sample_turn(prompt="p", max_tokens=4))
      if release_while_paused:
        await test_utils.wait_until(lambda: executor.inflight_phase == "paused")
      else:
        await asyncio.wait_for(entered.wait(), timeout=5.0)

      # Calling release_route() during an active turn (while paused or mid-
      # sample) releases once immediately AND arms a post-turn re-release on
      # exit so a late DP pin never leaks.
      executor.release_route()
      self.assertEqual(sampler.released_routes, ["sess_race"])
      executor.resume()
      release.set()
      await asyncio.wait_for(task, timeout=5.0)
      self.assertEqual(sampler.released_routes, ["sess_race", "sess_race"])

      # Subsequent cleanup release_route() stays idempotent.
      executor.release_route()
      self.assertEqual(sampler.released_routes, ["sess_race", "sess_race"])

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("while_paused", "paused"),
      ("while_sampling", "sampling"),
  )
  def test_concurrent_sample_turn_raises_without_clobbering_phase(
      self, active_phase: otel_registry.RolloutInflightPhase
  ) -> None:
    async def _run() -> None:
      ticks = iter([10.0, 10.5])
      entered = asyncio.Event()
      release = asyncio.Event()

      def _on_sample(
          req: sampler_lib.SamplingRequest,
      ) -> asyncio.Future[sampler_lib.SamplingResponse]:
        entered.set()

        async def _finish() -> sampler_lib.SamplingResponse:
          await release.wait()
          return sampler_lib.SamplingResponse(
              request_id=req.request_id,
              text="ok",
              token_ids=np.array([1], dtype=np.int32),
          )

        return asyncio.ensure_future(_finish())

      executor = sampler_turn.SamplerTurnExecutor(
          traj_id="traj_singleflight",
          sampler=_FakeSampler(on_sample=_on_sample),
          clock=lambda: next(ticks),
      )
      if active_phase == "paused":
        executor.pause()
      first_task = asyncio.create_task(
          executor.sample_turn(prompt="p0", max_tokens=4)
      )
      try:
        if active_phase == "paused":
          await test_utils.wait_until(
              lambda: executor.inflight_phase == "paused"
          )
        else:
          await asyncio.wait_for(entered.wait(), timeout=5.0)
          self.assertEqual(executor.inflight_phase, "sampling")

        with self.assertRaisesRegex(RuntimeError, "Concurrent sample_turn"):
          await executor.sample_turn(prompt="p1", max_tokens=4)
        self.assertEqual(executor.inflight_phase, active_phase)
      finally:
        executor.resume()
        release.set()
        await asyncio.wait_for(first_task, timeout=5.0)
      self.assertEqual(executor.inflight_phase, "env")
      self.assertAlmostEqual(executor.sampler_time_s, 0.5)

    asyncio.run(_run())

  def test_default_request_id_scopes_by_route_key_when_set(self) -> None:
    s1 = _FakeSampler()
    s2 = _FakeSampler()
    ex1 = sampler_turn.SamplerTurnExecutor(
        traj_id="dup_traj", sampler=s1, route_key="dup_traj#a1"
    )
    ex2 = sampler_turn.SamplerTurnExecutor(
        traj_id="dup_traj", sampler=s2, route_key="dup_traj#b2"
    )

    async def _run() -> tuple[str, str]:
      r1 = await ex1.sample_turn(prompt="p", max_tokens=4)
      r2 = await ex2.sample_turn(prompt="p", max_tokens=4)
      return r1.request_id, r2.request_id

    id1, id2 = asyncio.run(_run())
    self.assertEqual(id1, "dup_traj#a1:t0:a0")
    self.assertEqual(id2, "dup_traj#b2:t0:a0")
    self.assertNotEqual(id1, id2)

  def test_stop_strings_forwarded_and_validated_before_pause_gate(self) -> None:
    sampler = _FakeSampler()
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_stop", sampler=sampler
    )

    async def _run() -> None:
      await executor.sample_turn(prompt="p0", max_tokens=4)
      await executor.sample_turn(prompt="p1", max_tokens=4, stop=())
      await executor.sample_turn(
          prompt="p2", max_tokens=4, stop=("DONE", "STOP")
      )

    asyncio.run(_run())
    self.assertEqual(
        [req.stop for req in sampler.requests],
        [None, (), ("DONE", "STOP")],
    )

    executor.pause()
    with self.assertRaisesRegex(TypeError, "stop must be a tuple"):
      asyncio.run(
          executor.sample_turn(
              prompt="p3",
              max_tokens=4,
              stop=["DONE"],  # pyrefly: ignore[bad-argument-type]
          )
      )
    with self.assertRaisesRegex(ValueError, "non-empty strings"):
      asyncio.run(executor.sample_turn(prompt="p3", max_tokens=4, stop=("",)))
    self.assertLen(sampler.requests, 3)

  def test_pause_wait_s_accumulates_and_resets_independently_of_clock(
      self,
  ) -> None:
    sample_ticks = iter([10.0, 10.25])
    pause_ticks = iter([100.0, 101.5, 200.0, 200.75])
    sampler = _FakeSampler()
    executor = sampler_turn.SamplerTurnExecutor(
        traj_id="traj_pause_wait",
        sampler=sampler,
        clock=lambda: next(sample_ticks),
        pause_clock=lambda: next(pause_ticks),
    )

    async def _run() -> None:
      self.assertEqual(executor.pause_wait_s, 0.0)
      executor.pause()
      turn_task = asyncio.create_task(
          executor.sample_turn(prompt="p0", max_tokens=4)
      )
      await test_utils.wait_until(lambda: executor.inflight_phase == "paused")
      executor.resume()
      await asyncio.wait_for(turn_task, timeout=5.0)
      self.assertAlmostEqual(executor.pause_wait_s, 1.5)
      self.assertAlmostEqual(executor.sampler_time_s, 0.25)

      # Cancellation while paused still records pause_wait_s.
      executor.pause()
      cancelled_task = asyncio.create_task(
          executor.sample_turn(prompt="p1", max_tokens=4)
      )
      await test_utils.wait_until(lambda: executor.inflight_phase == "paused")
      cancelled_task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await cancelled_task
      self.assertAlmostEqual(executor.pause_wait_s, 2.25)

      executor.reset()
      self.assertEqual(executor.pause_wait_s, 0.0)
      self.assertTrue(executor.is_paused)

    asyncio.run(_run())


if __name__ == "__main__":
  absltest.main()
