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

"""Unit tests for session_runner contracts, registry, and outcome resolution."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from tunix.rl.agentic.agents import agent_types
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.rl.rollout import openai_wire
from tunix.rl.rollout import session_runner
from tunix.trajectory import trajectory as trajectory_lib

_Outcome = session_runner.SessionOutcome
_E_OK = session_runner.RunnerExitReason.COMPLETED
_E_HARN = session_runner.RunnerExitReason.HARNESS_ERROR
_E_INFRA = session_runner.RunnerExitReason.INFRA_ERROR
_E_VER = session_runner.RunnerExitReason.VERIFIER_ERROR
_E_TO = session_runner.RunnerExitReason.TIMEOUT

_CTX = openai_wire.SessionTerminalReason.MAX_CONTEXT_LIMIT_REACHED
_STEPS = openai_wire.SessionTerminalReason.MAX_STEPS_REACHED
_GEN_END = openai_wire.SessionTerminalReason.GENERATION_ENDED
_FATAL = openai_wire.SessionTerminalReason.FATAL_PROTOCOL_ERROR
_CANCEL = openai_wire.SessionTerminalReason.CANCELLED

_T_OK = agent_types.TrajectoryStatus.SUCCEEDED
_T_CTX = agent_types.TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED
_T_STEPS = agent_types.TrajectoryStatus.MAX_STEPS_REACHED
_T_TO = agent_types.TrajectoryStatus.TIMEOUT
_FATAL_EXC = openai_wire.SessionFatalError(
    "Prefix diverged", http_status=422, code="prefix_divergence"
)


class _BaseDriver:

  def __init__(self, traj_id: str) -> None:
    self.traj_id = traj_id
    self.route_key = traj_id
    self.is_done = False
    self._paused = False

  @property
  def is_paused(self) -> bool:
    return self._paused

  @property
  def inflight_phase(self) -> otel_registry.RolloutInflightPhase:
    return "paused" if self._paused else "env"

  def pause(self) -> None:
    self._paused = True

  def resume(self) -> None:
    self._paused = False

  def cancel(self) -> None:
    self.is_done = True

  def get_accumulated_token_ids(self) -> list[int]:
    return [1, 2, 3]


class _ItemDriver(_BaseDriver):

  async def run_episode(self) -> agent_types.TrajectoryItem:
    self.is_done = True
    return agent_types.TrajectoryItem(prompt_id="p0", group_index=0, traj={})


class _ErrorDriver(_BaseDriver):

  async def run_episode(
      self,
  ) -> agent_types.TrajectoryItem | trajectory_lib.TrajectoryError:
    self.is_done = True
    return trajectory_lib.TrajectoryError(
        trajectory_id=self.traj_id,
        prompt_id="p0",
        error_message="failed",
        error_type="EmptySessionError",
    )


class _DummyRunner:

  def __init__(self, tag: str = "default") -> None:
    self.tag = tag

  async def run(
      self,
      *,
      request: datatypes.RolloutRequest,
      endpoint: session_runner.SessionEndpoint,
      episode_timeout_s: float,
      teardown_timeout_s: float,
  ) -> session_runner.SessionOutcome:
    del request, episode_timeout_s, teardown_timeout_s
    endpoint.end_generation()
    return _Outcome(
        exit_reason=_E_OK, reward=1.0, diagnostics={"tag": self.tag}
    )


def _make_endpoint(**overrides: Any) -> session_runner.SessionEndpoint:
  kwargs: dict[str, Any] = {
      "base_url": "http://127.0.0.1:8080/w/w0/inst_1/s/sess_abc/v1",
      "model": "tunix-policy",
      "api_key": "super-secret-bearer-token",
      "session_id": "sess_abc",
      "get_terminal_reason": lambda: None,
      "end_generation": lambda: None,
  }
  kwargs.update(overrides)
  return session_runner.SessionEndpoint(**kwargs)


class ProtocolConformanceTest(absltest.TestCase):

  def test_driver_and_runner_protocols(self) -> None:
    item_drv: session_runner.RolloutEpisodeDriver = _ItemDriver("traj_0_g0")
    err_drv: session_runner.RolloutEpisodeDriver = _ErrorDriver("traj_1_g0")
    self.assertIsInstance(item_drv, session_runner.RolloutEpisodeDriver)
    self.assertIsInstance(err_drv, session_runner.RolloutEpisodeDriver)
    self.assertNotIsInstance(object(), session_runner.RolloutEpisodeDriver)
    self.assertIsInstance(
        asyncio.run(item_drv.run_episode()), agent_types.TrajectoryItem
    )
    self.assertIsInstance(
        asyncio.run(err_drv.run_episode()), trajectory_lib.TrajectoryError
    )

    runner: session_runner.AgentSessionRunner = _DummyRunner("ok")
    self.assertIsInstance(runner, session_runner.AgentSessionRunner)
    self.assertNotIsInstance(object(), session_runner.AgentSessionRunner)
    ended: list[bool] = []
    outcome = asyncio.run(
        runner.run(
            request=datatypes.RolloutRequest(prompt="hi", prompt_id="p0"),
            endpoint=_make_endpoint(end_generation=lambda: ended.append(True)),
            episode_timeout_s=10.0,
            teardown_timeout_s=5.0,
        )
    )
    self.assertEqual(ended, [True])
    self.assertEqual(outcome.exit_reason, _E_OK)
    self.assertEqual(outcome.reward, 1.0)


class SessionEndpointTest(parameterized.TestCase):

  def test_repr_redacts_api_key_and_callbacks(self) -> None:
    secret = "tok_9f8e7d6c5b4a3210_secret"
    endpoint = _make_endpoint(api_key=secret)
    rendered = repr(endpoint)
    self.assertNotIn(secret, rendered)
    self.assertNotIn("api_key", rendered)
    self.assertNotIn("get_terminal_reason", rendered)
    self.assertNotIn("end_generation", rendered)
    self.assertIn("sess_abc", rendered)
    self.assertIn(endpoint.base_url, rendered)
    self.assertEqual(endpoint.api_key, secret)

  @parameterized.named_parameters(
      ("base_url_empty", "base_url", "", ValueError),
      ("base_url_type", "base_url", 123, TypeError),
      ("model_blank", "model", "  ", ValueError),
      ("api_key_blank", "api_key", "\t\n", ValueError),
      ("api_key_type", "api_key", b"bytes", TypeError),
      ("session_id_empty", "session_id", "", ValueError),
      ("get_terminal_bad", "get_terminal_reason", None, TypeError),
      ("end_gen_bad", "end_generation", "noop", TypeError),
  )
  def test_rejects_invalid_fields(
      self, field_name: str, bad_value: Any, exc_type: type[Exception]
  ) -> None:
    with self.assertRaisesRegex(exc_type, field_name):
      _make_endpoint(**{field_name: bad_value})


class SessionOutcomeTest(parameterized.TestCase):

  def test_normalizes_and_freezes_containers(self) -> None:
    raw_m: dict[str, Any] = {"turns": 3, "score": 0.25}
    raw_d: dict[str, Any] = {"flag": True, "n": 7, "lat": 1.5, "s": "ok"}
    outcome = _Outcome(
        exit_reason=_E_OK, reward=1, metrics=raw_m, diagnostics=raw_d
    )
    self.assertEqual(outcome.reward, 1.0)
    self.assertIs(type(outcome.reward), float)
    self.assertEqual(outcome.metrics, {"turns": 3.0, "score": 0.25})
    self.assertIs(type(outcome.metrics["turns"]), float)
    self.assertIs(outcome.diagnostics["flag"], True)
    self.assertIs(type(outcome.diagnostics["n"]), int)

    raw_m["extra"] = 9.0
    raw_d["extra"] = "mutated"
    self.assertNotIn("extra", outcome.metrics)
    self.assertNotIn("extra", outcome.diagnostics)

    mut_m: Any = outcome.metrics
    mut_d: Any = outcome.diagnostics
    with self.assertRaises(TypeError):
      mut_m["turns"] = 4.0
    with self.assertRaises(TypeError):
      mut_d["flag"] = False

  @parameterized.named_parameters(
      ("bad_exit", "exit_reason", "completed", TypeError),
      ("reward_bool", "reward", True, TypeError),
      ("reward_str", "reward", "1", TypeError),
      ("reward_nan", "reward", float("nan"), ValueError),
      ("reward_inf", "reward", float("inf"), ValueError),
      ("reward_ninf", "reward", float("-inf"), ValueError),
      ("metrics_type", "metrics", [("a", 1.0)], TypeError),
      ("metrics_key_type", "metrics", {1: 1.0}, TypeError),
      ("metrics_key_blank", "metrics", {" ": 1.0}, ValueError),
      ("metrics_bool", "metrics", {"a": True}, TypeError),
      ("metrics_str", "metrics", {"a": "1"}, TypeError),
      ("metrics_nan", "metrics", {"a": float("nan")}, ValueError),
      ("metrics_inf", "metrics", {"a": float("inf")}, ValueError),
      ("diags_type", "diagnostics", ["a"], TypeError),
      ("diags_key_type", "diagnostics", {1: "x"}, TypeError),
      ("diags_key_empty", "diagnostics", {"": "x"}, ValueError),
      ("diags_none", "diagnostics", {"a": None}, TypeError),
      ("diags_list", "diagnostics", {"a": [1]}, TypeError),
      ("diags_nan", "diagnostics", {"a": float("nan")}, ValueError),
      ("diags_ninf", "diagnostics", {"a": float("-inf")}, ValueError),
  )
  def test_rejects_invalid_fields(
      self, field_name: str, bad_value: Any, exc_type: type[Exception]
  ) -> None:
    kwargs: dict[str, Any] = {"exit_reason": _E_OK, field_name: bad_value}
    with self.assertRaises(exc_type):
      _Outcome(**kwargs)

  @parameterized.named_parameters(
      ("infra_zero_reward", _E_INFRA, 0.0),
      ("verifier_nonzero_reward", _E_VER, 1.0),
  )
  def test_forbids_reward_on_non_gradable_exits(
      self, exit_reason: session_runner.RunnerExitReason, reward: float
  ) -> None:
    with self.assertRaisesRegex(ValueError, "forbids a reward"):
      _Outcome(exit_reason=exit_reason, reward=reward)


class SessionRunnerRegistryTest(absltest.TestCase):

  def test_lifecycle_and_validation(self) -> None:
    reg = session_runner.SessionRunnerRegistry("TestRegistry")

    @reg.register("beta")
    class _BetaRunner(_DummyRunner):
      pass

    def _make_alpha() -> session_runner.AgentSessionRunner:
      return _DummyRunner("alpha")

    self.assertIs(reg.register("alpha", _make_alpha), _make_alpha)
    self.assertIn("alpha", reg)
    self.assertNotIn(123, reg)
    self.assertEqual(reg.list_names(), ("alpha", "beta"))
    self.assertIs(reg.get("alpha"), _make_alpha)
    self.assertIs(reg.get("beta"), _BetaRunner)

    with self.assertRaisesRegex(KeyError, "already registered"):
      reg.register("alpha", _DummyRunner)
    reg.register("alpha", _DummyRunner, overwrite=True)
    self.assertIs(reg.get("alpha"), _DummyRunner)

    self.assertIs(reg.unregister("alpha"), _DummyRunner)
    self.assertEqual(reg.list_names(), ("beta",))
    with self.assertRaisesRegex(KeyError, "Available runners"):
      reg.get("alpha")
    with self.assertRaisesRegex(KeyError, "not registered"):
      reg.unregister("alpha")

    bad_reg: Any = reg
    with self.assertRaises(ValueError):
      session_runner.SessionRunnerRegistry("  ")
    with self.assertRaises(ValueError):
      reg.register("", _DummyRunner)
    with self.assertRaises(TypeError):
      bad_reg.register(123, _DummyRunner)
    with self.assertRaises(TypeError):
      bad_reg.register("bad", "not_callable")
    with self.assertRaises(TypeError):
      bad_reg.register("bad_flag", _DummyRunner, overwrite="yes")

  def test_thread_safe_concurrent_lifecycle(self) -> None:
    reg = session_runner.SessionRunnerRegistry()
    n_threads = 8
    barrier = threading.Barrier(n_threads)
    errors: list[BaseException] = []

    def _worker(wid: int) -> None:
      try:
        barrier.wait()
        for step in range(20):
          name = f"runner_{wid}_{step}"
          reg.register(name, _DummyRunner)
          self.assertIs(reg.get(name), _DummyRunner)
          _ = reg.list_names()
          self.assertIs(reg.unregister(name), _DummyRunner)
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)

    threads = [
        threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)
    ]
    for t in threads:
      t.start()
    for t in threads:
      t.join()
    self.assertEmpty(errors)
    self.assertEqual(reg.list_names(), ())

  def test_module_level_registry_aliases(self) -> None:
    def _cleanup(name: str) -> None:
      if name in session_runner.SESSION_RUNNER_REGISTRY:
        session_runner.unregister_session_runner(name)

    direct = "session_runner_test_global_direct"
    decorated = "session_runner_test_global_decorated"
    self.addCleanup(_cleanup, direct)
    self.addCleanup(_cleanup, decorated)

    session_runner.register_session_runner(direct, _DummyRunner)

    @session_runner.register_session_runner(decorated)
    class _GlobalDecoratedRunner(_DummyRunner):
      pass

    self.assertIn(direct, session_runner.list_session_runners())
    self.assertIs(session_runner.get_session_runner(direct), _DummyRunner)
    self.assertIs(
        session_runner.get_session_runner(decorated), _GlobalDecoratedRunner
    )
    self.assertIs(
        session_runner.unregister_session_runner(direct), _DummyRunner
    )
    self.assertNotIn(direct, session_runner.list_session_runners())


class SessionResolutionTest(parameterized.TestCase):

  def test_gradable_coerces_int_reward(self) -> None:
    res = session_runner.GradableResolution(status=_T_OK, reward=1)
    self.assertEqual(res.status, _T_OK)
    self.assertEqual(res.reward, 1.0)
    self.assertIs(type(res.reward), float)

  @parameterized.named_parameters(
      ("bad_status", {"status": "SUCCEEDED", "reward": 1.0}, TypeError),
      ("bool_reward", {"status": _T_OK, "reward": True}, TypeError),
      ("nan_reward", {"status": _T_OK, "reward": float("nan")}, ValueError),
      ("inf_reward", {"status": _T_OK, "reward": float("inf")}, ValueError),
  )
  def test_rejects_invalid_gradable_resolution(
      self, kwargs: dict[str, Any], exc_type: type[Exception]
  ) -> None:
    with self.assertRaises(exc_type):
      session_runner.GradableResolution(**kwargs)

  @parameterized.named_parameters(
      ("blank_type", {"error_type": " ", "error_message": "m"}, ValueError),
      ("non_str_type", {"error_type": 123, "error_message": "m"}, TypeError),
      ("blank_msg", {"error_type": "Err", "error_message": ""}, ValueError),
      ("non_str_msg", {"error_type": "Err", "error_message": None}, TypeError),
  )
  def test_rejects_invalid_error_resolution(
      self, kwargs: dict[str, Any], exc_type: type[Exception]
  ) -> None:
    with self.assertRaises(exc_type):
      session_runner.ErrorResolution(**kwargs)


class ResolveSessionOutcomeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("exc", _FATAL, _E_OK, 3, _FATAL_EXC, "SessionFatalError", "Prefix"),
      ("beats_infra", _FATAL, _E_INFRA, 0, None, "SessionFatalError", "fatal"),
      (
          "empty_exc",
          _FATAL,
          _E_OK,
          2,
          ValueError(""),
          "ValueError",
          "ValueError",
      ),
      (
          "exc_open",
          None,
          _E_OK,
          2,
          RuntimeError("Tools"),
          "RuntimeError",
          "Tools",
      ),
      ("cancelled", _CANCEL, _E_OK, 2, None, "SessionCancelledError", "cancel"),
  )
  def test_priority_2_aborted_and_cancelled(
      self,
      term: openai_wire.SessionTerminalReason | None,
      exit_r: session_runner.RunnerExitReason,
      turns: int,
      fatal_error: Exception | None,
      expected_type: str,
      expected_substr: str,
  ) -> None:
    reward = None if exit_r == _E_INFRA else 1.0
    res = session_runner.resolve_session_outcome(
        outcome=_Outcome(exit_reason=exit_r, reward=reward),
        terminal_reason=term,
        committed_turns=turns,
        runner_provides_reward=True,
        fatal_error=fatal_error,
    )
    self.assertIsInstance(res, session_runner.ErrorResolution)
    assert isinstance(res, session_runner.ErrorResolution)
    self.assertEqual(res.error_type, expected_type)
    self.assertIn(expected_substr, res.error_message)

  @parameterized.named_parameters(
      # Priority 3: INFRA_ERROR / VERIFIER_ERROR (never silently 0.0).
      ("p3_infra_open", None, _E_INFRA, None, 2, True, "RunnerInfraError"),
      ("p3_infra_ctx", _CTX, _E_INFRA, None, 2, False, "RunnerInfraError"),
      ("p3_ver_steps", _STEPS, _E_VER, None, 5, True, "RunnerVerifierError"),
      ("p3_ver_zero", _GEN_END, _E_VER, None, 0, False, "RunnerVerifierError"),
      # Priority 4: Zero committed turns.
      ("p4_open_ok", None, _E_OK, 1.0, 0, True, "EmptySessionError"),
      ("p4_gen_ok", _GEN_END, _E_OK, None, 0, False, "EmptySessionError"),
      ("p4_ctx_ok", _CTX, _E_OK, 1.0, 0, True, "EmptySessionError"),
      ("p4_steps_harn", _STEPS, _E_HARN, 0.5, 0, True, "EmptySessionError"),
      ("p4_timeout", None, _E_TO, 0.2, 0, True, "EmptySessionError"),
      # Priority 5: Sealed limit missing required reward.
      ("p5_ctx_ok_nr", _CTX, _E_OK, None, 1, True, "MissingRewardError"),
      ("p5_ctx_harn_nr", _CTX, _E_HARN, None, 1, True, "MissingRewardError"),
      ("p5_steps_ok_nr", _STEPS, _E_OK, None, 1, True, "MissingRewardError"),
      ("p5_step_harn_nr", _STEPS, _E_HARN, None, 1, True, "MissingRewardError"),
      # Priority 6: Unsealed HARNESS_ERROR.
      ("p6_open_harn", None, _E_HARN, None, 2, True, "RunnerHarnessError"),
      ("p6_open_harn_r", None, _E_HARN, 0.8, 2, False, "RunnerHarnessError"),
      ("p6_gen_harn", _GEN_END, _E_HARN, 1.0, 2, True, "RunnerHarnessError"),
      # Priority 8: COMPLETED missing required reward.
      ("p8_open_nr", None, _E_OK, None, 1, True, "MissingRewardError"),
      ("p8_gen_nr", _GEN_END, _E_OK, None, 1, True, "MissingRewardError"),
  )
  def test_precedence_error_outcomes(
      self,
      term: openai_wire.SessionTerminalReason | None,
      exit_r: session_runner.RunnerExitReason,
      reward: float | None,
      turns: int,
      req_reward: bool,
      expected_type: str,
  ) -> None:
    res = session_runner.resolve_session_outcome(
        outcome=_Outcome(exit_reason=exit_r, reward=reward),
        terminal_reason=term,
        committed_turns=turns,
        runner_provides_reward=req_reward,
    )
    self.assertIsInstance(res, session_runner.ErrorResolution)
    assert isinstance(res, session_runner.ErrorResolution)
    self.assertEqual(res.error_type, expected_type)

  @parameterized.named_parameters(
      # Priority 5: Sealed limit + COMPLETED / HARNESS_ERROR -> gradable.
      ("p5_ctx_ok", _CTX, _E_OK, 0.75, True, _T_CTX, 0.75),
      ("p5_ctx_harn", _CTX, _E_HARN, 0.5, True, _T_CTX, 0.5),
      ("p5_steps_ok", _STEPS, _E_OK, 1.0, True, _T_STEPS, 1.0),
      ("p5_steps_harn", _STEPS, _E_HARN, 0.25, True, _T_STEPS, 0.25),
      ("p5_ctx_ext_none", _CTX, _E_HARN, None, False, _T_CTX, 0.0),
      ("p5_steps_ext_zero", _STEPS, _E_OK, 0.9, False, _T_STEPS, 0.0),
      # Priority 7: TIMEOUT with >= 1 committed turn.
      ("p7_open_none", None, _E_TO, None, True, _T_TO, 0.0),
      ("p7_open_rwd", None, _E_TO, 0.4, True, _T_TO, 0.4),
      ("p7_gen_none", _GEN_END, _E_TO, None, False, _T_TO, 0.0),
      ("p7_ctx_none", _CTX, _E_TO, None, True, _T_TO, 0.0),
      ("p7_steps_rwd_ext_zero", _STEPS, _E_TO, 0.3, False, _T_TO, 0.0),
      ("p7_steps_rwd", _STEPS, _E_TO, 0.3, True, _T_TO, 0.3),
      # Priority 8: Open / GENERATION_ENDED + COMPLETED -> SUCCEEDED.
      ("p8_open_ok", None, _E_OK, 1.0, True, _T_OK, 1.0),
      ("p8_gen_ok", _GEN_END, _E_OK, 0.6, True, _T_OK, 0.6),
      ("p8_open_ext_none", None, _E_OK, None, False, _T_OK, 0.0),
      ("p8_gen_ext_zero", _GEN_END, _E_OK, 0.9, False, _T_OK, 0.0),
  )
  def test_precedence_trajectory_outcomes(
      self,
      term: openai_wire.SessionTerminalReason | None,
      exit_r: session_runner.RunnerExitReason,
      reward: float | None,
      req_reward: bool,
      expected_status: agent_types.TrajectoryStatus,
      expected_reward: float,
  ) -> None:
    res = session_runner.resolve_session_outcome(
        outcome=_Outcome(exit_reason=exit_r, reward=reward),
        terminal_reason=term,
        committed_turns=2,
        runner_provides_reward=req_reward,
    )
    self.assertIsInstance(res, session_runner.GradableResolution)
    assert isinstance(res, session_runner.GradableResolution)
    self.assertEqual(res.status, expected_status)
    self.assertEqual(res.reward, expected_reward)

  @parameterized.named_parameters(
      ("bad_outcome", {"outcome": "bad"}, TypeError),
      ("bad_term", {"terminal_reason": "max_steps"}, TypeError),
      ("neg_turns", {"committed_turns": -1}, ValueError),
      ("bool_turns", {"committed_turns": True}, TypeError),
      ("bad_provides", {"runner_provides_reward": 1}, TypeError),
      ("str_fatal", {"fatal_error": "not_an_exception"}, TypeError),
      ("int_fatal", {"fatal_error": 42}, TypeError),
  )
  def test_rejects_invalid_inputs(
      self, overrides: dict[str, Any], exc_type: type[Exception]
  ) -> None:
    kwargs: dict[str, Any] = {
        "outcome": _Outcome(exit_reason=_E_OK, reward=1.0),
        "terminal_reason": None,
        "committed_turns": 1,
        "runner_provides_reward": True,
        "fatal_error": None,
    }
    kwargs.update(overrides)
    with self.assertRaises(exc_type):
      session_runner.resolve_session_outcome(**kwargs)


if __name__ == "__main__":
  absltest.main()
