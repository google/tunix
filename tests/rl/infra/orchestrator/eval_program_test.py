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


"""Tests for `eval_program`."""

import asyncio
import collections
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import dataclasses
import json
import pathlib

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.rl.algo import algorithm_config
from tunix.rl.algo import reward_manager as reward_manager_lib
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import eval_program
from tunix.sft import metrics_logger as metrics_logger_lib

_Status = datatypes.TrajectoryStatus


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Outcome:
  """How one rollout ends."""

  status: datatypes.TrajectoryStatus = _Status.SUCCEEDED
  reward: float = 0.0


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Dispatch:
  """One `dispatch_rollouts` call."""

  prompt_ids: tuple[str, ...]
  num_generations: int
  max_response_length: int | None


class _FakeEngine:
  """The rollout calls of an engine; every rollout completes at once.

  A rollout is shaped as the real engine returns it: a rollout worker's
  Token-mode trajectory, or, for `FAILED`, the trajectory the engine builds
  from a worker error.
  """

  def __init__(
      self,
      outcome: Callable[[str, int], _Outcome],
      *,
      max_rollouts_per_poll: int | None = None,
  ):
    self._outcome = outcome
    self._max_rollouts_per_poll = max_rollouts_per_poll
    self._completed: collections.deque[datatypes.TrajectoryItem] = (
        collections.deque()
    )
    self.dispatches: list[_Dispatch] = []
    self.max_in_flight = 0

  def rollout(
      self, prompt_id: str, group_index: int
  ) -> datatypes.TrajectoryItem:
    outcome = self._outcome(prompt_id, group_index)
    metadata: dict[str, object] = {"group_index": group_index}
    if outcome.status == _Status.FAILED:
      metadata["error"] = "the episode raised"
      traj: dict[str, object] = {
          "conversation_masks": np.zeros(0, dtype=np.float32),
          "status": _Status.FAILED,
          "trajectory_reward": 0.0,
      }
    else:
      traj = {
          "conversation_masks": np.ones(2, dtype=np.float32),
          "conversation_text": [
              {"role": "user", "content": f"question {prompt_id}"},
              {"role": "assistant", "content": f"answer {group_index}"},
          ],
          "status": outcome.status.name,
          "trajectory_reward": outcome.reward,
      }
    return datatypes.TrajectoryItem(
        prompt_id=prompt_id,
        group_index=group_index,
        traj=traj,
        metadata=metadata,
    )

  async def dispatch_rollouts(
      self,
      prompts: Sequence[Mapping[str, object]],
      *,
      num_generations: int,
      max_response_length: int | None,
  ) -> list[str]:
    prompt_ids = tuple(str(prompt["prompt_id"]) for prompt in prompts)
    self.dispatches.append(
        _Dispatch(
            prompt_ids=prompt_ids,
            num_generations=num_generations,
            max_response_length=max_response_length,
        )
    )
    for prompt_id in prompt_ids:
      for group_index in range(num_generations):
        self._completed.append(self.rollout(prompt_id, group_index))
    self.max_in_flight = max(self.max_in_flight, len(self._completed))
    return [f"req_{prompt_id}" for prompt_id in prompt_ids]

  async def poll_rollouts(self) -> list[datatypes.TrajectoryItem]:
    count = len(self._completed)
    if self._max_rollouts_per_poll is not None:
      count = min(count, self._max_rollouts_per_poll)
    return [self._completed.popleft() for _ in range(count)]


def _prompts(count: int) -> list[dict[str, object]]:
  return [{"prompt": f"question {index}"} for index in range(count)]


def _reward_by_attempt(
    rewards: Mapping[str, Sequence[float]],
) -> Callable[[str, int], _Outcome]:
  return lambda prompt_id, group_index: _Outcome(
      reward=rewards[prompt_id][group_index]
  )


def _config(
    attempts_per_prompt: int = 1, max_in_flight_attempts: int = 8
) -> eval_program.EvalConfig:
  return eval_program.EvalConfig(
      attempts_per_prompt=attempts_per_prompt,
      max_in_flight_attempts=max_in_flight_attempts,
      max_response_length=64,
  )


class EvalConfigTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("zero_attempts", 0, 8, 64, "attempts_per_prompt"),
      ("bool_attempts", True, 8, 64, "attempts_per_prompt"),
      ("zero_in_flight", 1, 0, 64, "max_in_flight_attempts"),
      ("zero_response_length", 1, 8, 0, "max_response_length"),
  )
  def test_rejects(self, attempts, in_flight, response_length, message):
    with self.assertRaisesRegex(ValueError, f"{message} must be an int >= 1"):
      eval_program.EvalConfig(
          attempts_per_prompt=attempts,
          max_in_flight_attempts=in_flight,
          max_response_length=response_length,
      )


class EvaluateTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._reward_manager = reward_manager_lib.AgenticSequenceRewardManager(
        reward_fns=None,
        algo_config=algorithm_config.AlgorithmConfig(reward_mode="env"),
    )
    self.addCleanup(self._reward_manager.close)
    self._attempts: list[Mapping[str, object]] = []

  def _evaluate(
      self,
      engine: _FakeEngine,
      prompt_items: Iterable[Mapping[str, object]],
      config: eval_program.EvalConfig | None = None,
  ) -> eval_program.EvalResult:
    return asyncio.run(
        eval_program.evaluate(
            engine,
            prompt_items=prompt_items,
            config=config or _config(),
            reward_manager=self._reward_manager,
            log_attempt=self._attempts.append,
        )
    )

  def test_reports_mean_and_best_of_k_reward(self):
    engine = _FakeEngine(
        _reward_by_attempt({
            "eval_0": [1.0, 0.0],
            "eval_1": [0.0, 0.0],
            "eval_2": [1.0, 1.0],
        })
    )

    result = self._evaluate(engine, _prompts(3), _config(attempts_per_prompt=2))

    self.assertEqual(result.num_prompts, 3)
    self.assertEqual(result.attempts_per_prompt, 2)
    self.assertEqual(result.reward_mean, 0.5)
    self.assertAlmostEqual(result.best_of_k_reward_mean, 2 / 3)
    self.assertEqual(result.failed_attempts, 0)
    self.assertEqual(
        engine.dispatches,
        [
            _Dispatch(
                prompt_ids=("eval_0", "eval_1", "eval_2"),
                num_generations=2,
                max_response_length=64,
            )
        ],
    )

  def test_metrics_hold_the_result_and_the_reward_manager_metrics(self):
    engine = _FakeEngine(
        _reward_by_attempt({"eval_0": [4.0], "eval_1": [1.0], "eval_2": [1.0]})
    )

    # One prompt per dispatch, so the reward manager scores three groups.
    result = self._evaluate(
        engine, _prompts(3), _config(max_in_flight_attempts=1)
    )

    self.assertEqual(result.metrics["rewards/attempt_mean"], 2.0)
    self.assertEqual(result.metrics["rewards/best_of_k_mean"], 2.0)
    self.assertEqual(result.metrics["rollout/num_prompts"], 3.0)
    self.assertEqual(result.metrics["rollout/num_attempts"], 3.0)
    self.assertEqual(result.metrics["rollout/failed_attempts"], 0.0)
    # The reward manager's own metrics, reduced over the whole pass.
    np.testing.assert_allclose(result.metrics["rewards/mean"], 2.0)
    np.testing.assert_allclose(result.metrics["rewards/max"], 4.0)
    np.testing.assert_allclose(result.metrics["rewards/min"], 1.0)

  def test_keeps_at_most_max_in_flight_attempts_dispatched(self):
    engine = _FakeEngine(
        lambda *_: _Outcome(reward=1.0), max_rollouts_per_poll=1
    )

    result = self._evaluate(
        engine,
        _prompts(7),
        _config(attempts_per_prompt=2, max_in_flight_attempts=5),
    )

    self.assertEqual(result.num_prompts, 7)
    self.assertEqual(engine.max_in_flight, 5)
    self.assertEqual(
        [prompt_id for d in engine.dispatches for prompt_id in d.prompt_ids],
        [f"eval_{index}" for index in range(7)],
    )

  def test_dispatches_a_prompt_whose_attempts_exceed_the_limit(self):
    engine = _FakeEngine(lambda *_: _Outcome())

    result = self._evaluate(
        engine,
        _prompts(2),
        _config(attempts_per_prompt=4, max_in_flight_attempts=1),
    )

    self.assertEqual(result.num_prompts, 2)
    self.assertEqual(engine.max_in_flight, 4)

  def test_reads_a_one_shot_iterable(self):
    engine = _FakeEngine(lambda *_: _Outcome(reward=1.0))

    def prompts() -> Iterator[dict[str, object]]:
      yield from _prompts(3)

    result = self._evaluate(engine, prompts())

    self.assertEqual(result.num_prompts, 3)
    self.assertEqual(result.reward_mean, 1.0)

  def test_failed_attempt_counts_as_zero_and_is_reported(self):
    outcomes = {
        ("eval_0", 0): _Outcome(reward=1.0),
        ("eval_0", 1): _Outcome(status=_Status.FAILED),
        ("eval_1", 0): _Outcome(status=_Status.ENV_TIMEOUT, reward=1.0),
        ("eval_1", 1): _Outcome(status=_Status.CANCELLED, reward=1.0),
    }
    engine = _FakeEngine(
        lambda prompt_id, group_index: outcomes[(prompt_id, group_index)]
    )

    with self.assertLogs(level="WARNING") as logs:
      result = self._evaluate(
          engine, _prompts(2), _config(attempts_per_prompt=2)
      )

    self.assertEqual(result.failed_attempts, 3)
    self.assertEqual(result.reward_mean, 0.25)
    self.assertEqual(result.best_of_k_reward_mean, 0.5)
    warnings = "\n".join(logs.output)
    self.assertIn(
        "Attempt 1 of prompt eval_0 failed (status=FAILED, error=the episode"
        " raised)",
        warnings,
    )
    self.assertIn(
        "Attempt 0 of prompt eval_1 failed (status=ENV_TIMEOUT, error=none"
        " reported)",
        warnings,
    )
    self.assertIn("3 of 4 attempts failed", warnings)

  def test_agent_timeout_counts_as_zero_but_not_as_failed(self):
    engine = _FakeEngine(
        lambda *_: _Outcome(status=_Status.TIMEOUT, reward=1.0)
    )

    result = self._evaluate(engine, _prompts(1))

    self.assertEqual(result.reward_mean, 0.0)
    self.assertEqual(result.failed_attempts, 0)

  def test_truncated_attempt_keeps_its_reward(self):
    engine = _FakeEngine(
        lambda *_: _Outcome(status=_Status.MAX_STEPS_REACHED, reward=1.0)
    )

    result = self._evaluate(engine, _prompts(1))

    self.assertEqual(result.reward_mean, 1.0)

  def test_logs_one_record_per_attempt(self):
    engine = _FakeEngine(_reward_by_attempt({"eval_0": [1.0, 0.0]}))

    self._evaluate(engine, _prompts(1), _config(attempts_per_prompt=2))

    self.assertEqual(
        [
            (attempt["prompt_id"], attempt["group_index"], attempt["reward"])
            for attempt in self._attempts
        ],
        [("eval_0", 0, 1.0), ("eval_0", 1, 0.0)],
    )
    first = self._attempts[0]
    self.assertEqual(first["status"], "SUCCEEDED")
    self.assertEqual(
        first["trajectory"]["conversation_text"],
        [
            {"role": "user", "content": "question eval_0"},
            {"role": "assistant", "content": "answer 0"},
        ],
    )

  def test_rejects_an_empty_dataset(self):
    with self.assertRaisesRegex(ValueError, "has no prompts"):
      self._evaluate(_FakeEngine(lambda *_: _Outcome()), [])

  def test_rejects_a_prompt_that_already_has_a_prompt_id(self):
    with self.assertRaisesRegex(ValueError, "already has a prompt_id"):
      self._evaluate(
          _FakeEngine(lambda *_: _Outcome()),
          [{"prompt": "question", "prompt_id": "mine"}],
      )

  def test_rejects_a_non_finite_reward(self):
    engine = _FakeEngine(lambda *_: _Outcome(reward=float("nan")))

    with self.assertRaisesRegex(ValueError, "non-finite reward"):
      self._evaluate(engine, _prompts(1))

  def test_rejects_a_rollout_it_did_not_dispatch(self):

    class _ForeignRolloutEngine(_FakeEngine):

      async def poll_rollouts(self) -> list[datatypes.TrajectoryItem]:
        return [self.rollout("prompt_0", 0)]

    with self.assertRaisesRegex(RuntimeError, "did not dispatch"):
      self._evaluate(_ForeignRolloutEngine(lambda *_: _Outcome()), _prompts(1))

  def test_rejects_a_repeated_attempt(self):

    class _RepeatingEngine(_FakeEngine):

      async def poll_rollouts(self) -> list[datatypes.TrajectoryItem]:
        rollouts = await super().poll_rollouts()
        return [rollouts[0], rollouts[0]]

    with self.assertRaisesRegex(RuntimeError, "unexpected attempt 0"):
      self._evaluate(
          _RepeatingEngine(lambda *_: _Outcome()),
          _prompts(1),
          _config(attempts_per_prompt=2),
      )


class EvalProgramTest(absltest.TestCase):

  def _program(
      self,
      *,
      step: int = 0,
      fail_on_failed_attempts: bool = True,
      trajectory_log_dir: str = "",
      on_prompt_finished: Callable[[int], None] | None = None,
  ) -> eval_program.EvalProgram:
    program = eval_program.EvalProgram(
        prompt_items=_prompts(2),
        config=_config(),
        algo_config=algorithm_config.AlgorithmConfig(reward_mode="env"),
        reward_fns=[],
        step=step,
        fail_on_failed_attempts=fail_on_failed_attempts,
        metrics_logging_options=None,
        trajectory_log_dir=trajectory_log_dir,
        on_prompt_finished=on_prompt_finished,
    )
    self.addCleanup(program.close)
    return program

  def test_logs_the_result_as_eval_metrics_at_its_step(self):
    engine = _FakeEngine(
        lambda prompt_id, _: _Outcome(reward=float(prompt_id == "eval_0"))
    )
    program = self._program(step=20)

    program.run(engine)

    assert program.result is not None
    self.assertEqual(program.result.reward_mean, 0.5)
    logger = program.metrics_logger
    eval_mode = metrics_logger_lib.Mode.EVAL
    self.assertEqual(
        list(logger.get_metric_history("rewards", "attempt_mean", eval_mode)),
        [0.5],
    )
    self.assertEqual(logger.get_metric("rollout", "num_prompts", eval_mode), 2)
    self.assertEqual(program.step, 20)

  def test_failed_attempts_fail_the_run_after_the_result_is_logged(self):
    outcomes = {
        "eval_0": _Outcome(status=_Status.FAILED),
        "eval_1": _Outcome(reward=1.0),
    }
    engine = _FakeEngine(lambda prompt_id, _: outcomes[prompt_id])
    program = self._program()

    with self.assertRaisesRegex(
        eval_program.FailedAttemptsError, "1 evaluation attempt"
    ):
      program.run(engine)

    self.assertEqual(
        program.metrics_logger.get_metric(
            "rollout", "failed_attempts", metrics_logger_lib.Mode.EVAL
        ),
        1,
    )

  def test_failed_attempts_only_warn_when_the_run_may_not_fail(self):
    engine = _FakeEngine(lambda *_: _Outcome(status=_Status.FAILED))
    program = self._program(fail_on_failed_attempts=False)

    with self.assertLogs(level="WARNING") as logs:
      program.run(engine)

    assert program.result is not None
    self.assertEqual(program.result.failed_attempts, 2)
    self.assertIn("2 of 2 attempts failed", "\n".join(logs.output))

  def test_logs_the_attempts_to_the_trajectory_log_dir(self):
    log_dir = self.create_tempdir().full_path
    program = self._program(trajectory_log_dir=log_dir)

    program.run(_FakeEngine(lambda *_: _Outcome(reward=1.0)))
    program.close()

    rows = [
        row
        for path in sorted(pathlib.Path(log_dir).iterdir())
        for row in json.loads(path.read_text())
    ]
    self.assertCountEqual(
        [(row["prompt_id"], row["reward"]) for row in rows],
        [("eval_0", 1.0), ("eval_1", 1.0)],
    )

  def test_run_takes_no_options(self):
    with self.assertRaisesRegex(TypeError, "takes no options"):
      self._program().run(_FakeEngine(lambda *_: _Outcome()), max_steps=3)

  def test_needs_no_trainer(self):
    self.assertIsNone(self._program().trainer_setup())

  def test_on_prompt_finished_called_once_per_completed_prompt(self):
    events: list[tuple[str, object]] = []
    finished: list[int] = []

    def _record_reward(
        prompts: Sequence[str], completions: Sequence[str], **kwargs
    ) -> list[float]:
      del completions, kwargs
      events.append(("score", tuple(prompts)))
      return [0.0] * len(prompts)

    def _on_finished(prompt_idx: int) -> None:
      finished.append(prompt_idx)
      events.append(("finish", prompt_idx))

    class _InterleavedEngine(_FakeEngine):

      def __init__(self):
        super().__init__(lambda *_: _Outcome(reward=1.0))
        self._polls = 0

      async def poll_rollouts(self) -> list[datatypes.TrajectoryItem]:
        self._polls += 1
        events.append(("poll", self._polls, list(finished)))
        if self._polls == 1:
          by_id = {(r.prompt_id, r.group_index): r for r in self._completed}
          self._completed.clear()
          for prompt_id in ("eval_1", "eval_0", "eval_2"):
            self._completed.append(by_id[(prompt_id, 1)])
          return [
              by_id[("eval_0", 0)],
              by_id[("eval_1", 0)],
              by_id[("eval_2", 0)],
          ]
        if self._polls == 2:
          return [self._completed.popleft()]
        return [self._completed.popleft(), self._completed.popleft()]

    program = eval_program.EvalProgram(
        prompt_items=_prompts(3),
        config=_config(attempts_per_prompt=2, max_in_flight_attempts=6),
        algo_config=algorithm_config.AlgorithmConfig(
            reward_mode="env", reward_num_workers=1
        ),
        reward_fns=[_record_reward],
        step=0,
        fail_on_failed_attempts=True,
        metrics_logging_options=None,
        trajectory_log_dir="",
        on_prompt_finished=_on_finished,
    )
    self.addCleanup(program.close)
    program.run(_InterleavedEngine())
    self.assertEqual(finished, [1, 0, 2])
    self.assertEqual(
        events,
        [
            ("poll", 1, []),
            ("poll", 2, []),
            ("score", ("question eval_1", "question eval_1")),
            ("finish", 1),
            ("poll", 3, [1]),
            ("score", ("question eval_0", "question eval_0")),
            ("finish", 0),
            ("score", ("question eval_2", "question eval_2")),
            ("finish", 2),
        ],
    )


if __name__ == "__main__":
  absltest.main()
