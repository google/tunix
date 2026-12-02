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

"""Unit tests for the per-step goodput token ledger."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.orchestrator import goodput


def _ledger(**counts):
  fields = {
      "generated_tokens": 0,
      "effective_tokens": 0,
      "zero_advantage_tokens": 0,
      "loss_masked_tokens": 0,
      "invalid_tokens": 0,
      "filtered_tokens": 0,
      "accounting_error_tokens": 0,
      "covered_rollouts": 0,
      "total_rollouts": 0,
      "effective_rollouts": 0,
  }
  fields.update(counts)
  return goodput.TokenLedger(**fields)


def _item(group_index=0, *, turn_lengths=(3, 2), is_valid=None):
  traj = {"status": datatypes.TrajectoryStatus.SUCCEEDED}
  if turn_lengths is not None:
    traj["assistant_turn_lengths"] = list(turn_lengths)
  return datatypes.TrajectoryItem(
      prompt_id="p0", group_index=group_index, traj=traj, is_valid=is_valid
  )


def _payload(completion_mask, advantages):
  completion_mask = np.asarray(completion_mask, dtype=np.float32)
  return datatypes.RLTrainerPayload(
      prompt_ids=np.array([1, 2], dtype=np.int32),
      prompt_mask=np.ones(2, dtype=np.float32),
      completion_ids=np.arange(completion_mask.size, dtype=np.int32),
      completion_mask=completion_mask,
      advantages=np.asarray(advantages, dtype=np.float32),
  )


def _rollout_tokens(sampled, loss, effective, *, is_valid=True, traj_id="traj"):
  return goodput.RolloutTokens(
      traj_id=traj_id,
      sampled_tokens=sampled,
      loss_tokens=loss,
      effective_tokens=effective,
      is_valid=is_valid,
  )


class RolloutTokensTest(parameterized.TestCase):
  """Covers `RolloutTokens.of`, which reads one consumed rollout."""

  def test_per_token_advantages_count_effective_loss_tokens(self):
    tokens = goodput.RolloutTokens.of(
        _item(1),
        _payload([1, 1, 0, 1], advantages=[0.5, 0.0, 0.7, -0.2]),
    )
    self.assertEqual(
        tokens,
        goodput.RolloutTokens(
            traj_id="traj_p0_g1",
            sampled_tokens=5,
            loss_tokens=3,
            effective_tokens=2,
            is_valid=True,
        ),
    )

  @parameterized.named_parameters(
      ("scalar", 0.5, 3),
      ("one_element", [0.5], 3),
      ("negative", [-0.5], 3),
      ("zero", 0.0, 0),
      ("at_threshold", [goodput.ZERO_ADVANTAGE_ATOL], 0),
      ("above_threshold", [2 * goodput.ZERO_ADVANTAGE_ATOL], 3),
  )
  def test_rollout_advantage_applies_to_every_loss_token(
      self, advantages, expected_effective
  ):
    tokens = goodput.RolloutTokens.of(
        _item(), _payload([1, 1, 0, 1], advantages=advantages)
    )
    self.assertEqual(tokens.loss_tokens, 3)
    self.assertEqual(tokens.effective_tokens, expected_effective)

  def test_missing_turn_lengths_leave_sampled_tokens_unknown(self):
    tokens = goodput.RolloutTokens.of(
        _item(turn_lengths=None), _payload([1, 1], advantages=[1.0, 1.0])
    )
    self.assertIsNone(tokens.sampled_tokens)
    self.assertEqual(tokens.loss_tokens, 2)

  def test_reads_is_valid(self):
    tokens = goodput.RolloutTokens.of(
        _item(is_valid=False), _payload([0, 0], advantages=[0.0, 0.0])
    )
    self.assertFalse(tokens.is_valid)

  def test_advantages_not_aligned_with_the_mask_raise(self):
    with self.assertRaisesRegex(ValueError, "traj_p0_g0: advantages"):
      goodput.RolloutTokens.of(
          _item(), _payload([1, 1, 1], advantages=[1.0, 1.0])
      )


class TokenLedgerTest(absltest.TestCase):
  """Covers `token_ledger`, which places a step's tokens into their fates."""

  def assertCloses(self, ledger):
    self.assertEqual(
        sum(ledger.fate_tokens().values()),
        ledger.generated_tokens + ledger.accounting_error_tokens,
    )

  def test_fate_tokens_lists_every_fate_once(self):
    ledger = _ledger(
        generated_tokens=15,
        effective_tokens=5,
        zero_advantage_tokens=4,
        loss_masked_tokens=3,
        invalid_tokens=2,
        filtered_tokens=1,
    )
    self.assertEqual(
        ledger.fate_tokens(),
        {
            "effective": 5,
            "zero_advantage": 4,
            "loss_masked": 3,
            "invalid": 2,
            "filtered": 1,
        },
    )
    fate_fields = {
        f.name.removesuffix("_tokens")
        for f in dataclasses.fields(ledger)
        if f.name.endswith("_tokens")
        and f.name not in ("generated_tokens", "accounting_error_tokens")
    }
    self.assertEqual(set(ledger.fate_tokens()), fate_fields)

  def test_valid_rollout_splits_into_three_fates(self):
    ledger = goodput.token_ledger(
        [_rollout_tokens(sampled=10, loss=7, effective=4)], filtered_groups=[]
    )
    self.assertEqual(
        ledger,
        _ledger(
            generated_tokens=10,
            effective_tokens=4,
            zero_advantage_tokens=3,
            loss_masked_tokens=3,
            covered_rollouts=1,
            total_rollouts=1,
            effective_rollouts=1,
        ),
    )
    self.assertEqual(ledger.sample_goodput, 0.4)
    self.assertEqual(ledger.ledger_coverage, 1.0)

  def test_all_equal_reward_group_lands_in_zero_advantage(self):
    group = [
        goodput.RolloutTokens.of(
            _item(0, turn_lengths=[4]),
            _payload([1, 1, 1, 0], advantages=np.zeros(4)),
        ),
        goodput.RolloutTokens.of(
            _item(1, turn_lengths=[2, 2]),
            _payload([1, 1, 1, 1], advantages=np.zeros(4)),
        ),
    ]
    ledger = goodput.token_ledger(group, filtered_groups=[])
    self.assertEqual(ledger.zero_advantage_tokens, 7)
    self.assertEqual(ledger.loss_masked_tokens, 1)
    self.assertEqual(ledger.effective_tokens, 0)
    self.assertEqual(ledger.effective_rollouts, 0)
    self.assertEqual(ledger.sample_goodput, 0.0)
    self.assertCloses(ledger)

  def test_invalid_rollout_puts_every_sampled_token_in_invalid(self):
    ledger = goodput.token_ledger(
        [_rollout_tokens(sampled=9, loss=0, effective=0, is_valid=False)],
        filtered_groups=[],
    )
    self.assertEqual(
        ledger,
        _ledger(
            generated_tokens=9,
            invalid_tokens=9,
            covered_rollouts=1,
            total_rollouts=1,
        ),
    )

  def test_filtered_groups_put_every_sampled_token_in_filtered(self):
    ledger = goodput.token_ledger(
        [],
        filtered_groups=[
            [_item(0, turn_lengths=[3, 2]), _item(1, turn_lengths=[4])],
            [_item(0, turn_lengths=[1])],
        ],
    )
    self.assertEqual(
        ledger,
        _ledger(
            generated_tokens=10,
            filtered_tokens=10,
            covered_rollouts=3,
            total_rollouts=3,
        ),
    )

  def test_rollouts_without_turn_lengths_are_excluded_and_counted(self):
    ledger = goodput.token_ledger(
        [
            _rollout_tokens(sampled=None, loss=5, effective=5),
            _rollout_tokens(sampled=6, loss=4, effective=4),
        ],
        filtered_groups=[[_item(turn_lengths=None)]],
    )
    self.assertEqual(
        ledger,
        _ledger(
            generated_tokens=6,
            effective_tokens=4,
            loss_masked_tokens=2,
            covered_rollouts=1,
            total_rollouts=3,
            effective_rollouts=1,
        ),
    )
    self.assertAlmostEqual(ledger.ledger_coverage, 1 / 3)

  def test_loss_tokens_beyond_sampled_tokens_are_accounting_error(self):
    with self.assertLogs(level="WARNING") as logs:
      ledger = goodput.token_ledger(
          [
              _rollout_tokens(
                  sampled=4, loss=6, effective=5, traj_id="traj_p0_g3"
              )
          ],
          filtered_groups=[],
      )
    self.assertEqual(
        ledger,
        _ledger(
            generated_tokens=4,
            effective_tokens=5,
            zero_advantage_tokens=1,
            accounting_error_tokens=2,
            covered_rollouts=1,
            total_rollouts=1,
            effective_rollouts=1,
        ),
    )
    self.assertCloses(ledger)
    self.assertIn("traj_p0_g3", logs.output[0])

  def test_closes_on_mixed_inputs(self):
    ledger = goodput.token_ledger(
        [
            _rollout_tokens(sampled=10, loss=8, effective=8),
            _rollout_tokens(sampled=7, loss=7, effective=0),
            _rollout_tokens(sampled=5, loss=0, effective=0, is_valid=False),
            _rollout_tokens(sampled=3, loss=4, effective=2),
            _rollout_tokens(sampled=None, loss=9, effective=9),
        ],
        filtered_groups=[[_item(turn_lengths=[6]), _item(turn_lengths=None)]],
    )
    self.assertEqual(
        ledger,
        _ledger(
            generated_tokens=31,
            effective_tokens=10,
            zero_advantage_tokens=9,
            loss_masked_tokens=2,
            invalid_tokens=5,
            filtered_tokens=6,
            accounting_error_tokens=1,
            covered_rollouts=5,
            total_rollouts=7,
            effective_rollouts=2,
        ),
    )
    self.assertCloses(ledger)

  def test_no_rollouts_leave_the_ratios_undefined(self):
    ledger = goodput.token_ledger([], filtered_groups=[])
    self.assertEqual(ledger, _ledger())
    self.assertIsNone(ledger.sample_goodput)
    self.assertIsNone(ledger.ledger_coverage)
    self.assertEqual(tuple(ledger.fate_tokens()), goodput.TOKEN_FATES)

  def test_dapo_dynamic_sampling_moves_uniform_groups_from_zero_advantage_to_filtered(
      self,
  ):
    def _uniform_group(pid):
      items = [
          datatypes.TrajectoryItem(
              prompt_id=pid,
              group_index=g,
              traj={
                  "status": datatypes.TrajectoryStatus.SUCCEEDED,
                  "assistant_turn_lengths": [2, 2],
              },
          )
          for g in range(2)
      ]
      consumed = [
          goodput.RolloutTokens.of(
              item, _payload([1, 1, 1, 0], advantages=np.zeros(4))
          )
          for item in items
      ]
      return items, consumed

    def _mixed_group(pid):
      items = [
          datatypes.TrajectoryItem(
              prompt_id=pid,
              group_index=g,
              traj={
                  "status": datatypes.TrajectoryStatus.SUCCEEDED,
                  "assistant_turn_lengths": [2, 2],
              },
          )
          for g in range(2)
      ]
      consumed = [
          goodput.RolloutTokens.of(
              items[0], _payload([1, 1, 1, 0], advantages=np.ones(4))
          ),
          goodput.RolloutTokens.of(
              items[1], _payload([1, 1, 1, 0], advantages=-np.ones(4))
          ),
      ]
      return items, consumed

    _, u0_consumed = _uniform_group("p_u0")
    u1_items, _ = _uniform_group("p_u1")
    u2_items, _ = _uniform_group("p_u2")
    _, m0_consumed = _mixed_group("p_m0")
    _, m1_consumed = _mixed_group("p_m1")

    off_ledger = goodput.token_ledger(
        u0_consumed + m0_consumed, filtered_groups=[]
    )
    on_ledger = goodput.token_ledger(
        m0_consumed + m1_consumed, filtered_groups=[u1_items, u2_items]
    )

    self.assertCloses(off_ledger)
    self.assertCloses(on_ledger)
    self.assertEqual(off_ledger.zero_advantage_tokens, 6)
    self.assertEqual(on_ledger.zero_advantage_tokens, 0)
    self.assertEqual(off_ledger.effective_tokens, 6)
    self.assertEqual(on_ledger.effective_tokens, 12)
    self.assertEqual(off_ledger.filtered_tokens, 0)
    self.assertEqual(on_ledger.filtered_tokens, 16)
    self.assertAlmostEqual(off_ledger.sample_goodput, 0.375)
    self.assertAlmostEqual(on_ledger.sample_goodput, 0.375)

  def test_ledger_conservation_at_deepswe_scale(self):
    mask = np.ones(4096, dtype=np.float32)
    mask[-128:] = 0.0
    adv_pos = np.full(4096, 0.5, dtype=np.float32)
    adv_zero = np.zeros(4096, dtype=np.float32)
    items_and_payloads = [
        (
            _item(i % 16, turn_lengths=(2048, 2048)),
            _payload(mask, advantages=adv_pos if i % 4 else adv_zero),
        )
        for i in range(512)
    ]
    filtered = [[_item(0, turn_lengths=(2048, 2048)) for _ in range(16)]]
    consumed = [
        goodput.RolloutTokens.of(item, payload)
        for item, payload in items_and_payloads
    ]
    ledger = goodput.token_ledger(consumed, filtered_groups=filtered)
    step_gp = goodput.StepGoodput(
        ledger=ledger,
        step_time_sec=1300.0,
    )
    metrics = goodput.goodput_metrics(step_gp)
    line = goodput.goodput_log_line(step_gp, step=4)

    self.assertCloses(ledger)
    self.assertEqual(ledger.generated_tokens, 528 * 4096)
    self.assertIn("goodput/sample_goodput", metrics)
    self.assertTrue(line.startswith("[goodput] step=4 "))


class GoodputMetricsTest(absltest.TestCase):
  """Covers `goodput_metrics`, the per-step `goodput/*` metrics."""

  def test_reports_every_count_and_defined_ratio(self):
    metrics = goodput.goodput_metrics(
        goodput.StepGoodput(
            ledger=_ledger(
                generated_tokens=100,
                effective_tokens=40,
                zero_advantage_tokens=30,
                loss_masked_tokens=10,
                invalid_tokens=15,
                filtered_tokens=5,
                covered_rollouts=8,
                total_rollouts=10,
                effective_rollouts=3,
            ),
            step_time_sec=4.0,
        )
    )
    self.assertEqual(
        metrics,
        {
            "goodput/generated_tokens": 100.0,
            "goodput/effective_tokens": 40.0,
            "goodput/zero_advantage_tokens": 30.0,
            "goodput/loss_masked_tokens": 10.0,
            "goodput/invalid_tokens": 15.0,
            "goodput/filtered_tokens": 5.0,
            "goodput/accounting_error_tokens": 0.0,
            "goodput/ledger_coverage": 0.8,
            "goodput/sample_goodput": 0.4,
            "goodput/effective_rollouts": 3.0,
            "goodput/effective_tokens_per_sec": 10.0,
        },
    )

  def test_omits_undefined_ratios(self):
    metrics = goodput.goodput_metrics(
        goodput.StepGoodput(
            ledger=_ledger(),
            step_time_sec=0.0,
        )
    )
    self.assertNotIn("goodput/sample_goodput", metrics)
    self.assertNotIn("goodput/ledger_coverage", metrics)
    self.assertNotIn("goodput/effective_tokens_per_sec", metrics)
    self.assertEqual(metrics["goodput/generated_tokens"], 0.0)


class GoodputLogLineTest(absltest.TestCase):
  """Covers `goodput_log_line`, the per-step `[goodput]` log line."""

  def test_formats_every_field_in_order(self):
    line = goodput.goodput_log_line(
        goodput.StepGoodput(
            ledger=_ledger(
                generated_tokens=100,
                effective_tokens=40,
                zero_advantage_tokens=30,
                loss_masked_tokens=10,
                invalid_tokens=15,
                filtered_tokens=6,
                accounting_error_tokens=1,
                covered_rollouts=8,
                total_rollouts=10,
                effective_rollouts=3,
            ),
            step_time_sec=3.0,
        ),
        step=7,
    )
    self.assertEqual(
        line,
        "[goodput] step=7 generated_tokens=100 effective_tokens=40"
        " zero_advantage_tokens=30 loss_masked_tokens=10 invalid_tokens=15"
        " filtered_tokens=6 accounting_error_tokens=1 covered_rollouts=8"
        " total_rollouts=10 effective_rollouts=3 sample_goodput=0.4000"
        " effective_tokens_per_sec=13.3",
    )

  def test_undefined_ratios_print_na(self):
    line = goodput.goodput_log_line(
        goodput.StepGoodput(
            ledger=_ledger(total_rollouts=2),
            step_time_sec=0.0,
        ),
        step=0,
    )
    self.assertEqual(
        line,
        "[goodput] step=0 generated_tokens=0 effective_tokens=0"
        " zero_advantage_tokens=0 loss_masked_tokens=0 invalid_tokens=0"
        " filtered_tokens=0 accounting_error_tokens=0 covered_rollouts=0"
        " total_rollouts=2 effective_rollouts=0 sample_goodput=n/a"
        " effective_tokens_per_sec=n/a",
    )


if __name__ == "__main__":
  absltest.main()
