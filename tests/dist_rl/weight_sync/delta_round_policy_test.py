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

"""Tests for the FULL/DELTA weight-sync round policy."""

from collections.abc import Iterable, Sequence
import dataclasses
import types

from absl.testing import absltest
from absl.testing import parameterized
from tunix.dist_rl.weight_sync import delta_round_policy
from tunix.dist_rl.weight_sync import weight_sync

_FULL = delta_round_policy.RoundKind.FULL
_DELTA = delta_round_policy.RoundKind.DELTA
_OK = delta_round_policy.SenderStatus.OK
_OVERFLOW = delta_round_policy.SenderStatus.OVERFLOW
_NO_BASE = delta_round_policy.SenderStatus.NO_BASE
_Reason = delta_round_policy.FullReason
_Participant = delta_round_policy.Participant


def _worker(worker_id: str, incarnation: int = 1) -> _Participant:
  return _Participant(worker_id, str(incarnation))


_TRAINER: tuple[_Participant, ...] = (
    _worker("trainer-0"),
    _worker("trainer-1"),
)
_REPLICAS: tuple[_Participant, ...] = (
    _worker("replica-a"),
    _worker("replica-b"),
)


def _reports(
    statuses: Iterable[delta_round_policy.SenderStatus] = (_OK, _OK),
    senders: Sequence[_Participant] = _TRAINER,
) -> dict[_Participant, tuple[delta_round_policy.SenderStatus, ...]]:
  status_tuple = tuple(statuses)
  return {sender: status_tuple for sender in senders}


def _run_round(
    policy: delta_round_policy.DeltaRoundPolicy,
    generation: int,
    *,
    senders: Sequence[_Participant] = _TRAINER,
    replicas: Sequence[_Participant] = _REPLICAS,
    statuses: Iterable[delta_round_policy.SenderStatus] = (_OK, _OK),
    confirmed: Sequence[_Participant] | None = None,
) -> tuple[
    delta_round_policy.RoundStart,
    delta_round_policy.RoundDecision,
    int | None,
]:
  start = policy.begin_round(generation, senders, replicas)
  decision = policy.choose_round_kind(_reports(statuses, senders))
  result = policy.finish_round(replicas if confirmed is None else confirmed)
  return start, decision, result


def _policy_on_base(
    generation: int = 1, full_round_interval: int = 100
) -> delta_round_policy.DeltaRoundPolicy:
  policy = delta_round_policy.DeltaRoundPolicy(full_round_interval)
  _run_round(policy, generation, statuses=(_NO_BASE, _NO_BASE))
  return policy


class DeltaRoundPolicyTest(parameterized.TestCase):

  def test_first_round_is_full_and_becomes_confirmed_base(self):
    policy = delta_round_policy.DeltaRoundPolicy(full_round_interval=100)

    start, decision, confirmed = _run_round(
        policy, 7, statuses=(_NO_BASE, _NO_BASE)
    )

    self.assertIsNone(start.base_generation)
    self.assertEqual(start.full_reason, _Reason.NO_CONFIRMED_BASE)
    self.assertEqual(decision.kind, _FULL)
    self.assertEqual(decision.full_reason, _Reason.NO_CONFIRMED_BASE)
    self.assertEqual(confirmed, 7)
    self.assertEqual(policy.confirmed_generation, 7)

  def test_confirmed_delta_round_advances_base_and_begin_forgets_base(self):
    policy = _policy_on_base(generation=7)

    start = policy.begin_round(8, _TRAINER, _REPLICAS)
    self.assertEqual(start.base_generation, 7)
    self.assertIsNone(start.full_reason)
    self.assertIsNone(policy.confirmed_generation)

    decision = policy.choose_round_kind(_reports())
    confirmed = policy.finish_round(_REPLICAS)

    self.assertEqual(decision.kind, _DELTA)
    self.assertIsNone(decision.full_reason)
    self.assertEqual(confirmed, 8)
    self.assertEqual(policy.confirmed_generation, 8)

  def test_accepts_max_int64_generation(self):
    policy = delta_round_policy.DeltaRoundPolicy(full_round_interval=10)
    max_gen = (1 << 63) - 1

    _, decision, confirmed = _run_round(policy, max_gen)

    self.assertEqual(decision.kind, _FULL)
    self.assertEqual(confirmed, max_gen)

  @parameterized.named_parameters(
      ("delta", (_OK, _OK), _DELTA, None),
      ("overflow", (_OK, _OVERFLOW), _FULL, _Reason.SENDER_OVERFLOW),
  )
  def test_accepts_single_pass_generator_sender_statuses(
      self, statuses, expected_kind, expected_reason
  ):
    policy = _policy_on_base()
    policy.begin_round(2, _TRAINER, _REPLICAS)

    decision = policy.choose_round_kind({
        _TRAINER[0]: (s for s in statuses),
        _TRAINER[1]: (s for s in (_OK,)),
    })

    self.assertEqual(decision.kind, expected_kind)
    self.assertEqual(decision.full_reason, expected_reason)
    self.assertEqual(policy.finish_round(_REPLICAS), 2)

  def test_confirming_superset_of_replicas_promotes_round_without_recording_extra(
      self,
  ):
    policy = _policy_on_base()
    extra = (*_REPLICAS, _worker("replica-c"))

    _, decision, confirmed = _run_round(policy, 2, confirmed=extra)

    self.assertEqual(decision.kind, _DELTA)
    self.assertEqual(confirmed, 2)
    self.assertEqual(policy.confirmed_generation, 2)

    # Extra replica-c did not participate in round 2, so it is not on base 2.
    start3, decision3, _ = _run_round(policy, 3, replicas=extra)
    self.assertIsNone(start3.base_generation)
    self.assertEqual(start3.full_reason, _Reason.REPLICA_NOT_ON_BASE)
    self.assertEqual(decision3.kind, _FULL)

  def test_duplicate_identical_participants_deduplicate_cleanly(self):
    policy = delta_round_policy.DeltaRoundPolicy(full_round_interval=10)
    senders = (*_TRAINER, _TRAINER[0])
    replicas = (*_REPLICAS, _REPLICAS[1])

    policy.begin_round(1, senders, replicas)
    policy.choose_round_kind(_reports(senders=_TRAINER))
    confirmed = policy.finish_round(replicas)

    self.assertEqual(confirmed, 1)
    self.assertEqual(policy.confirmed_generation, 1)

  @parameterized.named_parameters(
      (
          "no_confirmed_base",
          100,
          False,
          _TRAINER,
          _REPLICAS,
          _Reason.NO_CONFIRMED_BASE,
      ),
      ("periodic", 1, True, _TRAINER, _REPLICAS, _Reason.PERIODIC),
      (
          "sender_changed",
          100,
          True,
          (_TRAINER[0], _worker("trainer-1", 2)),
          _REPLICAS,
          _Reason.SENDER_CHANGED,
      ),
      (
          "replica_not_on_base",
          100,
          True,
          _TRAINER,
          (*_REPLICAS, _worker("replica-c")),
          _Reason.REPLICA_NOT_ON_BASE,
      ),
  )
  def test_baseless_full_reason_survives_sender_no_base_status(
      self, interval, seed_base, senders, replicas, expected_reason
  ):
    policy = (
        _policy_on_base(full_round_interval=interval)
        if seed_base
        else delta_round_policy.DeltaRoundPolicy(full_round_interval=interval)
    )

    start, decision, _ = _run_round(
        policy,
        2,
        senders=senders,
        replicas=replicas,
        statuses=(_NO_BASE, _NO_BASE),
    )

    self.assertIsNone(start.base_generation)
    self.assertEqual(start.full_reason, expected_reason)
    self.assertEqual(decision.kind, _FULL)
    self.assertEqual(decision.full_reason, expected_reason)

  @parameterized.named_parameters(
      ("delta_round", (_OK, _OK)),
      ("full_round", (_OK, _OVERFLOW)),
  )
  def test_round_after_replica_failure_is_full(self, statuses):
    policy = _policy_on_base()

    _, _, confirmed = _run_round(
        policy, 2, statuses=statuses, confirmed=_REPLICAS[:1]
    )
    start, decision, _ = _run_round(policy, 3)

    self.assertIsNone(confirmed)
    self.assertIsNone(start.base_generation)
    self.assertEqual(decision.kind, _FULL)
    self.assertEqual(decision.full_reason, _Reason.NO_CONFIRMED_BASE)

  @parameterized.named_parameters(
      ("new_replica", (*_REPLICAS, _worker("replica-c"))),
      ("restarted_replica", (_REPLICAS[0], _worker("replica-b", 2))),
  )
  def test_unconfirmed_replica_forces_full(self, replicas):
    policy = _policy_on_base()

    start, decision, _ = _run_round(policy, 2, replicas=replicas)

    self.assertIsNone(start.base_generation)
    self.assertEqual(decision.kind, _FULL)
    self.assertEqual(decision.full_reason, _Reason.REPLICA_NOT_ON_BASE)

  def test_replica_that_sat_out_a_round_forces_full_when_it_returns(self):
    policy = _policy_on_base()

    _, without_b, _ = _run_round(policy, 2, replicas=_REPLICAS[:1])
    start, with_b, _ = _run_round(policy, 3)
    _, resumed, _ = _run_round(policy, 4)

    self.assertEqual(without_b.kind, _DELTA)
    self.assertIsNone(start.base_generation)
    self.assertEqual(with_b.kind, _FULL)
    self.assertEqual(with_b.full_reason, _Reason.REPLICA_NOT_ON_BASE)
    self.assertEqual(resumed.kind, _DELTA)

  @parameterized.named_parameters(
      ("restarted", (_TRAINER[0], _worker("trainer-1", incarnation=2))),
      ("joined", (*_TRAINER, _worker("trainer-2"))),
      ("left", _TRAINER[:1]),
  )
  def test_changed_sender_set_forces_full(self, senders):
    policy = _policy_on_base()

    start, decision, _ = _run_round(policy, 2, senders=senders)

    self.assertIsNone(start.base_generation)
    self.assertEqual(decision.kind, _FULL)
    self.assertEqual(decision.full_reason, _Reason.SENDER_CHANGED)

  @parameterized.named_parameters(
      ("overflow", (_OK, _OVERFLOW, _OK), _Reason.SENDER_OVERFLOW),
      ("no_base", (_OK, _NO_BASE, _OK), _Reason.SENDER_NO_BASE),
      ("no_base_wins", (_OVERFLOW, _NO_BASE), _Reason.SENDER_NO_BASE),
  )
  def test_bad_sender_status_makes_round_full(self, statuses, reason):
    policy = _policy_on_base()

    start, decision, _ = _run_round(policy, 2, statuses=statuses)

    self.assertEqual(start.base_generation, 1)
    self.assertEqual(decision.kind, _FULL)
    self.assertEqual(decision.full_reason, reason)

  def test_single_bad_device_on_one_sender_makes_round_full(self):
    policy = _policy_on_base()
    policy.begin_round(2, _TRAINER, _REPLICAS)

    decision = policy.choose_round_kind(
        {_TRAINER[0]: (_OK, _OK), _TRAINER[1]: (_OK, _OVERFLOW)}
    )

    self.assertEqual(decision.kind, _FULL)
    self.assertEqual(decision.full_reason, _Reason.SENDER_OVERFLOW)

  def test_failure_then_recovery_and_fail_before_choose(self):
    policy = _policy_on_base()

    self.assertEqual(_run_round(policy, 2)[1].kind, _DELTA)
    _, failed, _ = _run_round(policy, 3, confirmed=())
    self.assertEqual(failed.kind, _DELTA)
    self.assertEqual(
        [_run_round(policy, g)[1].kind for g in (4, 5)],
        [_FULL, _DELTA],
    )

    # Failure before choose_round_kind still clears base and recovers cleanly.
    policy.begin_round(6, _TRAINER, _REPLICAS)
    self.assertIsNone(policy.finish_round(()))
    self.assertEqual(
        [_run_round(policy, g)[1].kind for g in (7, 8)],
        [_FULL, _DELTA],
    )

  def test_replica_leaving_permanently_stays_delta(self):
    policy = _policy_on_base()

    kinds = [
        _run_round(policy, g, replicas=_REPLICAS[:1])[1].kind for g in (2, 3)
    ]

    self.assertEqual(kinds, [_DELTA, _DELTA])

  def test_overflow_round_becomes_next_base_and_resets_periodic_counter(self):
    policy = delta_round_policy.DeltaRoundPolicy(full_round_interval=3)
    self.assertEqual(
        [_run_round(policy, g)[1].kind for g in (1, 2)], [_FULL, _DELTA]
    )

    _, overflow, confirmed = _run_round(policy, 3, statuses=(_OK, _OVERFLOW))
    start, after_overflow, _ = _run_round(policy, 4)
    kinds_rest = [_run_round(policy, g)[1].kind for g in (5, 6)]

    self.assertEqual(overflow.kind, _FULL)
    self.assertEqual(confirmed, 3)
    self.assertEqual(start.base_generation, 3)
    self.assertEqual(
        [after_overflow.kind, *kinds_rest], [_DELTA, _DELTA, _FULL]
    )

  @parameterized.named_parameters(
      ("every_round_full", 1, [_FULL, _FULL, _FULL]),
      ("interval_two", 2, [_FULL, _DELTA, _FULL, _DELTA, _FULL]),
      (
          "interval_three",
          3,
          [_FULL, _DELTA, _DELTA, _FULL, _DELTA, _DELTA, _FULL],
      ),
  )
  def test_periodic_full_interval_cadence(self, interval, expected_kinds):
    policy = delta_round_policy.DeltaRoundPolicy(full_round_interval=interval)

    kinds = [
        _run_round(policy, g)[1].kind for g in range(1, len(expected_kinds) + 1)
    ]

    self.assertEqual(kinds, expected_kinds)

  def test_restart_of_each_side_and_mid_round_replica_restart(self):
    policy = _policy_on_base()
    new_trainer = (_worker("trainer-0", 2), _worker("trainer-1", 2))
    new_replicas = (_REPLICAS[0], _worker("replica-b", 2))

    kinds = [
        _run_round(policy, 2, senders=new_trainer)[1].kind,
        _run_round(policy, 3, senders=new_trainer)[1].kind,
        _run_round(policy, 4, senders=new_trainer, replicas=new_replicas)[
            1
        ].kind,
        _run_round(policy, 5, senders=new_trainer, replicas=new_replicas)[
            1
        ].kind,
    ]
    self.assertEqual(kinds, [_FULL, _DELTA, _FULL, _DELTA])

    # Replica restarting mid-round must not confirm the old incarnation.
    _, _, confirmed = _run_round(
        policy,
        6,
        senders=new_trainer,
        replicas=new_replicas,
        confirmed=(_REPLICAS[0], _worker("replica-b", 3)),
    )
    self.assertIsNone(confirmed)
    self.assertIsNone(policy.confirmed_generation)


class MisuseTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("empty_worker_id", "", "inc-1", "worker_id"),
      ("whitespace_worker_id", "   ", "inc-1", "worker_id"),
      ("non_str_worker_id", 1, "inc-1", "worker_id"),
      ("empty_incarnation", "trainer-0", "", "incarnation"),
      ("whitespace_incarnation", "trainer-0", "  \t ", "incarnation"),
      ("non_str_incarnation", "trainer-0", 1, "incarnation"),
      ("none_incarnation", "trainer-0", None, "incarnation"),
  )
  def test_rejects_invalid_participant(self, worker_id, incarnation, pattern):
    with self.assertRaisesRegex(ValueError, pattern):
      _Participant(worker_id, incarnation)

  @parameterized.named_parameters(
      ("zero", 0),
      ("negative", -3),
      ("bool_true", True),
      ("bool_false", False),
      ("float", 2.0),
  )
  def test_rejects_invalid_full_round_interval(self, interval):
    with self.assertRaisesRegex(ValueError, "full_round_interval"):
      delta_round_policy.DeltaRoundPolicy(full_round_interval=interval)

  @parameterized.named_parameters(
      ("zero", 0),
      ("negative", -1),
      ("bool_true", True),
      ("bool_false", False),
      ("float", 1.5),
      ("overflow_int64", 1 << 63),
      ("overflow_uint64", 1 << 64),
  )
  def test_rejects_invalid_generation(self, generation):
    policy = delta_round_policy.DeltaRoundPolicy(full_round_interval=4)
    with self.assertRaisesRegex(ValueError, "generation"):
      policy.begin_round(generation, _TRAINER, _REPLICAS)
    self.assertFalse(policy.round_open)

  @parameterized.named_parameters(
      ("equal_after_confirmed", True, 5),
      ("smaller_after_confirmed", True, 4),
      ("equal_after_failed", False, 5),
      ("smaller_after_failed", False, 4),
  )
  def test_rejects_non_increasing_generation(self, confirmed, next_generation):
    policy = delta_round_policy.DeltaRoundPolicy(full_round_interval=4)
    if confirmed:
      _run_round(policy, 5)
    else:
      policy.begin_round(5, _TRAINER, _REPLICAS)
      self.assertIsNone(policy.finish_round(()))

    with self.assertRaisesRegex(ValueError, "does not increase"):
      policy.begin_round(next_generation, _TRAINER, _REPLICAS)

    self.assertFalse(policy.round_open)
    self.assertEqual(policy.confirmed_generation, 5 if confirmed else None)

  @parameterized.named_parameters(
      ("empty_senders", (), _REPLICAS, ValueError, "at least one sender"),
      ("empty_replicas", _TRAINER, (), ValueError, "at least one replica"),
      (
          "conflicting_sender_incarnations",
          (_TRAINER[0], _worker("trainer-0", 2)),
          _REPLICAS,
          ValueError,
          "conflicting incarnations",
      ),
      (
          "conflicting_replica_incarnations",
          _TRAINER,
          (_REPLICAS[0], _worker("replica-a", 2)),
          ValueError,
          "conflicting incarnations",
      ),
      ("str_senders", "trainer-0", _REPLICAS, TypeError, "iterable"),
      ("bytes_replicas", _TRAINER, b"replica-a", TypeError, "iterable"),
      (
          "non_participant_sender",
          ["trainer-0"],
          _REPLICAS,
          TypeError,
          "Participant",
      ),
      (
          "non_participant_replica",
          _TRAINER,
          ["replica-a"],
          TypeError,
          "Participant",
      ),
  )
  def test_begin_round_rejects_invalid_participants_without_mutating_state(
      self, senders, replicas, exc_type, pattern
  ):
    policy = _policy_on_base(generation=1)

    with self.assertRaisesRegex(exc_type, pattern):
      policy.begin_round(2, senders, replicas)

    self.assertFalse(policy.round_open)
    self.assertEqual(policy.confirmed_generation, 1)
    start = policy.begin_round(2, _TRAINER, _REPLICAS)
    self.assertEqual(start.base_generation, 1)
    policy.finish_round(())

  def test_rejects_overlapping_rounds(self):
    policy = delta_round_policy.DeltaRoundPolicy(full_round_interval=4)
    policy.begin_round(1, _TRAINER, _REPLICAS)
    self.assertTrue(policy.round_open)

    with self.assertRaisesRegex(RuntimeError, "still open"):
      policy.begin_round(2, _TRAINER, _REPLICAS)

    policy.finish_round(())
    self.assertFalse(policy.round_open)

  def test_rejects_out_of_order_lifecycle_calls(self):
    policy = delta_round_policy.DeltaRoundPolicy(full_round_interval=4)
    with self.assertRaisesRegex(RuntimeError, "no round open"):
      policy.choose_round_kind(_reports())
    with self.assertRaisesRegex(RuntimeError, "no round open"):
      policy.finish_round(_REPLICAS)

    policy.begin_round(1, _TRAINER, _REPLICAS)
    with self.assertRaisesRegex(RuntimeError, "never chose a kind"):
      policy.finish_round(_REPLICAS)
    # Failed finish_round leaves the round open so cleanup still works.
    self.assertTrue(policy.round_open)

    policy.choose_round_kind(_reports())
    with self.assertRaisesRegex(RuntimeError, "already chose"):
      policy.choose_round_kind(_reports())
    self.assertIsNone(policy.finish_round(()))
    self.assertFalse(policy.round_open)

  @parameterized.named_parameters(
      ("raw_string", "replica-a", TypeError, "iterable"),
      ("empty_string", "", TypeError, "iterable"),
      ("list_of_strings", ["replica-a"], TypeError, "Participant"),
      ("unhashable_item", [[]], TypeError, "Participant"),
      ("non_iterable_int", 123, TypeError, "iterable"),
      (
          "conflicting_incarnations",
          (*_REPLICAS, _worker("replica-a", 2)),
          ValueError,
          "conflicting incarnations",
      ),
  )
  def test_finish_round_rejects_invalid_confirmed_without_mutating_state(
      self, bad_confirmed, exc_type, pattern
  ):
    policy = delta_round_policy.DeltaRoundPolicy(full_round_interval=4)
    policy.begin_round(1, _TRAINER, _REPLICAS)
    policy.choose_round_kind(_reports())

    with self.assertRaisesRegex(exc_type, pattern):
      policy.finish_round(bad_confirmed)

    self.assertTrue(policy.round_open)
    self.assertEqual(policy.finish_round(_REPLICAS), 1)
    self.assertEqual(policy.confirmed_generation, 1)

  @parameterized.named_parameters(
      (
          "empty_mapping",
          {},
          r"missing \['trainer-0@1', 'trainer-1@1'\]",
      ),
      (
          "missing_sender",
          {_TRAINER[0]: (_OK, _OK)},
          r"missing \['trainer-1@1'\]",
      ),
      (
          "unknown_sender",
          {**_reports(), _worker("trainer-9"): (_OK,)},
          r"not in the round \['trainer-9@1'\]",
      ),
      (
          "restarted_sender",
          {_TRAINER[0]: (_OK,), _worker("trainer-1", 2): (_OK,)},
          r"missing \['trainer-1@1'\], not in the round \['trainer-1@2'\]",
      ),
      (
          "conflicting_sender_incarnation_keys",
          {_TRAINER[0]: (_OK,), _worker("trainer-0", 2): (_OK,)},
          "conflicting incarnations",
      ),
      (
          "silent_sender",
          {_TRAINER[0]: (_OK,), _TRAINER[1]: ()},
          r"senders \['trainer-1@1'\] reported no device status",
      ),
  )
  def test_rejects_malformed_sender_reports_and_keeps_round_open(
      self, reports, pattern
  ):
    policy = _policy_on_base()
    policy.begin_round(2, _TRAINER, _REPLICAS)

    with self.assertRaisesRegex(ValueError, pattern):
      policy.choose_round_kind(reports)

    self.assertTrue(policy.round_open)
    self.assertIsNone(policy.finish_round(()))
    self.assertEqual(_run_round(policy, 3)[1].kind, _FULL)

  def test_rejects_empty_generator_sender_status_and_keeps_round_open(self):
    policy = _policy_on_base()
    policy.begin_round(2, _TRAINER, _REPLICAS)

    with self.assertRaisesRegex(ValueError, "no device status"):
      policy.choose_round_kind({
          _TRAINER[0]: (s for s in (_OK,)),
          _TRAINER[1]: (s for s in ()),
      })

    self.assertTrue(policy.round_open)
    self.assertIsNone(policy.finish_round(()))

  def test_rejects_missing_report_even_without_base(self):
    policy = delta_round_policy.DeltaRoundPolicy(full_round_interval=4)
    policy.begin_round(1, _TRAINER, _REPLICAS)

    with self.assertRaisesRegex(ValueError, r"missing \['trainer-1@1'\]"):
      policy.choose_round_kind({_TRAINER[0]: (_NO_BASE,)})

  @parameterized.named_parameters(
      ("not_a_mapping", [(_TRAINER[0], (_OK,))], "Mapping"),
      ("non_participant_key", {"trainer-0": (_OK,)}, "Participant"),
      (
          "string_status_iterable",
          {_TRAINER[0]: "ok", _TRAINER[1]: (_OK,)},
          "iterable of SenderStatus",
      ),
      (
          "non_iterable_status",
          {_TRAINER[0]: _OK, _TRAINER[1]: (_OK,)},
          "iterable of SenderStatus",
      ),
      (
          "non_enum_status",
          {_TRAINER[0]: ("overflow",), _TRAINER[1]: (_OK,)},
          "SenderStatus",
      ),
      (
          "unhashable_status",
          {_TRAINER[0]: ([],), _TRAINER[1]: (_OK,)},
          "SenderStatus",
      ),
  )
  def test_rejects_wrong_types_in_choose_round_kind(self, reports, pattern):
    policy = _policy_on_base()
    policy.begin_round(2, _TRAINER, _REPLICAS)

    with self.assertRaisesRegex(TypeError, pattern):
      policy.choose_round_kind(reports)

    self.assertTrue(policy.round_open)


def _weight_var(name: str, layer_idx: int) -> weight_sync.TensorMetadata:
  return weight_sync.TensorMetadata(
      name=name,
      shape=(4, 8),
      mesh_shape=(2, 2),
      layout=(1, 0),
      item_size=2,
      layer_idx=layer_idx,
  )


def _patch_var(
    weight_name: str, layer_idx: int, patch_capacity: int | None = 64
) -> weight_sync.TensorMetadata:
  return weight_sync.TensorMetadata(
      name=weight_name + weight_sync.PATCH_NAME_SUFFIX,
      shape=(2, 2, 128),
      mesh_shape=(2, 2, 1),
      layout=(2, 1, 0),
      item_size=4,
      layer_idx=layer_idx,
      patch_capacity=patch_capacity,
  )


def _work_unit(
    *variables: weight_sync.TensorMetadata,
    replica_id: str = "",
    delta_device_statuses: tuple[str, ...] = (),
) -> weight_sync.WorkUnitMetadata:
  return weight_sync.WorkUnitMetadata(
      unit=weight_sync.WorkUnitId("trainer", replica_id),
      shards=("10.0.0.1:8000",),
      control_plane_rpc_address="10.0.0.1:9000",
      mesh_shape=(2, 2),
      mesh_axes=("fsdp", "tp"),
      transport_mode="ffi",
      use_ffi=True,
      variables=variables,
      delta_device_statuses=delta_device_statuses,
  )


class SenderStatusesTest(parameterized.TestCase):

  def test_collects_statuses_across_source_units_in_order(self):
    units = (
        _work_unit(replica_id="0", delta_device_statuses=("ok", "ok")),
        _work_unit(replica_id="1", delta_device_statuses=("overflow", "ok")),
    )

    self.assertEqual(
        delta_round_policy.sender_statuses_from_metadata(units),
        (_OK, _OK, _OVERFLOW, _OK),
    )

  def test_returns_empty_when_all_units_are_silent(self):
    self.assertEqual(
        delta_round_policy.sender_statuses_from_metadata((
            _work_unit(replica_id="0"),
            _work_unit(replica_id="1"),
        )),
        (),
    )

  def test_rejects_mixed_reporting_and_silent_sibling_units(self):
    units = (
        _work_unit(replica_id="0", delta_device_statuses=("ok",)),
        _work_unit(replica_id="1", delta_device_statuses=()),
    )

    with self.assertRaisesRegex(ValueError, "inconsistent"):
      delta_round_policy.sender_statuses_from_metadata(units)

  def test_rejects_unknown_status_string(self):
    with self.assertRaises(ValueError):
      delta_round_policy.sender_statuses_from_metadata((
          _work_unit(delta_device_statuses=("bogus",)),
      ))

  def test_from_dict_roundtrip_flows_into_sender_statuses(self):
    meta = weight_sync.WorkUnitMetadata.from_dict({
        "unit": {"job_name": "trainer"},
        "delta_device_statuses": ["ok", "no_base"],
    })
    self.assertEqual(
        delta_round_policy.sender_statuses_from_metadata((meta,)),
        (_OK, _NO_BASE),
    )
    self.assertEqual(
        weight_sync.WorkUnitMetadata.from_dict(dataclasses.asdict(meta)), meta
    )
    self.assertEqual(
        weight_sync.WorkUnitMetadata.from_dict(
            {"unit": {"job_name": "trainer"}, "delta_device_statuses": None}
        ).delta_device_statuses,
        (),
    )

  @parameterized.named_parameters(
      ("empty_str", ""),
      ("non_empty_str", "ok"),
      ("empty_bytes", b""),
      ("empty_bytearray", bytearray(b"")),
      ("int", 1),
  )
  def test_from_dict_rejects_invalid_delta_device_statuses(self, bad_value):
    with self.assertRaisesRegex(TypeError, "delta_device_statuses"):
      weight_sync.WorkUnitMetadata.from_dict(
          {"unit": {"job_name": "trainer"}, "delta_device_statuses": bad_value}
      )


class ForRoundTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.unit = _work_unit(
        _weight_var("moe/wi", 0),
        _weight_var("embedding", 1),
        _weight_var("moe/wo", 2),
        _patch_var("moe/wi", 3, patch_capacity=64),
        _patch_var("moe/wo", 4, patch_capacity=128),
        delta_device_statuses=("ok",),
    )

  @parameterized.named_parameters(
      ("full", _FULL, [(0, "moe/wi"), (1, "embedding"), (2, "moe/wo")]),
      (
          "delta",
          _DELTA,
          [
              (1, "embedding"),
              (3, "moe/wi#delta_patch"),
              (4, "moe/wo#delta_patch"),
          ],
      ),
  )
  def test_filters_round_preserving_indices_and_metadata_fields(
      self, kind, expected
  ):
    filtered = delta_round_policy.for_round(self.unit, kind)

    self.assertEqual(
        [(v.layer_idx, v.name) for v in filtered.variables], expected
    )
    self.assertEqual(
        dataclasses.replace(filtered, variables=self.unit.variables), self.unit
    )

  def test_handles_unsorted_variables_without_dropping_fields(self):
    unsorted = dataclasses.replace(
        self.unit,
        variables=(
            self.unit.variables[4],
            self.unit.variables[1],
            self.unit.variables[0],
            self.unit.variables[3],
            self.unit.variables[2],
        ),
    )

    filtered = delta_round_policy.for_round(unsorted, _DELTA)

    self.assertEqual(
        [(v.layer_idx, v.name) for v in filtered.variables],
        [
            (4, "moe/wo#delta_patch"),
            (1, "embedding"),
            (3, "moe/wi#delta_patch"),
        ],
    )
    self.assertEqual(filtered.shards, self.unit.shards)
    self.assertEqual(filtered.delta_device_statuses, ("ok",))

  @parameterized.named_parameters(("full", _FULL), ("delta", _DELTA))
  def test_unit_without_patches_is_unchanged(self, kind):
    unit = _work_unit(_weight_var("a", 0), _weight_var("b", 1))

    self.assertEqual(delta_round_policy.for_round(unit, kind), unit)

  @parameterized.named_parameters(("string", "full"), ("none", None))
  def test_rejects_non_round_kind(self, bad_kind):
    with self.assertRaisesRegex(TypeError, "RoundKind"):
      delta_round_policy.for_round(self.unit, bad_kind)  # type: ignore[arg-type]

  @parameterized.named_parameters(
      (
          "duplicate_name_full",
          (_weight_var("a", 0), _weight_var("a", 1)),
          _FULL,
          "duplicate variable name",
      ),
      (
          "duplicate_name_delta",
          (_weight_var("a", 0), _weight_var("a", 1)),
          _DELTA,
          "duplicate variable name",
      ),
      (
          "non_contiguous_idx_full",
          (_weight_var("a", 0), _weight_var("b", 2)),
          _FULL,
          "contiguous",
      ),
      (
          "duplicate_idx_delta",
          (_weight_var("a", 0), _weight_var("b", 0)),
          _DELTA,
          "contiguous",
      ),
      (
          "orphan_patch_full",
          (_weight_var("a", 0), _patch_var("missing", 1)),
          _FULL,
          "has no weight variable",
      ),
      (
          "orphan_patch_delta",
          (_weight_var("a", 0), _patch_var("missing", 1)),
          _DELTA,
          "has no weight variable",
      ),
      (
          "bare_suffix_patch",
          (_weight_var("a", 0), _patch_var("", 1)),
          _DELTA,
          "has no weight variable",
      ),
      (
          "patch_of_patch",
          (
              _weight_var("a", 0),
              _patch_var("a", 1),
              _patch_var("a" + weight_sync.PATCH_NAME_SUFFIX, 2),
          ),
          _DELTA,
          "patches another patch",
      ),
  )
  def test_rejects_malformed_superset_variables(self, variables, kind, pattern):
    unit = _work_unit(*variables)

    with self.assertRaisesRegex(ValueError, pattern):
      delta_round_policy.for_round(unit, kind)


class DeltaMetadataContractTest(parameterized.TestCase):

  def test_patch_capacity_defaults_roundtrips_and_stays_hashable(self):
    weight = _weight_var("moe/wi", 0)
    patch = _patch_var("moe/wi", 1, patch_capacity=64)
    self.assertIsNone(weight.patch_capacity)
    self.assertEqual(patch.patch_capacity, 64)
    self.assertIsInstance(hash(weight), int)
    self.assertIsInstance(hash(patch), int)

    unit = _work_unit(weight, patch)
    restored = weight_sync.WorkUnitMetadata.from_dict(dataclasses.asdict(unit))
    self.assertEqual(restored, unit)
    self.assertIsInstance(hash(restored), int)

    # Legacy/destination dict without `patch_capacity` defaults to None.
    legacy = weight_sync.WorkUnitMetadata.from_dict({
        "unit": {"job_name": "rollout"},
        "variables": [{
            "name": "moe/wi#delta_patch",
            "shape": [2, 2, 128],
            "mesh_shape": [2, 2, 1],
            "layout": [2, 1, 0],
            "item_size": 4,
            "layer_idx": 1,
        }],
    })
    self.assertIsNone(legacy.variables[0].patch_capacity)

    # Attribute-based variable entries preserve `patch_capacity` and default it
    # to None when omitted.
    ns_meta = weight_sync.WorkUnitMetadata.from_dict({
        "unit": {"job_name": "rollout"},
        "variables": [
            types.SimpleNamespace(
                name="moe/wi",
                shape=(4, 8),
                mesh_shape=(2, 2),
                layout=(1, 0),
                item_size=2,
            ),
            types.SimpleNamespace(
                name="moe/wi#delta_patch",
                shape=(2, 2, 128),
                mesh_shape=(2, 2, 1),
                layout=(2, 1, 0),
                item_size=4,
                layer_idx=1,
                patch_capacity=64,
            ),
        ],
    })
    self.assertIsNone(ns_meta.variables[0].patch_capacity)
    self.assertEqual(ns_meta.variables[1].patch_capacity, 64)

  def test_rejects_patch_capacity_on_non_patch_variable(self):
    with self.assertRaisesRegex(ValueError, "patch_capacity"):
      weight_sync.TensorMetadata(
          name="moe/wi",
          shape=(4, 8),
          mesh_shape=(2, 2),
          layout=(1, 0),
          item_size=2,
          patch_capacity=64,
      )

  @parameterized.named_parameters(
      ("zero", 0),
      ("negative", -5),
      ("bool_true", True),
      ("bool_false", False),
      ("float", 4.0),
      ("string", "64"),
  )
  def test_rejects_invalid_patch_capacity(self, bad_capacity):
    with self.assertRaisesRegex(ValueError, "patch_capacity"):
      _patch_var("moe/wi", 1, patch_capacity=bad_capacity)


if __name__ == "__main__":
  absltest.main()
