"""Tests for `rl_learner`."""

import contextlib
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import numpy as np
import optax
from tunix.common import test_utils
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl import rl_learner
from tunix.rl.algo import algorithm_config as algo_config_lib
from tunix.rl.infra.queue import data_queue as queue_lib
from tunix.tests import multiprocess_test_utils

import multiprocessing


class DummyModel(nnx.Module):
  pass


class DummyConfig(algo_config_lib.AlgorithmConfig):
  pass


class DummyLearner(rl_learner.RLLearner[DummyConfig]):

  def _generate_and_compute_advantage(self, training_input, mode):
    pass

  def _compute_trajectory_ids(self, example, steps):
    return [f'{steps}_{i}' for i in range(len(example['prompts']))]

  def _num_iterations(self):
    return 1

  def _num_generations(self):
    return 1


@contextlib.contextmanager
def _processes(process_count, process_index=0, statuses=None):
  """Fakes JAX processes and the per-host learner's fetch-status gather.

  Args:
    process_count: The number of processes.
    process_index: This process's index.
    statuses: Maps this process's fetch status to the status of every process.
      By default every process is in the same state as this one.

  Yields:
    The mocked `_allgather_fetch_status`.
  """

  def gather(status):
    if statuses is None:
      return np.full((process_count,), status, np.int32)
    return np.asarray(statuses(status), np.int32)

  with mock.patch.object(
      rl_learner.jax, 'process_count', return_value=process_count
  ), mock.patch.object(
      rl_learner.jax, 'process_index', return_value=process_index
  ), mock.patch.object(
      rl_learner, '_allgather_fetch_status', side_effect=gather
  ) as gather_mock:
    yield gather_mock


def _mesh(fsdp, process_count=2):
  """A mock actor mesh of `fsdp` devices spread evenly over the processes."""
  mesh = mock.MagicMock()
  mesh.shape = {'fsdp': fsdp}
  mesh.axis_names = ('fsdp',)
  mesh.devices = _devices(
      [i * process_count // fsdp for i in range(fsdp)], (fsdp,)
  )
  return mesh


def _devices(process_indices, shape):
  """Fake mesh devices: an object array of devices of the given processes."""
  devices = np.empty(len(process_indices), dtype=object)
  for i, process_index in enumerate(process_indices):
    devices[i] = types.SimpleNamespace(id=i, process_index=process_index)
  return devices.reshape(shape)


def _mock_engine(
    actor_mesh, rollout_mesh, host_local_rollout=False, **training_config
):
  config = rl_engine_lib.RLTrainingConfig(**(
      dict(
          actor_optimizer=optax.sgd(1e-3),
          eval_every_n_steps=1,
          max_steps=1,
      )
      | training_config
  ))
  engine = mock.MagicMock()
  engine.actor_trainer.model = DummyModel()
  engine.rollout.model.return_value = DummyModel()
  engine.cluster_config.training_config = config
  engine.cluster_config.role_to_mesh = {
      rl_engine_lib.Role.ACTOR: actor_mesh,
      rl_engine_lib.Role.ROLLOUT: rollout_mesh,
  }
  # Separate mesh objects stand for actor and rollout on different devices.
  engine.is_colocated.return_value = actor_mesh is rollout_mesh
  engine.is_host_local_rollout = host_local_rollout
  engine.actor_trainer.train_steps = 0
  engine.actor_trainer.iter_steps = 0
  return engine


def _learner(engine, **algo_config):
  return DummyLearner(
      rl_engine=engine,
      algo_config=DummyConfig(**algo_config),
      reward_fns=lambda prompts, completions, **kwargs: [1.0] * len(prompts),
  )


def _buffered_trajectory_ids(engine):
  return [
      call.args[0]['trajectory_ids'][0]
      for call in engine.buffer_metrics.call_args_list
      if 'trajectory_ids' in call.args[0]
  ]


class PerHostLearnerTest(parameterized.TestCase):
  """The per-host learner (`RLEngine.is_host_local_rollout`), mock engine."""

  def test_separate_meshes_load_data_synchronously(self):
    engine = _mock_engine(_mesh(2), _mesh(2))
    with _processes(2):
      learner = _learner(engine)
    # Not colocated: asynchronous rollout is on without the per-host learner.
    self.assertTrue(learner.can_enable_async_rollout)

    def fake_submit(fn, **kwargs):
      del fn
      kwargs['data_queue'].put(None)  # An empty mini-batch.
      return mock.MagicMock()

    engine.actor_trainer.train_steps = 1  # Stop after one global step.
    engine.is_host_local_rollout = True
    with _processes(2), mock.patch.object(
        learner.executor, 'submit', side_effect=fake_submit
    ) as submit:
      with self.assertLogs(level='WARNING') as logs:
        learner.train([{'prompts': [''] * 8}])
    self.assertFalse(learner.can_enable_async_rollout)
    self.assertIn('asynchronous rollout is turned off', '\n'.join(logs.output))
    submit.assert_called_once()
    self.assertIs(submit.call_args.kwargs['async_loading'], False)

  @parameterized.named_parameters(
      # (full_batch_size, mini_batch_size) of every process.
      ('stock', False, (8, 4)),
      ('host_local_rollout', True, (4, 2)),
  )
  def test_host_local_rollout_turns_on_the_per_host_learner(
      self, host_local_rollout, batch_sizes
  ):
    mesh = _mesh(2)
    engine = _mock_engine(
        mesh, mesh, host_local_rollout=host_local_rollout, mini_batch_size=4
    )
    with _processes(2) as gather:
      learner = _learner(engine)
      engine.actor_trainer.train_steps = 1  # Stop after one global step.
      with mock.patch.object(learner, '_run_global_step') as run_global_step:
        learner.train([{'prompts': [''] * 8}])
    self.assertEqual(run_global_step.call_args.args[:2], batch_sizes)
    self.assertEqual(learner._per_host_learner, host_local_rollout)
    self.assertEqual(gather.called, host_local_rollout)
    reduce_calls = engine.reduce_metrics_across_processes.call_args_list
    self.assertEqual(
        reduce_calls,
        [mock.call(), mock.call(include_current=True)]
        if host_local_rollout
        else [],
    )

  def test_shard_batch_by_process_slices_tensor_like_columns(self):
    values = np.arange(4, dtype=np.float32)
    batch = {
        'prompts': ['a', 'b', 'c', 'd'],
        'array': values,
        'tensor': test_utils.CustomTensor(values.reshape(4, 1)),
        'scalar': test_utils.CustomTensor(np.array(0.5, dtype=np.float32)),
        'tag': 'shared',
    }
    local = rl_learner.shard_batch_by_process(batch, 1, 2)
    self.assertEqual(local['prompts'], ['b', 'd'])
    np.testing.assert_array_equal(local['array'], [1.0, 3.0])
    np.testing.assert_array_equal(local['tensor'], [[1.0], [3.0]])
    self.assertIs(local['scalar'], batch['scalar'])  # Not batch-aligned.
    self.assertEqual(local['tag'], 'shared')
    # Explicit rows, e.g. a length-balanced shard.
    local = rl_learner.shard_batch_by_process(batch, 0, 2, indices=[0, 3])
    self.assertEqual(local['prompts'], ['a', 'd'])
    np.testing.assert_array_equal(local['tensor'], [[0.0], [3.0]])

  @parameterized.named_parameters(
      ('none', {}, []),
      ('reference_logps', {'beta': 0.04}, ['reference logprobs (beta=0.04)']),
      # GRPO's trainer logprob pass is GRPOLearner's, not the base learner's.
      ('grpo_flags', {'use_rollout_logps': False, 'sampler_is': 'token'}, []),
  )
  def test_trainer_side_logps_passes(self, config, want):
    mesh = _mesh(2)
    learner = _learner(_mock_engine(mesh, mesh), **config)
    self.assertEqual(learner._trainer_side_logps_passes(), want)

  def test_eval_batches_must_divide_the_data_axis(self):
    # Eval batches reach the trainer's eval step with
    # leading_dim_factor=jax.process_count(): global rows (local * 2) must
    # divide fsdp=4.
    mesh = _mesh(4)
    with _processes(2):
      learner = _learner(_mock_engine(mesh, mesh, host_local_rollout=True))
      # 4 prompts: 2 rows per process -> 4 global rows (divides fsdp=4).
      local = learner._shard_eval_batch_for_process(
          {'prompts': ['a', 'b', 'c', 'd']}
      )
      self.assertEqual(list(local['prompts']), ['a', 'c'])
      # A last eval batch of 2 prompts: 1 row per process -> 2 global rows.
      with self.assertRaisesRegex(ValueError, 'eval batch has 1 rows'):
        learner._shard_eval_batch_for_process({'prompts': ['e', 'f']})

  def test_logps_chunks_are_judged_by_their_global_rows(self):
    # Both trainer steps and RLEngine logps chunks pass
    # leading_dim_factor=2: 2 local rows x 2 processes divide fsdp=4.
    mesh = _mesh(4)
    with _processes(2):
      learner = _learner(_mock_engine(mesh, mesh))
      learner._check_per_host_rows(2, 'train micro-batch')
      learner._check_per_host_rows(
          2, 'reference/trainer logps chunk', leading_dim_factor=2
      )
      with self.assertRaisesRegex(
          ValueError,
          r'logps chunk has 1 rows; shard_input judges 2 \(local rows x 2'
          r' processes\)',
      ):
        learner._check_per_host_rows(
            1, 'reference/trainer logps chunk', leading_dim_factor=2
        )
      with self.assertRaisesRegex(
          ValueError,
          r'train micro-batch has 1 rows; shard_input judges 2'
          r' \(local rows x 2 processes\)',
      ):
        learner._check_per_host_rows(1, 'train micro-batch')

  def test_compound_data_axis_is_judged_by_its_size(self):
    mesh = mock.MagicMock()
    mesh.shape = {'dp': 2, 'fsdp': 2, 'tp': 2}
    engine = _mock_engine(mesh, mesh, data_sharding_axis=(('dp', 'fsdp'),))
    with _processes(2):
      learner = _learner(engine)
      # The rows are sharded over ('dp', 'fsdp'): 4 shards.
      self.assertEqual(learner._data_axis_size(), 4)
      learner._check_per_host_rows(2, 'train micro-batch')
      with self.assertRaisesRegex(ValueError, 'not divisible by the data axis'):
        learner._check_per_host_rows(1, 'train micro-batch')

  def test_train_checks_eval_batches_and_unbatched_train_tails(self):
    mesh = _mesh(4)
    engine = _mock_engine(mesh, mesh, host_local_rollout=True)
    with _processes(2):
      learner = _learner(engine)
      engine.actor_trainer.train_steps = 1  # Stop after one global step.
      with mock.patch.object(learner, '_run_global_step') as run_global_step:
        learner.train(
            [{'prompts': [''] * 8}, {'prompts': [''] * 2}],
            [{'prompts': [''] * 4}, {'prompts': [''] * 2}],
        )
      train_iterator, eval_ds = run_global_step.call_args.args[4:6]
      # The configured train micro-batch (8 prompts, 4 per process -> 8 global)
      # is fine; the smaller last batch (2 prompts, 1 per process -> 2 global)
      # does not divide fsdp=4.
      self.assertLen(next(train_iterator)['prompts'], 4)
      with self.assertRaisesRegex(ValueError, 'train batch has 1 rows'):
        next(train_iterator)
      eval_batches = iter(eval_ds)
      self.assertLen(next(eval_batches)['prompts'], 2)
      with self.assertRaisesRegex(ValueError, 'eval batch has 1 rows'):
        next(eval_batches)

  @parameterized.named_parameters(
      ('compound_with_tp', (('dp', 'fsdp'), 'tp')),
      ('fsdp_and_tp', ('fsdp', 'tp')),
  )
  def test_multi_entry_data_sharding_axis_is_rejected_at_startup(
      self, data_sharding_axis
  ):
    mesh = mock.MagicMock()
    mesh.shape = {'dp': 2, 'fsdp': 2, 'tp': 2}
    mesh.axis_names = ('dp', 'fsdp', 'tp')
    mesh.devices = _devices([0] * 4 + [1] * 4, (2, 2, 2))
    engine = _mock_engine(
        mesh,
        mesh,
        host_local_rollout=True,
        data_sharding_axis=data_sharding_axis,
    )
    with _processes(2):
      learner = _learner(engine)
      with self.assertRaisesRegex(ValueError, r'has 2 entries'):
        learner.train([{'prompts': [''] * 8}])

  @parameterized.named_parameters(
      ('divides', 4, None),
      # 1 local prompt per chunk: 1 row x 2 processes does not divide fsdp=4.
      ('does_not_divide', 2, 'reference/trainer logps chunk has 1 rows'),
  )
  def test_reference_logps_need_no_extra_switch(
      self, compute_logps_micro_batch_size, error
  ):
    # With beta != 0 the reference logprobs run on the trainer side; RLEngine
    # scores every process's own rows under host-local rollout by itself.
    mesh = _mesh(4)
    engine = _mock_engine(
        mesh,
        mesh,
        host_local_rollout=True,
        mini_batch_size=16,
        train_micro_batch_size=8,
        compute_logps_micro_batch_size=compute_logps_micro_batch_size,
    )
    with _processes(2):
      learner = _learner(engine, beta=0.04)
      engine.actor_trainer.train_steps = 1  # Stop after one global step.
      with mock.patch.object(learner, '_run_global_step'):
        if error:
          with self.assertRaisesRegex(ValueError, error):
            learner.train([{'prompts': [''] * 16}])
        else:
          learner.train([{'prompts': [''] * 16}])
          self.assertEqual(learner._compute_logps_micro_batch_size, 2)

  @parameterized.named_parameters(
      ('stock', False, ['0_0', '0_1']),
      # Every process numbers its rows from 0; the process index tells them
      # apart.
      ('per_host', True, ['p1-0_0', 'p1-0_1']),
  )
  def test_trajectory_ids(self, per_host_learner, want):
    mesh = _mesh(2)
    engine = _mock_engine(mesh, mesh)
    learner = _learner(engine)
    learner._per_host_learner = per_host_learner
    with _processes(2, process_index=1):
      learner._prepare_data(
          iterator=iter([{'prompts': np.array(['a', 'b'])}]),
          proceed_num_steps=1,
          sample_repeat=1,
          batch_repeat=1,
          service_target_batch_size=2,
          data_queue=queue_lib.SimpleDataQueue(maxsize=0),
      )
    self.assertEqual(_buffered_trajectory_ids(engine), want)

  @parameterized.named_parameters(
      # Every process has 3 batches: 3 global steps, as before.
      ('equal', 3, 3),
      # Another process has 2 batches: every process stops after 2 steps.
      ('unequal', 2, 2),
  )
  def test_train_stops_when_any_process_runs_out(self, peer_batches, steps):
    mesh = _mesh(2)
    engine = _mock_engine(mesh, mesh, host_local_rollout=True, max_steps=100)
    fetches = []

    def statuses(status):
      # Fetch 1 is train's look at the first batch, fetch k + 1 is batch k.
      fetches.append(status)
      if len(fetches) <= peer_batches + 1:
        return [status, rl_learner._FETCHED]
      return [status, rl_learner._EXHAUSTED]

    with _processes(2, statuses=statuses):
      _learner(engine).train([{'prompts': [''] * 4}] * 3)
    self.assertEqual(engine.update_actor.call_count, steps)
    self.assertEqual(
        engine.reduce_metrics_across_processes.call_args_list,
        [mock.call()] * steps + [mock.call(include_current=True)],
    )
    engine.close.assert_called_once()


class SharedDataCoordinatesTest(parameterized.TestCase):
  """`_shared_data_coordinates`: processes must own disjoint data rows."""

  @parameterized.named_parameters(
      # 2 hosts x 8 devices, fsdp spans the hosts: disjoint.
      dict(
          testcase_name='fsdp_spans_hosts',
          processes=[0] * 8 + [1] * 8,
          shape=(2, 8),
          axis_names=('fsdp', 'tp'),
          data_axes=('fsdp',),
          want={},
      ),
      # 2 hosts, fsdp=1, tp=16: both hosts hold the single row block.
      dict(
          testcase_name='fsdp1_tp_spans_hosts',
          processes=[0] * 8 + [1] * 8,
          shape=(1, 16),
          axis_names=('fsdp', 'tp'),
          data_axes=('fsdp',),
          want={(0,): [0, 1]},
      ),
      # 4 hosts x 8 devices, fsdp=2, tp=16: two hosts per row block.
      dict(
          testcase_name='fsdp2_tp16_on_4_hosts',
          processes=[0] * 8 + [1] * 8 + [2] * 8 + [3] * 8,
          shape=(2, 16),
          axis_names=('fsdp', 'tp'),
          data_axes=('fsdp',),
          want={(0,): [0, 1], (1,): [2, 3]},
      ),
      # A compound data axis: (dp, fsdp) coordinates, one dp row per host.
      dict(
          testcase_name='compound_axes',
          processes=[0] * 4 + [1] * 4,
          shape=(2, 2, 2),
          axis_names=('dp', 'fsdp', 'tp'),
          data_axes=('dp', 'fsdp'),
          want={},
      ),
  )
  def test_shared_coordinates(
      self, processes, shape, axis_names, data_axes, want
  ):
    self.assertEqual(
        rl_learner._shared_data_coordinates(
            _devices(processes, shape), axis_names, data_axes
        ),
        want,
    )

  def test_per_host_learner_fails_fast_on_shared_rows(self):
    # 2 processes, fsdp=1: the single row block is held by both processes.
    mesh = mock.MagicMock()
    mesh.shape = {'fsdp': 1, 'tp': 2}
    mesh.axis_names = ('fsdp', 'tp')
    mesh.devices = _devices([0, 1], (1, 2))
    engine = _mock_engine(mesh, _mesh(2), host_local_rollout=True)
    with _processes(2):
      learner = _learner(engine)
      with self.assertRaisesRegex(
          ValueError,
          r'processes \[0, 1\] hold the same coordinate \(0,\) of the data'
          r" sharding axes \('fsdp',\) of the actor mesh",
      ):
        learner.train([{'prompts': [''] * 8}])

  def test_rollout_mesh_is_not_checked(self):
    # The host-local rollout mesh is per process by design: its single fsdp
    # coordinate held by both processes is fine.
    rollout = mock.MagicMock()
    rollout.shape = {'fsdp': 1, 'tp': 2}
    rollout.axis_names = ('fsdp', 'tp')
    rollout.devices = _devices([0, 1], (1, 2))
    engine = _mock_engine(_mesh(2), rollout, host_local_rollout=True)
    with _processes(2):
      _learner(engine)._check_disjoint_data_coordinates()


class NextOnEveryProcessTest(absltest.TestCase):
  """`_next_on_every_process` with a fake fetch-status gather."""

  def test_item_is_used_when_every_process_has_one(self):
    with _processes(2) as gather:
      self.assertEqual(
          rl_learner._next_on_every_process(iter([1, 2]), 'train'), 1
      )
    gather.assert_called_once_with(rl_learner._FETCHED)

  def test_every_process_stops_when_another_one_runs_out(self):
    iterator = iter([1, 2])
    with _processes(2, statuses=lambda s: [s, rl_learner._EXHAUSTED]):
      with self.assertLogs(level='WARNING') as logs:
        with self.assertRaises(StopIteration):
          rl_learner._next_on_every_process(iterator, 'train')
    self.assertIn('process(es) [1] ran out of train data', logs.output[0])
    # This process's item was fetched, but no process uses it.
    self.assertEqual(next(iterator), 2)

  def test_running_out_here_stops_every_process(self):
    with _processes(2, statuses=lambda s: [s, rl_learner._FETCHED]) as gather:
      with self.assertRaises(StopIteration):
        rl_learner._next_on_every_process(iter([]), 'train')
    gather.assert_called_once_with(rl_learner._EXHAUSTED)

  def test_a_failed_fetch_stops_every_process(self):
    def failing():
      raise OSError('cannot read the data')
      yield  # pylint: disable=unreachable

    # This process failed: it raises its own error.
    with _processes(2, statuses=lambda s: [s, rl_learner._FETCHED]):
      with self.assertRaisesRegex(OSError, 'cannot read the data'):
        rl_learner._next_on_every_process(failing(), 'eval')
    # Another process failed.
    with _processes(2, statuses=lambda s: [s, rl_learner._FAILED]):
      with self.assertRaisesRegex(
          RuntimeError, r'loading eval data failed on process\(es\) \[1\]'
      ):
        rl_learner._next_on_every_process(iter([1]), 'eval')

  def test_synced_iterator_stays_exhausted_without_more_collectives(self):
    with _processes(2) as gather:
      iterator = rl_learner._ProcessSyncedIterator(iter([1]), 'train')
      self.assertEqual(list(iterator), [1])
      self.assertEqual(gather.call_count, 2)  # Item 1, then exhausted.
      with self.assertRaises(StopIteration):
        next(iterator)
      self.assertEqual(gather.call_count, 2)


# Tags of the stand-in multi-process programs of the 2-process job.
_TRAIN_TAG, _REDUCE_TAG, _FINAL_TAG = 1, 2, 3


def _train_with_real_collectives(num_batches):
  """`train` under host-local rollout on this process, real collectives.

  The engine is a mock whose train step and metrics reduction are real
  all-gathers of a tag, so a collective that the processes reach from
  different points of the training loop shows up as a mixed gather (or a
  hang).

  Args:
    num_batches: This process's number of global batches.

  Returns:
    The train steps, the values of every gather and the trajectory ids.
  """
  # pylint: disable=g-import-not-at-top
  import jax
  from jax.experimental import multihost_utils
  # pylint: enable=g-import-not-at-top

  gathered = []

  def collective(tag):
    with jax.transfer_guard('allow'):
      values = multihost_utils.process_allgather(np.asarray([tag], np.int32))
    gathered.append(np.asarray(values).reshape(-1).tolist())

  mesh = jax.sharding.Mesh(np.array(jax.devices()), ('fsdp',))
  engine = _mock_engine(mesh, mesh, host_local_rollout=True, max_steps=100)
  engine.update_actor.side_effect = lambda *a, **k: collective(_TRAIN_TAG)
  engine.reduce_metrics_across_processes.side_effect = (
      lambda include_current=False: collective(
          _FINAL_TAG if include_current else _REDUCE_TAG
      )
  )
  _learner(engine).train([{'prompts': ['a', 'b', 'c', 'd']}] * num_batches)
  return {
      'steps': engine.update_actor.call_count,
      'gathered': gathered,
      'trajectory_ids': _buffered_trajectory_ids(engine),
  }


def _run_sync_child(
    process_id: int, scenarios: dict[str, list[int]]
) -> dict[str, Any]:
  """One process of the 2-process job of `PerHostDataExhaustionTest`."""
  return {
      name: _train_with_real_collectives(batches[process_id])
      for name, batches in scenarios.items()
  }


def _align_prompt_tokens_worker(process_id: int) -> list[list[int]]:
  """One process of `test_align_prompt_tokens_multiprocess`."""
  width = 4 if process_id == 0 else 8
  tokens = np.full((2, width), process_id + 1, dtype=np.int32)
  out = rl_engine_lib.base_rollout.RolloutOutput(
      text=['a', 'b'],
      logits=None,
      tokens=[np.array([1]), np.array([2])],
      left_padded_prompt_tokens=tokens,
      logprobs=None,
  )
  engine = object.__new__(rl_engine_lib.RLEngine)
  engine.cluster_config = types.SimpleNamespace(
      offload_to_cpu=False,
      rollout_engine='vanilla',
      rollout_config=rl_engine_lib.base_rollout.RolloutConfig(
          max_tokens_to_generate=4
      ),
      host_local_rollout=rl_engine_lib.HostLocalRolloutConfig(),
  )
  engine._rollout = types.SimpleNamespace(
      generate=lambda prompts, cfg: out,
      model=lambda: None,
      pad_id=lambda: 0,
  )
  engine._perf = rl_engine_lib.perf_trace.NoopTracer()
  engine._perf_v2 = rl_engine_lib.perf_tracer_v2.NoopTracer()
  engine.profiler = None
  engine.maybe_restore_rollout_for_generation = lambda: None
  engine._maybe_load_model_from_cpu = lambda model, role: None
  engine._maybe_offload_model_to_cpu = lambda model, role: None
  engine._get_mesh_and_logical_axis_rules_cm = lambda _: (
      contextlib.nullcontext((types.SimpleNamespace(devices=[]), None))
  )
  aligned = engine.generate(['p1', 'p2'])
  return aligned.left_padded_prompt_tokens.tolist()


@absltest.skipIf(
    not multiprocess_test_utils.forkserver_available(),
    'the 2-process job requires the forkserver start method',
)
class PerHostDataExhaustionTest(absltest.TestCase):
  """Running out of data on 2 CPU processes (gloo collectives)."""

  def test_processes_stop_together(self):
    results = multiprocess_test_utils.run_jax_processes(
        _run_sync_child,
        num_processes=2,
        num_cpu_devices=1,
        kwargs={'scenarios': {'equal': [3, 3], 'unequal': [3, 2]}},
    )
    for scenario, steps in (('equal', 3), ('unequal', 2)):
      # Every collective is reached by both processes at the same point:
      # one train step and one metrics reduction per global step, then the
      # final reduction.
      want = [[_TRAIN_TAG] * 2, [_REDUCE_TAG] * 2] * steps + [[_FINAL_TAG] * 2]
      runs = [result[scenario] for result in results]
      for process, run in enumerate(runs):
        self.assertEqual(run['steps'], steps, f'{scenario} p{process}')
        self.assertEqual(run['gathered'], want, f'{scenario} p{process}')
        self.assertTrue(
            all(t.startswith(f'p{process}-') for t in run['trajectory_ids'])
        )
      # Both processes number their rows alike: only the namespace keeps
      # their trajectory ids apart.
      ids = [run['trajectory_ids'] for run in runs]
      self.assertEqual(
          [t.split('-', 1)[1] for t in ids[0]],
          [t.split('-', 1)[1] for t in ids[1]],
      )
      self.assertTrue(set(ids[0]).isdisjoint(ids[1]))

  def test_align_prompt_tokens_multiprocess(self):
    results = multiprocess_test_utils.run_jax_processes(
        _align_prompt_tokens_worker, num_processes=2, num_cpu_devices=1
    )
    self.assertEqual(results[0], [[0, 0, 0, 0, 1, 1, 1, 1]] * 2)
    self.assertEqual(results[1], [[2, 2, 2, 2, 2, 2, 2, 2]] * 2)


class RLLearnerTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('1', None, None, None, None, [32, 32], False),
      ('2', 8, None, None, None, [8, 8], False),
      ('3', 8, 2, None, None, [2, 2], False),
      ('4', 8, 4, 4, 4, [4, 4], False),
      ('5', 8, 4, 3, 4, [], True),
      ('6', 8, 4, 4, 3, [], True),
  )
  def test_micro_batching(
      self,
      mini_batch_size,
      train_micro_batch_size,
      rollout_micro_batch_size,
      compute_logps_micro_batch_size,
      expected_values,
      expect_failure,
  ):
    config = rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optax.sgd(1e-3),
        mini_batch_size=mini_batch_size,
        train_micro_batch_size=train_micro_batch_size,
        rollout_micro_batch_size=rollout_micro_batch_size,
        compute_logps_micro_batch_size=compute_logps_micro_batch_size,
        eval_every_n_steps=1,
        max_steps=1,
    )

    actor_model = DummyModel()
    rollout_model = DummyModel()
    mock_engine = mock.MagicMock()
    mock_engine.is_host_local_rollout = False
    mock_engine.actor_trainer.model = actor_model
    mock_engine.rollout.model.return_value = rollout_model
    mock_engine.cluster_config.training_config = config
    mock_engine.actor_trainer.train_steps = 0
    mock_engine.actor_trainer.iter_steps = 0

    learner = DummyLearner(
        rl_engine=mock_engine,
        algo_config=DummyConfig(),
        reward_fns=lambda prompts, completions, **kwargs: [1.0] * len(prompts),
    )

    full_batch_size = 32
    train_ds = [{'prompts': [''] * full_batch_size}]

    if expect_failure:
      with self.assertRaises(ValueError):
        learner.train(train_ds)
    else:
      learner.train(train_ds)
      (
          expected_rollout_micro,
          expected_compute_logps_micro,
      ) = expected_values

      self.assertEqual(
          learner._rollout_micro_batch_size, expected_rollout_micro
      )
      self.assertEqual(
          learner._compute_logps_micro_batch_size, expected_compute_logps_micro
      )

  def test_sequence_packing_ignores_train_micro_batch_size(self):
    config = rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optax.sgd(1e-3),
        mini_batch_size=8,
        train_micro_batch_size=3,
        rollout_micro_batch_size=None,
        compute_logps_micro_batch_size=None,
        max_seq_tokens_per_device=128,
        eval_every_n_steps=1,
        max_steps=1,
    )

    actor_model = DummyModel()
    rollout_model = DummyModel()
    mock_engine = mock.MagicMock()
    mock_engine.is_host_local_rollout = False
    mock_engine.actor_trainer.model = actor_model
    mock_engine.rollout.model.return_value = rollout_model
    mock_engine.cluster_config.training_config = config
    mock_engine.cluster_config.rollout_config.max_prompt_length = 32
    mock_engine.cluster_config.rollout_config.max_tokens_to_generate = 32
    mock_engine.actor_trainer.train_steps = 0
    mock_engine.actor_trainer.iter_steps = 0

    learner = DummyLearner(
        rl_engine=mock_engine,
        algo_config=DummyConfig(),
        reward_fns=lambda prompts, completions, **kwargs: [1.0] * len(prompts),
    )
    self.assertTrue(learner._packing_enabled)

    full_batch_size = 32
    train_ds = [{'prompts': [''] * full_batch_size}]
    with mock.patch.object(learner, '_run_global_step') as mock_global_step:
      mock_engine.actor_trainer.train_steps = 1
      learner.train(train_ds)

    self.assertEqual(learner._rollout_micro_batch_size, 8)
    self.assertEqual(learner._compute_logps_micro_batch_size, 8)
    mock_global_step.assert_called_once()
    # Arg 3 of _run_global_step is iterator_steps_per_mini_batch (8 // 8 == 1)
    self.assertEqual(mock_global_step.call_args.args[3], 1)

  def test_train_closes_engine_on_exception(self):
    config = rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optax.sgd(1e-3),
        eval_every_n_steps=1,
        max_steps=10,
    )
    mock_engine = mock.MagicMock()
    mock_engine.is_host_local_rollout = False
    mock_engine.actor_trainer.model = DummyModel()
    mock_engine.rollout.model.return_value = DummyModel()
    mock_engine.cluster_config.training_config = config
    mock_engine.actor_trainer.train_steps = 0
    mock_engine.actor_trainer.iter_steps = 0

    learner = DummyLearner(
        rl_engine=mock_engine,
        algo_config=DummyConfig(),
        reward_fns=lambda prompts, completions, **kwargs: [1.0] * len(prompts),
    )

    full_batch_size = 8
    train_ds = [{'prompts': [''] * full_batch_size}]

    with mock.patch.object(
        learner, '_run_global_step', side_effect=RuntimeError('Loop crash')
    ):
      with self.assertRaises(RuntimeError):
        learner.train(train_ds)

    mock_engine.close.assert_called_once()

  @parameterized.named_parameters(
      ('colocated', True, 'colocated'),
      ('disaggregated', False, 'disaggregated'),
  )
  def test_global_step_emits_xprof_rl_step_annotation(
      self, colocated, rl_placement
  ):
    actor_mesh = _mesh(2)
    mock_engine = _mock_engine(
        actor_mesh, actor_mesh if colocated else _mesh(2)
    )
    mock_engine.actor_trainer.restored_global_step.return_value = 5
    learner = _learner(mock_engine)
    train_ds = [{'prompts': [''] * 8}]

    with mock.patch.object(
        rl_learner.jax.profiler, 'TraceAnnotation'
    ) as mock_trace_annotation, mock.patch.object(
        learner, '_run_global_step'
    ) as mock_global_step:

      def run_global_step(*args):
        del args
        mock_trace_annotation.return_value.__enter__.assert_called_once()

      mock_global_step.side_effect = run_global_step
      mock_engine.actor_trainer.train_steps = 1
      learner.train(train_ds)

    mock_global_step.assert_called_once()
    mock_trace_annotation.assert_called_once_with(
        'rl_step', rl_step=5, rl_placement=rl_placement
    )

  @parameterized.parameters(([],), (None,))
  def test_empty_or_none_reward_fns_fails_fast_for_sequence_level(
      self, empty_fns
  ):
    config = rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optax.sgd(1e-3),
        eval_every_n_steps=1,
        max_steps=1,
    )
    mock_engine = mock.MagicMock()
    mock_engine.actor_trainer.model = DummyModel()
    mock_engine.rollout.model.return_value = DummyModel()
    mock_engine.cluster_config.training_config = config

    with self.assertRaisesRegex(ValueError, 'reward_fns cannot be empty'):
      DummyLearner(
          rl_engine=mock_engine,
          algo_config=DummyConfig(),
          reward_fns=empty_fns,
      )

  def test_env_reward_mode_with_reward_fns_none_builds_manager(self):
    config = rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optax.sgd(1e-3),
        eval_every_n_steps=1,
        max_steps=1,
    )
    mock_engine = mock.MagicMock()
    mock_engine.actor_trainer.model = DummyModel()
    mock_engine.rollout.model.return_value = DummyModel()
    mock_engine.cluster_config.training_config = config

    learner = DummyLearner(
        rl_engine=mock_engine,
        algo_config=DummyConfig(reward_mode='env'),
        reward_fns=None,
    )
    self.assertIsNotNone(learner.reward_manager)
    rewards = learner._compute_rewards(
        prompts=['p'],
        completions=['c'],
        mode=rl_engine_lib.Mode.TRAIN,
        trajectory_rewards=[3.5],
    )
    self.assertEqual(list(rewards), [3.5])

  def test_use_reward_model_skips_reward_manager_and_fails_on_compute(self):
    config = rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optax.sgd(1e-3),
        eval_every_n_steps=1,
        max_steps=1,
    )
    mock_engine = mock.MagicMock()
    mock_engine.actor_trainer.model = DummyModel()
    mock_engine.rollout.model.return_value = DummyModel()
    mock_engine.cluster_config.training_config = config
    mock_engine.inference_worker._models = {'reward': DummyModel()}

    learner = DummyLearner(
        rl_engine=mock_engine,
        algo_config=DummyConfig(algo_variant='ppo'),
        reward_fns=None,
    )
    self.assertIsNone(learner.reward_manager)
    with self.assertRaisesRegex(
        ValueError, 'reward_manager is not initialized'
    ):
      learner._compute_rewards(
          prompts=['p'],
          completions=['c'],
          mode=rl_engine_lib.Mode.TRAIN,
      )

  def test_create_micro_batch_iterator_flattens_tensor_like(self):
    learner = DummyLearner.__new__(DummyLearner)
    values = np.arange(4, dtype=np.float32)
    batch = {
        'prompts': ['a', 'b', 'c', 'd'],
        'vector': test_utils.CustomTensor(values),
        'column': test_utils.CustomTensor(values.reshape(4, 1)),
    }
    micro_batches = list(
        learner._create_micro_batch_iterator(iter([batch]), 2)
    )
    self.assertLen(micro_batches, 2)
    self.assertEqual(list(micro_batches[1]['prompts']), ['c', 'd'])
    for key in ('vector', 'column'):
      flattened = np.concatenate([mb[key] for mb in micro_batches])
      np.testing.assert_array_equal(flattened, [0.0, 1.0, 2.0, 3.0])
      self.assertEqual(micro_batches[0][key].shape, (2,))
      self.assertEqual(micro_batches[0][key].dtype, np.float32)

    scalar_batches = [
        {
            'prompts': 'p0',
            'weight': test_utils.CustomTensor(np.array(0.5, dtype=np.float32)),
            'step': test_utils.CustomTensor(np.array(3, dtype=np.int32)),
        },
        {
            'prompts': 'p1',
            'weight': test_utils.CustomTensor(np.array(1.5, dtype=np.float32)),
            'step': test_utils.CustomTensor(np.array(4, dtype=np.int32)),
        },
    ]
    scalar_out = list(
        learner._create_micro_batch_iterator(iter(scalar_batches), 2)
    )
    self.assertLen(scalar_out, 1)
    np.testing.assert_array_equal(scalar_out[0]['weight'], [0.5, 1.5])
    self.assertEqual(scalar_out[0]['weight'].dtype, np.float32)
    np.testing.assert_array_equal(scalar_out[0]['step'], [3, 4])
    self.assertEqual(scalar_out[0]['step'].dtype, np.int32)

  def test_rejects_train_trajectory_micro_batch_size(self):
    config = rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optax.sgd(1e-3),
        mini_batch_size=4,
        num_generations=2,
        train_trajectory_micro_batch_size=4,
        eval_every_n_steps=1,
        max_steps=1,
    )
    mock_engine = mock.MagicMock()
    mock_engine.cluster_config.training_config = config
    with self.assertRaisesRegex(
        ValueError,
        '`train_trajectory_micro_batch_size` is only supported by'
        ' `AgenticRLLearner`',
    ):
      DummyLearner(
          rl_engine=mock_engine,
          algo_config=DummyConfig(),
          reward_fns=lambda prompts, completions, **kwargs: [1.0]
          * len(prompts),
      )

  def test_rejects_mismatched_num_generations(self):
    config = rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optax.sgd(1e-3),
        num_generations=4,
        eval_every_n_steps=1,
        max_steps=1,
    )
    mock_engine = mock.MagicMock()
    mock_engine.cluster_config.training_config = config
    with self.assertRaisesRegex(
        ValueError,
        r'RLTrainingConfig num_generations \(4\) must match the algorithm'
        r' config \(1\)',
    ):
      DummyLearner(
          rl_engine=mock_engine,
          algo_config=DummyConfig(),
          reward_fns=lambda prompts, completions, **kwargs: [1.0]
          * len(prompts),
      )

if __name__ == '__main__':
  absltest.main()
