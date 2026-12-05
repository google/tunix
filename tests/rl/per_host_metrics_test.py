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

"""Host-local rollout (`ClusterConfig.host_local_rollout`) on 2 CPU processes.

Under host-local rollout every process rolls out and scores its own prompt
shard, and only process 0 exports metrics. These tests check that the
exported rewards, completion lengths and metric fn values are the ones of the
union of all processes' examples, including uneven completion lengths and a
process without valid items, and that training itself is unchanged. They also
check that the trainer-side reference logprobs (beta > 0) score every
process's own rows, with separate actor and rollout meshes, and that the
multi-controller weight publish to host-local devices is bit-exact.

The 2-process jobs need the whole host-local stack: `tunix.utils.mesh`
(`create_host_local_mesh`), `tunix.perf.metrics`
(`reduce_metrics_across_processes`), `tunix.sft.sharding_utils`
(`shard_input(..., leading_dim_factor=...)`), the per-host `RLLearner` and the
multi-controller path of `tunix.utils.reshard`.
"""

# pylint: disable=protected-access

import contextlib
import inspect
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
from unittest import mock

from absl.testing import absltest
import numpy as np
from tunix.perf import metrics as perf_metrics
from tunix.rl import common
from tunix.rl import per_host_routing
from tunix.rl import per_host_routing_calibration
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl import rl_learner
from tunix.sft import metrics_logger
from tunix.sft import utils as sft_utils

# Tells a test process that it is one process of a 2-process job.
_CHILD_ENV = "TUNIX_PER_HOST_METRICS_TEST_CHILD"
_NUM_PROCESSES = 2
_NUM_GENERATIONS = 2
_TRAIN_STEPS = 2
_REF_LOGPS_ATOL = 1e-4
# Wall-clock budget of one 2-process job, shared by both processes.
_JOB_TIMEOUT_S = 600

# The global batch is strided over the processes ([process::2]), so process 0
# gets the short completions with high rewards and process 1 the long ones.
_PROMPTS = ["hello world", "My name", "input string", "hello there"]
_BASE_LENGTH = {
    "hello world": 1,
    "My name": 6,
    "input string": 3,
    "hello there": 8,
}
_HIGH_REWARD = ("hello world", "input string")
_LONG = 5  # Completions longer than this are "valid"; process 0 has none.
# Recorded decode tokens per prompt for the calibrated job: its plan pairs
# "hello world" with "My name", neither the stride nor the length-balanced
# shard.
_DECODE_HISTORY = {
    "hello world": 1000.0,
    "My name": 100.0,
    "input string": 900.0,
    "hello there": 200.0,
}
_ROUTING_SEED = 1


def _calibration() -> dict[str, object]:
  """A G=2 calibration of `_PROMPTS` with decode-dominated cost."""
  return {
      "G": _NUM_GENERATIONS,
      "x_range": [5, 15],
      "dbins": [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
      "dhat_bin": [100.0] * 8,
      "rhat_bin": [0.0] * 8,
      "dhat_ood": 100.0,
      "rhat_ood": 0.0,
      "ood_margin": 0.1,
      "ood_batch_frac_max": 0.25,
      "nohist_frac_max": 0.5,
      "kappa": 0.5,
      "history": {
          per_host_routing.prompt_key(prompt): [8, decode, 0.0]
          for prompt, decode in _DECODE_HISTORY.items()
      },
      "tokens_per_char": 1.0,
      "d_reliable": True,
      "kappa_prefill": 1.0,
      "scale": {"p": 20.0, "d": 1000.0, "r": 0.2, "t": 1020.0},
      "weight": {"p": 0.02, "d": 1.0, "r": 0.0, "t": 0.1},
  }


class _Opaque:
  """A metric value that is not a number, so no process can send it."""

  def __init__(self, value: float):
    self.value = value


class _GlobalMetrics(dict):
  """Stands in for `perf_metrics.GlobalMetrics` in the unit tests."""


def _engine(host_local: bool):
  """An RLEngine with only the metric buffering state."""
  engine = rl_engine_lib.RLEngine.__new__(rl_engine_lib.RLEngine)
  engine.cluster_config = types.SimpleNamespace(
      host_local_rollout=(
          rl_engine_lib.HostLocalRolloutConfig() if host_local else None
      )
  )
  engine._rl_metrics_logger = metrics_logger.MetricsLogger(None)
  engine._buffered_train_metrics = []
  engine._buffered_eval_metrics = []
  engine._external_metrics_logger = None
  engine.global_steps = 0
  return engine


@contextlib.contextmanager
def _two_processes(remote=None, dropped=()):
  """Fakes `perf_metrics.reduce_metrics_across_processes` for 2 processes.

  This process is process 0; `remote` holds what process 1 passes. A name
  gets the values of both processes in process order, with the reducer of the
  first process that has it, unless it is in `dropped`.

  Args:
    remote: The flattened `{name: (values, reducer)}` of process 1.
    dropped: Names to drop on every process.

  Yields:
    The mapping passed by this process at each call.
  """
  calls = []

  def reduce_metrics_across_processes(metrics):
    calls.append(dict(metrics))
    out = _GlobalMetrics()
    for name in dict.fromkeys([*metrics, *(remote or {})]):
      if name in dropped:
        continue
      entries = [m[name] for m in (metrics, remote or {}) if name in m]
      out[name] = ([v for values, _ in entries for v in values], entries[0][1])
    return out

  with mock.patch.object(
      rl_engine_lib.RLEngine,
      "is_host_local_rollout",
      new_callable=mock.PropertyMock,
      return_value=True,
  ), mock.patch.object(
      perf_metrics, "GlobalMetrics", _GlobalMetrics, create=True
  ), mock.patch.object(
      perf_metrics,
      "reduce_metrics_across_processes",
      reduce_metrics_across_processes,
      create=True,
  ):
    yield calls


def _flush(engine, buffers):
  """Logs the oldest buffer of `buffers` like a step flush, synchronously."""
  engine._log_metrics(buffers.pop(0))


def _history(engine, prefix, name, mode="train"):
  return [
      float(np.asarray(v))
      for v in engine._rl_metrics_logger.get_metric_history(prefix, name, mode)
  ]


class RLEngineCrossProcessMetricsTest(absltest.TestCase):
  """RLEngine's buffer bookkeeping around the cross-process reduction."""

  def test_without_host_local_rollout_logging_is_unchanged(self):
    engine = _engine(host_local=False)
    engine.buffer_metrics({
        "rewards/mean": (np.array([1.0, 3.0]), np.mean),
        "rewards/max": (np.array([1.0, 3.0]), np.max),
        "prompts": (["a", "b"], None),
    })
    with self.assertLogs(level="INFO") as logs:
      _flush(engine, engine._buffered_train_metrics)
    self.assertEqual(_history(engine, "rewards", "mean"), [2.0])
    self.assertEqual(_history(engine, "rewards", "max"), [3.0])
    self.assertIn(
        "Rollout string metric prompts: [['a' 'b']]", "\n".join(logs.output)
    )

  def test_without_host_local_rollout_reduce_is_a_noop(self):
    engine = _engine(host_local=False)
    engine.buffer_metrics({"rewards/mean": (np.array([1.0, 3.0]), np.mean)})
    engine.global_steps = 1
    with mock.patch.object(
        perf_metrics, "reduce_metrics_across_processes", create=True
    ) as reduce_metrics_across_processes:
      engine.reduce_metrics_across_processes()
      engine.reduce_metrics_across_processes(include_current=True)
    reduce_metrics_across_processes.assert_not_called()

  def test_completed_buffers_are_reduced_in_one_collective_per_call(self):
    engine = _engine(host_local=True)
    remote = {
        "train/0/0/rewards/mean": ([np.array([0.0, 0.0])], np.mean),
        "train/0/0/only_remote": ([np.array([7.0])], np.max),
        "eval/0/0/rewards/mean": ([np.array([4.0])], np.mean),
    }
    engine.buffer_metrics({
        "rewards/mean": (np.array([1.0, 1.0]), np.mean),
        "prompts": (["a", "b"], None),
    })
    engine.buffer_metrics(
        {"rewards/mean": (np.array([2.0]), np.mean)},
        mode=rl_engine_lib.Mode.EVAL,
    )
    with _two_processes(remote) as calls:
      # Every call is one collective (all processes must take part), but only
      # buffers of completed steps that were not reduced yet are sent.
      engine.reduce_metrics_across_processes()  # Step 0 is not completed.
      engine.global_steps = 1
      engine.reduce_metrics_across_processes()
      engine.reduce_metrics_across_processes()  # Already reduced.
      self.assertEqual(
          [sorted(c) for c in calls],
          [
              [],
              [
                  "eval/0/0/rewards/mean",
                  "train/0/0/rewards/mean",
              ],  # No prompts.
              [],
          ],
      )
      for buffers in (
          engine._buffered_train_metrics,
          engine._buffered_eval_metrics,
      ):
        self.assertIsInstance(buffers[0].metrics, _GlobalMetrics)
      # Host-local metrics are kept as buffered.
      self.assertEqual(
          engine._buffered_train_metrics[0].metrics["prompts"],
          ([["a", "b"]], None),
      )
      with self.assertLogs(level="INFO") as logs:
        _flush(engine, engine._buffered_train_metrics)
        _flush(engine, engine._buffered_eval_metrics)
    self.assertEqual(_history(engine, "rewards", "mean"), [0.5])
    self.assertEqual(_history(engine, "rewards", "mean", "eval"), [3.0])
    self.assertEqual(_history(engine, "global", "only_remote"), [7.0])
    self.assertIn(
        "Rollout string metric prompts (process", "\n".join(logs.output)
    )

  def test_include_current_reduces_the_current_step(self):
    engine = _engine(host_local=True)
    engine.buffer_metrics({"rewards/mean": (np.array([1.0]), np.mean)})
    with _two_processes() as calls:
      engine.reduce_metrics_across_processes(include_current=True)
    self.assertEqual(list(calls[0]), ["train/0/0/rewards/mean"])

  def test_metric_dropped_by_the_reduction_is_not_logged(self):
    engine = _engine(host_local=True)
    engine.buffer_metrics({
        "rewards/mean": (np.array([1.0]), np.mean),
        "custom/odd": (_Opaque(1.0), np.mean),
    })
    engine.global_steps = 1
    with _two_processes(dropped={"train/0/0/custom/odd"}):
      engine.reduce_metrics_across_processes()
      _flush(engine, engine._buffered_train_metrics)
    self.assertEqual(_history(engine, "rewards", "mean"), [1.0])
    self.assertFalse(
        engine._rl_metrics_logger.metric_exists("custom", "odd", "train")
    )

  def test_metrics_of_a_buffer_only_another_process_has_are_not_logged(self):
    engine = _engine(host_local=True)
    engine.buffer_metrics({"rewards/mean": (np.array([1.0]), np.mean)})
    engine.global_steps = 1
    remote = {"eval/0/0/rewards/mean": ([np.array([4.0])], np.mean)}
    with _two_processes(remote):
      with self.assertLogs(level="WARNING") as logs:
        engine.reduce_metrics_across_processes()
    self.assertIn(
        "process 0 has no metrics buffer for ['eval/0/0']",
        "\n".join(logs.output),
    )

  def test_unreduced_buffer_is_not_logged_under_the_global_name(self):
    engine = _engine(host_local=True)
    engine.buffer_metrics({
        "rewards/mean": (np.array([1.0]), np.mean),
        "prompts": (["a"], None),
    })
    with _two_processes():
      with self.assertLogs(level="INFO") as logs:
        engine._log_metrics(engine._buffered_train_metrics[0])
    self.assertFalse(
        engine._rl_metrics_logger.metric_exists("rewards", "mean", "train")
    )
    output = "\n".join(logs.output)
    self.assertIn("not reduced across processes", output)
    self.assertIn("Rollout string metric prompts (process", output)


def _run_child():
  """One process of a 2-process per-host job (see `_run_job`)."""
  args = json.loads(os.environ[_CHILD_ENV])
  import jax  # pylint: disable=g-import-not-at-top

  jax.config.update("jax_cpu_collectives_implementation", "gloo")
  jax.distributed.initialize(
      f"localhost:{args['port']}",
      num_processes=_NUM_PROCESSES,
      process_id=args["process_id"],
  )
  if args["job"] == "reshard":
    _run_reshard_child(args)
  else:
    _run_learner_child(args)


def _run_reshard_child(args):
  """Publishes trainer-sharded arrays onto each process's own devices.

  The trainer arrays are sharded over the devices of both processes, the
  targets over this process's devices only (the host-local engine layout), so
  only the multi-controller transfer can move them.

  Args:
    args: The child arguments (see `_run_job`).
  """
  # pylint: disable=g-import-not-at-top
  import jax
  import jax.numpy as jnp
  from tunix.utils import reshard
  # pylint: enable=g-import-not-at-top

  named = jax.sharding.NamedSharding
  spec = jax.sharding.PartitionSpec
  mesh = jax.sharding.Mesh(
      np.array(jax.devices()).reshape(2, 2), ("fsdp", "tp")
  )
  local_mesh = jax.sharding.Mesh(np.array(jax.local_devices()), ("tp",))
  rng = np.random.default_rng(0)
  # name: (global value, trainer spec on `mesh`, engine spec on `local_mesh`)
  leaves = {
      "w": (
          rng.standard_normal((8, 6)).astype(np.float32),
          spec("fsdp", "tp"),
          spec(None, "tp"),
      ),
      "b": (
          rng.standard_normal((4,)).astype(jnp.bfloat16),
          spec("fsdp"),
          spec(),
      ),
      "e": (
          np.arange(24, dtype=np.int32).reshape(4, 6),
          spec(None, "tp"),
          spec("tp"),
      ),
  }
  source = {
      name: jax.make_array_from_callback(
          value.shape, named(mesh, src), lambda index, value=value: value[index]
      )
      for name, (value, src, _) in leaves.items()
  }
  # A fully addressable leaf takes the plain `jax.device_put` path.
  leaves["local"] = (np.arange(6, dtype=np.float32), None, spec())
  source["local"] = jax.device_put(leaves["local"][0], jax.local_devices()[0])
  target = {
      name: named(local_mesh, dst) for name, (_, _, dst) in leaves.items()
  }

  published = reshard.reshard_pytree(source, target)

  result = {"leaves": {}}
  for name, (value, _, _) in leaves.items():
    got = published[name]
    host = np.asarray(got)
    result["leaves"][name] = {
        "bit_exact": (
            host.shape == value.shape and host.tobytes() == value.tobytes()
        ),
        "dtype_kept": got.dtype == value.dtype,
        "on_target": got.is_fully_addressable and got.sharding == target[name],
    }
  with open(
      os.path.join(args["out_dir"], f"process{args['process_id']}.json"),
      "w",
      encoding="utf-8",
  ) as f:
    json.dump(result, f)


def _run_learner_child(args):
  """One process of a 2-process per-host GRPO job (see `_run_job`).

  Args:
    args: The child arguments (see `_run_job`).
  """
  import jax  # pylint: disable=g-import-not-at-top
  # pylint: disable=g-import-not-at-top
  from flax import nnx
  from jax.experimental import multihost_utils
  import optax
  from tunix.rl.grpo import grpo_learner as grpo_lib
  from tunix.rl.rollout import base_rollout
  from tunix.tests import test_common as tc
  # pylint: enable=g-import-not-at-top

  vocab = tc.MockVocab()

  class ShardRollout(base_rollout.BaseRollout):
    """Host-local rollout; completion length depends on prompt and sample."""

    def __init__(self, rollout_actor=None, **kwargs):
      del kwargs
      self._model = rollout_actor

    def generate(self, prompts, rollout_config, **kwargs):
      del kwargs
      samples = {}
      tokens, texts = [], []
      prompt_tokens = np.zeros(
          (len(prompts), rollout_config.max_prompt_length), np.int32
      )
      for row, prompt in enumerate(prompts):
        prompt = str(prompt)
        sample = samples.get(prompt, 0)
        samples[prompt] = sample + 1
        length = _BASE_LENGTH[prompt] + sample
        tokens.append(np.full((length,), vocab.DEFAULT_MAPPING["hello"]))
        texts.append(" ".join(["hello"] * length))
        ids = [vocab.DEFAULT_MAPPING[w] for w in prompt.split()]
        prompt_tokens[row, -len(ids) :] = ids
      return base_rollout.RolloutOutput(
          text=texts,
          logits=None,
          tokens=tokens,
          left_padded_prompt_tokens=prompt_tokens,
          logprobs=None,
      )

    def get_per_token_logps(self, *args, **kwargs):
      raise NotImplementedError()

    def update_params(self, params, filter_types=None):
      del params, filter_types

    def pad_id(self):
      return vocab.pad_id()

    def eos_id(self):
      return vocab.eos_id()

    def model(self):
      return self._model

  local_examples = []

  def shard_reward(prompts, completions, mode, **kwargs):
    del kwargs
    lengths = [len(c.split()) for c in completions]
    rewards = [
        (1.0 if str(p) in _HIGH_REWARD else 0.0) + 0.1 * n
        for p, n in zip(prompts, lengths)
    ]
    local_examples.append({
        "mode": mode,
        "lengths": lengths,
        "rewards": rewards,
        "prompts": [str(p) for p in prompts],
    })
    return rewards

  def valid_item_metrics(completions, rewards, **kwargs):
    del kwargs
    lengths = np.array([len(c.split()) for c in completions], np.float32)
    valid = lengths > _LONG
    metrics = {
        "custom/valid_success": (np.asarray(rewards)[valid] > 0.75, np.mean),
        "custom/len_ge3": (lengths[lengths >= 3], np.mean),
        "custom/valid_len": (
            sft_utils.WeightedMetric(
                np.float32(lengths[valid].sum()), np.float32(valid.sum())
            ),
            common.global_weighted_mean,
        ),
        "custom/valid_count": (float(valid.sum()), np.sum),
    }
    if valid.any():  # Not buffered at all by a process without valid items.
      metrics["custom/valid_max_len"] = (lengths[valid], np.max)
    # Only process 1 cannot send this value: no process may log it.
    value_type = _Opaque if args["process_id"] == 1 else float
    metrics["custom/p1_unsendable"] = (value_type(lengths.mean()), np.mean)
    return metrics

  # Every reduction is one collective: record the thread each one ran on.
  gather_threads = []
  reduce_metrics_across_processes = perf_metrics.reduce_metrics_across_processes

  def recording_reduce(metrics):
    gather_threads.append(threading.current_thread().name)
    return reduce_metrics_across_processes(metrics)

  perf_metrics.reduce_metrics_across_processes = recording_reduce
  if args["disable_reduction"]:
    rl_engine_lib.RLEngine.reduce_metrics_across_processes = (
        lambda self, include_current=False: None
    )

  logps_job = args["job"] == "logps"
  # Routing paths are relative to the job's output directory.
  routing = {
      key: (
          os.path.join(args["out_dir"], value)
          if key in ("calibration_path", "record_dir")
          else value
      )
      for key, value in args.get("routing", {}).items()
  }
  devices = np.array(jax.devices()).reshape(2, 2)  # [process, local device]
  if logps_job:
    # Actor and rollout on different devices (local device 0 and 1 of every
    # process). `RLEngine.is_colocated` compares physical devices, so without
    # host-local rollout this would turn on asynchronous rollout.
    mesh = jax.sharding.Mesh(devices[:, :1], ("fsdp", "tp"))
    rollout_mesh = jax.sharding.Mesh(devices[:, 1:], ("fsdp", "tp"))
  else:
    mesh = jax.sharding.Mesh(devices, ("fsdp", "tp"))
    rollout_mesh = mesh
  cluster_config = rl_engine_lib.ClusterConfig(
      role_to_mesh={
          rl_engine_lib.Role.ACTOR: mesh,
          rl_engine_lib.Role.REFERENCE: mesh,
          rl_engine_lib.Role.ROLLOUT: rollout_mesh,
      },
      rollout_engine=ShardRollout,
      offload_to_cpu=False,
      training_config=rl_engine_lib.RLTrainingConfig(
          actor_optimizer=optax.sgd(1e-2),
          eval_every_n_steps=1,
          max_steps=_TRAIN_STEPS,
          **args["batch_sizes"],
      ),
      rollout_config=base_rollout.RolloutConfig(
          max_tokens_to_generate=10, max_prompt_length=8, kv_cache_size=64
      ),
      # CPU devices have no ICI topology to order by.
      host_local_rollout=rl_engine_lib.HostLocalRolloutConfig(
          device_order="preserve",
          prompt_sharding=args.get("prompt_sharding", "stride"),
          routing=rl_engine_lib.PerHostRoutingConfig(**routing),
      ),
  )
  rl_engine = rl_engine_lib.RLEngine(
      actor=tc.ToyTransformer(
          config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
          rngs=nnx.Rngs(0),
      ),
      reference=(
          tc.ToyTransformer(
              config=tc.ModelConfig(vocab_size=vocab.GetPieceSize()),
              rngs=nnx.Rngs(1),
          )
          if args["beta"]
          else None
      ),
      tokenizer=vocab,
      cluster_config=cluster_config,
  )
  learner = grpo_lib.GRPOLearner(
      rl_engine=rl_engine,
      reward_fns=shard_reward,
      algo_config=grpo_lib.GRPOConfig(
          num_generations=_NUM_GENERATIONS,
          num_iterations=1,
          beta=args["beta"],
      ),
      metric_fns=[valid_item_metrics],
  )

  # Logps job: record every reference logps call (inputs and host-local
  # result) and when each multi-process call (reference logps, train update)
  # ran, on which thread.
  events, ref_calls = [], []
  stock_ref_logps = rl_engine.get_ref_per_token_logps
  ref_signature = inspect.signature(stock_ref_logps)
  stock_update_actor = rl_engine.update_actor

  def recording_ref_logps(*call_args, **call_kwargs):
    call = ref_signature.bind(*call_args, **call_kwargs)
    call.apply_defaults()
    start = time.monotonic()
    out = stock_ref_logps(*call_args, **call_kwargs)
    rows = int(call.arguments["prompt_tokens"].shape[0])
    events.append({
        "kind": "ref",
        "rows": rows,
        "thread": threading.current_thread().name,
        "start": start,
        "end": time.monotonic(),
    })
    ref_calls.append({
        "prompt_tokens": np.asarray(call.arguments["prompt_tokens"]),
        "completion_tokens": np.asarray(call.arguments["completion_tokens"]),
        "pad_id": call.arguments["pad_id"],
        "eos_id": call.arguments["eos_id"],
        "micro_batch_size": call.arguments["micro_batch_size"],
        "logps": np.asarray(out),
    })
    return out

  def timed_update_actor(*call_args, **call_kwargs):
    start = time.monotonic()
    try:
      return stock_update_actor(*call_args, **call_kwargs)
    finally:
      events.append({
          "kind": "train",
          "rows": 0,
          "thread": threading.current_thread().name,
          "start": start,
          "end": time.monotonic(),
      })

  if logps_job:
    rl_engine.get_ref_per_token_logps = recording_ref_logps
    rl_engine.update_actor = timed_update_actor

  learner.train(
      [{"prompts": np.array(args["prompts"])}] * _TRAIN_STEPS,
      [{"prompts": np.array(prompts)} for prompts in args["eval_prompts"]],
  )

  ref_checks = []
  if logps_job:
    # Recompute every recorded call on this process alone, with a
    # single-device copy of the (frozen) reference model: the per-host result
    # must be the logps of this process's own rows.
    reference = rl_engine.inference_worker.get_model("reference")
    graphdef, state = nnx.split(reference)
    state = jax.device_put(
        jax.tree.map(
            lambda x: np.asarray(
                multihost_utils.process_allgather(x, tiled=True)
            ),
            state,
        ),
        jax.local_devices()[0],
    )
    temperature = rl_engine.get_rollout_config(
        rl_engine_lib.Mode.TRAIN
    ).temperature
    for call in ref_calls:
      want = common.compute_per_token_logps(
          graphdef,
          state,
          prompt_tokens=call["prompt_tokens"],
          completion_tokens=call["completion_tokens"],
          pad_id=call["pad_id"],
          eos_id=call["eos_id"],
          stop_gradient=True,
          temperature=temperature,
      )
      ref_checks.append({
          "rows": int(call["logps"].shape[0]),
          "micro_batch_size": call["micro_batch_size"],
          "max_abs_error": float(
              np.max(np.abs(np.asarray(want) - call["logps"]))
          ),
      })
    np.savez(
        os.path.join(args["out_dir"], f"ref_logps{args['process_id']}.npz"),
        *[call["logps"] for call in ref_calls],
    )

  exported = {}
  rl_logger = rl_engine._rl_metrics_logger
  for prefix, modes in rl_logger._metrics.items():
    for mode, metrics in modes.items():
      for name in metrics:
        exported[f"{mode}:{prefix}/{name}"] = [
            np.asarray(v).tolist()
            for v in rl_logger.get_metric_history(prefix, name, mode)
        ]
  actor_logger = rl_engine.actor_trainer.metrics_logger
  trainer = {
      name: (
          np.asarray(
              actor_logger.get_metric_history("actor", name, "train")
          ).tolist()
      )
      for name in ("loss", "grad_norm")
  }
  params = [
      np.asarray(multihost_utils.process_allgather(x, tiled=True))
      for x in jax.tree.leaves(
          nnx.state(rl_engine.actor_trainer.model, nnx.Param)
      )
  ]
  out_dir = args["out_dir"]
  if args["process_id"] == 0:
    np.savez(os.path.join(out_dir, "params.npz"), *params)
  with open(
      os.path.join(out_dir, f"process{args['process_id']}.json"),
      "w",
      encoding="utf-8",
  ) as f:
    json.dump(
        {
            "examples": local_examples,
            "exported": exported,
            "trainer": trainer,
            "gather_threads": gather_threads,
            "main_thread": threading.main_thread().name,
            "meshes_differ": rollout_mesh != mesh,
            "host_local_rollout": rl_engine.is_host_local_rollout,
            "local_rollout_devices": [
                d.process_index
                for d in rl_engine.r2m[
                    rl_engine_lib.Role.ROLLOUT
                ].devices.flatten()
            ],
            "can_enable_async_rollout": learner.can_enable_async_rollout,
            "events": events,
            "ref_checks": ref_checks,
        },
        f,
    )


def _free_port() -> int:
  with socket.socket() as s:
    s.bind(("localhost", 0))
    return s.getsockname()[1]


# Per-job child arguments.
_JOBS = {
    # Global metrics: one micro-batch per global step, no reference model.
    "metrics": dict(
        beta=0.0,
        prompts=_PROMPTS,
        eval_prompts=[_PROMPTS],
        batch_sizes={},
    ),
    # Trainer-side reference logps, actor and rollout on separate devices. Per
    # process: 4 prompts per batch, train micro-batches of 2 (each rolled out
    # and scored on its own, so asynchronous loading would overlap them with
    # train steps), logps chunks of 2 prompts (4 rows). The eval set (4 + 1
    # prompts per process) runs 2 chunks, then a smaller last chunk.
    "logps": dict(
        beta=0.04,
        prompts=_PROMPTS * 2,
        eval_prompts=[_PROMPTS * 2, _PROMPTS[:2]],
        batch_sizes=dict(
            mini_batch_size=8,
            train_micro_batch_size=4,
            rollout_micro_batch_size=2,
            compute_logps_micro_batch_size=4,
        ),
    ),
    # Length-balanced prompt shards instead of the stride.
    "length_balanced": dict(
        beta=0.0,
        prompts=_PROMPTS,
        eval_prompts=[_PROMPTS],
        batch_sizes={},
        prompt_sharding="length_balanced",
    ),
    # Calibrated prompt routing (`_calibration`, written by the test) with
    # observation recording.
    "calibrated": dict(
        beta=0.0,
        prompts=_PROMPTS,
        eval_prompts=[_PROMPTS],
        batch_sizes={},
        prompt_sharding="calibrated",
        routing=dict(
            calibration_path="calibration.json",
            seed=_ROUTING_SEED,
            record_dir="observations",
        ),
    ),
    # Multi-controller weight publish only (no learner).
    "reshard": {},
}


def _run_job(
    out_dir: str,
    disable_reduction: bool = False,
    job: str = "metrics",
) -> list[dict]:
  """Runs a 2-process host-local job on CPU (gloo collectives)."""
  port = _free_port()
  env = {
      k: v
      for k, v in os.environ.items()
      if k.lower() not in ("http_proxy", "https_proxy", "no_proxy")
  }
  repo_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
  env.update(
      JAX_PLATFORMS="cpu",
      XLA_FLAGS="--xla_force_host_platform_device_count=2",
      PYTHONPATH=os.pathsep.join(
          [os.path.abspath(repo_root), env.get("PYTHONPATH", "")]
      ),
  )
  procs, log_paths = [], []
  timed_out = False
  try:
    for process_id in range(_NUM_PROCESSES):
      env[_CHILD_ENV] = json.dumps({
          "process_id": process_id,
          "port": port,
          "out_dir": out_dir,
          "disable_reduction": disable_reduction,
          "job": job,
          **_JOBS[job],
      })
      # Output goes to a file, so a chatty child never blocks on a full pipe.
      log_paths.append(os.path.join(out_dir, f"process{process_id}.log"))
      with open(log_paths[-1], "w", encoding="utf-8") as log:
        procs.append(
            subprocess.Popen(
                [sys.executable, os.path.abspath(__file__)],
                env=dict(env),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        )
    deadline = time.monotonic() + _JOB_TIMEOUT_S
    while True:
      codes = [p.poll() for p in procs]  # Polls every process.
      if all(code is not None for code in codes):
        break
      if any(codes):
        break  # One process failed; its peer may wait in a collective.
      if time.monotonic() > deadline:
        timed_out = True
        break
      time.sleep(0.5)
  finally:
    for p in procs:
      if p.poll() is None:
        p.kill()
        p.wait()
  if timed_out or any(p.returncode for p in procs):
    tails = []
    for process_id, (p, path) in enumerate(zip(procs, log_paths)):
      with open(path, encoding="utf-8", errors="replace") as f:
        tails.append(
            f"--- process {process_id} (exit code {p.returncode}) ---\n"
            + f.read()[-3000:]
        )
    reason = f"timed out after {_JOB_TIMEOUT_S}s" if timed_out else "failed"
    raise AssertionError(f"host-local job {reason}:\n" + "\n".join(tails))
  results = []
  for process_id in range(_NUM_PROCESSES):
    with open(
        os.path.join(out_dir, f"process{process_id}.json"), encoding="utf-8"
    ) as f:
      results.append(json.load(f))
  return results


def _reference(results, mode: str) -> dict[str, list[float]]:
  """Metrics of the union of every process's examples, per call."""
  calls = [[e for e in r["examples"] if e["mode"] == mode] for r in results]
  assert len({len(c) for c in calls}) == 1, "processes made different calls"
  ref = {}
  for per_process in zip(*calls):
    rewards = np.concatenate([e["rewards"] for e in per_process])
    lengths = np.concatenate([e["lengths"] for e in per_process])
    valid = lengths > _LONG
    # The reward manager's `rewards/*` summarize the per-trajectory totals
    # (one reward fn here, all finite) over the step: NaN-aware sum, mean, std,
    # min and max, plus the fraction of non-finite totals. Each step makes one
    # rollout call, so a call's union is the step's.
    values = {
        "rewards/sum": rewards.sum(),
        "rewards/mean": rewards.mean(),
        "rewards/std": rewards.std(),
        "rewards/nonfinite_frac": 0.0,
        "rewards/shard_reward": rewards.mean(),
        "rewards/min": rewards.min(),
        "rewards/max": rewards.max(),
        "rewards/score/mean": rewards.mean(),
        "rewards/score/min": rewards.min(),
        "rewards/score/max": rewards.max(),
        "completions/mean_length": lengths.mean(),
        "completions/min_length": lengths.min(),
        "completions/max_length": lengths.max(),
        "custom/valid_success": (rewards[valid] > 0.75).mean(),
        "custom/len_ge3": lengths[lengths >= 3].mean(),
        "custom/valid_len": lengths[valid].sum() / valid.sum(),
        "custom/valid_count": valid.sum(),
        "custom/valid_max_len": lengths[valid].max(),
    }
    for name, value in values.items():
      ref.setdefault(name, []).append(float(value))
  return ref


class HostLocalLearnerMetricsTest(absltest.TestCase):

  def test_process0_exports_global_metrics_and_training_is_unchanged(self):
    with tempfile.TemporaryDirectory() as out_dir:
      results = _run_job(out_dir)
      with np.load(os.path.join(out_dir, "params.npz")) as f:
        params = [f[k] for k in sorted(f.files, key=lambda k: int(k[4:]))]
    for process_id, result in enumerate(results):
      self.assertTrue(result["host_local_rollout"])
      # Each engine runs on its own process's devices of the rollout mesh.
      self.assertEqual(result["local_rollout_devices"], [process_id] * 2)
    exported = results[0]["exported"]
    for mode in ("train", "eval"):
      reference = _reference(results, mode)
      # The shards really differ: process 0 alone would report other values.
      local = [
          np.mean(e["rewards"])
          for e in results[0]["examples"]
          if e["mode"] == mode
      ]
      self.assertNotAlmostEqual(local[0], reference["rewards/mean"][0])
      for name, want in reference.items():
        got = exported.get(f"{mode}:{name}")
        self.assertIsNotNone(got, f"{mode}:{name} was not exported")
        np.testing.assert_allclose(
            np.asarray(got, np.float64),
            want,
            rtol=1e-6,
            err_msg=f"{mode}:{name}",
        )
    self.assertLen(exported["train:rewards/mean"], _TRAIN_STEPS)
    # A metric that process 1 cannot send is dropped on every process instead
    # of being logged with process 0's values only.
    for result in results:
      for mode in ("train", "eval"):
        self.assertNotIn(f"{mode}:custom/p1_unsendable", result["exported"])

    # One gather per global step plus one at the end, on every process, all
    # on the main thread (never on a background metrics thread).
    for result in results:
      self.assertEqual(
          result["gather_threads"], [result["main_thread"]] * (_TRAIN_STEPS + 1)
      )

    # The reduction only touches metric buffers: the same job without it
    # trains bit-identically.
    with tempfile.TemporaryDirectory() as out_dir:
      unreduced = _run_job(out_dir, disable_reduction=True)
      with np.load(os.path.join(out_dir, "params.npz")) as f:
        unreduced_params = [
            f[k] for k in sorted(f.files, key=lambda k: int(k[4:]))
        ]
    self.assertEqual(results[0]["trainer"], unreduced[0]["trainer"])
    self.assertLen(params, len(unreduced_params))
    for got, want in zip(params, unreduced_params):
      np.testing.assert_array_equal(got, want)


class HostLocalLogpsTest(absltest.TestCase):

  def test_reference_logps_score_each_process_own_rows(self):
    with tempfile.TemporaryDirectory() as out_dir:
      results = _run_job(out_dir, job="logps")
      ref_logps = []
      for process_id in range(_NUM_PROCESSES):
        with np.load(
            os.path.join(out_dir, f"ref_logps{process_id}.npz")
        ) as f:
          ref_logps.append(
              [f[k] for k in sorted(f.files, key=lambda k: int(k[4:]))]
          )
    for result in results:
      # Separate meshes, yet data loading stayed synchronous.
      self.assertTrue(result["meshes_differ"])
      self.assertFalse(result["can_enable_async_rollout"])
      checks = result["ref_checks"]
      self.assertNotEmpty(checks)
      # Some calls ran several chunks, one a smaller last chunk (eval tail).
      self.assertTrue(any(c["rows"] > c["micro_batch_size"] for c in checks))
      self.assertTrue(any(c["rows"] < c["micro_batch_size"] for c in checks))
      for check in checks:
        self.assertLess(check["max_abs_error"], _REF_LOGPS_ATOL, check)
      # No multi-process call overlapped another one (on another thread).
      events = sorted(result["events"], key=lambda e: e["start"])
      for before, after in zip(events, events[1:]):
        self.assertLessEqual(before["end"], after["start"], (before, after))
    # Both processes launched the same multi-process calls in the same order.
    launched = [
        [
            (e["kind"], e["rows"])
            for e in sorted(r["events"], key=lambda e: e["start"])
        ]
        for r in results
    ]
    self.assertNotEmpty(launched[0])
    self.assertEqual(launched[0], launched[1])
    # The processes scored different rows, so the comparison is sensitive to
    # a process getting another process's rows.
    self.assertLen(ref_logps[0], len(ref_logps[1]))
    self.assertFalse(
        all(
            np.allclose(a, b, atol=_REF_LOGPS_ATOL)
            for a, b in zip(*ref_logps)
            if a.shape == b.shape
        )
    )


def _rolled_out_prompts(result, mode: str) -> list[list[str]]:
  """Per rollout call of one process, its prompts (one per prompt group)."""
  return [
      e["prompts"][::_NUM_GENERATIONS]
      for e in result["examples"]
      if e["mode"] == mode
  ]


class HostLocalPromptShardingTest(absltest.TestCase):

  def test_length_balanced_shards_are_rolled_out(self):
    with tempfile.TemporaryDirectory() as out_dir:
      results = _run_job(out_dir, job="length_balanced")
    shards = rl_learner.balanced_shard_indices(
        [len(p) for p in _PROMPTS], _NUM_PROCESSES
    )
    # Not the stride, so the run would notice a fallback to it.
    self.assertNotEqual(
        shards,
        [list(range(len(_PROMPTS)))[p::_NUM_PROCESSES] for p in range(2)],
    )
    for process_id, result in enumerate(results):
      want = [_PROMPTS[i] for i in shards[process_id]]
      train = _rolled_out_prompts(result, "train")
      self.assertEqual(train, [want] * _TRAIN_STEPS)
      self.assertNotEmpty(_rolled_out_prompts(result, "eval"))
      for prompts in _rolled_out_prompts(result, "eval"):
        self.assertEqual(prompts, want)
      self.assertLen(result["trainer"]["loss"], _TRAIN_STEPS)

  def test_calibrated_shards_are_rolled_out_and_recorded(self):
    with tempfile.TemporaryDirectory() as out_dir:
      path = os.path.join(out_dir, "calibration.json")
      with open(path, "w", encoding="utf-8") as f:
        json.dump(_calibration(), f)
      calibration = per_host_routing.load_calibration(path)
      results = _run_job(out_dir, job="calibrated")
      observations, skipped = per_host_routing_calibration.read_observations(
          [os.path.join(out_dir, "observations")]
      )
    shards, plan = per_host_routing.route_indices(
        _PROMPTS,
        _NUM_PROCESSES,
        _NUM_GENERATIONS,
        calibration,
        _ROUTING_SEED,
        "calibrated",
    )
    self.assertEqual(plan.policy_used, "calibrated")
    # Neither the stride nor the length-balanced shard (as sets of rows), so
    # the run would notice a fallback to either.
    partition = sorted(map(sorted, shards))
    self.assertNotIn(
        partition,
        [
            sorted(map(sorted, [[0, 2], [1, 3]])),
            sorted(
                map(
                    sorted,
                    rl_learner.balanced_shard_indices(
                        [len(p) for p in _PROMPTS], _NUM_PROCESSES
                    ),
                )
            ),
        ],
    )
    for process_id, result in enumerate(results):
      want = [_PROMPTS[i] for i in shards[process_id]]
      self.assertEqual(
          _rolled_out_prompts(result, "train"), [want] * _TRAIN_STEPS
      )
      self.assertNotEmpty(_rolled_out_prompts(result, "eval"))
      for prompts in _rolled_out_prompts(result, "eval"):
        self.assertEqual(prompts, want)
      self.assertLen(result["trainer"]["loss"], _TRAIN_STEPS)
    # Every process recorded its own train rollouts (one line per prompt
    # group and step) under one run id, process 0's.
    self.assertEqual(skipped, 0)
    self.assertLen({o.run for o in observations}, 1)
    for process_id in range(_NUM_PROCESSES):
      keys = [o.key for o in observations if o.process == process_id]
      want = [
          per_host_routing.prompt_key(_PROMPTS[i]) for i in shards[process_id]
      ]
      self.assertCountEqual(keys, want * _TRAIN_STEPS)


class MultiControllerPublishTest(absltest.TestCase):

  def test_publish_to_host_local_devices_is_bit_exact(self):
    with tempfile.TemporaryDirectory() as out_dir:
      results = _run_job(out_dir, job="reshard")
    for result in results:
      # Only the multi-controller transfer can move the trainer-sharded
      # leaves onto this process's devices.
      self.assertCountEqual(result["leaves"], ["w", "b", "e", "local"])
      for name, leaf in result["leaves"].items():
        self.assertEqual(
            leaf,
            {"bit_exact": True, "dtype_kept": True, "on_target": True},
            name,
        )


if __name__ == "__main__":
  if _CHILD_ENV in os.environ:
    exit_code = 0
    try:
      _run_child()
    except Exception:  # pylint: disable=broad-exception-caught
      traceback.print_exc()
      exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Skip the distributed shutdown barrier; the peer may already be gone.
    os._exit(exit_code)
  absltest.main()
