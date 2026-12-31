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

"""Tests for the shared distributed RL orchestrator node."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
import contextlib
import dataclasses
import importlib
import importlib.metadata
import os
import pickle
import signal
import sys
import threading
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import grain
import jax
from opentelemetry import _logs as otel_logs
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk._logs import export as sdk_logs_export
from tunix.deployment.launch import resolve_config
from tunix.deployment.nodes import node_utils
from tunix.deployment.nodes import orchestrator
from tunix.deployment.runtime import context as runtime_context
from tunix.rl import rl_program
from tunix.rl.algo import reward_manager
from tunix.rl.common import datatypes
from tunix.rl.common import otel_setup
from tunix.rl.common import timeouts
from tunix.rl.distillation import on_policy
from tunix.rl.distillation import teacher
from tunix.rl.distillation import teacher_engines
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.orchestrator import dataset_utils
from tunix.rl.infra.orchestrator import eval_program
from tunix.rl.infra.orchestrator import health_monitor
from tunix.rl.infra.orchestrator import orchestrator as cluster_orchestrator
from tunix.rl.infra.orchestrator import otel_events
from tunix.rl.infra.orchestrator import rl_engine_interface
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import remote_execution
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.sft import metrics_logger as metrics_logger_lib

# A task `data_module`: `create_dataset` takes the base `data_config` keys
# (`split`, `shuffle`, `seed`) plus `num_records`, and keeps the record order.
_DATA_MODULE = """
import grain

def create_dataset(split, shuffle, seed, num_records=2):
  del shuffle
  return grain.MapDataset.source([
      {"prompt": f"{split}-{i}", "metadata": {"env_config": {"seed": seed}}}
      for i in range(num_records)
  ])
"""


def _records_module(records: str) -> str:
  """Returns a `data_module` source whose dataset holds `records`."""
  return (
      "import grain\n\n"
      "def create_dataset(**kwargs):\n"
      "  del kwargs\n"
      f"  return grain.MapDataset.source({records})\n"
  )


# A `reward_functions` module: each public function is a batch reward fn.
_REWARD_MODULE = """
def length_reward(prompts, completions, **kwargs):
  del prompts, kwargs
  return [float(len(completion)) for completion in completions]
"""


def _config(*overrides: str) -> resolve_config.DistHyperParameters:
  """Returns the base config with `overrides` applied."""
  return resolve_config.initialize(list(overrides))


def _prompt(items: grain.MapDataset[dict[str, object]], index: int) -> object:
  """Returns the `prompt` of prompt item `index`."""
  item = items[index]
  assert item is not None  # Only a `filter` yields None elements.
  return item["prompt"]


class _FakeDiscovery(runtime_context.DiscoveryContext):
  """Registers the given workers as soon as the orchestrator subscribes.

  Every worker sends `config_sha256` as its config fingerprint, or no
  fingerprint when it is None.
  """

  def __init__(
      self,
      service_types: Sequence[str] = (),
      config_sha256: str | None = "",
  ) -> None:
    self._service_types = service_types
    self._config_sha256 = config_sha256
    self._callback: Callable[[str, int, bytes], None] | None = None
    self.is_worker_evicted: Callable[[str], bool] | None = None
    self._next_index = 0

  def announce(
      self, service_type: str, *, config_sha256: str | None = None
  ) -> None:
    assert self._callback is not None
    idx = self._next_index
    self._next_index += 1
    sha = self._config_sha256 if config_sha256 is None else config_sha256
    metadata: dict[str, object] = {
        "service_type": service_type,
        "service_port": 50000 + idx,
        "worker_id": f"{service_type}-{idx}",
        "instance_id": f"{service_type}-inst-{idx}",
    }
    if sha is not None:
      metadata[node_utils.CONFIG_SHA256_METADATA_KEY] = sha
    self._callback("localhost", 0, pickle.dumps(metadata))

  def on_register(
      self,
      callback: Callable[[str, int, bytes], None],
      *,
      is_worker_evicted: Callable[[str], bool] | None = None,
  ) -> None:
    self._callback = callback
    self.is_worker_evicted = is_worker_evicted
    for service_type in self._service_types:
      self.announce(service_type)


class _ThreadedDiscovery(_FakeDiscovery):
  """Registers from another thread and drops callback errors, like gRPC."""

  def on_register(
      self,
      callback: Callable[[str, int, bytes], None],
      *,
      is_worker_evicted: Callable[[str], bool] | None = None,
  ) -> None:
    def _register() -> None:
      try:
        _FakeDiscovery.on_register(
            self, callback, is_worker_evicted=is_worker_evicted
        )
      except ValueError:
        pass  # gRPC returns the error to the registering worker.

    threading.Thread(target=_register, daemon=True).start()


class _FakeIpc(runtime_context.IpcContext):

  def __init__(self, discovery: runtime_context.DiscoveryContext) -> None:
    self._discovery = discovery

  @property
  def discovery(self) -> runtime_context.DiscoveryContext:
    return self._discovery


class _FakeProcessContext(runtime_context.ProcessContext):

  def __init__(self, discovery: runtime_context.DiscoveryContext) -> None:
    self._ipc = _FakeIpc(discovery)

  @property
  def ipc(self) -> runtime_context.IpcContext:
    return self._ipc


@dataclasses.dataclass
class _FakeTokenizer:
  """A `node_utils.HfTokenizer` with fixed special-token ids."""

  pad_token_id: int | None
  eos_token_id: int | None
  pad_token: str | None = None
  eos_token: str | None = None

  def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
    del text, add_special_tokens  # Unused.
    return []


class _RecordingMonitor(health_monitor.HealthMonitor):
  """Records `close` in the owning `_FakeCluster`'s call log."""

  def __init__(
      self, registry: worker_registry.WorkerRegistry, calls: list[str]
  ) -> None:
    super().__init__(registry)
    self._calls = calls

  def close(self) -> None:
    self._calls.append("monitor.close")
    super().close()


class _FakeCluster(cluster_orchestrator.ClusterOrchestrator):
  """Records the lifecycle calls made on it; starts and runs no workers."""

  def __init__(
      self,
      run_error: BaseException | None = None,
      *,
      trajectory_store_config: dict[str, object] | None = None,
      on_run: Callable[[], None] | None = None,
      step_result: rl_program.RLStepResult | None = None,
  ) -> None:
    self.calls: list[str] = []
    registry = worker_registry.WorkerRegistry()
    super().__init__(
        registry=registry,
        monitor=_RecordingMonitor(registry, self.calls),
        trajectory_store_config=trajectory_store_config,
    )
    self.programs: list[rl_program.RLProgram] = []
    self.brought_up_trainer_setup: rl_engine_interface.TrainerSetup | None = (
        None
    )
    self.run_kwargs: dict[str, object] = {}
    self._run_error = run_error
    self._on_run = on_run
    self._step_result = step_result

  def bring_up_workers(
      self,
      dummy_data: object = None,
      *,
      trainer_setup: rl_engine_interface.TrainerSetup | None = None,
  ) -> None:
    del dummy_data  # Unused.
    self.calls.append("bring_up_workers")
    self.brought_up_trainer_setup = trainer_setup

  def run(
      self,
      program: rl_program.RLProgram,
      bring_up: bool = True,
      dummy_data: object = None,
      **kwargs: object,
  ) -> None:
    del dummy_data  # Unused.
    self.calls.append("run")
    self.programs.append(program)
    self.run_kwargs = {"bring_up": bring_up, **kwargs}
    if self._step_result is not None:
      program.last_step_result = self._step_result
    if self._on_run is not None:
      self._on_run()
    if self._run_error is not None:
      raise self._run_error

  def shutdown(self, *, abort: bool = False) -> None:
    # `ClusterOrchestrator.shutdown` without the `stop` RPCs to fake workers.
    self.calls.append("shutdown(abort=True)" if abort else "shutdown")
    _close_keeping_workers(self)


def _close_keeping_workers(
    cluster: cluster_orchestrator.ClusterOrchestrator,
) -> None:
  """Releases a test cluster without sending `stop` to its fake workers."""
  cluster.registry.close()
  cluster.monitor.close()
  if cluster.trajectory_store is not None:
    cluster.trajectory_store.close()


class _PromptItemsWrapperSpy:
  """`PromptItemsContext` test spy recording calls and context lifecycle."""

  def __init__(
      self,
      log: list[str],
      *,
      on_prompt_finished: Callable[[int], None] | None = None,
  ) -> None:
    self.log = log
    self.calls: list[dict[str, object]] = []
    self.items: list[dict[str, object]] = [{"prompt": "wrapped"}]
    self.on_prompt_finished = on_prompt_finished

  @contextlib.contextmanager
  def __call__(
      self,
      hp: resolve_config.DistHyperParameters,
      prompt_items: grain.MapDataset[dict[str, object]],
  ) -> Iterator[
      Iterable[dict[str, object]]
      | dataset_utils.PromptItemsScope[dict[str, object]]
  ]:
    self.calls.append({
        "prompt_items": prompt_items,
        "batch_size": hp.config["batch_size"],
    })
    self.log.append("wrapper.enter")
    try:
      if self.on_prompt_finished is not None:
        yield dataset_utils.PromptItemsScope(
            items=self.items,
            on_prompt_finished=self.on_prompt_finished,
        )
      else:
        yield self.items
    finally:
      self.log.append("wrapper.exit")


class BuildersTest(parameterized.TestCase):

  def test_grpo_config_forwards_agentic_grpo_config(self):
    # The base config scores with the environment rewards.
    self.assertEqual(
        orchestrator.build_grpo_config(_config()).reward_mode, "env"
    )
    config = orchestrator.build_grpo_config(
        _config(
            "agentic_grpo_config.num_generations=4",
            "agentic_grpo_config.beta=0.0",
            "agentic_grpo_config.epsilon=0.1",
            "agentic_grpo_config.epsilon_high=0.3",
            "agentic_grpo_config.loss_algo=gspo-token",
            "agentic_grpo_config.loss_agg_mode=token-mean",
            "agentic_grpo_config.kl_loss_mode=kl",
            "agentic_grpo_config.advantage_estimator=rloo",
            "agentic_grpo_config.sampler_is=null",
            "agentic_grpo_config.sampler_is_threshold=3.0",
            "agentic_grpo_config.reward_mode=reward_fn",
            "reward_functions=['tunix/cli/reward_fn/gsm8k.py']",
            "agentic_grpo_config.use_rollout_logps=false",
        )
    )
    self.assertEqual(config.num_generations, 4)
    self.assertEqual(config.beta, 0.0)
    self.assertEqual(config.epsilon, 0.1)
    self.assertEqual(config.epsilon_high, 0.3)
    self.assertEqual(config.loss_algo, "gspo-token")
    self.assertEqual(config.loss_agg_mode, "token-mean")
    self.assertEqual(config.kl_loss_mode, "kl")
    self.assertEqual(config.advantage_estimator, "rloo")
    self.assertIsNone(config.sampler_is)
    self.assertEqual(config.sampler_is_threshold, 3.0)
    self.assertEqual(config.reward_mode, "reward_fn")
    self.assertFalse(config.use_rollout_logps)

  def test_grpo_config_forwards_rejection_sampling_settings(self):
    # The base config leaves rejection sampling and the sequence error gate
    # off, as `GRPOConfig` does.
    config = orchestrator.build_grpo_config(_config())
    self.assertIsNone(config.sampler_rs)
    self.assertIsNone(config.sampler_rs_min)
    self.assertIsNone(config.sampler_rs_max)
    self.assertIsNone(config.seq_logprob_error_threshold)
    config = orchestrator.build_grpo_config(
        _config(
            "agentic_grpo_config.sampler_rs=geometric",
            "agentic_grpo_config.sampler_rs_min=0.999",
            "agentic_grpo_config.sampler_rs_max=1.002",
            "agentic_grpo_config.seq_logprob_error_threshold=2.0",
        )
    )
    self.assertEqual(config.sampler_rs, "geometric")
    self.assertEqual(config.sampler_rs_min, 0.999)
    self.assertEqual(config.sampler_rs_max, 1.002)
    self.assertEqual(config.seq_logprob_error_threshold, 2.0)

  def test_grpo_config_forwards_typed_routed_experts_settings(self):
    config = orchestrator.build_grpo_config(
        _config(
            "vllm_config.routed_experts_encode_mode=uint10",
            "vllm_config.routed_experts_num_experts=256",
        )
    )
    self.assertEqual(config.routed_experts_encode_mode, "uint10")
    self.assertEqual(config.routed_experts_num_experts, 256)

  def test_grpo_config_forwards_drop_zero_variance_groups_settings(self):
    config = orchestrator.build_grpo_config(
        _config(
            "agentic_grpo_config.drop_zero_variance_groups=true",
            "agentic_grpo_config.max_consecutive_filtered_groups=32",
        )
    )
    self.assertTrue(config.drop_zero_variance_groups)
    self.assertEqual(config.max_consecutive_filtered_groups, 32)

  def test_batch_config(self):
    config = orchestrator.build_batch_config(
        _config(
            "model_config.model_source=maxtext",
            "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
            "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
            "weight_sync_config.mode=raiden",
            "rl_training_config.mini_batch_size=4",
            "rl_training_config.train_micro_batch_size=2",
            "rollout_config.max_prompt_length=64",
            "rollout_config.total_generation_steps=32",
            "rl_training_config.max_seq_tokens_per_device=4096",
            "rl_training_config.max_segments_per_packed_row=3",
            "dist_training_config.segment_alignment_boundary=96",
            "dist_training_config.pack_pad_position=start",
            "dist_training_config.maxtext_extra_config.sa_block_kv=512",
        ),
        pad_id=7,
        eos_id=9,
    )
    self.assertEqual(
        config,
        batch_assembly.BatchConfig(
            pad_id=7,
            eos_id=9,
            max_prompt_length=64,
            max_response_length=32,
            max_seq_token_per_tpu=4096,
            max_segments_per_packed_row=3,
            segment_alignment_boundary=96,
            pack_pad_position="start",
            pack_pad_align=1536,
            num_data_shards=1,
            mini_batch_size=4,
            train_micro_batch_size=2,
        ),
    )
    default_config = orchestrator.build_batch_config(
        _config("rl_training_config.max_seq_tokens_per_device=4096"),
        pad_id=7,
        eos_id=9,
    )
    self.assertEqual(default_config.pack_pad_position, "end")
    self.assertIsNone(default_config.pack_pad_align)
    unset_sa_start = orchestrator.build_batch_config(
        _config(
            "rl_training_config.max_seq_tokens_per_device=8192",
            "dist_training_config.pack_pad_position=start",
        ),
        pad_id=7,
        eos_id=9,
    )
    self.assertEqual(unset_sa_start.pack_pad_position, "start")
    self.assertEqual(unset_sa_start.pack_pad_align, 4096)

  @parameterized.named_parameters(
      (
          "unknown_position",
          (),
          {"pack_pad_position": "middle"},
          "pack_pad_position",
      ),
      (
          "start_without_packing",
          (),
          {"pack_pad_position": "start"},
          "does not pack",
      ),
      (
          "default_align_ge_max_packed_len",
          ("rl_training_config.max_seq_tokens_per_device=4096",),
          {"pack_pad_position": "start"},
          "never moves a row",
      ),
      (
          "derived_lcm_ge_max_packed_len",
          ("rl_training_config.max_seq_tokens_per_device=1024",),
          {
              "segment_alignment_boundary": 96,
              "pack_pad_position": "start",
              "maxtext_extra_config": {"sa_block_kv": 512},
          },
          "never moves a row",
      ),
      (
          "zero_sa_block_kv",
          ("rl_training_config.max_seq_tokens_per_device=8192",),
          {
              "pack_pad_position": "start",
              "maxtext_extra_config": {"sa_block_kv": 0},
          },
          "sa_block_kv",
      ),
      (
          "bool_sa_block_kv",
          ("rl_training_config.max_seq_tokens_per_device=8192",),
          {
              "pack_pad_position": "start",
              "maxtext_extra_config": {"sa_block_kv": True},
          },
          "sa_block_kv",
      ),
      (
          "zero_segment_alignment_boundary",
          ("rl_training_config.max_seq_tokens_per_device=8192",),
          {"segment_alignment_boundary": 0},
          "segment_alignment_boundary",
      ),
  )
  def test_batch_config_rejects_invalid_pack_padding(
      self, overrides, mutations, regex
  ):
    hp = _config(*overrides)
    hp.config["dist_training_config"].update(mutations)
    with self.assertRaisesRegex(ValueError, regex):
      orchestrator.build_batch_config(hp, pad_id=0, eos_id=1)

  def test_batch_config_packed_len_follows_sequence_packing_budget(self):
    hp = _config("rl_training_config.max_seq_tokens_per_device=4096")
    config = orchestrator.build_batch_config(hp, pad_id=0, eos_id=1)
    self.assertEqual(config.max_seq_tokens_per_device, 4096)
    self.assertEqual(config.max_seq_token_per_tpu, 4096)

    hp_zero = _config("rl_training_config.max_seq_tokens_per_device=0")
    config_zero = orchestrator.build_batch_config(hp_zero, pad_id=0, eos_id=1)
    self.assertIsNone(config_zero.max_seq_tokens_per_device)
    self.assertIsNone(config_zero.max_seq_token_per_tpu)

  def test_batch_config_shards_over_trainer_data_parallel_axes(self):
    hp = _config(
        "actor_model_config.mesh.shape=(4,2,2)",
        "actor_model_config.mesh.axis_names=('fsdp','tp','expert')",
    )
    config = orchestrator.build_batch_config(hp, pad_id=0, eos_id=1)
    self.assertEqual(config.num_data_shards, 8)

  def test_packing_on_an_unsharded_trainer_packs_one_row_per_batch(self):
    # A TP-only trainer mesh has one data shard. Without `num_data_shards`, the
    # assembler would pack `train_micro_batch_size` rows per batch instead.
    config = orchestrator.build_batch_config(
        _config(
            "actor_model_config.mesh.shape=(1,4)",
            "rl_training_config.train_micro_batch_size=4",
            "rl_training_config.max_seq_token_per_tpu=4096",
        ),
        pad_id=0,
        eos_id=1,
    )
    self.assertEqual(config.num_data_shards, 1)
    assembler = batch_assembly.create_batch_assembler(
        num_generations=8, batch_config=config
    )
    assert isinstance(assembler, batch_assembly.SequencePackedBatchAssembler)
    self.assertEqual(assembler.batch_size, 1)

  def test_metrics_logging_options(self):
    options = orchestrator.build_metrics_logging_options(
        _config(
            "rl_training_config.metrics_logging_options.log_dir=/tmp/metrics",
            "rl_training_config.metrics_logging_options.project_name=proj",
            "batch_size=8",
        )
    )
    assert isinstance(options, metrics_logger_lib.MetricsLoggerOptions)
    self.assertEqual(options.log_dir, "/tmp/metrics")
    self.assertEqual(options.project_name, "proj")
    self.assertEqual(options.backend_kwargs, {})
    logged = options.run_config
    assert isinstance(logged, dict)  # Narrows the type for pytype.
    self.assertEqual(logged["batch_size"], 8)
    rl_train = logged["rl_training_config"]
    assert isinstance(rl_train, dict)
    self.assertEqual(rl_train["mini_batch_size"], 8)

  def test_metrics_logging_options_preserves_backend_kwargs_and_sets_run_config(
      self,
  ):
    hp = _config(
        "rl_training_config.metrics_logging_options.log_dir=/tmp/metrics",
        "batch_size=8",
        "rl_training_config.metrics_logging_options.backend_kwargs.wandb.entity=wandb-team",
        "rl_training_config.metrics_logging_options.backend_kwargs.my_plugin.entity=team",
        "rl_training_config.metrics_logging_options.backend_kwargs.empty_plugin={}",
        "rl_training_config.metrics_logging_options.backend_kwargs.tensorboard.flush_interval_s=10.0",
    )
    options = orchestrator.build_metrics_logging_options(hp)
    assert isinstance(options, metrics_logger_lib.MetricsLoggerOptions)

    self.assertEqual(options.backend_kwargs["wandb"], {"entity": "wandb-team"})
    self.assertEqual(options.backend_kwargs["my_plugin"], {"entity": "team"})
    self.assertEqual(options.backend_kwargs["empty_plugin"], {})
    self.assertEqual(
        options.backend_kwargs["tensorboard"], {"flush_interval_s": 10.0}
    )
    assert isinstance(options.run_config, dict)
    self.assertEqual(options.run_config["batch_size"], 8)

  def test_metrics_logging_options_preserves_none_disable_signals(self):
    hp = _config(
        "rl_training_config.metrics_logging_options.log_dir=/tmp/metrics",
        "batch_size=8",
        "rl_training_config.metrics_logging_options.backend_kwargs.wandb=null",
        "rl_training_config.metrics_logging_options.backend_kwargs.tensorboard=null",
        "rl_training_config.metrics_logging_options.backend_kwargs.clu=null",
        "rl_training_config.metrics_logging_options.backend_kwargs.disabled_plugin=null",
        "rl_training_config.metrics_logging_options.backend_kwargs.my_plugin={}",
    )
    options = orchestrator.build_metrics_logging_options(hp)
    assert isinstance(options, metrics_logger_lib.MetricsLoggerOptions)
    self.assertIsNone(options.backend_kwargs["wandb"])
    self.assertIsNone(options.backend_kwargs["tensorboard"])
    self.assertIsNone(options.backend_kwargs["clu"])
    self.assertIsNone(options.backend_kwargs["disabled_plugin"])
    self.assertEqual(options.backend_kwargs["my_plugin"], {})
    assert isinstance(options.run_config, dict)
    self.assertEqual(options.run_config["batch_size"], 8)

  def test_metrics_logging_options_create_backends_forwards_run_config(self):
    hp_default = _config(
        "rl_training_config.metrics_logging_options.log_dir=/tmp/metrics",
        "batch_size=8",
    )
    opts_default = orchestrator.build_metrics_logging_options(hp_default)
    assert isinstance(opts_default, metrics_logger_lib.MetricsLoggerOptions)

    hp_wandb_disabled = _config(
        "rl_training_config.metrics_logging_options.log_dir=/tmp/metrics",
        "batch_size=8",
        "rl_training_config.metrics_logging_options.backend_kwargs.wandb=null",
        "rl_training_config.metrics_logging_options.backend_kwargs.my_plugin={}",
    )
    opts_wandb_disabled = orchestrator.build_metrics_logging_options(
        hp_wandb_disabled
    )
    assert isinstance(
        opts_wandb_disabled, metrics_logger_lib.MetricsLoggerOptions
    )

    plugin_backend = mock.Mock()
    plugin_factory = mock.Mock(return_value=plugin_backend)
    fake_ep = mock.Mock(spec=importlib.metadata.EntryPoint)
    fake_ep.name = "my_plugin"
    fake_ep.load.return_value = plugin_factory

    with (
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(
            metrics_logger_lib.env_utils, "is_internal_env", return_value=False
        ),
        mock.patch.object(metrics_logger_lib, "TensorboardBackend"),
        mock.patch.object(metrics_logger_lib, "WandbBackend") as mock_wandb,
        mock.patch.object(
            importlib.metadata, "entry_points", return_value=[fake_ep]
        ) as mock_entry_points,
    ):
      opts_default.create_backends()
      mock_wandb.assert_called_once_with(
          project="tunix-rl", name="", config=opts_default.run_config
      )
      mock_entry_points.assert_not_called()

      mock_wandb.reset_mock()
      backends = opts_wandb_disabled.create_backends()
      mock_wandb.assert_not_called()
      mock_entry_points.assert_called_once_with(
          group=metrics_logger_lib.METRICS_BACKEND_ENTRY_POINT_GROUP
      )
      plugin_factory.assert_called_once_with(opts_wandb_disabled)
      self.assertIn(plugin_backend, backends)

  def test_metrics_logging_options_normalizes_null_backend_kwargs(self):
    hp = _config(
        "rl_training_config.metrics_logging_options.log_dir=/tmp/metrics",
        "rl_training_config.metrics_logging_options.backend_kwargs=null",
    )
    options = orchestrator.build_metrics_logging_options(hp)
    assert isinstance(options, metrics_logger_lib.MetricsLoggerOptions)
    self.assertEqual(options.backend_kwargs, {})
    assert isinstance(options.run_config, dict)
    self.assertIn("batch_size", options.run_config)

  def test_metrics_logging_options_rejects_non_mapping_top_level_backend_kwargs(
      self,
  ):
    hp = _config(
        "rl_training_config.metrics_logging_options.log_dir=/tmp/metrics",
        "rl_training_config.metrics_logging_options.backend_kwargs=not-a-mapping",
    )
    with self.assertRaisesRegex(
        TypeError,
        r"metrics_logging_options\.backend_kwargs must be a mapping or null,"
        r" got str\.",
    ):
      orchestrator.build_metrics_logging_options(hp)

  def test_metrics_logging_options_rejects_non_mapping_backend_kwargs_entries(
      self,
  ):
    for key in ("wandb", "tensorboard", "clu", "my_plugin"):
      with self.subTest(key=key):
        hp = _config(
            "rl_training_config.metrics_logging_options.log_dir=/tmp/metrics",
            f"rl_training_config.metrics_logging_options.backend_kwargs.{key}=not-a-mapping",
        )
        with self.assertRaisesRegex(
            TypeError,
            rf"backend_kwargs\['{key}'\] must be a mapping or null, got str\.",
        ):
          orchestrator.build_metrics_logging_options(hp)

  def test_base_weight_sync_timeouts_match_coordinator_defaults(self):
    # `episode_timeout=600` derives the default `PhaseTimeouts`, and the
    # explicit 1800s RPC deadline covers them.
    phase_timeouts, rpc_timeout_s = orchestrator.resolve_weight_sync_timeouts(
        _config()
    )
    self.assertEqual(phase_timeouts, weight_sync_coordinator.PhaseTimeouts())
    self.assertEqual(rpc_timeout_s, 1800.0)

  def test_resolve_weight_sync_timeouts_derives_null_rpc_timeout(self):
    phase_timeouts, rpc_timeout_s = orchestrator.resolve_weight_sync_timeouts(
        _config(
            "cluster_config.rpc_timeout_s=null",
            "agentic_grpo_config.episode_timeout=600",
        )
    )
    expected = weight_sync_coordinator.PhaseTimeouts.for_drain_timeout(
        timeouts.drain_timeout_for(600)
    )
    self.assertEqual(phase_timeouts, expected)
    self.assertEqual(
        rpc_timeout_s,
        max(orchestrator.MIN_DERIVED_RPC_TIMEOUT_S, expected.max_rpc_phase_s()),
    )

    phase_timeouts, rpc_timeout_s = orchestrator.resolve_weight_sync_timeouts(
        _config(
            "cluster_config.rpc_timeout_s=null",
            "agentic_grpo_config.episode_timeout=1800",
        )
    )
    self.assertGreater(phase_timeouts.pre, 1800.0)
    self.assertEqual(rpc_timeout_s, phase_timeouts.max_rpc_phase_s())

  def test_resolve_weight_sync_timeouts_validates_explicit_rpc_timeout(self):
    with self.assertRaisesRegex(ValueError, "rpc_timeout_s"):
      orchestrator.resolve_weight_sync_timeouts(
          _config(
              "cluster_config.rpc_timeout_s=1800",
              "agentic_grpo_config.episode_timeout=1800",
          )
      )
    for bad_rpc in ("0", "-1"):
      with self.subTest(rpc_timeout_s=bad_rpc):
        with self.assertRaisesRegex(ValueError, "rpc_timeout_s"):
          orchestrator.resolve_weight_sync_timeouts(
              _config(f"cluster_config.rpc_timeout_s={bad_rpc}")
          )
    _, rpc_timeout_s = orchestrator.resolve_weight_sync_timeouts(
        _config(
            "cluster_config.rpc_timeout_s=99999",
            "agentic_grpo_config.episode_timeout=600",
        )
    )
    self.assertEqual(rpc_timeout_s, 99999.0)

  def test_required_workers_adds_reference_only_for_kl_penalty(self):
    role = datatypes.Role
    self.assertEqual(
        orchestrator.required_workers(_config("agentic_grpo_config.beta=0.04")),
        {role.ACTOR: 1, role.ROLLOUT: 1, role.REFERENCE: 1},
    )
    self.assertEqual(
        orchestrator.required_workers(_config()),
        {role.ACTOR: 1, role.ROLLOUT: 1, role.REFERENCE: 0},
    )

  def test_required_workers_waits_for_every_rollout_replica(self):
    role = datatypes.Role
    for target_overrides in (
        ("cluster_config.target=k8s",),
        (
            "cluster_config.target=external",
            "cluster_config.artifact_root=/artifacts/run",
        ),
    ):
      with self.subTest(target=target_overrides[0]):
        hp = _config(
            *target_overrides,
            "agentic_grpo_config.beta=0.0",
            "cluster_config.rollout_replicas=3",
        )
        self.assertEqual(
            orchestrator.required_workers(hp),
            {role.ACTOR: 1, role.ROLLOUT: 3, role.REFERENCE: 0},
        )

  def test_required_workers_uses_startup_min_rollout_replicas_when_set(self):
    role = datatypes.Role
    for target_overrides in (
        ("cluster_config.target=k8s",),
        (
            "cluster_config.target=external",
            "cluster_config.artifact_root=/artifacts/run",
        ),
    ):
      with self.subTest(target=target_overrides[0]):
        hp = _config(
            *target_overrides,
            "agentic_grpo_config.beta=0.0",
            "cluster_config.rollout_replicas=4",
            "cluster_config.startup_min_rollout_replicas=2",
        )
        self.assertEqual(
            orchestrator.required_workers(hp),
            {role.ACTOR: 1, role.ROLLOUT: 2, role.REFERENCE: 0},
        )


class LoadPromptItemsTest(absltest.TestCase):

  def _data_module(
      self, source: str = _DATA_MODULE, name: str = "task_data"
  ) -> str:
    return self.create_tempfile(f"{name}.py", content=source).full_path

  def test_maps_records_and_repeats(self):
    hp = _config(
        f"data_module={self._data_module()}",
        "task_name=gsm8k",
        "data_config.num_records=3",
        "agentic_grpo_config.max_turns=3",
    )
    items = orchestrator.load_prompt_items(hp)
    # Repeats indefinitely; `StandardRLProgram` stops after `max_steps`.
    self.assertLen(items, sys.maxsize)
    self.assertEqual(
        [_prompt(items, i) for i in range(5)],
        ["train-0", "train-1", "train-2", "train-0", "train-1"],
    )
    # `StandardRLProgram` stamps `prompt_id` and `max_response_length`.
    self.assertEqual(
        items[3],
        {
            "prompt": "train-0",
            "task_name": "gsm8k",
            "max_turns": 3,
            "metadata": {"env_config": {"seed": 42}},
        },
    )

  def test_reshuffles_each_epoch(self):
    data_module = self._data_module(
        "import grain\n\n"
        "def create_dataset(split, shuffle, seed):\n"
        "  del split, shuffle\n"
        "  records = [{'prompt': str(i)} for i in range(8)]\n"
        "  return grain.MapDataset.source(records).shuffle(seed=seed)\n"
    )
    items = orchestrator.load_prompt_items(
        _config(f"data_module={data_module}", "task_name=gsm8k")
    )
    first_epoch = [_prompt(items, i) for i in range(8)]
    second_epoch = [_prompt(items, i) for i in range(8, 16)]
    self.assertCountEqual(first_epoch, [str(i) for i in range(8)])
    self.assertCountEqual(second_epoch, first_epoch)
    self.assertNotEqual(second_epoch, first_epoch)

  def test_requires_data_module(self):
    with self.assertRaisesRegex(ValueError, "data_module must name"):
      orchestrator.load_prompt_items(_config())

  def test_requires_grain_map_dataset(self):
    for i, returned in enumerate(
        ("[{'prompt': 'q'}]", "iter([{'prompt': 'q'}])")
    ):
      with self.subTest(returned=returned):
        data_module = self._data_module(
            "def create_dataset(**kwargs):\n  del kwargs\n  return"
            f" {returned}\n",
            name=f"data_{i}",
        )
        with self.assertRaisesRegex(
            TypeError, "must return a grain.MapDataset"
        ):
          orchestrator.load_prompt_items(_config(f"data_module={data_module}"))

  def test_rejects_empty_dataset(self):
    hp = _config(
        f"data_module={self._data_module()}", "data_config.num_records=0"
    )
    with self.assertRaisesRegex(ValueError, "empty dataset"):
      orchestrator.load_prompt_items(hp)

  def test_rejects_malformed_first_record_before_iteration(self):
    for i, (records, error, regex) in enumerate((
        # `tunix.cli` data modules emit flat columns, which this path would
        # drop.
        (
            "[{'prompts': 'q', 'answer': 'a'}]",
            ValueError,
            r"unexpected keys \['answer', 'prompts'\]",
        ),
        (
            "[{'prompt': 'q', 'generation_kwargs': {}}]",
            ValueError,
            r"unexpected keys \['generation_kwargs'\]",
        ),
        ("[{'metadata': {}}]", ValueError, "no 'prompt'"),
        ("['q']", TypeError, "must be mappings, got str"),
        ("[{'prompt': 'q', 'metadata': 'x'}]", TypeError, "'metadata' must be"),
        (
            "[{'prompt': 'q', 'metadata': {'episode_timeout': 5}}]",
            ValueError,
            r"\['episode_timeout'\]",
        ),
        (
            "[{'prompt': 'q', 'task_name': 123}]",
            TypeError,
            "'task_name' must be a str",
        ),
        (
            "[{'prompt': 'q', 'task_name': ''}]",
            ValueError,
            "'task_name' must be non-empty",
        ),
        (
            "[{'prompt': 'q', 'task_name': '   '}]",
            ValueError,
            "'task_name' must be non-empty",
        ),
    )):
      with self.subTest(records=records):
        data_module = self._data_module(
            _records_module(records), name=f"data_{i}"
        )
        with self.assertRaisesRegex(error, regex):
          orchestrator.load_prompt_items(
              _config(f"data_module={data_module}", "task_name=gsm8k")
          )

  def test_checks_later_records_as_they_are_read(self):
    data_module = self._data_module(
        _records_module("[{'prompt': 'q0'}, {'prompts': 'q1'}]")
    )
    items = orchestrator.load_prompt_items(
        _config(f"data_module={data_module}", "task_name=gsm8k")
    )
    self.assertEqual(_prompt(items, 0), "q0")
    with self.assertRaisesRegex(ValueError, "unexpected keys"):
      _ = items[1]

  def test_forwards_record_task_name_and_falls_back_to_config_task_name(self):
    data_module = self._data_module(
        _records_module(
            "[{'prompt': 'q0', 'task_name': 'deepswe'}, {'prompt': 'q1'}]"
        ),
        name="multi_task_data",
    )
    items = orchestrator.load_prompt_items(
        _config(f"data_module={data_module}", "task_name=gsm8k")
    )
    first_item = items[0]
    second_item = items[1]
    assert first_item is not None
    assert second_item is not None
    self.assertEqual(first_item["task_name"], "deepswe")
    self.assertEqual(second_item["task_name"], "gsm8k")

    # When every record provides `task_name`, config `task_name` can stay unset.
    labeled_module = self._data_module(
        _records_module("[{'prompt': 'q0', 'task_name': 'deepswe'}]"),
        name="labeled_data",
    )
    labeled_items = orchestrator.load_prompt_items(
        _config(f"data_module={labeled_module}")
    )
    labeled_first = labeled_items[0]
    assert labeled_first is not None
    self.assertEqual(labeled_first["task_name"], "deepswe")

  def test_requires_task_name_when_record_omits_task_name(self):
    data_module = self._data_module(
        _records_module("[{'prompt': 'q0'}]"),
        name="unlabeled_data",
    )
    for task_override in ("task_name=", "task_name='   '"):
      with self.subTest(task_override=task_override):
        with self.assertRaisesRegex(ValueError, "task_name must be non-empty"):
          orchestrator.load_prompt_items(
              _config(f"data_module={data_module}", task_override)
          )


class EvaluationTest(absltest.TestCase):

  def test_required_workers_are_the_rollout_workers_alone(self):
    role = datatypes.Role
    hp = _config(
        "run_mode=eval",
        # In training, the KL penalty needs a reference worker.
        "agentic_grpo_config.beta=0.04",
        "cluster_config.target=k8s",
        "cluster_config.rollout_replicas=3",
    )

    self.assertEqual(
        orchestrator.required_workers(hp),
        {role.ACTOR: 0, role.ROLLOUT: 3, role.REFERENCE: 0},
    )

  def test_eval_prompt_items_are_one_pass_over_the_eval_dataset(self):
    data_module = self.create_tempfile(
        "task_data.py", content=_DATA_MODULE
    ).full_path
    hp = _config(
        "run_mode=eval",
        f"data_module={data_module}",
        "task_name=gsm8k",
        "data_config.num_records=3",
        "eval_config.data_config.split=test",
        "eval_config.data_config.num_records=2",
    )

    items = orchestrator.load_eval_prompt_items(hp)

    self.assertEqual(
        [_prompt(items, i) for i in range(len(items))], ["test-0", "test-1"]
    )
    # The training dataset keeps `data_config`.
    self.assertEqual(_prompt(orchestrator.load_prompt_items(hp), 2), "train-2")

  def _build_eval_program(self, *overrides: str) -> eval_program.EvalProgram:
    """Builds the program of an evaluation that logs to a temporary dir."""
    hp = _config(
        "run_mode=eval",
        f"cluster_config.artifact_root={self.create_tempdir().full_path}",
        *overrides,
    )
    program = orchestrator.build_eval_program(
        hp,
        reward_fns=hp.obtain_reward_fn(),
        prompt_items=[{"prompt": "question"}],
        metrics_logging_options=orchestrator.build_metrics_logging_options(hp),
    )
    self.addCleanup(program.close)
    return program

  def test_build_eval_program_takes_its_settings_from_the_config(self):
    program = self._build_eval_program(
        "eval_config.attempts_per_prompt=4",
        "eval_config.temperature=0.7",
        "eval_config.fail_on_failed_attempts=false",
        "agentic_grpo_config.max_concurrency=16",
        # A local run starts one rollout replica; K8s starts several.
        "cluster_config.target=k8s",
        "cluster_config.rollout_replicas=2",
        "rollout_config.total_generation_steps=128",
    )

    self.assertEqual(
        program.config,
        eval_program.EvalConfig(
            attempts_per_prompt=4,
            # `max_concurrency` attempts on each of the two rollout workers.
            max_in_flight_attempts=32,
            max_response_length=128,
        ),
    )
    self.assertFalse(program.fail_on_failed_attempts)
    # Without a checkpoint, the result is logged at step 0.
    self.assertEqual(program.step, 0)
    self.assertIsNotNone(program.trajectory_logger)

  def test_build_eval_program_logs_at_the_checkpoint_step(self):
    program = self._build_eval_program(
        "model_config.model_source=maxtext",
        "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
        "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
        "weight_sync_config.mode=raiden",
        "eval_config.checkpoint_dir=/runs/1/checkpoints",
        "eval_config.checkpoint_step=20",
    )

    self.assertEqual(program.step, 20)

  def test_build_eval_program_follows_the_trajectory_logging_settings(self):
    program = self._build_eval_program(
        "dist_training_config.trajectory_logging=false"
    )

    self.assertIsNone(program.trajectory_logger)

  def test_build_eval_program_keeps_the_signal_handlers(self):
    handler = signal.getsignal(signal.SIGTERM)

    self._build_eval_program()

    self.assertIs(signal.getsignal(signal.SIGTERM), handler)


class LoadPromptItemsContextTest(absltest.TestCase):

  def _data_module(self, **attrs: object) -> str:
    """Registers a dotted `data_module` with `attrs`; returns its name."""
    module = types.ModuleType("fake_task_data")
    module.__dict__.update(attrs)
    self.enter_context(mock.patch.dict(sys.modules, {"fake_task_data": module}))
    return "fake_task_data"

  def test_finds_the_data_modules_optional_context(self):
    def prompt_items_context(hp, prompt_items):
      del hp
      return contextlib.nullcontext(prompt_items)

    self.assertIsNone(
        orchestrator.load_prompt_items_context(
            _config(f"data_module={self._data_module()}")
        )
    )
    name = self._data_module(prompt_items_context=prompt_items_context)
    with self.assertLogs(level="INFO") as logs:
      loaded = orchestrator.load_prompt_items_context(
          _config(f"data_module={name}:create_dataset('a:b')")
      )
    self.assertIs(loaded, prompt_items_context)
    self.assertTrue(
        any(
            f"Wrapping the prompt items with {name}.prompt_items_context."
            in msg
            for msg in logs.output
        ),
        msg=logs.output,
    )

  def test_file_path_data_modules_reject_context_and_ignore_plain_files(self):
    plain = self.create_tempfile(
        "job:0/task_data.py", content="def create_dataset():\n  return []\n"
    ).full_path
    for spec in (plain, f"{plain}:create_dataset(n=1)"):
      self.assertIsNone(
          orchestrator.load_prompt_items_context(_config(f"data_module={spec}"))
      )

    for filename, src in (
        ("def_ctx.py", "def prompt_items_context(hp, items):\n  return hp\n"),
        ("import_ctx.py", "from pkg import prompt_items_context\n"),
    ):
      path = self.create_tempfile(filename, content=src).full_path
      for spec in (path, f"{path}:create_dataset"):
        with self.assertRaisesRegex(ValueError, "dotted Python module name"):
          orchestrator.load_prompt_items_context(_config(f"data_module={spec}"))

  def test_non_callable_context_fails_loud(self):
    name = self._data_module(prompt_items_context=3)
    with self.assertRaisesRegex(TypeError, "int, which is not callable"):
      orchestrator.load_prompt_items_context(_config(f"data_module={name}"))


def _vocab_tokenizer() -> mock.Mock:
  tokenizer = mock.Mock()
  tokenizer.get_vocab.return_value = {"a": 0, "b": 1}
  return tokenizer


class BuildOPDTest(absltest.TestCase):

  def test_disabled_or_zero_coefficient_builds_no_teacher(self):
    zero_coefficient = (
        "opd_config.enabled=true",
        "opd_config.coefficient=0.0",
        "opd_config.task_reward_coefficient=1.0",
        "opd_config.teacher_urls.default=http://teacher:8000",
        "opd_config.teacher_urls.math=http://math:8000",
    )
    with mock.patch.object(
        teacher, "TeacherScorerClient", autospec=True
    ) as scorer_cls:
      disabled = orchestrator.build_opd(_config(), mock.Mock())
      task_only = orchestrator.build_opd(
          _config(*zero_coefficient), mock.Mock()
      )
    self.assertEqual(disabled, (None, {}))
    self.assertEqual(
        task_only,
        (
            on_policy.OnPolicyDistillationConfig(
                coefficient=0.0, task_reward_coefficient=1.0
            ),
            {},
        ),
    )
    scorer_cls.assert_not_called()

  def test_builds_teacher_scorer_for_configured_engine(self):
    student_tokenizer = _vocab_tokenizer()
    teacher_tokenizer = _vocab_tokenizer()
    hp = _config(
        "weight_sync_config.mode=raiden",
        "opd_config.enabled=true",
        "opd_config.coefficient=0.5",
        "opd_config.task_reward_coefficient=0.25",
        "opd_config.teacher_engine=vllm",
        "opd_config.teacher_urls.default=http://teacher:8000",
        "opd_config.teacher_tokenizer_path=/models/teacher",
    )
    with mock.patch.object(
        node_utils,
        "load_hf_tokenizer_from_path",
        autospec=True,
        return_value=teacher_tokenizer,
    ):
      opd_cfg, scorers = orchestrator.build_opd(hp, student_tokenizer)
    self.assertEqual(
        opd_cfg,
        on_policy.OnPolicyDistillationConfig(
            coefficient=0.5, task_reward_coefficient=0.25
        ),
    )
    self.assertEqual(list(scorers), ["default"])
    scorer_fn = scorers["default"]
    assert isinstance(scorer_fn, types.MethodType)
    scorer = scorer_fn.__self__
    self.assertIsInstance(scorer, teacher.TeacherScorerClient)
    self.assertIs(scorer.codec, teacher_engines.get_codec("vllm"))
    self.assertEqual(scorer.teacher_url, "http://teacher:8000/v1/completions")

  def test_builds_multiple_teacher_scorers_on_one_teacher_tokenizer(self):
    hp = _config(
        "weight_sync_config.mode=raiden",
        "opd_config.enabled=true",
        "opd_config.teacher_tokenizer_path=/models/teacher",
        "opd_config.teacher_urls.math=http://math:8000",
        "opd_config.teacher_urls.code=http://code:8000/v1",
    )
    with mock.patch.object(
        node_utils,
        "load_hf_tokenizer_from_path",
        autospec=True,
        return_value=_vocab_tokenizer(),
    ) as load_tok:
      _, scorers = orchestrator.build_opd(hp, _vocab_tokenizer())
    load_tok.assert_called_once_with("/models/teacher")
    urls = {
        name: fn.__self__.teacher_url
        for name, fn in scorers.items()
        if isinstance(fn, types.MethodType)
        and isinstance(fn.__self__, teacher.TeacherScorerClient)
    }
    self.assertEqual(
        urls,
        {
            "math": "http://math:8000/v1/completions",
            "code": "http://code:8000/v1/completions",
        },
    )


_MAXTEXT_VLLM_RAIDEN_OVERRIDES = (
    "model_config.model_source=maxtext",
    "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
    "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
    "rollout_engine=vllm",
    "weight_sync_config.mode=raiden",
)


class ClusterTest(parameterized.TestCase):

  def _cluster(
      self, hp: resolve_config.DistHyperParameters
  ) -> cluster_orchestrator.ClusterOrchestrator:
    cluster = orchestrator.create_cluster(
        hp, weight_sync_timeouts=weight_sync_coordinator.PhaseTimeouts()
    )
    self.addCleanup(_close_keeping_workers, cluster)
    return cluster

  def test_create_cluster_forwards_settings(self):
    hp = _config("weight_sync_config.mode=in_memory")
    phase_timeouts = weight_sync_coordinator.PhaseTimeouts()
    with mock.patch.object(
        cluster_orchestrator,
        "ClusterOrchestrator",
        wraps=cluster_orchestrator.ClusterOrchestrator,
    ) as cluster_cls:
      cluster = orchestrator.create_cluster(
          hp, weight_sync_timeouts=phase_timeouts
      )
    self.addCleanup(_close_keeping_workers, cluster)
    cluster_cls.assert_called_once_with(
        weight_sync_mode="in_memory",
        trajectory_store_config=None,
        weight_sync_timeouts=phase_timeouts,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True, min_active_rollout_workers=1
        ),
        weight_sync_auto_h2d=True,
        weight_sync_delta_full_round_interval=None,
        weight_sync_align_trainer_sharding=False,
    )
    self.assertTrue(cluster.fault_tolerance_manager.config.enabled)
    # Workers register later, in `run_program`.
    self.assertEmpty(cluster.registry.infos())

    deferred_hp = _config(
        "weight_sync_config.mode=raiden",
        "weight_sync_config.raiden.auto_h2d=false",
    )
    with mock.patch.object(
        cluster_orchestrator,
        "ClusterOrchestrator",
        wraps=cluster_orchestrator.ClusterOrchestrator,
    ) as deferred_cluster_cls:
      deferred_cluster = orchestrator.create_cluster(
          deferred_hp, weight_sync_timeouts=phase_timeouts
      )
    self.addCleanup(_close_keeping_workers, deferred_cluster)
    deferred_cluster_cls.assert_called_once_with(
        weight_sync_mode="raiden",
        trajectory_store_config=None,
        weight_sync_timeouts=phase_timeouts,
        fault_tolerance_config=datatypes.FaultToleranceConfig(
            enabled=True, min_active_rollout_workers=1
        ),
        weight_sync_auto_h2d=False,
        weight_sync_delta_full_round_interval=None,
        weight_sync_align_trainer_sharding=False,
    )

    disabled_cluster = self._cluster(
        _config(
            "cluster_config.target=k8s",
            "agentic_grpo_config.beta=0.0",
            "cluster_config.rollout_replicas=4",
            "cluster_config.fault_tolerance.enabled=false",
            "cluster_config.fault_tolerance.max_task_retries=3",
            "cluster_config.fault_tolerance.poll_retry_budget_s=42.5",
            "cluster_config.fault_tolerance.min_active_rollout_workers=3",
            "cluster_config.fault_tolerance.min_active_rollout_grace_s=120",
        )
    )
    self.assertEqual(
        disabled_cluster.fault_tolerance_manager.config,
        datatypes.FaultToleranceConfig(
            enabled=False,
            max_task_retries=3,
            poll_retry_budget_s=42.5,
            min_active_rollout_workers=3,
            min_active_rollout_grace_s=120.0,
        ),
    )

    unguarded_cluster = self._cluster(
        _config("cluster_config.fault_tolerance.min_active_rollout_workers=0")
    )
    self.assertIsNone(
        unguarded_cluster.fault_tolerance_manager.config.min_active_rollout_workers
    )

  @parameterized.named_parameters(
      (
          "delta_only",
          (
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "cluster_config.local.trainer_pathways=true",
              "weight_sync_config.raiden.delta.full_round_interval=8",
          ),
          8,
          False,
      ),
      (
          "align_only",
          (
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "weight_sync_config.raiden.align_trainer_sharding_to_rollout=true",
          ),
          None,
          True,
      ),
      (
          "delta_and_align",
          (
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "cluster_config.local.trainer_pathways=true",
              "weight_sync_config.raiden.delta.full_round_interval=12",
              "weight_sync_config.raiden.align_trainer_sharding_to_rollout=true",
          ),
          12,
          True,
      ),
      (
          "eval_resets_both",
          (
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "rollout_engine=inprocess_vllm",
              "weight_sync_config.raiden.delta.full_round_interval=8",
              "weight_sync_config.raiden.align_trainer_sharding_to_rollout=true",
              "run_mode=eval",
              "eval_config.checkpoint_dir=/runs/1/checkpoints",
              "eval_config.checkpoint_step=20",
          ),
          None,
          False,
      ),
  )
  def test_create_cluster_forwards_delta_and_alignment_settings(
      self, overrides, expected_interval, expected_align
  ):
    phase_timeouts = weight_sync_coordinator.PhaseTimeouts()
    with mock.patch.object(
        cluster_orchestrator,
        "ClusterOrchestrator",
        wraps=cluster_orchestrator.ClusterOrchestrator,
    ) as cluster_cls:
      cluster = orchestrator.create_cluster(
          _config(*overrides), weight_sync_timeouts=phase_timeouts
      )
    self.addCleanup(_close_keeping_workers, cluster)
    kwargs = cluster_cls.call_args.kwargs
    self.assertEqual(
        kwargs["weight_sync_delta_full_round_interval"], expected_interval
    )
    self.assertEqual(
        kwargs["weight_sync_align_trainer_sharding"], expected_align
    )
    self.assertNotIn("weight_sync_replicate_max_bytes", kwargs)

  def test_wait_for_workers_registers_with_rpc_timeout(self):
    hp = _config("agentic_grpo_config.beta=0.0")
    sha = resolve_config.config_fingerprint(hp)
    cluster = self._cluster(hp)
    orchestrator.wait_for_workers(
        hp,
        cluster,
        _FakeDiscovery(["trainer", "rollout"], config_sha256=sha),
        rpc_timeout_s=42.0,
        config_sha256=sha,
    )
    self.assertEqual(
        [info.worker_id for info in cluster.registry.infos()],
        ["rollout-1", "trainer-0"],
    )
    (handle,) = cluster.registry.handles(datatypes.Role.ACTOR, statuses=None)
    assert isinstance(handle, remote_execution.GrpcRemoteActorHandle)
    self.assertEqual(handle._rpc_timeout_s, 42.0)  # pylint: disable=protected-access

  def test_wait_for_workers_waits_for_every_rollout_replica(self):
    hp = _config(
        "cluster_config.target=k8s",
        "agentic_grpo_config.beta=0.0",
        "cluster_config.rollout_replicas=2",
        "cluster_config.init_timeout_s=0.5",
    )

    def wait(
        service_types: Sequence[str],
    ) -> cluster_orchestrator.ClusterOrchestrator:
      cluster = self._cluster(hp)
      sha = resolve_config.config_fingerprint(hp)
      orchestrator.wait_for_workers(
          hp,
          cluster,
          _FakeDiscovery(service_types, config_sha256=sha),
          rpc_timeout_s=1.0,
          config_sha256=sha,
      )
      return cluster

    with self.assertRaisesRegex(
        TimeoutError,
        r"did not register within cluster_config.init_timeout_s=0\.5s\."
        r" Required: .*'rollout'>: 2.*, registered: .*'rollout'>: 1",
    ):
      wait(["trainer", "rollout"])
    cluster = wait(["trainer", "rollout", "rollout"])
    self.assertLen(
        cluster.registry.handles(datatypes.Role.ROLLOUT, statuses=None), 2
    )

  def test_wait_for_workers_unblocks_at_startup_min_rollout_replicas(self):
    hp = _config(
        "cluster_config.target=k8s",
        "agentic_grpo_config.beta=0.0",
        "cluster_config.rollout_replicas=3",
        "cluster_config.startup_min_rollout_replicas=1",
        "cluster_config.init_timeout_s=0.5",
    )
    sha = resolve_config.config_fingerprint(hp)

    empty_rollout_cluster = self._cluster(hp)
    with self.assertRaisesRegex(
        TimeoutError,
        r"did not register within cluster_config.init_timeout_s=0\.5s\."
        r" Required: .*'rollout'>: 1.*, registered: .*'rollout'>: 0",
    ):
      orchestrator.wait_for_workers(
          hp,
          empty_rollout_cluster,
          _FakeDiscovery(["trainer"], config_sha256=sha),
          rpc_timeout_s=1.0,
          config_sha256=sha,
      )

    cluster = self._cluster(hp)
    discovery = _FakeDiscovery(["trainer", "rollout"], config_sha256=sha)
    orchestrator.wait_for_workers(
        hp,
        cluster,
        discovery,
        rpc_timeout_s=1.0,
        config_sha256=sha,
    )
    self.assertLen(
        cluster.registry.handles(datatypes.Role.ROLLOUT, statuses=None), 1
    )
    # Slower initial replicas register after `wait_for_workers` returns and are
    # still config-checked by the live discovery callback.
    discovery.announce("rollout")
    self.assertLen(
        cluster.registry.handles(datatypes.Role.ROLLOUT, statuses=None), 2
    )
    with self.assertRaisesRegex(ValueError, "resolved a different config"):
      discovery.announce("rollout", config_sha256="0" * 64)

  def test_wait_for_workers_rejects_a_worker_with_another_config(self):
    hp = _config(
        "agentic_grpo_config.beta=0.0", "cluster_config.init_timeout_s=30"
    )
    sha = resolve_config.config_fingerprint(hp)
    other_sha = "0" * 64
    for discovery in (
        _FakeDiscovery(["trainer", "rollout"], config_sha256=other_sha),
        # Registered off the waiting thread, as discovery does: the wait
        # still raises the error, instead of timing out.
        _ThreadedDiscovery(["trainer", "rollout"], config_sha256=other_sha),
    ):
      with self.subTest(type(discovery).__name__):
        cluster = self._cluster(hp)
        with self.assertRaisesRegex(
            ValueError,
            "trainer worker 'trainer-0' at localhost resolved a different"
            f" config than the orchestrator \\(config_sha256 {other_sha} vs"
            f" {sha}\\)",
        ):
          orchestrator.wait_for_workers(
              hp, cluster, discovery, rpc_timeout_s=1.0, config_sha256=sha
          )
        self.assertEmpty(cluster.registry.infos())
    # A worker that sends no fingerprint is rejected too.
    with self.assertRaisesRegex(
        ValueError, "registered without a config_sha256"
    ):
      orchestrator.wait_for_workers(
          hp,
          self._cluster(hp),
          _FakeDiscovery(["trainer"], config_sha256=None),
          rpc_timeout_s=1.0,
          config_sha256=sha,
      )

  def test_wait_for_workers_waits_for_min_workers_when_given(self):
    hp = _config(
        "cluster_config.target=k8s",
        "agentic_grpo_config.beta=0.0",
        "cluster_config.rollout_replicas=3",
        "cluster_config.init_timeout_s=0.5",
    )
    sha = resolve_config.config_fingerprint(hp)
    with self.assertRaisesRegex(
        TimeoutError,
        r"did not register within cluster_config.init_timeout_s=0\.5s\."
        r" Required: \{[^,}]*'rollout'>: 2\},"
        r" registered: \{[^,}]*'rollout'>: 1\}",
    ):
      orchestrator.wait_for_workers(
          hp,
          self._cluster(hp),
          _FakeDiscovery(["rollout"], config_sha256=sha),
          rpc_timeout_s=1.0,
          config_sha256=sha,
          min_workers={datatypes.Role.ROLLOUT: 2},
      )

    cluster = self._cluster(hp)
    # No trainer registers and only 2 of 3 configured rollouts register, which
    # `required_workers(hp)` would keep waiting for.
    orchestrator.wait_for_workers(
        hp,
        cluster,
        _FakeDiscovery(["rollout", "rollout"], config_sha256=sha),
        rpc_timeout_s=1.0,
        config_sha256=sha,
        min_workers={datatypes.Role.ROLLOUT: 2},
    )
    self.assertLen(
        cluster.registry.handles(datatypes.Role.ROLLOUT, statuses=None), 2
    )

  def test_wait_for_workers_raises_a_rejection_even_past_the_deadline(self):
    hp = _config(
        "agentic_grpo_config.beta=0.0", "cluster_config.init_timeout_s=0.2"
    )
    sha = resolve_config.config_fingerprint(hp)
    discovery = _FakeDiscovery()
    cluster = self._cluster(hp)
    poll = cluster.registry.wait_for_workers

    def reject_during_last_poll(
        *, min_workers: dict[datatypes.Role | str, int], timeout: float | None
    ) -> None:
      # A worker with another config registers (on discovery's thread) while
      # the only poll waits; the poll then times out at the deadline.
      (register,) = on_register.call_args.args
      with self.assertRaises(ValueError):
        register(
            "localhost",
            0,
            pickle.dumps({
                "service_type": "trainer",
                "service_port": 50000,
                "worker_id": "trainer-0",
                node_utils.CONFIG_SHA256_METADATA_KEY: "0" * 64,
            }),
        )
      poll(min_workers=min_workers, timeout=timeout)

    with (
        mock.patch.object(
            discovery, "on_register", wraps=discovery.on_register
        ) as on_register,
        mock.patch.object(
            cluster.registry,
            "wait_for_workers",
            side_effect=reject_during_last_poll,
        ),
        self.assertRaisesRegex(ValueError, "resolved a different config"),
    ):
      orchestrator.wait_for_workers(
          hp, cluster, discovery, rpc_timeout_s=1.0, config_sha256=sha
      )

  def test_wait_for_workers_rejects_a_late_worker_with_another_config(self):
    hp = _config(
        "agentic_grpo_config.beta=0.0", "cluster_config.init_timeout_s=30"
    )
    sha = resolve_config.config_fingerprint(hp)
    discovery = _FakeDiscovery(["trainer", "rollout"], config_sha256=sha)
    cluster = self._cluster(hp)
    with mock.patch.object(
        discovery, "on_register", wraps=discovery.on_register
    ) as on_register:
      orchestrator.wait_for_workers(
          hp, cluster, discovery, rpc_timeout_s=1.0, config_sha256=sha
      )
    registered = cluster.registry.infos()
    # Discovery keeps calling the callback for workers that join later.
    (register,) = on_register.call_args.args
    late_worker = pickle.dumps({
        "service_type": "rollout",
        "service_port": 50009,
        "worker_id": "rollout-9",
        node_utils.CONFIG_SHA256_METADATA_KEY: "0" * 64,
    })
    with self.assertLogs(level="WARNING") as logs:
      with self.assertRaisesRegex(
          ValueError, "rollout worker 'rollout-9' at late-host resolved"
      ):
        register("late-host", 0, late_worker)
    self.assertIn("Rejected a worker registration", logs.output[0])
    self.assertEqual(cluster.registry.infos(), registered)

  def test_wait_for_workers_wires_registry_eviction_predicate(self):
    hp = _config(
        "agentic_grpo_config.beta=0.0", "cluster_config.init_timeout_s=30"
    )
    sha = resolve_config.config_fingerprint(hp)
    discovery = _FakeDiscovery(["trainer", "rollout"], config_sha256=sha)
    cluster = self._cluster(hp)
    orchestrator.wait_for_workers(
        hp, cluster, discovery, rpc_timeout_s=1.0, config_sha256=sha
    )
    self.assertIsNotNone(discovery.is_worker_evicted)
    assert discovery.is_worker_evicted is not None

    rollout_info = cluster.registry.info("rollout-1")
    rollout_handle = cluster.registry.handle("rollout-1")
    self.assertFalse(discovery.is_worker_evicted(rollout_info.instance_id))
    self.assertFalse(discovery.is_worker_evicted("inst-unknown"))

    self.assertEqual(
        cluster.registry.unregister_handle(rollout_handle), "rollout-1"
    )
    self.assertTrue(discovery.is_worker_evicted(rollout_info.instance_id))
    self.assertFalse(discovery.is_worker_evicted("inst-rejoined"))


class ProgramTest(absltest.TestCase):

  def _program_config(
      self, *overrides: str
  ) -> resolve_config.DistHyperParameters:
    """Returns a config whose metrics are logged to a temporary directory."""
    log_dir = self.create_tempdir().full_path
    return _config(
        f"rl_training_config.metrics_logging_options.log_dir={log_dir}",
        *overrides,
    )

  def _build_program(
      self,
      hp: resolve_config.DistHyperParameters,
      reward_fns: Sequence[reward_manager.RewardFn],
  ) -> rl_program.StandardRLProgram:
    return orchestrator.build_program(
        hp,
        algo_config=orchestrator.build_grpo_config(hp),
        reward_fns=reward_fns,
        pad_id=0,
        eos_id=1,
        prompt_items=grain.MapDataset.source([]),
        trajectory_store=None,
        metrics_logging_options=orchestrator.build_metrics_logging_options(hp),
    )

  def test_build_program(self):
    hp = self._program_config(
        "batch_size=4",
        "rl_training_config.mini_batch_size=2",
        "rl_training_config.max_steps=3",
        "agentic_grpo_config.num_generations=4",
        "agentic_grpo_config.off_policy_steps=1",
        "agentic_grpo_config.trajectory_group_order=prompt_arrival",
        "weight_sync_config.mode=in_memory",
        "dist_training_config.precompile_trainer=false",
        "vllm_config.return_routed_experts=true",
        "rollout_config.temperature=0.5",
    )
    program = self._build_program(hp, reward_fns=[])
    self.addCleanup(program.close)
    self.assertEqual(program.batch_size, 4)
    self.assertEqual(program.mini_batch_size, 2)
    self.assertEqual(program.num_generations, 4)
    self.assertEqual(program.max_steps, 3)
    self.assertEqual(program.max_staleness, 1)
    self.assertIsNone(program.max_version_span)
    self.assertEqual(program.group_order, rl_program.GroupOrder.PROMPT_ARRIVAL)
    self.assertTrue(program.sync_weights)
    self.assertFalse(program.precompile_trainer)
    self.assertTrue(program._rollout_returns_routed_experts)
    self.assertEqual(program.algo_config.temperature, 0.5)

    hp_span = self._program_config(
        "agentic_grpo_config.off_policy_steps=1",
        "agentic_grpo_config.max_version_span=2",
        "agentic_grpo_config.trajectory_group_order=trajectory_completion",
    )
    program_span = self._build_program(hp_span, reward_fns=[])
    self.addCleanup(program_span.close)
    self.assertEqual(program_span.max_version_span, 2)
    self.assertEqual(
        program_span.group_order, rl_program.GroupOrder.TRAJECTORY_COMPLETION
    )

  def test_trajectory_logs_follow_the_metrics_logging_options(self):
    artifact_root = self.create_tempdir().full_path
    # By default, the metrics and the trajectories go under the artifact root.
    hp = _config(f"cluster_config.artifact_root={artifact_root}")
    options = orchestrator.build_metrics_logging_options(hp)
    assert options is not None  # Narrows the type for pytype.
    self.assertEqual(options.log_dir, f"{artifact_root}/metrics")
    program = self._build_program(hp, reward_fns=[])
    self.addCleanup(program.close)
    self.assertIsNotNone(program.trajectory_logger)
    # Null metrics logging options log neither, ...
    no_metrics = (
        f"cluster_config.artifact_root={artifact_root}",
        "rl_training_config.metrics_logging_options=null",
    )
    hp = _config(*no_metrics)
    self.assertIsNone(orchestrator.build_metrics_logging_options(hp))
    program = self._build_program(hp, reward_fns=[])
    self.addCleanup(program.close)
    self.assertIsNone(program.trajectory_logger)
    # ... unless a trajectory directory is set.
    hp = _config(
        *no_metrics,
        f"dist_training_config.trajectory_log_dir={artifact_root}/trajectories",
    )
    program = self._build_program(hp, reward_fns=[])
    self.addCleanup(program.close)
    self.assertIsNotNone(program.trajectory_logger)

  def test_trajectory_logging_false_logs_no_trajectories(self):
    artifact_root = self.create_tempdir().full_path
    hp = _config(
        f"cluster_config.artifact_root={artifact_root}",
        "dist_training_config.trajectory_logging=false",
    )
    # The metrics are still logged, but not the trajectories.
    self.assertIsNotNone(orchestrator.build_metrics_logging_options(hp))
    program = self._build_program(hp, reward_fns=[])
    self.addCleanup(program.close)
    self.assertIsNone(program.trajectory_logger)

  def test_env_reward_mode_runs_without_reward_functions(self):
    hp = self._program_config()
    # The base config sets no orchestrator-side reward functions.
    self.assertEqual(hp.obtain_reward_fn(), [])
    program = self._build_program(hp, reward_fns=hp.obtain_reward_fn())
    self.addCleanup(program.close)
    rewards = program.reward_manager(
        prompts=["p", "p"],
        completions=["a", "bbb"],
        trajectory_rewards=[1.0, 0.0],
    )["rewards"]
    self.assertEqual(list(rewards), [1.0, 0.0])

  def test_reward_fn_mode_scores_with_reward_functions(self):
    reward_module = self.create_tempfile(
        "task_rewards.py", content=_REWARD_MODULE
    )
    hp = self._program_config(
        "agentic_grpo_config.reward_mode=reward_fn",
        f"reward_functions=['{reward_module.full_path}']",
    )
    program = self._build_program(hp, reward_fns=hp.obtain_reward_fn())
    self.addCleanup(program.close)
    rewards = program.reward_manager(
        prompts=["p", "p"], completions=["a", "bbb"]
    )["rewards"]
    self.assertEqual(list(rewards), [1.0, 3.0])

  def _run_program(
      self,
      cluster: _FakeCluster,
      service_types: Sequence[str],
      *overrides: str,
  ) -> tuple[rl_program.StandardRLProgram, mock.MagicMock]:
    """Runs a real program on `cluster`; returns it and its `close` spy."""
    hp = self._program_config("agentic_grpo_config.beta=0.0", *overrides)
    sha = resolve_config.config_fingerprint(hp)
    program = self._build_program(hp, reward_fns=[])
    self.addCleanup(_close_keeping_workers, cluster)
    with mock.patch.object(program, "close", wraps=program.close) as close:
      try:
        self.assertIsNone(
            orchestrator.run_program(
                hp,
                cluster,
                program,
                discovery=_FakeDiscovery(service_types, config_sha256=sha),
                rpc_timeout_s=1.0,
                config_sha256=sha,
            )
        )
      finally:
        close.assert_called_once()
    return program, close

  def test_run_program_waits_brings_up_and_runs(self):
    cluster = _FakeCluster()
    program, _ = self._run_program(cluster, ["trainer", "rollout"])
    self.assertLen(cluster.registry.infos(), 2)
    # The caller tears the cluster down (`managed_cluster_teardown`).
    self.assertEqual(cluster.calls, ["bring_up_workers", "run"])
    expected_setup = program.trainer_setup()
    got_setup = cluster.brought_up_trainer_setup
    self.assertIsNotNone(got_setup)
    assert got_setup is not None
    self.assertEqual(got_setup, expected_setup)
    self.assertIs(
        type(got_setup.compile_dummy), type(expected_setup.compile_dummy)
    )
    self.assertEqual(cluster.programs, [program])
    # `StandardRLProgram` stops after its own `max_steps`.
    self.assertEqual(cluster.run_kwargs, {"bring_up": False})

  def test_run_program_closes_program_when_workers_do_not_register(self):
    cluster = _FakeCluster()
    with self.assertRaises(TimeoutError):
      self._run_program(cluster, [], "cluster_config.init_timeout_s=0.1")
    self.assertEmpty(cluster.calls)

  def test_run_program_closes_program_on_failure(self):
    cluster = _FakeCluster(run_error=RuntimeError("worker lost"))
    with self.assertRaisesRegex(RuntimeError, "worker lost"):
      self._run_program(cluster, ["trainer", "rollout"])
    self.assertEqual(cluster.calls, ["bring_up_workers", "run"])


class MainTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # `main` defaults an unset JAX platform to CPU.
    self.addCleanup(
        jax.config.update, "jax_platforms", jax.config.jax_platforms
    )
    jax.config.update("jax_platforms", None)

  def test_base_config_selects_this_orchestrator(self):
    roles = _config().config_mapping("cluster_config")["roles"]
    main_path = roles["orchestrator"]["main"]
    module_name, attr = main_path.rsplit(".", 1)
    self.assertIs(
        getattr(importlib.import_module(module_name), attr), orchestrator.main
    )

  def test_requires_discovery_context(self):
    with self.assertRaisesRegex(RuntimeError, "discovery"):
      orchestrator.main([], None)

  def _recipe(self) -> str:
    """Writes a task recipe with its data and reward modules; returns its path."""
    tmp_dir = self.create_tempdir()
    data_module = tmp_dir.create_file("task_data.py", content=_DATA_MODULE)
    reward_module = tmp_dir.create_file(
        "task_rewards.py", content=_REWARD_MODULE
    )
    return tmp_dir.create_file(
        "recipe.yaml",
        content=f"""\
data_module: "{data_module.full_path}"
task_name: "gsm8k"
registry_module: "task_registry"
env_class_path: "gsm8kenv"
agent_class_path: "gsm8kagent"
data_config:
  num_records: 3
reward_functions:
  - "{reward_module.full_path}"
agentic_grpo_config:
  beta: 0.0
  reward_mode: "reward_fn"
rl_training_config:
  metrics_logging_options:
    log_dir: "{tmp_dir.mkdir('metrics').full_path}"
""",
    ).full_path

  def test_runs_configured_task(self):
    argv = [
        f"override_config_file={self._recipe()}",
        "cluster_config.run_id=run_1",
    ]
    # The workers resolved the same config as the orchestrator.
    sha = resolve_config.config_fingerprint(resolve_config.initialize(argv))
    discovery = _FakeDiscovery(["trainer", "rollout"], config_sha256=sha)
    cluster = _FakeCluster()
    with (
        mock.patch.object(
            node_utils,
            "load_hf_tokenizer",
            return_value=_FakeTokenizer(pad_token_id=3, eos_token_id=7),
        ),
        mock.patch.object(
            orchestrator, "create_cluster", return_value=cluster
        ) as create_cluster,
        mock.patch.object(
            orchestrator,
            "wait_for_workers",
            wraps=orchestrator.wait_for_workers,
        ) as wait_for_workers,
        mock.patch.object(
            otel_setup, "setup_metrics", return_value=True
        ) as setup_metrics,
        mock.patch.object(otel_setup, "shutdown_metrics") as shutdown_metrics,
    ):
      orchestrator.main(argv, _FakeProcessContext(discovery))

    shutdown_metrics.assert_called_once_with()

    setup_metrics.assert_called_once_with(
        service_name="tunix-orchestrator",
        endpoint="",
        export_interval_ms=otel_setup.DEFAULT_EXPORT_INTERVAL_MS,
        export_timeout_s=otel_setup.DEFAULT_EXPORT_TIMEOUT_S,
        resource_attributes={
            "tunix.role": "orchestrator",
            "tunix.run_id": "run_1",
        },
        export_dir="",
        jsonl_flush_interval_ms=otel_setup.DEFAULT_JSONL_FLUSH_INTERVAL_MS,
    )

    self.assertEqual(jax.config.jax_platforms, "cpu")
    _, create_kwargs = create_cluster.call_args
    self.assertEqual(
        create_kwargs,
        {"weight_sync_timeouts": weight_sync_coordinator.PhaseTimeouts()},
    )
    (_, cluster_arg, discovery_arg), wait_kwargs = wait_for_workers.call_args
    self.assertIs(cluster_arg, cluster)
    self.assertIs(discovery_arg, discovery)
    self.assertEqual(
        wait_kwargs, {"rpc_timeout_s": 1800.0, "config_sha256": sha}
    )
    self.assertEqual(
        cluster.calls, ["bring_up_workers", "run", "shutdown", "monitor.close"]
    )
    (program,) = cluster.programs
    assert isinstance(program, rl_program.StandardRLProgram)
    self.assertEqual(program.batch_config.pad_id, 3)
    self.assertEqual(program.batch_config.eos_id, 7)
    self.assertEqual(program.algo_config.reward_mode, "reward_fn")
    # Scores with the `reward_functions` module.
    rewards = program.reward_manager(prompts=["p"], completions=["abcd"])[
        "rewards"
    ]
    self.assertEqual(list(rewards), [4.0])
    assert isinstance(program.dataset, grain.MapDataset)
    self.assertEqual(
        [_prompt(program.dataset, i) for i in range(4)],
        ["train-0", "train-1", "train-2", "train-0"],
    )

  def test_runs_an_evaluation_on_the_rollout_workers_alone(self):
    argv = [
        f"override_config_file={self._recipe()}",
        "cluster_config.run_id=run_1",
        "run_mode=eval",
        "eval_config.data_config.split=test",
    ]
    sha = resolve_config.config_fingerprint(resolve_config.initialize(argv))
    cluster = _FakeCluster()
    with (
        mock.patch.object(
            node_utils,
            "load_hf_tokenizer",
            return_value=_FakeTokenizer(pad_token_id=0, eos_token_id=1),
        ),
        mock.patch.object(orchestrator, "create_cluster", return_value=cluster),
        mock.patch.object(otel_setup, "setup_metrics", return_value=False),
        mock.patch.object(otel_setup, "shutdown_metrics") as shutdown_metrics,
    ):
      # No trainer registers.
      orchestrator.main(
          argv,
          _FakeProcessContext(_FakeDiscovery(["rollout"], config_sha256=sha)),
      )

    shutdown_metrics.assert_not_called()

    self.assertEqual(
        cluster.calls, ["bring_up_workers", "run", "shutdown", "monitor.close"]
    )
    self.assertIsNone(cluster.brought_up_trainer_setup)
    (program,) = cluster.programs
    assert isinstance(program, eval_program.EvalProgram)
    # Scores with the `reward_functions` module, as training does.
    rewards = program.reward_manager(prompts=["p"], completions=["abcd"])[
        "rewards"
    ]
    self.assertEqual(list(rewards), [4.0])

  def _run_with_wrapper(
      self,
      cluster: _FakeCluster,
      *,
      on_prompt_finished: Callable[[int], None] | None = None,
      extra_argv: Sequence[str] = (),
  ) -> _PromptItemsWrapperSpy:
    # A dotted-module `data_module` whose `prompt_items_context` calls the spy.
    tmp_dir = self.create_tempdir()
    tmp_dir.create_file(
        "context_task_data.py",
        content=_DATA_MODULE
        + "\ndef prompt_items_context(hp, prompt_items):\n"
        + "  return spy(hp, prompt_items)\n",
    )
    self.enter_context(
        mock.patch.object(sys, "path", [tmp_dir.full_path, *sys.path])
    )
    self.enter_context(mock.patch.dict(sys.modules))
    argv = [
        f"override_config_file={self._recipe()}",
        "data_module=context_task_data",
        "cluster_config.run_id=run_1",
        "batch_size=2",
        *extra_argv,
    ]
    sha = resolve_config.config_fingerprint(resolve_config.initialize(argv))
    wrapper = _PromptItemsWrapperSpy(
        cluster.calls, on_prompt_finished=on_prompt_finished
    )
    # `main` imports the same module, so it sees the spy.
    importlib.import_module("context_task_data").__dict__["spy"] = wrapper
    orig_close = rl_program.StandardRLProgram.close

    def logged_close(program: rl_program.StandardRLProgram) -> None:
      cluster.calls.append("program.close")
      orig_close(program)

    with (
        mock.patch.object(
            node_utils,
            "load_hf_tokenizer",
            return_value=_FakeTokenizer(pad_token_id=0, eos_token_id=1),
        ),
        mock.patch.object(orchestrator, "create_cluster", return_value=cluster),
        mock.patch.object(otel_setup, "setup_metrics", return_value=False),
        mock.patch.object(rl_program.StandardRLProgram, "close", logged_close),
    ):
      orchestrator.main(
          argv,
          _FakeProcessContext(
              _FakeDiscovery(["trainer", "rollout"], config_sha256=sha)
          ),
      )
    return wrapper

  def test_prompt_items_context_lifecycle_and_sigterm(self):
    cluster = _FakeCluster()
    wrapper = self._run_with_wrapper(cluster)
    self.assertLen(wrapper.calls, 1)
    call = wrapper.calls[0]
    prompt_items = call["prompt_items"]
    assert isinstance(prompt_items, grain.MapDataset)
    self.assertEqual(
        [_prompt(prompt_items, i) for i in range(4)],
        ["train-0", "train-1", "train-2", "train-0"],
    )
    self.assertEqual(call["batch_size"], 2)
    program = cluster.programs[0]
    assert isinstance(program, rl_program.StandardRLProgram)
    self.assertIs(program.dataset, wrapper.items)
    self.assertEqual(
        cluster.calls,
        [
            "wrapper.enter",
            "bring_up_workers",
            "run",
            "program.close",
            "wrapper.exit",
            "shutdown",
            "monitor.close",
        ],
    )

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    abort_cluster = _FakeCluster(
        on_run=lambda: signal.raise_signal(signal.SIGTERM)
    )
    with self.assertRaises(SystemExit) as cm:
      self._run_with_wrapper(abort_cluster)
    self.assertEqual(cm.exception.code, 128 + signal.SIGTERM)
    self.assertEqual(
        abort_cluster.calls,
        [
            "wrapper.enter",
            "bring_up_workers",
            "run",
            "program.close",
            "wrapper.exit",
            "shutdown(abort=True)",
            "monitor.close",
        ],
    )
    self.assertEqual(signal.getsignal(signal.SIGTERM), prev_sigterm)

    finished_cb = lambda idx: None
    scope_cluster = _FakeCluster()
    scope_wrapper = self._run_with_wrapper(
        scope_cluster, on_prompt_finished=finished_cb
    )
    scope_program = scope_cluster.programs[0]
    assert isinstance(scope_program, rl_program.StandardRLProgram)
    self.assertIs(scope_program.dataset, scope_wrapper.items)
    self.assertIs(scope_program.on_prompt_finished, finished_cb)

    eval_cluster = _FakeCluster()
    eval_wrapper = self._run_with_wrapper(
        eval_cluster,
        on_prompt_finished=finished_cb,
        extra_argv=("run_mode=eval",),
    )
    eval_prog = eval_cluster.programs[0]
    assert isinstance(eval_prog, eval_program.EvalProgram)
    self.assertIs(eval_prog.prompt_items, eval_wrapper.items)
    self.assertIs(eval_prog.on_prompt_finished, finished_cb)

  def test_runs_on_policy_distillation_from_the_config(self):
    argv = [
        f"override_config_file={self._recipe()}",
        "cluster_config.run_id=run_1",
        "weight_sync_config.mode=raiden",
        "opd_config.enabled=true",
        "opd_config.coefficient=0.5",
        "opd_config.task_reward_coefficient=1.0",
        "opd_config.teacher_urls.default=http://teacher:8000",
        "opd_config.teacher_urls.math=http://math:8000",
        "opd_config.teacher_tokenizer_path=/models/teacher",
        "opd_config.timeout_seconds=12.5",
        "opd_config.max_concurrency=3",
    ]
    sha = resolve_config.config_fingerprint(resolve_config.initialize(argv))
    cluster = _FakeCluster()
    student_tokenizer = _FakeTokenizer(pad_token_id=3, eos_token_id=7)
    default_scorer, math_scorer = mock.Mock(), mock.Mock()
    call_order = []
    real_build_opd = orchestrator.build_opd

    def tracked_build_opd(*args, **kwargs):
      call_order.append("build_opd")
      return real_build_opd(*args, **kwargs)

    def tracked_create_cluster(*args, **kwargs):
      del args, kwargs
      call_order.append("create_cluster")
      return cluster

    with (
        mock.patch.object(
            node_utils, "load_hf_tokenizer", return_value=student_tokenizer
        ),
        mock.patch.object(
            node_utils, "load_hf_tokenizer_from_path", autospec=True
        ) as load_teacher_tokenizer,
        mock.patch.object(
            teacher,
            "TeacherScorerClient",
            autospec=True,
            side_effect=[default_scorer, math_scorer],
        ) as scorer_cls,
        mock.patch.object(
            orchestrator, "build_opd", side_effect=tracked_build_opd
        ),
        mock.patch.object(
            orchestrator, "create_cluster", side_effect=tracked_create_cluster
        ),
        mock.patch.object(otel_setup, "setup_metrics", return_value=False),
    ):
      orchestrator.main(
          argv,
          _FakeProcessContext(
              _FakeDiscovery(["trainer", "rollout"], config_sha256=sha)
          ),
      )
    self.assertEqual(call_order, ["build_opd", "create_cluster"])
    load_teacher_tokenizer.assert_called_once_with("/models/teacher")
    # Every teacher shares the engine, the tokenizers, and the request limits.
    shared = dict(
        codec=teacher_engines.get_codec("vllm"),
        student_tokenizer=student_tokenizer,
        teacher_tokenizer=load_teacher_tokenizer.return_value,
        timeout_seconds=12.5,
        max_concurrency=3,
    )
    self.assertEqual(
        scorer_cls.call_args_list,
        [
            mock.call("http://teacher:8000", **shared),
            mock.call("http://math:8000", **shared),
        ],
    )
    assert len(cluster.programs) == 1
    program = cluster.programs[0]
    assert isinstance(program, rl_program.StandardRLProgram)
    self.assertEqual(
        program.teacher_scorers,
        {"default": default_scorer.score, "math": math_scorer.score},
    )
    self.assertEqual(
        program.opd_config,
        on_policy.OnPolicyDistillationConfig(
            coefficient=0.5, task_reward_coefficient=1.0
        ),
    )

  def test_config_errors_fail_before_the_tokenizer_and_the_cluster(self):
    flat_records = self.create_tempfile(
        "flat_records.py",
        content=_records_module("[{'prompts': 'q', 'answer': 'a'}]"),
    )
    for argv, regex in (
        (
            [],
            (
                "names no task: data_module, env_class_path, agent_class_path,"
                " registry_module must be set"
            ),
        ),
        (
            [
                f"data_module={flat_records.full_path}",
                "env_class_path=my_env",
                "agent_class_path=my_agent",
                "registry_module=my_task.registry",
            ],
            "unexpected keys",
        ),
    ):
      with self.subTest(argv=argv):
        with (
            mock.patch.object(
                node_utils, "load_hf_tokenizer"
            ) as load_tokenizer,
            mock.patch.object(orchestrator, "create_cluster") as create_cluster,
            self.assertRaisesRegex(ValueError, regex),
        ):
          orchestrator.main(argv, _FakeProcessContext(_FakeDiscovery()))
        load_tokenizer.assert_not_called()
        create_cluster.assert_not_called()

  def test_keeps_workers_running_and_closes_local_resources_on_clean_exit(self):
    recipe = self._recipe()
    for with_store in (False, True):
      with self.subTest(with_store=with_store):
        argv = [
            f"override_config_file={recipe}",
            "cluster_config.run_id=run_1",
            "cluster_config.stop_workers_on_exit=false",
        ]
        store_cfg: dict[str, object] | None = (
            {"backend": "memory"} if with_store else None
        )
        sha = resolve_config.config_fingerprint(resolve_config.initialize(argv))
        cluster = _FakeCluster(trajectory_store_config=store_cfg)
        store = cluster.trajectory_store
        with (
            contextlib.ExitStack() as stack,
            mock.patch.object(
                node_utils,
                "load_hf_tokenizer",
                return_value=_FakeTokenizer(pad_token_id=0, eos_token_id=1),
            ),
            mock.patch.object(
                orchestrator, "create_cluster", return_value=cluster
            ),
            mock.patch.object(otel_setup, "setup_metrics", return_value=False),
        ):
          if store is not None:
            stack.enter_context(
                mock.patch.object(
                    store,
                    "close",
                    side_effect=lambda rc=store.close, calls=cluster.calls: (
                        calls.append("trajectory_store.close"),
                        rc(),
                    ),
                )
            )
          orchestrator.main(
              argv,
              _FakeProcessContext(
                  _FakeDiscovery(["trainer", "rollout"], config_sha256=sha)
              ),
          )
        expected = ["bring_up_workers", "run", "monitor.close"]
        if with_store:
          expected.append("trajectory_store.close")
        self.assertEqual(cluster.calls, expected)

  def test_aborts_cluster_on_startup_or_run_failure(self):
    recipe = self._recipe()
    for (
        name,
        extra_argv,
        service_types,
        build_error,
        run_error,
        expected_error,
        expected_prefix,
    ) in (
        # The program is built before waiting for the workers.
        (
            "program build fails",
            [],
            ["trainer", "rollout"],
            ValueError("bad program"),
            None,
            ValueError,
            [],
        ),
        (
            "workers do not register",
            ["cluster_config.init_timeout_s=0.1"],
            [],
            None,
            None,
            TimeoutError,
            [],
        ),
        (
            "program run fails",
            [],
            ["trainer", "rollout"],
            None,
            RuntimeError("worker lost"),
            RuntimeError,
            ["bring_up_workers", "run"],
        ),
    ):
      for stop_on_exit in (True, False):
        with self.subTest(name=name, stop_workers_on_exit=stop_on_exit):
          argv = [
              f"override_config_file={recipe}",
              "cluster_config.run_id=run_1",
              f"cluster_config.stop_workers_on_exit={str(stop_on_exit).lower()}",
              *extra_argv,
          ]
          sha = resolve_config.config_fingerprint(
              resolve_config.initialize(argv)
          )
          store_cfg: dict[str, object] | None = (
              None if stop_on_exit else {"backend": "memory"}
          )
          cluster = _FakeCluster(
              run_error=run_error, trajectory_store_config=store_cfg
          )
          store = cluster.trajectory_store
          with (
              contextlib.ExitStack() as stack,
              mock.patch.object(
                  node_utils,
                  "load_hf_tokenizer",
                  return_value=_FakeTokenizer(pad_token_id=0, eos_token_id=1),
              ),
              mock.patch.object(
                  orchestrator, "create_cluster", return_value=cluster
              ),
              mock.patch.object(
                  orchestrator,
                  "build_program",
                  wraps=orchestrator.build_program,
                  side_effect=build_error,
              ),
              mock.patch.object(
                  otel_setup, "setup_metrics", return_value=False
              ),
              self.assertRaises(expected_error),
          ):
            if store is not None:
              stack.enter_context(
                  mock.patch.object(
                      store,
                      "close",
                      side_effect=lambda rc=store.close, calls=cluster.calls: (
                          calls.append("trajectory_store.close"),
                          rc(),
                      ),
                  )
              )
            orchestrator.main(
                argv,
                _FakeProcessContext(
                    _FakeDiscovery(service_types, config_sha256=sha)
                ),
            )
          expected_teardown = (
              ["shutdown(abort=True)", "monitor.close"]
              if stop_on_exit
              else ["monitor.close", "trajectory_store.close"]
          )
          self.assertEqual(
              cluster.calls, [*expected_prefix, *expected_teardown]
          )

  def test_sigterm_during_run_program_aborts_cluster_and_exits_143(self):
    argv = [
        f"override_config_file={self._recipe()}",
        "cluster_config.run_id=run_1",
    ]
    sha = resolve_config.config_fingerprint(resolve_config.initialize(argv))
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    cluster = _FakeCluster(on_run=lambda: signal.raise_signal(signal.SIGTERM))
    with (
        mock.patch.object(
            node_utils,
            "load_hf_tokenizer",
            return_value=_FakeTokenizer(pad_token_id=0, eos_token_id=1),
        ),
        mock.patch.object(orchestrator, "create_cluster", return_value=cluster),
        mock.patch.object(otel_setup, "setup_metrics", return_value=False),
        self.assertRaises(SystemExit) as cm,
    ):
      orchestrator.main(
          argv,
          _FakeProcessContext(
              _FakeDiscovery(["trainer", "rollout"], config_sha256=sha)
          ),
      )
    self.assertEqual(cm.exception.code, 128 + signal.SIGTERM)
    self.assertEqual(
        cluster.calls,
        ["bring_up_workers", "run", "shutdown(abort=True)", "monitor.close"],
    )
    self.assertEqual(signal.getsignal(signal.SIGINT), prev_sigint)
    self.assertEqual(signal.getsignal(signal.SIGTERM), prev_sigterm)

  @parameterized.named_parameters(
      dict(
          testcase_name="train_success",
          extra_argv=(),
          roles=("trainer", "rollout"),
          expected_mode="train",
          create_cluster_side_effect=None,
          run_error=None,
          sigterm_during_run=False,
          expected_exc=None,
          expected_end=("finished", 0, 5, None),
      ),
      dict(
          testcase_name="eval_success",
          extra_argv=("run_mode=eval", "eval_config.data_config.split=test"),
          roles=("rollout",),
          expected_mode="eval",
          create_cluster_side_effect=None,
          run_error=None,
          sigterm_during_run=False,
          expected_exc=None,
          expected_end=("finished", 0, None, None),
      ),
      dict(
          testcase_name="runtime_error",
          extra_argv=(),
          roles=("trainer", "rollout"),
          expected_mode="train",
          create_cluster_side_effect=None,
          run_error=RuntimeError("boom"),
          sigterm_during_run=False,
          expected_exc=RuntimeError,
          expected_end=("failed", 1, 5, "RuntimeError"),
      ),
      dict(
          testcase_name="startup_failure",
          extra_argv=(),
          roles=("trainer", "rollout"),
          expected_mode="train",
          create_cluster_side_effect=RuntimeError("cluster init boom"),
          run_error=None,
          sigterm_during_run=False,
          expected_exc=RuntimeError,
          expected_end=("failed", 1, None, "RuntimeError"),
      ),
      dict(
          testcase_name="sigterm_during_run",
          extra_argv=(),
          roles=("trainer", "rollout"),
          expected_mode="train",
          create_cluster_side_effect=None,
          run_error=None,
          sigterm_during_run=True,
          expected_exc=SystemExit,
          expected_end=("failed", 128 + signal.SIGTERM, None, "SystemExit"),
      ),
      dict(
          testcase_name="sigterm_during_startup",
          extra_argv=(),
          roles=("trainer", "rollout"),
          expected_mode="train",
          create_cluster_side_effect=lambda *_, **__: signal.raise_signal(
              signal.SIGTERM
          ),
          run_error=None,
          sigterm_during_run=False,
          expected_exc=SystemExit,
          expected_end=("failed", 128 + signal.SIGTERM, None, "SystemExit"),
      ),
  )
  def test_emits_otel_run_start_and_end_events(
      self,
      extra_argv: tuple[str, ...],
      roles: tuple[str, ...],
      expected_mode: str,
      create_cluster_side_effect: object,
      run_error: Exception | None,
      sigterm_during_run: bool,
      expected_exc: type[BaseException] | None,
      expected_end: tuple[str, int, int | None, str | None],
  ):
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    argv = [
        f"override_config_file={self._recipe()}",
        "cluster_config.run_id=run_otel_1",
        "task_name=gsm8k",
        *extra_argv,
    ]
    sha = resolve_config.config_fingerprint(resolve_config.initialize(argv))
    step_result = rl_program.RLStepResult(
        step=5,
        policy_version=2,
        num_rollouts=8,
        num_microbatches=2,
        reward_mean=0.75,
        reward_std=0.1,
    )
    exporter = sdk_logs_export.InMemoryLogRecordExporter()
    provider = sdk_logs.LoggerProvider()
    provider.add_log_record_processor(
        sdk_logs_export.BatchLogRecordProcessor(
            exporter, schedule_delay_millis=60_000
        )
    )
    self.addCleanup(provider.shutdown)
    start_seen_during_run: list[str | None] = []

    def _on_run() -> None:
      start_seen_during_run.extend(
          r.log_record.event_name for r in exporter.get_finished_logs()
      )
      if sigterm_during_run:
        signal.raise_signal(signal.SIGTERM)

    cluster = _FakeCluster(
        run_error=run_error,
        on_run=_on_run,
        step_result=(
            step_result
            if expected_mode == "train" and not sigterm_during_run
            else None
        ),
    )
    if create_cluster_side_effect is not None:
      create_cluster_patch = mock.patch.object(
          orchestrator,
          "create_cluster",
          side_effect=create_cluster_side_effect,
          autospec=True,
      )
    else:
      create_cluster_patch = mock.patch.object(
          orchestrator,
          "create_cluster",
          return_value=cluster,
          autospec=True,
      )
    exc_ctx = (
        contextlib.nullcontext()
        if expected_exc is None
        else self.assertRaises(expected_exc)
    )
    with (
        mock.patch.object(
            node_utils,
            "load_hf_tokenizer",
            return_value=_FakeTokenizer(pad_token_id=0, eos_token_id=1),
            autospec=True,
        ),
        create_cluster_patch,
        mock.patch.object(
            otel_setup, "setup_metrics", return_value=False, autospec=True
        ),
        mock.patch.object(
            otel_logs,
            "get_logger_provider",
            return_value=provider,
            autospec=True,
        ),
        exc_ctx,
    ):
      orchestrator.main(
          argv,
          _FakeProcessContext(_FakeDiscovery(list(roles), config_sha256=sha)),
      )

    self.assertEqual(signal.getsignal(signal.SIGTERM), prev_sigterm)
    if create_cluster_side_effect is None:
      self.assertEqual(
          start_seen_during_run, [otel_events.RUN_START_EVENT_NAME]
      )
    lifecycle = [
        r.log_record
        for r in exporter.get_finished_logs()
        if r.log_record.event_name in (
            otel_events.RUN_START_EVENT_NAME,
            otel_events.RUN_END_EVENT_NAME,
        )
    ]
    self.assertEqual(
        [r.event_name for r in lifecycle],
        [otel_events.RUN_START_EVENT_NAME, otel_events.RUN_END_EVENT_NAME],
    )
    start_body, end_body = lifecycle[0].body, lifecycle[1].body
    end_attrs = lifecycle[1].attributes
    if not isinstance(start_body, dict) or not isinstance(end_body, dict):
      self.fail(f"Expected dict bodies, got {start_body!r} and {end_body!r}")
    if end_attrs is None:
      self.fail("Expected non-None attributes on run.end record.")
    self.assertEqual(
        (start_body["mode"], start_body["run_id"], start_body["tags"]),
        (expected_mode, "run_otel_1", ["gsm8k"]),
    )
    self.assertEqual(
        (
            end_body["mode"],
            end_body["status"],
            end_body["exit_code"],
            end_body.get("final_step"),
            end_body.get("error_type"),
        ),
        (expected_mode, *expected_end),
    )
    self.assertEqual(end_attrs.get("tunix.error_type"), expected_end[3])


if __name__ == "__main__":
  absltest.main()
