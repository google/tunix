# Copyright 2025 Google LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np
from tunix.perf import export
from tunix.perf import metrics
from tunix.perf import trace
from tunix.rl import rl_cluster as rl_engine_lib

patch = mock.patch

PerfMetricsExport = export.PerfMetricsExport
PerfSpanQuery = metrics.PerfSpanQuery
ThreadTimeline = trace.ThreadTimeline
DeviceTimeline = trace.DeviceTimeline


def _create_mock_cluster_config_with_perf_metrics(
    *,
    enable_perf_metrics: bool = True,
    enable_trace_writer: bool = True,
    perf_metrics_trace_dir: str = "",
) -> mock.Mock:
  """Creates a mock ClusterConfig object for testing.

  Args:
    enable_perf_metrics: If True, enables perf metrics.
    enable_trace_writer: If True, enables trace writer to write out the trace
      timeline.
    perf_metrics_trace_dir: The trace directory for perf metrics.

  Returns:
    A mock ClusterConfig object.
  """
  mock_device = mock.create_autospec(jax.Device, instance=True)
  mock_device.platform = "tpu"
  mock_device.id = 0
  mock_mesh = mock.create_autospec(jax.sharding.Mesh, instance=True)
  mock_mesh.devices = np.array([mock_device])

  # Setup mock configuration
  cluster_config = mock.create_autospec(rl_engine_lib.ClusterConfig, instance=True)
  cluster_config.host_local_rollout = None
  cluster_config.role_to_mesh = {
      rl_engine_lib.Role.ROLLOUT: mock_mesh,
      rl_engine_lib.Role.ACTOR: mock_mesh,
      rl_engine_lib.Role.REFERENCE: mock_mesh,
  }

  mock_training_config = mock.create_autospec(
      rl_engine_lib.RLTrainingConfig, instance=True
  )
  cluster_config.training_config = mock_training_config

  if enable_perf_metrics:
    mock_options = mock.create_autospec(
        metrics.PerfMetricsOptions, instance=True
    )
    mock_options.trace_dir = perf_metrics_trace_dir
    mock_options.enable_trace_writer = enable_trace_writer
    mock_training_config.perf_metrics_options = mock_options
  else:
    mock_training_config.perf_metrics_options = None
  return cluster_config


class ExportTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="with_export_dir",
          perf_metrics_trace_dir="test_trace_dir",
          expected_log_dir="test_trace_dir",
      ),
      dict(
          testcase_name="without_export_dir",
          perf_metrics_trace_dir="",
          expected_log_dir=None,
      ),
  )
  def test_from_cluster_config_trace_writer_enabled(
      self, perf_metrics_trace_dir, expected_log_dir
  ):
    cluster_config = _create_mock_cluster_config_with_perf_metrics(
        perf_metrics_trace_dir=perf_metrics_trace_dir
    )
    with mock.patch.object(
        export, "PerfettoTraceWriter", autospec=True, spec_set=True
    ) as mock_writer:
      PerfMetricsExport.from_cluster_config(cluster_config)
      mock_writer.assert_called_with(expected_log_dir)

  @parameterized.named_parameters(
      dict(
          testcase_name="disabled_trace_writer",
          enable_perf_metrics=True,
          enable_trace_writer=False,
      ),
      dict(
          testcase_name="disabled_perf_metrics",
          enable_perf_metrics=False,
          enable_trace_writer=True,
      ),
  )
  def test_from_cluster_config_trace_writer_disabled(
      self, enable_perf_metrics, enable_trace_writer
  ):
    trace_dir = "test_trace_dir"
    cluster_config = _create_mock_cluster_config_with_perf_metrics(
        perf_metrics_trace_dir=trace_dir,
        enable_perf_metrics=enable_perf_metrics,
        enable_trace_writer=enable_trace_writer,
    )
    with mock.patch.object(
        export, "PerfettoTraceWriter", autospec=True, spec_set=True
    ) as mock_writer:
      PerfMetricsExport.from_cluster_config(cluster_config)
      mock_writer.assert_not_called()

  @patch("time.perf_counter")
  def test_export_grpo_metrics_colocated_with_trace_writer(
      self, mock_perf_counter
  ):
    # tpu0 span end times
    mock_perf_counter.side_effect = [0.41, 0.61, 1.21]
    mock_trace_writer = mock.create_autospec(
        export.PerfettoTraceWriter, instance=True, spec_set=True
    )

    export_fn = PerfMetricsExport.from_role_to_devices(
        {
            "rollout": ["tpu0"],
            "refer": ["tpu0"],
            "actor": ["tpu0"],
        },
        trace_writer=mock_trace_writer,
    )
    host_timeline = ThreadTimeline("host", 0.0)
    tpu0_timeline = DeviceTimeline("tpu0", 0.0)
    timelines = {
        "host": host_timeline,
        "tpu0": tpu0_timeline,
    }

    for timeline in timelines.values():
      timeline.span_group_begin("global_step", 0.0)

    for timeline in timelines.values():
      timeline.span_group_begin("mini_batch_step", 0.1)

    for timeline in timelines.values():
      timeline.span_group_begin("micro_batch_steps", 0.2)

    host_timeline.span_begin("rollout", 0.3)
    tpu0_timeline.span("rollout", 0.3, [])  # end 0.41
    host_timeline.span_end(0.4)

    host_timeline.span_group_begin("actor_training", 0.5)
    tpu0_timeline.span_group_begin("actor_training", 0.5)
    host_timeline.span_begin("refer_inference", 0.5)
    tpu0_timeline.span("refer_inference", 0.5, [])  # end 0.61
    host_timeline.span_end(0.6)
    host_timeline.span_begin("peft_train_step", 0.70)
    host_timeline.span_end(0.75)
    host_timeline.span_begin("peft_train_step", 0.76)
    host_timeline.span_end(0.81)
    tpu0_timeline.span_group_end(0.81)
    host_timeline.span_group_end(0.81)

    for timeline in timelines.values():
      timeline.span_group_end(0.9)  # micro_batch_steps

    for timeline in timelines.values():
      timeline.span_group_end(1.0)  # mini_batch_step

    host_timeline.span_begin("weight_sync", 1.1)
    tpu0_timeline.span("weight_sync", 1.1, [])  # end 1.21
    host_timeline.span_end(1.2)

    for timeline in timelines.values():
      timeline.span_group_end(1.3)  # global_step

    tpu0_timeline.wait_pending_spans()

    expected_metrics = {
        "perf/global_step_time": 1.3,
        "perf/weight_sync_time": 0.1,
        "perf/sum/rollout_time": 0.11,
        "perf/sum/refer_inference_time": 0.11,
        "perf/sum/actor_train_time": 0.31,
        "perf/sum/actor_train_step_time": 0.1,
        "perf/mean/rollout_time": 0.11,
        "perf/mean/refer_inference_time": 0.11,
        "perf/mean/actor_train_time": 0.31,
        "perf/mean/actor_train_step_time": 0.05,
    }
    actual_metrics = {}
    for k, v in export_fn(PerfSpanQuery(timelines, "host")).items():
      actual_metrics[k] = float(v[0])

    with self.subTest("metrics"):
      self.assertDictAlmostEqual(actual_metrics, expected_metrics)

    with self.subTest("trace_logging"):
      mock_trace_writer.log_trace.assert_called_once()

  @patch("time.perf_counter")
  def test_export_grpo_metrics_rollout_1_actor_2_reference_2(
      self, mock_perf_counter
  ):
    mock_perf_counter.side_effect = [0.41, 0.61, 1.21, 1.21]

    export_fn = PerfMetricsExport.from_role_to_devices({
        "rollout": ["tpu0"],
        "refer": ["tpu1"],
        "actor": ["tpu1"],
    })
    host_timeline = ThreadTimeline("host", 0.0)
    tpu0_timeline = DeviceTimeline("tpu0", 0.0)
    tpu1_timeline = DeviceTimeline("tpu1", 0.0)
    timelines = {
        "host": host_timeline,
        "tpu0": tpu0_timeline,
        "tpu1": tpu1_timeline,
    }

    for timeline in timelines.values():
      timeline.span_group_begin("global_step", 0.0)

    for timeline in timelines.values():
      timeline.span_group_begin("mini_batch_step", 0.1)

    for timeline in timelines.values():
      timeline.span_group_begin("micro_batch_steps", 0.2)

    host_timeline.span_begin("rollout", 0.3)
    tpu0_timeline.span("rollout", 0.3, [])  # end 0.41
    host_timeline.span_end(0.4)

    host_timeline.span_group_begin("actor_training", 0.5)
    tpu1_timeline.span_group_begin("actor_training", 0.5)
    host_timeline.span_begin("refer_inference", 0.5)
    tpu1_timeline.span("refer_inference", 0.5, [])  # end 0.61
    host_timeline.span_end(0.6)
    host_timeline.span_begin("peft_train_step", 0.70)
    host_timeline.span_end(0.75)
    host_timeline.span_begin("peft_train_step", 0.76)
    host_timeline.span_end(0.81)
    tpu1_timeline.span_group_end(0.81)
    host_timeline.span_group_end(0.81)

    for timeline in timelines.values():
      timeline.span_group_end(0.9)  # micro_batch_steps

    for timeline in timelines.values():
      timeline.span_group_end(1.0)  # mini_batch_step

    host_timeline.span_begin("weight_sync", 1.1)
    tpu0_timeline.span("weight_sync", 1.1, [])  # end 1.21
    tpu1_timeline.span("weight_sync", 1.1, [])  # end 1.21
    host_timeline.span_end(1.2)

    for timeline in timelines.values():
      timeline.span_group_end(1.3)  # global_step

    tpu0_timeline.wait_pending_spans()
    tpu1_timeline.wait_pending_spans()

    expected_metrics = {
        "perf/global_step_time": 1.3,
        "perf/weight_sync_time": 0.1,
        "perf/rollout_idle_time": 0.69,
        "perf/first_micro_batch_rollout_time": 0.41,
        "perf/sum/rollout_time": 0.11,
        "perf/sum/refer_inference_time": 0.11,
        "perf/sum/actor_train_time": 0.31,
        "perf/sum/actor_train_step_time": 0.1,
        "perf/sum/between_micro_batch_gap_time": 0.0,
        "perf/mean/rollout_time": 0.11,
        "perf/mean/refer_inference_time": 0.11,
        "perf/mean/actor_train_time": 0.31,
        "perf/mean/actor_train_step_time": 0.05,
        "perf/mean/between_micro_batch_gap_time": 0.0,
    }
    actual_metrics = {}
    for k, v in export_fn(PerfSpanQuery(timelines, "host")).items():
      actual_metrics[k] = float(v[0])

    self.assertDictAlmostEqual(actual_metrics, expected_metrics)

  @patch("time.perf_counter")
  def test_export_grpo_metrics_fully_disaggregated(self, mock_perf_counter):
    mock_perf_counter.side_effect = [0.41, 0.61, 1.21, 1.21, 1.21]

    export_fn = PerfMetricsExport.from_role_to_devices({
        "rollout": ["tpu0"],
        "refer": ["tpu1"],
        "actor": ["tpu2"],
    })
    host_timeline = ThreadTimeline("host", 0.0)
    tpu0_timeline = DeviceTimeline("tpu0", 0.0)
    tpu1_timeline = DeviceTimeline("tpu1", 0.0)
    tpu2_timeline = DeviceTimeline("tpu2", 0.0)
    timelines = {
        "host": host_timeline,
        "tpu0": tpu0_timeline,
        "tpu1": tpu1_timeline,
        "tpu2": tpu2_timeline,
    }

    for timeline in timelines.values():
      timeline.span_group_begin("global_step", 0.0)

    for timeline in timelines.values():
      timeline.span_group_begin("mini_batch_step", 0.1)

    for timeline in timelines.values():
      timeline.span_group_begin("micro_batch_steps", 0.2)

    host_timeline.span_begin("rollout", 0.3)
    tpu0_timeline.span("rollout", 0.3, [])  # end 0.41
    host_timeline.span_end(0.4)

    host_timeline.span_group_begin("actor_training", 0.5)
    tpu2_timeline.span_group_begin("actor_training", 0.5)
    host_timeline.span_begin("refer_inference", 0.5)
    tpu1_timeline.span("refer_inference", 0.5, [])  # end 0.61
    host_timeline.span_end(0.6)
    host_timeline.span_begin("peft_train_step", 0.70)
    host_timeline.span_end(0.75)
    host_timeline.span_begin("peft_train_step", 0.76)
    host_timeline.span_end(0.81)
    tpu2_timeline.span_group_end(0.81)
    host_timeline.span_group_end(0.81)

    for timeline in timelines.values():
      timeline.span_group_end(0.9)  # micro_batch_steps

    for timeline in timelines.values():
      timeline.span_group_end(1.0)  # mini_batch_step

    host_timeline.span_begin("weight_sync", 1.1)
    tpu0_timeline.span("weight_sync", 1.1, [])  # end 1.21
    tpu1_timeline.span("weight_sync", 1.1, [])  # end 1.21
    tpu2_timeline.span("weight_sync", 1.1, [])  # end 1.21
    host_timeline.span_end(1.2)

    for timeline in timelines.values():
      timeline.span_group_end(1.3)  # global_step

    tpu0_timeline.wait_pending_spans()
    tpu1_timeline.wait_pending_spans()
    tpu2_timeline.wait_pending_spans()

    expected_metrics = {
        "perf/global_step_time": 1.3,
        "perf/weight_sync_time": 0.1,
        "perf/rollout_idle_time": 0.69,
        "perf/first_micro_batch_rollout_time": 0.41,
        "perf/sum/rollout_time": 0.11,
        "perf/sum/refer_inference_time": 0.11,
        "perf/sum/actor_train_time": 0.31,
        "perf/sum/actor_train_step_time": 0.1,
        "perf/sum/refer_gap_time": 0.0,
        "perf/sum/actor_gap_time": 0.0,
        "perf/mean/rollout_time": 0.11,
        "perf/mean/refer_inference_time": 0.11,
        "perf/mean/actor_train_time": 0.31,
        "perf/mean/actor_train_step_time": 0.05,
        "perf/mean/refer_gap_time": 0.0,
        "perf/mean/actor_gap_time": 0.0,
    }
    actual_metrics = {}
    for k, v in export_fn(PerfSpanQuery(timelines, "host")).items():
      actual_metrics[k] = float(v[0])

    self.assertDictAlmostEqual(actual_metrics, expected_metrics)

  @parameterized.named_parameters(
      dict(
          testcase_name="colocated",
          colocated=True,
          expected_fn=PerfMetricsExport._grpo_metrics_colocated,
      ),
      dict(
          testcase_name="disaggregated",
          colocated=False,
          expected_fn=PerfMetricsExport._grpo_metrics_rollout_1_actor_2_reference_2,
      ),
  )
  def test_from_cluster_config_host_local_rollout(self, colocated, expected_fn):
    def _dev(dev_id, proc_idx):
      d = mock.create_autospec(jax.Device, instance=True)
      d.platform = "tpu"
      d.id = dev_id
      d.process_index = proc_idx
      return d

    d0, d1 = _dev(0, 0), _dev(1, 1)
    d2, d3 = _dev(2, 0), _dev(3, 1)
    global_rollout = mock.create_autospec(jax.sharding.Mesh, instance=True)
    global_rollout.devices = np.array([[d0, d1]])
    local_rollout = mock.create_autospec(jax.sharding.Mesh, instance=True)
    local_rollout.devices = np.array([[d0]])

    actor_mesh = mock.create_autospec(jax.sharding.Mesh, instance=True)
    actor_mesh.devices = (
        np.array([[d0, d1]]) if colocated else np.array([[d2, d3]])
    )

    cluster_config = mock.create_autospec(
        rl_engine_lib.ClusterConfig, instance=True
    )
    cluster_config.role_to_mesh = {
        rl_engine_lib.Role.ROLLOUT: global_rollout,
        rl_engine_lib.Role.ACTOR: actor_mesh,
        rl_engine_lib.Role.REFERENCE: actor_mesh,
    }
    cluster_config.host_local_rollout = rl_engine_lib.HostLocalRolloutConfig()
    cluster_config.training_config = mock.create_autospec(
        rl_engine_lib.RLTrainingConfig, instance=True
    )
    cluster_config.training_config.perf_metrics_options = None

    with mock.patch.object(
        rl_engine_lib,
        "resolve_host_local_rollout_mesh",
        return_value=(local_rollout, (1, 1, 1)),
        autospec=True,
    ):
      export_fn = PerfMetricsExport.from_cluster_config(cluster_config)

    self.assertIs(export_fn.func, expected_fn)
    extract_fn = export_fn.args[0]
    self.assertEqual(
        extract_fn.keywords["role_to_devices"]["rollout"], ["tpu0"]
    )


if __name__ == "__main__":
  absltest.main()
