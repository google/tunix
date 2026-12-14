# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for tunix.rl.common.otel_jsonl_exporter."""

import atexit
import builtins
import contextlib
import json
import sys
from unittest import mock

from absl.testing import absltest
from etils import epath
from opentelemetry import metrics as otel_metrics
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk._logs import export as logs_exp
from opentelemetry.sdk.metrics import export as metrics_exp
from opentelemetry.sdk.resources import Resource
from opentelemetry.util import _once
from tunix.rl.common import lineage
from tunix.rl.common import otel_jsonl_exporter as exp
from tunix.rl.common import otel_setup

# pylint: disable=g-import-not-at-top
try:
  from opentelemetry import logs as otel_logs  # pyrefly: ignore[missing-module-attribute]
except ImportError:
  from opentelemetry import _logs as otel_logs
# pylint: enable=g-import-not-at-top


def _reset_providers() -> None:
  lineage.set_event_sink(None)
  # pylint: disable=protected-access
  otel_setup._atexit_shutdown()
  otel_setup._installed_pid = None
  for mod, attr, once in (
      (otel_logs._internal, "_LOGGER_PROVIDER", "_LOGGER_PROVIDER_SET_ONCE"),
      (otel_metrics._internal, "_METER_PROVIDER", "_METER_PROVIDER_SET_ONCE"),
  ):
    if (prev := getattr(mod, attr)) is not None and hasattr(prev, "shutdown"):
      atexit.unregister(prev.shutdown)
      if not (isinstance(prev, sdk_metrics.MeterProvider) and prev._shutdown):
        prev.shutdown()
    setattr(mod, attr, None)
    setattr(mod, once, _once.Once())
  # pylint: enable=protected-access


def _rec(name: str, tid: str) -> sdk_logs.ReadableLogRecord:
  lr = otel_logs.LogRecord(
      timestamp=1_700_000_000_000_000_000,
      observed_timestamp=1_700_000_000_000_000_100,
      body={"timestamp_s": 1_700_000_000.0},
      attributes={"event.name": name, "tunix.tracking_id": tid},
      event_name=name,
  )
  return sdk_logs.ReadableLogRecord(lr, Resource.create({"tunix.run_id": "r1"}))


def _patch_otlp() -> contextlib.ExitStack:
  """Mocks OTLP gRPC exporters so tests exercise dual-export wiring offline."""
  stack = contextlib.ExitStack()
  stack.enter_context(
      mock.patch(
          "opentelemetry.exporter.otlp.proto.grpc._log_exporter."
          "OTLPLogExporter",
          autospec=True,
      )
  )
  m = stack.enter_context(
      mock.patch(
          "opentelemetry.exporter.otlp.proto.grpc.metric_exporter."
          "OTLPMetricExporter",
          autospec=True,
      )
  ).return_value
  m._preferred_temporality = {}  # pylint: disable=protected-access
  m._preferred_aggregation = {}  # pylint: disable=protected-access
  return stack


class ChunkedJsonlExporterTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    _reset_providers()
    self.addCleanup(_reset_providers)

  def test_log_chunk_rotation_and_json_parsing(self):
    out = epath.Path(self.create_tempdir().full_path) / "otel"
    with self.assertRaisesRegex(ValueError, "export_dir"):
      exp.ChunkedJsonlLogExporter("  ")
    e = exp.ChunkedJsonlLogExporter(out, role="rollout", worker_id="r0")
    ok = logs_exp.LogRecordExportResult.SUCCESS
    self.assertEqual(e.export([]), ok)
    self.assertEmpty(list(out.glob("*.jsonl")))
    local_cls = type(out)
    orig_replace = local_cls.replace
    replaced: list[tuple[epath.Path, epath.Path]] = []

    def _spy_replace(src, dst):
      replaced.append((src, dst))
      return orig_replace(src, dst)

    with mock.patch.object(
        local_cls, "replace", autospec=True, side_effect=_spy_replace
    ):
      self.assertEqual(e.export([_rec("tunix.lineage.rollout", "t0")]), ok)
      self.assertEqual(e.export([_rec("tunix.step.commit", "s1")]), ok)
    files = sorted(out.glob("events_rollout_r0_*.jsonl"))
    self.assertLen(files, 2)
    self.assertLen(replaced, 2)
    for idx, (src, dst) in enumerate(replaced):
      self.assertEqual(src.name, f".{dst.name}.tmp")
      self.assertRegex(
          dst.name,
          rf"^events_rollout_r0_\d{{8}}T\d{{6}}Z_[0-9a-f]{{8}}_{idx:06d}\.jsonl$",
      )
    r0 = json.loads(files[0].read_text())
    r1 = json.loads(files[1].read_text())
    self.assertEqual(r0["event_name"], "tunix.lineage.rollout")
    self.assertEqual(r0["attributes"]["tunix.tracking_id"], "t0")
    self.assertEqual(r0["resource"]["attributes"]["tunix.run_id"], "r1")
    self.assertEqual(r1["event_name"], "tunix.step.commit")
    self.assertTrue(e.force_flush())
    self.assertEmpty(list(out.glob(".*.tmp")))

  def test_default_stems_are_unique_within_same_second(self):
    out = epath.Path(self.create_tempdir().full_path) / "otel"
    with mock.patch.object(
        exp.time, "strftime", return_value="20260101T000000Z"
    ):
      a = exp.ChunkedJsonlLogExporter(out, role="trainer", worker_id="t0")
      b = exp.ChunkedJsonlLogExporter(out, role="trainer", worker_id="t0")
    self.assertNotEqual(a._stem, b._stem)  # pylint: disable=protected-access
    self.assertEqual(
        a.export([_rec("tunix.step.commit", "s1")]),
        logs_exp.LogRecordExportResult.SUCCESS,
    )
    self.assertEqual(
        b.export([_rec("tunix.step.commit", "s2")]),
        logs_exp.LogRecordExportResult.SUCCESS,
    )
    self.assertLen(
        list(out.glob("events_trainer_t0_20260101T000000Z_*.jsonl")), 2
    )

  def test_remote_object_store_skips_mkdir_and_tmp_rename(self):
    remote_dir = epath.Path("gs://example-bucket/run_1/otel")
    e = exp.ChunkedJsonlLogExporter(remote_dir, role="rollout", worker_id="r0")
    remote_cls = type(remote_dir)
    with (
        mock.patch.object(remote_cls, "mkdir", autospec=True) as mock_mkdir,
        mock.patch.object(
            remote_cls, "write_text", autospec=True
        ) as mock_write,
        mock.patch.object(remote_cls, "replace", autospec=True) as mock_replace,
    ):
      self.assertEqual(
          e.export([_rec("tunix.lineage.rollout", "t0")]),
          logs_exp.LogRecordExportResult.SUCCESS,
      )
    mock_mkdir.assert_not_called()
    mock_replace.assert_not_called()
    mock_write.assert_called_once()
    written_path = mock_write.call_args.args[0]
    self.assertEqual(written_path.parent, remote_dir)
    self.assertRegex(
        written_path.name,
        r"^events_rollout_r0_\d{8}T\d{6}Z_[0-9a-f]{8}_000000\.jsonl$",
    )

  def test_metric_chunk_rotation_and_json_parsing(self):
    out = epath.Path(self.create_tempdir().full_path) / "otel"
    e = exp.ChunkedJsonlMetricExporter(out, role="trainer", worker_id="t0")
    reader = metrics_exp.PeriodicExportingMetricReader(e, 60_000)
    mp = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(mp.shutdown)
    cnt = mp.get_meter("tunix.test").create_counter("tunix.steps")
    cnt.add(1)
    self.assertTrue(mp.force_flush())
    cnt.add(2)
    self.assertTrue(mp.force_flush())
    files = sorted(out.glob("metrics_trainer_t0_*.jsonl"))
    vals = [
        json.loads(p.read_text())["resource_metrics"][0]["scope_metrics"][0][
            "metrics"
        ][0]["data"]["data_points"][0]["value"]
        for p in files
    ]
    self.assertEqual(vals, [1, 3])

  def test_metric_buffering_flushes_by_interval_and_shutdown(self):
    out = epath.Path(self.create_tempdir().full_path) / "otel"
    with self.assertRaisesRegex(ValueError, "flush_interval_s"):
      exp.ChunkedJsonlMetricExporter(out, flush_interval_s=-1.0)
    now = [100.0]
    with mock.patch.object(exp.time, "monotonic", side_effect=lambda: now[0]):
      e = exp.ChunkedJsonlMetricExporter(
          out, role="trainer", worker_id="t0", flush_interval_s=60.0
      )
      reader = metrics_exp.PeriodicExportingMetricReader(e, 600_000)
      mp = sdk_metrics.MeterProvider(metric_readers=[reader])
      self.addCleanup(mp.shutdown)
      cnt = mp.get_meter("tunix.test").create_counter("tunix.steps")
      # Two samples within 60s buffer in memory without creating chunks.
      cnt.add(1)
      reader.collect()
      now[0] = 120.0
      cnt.add(2)
      reader.collect()
      self.assertEmpty(list(out.glob("metrics_*.jsonl")))
      # Third sample at >= 60s flushes all 3 snapshots into a single chunk.
      now[0] = 160.0
      cnt.add(3)
      reader.collect()
      files = sorted(out.glob("metrics_trainer_t0_*.jsonl"))
      self.assertLen(files, 1)
      lines = files[0].read_text().strip().splitlines()
      self.assertLen(lines, 3)
      vals = [
          json.loads(line)["resource_metrics"][0]["scope_metrics"][0][
              "metrics"
          ][0]["data"]["data_points"][0]["value"]
          for line in lines
      ]
      self.assertEqual(vals, [1, 3, 6])
      # Final sample buffered before shutdown flushes cleanly on shutdown.
      now[0] = 170.0
      cnt.add(4)
      reader.collect()
      self.assertLen(list(out.glob("metrics_*.jsonl")), 1)
      mp.shutdown()
      self.assertLen(list(out.glob("metrics_*.jsonl")), 2)

  def test_write_failure_logs_warning_and_recovers(self):
    out = epath.Path(self.create_tempdir().full_path) / "otel"
    local_cls = type(out)
    e = exp.ChunkedJsonlLogExporter(out, role="orch")
    rec = _rec("tunix.step.commit", "s1")
    # Failure on replace() after writing the .tmp file must unlink the .tmp.
    with mock.patch.object(
        local_cls, "replace", autospec=True, side_effect=OSError("gcs")
    ):
      with self.assertLogs(level="WARNING") as logs:
        self.assertEqual(
            e.export([rec]), logs_exp.LogRecordExportResult.FAILURE
        )
    self.assertTrue(any("gcs" in line for line in logs.output))
    self.assertEmpty(list(out.glob(".*.tmp")))
    self.assertEmpty(list(out.glob("*.jsonl")))
    self.assertEqual(e.export([rec]), logs_exp.LogRecordExportResult.SUCCESS)
    self.assertLen(list(out.glob("*_000001.jsonl")), 1)

    me = exp.ChunkedJsonlMetricExporter(out, role="trainer")
    self.assertEqual(
        me.export(metrics_exp.MetricsData(resource_metrics=[])),
        metrics_exp.MetricExportResult.SUCCESS,
    )
    reader = metrics_exp.InMemoryMetricReader()
    mp = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(mp.shutdown)
    mp.get_meter("tunix.fail").create_counter("tunix.c").add(1)
    sample = reader.get_metrics_data()
    assert sample is not None
    with (
        mock.patch.object(
            local_cls,
            "write_text",
            autospec=True,
            side_effect=OSError("gcs-metric"),
        ),
        self.assertLogs(level="WARNING") as mlogs,
    ):
      self.assertEqual(
          me.export(sample), metrics_exp.MetricExportResult.FAILURE
      )
    self.assertTrue(any("gcs-metric" in line for line in mlogs.output))

  def test_otel_setup_wiring(self):
    self.assertFalse(otel_setup.setup_metrics(service_name="tunix-orch"))
    out = epath.Path(self.create_tempdir().full_path) / "otel"
    with self.assertRaisesRegex(ValueError, "jsonl_flush_interval_ms"):
      otel_setup.setup_metrics(
          service_name="tunix-rollout",
          export_dir=str(out),
          jsonl_flush_interval_ms=0,
      )
    with (
        mock.patch.object(
            logs_exp,
            "BatchLogRecordProcessor",
            wraps=logs_exp.BatchLogRecordProcessor,
        ) as blrp_spy,
        mock.patch.object(
            exp,
            "ChunkedJsonlMetricExporter",
            wraps=exp.ChunkedJsonlMetricExporter,
        ) as metric_spy,
    ):
      self.assertTrue(
          otel_setup.setup_metrics(
              service_name="tunix-rollout",
              export_dir=str(out),
              jsonl_flush_interval_ms=45_000,
              resource_attributes={
                  "tunix.role": "rollout",
                  "tunix.worker_id": "r0",
              },
          )
      )
    # pylint: disable=protected-access
    self.assertEqual(blrp_spy.call_args.kwargs["schedule_delay_millis"], 45_000)
    self.assertEqual(
        blrp_spy.call_args.kwargs["max_queue_size"],
        otel_setup._JSONL_LOG_MAX_QUEUE_SIZE,
    )
    # pylint: enable=protected-access
    self.assertEqual(metric_spy.call_args.kwargs["flush_interval_s"], 45.0)
    lineage.LineageContext(tracking_id="t0", task_name="math").add_event(
        "worker", "gen", {}
    )
    otel_metrics.get_meter("tunix.e2e").create_counter("tunix.c").add(1)
    lp, mp = otel_logs.get_logger_provider(), otel_metrics.get_meter_provider()
    self.assertIsInstance(lp, sdk_logs.LoggerProvider)
    self.assertIsInstance(mp, sdk_metrics.MeterProvider)
    self.assertTrue(lp.force_flush() and mp.force_flush())
    self.assertNotEmpty(list(out.glob("events_rollout_r0_*.jsonl")))
    self.assertNotEmpty(list(out.glob("metrics_rollout_r0_*.jsonl")))

  def test_otel_setup_dual_export_partial_failure_and_jsonl_degradation(self):
    out = epath.Path(self.create_tempdir().full_path) / "otel"
    with (
        _patch_otlp(),
        mock.patch.object(
            logs_exp,
            "BatchLogRecordProcessor",
            wraps=logs_exp.BatchLogRecordProcessor,
        ) as blrp_spy,
        mock.patch.object(
            metrics_exp,
            "PeriodicExportingMetricReader",
            wraps=metrics_exp.PeriodicExportingMetricReader,
        ) as reader_spy,
    ):
      self.assertTrue(
          otel_setup.setup_metrics(
              service_name="tunix-orch",
              endpoint="http://127.0.0.1:4317",
              export_dir=str(out),
          )
      )
    self.assertEqual(blrp_spy.call_count, 2)
    self.assertEqual(reader_spy.call_count, 2)

    # Builder failure shuts down already-created owners (including an attached
    # JSONL log processor when OTLP log exporter init fails, and logger_provider
    # when meter builder fails).
    for patch_target, expected_owners in (
        (
            mock.patch.object(
                exp, "ChunkedJsonlLogExporter", side_effect=RuntimeError("boom")
            ),
            (sdk_logs.LoggerProvider,),
        ),
        (
            mock.patch(
                "opentelemetry.exporter.otlp.proto.grpc._log_exporter."
                "OTLPLogExporter",
                side_effect=RuntimeError("boom"),
            ),
            (sdk_logs.LoggerProvider,),
        ),
        (
            mock.patch.object(
                exp,
                "ChunkedJsonlMetricExporter",
                side_effect=RuntimeError("boom"),
            ),
            (
                metrics_exp.PeriodicExportingMetricReader,
                sdk_logs.LoggerProvider,
            ),
        ),
    ):
      _reset_providers()
      with (
          _patch_otlp(),
          patch_target,
          # pylint: disable-next=protected-access
          mock.patch.object(
              otel_setup, "_shutdown_owner", wraps=otel_setup._shutdown_owner
          ) as shutdown_spy,
          self.assertRaisesRegex(RuntimeError, "boom"),
      ):
        otel_setup.setup_metrics(
            service_name="tunix-orch",
            endpoint="http://127.0.0.1:4317",
            export_dir=str(out),
        )
      owners = [
          c.args[0]
          for c in shutdown_spy.call_args_list
          if c.args[0] is not None
      ]
      self.assertEqual(tuple(type(o) for o in owners), expected_owners)

    _reset_providers()
    real_import = builtins.__import__

    def _block_jsonl(name, globals_=None, locals_=None, fromlist=(), level=0):
      if "otel_jsonl_exporter" in name or (
          fromlist and "otel_jsonl_exporter" in fromlist
      ):
        raise ImportError("no etils")
      return real_import(name, globals_, locals_, fromlist, level)

    with (
        mock.patch.object(builtins, "__import__", side_effect=_block_jsonl),
        self.assertLogs(level="WARNING") as logs,
    ):
      self.assertFalse(
          otel_setup.setup_metrics(
              service_name="tunix-orch", export_dir="/tmp/otel"
          )
      )
    self.assertTrue(any("no etils" in line for line in logs.output))

    # Missing JSONL dep keeps OTLP endpoint active when both are configured.
    with (
        _patch_otlp(),
        mock.patch.object(builtins, "__import__", side_effect=_block_jsonl),
        mock.patch.object(
            logs_exp,
            "BatchLogRecordProcessor",
            wraps=logs_exp.BatchLogRecordProcessor,
        ) as blrp_only_otlp,
        self.assertLogs(level="WARNING"),
    ):
      self.assertTrue(
          otel_setup.setup_metrics(
              service_name="tunix-orch",
              endpoint="http://127.0.0.1:4317",
              export_dir="/tmp/otel",
          )
      )
    self.assertEqual(blrp_only_otlp.call_count, 1)

    _reset_providers()
    # Missing OTLP gRPC exporter keeps JSONL active when both are configured.
    missing = {"opentelemetry.exporter.otlp.proto.grpc.metric_exporter": None}
    with (
        mock.patch.dict(sys.modules, missing),
        mock.patch.object(
            logs_exp,
            "BatchLogRecordProcessor",
            wraps=logs_exp.BatchLogRecordProcessor,
        ) as blrp_only_jsonl,
        self.assertLogs(level="WARNING") as otlp_logs,
    ):
      self.assertTrue(
          otel_setup.setup_metrics(
              service_name="tunix-orch",
              endpoint="http://127.0.0.1:4317",
              export_dir=str(out),
          )
      )
    self.assertEqual(blrp_only_jsonl.call_count, 1)
    self.assertTrue(
        any("OTLP gRPC export disabled" in line for line in otlp_logs.output)
    )
    # Also verifies JSONL writes using service.name fallback without tunix.role.
    lineage.LineageContext(tracking_id="t1", task_name="math").add_event(
        "worker", "gen", {}
    )
    lp = otel_logs.get_logger_provider()
    self.assertIsInstance(lp, sdk_logs.LoggerProvider)
    self.assertTrue(lp.force_flush())
    self.assertNotEmpty(list(out.glob("events_tunix-orch_*.jsonl")))


if __name__ == "__main__":
  absltest.main()
