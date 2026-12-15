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

"""Process-level OpenTelemetry metrics and event-logs bootstrap for RL.

Configured via ``otel_config`` in ``base_dist_config.yaml``. Installs a global
``MeterProvider`` and ``LoggerProvider`` exporting to an OTLP/gRPC collector
and registers ``lineage_otel`` on ``common.lineage``. Applies three SDK-level
policies across orchestrator, trainer, and rollout processes:

* ``unit="s"`` histograms use log-spaced ``SECONDS_HISTOGRAM_BOUNDARIES`` (5 ms
  to 1 h) instead of the SDK default buckets.
* Synchronous gauges export with delta temporality while counters, histograms,
  and observable gauges stay cumulative.
* Only the process that installed the providers exports. Forked children (such
  as vLLM ``EngineCore`` or ``multiprocessing`` workers) inherit the providers
  and restarted SDK background threads; the exporter guard drops both frozen
  metric copies and any child-emitted records so they never leave under the
  parent's identity over a non-fork-safe gRPC channel.
"""

from __future__ import annotations

import atexit
from collections.abc import Callable, Mapping
import dataclasses
import logging
import math
import os
import socket
import threading
import types
from typing import Any, Protocol, cast
import urllib.parse

_logger = logging.getLogger(__name__)

DEFAULT_EXPORT_INTERVAL_MS = 10_000
DEFAULT_JSONL_FLUSH_INTERVAL_MS = 60_000
DEFAULT_EXPORT_TIMEOUT_S = 5.0
_JSONL_LOG_MAX_BATCH_SIZE = 2048
_JSONL_LOG_MAX_QUEUE_SIZE = _JSONL_LOG_MAX_BATCH_SIZE * 4

# Explicit bucket boundaries of every histogram recorded with ``unit="s"``.
SECONDS_HISTOGRAM_BOUNDARIES: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    3600.0,
)


class _LogProvider(Protocol):

  def force_flush(self, timeout_millis: int = ...) -> bool:
    ...

  def shutdown(self) -> None:
    ...


class _MetricProvider(Protocol):

  def force_flush(self, timeout_millis: float = ...) -> bool:
    ...

  def shutdown(self, timeout_millis: float = ...) -> None:
    ...


@dataclasses.dataclass(frozen=True)
class _ActiveOtelState:
  logger_provider: _LogProvider | None
  owns_logger: bool
  meter_provider: _MetricProvider | None
  owns_meter: bool
  timeout_ms: int


_installed_pid: int | None = None
_active_sessions: int = 0
_active_state: _ActiveOtelState | None = None
_setup_lock = threading.Lock()


class _OwnerProcessExporter:
  """Forwards to an SDK metric or log exporter only in the owning process."""

  def __init__(self, exporter: Any):
    self._exporter = exporter
    self._owner_pid = os.getpid()

  def __getattr__(self, name: str) -> Any:
    if name.startswith("__") and name.endswith("__"):
      raise AttributeError(name)
    # PeriodicExportingMetricReader reads `_preferred_temporality` and
    # `_preferred_aggregation` from its exporter at initialization.
    return getattr(object.__getattribute__(self, "_exporter"), name)

  def export(self, *args: Any, **kwargs: Any) -> Any:
    # Do not log here in a forked child: the SDK restarts its reader and batch
    # threads after `os.fork()`, and Python log handlers bridged to native
    # (C++) log sinks can deadlock or crash on locks inherited from the parent.
    if os.getpid() != self._owner_pid:
      return None
    return self._exporter.export(*args, **kwargs)

  def force_flush(self, *args: Any, **kwargs: Any) -> bool:
    if os.getpid() != self._owner_pid:
      return True
    return self._exporter.force_flush(*args, **kwargs)

  def shutdown(self, *args: Any, **kwargs: Any) -> None:
    if os.getpid() == self._owner_pid:
      self._exporter.shutdown(*args, **kwargs)


def normalize_endpoint(endpoint: str) -> str:
  """Normalizes an OTLP endpoint to ``http(s)://host:port`` or raises ``ValueError``."""
  cleaned = endpoint.strip()
  normalized = cleaned if "://" in cleaned else f"http://{cleaned}"
  try:
    parsed = urllib.parse.urlparse(normalized)
    port = parsed.port
  except ValueError as exc:
    raise ValueError(f"Invalid OTLP endpoint {endpoint!r}: {exc}") from exc
  if parsed.scheme not in ("http", "https"):
    raise ValueError(
        f"OTLP endpoint scheme must be 'http' or 'https', got {endpoint!r}."
    )
  if port is None and parsed.scheme == "https":
    port = 443
  if not parsed.hostname or port is None or port <= 0:
    raise ValueError(
        "OTLP endpoint must include a valid host and explicit port (e.g."
        f" http://localhost:4317), got {endpoint!r}."
    )
  return normalized


def _validate_timing(
    export_interval_ms: int,
    export_timeout_s: float,
    jsonl_flush_interval_ms: int = DEFAULT_JSONL_FLUSH_INTERVAL_MS,
) -> tuple[int, float, int]:
  """Validates positive ms intervals and finite `export_timeout_s`."""
  for name, val in (
      ("export_interval_ms", export_interval_ms),
      ("jsonl_flush_interval_ms", jsonl_flush_interval_ms),
  ):
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
      raise ValueError(f"{name} must be a positive integer (ms), got {val!r}.")
  if (
      isinstance(export_timeout_s, bool)
      or not isinstance(export_timeout_s, (int, float))
      or not math.isfinite(export_timeout_s)
      or export_timeout_s <= 0
  ):
    raise ValueError(
        "export_timeout_s must be a positive finite number (s), got"
        f" {export_timeout_s!r}."
    )
  return export_interval_ms, float(export_timeout_s), jsonl_flush_interval_ms


def _build_resource_attrs(
    service_name: str,
    resource_attributes: Mapping[str, str] | None,
) -> dict[str, str]:
  """Builds non-empty resource attributes with ``host.name`` and ``service.name``."""
  attrs = {k: v for k, v in (resource_attributes or {}).items() if v}
  attrs.setdefault("host.name", socket.gethostname())
  attrs["service.name"] = service_name
  return attrs


def _warn_on_service_collision(provider: Any, requested_service: str) -> None:
  """Warns when reusing an already-installed MeterProvider for another role."""
  # pylint: disable-next=protected-access
  existing_service = provider._sdk_config.resource.attributes.get(
      "service.name", requested_service
  )
  if existing_service != requested_service:
    _logger.warning(
        "[otel] MeterProvider is already initialized with service.name=%s;"
        " reusing existing provider for %s (multi-role single-process mode).",
        existing_service,
        requested_service,
    )


def _shutdown_owner(owner: Any) -> None:
  """Unregisters atexit cleanup and shuts down an uncommitted/rejected resource."""
  if owner is not None:
    atexit.unregister(owner.shutdown)
    owner.shutdown()


def _commit_if_accepted(provider: Any, set_fn: Any, get_fn: Any) -> None:
  """Installs ``provider`` globally, or shuts it down if rejected by Once()."""
  if provider is None:
    return
  set_fn(provider)
  if get_fn() is not provider:
    _shutdown_owner(provider)


def _resource_identity(resource: Any) -> tuple[str, str]:
  attrs = resource.attributes
  return (
      str(attrs.get("tunix.role") or attrs["service.name"]),
      str(attrs.get("tunix.worker_id", "")),
  )


def _import_jsonl_exporter(export_dir: str) -> types.ModuleType | None:
  """Imports the optional JSONL exporter module or warns and returns None."""
  try:
    # pylint: disable-next=g-import-not-at-top
    from tunix.rl.common import otel_jsonl_exporter

    return otel_jsonl_exporter
  except ImportError as exc:
    _logger.warning(
        "[otel] JSONL OTel export disabled (export_dir=%s, %s; pip install"
        " 'google-tunix[otel]').",
        export_dir,
        exc,
    )
    return None


def _build_logger_provider(
    *,
    enabled: bool,
    resource: Any,
    endpoint: str,
    jsonl_flush_interval_ms: int,
    timeout_s: float,
    export_dir: str,
    jsonl_mod: types.ModuleType | None,
) -> Any:
  """Constructs an SDK ``LoggerProvider`` wired to owner-guarded exporters."""
  if not enabled:
    return None
  # pylint: disable=g-import-not-at-top
  from opentelemetry.sdk._logs import LoggerProvider
  from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
  # pylint: enable=g-import-not-at-top

  log_owner: Any = None
  provider = LoggerProvider(resource=resource, shutdown_on_exit=False)
  try:
    if export_dir:
      assert jsonl_mod is not None
      role, worker_id = _resource_identity(resource)
      jsonl = jsonl_mod.ChunkedJsonlLogExporter(
          export_dir, role=role, worker_id=worker_id
      )
      provider.add_log_record_processor(
          BatchLogRecordProcessor(
              cast(Any, _OwnerProcessExporter(jsonl)),
              schedule_delay_millis=jsonl_flush_interval_ms,
              max_export_batch_size=_JSONL_LOG_MAX_BATCH_SIZE,
              max_queue_size=_JSONL_LOG_MAX_QUEUE_SIZE,
          )
      )
    if endpoint:
      # pylint: disable-next=g-import-not-at-top
      from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter

      log_owner = OTLPLogExporter(endpoint=endpoint, timeout=timeout_s)
      provider.add_log_record_processor(
          BatchLogRecordProcessor(cast(Any, _OwnerProcessExporter(log_owner)))
      )
      log_owner = None
    return provider
  except Exception:
    _shutdown_owner(log_owner)
    _shutdown_owner(provider)
    raise


def _build_meter_provider(
    *,
    enabled: bool,
    resource: Any,
    endpoint: str,
    interval_ms: int,
    timeout_s: float,
    export_dir: str,
    jsonl_flush_interval_ms: int,
    jsonl_mod: types.ModuleType | None,
) -> Any:
  """Constructs an SDK ``MeterProvider`` with log-spaced s-buckets and delta gauges."""
  if not enabled:
    return None
  # pylint: disable=g-import-not-at-top
  from opentelemetry import metrics as otel_metrics
  from opentelemetry.sdk import metrics as sdk_metrics
  from opentelemetry.sdk.metrics import MeterProvider
  from opentelemetry.sdk.metrics import view as sdk_view
  from opentelemetry.sdk.metrics.export import AggregationTemporality
  from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
  # pylint: enable=g-import-not-at-top

  # Synchronous gauges (`_Gauge`) export with delta temporality so each step's
  # scalar is emitted only in the interval in which it was recorded.
  # pylint: disable=protected-access
  preferred_temporality = {sdk_metrics._Gauge: AggregationTemporality.DELTA}
  # pylint: enable=protected-access
  otlp_exporter: Any = None
  readers: list[Any] = []
  try:
    if endpoint:
      # pylint: disable-next=g-import-not-at-top
      from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter

      otlp_exporter = OTLPMetricExporter(
          endpoint=endpoint,
          timeout=timeout_s,
          preferred_temporality=preferred_temporality,
      )
      readers.append(
          PeriodicExportingMetricReader(
              cast(Any, _OwnerProcessExporter(otlp_exporter)),
              export_interval_millis=interval_ms,
          )
      )
      otlp_exporter = None
    if export_dir:
      assert jsonl_mod is not None
      role, worker_id = _resource_identity(resource)
      jsonl = jsonl_mod.ChunkedJsonlMetricExporter(
          export_dir,
          role=role,
          worker_id=worker_id,
          preferred_temporality=preferred_temporality,
          flush_interval_s=jsonl_flush_interval_ms / 1000.0,
      )
      # Insert ahead of OTLP so local/GCS JSONL flushes first on shutdown.
      readers.insert(
          0,
          PeriodicExportingMetricReader(
              cast(Any, _OwnerProcessExporter(jsonl)),
              export_interval_millis=interval_ms,
          ),
      )
    views = [
        sdk_view.View(
            instrument_type=otel_metrics.Histogram,
            instrument_unit="s",
            aggregation=sdk_view.ExplicitBucketHistogramAggregation(
                boundaries=SECONDS_HISTOGRAM_BOUNDARIES
            ),
        )
    ]
    return MeterProvider(
        resource=resource,
        metric_readers=readers,
        views=views,
        shutdown_on_exit=False,
    )
  except Exception:
    _shutdown_owner(otlp_exporter)
    for reader in readers:
      _shutdown_owner(reader)
    raise


def setup_metrics(
    *,
    service_name: str,
    endpoint: str = "",
    export_interval_ms: int = DEFAULT_EXPORT_INTERVAL_MS,
    export_timeout_s: float = DEFAULT_EXPORT_TIMEOUT_S,
    resource_attributes: Mapping[str, str] | None = None,
    export_dir: str | None = None,
    jsonl_flush_interval_ms: int = DEFAULT_JSONL_FLUSH_INTERVAL_MS,
) -> bool:
  """Installs global OpenTelemetry MeterProvider and LoggerProvider when enabled.

  Args:
    service_name: ``service.name`` resource attribute identifying the process
      role (for example ``tunix-orchestrator`` or ``tunix-rollout``).
    endpoint: OTLP collector endpoint (for example ``http://localhost:4317``);
      may be empty when ``export_dir`` is set for standalone JSONL export.
    export_interval_ms: Metric sampling and OTLP export interval in ms.
    export_timeout_s: OTLP gRPC export timeout in seconds.
    resource_attributes: Optional process-level resource attributes (such as
      ``tunix.worker_id``, ``tunix.role``, ``tunix.run_id``); empty values are
      omitted.
    export_dir: Optional directory or object-storage URI for chunked immutable
      JSONL export.
    jsonl_flush_interval_ms: Chunk flush cadence in ms for JSONL exporters.

  Returns:
    True when export is active in this process; False when disabled, when the
    OpenTelemetry SDK is unavailable, or in a forked child of the installer.

  Raises:
    ValueError: If the endpoint, interval, or timeout is malformed.
  """
  global _installed_pid, _active_sessions, _active_state
  cleaned_endpoint = endpoint.strip()
  cleaned_export_dir = (export_dir or "").strip()
  if not cleaned_endpoint and not cleaned_export_dir:
    return False
  normalized_endpoint = (
      normalize_endpoint(cleaned_endpoint) if cleaned_endpoint else ""
  )
  interval_ms, timeout_s, jsonl_flush_ms = _validate_timing(
      export_interval_ms, export_timeout_s, jsonl_flush_interval_ms
  )
  try:
    # pylint: disable=g-import-not-at-top
    from opentelemetry import _logs as otel_logs
    from opentelemetry import metrics as otel_metrics
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.resources import Resource
    from tunix.rl.common import lineage_otel
    from tunix.rl.common import otel_metrics as rl_otel_metrics
    # pylint: enable=g-import-not-at-top
  except ImportError as exc:
    _logger.warning(
        "[otel] OTel export requested (endpoint=%s, export_dir=%s) but"
        " required packages are not installed (%s; pip install"
        " 'google-tunix[otel]'); export stays disabled.",
        normalized_endpoint,
        cleaned_export_dir,
        exc,
    )
    return False
  if normalized_endpoint:
    try:
      # pylint: disable=g-import-not-at-top
      from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
      from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
      # pylint: enable=g-import-not-at-top

      del OTLPLogExporter, OTLPMetricExporter
    except ImportError as exc:
      _logger.warning(
          "[otel] OTLP gRPC export disabled (endpoint=%s, %s; pip install"
          " 'google-tunix[otel]').",
          normalized_endpoint,
          exc,
      )
      normalized_endpoint = ""
  jsonl_mod = (
      _import_jsonl_exporter(cleaned_export_dir) if cleaned_export_dir else None
  )
  if jsonl_mod is None:
    cleaned_export_dir = ""
  if not normalized_endpoint and not cleaned_export_dir:
    return False

  current_pid = os.getpid()
  with _setup_lock:
    if _installed_pid is not None and current_pid != _installed_pid:
      # Global OTel providers are set-once so a forked child cannot install its
      # own, and post-fork logging risks deadlocking native (C++) log sinks.
      return False
    existing_meter = otel_metrics.get_meter_provider()
    if _installed_pid == current_pid:
      if _active_state is None:
        return False
      if isinstance(existing_meter, MeterProvider):
        _warn_on_service_collision(existing_meter, service_name)
      _active_sessions += 1
      return True

    need_meter = not isinstance(existing_meter, MeterProvider)
    if not need_meter:
      _warn_on_service_collision(existing_meter, service_name)
    need_log = not isinstance(otel_logs.get_logger_provider(), LoggerProvider)

    attrs = _build_resource_attrs(service_name, resource_attributes)
    resource = Resource.create(attrs)
    logger_provider = _build_logger_provider(
        enabled=need_log,
        resource=resource,
        endpoint=normalized_endpoint,
        jsonl_flush_interval_ms=jsonl_flush_ms,
        timeout_s=timeout_s,
        export_dir=cleaned_export_dir,
        jsonl_mod=jsonl_mod,
    )
    try:
      meter_provider = _build_meter_provider(
          enabled=need_meter,
          resource=resource,
          endpoint=normalized_endpoint,
          interval_ms=interval_ms,
          timeout_s=timeout_s,
          export_dir=cleaned_export_dir,
          jsonl_flush_interval_ms=jsonl_flush_ms,
          jsonl_mod=jsonl_mod,
      )
    except Exception:
      _shutdown_owner(logger_provider)
      raise

    _commit_if_accepted(
        meter_provider,
        otel_metrics.set_meter_provider,
        otel_metrics.get_meter_provider,
    )
    _commit_if_accepted(
        logger_provider,
        otel_logs.set_logger_provider,
        otel_logs.get_logger_provider,
    )
    active_log = otel_logs.get_logger_provider()
    logs_active = isinstance(active_log, LoggerProvider)
    if logs_active:
      lineage_otel.install(active_log)
    active_meter = otel_metrics.get_meter_provider()
    metrics_active = isinstance(active_meter, MeterProvider)
    if metrics_active:
      rl_otel_metrics.register_trajectory_store_telemetry()
    if not (metrics_active or logs_active):
      return False
    _installed_pid = current_pid
    _active_sessions = 1
    _active_state = _ActiveOtelState(
        logger_provider=active_log if logs_active else None,
        owns_logger=(
            logger_provider is not None and active_log is logger_provider
        ),
        meter_provider=active_meter if metrics_active else None,
        owns_meter=(
            meter_provider is not None and active_meter is meter_provider
        ),
        timeout_ms=max(1, round(timeout_s * 1000)),
    )
    atexit.register(_atexit_shutdown)
    _logger.info(
        "[otel] OpenTelemetry export enabled (metrics=%s, event_logs=%s):"
        " endpoint=%s export_dir=%s service.name=%s interval=%dms"
        " attributes=%s",
        metrics_active,
        logs_active,
        normalized_endpoint,
        cleaned_export_dir,
        service_name,
        interval_ms,
        attrs,
    )
    return True


def _run_teardown(
    label: str, action: Callable[..., object], **kwargs: object
) -> None:
  try:
    action(**kwargs)
  except Exception:  # pylint: disable=broad-exception-caught
    _logger.warning("[otel] Failed to %s.", label, exc_info=True)


def _shutdown(*, force_all: bool = False) -> None:
  """Flushes or shuts down active OTel providers in the installing process."""
  global _active_sessions, _active_state
  if _active_state is None or _installed_pid != os.getpid():
    return
  with _setup_lock:
    if _installed_pid != os.getpid() or _active_state is None:
      return
    state = _active_state
    final = force_all or _active_sessions <= 1
    if final:
      _active_sessions = 0
      _active_state = None
      atexit.unregister(_atexit_shutdown)
    else:
      _active_sessions -= 1
  if state.logger_provider is not None:
    if final and state.owns_logger:
      _run_teardown("shut down logger provider", state.logger_provider.shutdown)
    else:
      _run_teardown(
          "flush logger provider",
          state.logger_provider.force_flush,
          timeout_millis=state.timeout_ms,
      )
  if state.meter_provider is not None:
    action = (
        state.meter_provider.shutdown
        if final and state.owns_meter
        else state.meter_provider.force_flush
    )
    label = (
        "shut down meter provider"
        if final and state.owns_meter
        else "flush meter provider"
    )
    _run_teardown(label, action, timeout_millis=state.timeout_ms)


def _atexit_shutdown() -> None:
  _shutdown(force_all=True)


def shutdown_metrics() -> None:
  """Flushes and shuts down OTel providers installed by `setup_metrics`.

  Call explicitly before process exit (e.g. via
  `@node_utils.flush_otel_on_exit`)
  when using thread-pool-backed exporters such as GCS/epath, since CPython's
  `atexit` fallback runs after `concurrent.futures` thread pools close. No-op
  when disabled, in forked children, or after final shutdown. Multi-role
  intermediate calls only flush; pre-installed external providers are flushed
  but never shut down.
  """
  _shutdown(force_all=False)
