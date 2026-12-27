"""Metric logger with a unified, protocol-based backend system."""

import collections
from collections.abc import Callable, Mapping
import dataclasses
import enum
import importlib.metadata
from typing import Any

from absl import logging
import jax
from metrax import logging as metrax_logging
import numpy as np
from tunix.utils import env_utils

LoggingBackend = metrax_logging.LoggingBackend
TensorboardBackend = metrax_logging.TensorboardBackend
WandbBackend = metrax_logging.WandbBackend
CluBackend = getattr(metrax_logging, "CluBackend", None)

METRICS_BACKEND_ENTRY_POINT_GROUP = "tunix.metrics_backends"
BUILTIN_BACKEND_NAMES = frozenset({
    "clu",
    "custom_backend",
    "tensorboard",
    "wandb",
})

# User backends MUST be factories (callables) to keep Options pure and copyable.
BackendFactory = Callable[[], LoggingBackend]
# External plugin `log_scalar()` implementations are called synchronously
# (including on the RL orchestrator asyncio event loop) and must stay
# non-blocking (enqueue in memory and flush off-thread).
BackendPluginFactory = Callable[["MetricsLoggerOptions"], LoggingBackend | None]


@dataclasses.dataclass
class MetricsLoggerOptions:
  """Metrics Logger options."""

  log_dir: str
  project_name: str = "tunix"
  run_name: str = ""
  flush_every_n_steps: int = 100
  # Keyword arguments for backend initialization. The key is the backend name
  # (e.g., 'wandb', 'clu', 'tensorboard' or 'custom_backend' which uses custom
  # LoggingBackend factories) and the value is a dictionary of
  # keyword arguments to be passed to the backend's constructor. Setting a
  # built-in backend entry ('wandb', 'tensorboard', or 'clu') to None disables
  # that backend.
  # External packages can also register plugins under the
  # 'tunix.metrics_backends' entry-point group; opt in via
  # backend_kwargs['<plugin_name>'] = {...} (or disable an inherited entry
  # with backend_kwargs['<plugin_name>'] = None).
  # For example:
  # backend_kwargs={
  #   'wandb': {
  #     'resume': 'must',
  #     'id': '12345',
  #     'project': 'my-project',
  #     'name': 'my-run',
  #   },
  #   'tensorboard': {
  #      'log_dir': '/path/to/log',
  #      'flush_every_n_steps': 100,
  #   }
  # }
  backend_kwargs: dict[str, dict[str, Any] | list[BackendFactory] | None] = (
      dataclasses.field(default_factory=dict)
  )
  # Optional run configuration / hyperparameters recorded by backends that
  # support run metadata (forwarded as `config` to `WandbBackend` unless
  # overridden in `backend_kwargs['wandb']['config']`, and readable by external
  # plugins even when `backend_kwargs['wandb']` is None).
  run_config: Mapping[str, object] | None = None

  def create_backends(self) -> list[LoggingBackend]:
    """Factory method to create a fresh set of live backends."""
    # Only create live backends on the main process.
    if jax.process_index() != 0:
      return []

    kwargs_dict = validate_backend_kwargs(self.backend_kwargs)

    # Case 1: Override. Use user-provided factories.
    if "custom_backend" in kwargs_dict and kwargs_dict["custom_backend"]:
      return [factory() for factory in kwargs_dict["custom_backend"]]

    run_config = _validate_run_config(self.run_config)

    # Case 2: Defaults.
    active_backends: list[LoggingBackend] = []
    try:
      _create_builtin_backends(self, kwargs_dict, run_config, active_backends)
      _load_entry_point_backends(self, kwargs_dict, active_backends)
    except Exception:
      _close_backends(active_backends)
      raise
    return active_backends


def validate_backend_kwargs(
    raw_backend_kwargs: object,
    *,
    key_prefix: str = "backend_kwargs",
    null_label: str = "None",
) -> dict[str, Any]:
  """Normalizes and validates `backend_kwargs`, failing fast on bad types."""
  if raw_backend_kwargs is None:
    return {}
  if not isinstance(raw_backend_kwargs, Mapping):
    raise TypeError(
        f"{key_prefix} must be a mapping or {null_label}, got"
        f" {type(raw_backend_kwargs).__name__}."
    )
  backend_kwargs = dict(raw_backend_kwargs)
  for name, val in backend_kwargs.items():
    if (
        name != "custom_backend"
        and val is not None
        and not isinstance(val, Mapping)
    ):
      raise TypeError(
          f"{key_prefix}[{name!r}] must be a mapping or {null_label}, got"
          f" {type(val).__name__}."
      )
  return backend_kwargs


def _validate_run_config(
    raw_run_config: object,
) -> Mapping[str, object] | None:
  """Validates `run_config`, failing fast on non-mapping values."""
  if raw_run_config is not None and not isinstance(raw_run_config, Mapping):
    raise TypeError(
        "run_config must be a mapping or None, got"
        f" {type(raw_run_config).__name__}."
    )
  return raw_run_config


def _create_builtin_backends(
    options: MetricsLoggerOptions,
    kwargs_dict: Mapping[str, Any],
    run_config: Mapping[str, object] | None,
    active_backends: list[LoggingBackend],
) -> None:
  """Instantiates built-in metrics backends unless disabled with None."""
  if env_utils.is_internal_env():
    clu_kwargs = kwargs_dict.get("clu", {})
    if clu_kwargs is None:
      return
    if CluBackend is None:
      raise ImportError(
          "Internal environment detected, but CluBackend not available."
      )
    active_backends.append(CluBackend(log_dir=options.log_dir, **clu_kwargs))
    return

  tb_kwargs = kwargs_dict.get("tensorboard", {})
  if tb_kwargs is not None:
    active_backends.append(
        TensorboardBackend(
            log_dir=options.log_dir,
            flush_every_n_steps=options.flush_every_n_steps,
            **tb_kwargs,
        )
    )
  wandb_kwargs = kwargs_dict.get("wandb", {})
  if wandb_kwargs is None:
    return
  if run_config is not None and "config" not in wandb_kwargs:
    wandb_kwargs = {**wandb_kwargs, "config": run_config}
  try:
    active_backends.append(
        WandbBackend(
            project=options.project_name,
            name=options.run_name,
            **wandb_kwargs,
        )
    )
  except (ImportError, Exception) as e:
    logging.info("WandbBackend skipped: %s", e)


def _close_backends(backends: list[LoggingBackend]) -> None:
  """Best-effort cleanup for partially created backends on init failure."""
  for backend in backends:
    try:
      backend.close()
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.warning(
          "Failed to close metrics backend %r during cleanup: %s", backend, e
      )


def _load_entry_point_backends(
    options: MetricsLoggerOptions,
    kwargs_dict: Mapping[str, Any],
    active_backends: list[LoggingBackend],
) -> None:
  """Instantiates external metrics backend plugins requested in `kwargs_dict`."""
  requested = sorted(
      name
      for name, val in kwargs_dict.items()
      if val is not None and name not in BUILTIN_BACKEND_NAMES
  )
  if not requested:
    return

  ep_by_name: dict[str, importlib.metadata.EntryPoint] = {}
  for ep in sorted(
      importlib.metadata.entry_points(group=METRICS_BACKEND_ENTRY_POINT_GROUP),
      key=lambda e: e.name,
  ):
    if ep.name in ep_by_name:
      if ep.name in requested:
        logging.warning("Duplicate metrics backend plugin %r ignored.", ep.name)
      continue
    ep_by_name[ep.name] = ep

  for name in requested:
    if name not in ep_by_name:
      raise ValueError(
          f"No metrics backend plugin registered for backend_kwargs[{name!r}]"
          f" in entry-point group {METRICS_BACKEND_ENTRY_POINT_GROUP!r}."
      )
    factory: BackendPluginFactory = ep_by_name[name].load()
    backend = factory(options)
    if backend is not None:
      active_backends.append(backend)


class Mode(str, enum.Enum):
  TRAIN = "train"
  EVAL = "eval"

  def __str__(self):
    return self.value


def _calculate_geometric_mean(x: np.ndarray) -> np.ndarray:
  """Calculates geometric mean of a batch of values."""
  return np.exp(np.mean(np.log(x)))  # pyrefly: ignore[bad-return]


# Mirrors `tunix.sft.utils._WEIGHTED_METRIC_FIELDS` / `WeightedMetricLike`
# without pulling `flax`/`nnx` dependencies into `metrics_logger`.
_WEIGHTED_METRIC_FIELDS = ("unreduced_sum", "denominator", "eps", "min_denom")

# Metric namespaces that already carry their own top-level prefix and should be
# logged directly under that namespace rather than nested under `actor/` or
# `metrics_prefix`.
TOP_LEVEL_METRIC_PREFIXES = ("rollout_corr/",)


def default_scalar_reducer(name: str) -> Callable[[Any], Any]:
  """Returns the canonical cross-microbatch reducer for a scalar metric name.

  Args:
    name: Metric key (with or without namespace prefix, e.g.
      ``"rollout_corr/logp_diff_max"`` or ``"is_ratio/min"``).

  Returns:
    ``np.max`` for ``_max``/``/max`` keys, ``np.nanmin`` for ``_min``/``/min``
    keys (treating ``NaN`` from empty or all-masked microbatches as missing
    data, whereas ``_max``/``/max`` keeps ``np.max``), ``np.sum`` for
    ``_count``/``/count`` keys, and ``np.mean`` otherwise.
  """
  if name.endswith(("_max", "/max")):
    return np.max
  if name.endswith(("_min", "/min")):
    return np.nanmin
  if name.endswith(("_count", "/count")):
    return np.sum
  return np.mean


def _reduce_weighted_metric(val: Any) -> float | None:
  """Reduces a single or microbatch-stacked `WeightedMetricLike` to a float."""
  reduce_fn = getattr(type(val), "reduce", None)
  try:
    if callable(reduce_fn):
      return float(reduce_fn([val]))
    num = float(np.sum(np.asarray(val.unreduced_sum, dtype=np.float64)))
    denom = float(np.sum(np.asarray(val.denominator, dtype=np.float64)))
    if val.eps is not None:
      denom += float(val.eps)
    if val.min_denom is not None:
      denom = max(denom, float(val.min_denom))
    return float(num / denom) if denom else 0.0
  except Exception as exc:  # pylint: disable=broad-exception-caught
    logging.warning(
        "Failed to reduce weighted metric %s: %s", type(val).__name__, exc
    )
    return None


def extract_scalar(
    val: Any,
    aggregation_fn: Callable[[Any], Any] | None = None,
) -> float | None:
  """Safely extracts a scalar float from arrays, tensors, or WeightedMetrics.

  Args:
    val: Scalar, NumPy/JAX array, ``WeightedMetricLike`` (including
      microbatch-stacked ``WeightedMetric`` or ``PearsonMetric``), or metric
      object exposing ``compute()``.
    aggregation_fn: Optional reduction applied to non-weighted scalar/array
      values (e.g. ``np.max``, ``np.nanmin``, ``np.sum``). When ``None``,
      multi-element arrays default to ``np.mean``.

  Returns:
    The reduced Python ``float``, or ``None`` if ``val`` is ``None``, empty,
    all-``NaN`` floating input under ``np.nanmin``, or cannot be
    computed/converted.
  """
  if val is None:
    return None
  if all(hasattr(val, field) for field in _WEIGHTED_METRIC_FIELDS):
    return _reduce_weighted_metric(val)
  if hasattr(val, "compute") and callable(val.compute):
    try:
      val = val.compute()
    except Exception:  # pylint: disable=broad-exception-caught
      return None
  try:
    arr = np.asarray(val)
    if arr.size == 0:
      return None
    if aggregation_fn is not None:
      if (
          aggregation_fn is np.nanmin
          and np.issubdtype(arr.dtype, np.floating)
          and np.all(np.isnan(arr))
      ):
        return None
      arr = np.asarray(aggregation_fn(arr))
      if arr.size == 0:
        return None
    return float(arr.item()) if arr.size == 1 else float(np.mean(arr))
  except Exception:  # pylint: disable=broad-exception-caught
    return None


class MetricsLogger:
  """Simple Metrics logger.

  Log metrics to multiple backends. If no backends are specified, it will log to
  the default backends.
  """

  def __init__(
      self,
      metrics_logger_options: MetricsLoggerOptions | None = None,
  ):
    self._metrics = {}
    self._backends = (
        metrics_logger_options.create_backends()
        if metrics_logger_options
        else []
    )
    if metrics_logger_options and jax.process_index() == 0:
      for backend in self._backends:
        jax.monitoring.register_scalar_listener(backend.log_scalar)

  def log(
      self,
      metrics_prefix: str,
      metric_name: str,
      scalar_value: float | np.ndarray,
      mode: Mode | str,
      step: int,
  ):
    """Logs the scalar metric value to local history and via jax.monitoring."""
    prefix_metrics = self._metrics.setdefault(metrics_prefix, {})
    mode_metrics = prefix_metrics.setdefault(
        mode, collections.defaultdict(list)
    )
    mode_metrics[metric_name].append(scalar_value)

    jax.monitoring.record_scalar(
        f"{metrics_prefix}/{mode}/{metric_name}", scalar_value, step=step  # pyrefly: ignore[bad-argument-type]
    )

  def metric_exists(
      self, metrics_prefix, metric_name: str, mode: Mode | str
  ) -> bool:
    """Checks if the metric exists for the given metric name and mode."""
    if metrics_prefix not in self._metrics:
      return False
    if mode not in self._metrics[metrics_prefix]:
      return False
    return metric_name in self._metrics[metrics_prefix][mode]

  def get_metric(self, metrics_prefix, metric_name: str, mode: Mode | str):
    """Returns the mean metric value for the given metric name and mode."""
    if not self.metric_exists(metrics_prefix, metric_name, mode):
      raise ValueError(
          f"Metric '{metrics_prefix}/{mode}/{metric_name}' not found."
      )
    values = np.stack(self._metrics[metrics_prefix][mode][metric_name])
    if metric_name == "perplexity":
      return _calculate_geometric_mean(values)
    return np.mean(values)

  def get_metric_history(
      self, metrics_prefix, metric_name: str, mode: Mode | str
  ):
    """Returns all past metric values for the given metric name and mode."""
    if not self.metric_exists(metrics_prefix, metric_name, mode):
      raise ValueError(
          f" Metric '{metrics_prefix}/{mode}/{metric_name}' not found."
          f" Available metrics for mode '{mode}':"
          f" {list(self._metrics[metrics_prefix][mode].keys())}"
      )
    return np.stack(self._metrics[metrics_prefix][mode][metric_name])

  def close(self):
    """Closes all registered logging backends."""
    for backend in self._backends:
      backend.close()
    try:
      jax.monitoring.clear_event_listeners()
    except Exception:  # pylint: disable=broad-exception-caught
      # We didn't register the scalar listener, so this is expected.
      pass
