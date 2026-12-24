"""Progress bar."""

import sys

from absl import logging
from tqdm import auto
from tunix.sft import metrics_logger as ml


def _is_in_ipython() -> bool:
  """Returns True if running in an IPython environment."""
  ipython = sys.modules.get("IPython")
  if ipython is not None and hasattr(ipython, "get_ipython"):
    return ipython.get_ipython() is not None
  return False


tqdm = auto.tqdm


class ProgressBar:
  """Progress bar."""

  def __init__(
      self,
      metrics_prefix: str,
      metrics_logger: ml.MetricsLogger,
      initial_steps: int,
      max_steps: int,
      description: str | None = None,
  ):
    # Initialise progress bar.
    self.tqdm_bar = tqdm(
        total=max_steps,
        initial=initial_steps,
        desc=description,
        unit="step",
        dynamic_ncols=True,
        leave=True,
        bar_format=(
            "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, "
            "{rate_fmt}{postfix}]"
        ),
        # Disable progress bar if not in IPython or TTY.
        disable=not (_is_in_ipython() or sys.stderr.isatty()),
    )

    # Also, initialise a dictionary for metrics.
    self.metrics = {}
    self.initial_steps = initial_steps
    self.max_steps = max_steps
    self.metrics_prefix = metrics_prefix
    self.metrics_logger = metrics_logger
    self.description = description
    self.disable_warning_for_metrics = {"learning_rate"}

  def _update_metric(self, metric_name: str, mode: ml.Mode, ndigits: int = 3):
    """Update metric corresponding to `metric_name`."""

    mode_str = str(mode)
    if self.metrics_logger.metric_exists(
        self.metrics_prefix, metric_name, mode
    ):
      self.metrics[f"{self.metrics_prefix}_{mode_str}_{metric_name}"] = round(
          self.metrics_logger.get_metric(
              self.metrics_prefix, metric_name, mode
          ).item(),
          ndigits,
      )
    elif metric_name not in self.disable_warning_for_metrics:
      logging.warning(
          "Metric %s not found for mode %s. Not logging metric.",
          metric_name,
          mode_str,
      )

  def update_metrics(
      self, metric_names: list[str], mode: ml.Mode, ndigits: int = 3
  ):
    """Update metrics corresponding to `metric_names`."""

    for metric_name in metric_names:
      self._update_metric(metric_name, mode, ndigits)

  def _sort_metrics(self):
    """Sort metrics by mode."""
    sorted_metrics = {}

    # Keys are `{prefix}_{mode}_{name}`, and the prefix may itself hold
    # underscores, so match on the whole `{prefix}_{mode}_` start.
    for mode in (ml.Mode.TRAIN, ml.Mode.EVAL):
      mode_prefix = f"{self.metrics_prefix}_{str(mode)}_"
      for prefix_mode_metric_name, metric_value in self.metrics.items():
        if prefix_mode_metric_name.startswith(mode_prefix):
          sorted_metrics[prefix_mode_metric_name] = metric_value

    self.metrics = sorted_metrics

  def update(self, n: int = 1):
    """Update progress bar."""
    if self.metrics:
      self._sort_metrics()
      self.tqdm_bar.set_postfix(self.metrics)
    self.tqdm_bar.update(n)

  def close(self):
    del self.metrics
    self.tqdm_bar.close()
