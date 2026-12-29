"""Metrics logger unittest."""

import copy
import importlib.metadata
import os
import tempfile
import types
from unittest import mock

import warnings
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import metrax.logging as metrax_logging
import numpy as np
from tunix.sft import metrics_logger
from tunix.sft import utils as sft_utils
from tunix.utils import env_utils


def _fake_ep(name: str, factory=None, *, err=None) -> mock.Mock:
  ep = mock.Mock(spec=importlib.metadata.EntryPoint)
  ep.name = name
  ep.load.configure_mock(side_effect=err, return_value=factory)
  return ep


class MetricLoggerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._temp_dir_obj = tempfile.TemporaryDirectory()
    self.log_dir = self._temp_dir_obj.name
    self.mock_backends = []
    self.mock_entry_points = self.enter_context(
        mock.patch.object(importlib.metadata, "entry_points", return_value=())
    )

    if env_utils.is_internal_env():
      self.mock_backends.append(
          self.enter_context(
              mock.patch.object(metrics_logger, "CluBackend")
          )
      )
    else:
      self.mock_backends.append(
          self.enter_context(
              mock.patch.object(metrics_logger, "TensorboardBackend")
          )
      )
      self.mock_backends.append(
          self.enter_context(
              mock.patch.object(metrics_logger, "WandbBackend")
          )
      )

  @mock.patch.object(jax.monitoring, "register_scalar_listener")
  def test_custom_backends_override_defaults(self, mock_register):
    """Tests that providing a 'backends' list overrides the defaults."""
    mock_backend_instance = mock.Mock(spec=metrax_logging.LoggingBackend)
    mock_factory = mock.Mock(return_value=mock_backend_instance)
    options = metrics_logger.MetricsLoggerOptions(
        log_dir=self.log_dir,
        backend_kwargs={"custom_backend": [mock_factory]},
    )

    logger = metrics_logger.MetricsLogger(metrics_logger_options=options)
    for backend_mock in self.mock_backends:
      backend_mock.assert_not_called()
    mock_factory.assert_called_once()
    self.assertIn(mock_backend_instance, logger._backends)
    self.assertLen(logger._backends, 1)
    mock_register.assert_called_once_with(mock_backend_instance.log_scalar)

    logger.close()
    mock_backend_instance.close.assert_called_once()

  @mock.patch.object(jax.monitoring, "register_scalar_listener")
  def test_defaults_are_used_when_no_backends_provided(self, mock_register):
    """Tests that defaults are created when 'backends' is None."""
    options = metrics_logger.MetricsLoggerOptions(log_dir=self.log_dir)

    logger = metrics_logger.MetricsLogger(metrics_logger_options=options)

    for backend_mock in self.mock_backends:
      backend_mock.assert_called_once()
      self.assertIn(backend_mock.return_value, logger._backends)

    self.assertLen(logger._backends, len(self.mock_backends))
    self.assertEqual(mock_register.call_count, len(self.mock_backends))

    logger.close()
    for backend_mock in self.mock_backends:
      backend_mock.return_value.close.assert_called_once()

  @mock.patch.object(jax.monitoring, "register_scalar_listener")
  def test_logger_handles_missing_wandb_gracefully(self, mock_register):
    """Tests that the logger doesn't crash if wandb is not installed."""
    # wandb is not supported in internal environment.
    if env_utils.is_internal_env():
      return

    mock_tensorboard_instance = self.mock_backends[0].return_value
    mock_wandb_backend = self.mock_backends[1]
    mock_wandb_backend.side_effect = ImportError("W&B not installed")
    options = metrics_logger.MetricsLoggerOptions(log_dir=self.log_dir)

    logger = metrics_logger.MetricsLogger(metrics_logger_options=options)
    self.assertIn(mock_tensorboard_instance, logger._backends)
    self.assertLen(logger._backends, 1)
    mock_register.assert_called_once_with(mock_tensorboard_instance.log_scalar)

    logger.close()
    mock_tensorboard_instance.close.assert_called_once()

  def test_options_deepcopy_safety(self):
    """Tests that deepcopying options and creating new loggers is safe."""
    options1 = metrics_logger.MetricsLoggerOptions(log_dir=self.log_dir)
    logger1 = metrics_logger.MetricsLogger(metrics_logger_options=options1)
    for backend_mock in self.mock_backends:
      self.assertEqual(backend_mock.call_count, 1)

    options2 = copy.deepcopy(options1)
    new_log_dir = os.path.join(self.log_dir, "critic")
    options2.log_dir = new_log_dir
    logger2 = metrics_logger.MetricsLogger(metrics_logger_options=options2)

    for backend_mock in self.mock_backends:
      self.assertEqual(backend_mock.call_count, 2)

    if env_utils.is_internal_env():
      self.mock_backends[0].assert_called_with(log_dir=new_log_dir)
    else:
      self.mock_backends[0].assert_called_with(
          log_dir=new_log_dir,
          flush_every_n_steps=100,
      )

    logger1.close()
    logger2.close()

  @mock.patch.object(jax.monitoring, "record_scalar")
  def test_log_metrics(self, mock_record_scalar):
    options = metrics_logger.MetricsLoggerOptions(
        log_dir=self.log_dir, backend_kwargs={"custom_backend": []}
    )
    logger = metrics_logger.MetricsLogger(metrics_logger_options=options)
    logger.log("test_prefix", "loss", 0.1, metrics_logger.Mode.TRAIN, 1)
    logger.log("test_prefix", "loss", 0.05, metrics_logger.Mode.TRAIN, 2)
    mock_record_scalar.assert_has_calls([
        mock.call("test_prefix/train/loss", 0.1, step=1),
        mock.call("test_prefix/train/loss", 0.05, step=2),
    ])
    self.assertTrue(logger.metric_exists("test_prefix", "loss", "train"))
    self.assertAlmostEqual(
        logger.get_metric("test_prefix", "loss", "train"), 0.075
    )
    history = logger.get_metric_history("test_prefix", "loss", "train")
    self.assertLen(history, 2)
    self.assertAlmostEqual(history[0], 0.1)
    self.assertAlmostEqual(history[1], 0.05)

  @mock.patch.object(jax.monitoring, "record_scalar")
  def test_log_perplexity(self, mock_record_scalar):
    options = metrics_logger.MetricsLoggerOptions(
        log_dir=self.log_dir, backend_kwargs={"custom_backend": []}
    )
    logger = metrics_logger.MetricsLogger(metrics_logger_options=options)
    logger.log("test_prefix", "perplexity", 10.0, metrics_logger.Mode.EVAL, 1)
    logger.log("test_prefix", "perplexity", 100.0, metrics_logger.Mode.EVAL, 2)
    mock_record_scalar.assert_has_calls([
        mock.call("test_prefix/eval/perplexity", 10.0, step=1),
        mock.call("test_prefix/eval/perplexity", 100.0, step=2),
    ])
    self.assertTrue(logger.metric_exists("test_prefix", "perplexity", "eval"))
    self.assertAlmostEqual(
        logger.get_metric("test_prefix", "perplexity", "eval"), 31.6227766
    )

  @mock.patch.object(jax, "process_index", return_value=1)
  @mock.patch.object(jax.monitoring, "register_scalar_listener")
  def test_no_backends_on_secondary_process(
      self,
      mock_register,
      mock_jax_process_index,
  ):
    del mock_jax_process_index
    options = metrics_logger.MetricsLoggerOptions(log_dir=self.log_dir)
    logger = metrics_logger.MetricsLogger(metrics_logger_options=options)
    for backend_mock in self.mock_backends:
      backend_mock.assert_not_called()
    self.assertEmpty(logger._backends)
    mock_register.assert_not_called()
    logger.close()

  @mock.patch.object(env_utils, "is_internal_env", return_value=True)
  def test_raises_when_clu_backend_missing_in_internal_env(
      self, mock_is_internal_env
  ):
    del mock_is_internal_env
    # We need to patch CluBackend to be None in the module.
    with mock.patch.object(metrics_logger, "CluBackend", new=None):
      options = metrics_logger.MetricsLoggerOptions(log_dir=self.log_dir)
      with self.assertRaisesRegex(
          ImportError,
          "Internal environment detected, but CluBackend not available.",
      ):
        options.create_backends()

  def test_backend_kwargs_are_passed_to_backends(self):
    """Tests that backend_kwargs are passed to the backends initialization."""
    mock_wandb = mock.Mock()
    options = metrics_logger.MetricsLoggerOptions(
        log_dir=self.log_dir,
        backend_kwargs={
            "wandb": {
                "resume": "must",
                "id": "12345",
                "settings": mock_wandb.Settings(console="off"),
            },
            "tensorboard": {"flush_interval_s": 10.0},
            "clu": {"some_arg": "value"},
        },
    )

    # Trigger backend creation
    _ = metrics_logger.MetricsLogger(metrics_logger_options=options)

    if env_utils.is_internal_env():
      self.mock_backends[0].assert_called_once_with(
          log_dir=self.log_dir, **options.backend_kwargs["clu"]
      )
    else:
      self.mock_backends[0].assert_called_once_with(
          log_dir=self.log_dir,
          flush_every_n_steps=100,
          **options.backend_kwargs["tensorboard"],
      )
      self.mock_backends[1].assert_called_once_with(
          project="tunix",
          name="",
          resume="must",
          id="12345",
          settings=mock_wandb.Settings.return_value,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="suffix_underscore_max",
          name="rollout_corr/logp_diff_max",
          expected=np.max,
      ),
      dict(
          testcase_name="suffix_slash_max",
          name="is_ratio/max",
          expected=np.max,
      ),
      dict(
          testcase_name="suffix_underscore_min",
          name="rollout_corr/is_weight_min",
          expected=np.nanmin,
      ),
      dict(
          testcase_name="suffix_slash_min",
          name="is_ratio/min",
          expected=np.nanmin,
      ),
      dict(
          testcase_name="suffix_underscore_count",
          name="rollout_corr/seq_error_masked_count",
          expected=np.sum,
      ),
      dict(
          testcase_name="suffix_slash_count",
          name="rollout/count",
          expected=np.sum,
      ),
      dict(
          testcase_name="default_mean",
          name="gradient_norm",
          expected=np.mean,
      ),
  )
  def test_default_scalar_reducer(self, name, expected):
    self.assertIs(metrics_logger.default_scalar_reducer(name), expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="max_reducer",
          values=np.array([0.8, 28.4, 1.1, 0.9]),
          aggregation_fn=np.max,
          expected=28.4,
      ),
      dict(
          testcase_name="custom_percentile",
          values=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
          aggregation_fn=lambda arr: float(np.percentile(arr, 75)),
          expected=4.0,
      ),
      dict(
          testcase_name="default_none_uses_mean",
          values=np.array([2.0, 4.0, 6.0]),
          aggregation_fn=None,
          expected=4.0,
      ),
      dict(
          testcase_name="scalar_with_custom_fn",
          values=0.5,
          aggregation_fn=float,
          expected=0.5,
      ),
  )
  def test_extract_scalar_applies_aggregation_fn(
      self, values, aggregation_fn, expected
  ):
    result = metrics_logger.extract_scalar(
        values, aggregation_fn=aggregation_fn
    )
    self.assertIsNotNone(result)
    self.assertAlmostEqual(result, expected, places=9)

  def test_extract_scalar_empty_array_returns_none(self):
    self.assertIsNone(metrics_logger.extract_scalar(np.array([])))
    self.assertIsNone(
        metrics_logger.extract_scalar(np.array([]), aggregation_fn=np.max)
    )

  def test_extract_scalar_nanmin_skips_nans_and_returns_none_when_all_nan(
      self,
  ):
    val = metrics_logger.extract_scalar(
        np.array([0.95, np.nan, 0.88], dtype=np.float32),
        aggregation_fn=np.nanmin,
    )
    self.assertIsNotNone(val)
    self.assertAlmostEqual(val, 0.88, places=6)
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      self.assertIsNone(
          metrics_logger.extract_scalar(
              np.array([np.nan, np.nan], dtype=np.float32),
              aggregation_fn=np.nanmin,
          )
      )
    self.assertEmpty(
        [w for w in caught if issubclass(w.category, RuntimeWarning)]
    )

  def test_extract_scalar_weighted_metric_reduces_globally_not_by_microbatch(
      self,
  ):
    # Microbatch 0 has 1 token (mean 1.0); microbatch 1 has 99 tokens
    # (mean 9/99). True global weighted mean is 10/100 = 0.1, NOT 0.545.
    stacked = sft_utils.WeightedMetric(
        unreduced_sum=jnp.array([1.0, 9.0]),
        denominator=jnp.array([1.0, 99.0]),
        min_denom=1.0,
    )
    stacked_val = metrics_logger.extract_scalar(stacked)
    self.assertIsNotNone(stacked_val)
    self.assertAlmostEqual(stacked_val, 0.1)

    with_eps = sft_utils.WeightedMetric(
        unreduced_sum=jnp.array([2.0, 6.0]),
        denominator=jnp.array([1.0, 2.0]),
        eps=1.0,
    )
    eps_val = metrics_logger.extract_scalar(with_eps)
    self.assertIsNotNone(eps_val)
    self.assertAlmostEqual(eps_val, 2.0)

    zero_denom = sft_utils.WeightedMetric(
        unreduced_sum=jnp.array([0.0, 0.0]),
        denominator=jnp.array([0.0, 0.0]),
    )
    self.assertEqual(metrics_logger.extract_scalar(zero_denom), 0.0)

    clamped_min_denom = sft_utils.WeightedMetric(
        unreduced_sum=jnp.array([2.0, 2.0]),
        denominator=jnp.array([0.5, 0.5]),
        min_denom=2.0,
    )
    clamped_val = metrics_logger.extract_scalar(clamped_min_denom)
    self.assertIsNotNone(clamped_val)
    self.assertAlmostEqual(clamped_val, 2.0)

    bad_eps = types.SimpleNamespace(
        unreduced_sum=jnp.array([1.0, 2.0]),
        denominator=jnp.array([1.0, 2.0]),
        eps=np.array([1.0, 2.0]),
        min_denom=None,
    )
    self.assertIsNone(metrics_logger.extract_scalar(bad_eps))

  def test_extract_scalar_invokes_custom_weighted_metric_reduce(self):
    class _CustomReducibleMetric(sft_utils.WeightedMetric):

      @classmethod
      def reduce(cls, values):
        vals = list(values)
        return float(
            np.max(vals[0].unreduced_sum) - np.min(vals[0].denominator)
        )

    metric = _CustomReducibleMetric(
        unreduced_sum=jnp.array([1.0, 5.0]),
        denominator=jnp.array([2.0, 4.0]),
    )
    reduced = metrics_logger.extract_scalar(metric)
    self.assertIsNotNone(reduced)
    self.assertAlmostEqual(reduced, 3.0)

  def test_entry_point_plugins_explicit_opt_in_and_opt_out(self):
    b_a, b_z = [mock.Mock(spec=metrax_logging.LoggingBackend) for _ in range(2)]
    ep_unrequested = _fake_ep("unrequested", mock.Mock())
    ep_off = _fake_ep("off", mock.Mock())
    f_none = mock.Mock(return_value=None)
    self.mock_entry_points.return_value = [
        _fake_ep("z", mock.Mock(return_value=b_z)),
        ep_unrequested,
        ep_off,
        _fake_ep("none", f_none),
        _fake_ep("a", mock.Mock(return_value=b_a)),
    ]
    opts = metrics_logger.MetricsLoggerOptions(
        log_dir=self.log_dir,
        backend_kwargs={"z": {}, "a": {"k": 1}, "none": {}, "off": None},
    )
    logger = metrics_logger.MetricsLogger(metrics_logger_options=opts)
    try:
      self.mock_entry_points.assert_called_once_with(
          group=metrics_logger.METRICS_BACKEND_ENTRY_POINT_GROUP
      )
      self.assertEqual(logger._backends[len(self.mock_backends) :], [b_a, b_z])
      f_none.assert_called_once_with(opts)
      ep_unrequested.load.assert_not_called()
      ep_off.load.assert_not_called()
      logger.log("m", "loss", 0.25, metrics_logger.Mode.TRAIN, 5)
      b_a.log_scalar.assert_called_once_with("m/train/loss", 0.25, step=5)
    finally:
      logger.close()
    b_a.close.assert_called_once_with()
    b_z.close.assert_called_once_with()

  def test_entry_point_plugins_not_queried_when_unrequested(self):
    ep = _fake_ep("installed", mock.Mock())
    self.mock_entry_points.return_value = [ep]
    for backend_kwargs in ({}, {"off": None}):
      with self.subTest(backend_kwargs=backend_kwargs):
        self.mock_entry_points.reset_mock()
        opts = metrics_logger.MetricsLoggerOptions(
            self.log_dir, backend_kwargs=backend_kwargs
        )
        backends = opts.create_backends()
        self.assertLen(backends, len(self.mock_backends))
        self.mock_entry_points.assert_not_called()
        ep.load.assert_not_called()

  def test_entry_point_plugin_type_validation_and_unknown_plugin_raises(self):
    bad_ep = _fake_ep("p", mock.Mock())
    self.mock_entry_points.return_value = [bad_ep]
    bad_opts = metrics_logger.MetricsLoggerOptions(
        self.log_dir, backend_kwargs={"p": "invalid"}  # type: ignore
    )
    with self.assertRaisesRegex(TypeError, r"backend_kwargs\['p'\]"):
      bad_opts.create_backends()
    bad_ep.load.assert_not_called()
    for backend_mock in self.mock_backends:
      backend_mock.assert_not_called()

    self.mock_entry_points.return_value = ()
    unknown_opts = metrics_logger.MetricsLoggerOptions(
        self.log_dir, backend_kwargs={"typo_plugin": {"k": 1}}
    )
    with self.assertRaisesRegex(ValueError, r"backend_kwargs\['typo_plugin'\]"):
      unknown_opts.create_backends()
    for backend_mock in self.mock_backends:
      backend_mock.return_value.close.assert_called_once_with()

  def test_entry_point_configured_plugin_error_raises_and_closes_backends(self):
    earlier = mock.Mock(spec=metrax_logging.LoggingBackend)
    for err_ep in (
        _fake_ep("z_bad", err=ImportError("missing dep")),
        _fake_ep("z_bad", mock.Mock(side_effect=RuntimeError("bad cfg"))),
    ):
      with self.subTest(err_ep=err_ep):
        earlier.reset_mock()
        for backend_mock in self.mock_backends:
          backend_mock.reset_mock()
        self.mock_entry_points.return_value = [
            _fake_ep("a_ok", mock.Mock(return_value=earlier)),
            err_ep,
        ]
        opts = metrics_logger.MetricsLoggerOptions(
            self.log_dir, backend_kwargs={"a_ok": {}, "z_bad": {"k": 1}}
        )
        with self.assertRaises((ImportError, RuntimeError)):
          opts.create_backends()
        earlier.close.assert_called_once_with()
        for backend_mock in self.mock_backends:
          backend_mock.return_value.close.assert_called_once_with()

  def test_entry_point_duplicate_plugin_name_ignored(self):
    first = mock.Mock(spec=metrax_logging.LoggingBackend)
    dup_ep = _fake_ep("dup", mock.Mock())
    self.mock_entry_points.return_value = [
        _fake_ep("dup", mock.Mock(return_value=first)),
        dup_ep,
    ]
    opts = metrics_logger.MetricsLoggerOptions(
        self.log_dir, backend_kwargs={"dup": {}}
    )
    with self.assertLogs(level="WARNING") as logs:
      backends = opts.create_backends()
    self.assertEqual(backends[len(self.mock_backends) :], [first])
    dup_ep.load.assert_not_called()
    self.assertIn(
        "Duplicate metrics backend plugin 'dup'", "\n".join(logs.output)
    )

  def test_entry_point_plugins_skipped_on_custom_or_secondary(self):
    ep = _fake_ep("p", mock.Mock())
    self.mock_entry_points.return_value = [ep]
    custom = mock.Mock(spec=metrax_logging.LoggingBackend)
    opts = metrics_logger.MetricsLoggerOptions(
        self.log_dir,
        backend_kwargs={"custom_backend": [lambda: custom], "p": {}},
    )
    self.assertEqual(opts.create_backends(), [custom])
    with mock.patch.object(jax, "process_index", return_value=1):
      self.assertEmpty(
          metrics_logger.MetricsLoggerOptions(
              self.log_dir, backend_kwargs={"p": {}}
          ).create_backends()
      )
    self.mock_entry_points.assert_not_called()
    ep.load.assert_not_called()

  @mock.patch.object(env_utils, "is_internal_env", return_value=False)
  def test_disable_external_builtin_backends_with_none(
      self, mock_is_internal_env
  ):
    del mock_is_internal_env
    with (
        mock.patch.object(metrics_logger, "TensorboardBackend") as mock_tb,
        mock.patch.object(metrics_logger, "WandbBackend") as mock_wandb,
        mock.patch.object(metrics_logger.logging, "info") as mock_info,
    ):
      # Disable wandb only: TensorBoard runs, W&B is skipped without hitting
      # the exception fallback.
      opts = metrics_logger.MetricsLoggerOptions(
          log_dir=self.log_dir, backend_kwargs={"wandb": None}
      )
      backends = opts.create_backends()
      self.assertEqual(backends, [mock_tb.return_value])
      mock_tb.assert_called_once_with(
          log_dir=self.log_dir, flush_every_n_steps=100
      )
      mock_wandb.assert_not_called()
      mock_info.assert_not_called()

      # Disable tensorboard only.
      mock_tb.reset_mock()
      mock_wandb.reset_mock()
      opts = metrics_logger.MetricsLoggerOptions(
          log_dir=self.log_dir, backend_kwargs={"tensorboard": None}
      )
      backends = opts.create_backends()
      self.assertEqual(backends, [mock_wandb.return_value])
      mock_tb.assert_not_called()
      mock_wandb.assert_called_once_with(project="tunix", name="")

      # Disable both built-ins for a plugin-only run.
      mock_tb.reset_mock()
      mock_wandb.reset_mock()
      plugin_backend = mock.Mock(spec=metrax_logging.LoggingBackend)
      plugin_factory = mock.Mock(return_value=plugin_backend)
      self.mock_entry_points.return_value = [
          _fake_ep("my_plugin", plugin_factory)
      ]
      opts = metrics_logger.MetricsLoggerOptions(
          log_dir=self.log_dir,
          backend_kwargs={
              "wandb": None,
              "tensorboard": None,
              "my_plugin": {},
          },
          run_config={"lr": 1e-4},
      )
      backends = opts.create_backends()
      self.assertEqual(backends, [plugin_backend])
      mock_tb.assert_not_called()
      mock_wandb.assert_not_called()
      mock_info.assert_not_called()
      plugin_factory.assert_called_once_with(opts)
      self.assertEqual(opts.run_config, {"lr": 1e-4})

      # Disable both built-ins with no plugins -> empty list.
      self.mock_entry_points.return_value = ()
      opts = metrics_logger.MetricsLoggerOptions(
          log_dir=self.log_dir,
          backend_kwargs={"wandb": None, "tensorboard": None},
      )
      self.assertEmpty(opts.create_backends())

  @mock.patch.object(env_utils, "is_internal_env", return_value=True)
  def test_disable_clu_backend_with_none_in_internal_env(
      self, mock_is_internal_env
  ):
    del mock_is_internal_env
    with mock.patch.object(metrics_logger, "CluBackend") as mock_clu:
      opts = metrics_logger.MetricsLoggerOptions(
          log_dir=self.log_dir, backend_kwargs={"clu": None}
      )
      self.assertEmpty(opts.create_backends())
      mock_clu.assert_not_called()

      plugin_backend = mock.Mock(spec=metrax_logging.LoggingBackend)
      self.mock_entry_points.return_value = [
          _fake_ep("plugin", mock.Mock(return_value=plugin_backend))
      ]
      opts = metrics_logger.MetricsLoggerOptions(
          log_dir=self.log_dir, backend_kwargs={"clu": None, "plugin": {}}
      )
      self.assertEqual(opts.create_backends(), [plugin_backend])
      mock_clu.assert_not_called()

    # Disabling CLU also skips the missing-CluBackend ImportError.
    with mock.patch.object(metrics_logger, "CluBackend", new=None):
      self.mock_entry_points.return_value = ()
      opts = metrics_logger.MetricsLoggerOptions(
          log_dir=self.log_dir, backend_kwargs={"clu": None}
      )
      self.assertEmpty(opts.create_backends())

  @parameterized.named_parameters(
      dict(testcase_name="wandb_str", key="wandb", bad_val="invalid"),
      dict(testcase_name="tensorboard_int", key="tensorboard", bad_val=123),
      dict(testcase_name="clu_list", key="clu", bad_val=["bad"]),
      dict(testcase_name="plugin_str", key="p", bad_val="invalid"),
  )
  def test_backend_kwargs_invalid_entry_raises_type_error(self, key, bad_val):
    for is_internal in (False, True):
      with self.subTest(is_internal=is_internal):
        with (
            mock.patch.object(
                env_utils, "is_internal_env", return_value=is_internal
            ),
            mock.patch.object(metrics_logger, "CluBackend") as mock_clu,
            mock.patch.object(metrics_logger, "TensorboardBackend") as mock_tb,
            mock.patch.object(metrics_logger, "WandbBackend") as mock_wandb,
        ):
          opts = metrics_logger.MetricsLoggerOptions(
              log_dir=self.log_dir,
              backend_kwargs={key: bad_val},  # type: ignore
          )
          with self.assertRaisesRegex(
              TypeError,
              rf"backend_kwargs\['{key}'\] must be a mapping or None",
          ):
            opts.create_backends()
          mock_clu.assert_not_called()
          mock_tb.assert_not_called()
          mock_wandb.assert_not_called()

  @mock.patch.object(env_utils, "is_internal_env", return_value=False)
  def test_none_backend_kwargs_uses_default_backends(
      self, mock_is_internal_env
  ):
    del mock_is_internal_env
    with (
        mock.patch.object(metrics_logger, "TensorboardBackend") as mock_tb,
        mock.patch.object(metrics_logger, "WandbBackend") as mock_wandb,
    ):
      opts = metrics_logger.MetricsLoggerOptions(
          log_dir=self.log_dir,
          backend_kwargs=None,  # type: ignore
      )
      backends = opts.create_backends()
      self.assertEqual(
          backends, [mock_tb.return_value, mock_wandb.return_value]
      )
      mock_tb.assert_called_once_with(
          log_dir=self.log_dir, flush_every_n_steps=100
      )
      mock_wandb.assert_called_once_with(project="tunix", name="")

  def test_invalid_top_level_backend_kwargs_and_run_config_raise_type_error(
      self,
  ):
    bad_kwargs_opts = metrics_logger.MetricsLoggerOptions(
        log_dir=self.log_dir,
        backend_kwargs="invalid",  # type: ignore
    )
    with self.assertRaisesRegex(
        TypeError, "backend_kwargs must be a mapping or None"
    ):
      bad_kwargs_opts.create_backends()

    bad_cfg_opts = metrics_logger.MetricsLoggerOptions(
        log_dir=self.log_dir,
        run_config="invalid",  # type: ignore
    )
    with self.assertRaisesRegex(
        TypeError, "run_config must be a mapping or None"
    ):
      bad_cfg_opts.create_backends()

  @mock.patch.object(env_utils, "is_internal_env", return_value=False)
  def test_run_config_forwarded_to_wandb_and_overridable(
      self, mock_is_internal_env
  ):
    del mock_is_internal_env
    run_cfg = {"batch_size": 8, "lr": 1e-4}
    with (
        mock.patch.object(metrics_logger, "TensorboardBackend"),
        mock.patch.object(metrics_logger, "WandbBackend") as mock_wandb,
    ):
      # Default: run_config forwarded as config without mutating backend_kwargs.
      opts = metrics_logger.MetricsLoggerOptions(
          log_dir=self.log_dir, run_config=run_cfg
      )
      opts.create_backends()
      mock_wandb.assert_called_once_with(
          project="tunix", name="", config=run_cfg
      )
      self.assertEqual(opts.backend_kwargs, {})

      # Merged alongside other wandb kwargs without mutating them.
      mock_wandb.reset_mock()
      wandb_kw = {"entity": "team"}
      opts = metrics_logger.MetricsLoggerOptions(
          log_dir=self.log_dir,
          backend_kwargs={"wandb": wandb_kw},
          run_config=run_cfg,
      )
      opts.create_backends()
      mock_wandb.assert_called_once_with(
          project="tunix", name="", entity="team", config=run_cfg
      )
      self.assertEqual(wandb_kw, {"entity": "team"})

      # Explicit backend_kwargs['wandb']['config'] takes precedence (even None).
      for explicit_cfg in ({"custom": 1}, None):
        with self.subTest(explicit_cfg=explicit_cfg):
          mock_wandb.reset_mock()
          opts = metrics_logger.MetricsLoggerOptions(
              log_dir=self.log_dir,
              backend_kwargs={"wandb": {"config": explicit_cfg}},
              run_config=run_cfg,
          )
          opts.create_backends()
          mock_wandb.assert_called_once_with(
              project="tunix", name="", config=explicit_cfg
          )

      # Disabled wandb does not instantiate even when run_config is set.
      mock_wandb.reset_mock()
      opts = metrics_logger.MetricsLoggerOptions(
          log_dir=self.log_dir,
          backend_kwargs={"wandb": None},
          run_config=run_cfg,
      )
      opts.create_backends()
      mock_wandb.assert_not_called()


if __name__ == "__main__":
  absltest.main()
