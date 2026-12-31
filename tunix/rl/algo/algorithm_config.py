# Copyright 2025 Google LLC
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

from collections.abc import Callable, Mapping
import dataclasses
import functools
import math
from typing import Any, Dict, Generic, Optional, Protocol, TYPE_CHECKING, TypeAlias, TypeVar, runtime_checkable
import warnings
from absl import logging
from tunix.common import configs as common_configs
from tunix.common import datatypes as common_datatypes
from tunix.rl.algo import function_registry

TensorT = TypeVar("TensorT")


@dataclasses.dataclass(frozen=True, kw_only=True)
class PolicyLossInputs(Generic[TensorT]):
  """Framework-neutral token-level inputs to a policy loss function.

  Attributes:
    per_token_logps: Current-policy per-token log-probabilities.
    completion_mask: Binary or float mask identifying valid completion tokens.
    advantages: Sequence- or token-level advantage values.
    old_per_token_logps: Optional behavior-policy per-token log-probabilities.
    ref_per_token_logps: Optional reference-policy per-token log-probabilities.
    sampler_is_weights: Optional per-token importance sampling weights.
    segment_ids: Optional packing segment IDs for 1D packed batches.
    num_segments: Optional static upper bound on segments per packed row.
    sampler_agreement_applied: Whether sampler-agreement gating/IS was already
      applied on the orchestrator side.
  """

  per_token_logps: TensorT
  completion_mask: TensorT
  advantages: TensorT
  old_per_token_logps: TensorT | None = None
  ref_per_token_logps: TensorT | None = None
  sampler_is_weights: TensorT | None = None
  segment_ids: TensorT | None = None
  num_segments: int | None = None
  sampler_agreement_applied: bool = False


@dataclasses.dataclass(frozen=True, kw_only=True)
class PolicyLossOutput(Generic[TensorT]):
  """Unreduced scalar tensor outputs of a policy loss function.

  Attributes:
    loss_sum: Unreduced primary policy loss scalar tensor.
    denominator: Reduction denominator corresponding to `loss_sum`.
    metrics: Auxiliary scalar tensor metrics keyed by metric name.
    token_denom: Optional token-count denominator for auxiliary metrics.
  """

  loss_sum: TensorT
  denominator: TensorT
  metrics: Mapping[str, TensorT] = dataclasses.field(default_factory=dict)
  token_denom: TensorT | None = None


@runtime_checkable
class PolicyLossPlugin(Protocol[TensorT]):
  """Framework-neutral protocol for named policy loss plugins."""

  def validate(self, algo_config: "AlgorithmConfig") -> None:
    ...

  def __call__(
      self,
      inputs: PolicyLossInputs[TensorT],
      algo_config: "AlgorithmConfig",
  ) -> PolicyLossOutput[TensorT]:
    ...


PolicyLossFn: TypeAlias = Callable[
    [PolicyLossInputs[Any], "AlgorithmConfig"], PolicyLossOutput[Any]
]


@dataclasses.dataclass(slots=True, kw_only=True)
class MimoAdvantageConfig:
  """Configuration for MiMo advantage shaping (LP + GAR + SPAN).

  Extends MiMo-V2.6 (arXiv:2610.11959) with three deliberate default choices
  validated for multi-turn RL stability and GRPO parity:

  - `span_beta_pos=0.5`: soft attenuation of flagged tokens in positive
    trajectories (MiMo-V2.6 Eq. 5 hard-zeroes them with `0.0`).
  - `span_renormalize=True`: post-clip per-group advantage mass renormalization
    (MiMo-V2.6 Section 4.3.3 omits this, i.e. `False`).
  - `std_normalize=True`: group std normalization for Tunix GRPO parity
    (MiMo-V2.6 Section 4.3.2 mean-centers only, i.e. `False`).

  To reproduce the strict published MiMo-V2.6 formulation, set
  `span_beta_pos=0.0`, `span_renormalize=False`, and `std_normalize=False`.

  Attributes:
    lp_grace_ratio: Excess-length grace ratio (`delta >= 0.0`) — relative
      dead-zone above the reference percentile length `L*` before length
      penalty begins (MiMo-V2.6 Section 4.3.3).
    lp_max_penalty: Maximum length penalty (`X >= 0.0`) — maximum reward
      penalty subtracted from overly long passing trajectories (MiMo-V2.6
      Section 4.3.3).
    lp_pass_rate_threshold: Group pass-rate threshold (`A in [0, 1]`) —
      threshold on group pass rate `|P| / G` above which the length penalty is
      applied (MiMo-V2.6 Section 4.3.3).
    lp_percentile: Reference length percentile (`B in [0, 100)`) — percentile
      of passing trajectory lengths used as the reference length `L*`
      (MiMo-V2.6 Section 4.3.3). `0.0` extends the MiMo-V2.6 `(0, 100)` domain
      to support `L* = min` passing length; `100.0` is rejected (use
      `lp_max_penalty=0.0` to disable the penalty).
    lp_ramp_exponent: Length-penalty ramp exponent (`gamma >= 1.0`) — exponent
      shaping the penalty ramp between `lp_grace_ratio` and
      `lp_saturation_ratio` (linear at `1.0`, convex for `> 1.0`; MiMo-V2.6
      Section 4.3.3).
    lp_saturation_ratio: Excess-length saturation ratio (`s > lp_grace_ratio`)
      — relative excess-length ratio at which the length penalty saturates at
      `lp_max_penalty` (MiMo-V2.6 Section 4.3.3).
    gar_lambda_max: Maximum GAR redistribution multiplier (`lambda_max >= 1.0`)
      — upper cap on the Groupwise Advantage Redistribution (GAR) rescaling
      multiplier `lambda` (MiMo-V2.6 Section 4.3.2).
    gar_rank_rho: Maximum rank quality discount (`gar_rank_quality_discount`,
      `rho in [0, 1)`) — maximum quality discount applied to the worst-ranked
      passing trajectory in GAR, keeping quality weights strictly positive in
      `(0, 1]` (Tunix linear decay simplification of GAGAR's 3-tier quality map
      in arXiv:2609.32577 App. A.1 Eq. 6).
    span_kappa: Negative flagged-token penalty scale
      (`neg_flagged_penalty_scale`, `kappa >= 1.0`) — penalty amplification
      factor on flagged redundant tokens in negative-advantage trajectories
      (SPAN / Segment-Level Behavioral Penalties, MiMo-V2.6 Section 4.3.3
      Eq. 5).
    span_alpha_max: Maximum positive clean-token boost (`max_pos_clean_boost`,
      `alpha_max >= 1.0`) — upper cap on the advantage boost for clean tokens
      in positive-advantage trajectories (SPAN, MiMo-V2.6 Section 4.3.3).
    span_beta_min: Minimum negative clean-token retention
      (`min_neg_clean_retention`, `beta_min in (0, 1]`) — lower floor on
      advantage retention for clean tokens in negative-advantage trajectories
      (SPAN, MiMo-V2.6 Section 4.3.3).
    span_beta_pos: Positive flagged-token retention (`pos_flagged_retention`,
      `beta_pos in [0, 1]`) — advantage retention multiplier on flagged
      redundant tokens in positive-advantage trajectories. Defaults to `0.5`
      (deliberate extension softening attenuation for noisy/multi-turn spans;
      MiMo-V2.6 Eq. 5 hard-zeroes them with `0.0`).
    span_renormalize: Conserve advantage mass (`conserve_advantage_mass`) —
      whether to renormalize positive and negative token advantages per group
      after clipping to conserve total advantage mass. Defaults to `True`
      (deliberate extension preventing mass drift when `span_alpha_max` or
      `span_beta_min` saturates; MiMo-V2.6 Section 4.3.3 omits post-clip
      renormalization, i.e. `False`). Note that pairing `span_beta_pos=0.0`
      with `span_renormalize=True` cancels `span_alpha_max`.
    std_normalize: Group standard-deviation normalization — whether to divide
      group-centered advantages by group standard deviation. Defaults to `True`
      (deliberate extension matching Tunix GRPO scaling; MiMo-V2.6 Section
      4.3.2 mean-centers without std division, i.e. `False`).

  References:
    - MiMo-V2.6: https://arxiv.org/abs/2610.11959
    - GAGAR: https://arxiv.org/abs/2609.32577
  """

  lp_grace_ratio: float = 0.2
  lp_max_penalty: float = 0.4
  lp_pass_rate_threshold: float = 0.5
  lp_percentile: float = 25.0
  lp_ramp_exponent: float = 1.0
  lp_saturation_ratio: float = 0.5
  gar_lambda_max: float = 2.0
  gar_rank_rho: float = 0.5
  span_kappa: float = 1.5
  span_alpha_max: float = 2.0
  span_beta_min: float = 0.5
  # Deliberate extensions over published MiMo-V2.6 (arXiv:2610.11959) defaults
  # (set to `0.0`, `False`, `False` for strict paper parity; see docstring).
  span_beta_pos: float = 0.5  # MiMo-V2.6 Eq. 5 uses 0.0 (hard-zero).
  span_renormalize: bool = True  # MiMo-V2.6 Section 4.3.3 uses False.
  std_normalize: bool = True  # MiMo-V2.6 Section 4.3.2 uses False.

  def __post_init__(self):
    for name, value in (
        ("span_renormalize", self.span_renormalize),
        ("std_normalize", self.std_normalize),
    ):
      if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {value!r}.")
    for name, value in (
        ("lp_grace_ratio", self.lp_grace_ratio),
        ("lp_max_penalty", self.lp_max_penalty),
        ("lp_pass_rate_threshold", self.lp_pass_rate_threshold),
        ("lp_percentile", self.lp_percentile),
        ("lp_ramp_exponent", self.lp_ramp_exponent),
        ("lp_saturation_ratio", self.lp_saturation_ratio),
        ("gar_lambda_max", self.gar_lambda_max),
        ("gar_rank_rho", self.gar_rank_rho),
        ("span_kappa", self.span_kappa),
        ("span_alpha_max", self.span_alpha_max),
        ("span_beta_min", self.span_beta_min),
        ("span_beta_pos", self.span_beta_pos),
    ):
      if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}.")
      if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if not (0.0 <= self.lp_pass_rate_threshold <= 1.0):
      raise ValueError("lp_pass_rate_threshold must be in [0, 1].")
    if not (0.0 <= self.lp_percentile < 100.0):
      raise ValueError("lp_percentile must be in [0, 100).")
    if self.lp_max_penalty < 0.0:
      raise ValueError("lp_max_penalty must be >= 0.")
    if self.lp_grace_ratio < 0.0:
      raise ValueError("lp_grace_ratio must be >= 0.0.")
    if self.lp_saturation_ratio <= self.lp_grace_ratio:
      raise ValueError("lp_saturation_ratio must be > lp_grace_ratio.")
    if self.lp_ramp_exponent < 1.0:
      raise ValueError("lp_ramp_exponent must be >= 1.0.")
    if self.gar_lambda_max < 1.0:
      raise ValueError("gar_lambda_max must be >= 1.0.")
    if not (0.0 <= self.gar_rank_rho < 1.0):
      raise ValueError("gar_rank_rho must be in [0, 1).")
    if self.span_kappa < 1.0:
      raise ValueError("span_kappa must be >= 1.0.")
    if self.span_alpha_max < 1.0:
      raise ValueError("span_alpha_max must be >= 1.0.")
    if not (0.0 < self.span_beta_min <= 1.0):
      raise ValueError("span_beta_min must be in (0, 1].")
    if not (0.0 <= self.span_beta_pos <= 1.0):
      raise ValueError("span_beta_pos must be in [0, 1].")


@dataclasses.dataclass(slots=True, kw_only=True)
class AlgorithmConfig:
  """Configuration for RL algorithms.

  Parameters:
    algo_variant: The core algorithm variant to use.
    advantage_estimator: The advantage estimator to use.
    policy_loss_fn: The policy loss function to use.
    reward_mode: The reward computation mode. `"reward_fn"` evaluates
      `reward_fns` (`SequenceRewardManager`). `"env"` uses environment
      `trajectory_rewards`, and also sums `reward_fns` on top when `reward_fns`
      are provided (`AgenticSequenceRewardManager`). Custom managers registered
      via `function_registry.register_reward_manager` are also accepted.
    num_generations: Number of trajectories sampled per prompt (the group size
      `G`). Must be positive; GRPO-style estimators require more than one.
    num_iterations: Number of optimizer passes over each batch of rollouts.
    beta: Coefficient of the KL penalty against the reference model. `0.0`
      disables the penalty.
    force_compute_kl: Compute reference KL for logging even when `beta` is
      `0.0`. See `requires_reference_kl`.
    score_centering: Adds Score Centering (arXiv:2609.20807) to the GRPO policy
      loss, using the rollout sampler's top-k log probabilities. Requires a
      vLLM rollout returning `num_logprobs >= score_centering_top_k` logprobs
      per token, one on-policy update per batch (`num_iterations=1` and a
      single mini-batch) and no sequence packing. The PPO ratio is then taken
      against the trainer's own log probabilities, as with sampler IS, so SC
      rather than the ratio corrects for the sampler. Composes with clipped
      `sampler_is="token"`.
    score_centering_top_k: Number of sampler top-k tokens used per position.
    score_centering_eps: Floor for the tail probability masses.
    drop_zero_variance_groups: Drops prompt groups whose rewards tie
      (`advantages.tied_rewards`) before policy training so replacement prompts
      can fill the step, as in DAPO dynamic sampling
      (https://arxiv.org/abs/2503.14476). Enforced only by the distributed
      `StandardRLProgram`.
    max_consecutive_filtered_groups: Raises `RuntimeError` after this many
      consecutive groups are filtered (dropped by `drop_zero_variance_groups`
      or as all-infra-failure trajectory groups) in the distributed
      `StandardRLProgram`. `None` disables the zero-variance guard;
      all-infra-failure group drops still fall back to a default cap of 32.
  """

  algo_variant: str = "grpo"
  advantage_estimator: str = "grpo"
  policy_loss_fn: str = "grpo"
  reward_mode: str = "reward_fn"
  num_generations: int = 1
  num_iterations: int = 1
  beta: float = 0.0
  force_compute_kl: bool = False
  # Optional symmetric clamp applied to per-token KL inside
  # `common.compute_kl_divergence`. `None` (default) disables the clamp and
  # preserves prior behavior bit-for-bit. Set to a positive float (e.g.
  # `10000.0`) to bound rare outliers — useful when the trained policy
  # briefly drifts far from the reference and the `low_var_kl` estimator's
  # `exp(diff)` term saturates bf16 / overflows fp32 and poisons the loss
  # for the rest of the step.
  kl_clamp_value: float | None = None
  # Number of worker processes `SequenceRewardManager` uses to evaluate
  # reward functions over the batch. `0` (default) keeps the serial
  # implementation and preserves prior behavior bit-for-bit. Values > 1
  # chunk the (prompts, completions) batch across a process pool — reward
  # functions are called with contiguous slices, so per-sequence reward
  # functions produce identical results, while functions that depend on the
  # batch as a whole (e.g. on a sequence's position in it) see the chunk
  # instead of the full batch, which is why the pool is opt-in. Functions
  # that cannot run in a worker (unpicklable, or spawning subprocesses of
  # their own) are detected at runtime and evaluated in the parent process
  # instead; any other failure falls back to the serial path. `-1` uses one
  # worker per CPU.
  reward_num_workers: int = 0
  # How long, in seconds, to wait for one reward-fn chunk in a worker before
  # treating the pool as unusable for that fn and evaluating it in the parent
  # process instead.
  reward_worker_timeout_seconds: float = 180.0
  # Sampling temperature used during rollout generation to compute log
  # probabilities and entropy in the loss function.
  # NB: This should not be configured manually, instead it will be set by the RL
  # engine based on the rollout config.
  temperature: float | None = dataclasses.field(default=None, init=False)
  # Whether to use rollout-side log probabilities as old-policy log
  # probabilities. If False, recompute old-policy log probabilities on the
  # trainer actor.
  use_rollout_logps: bool = True
  # Optional importance-sampling and rejection-sampling controls between the
  # rollout sampler and trainer actor.
  sampler_is: str | None = None
  sampler_is_threshold: float | None = 2.0
  sampler_rs: str | None = None
  sampler_rs_min: float | None = None
  sampler_rs_max: float | None = None
  seq_logprob_error_threshold: float | None = None
  # Optional Score Centering correction; see the class docstring.
  score_centering: bool = False
  score_centering_top_k: int = 128
  score_centering_eps: float = 1e-6
  # Compact encoding mode for captured MoE routed_experts ("auto", "uint8",
  # "uint10", or "int16").
  routed_experts_encode_mode: common_datatypes.RoutedExpertsEncodeMode = "auto"
  # Optional total number of MoE experts per layer (`E > 0`) for deterministic
  # tier selection when `routed_experts_encode_mode == "auto"`. Strongly
  # recommended when `256 <= E <= 1023` (or else set
  # `routed_experts_encode_mode="uint10"`) so batches where all sampled expert
  # IDs happen to be `< 255` do not flip between 4D `uint8` and 5D `uint10`
  # across steps and trigger an extra XLA compilation.
  routed_experts_num_experts: int | None = None
  # Drops prompt groups whose rewards tie (`advantages.tied_rewards`), so they
  # carry no group-relative signal, before policy training so replacement
  # prompts can fill the step (DAPO's dynamic sampling). Enforced only by the
  # distributed `StandardRLProgram`.
  drop_zero_variance_groups: bool = False
  # Raise `RuntimeError` after this many consecutive groups are filtered
  # (zero-variance or all-infra-failure) in `StandardRLProgram`. `None` disables
  # the zero-variance guard; all-infra-failure group drops still default to 32.
  max_consecutive_filtered_groups: int | None = None
  # Optional MiMo advantage-shaping configuration (LP + GAR + SPAN). When `None`
  # and `advantage_estimator == "mimo"`, defaults to `MimoAdvantageConfig()`.
  # Pending end-to-end implementation: setting `mimo` or
  # `advantage_estimator="mimo"` currently raises `NotImplementedError`.
  mimo: MimoAdvantageConfig | None = None

  def __post_init__(self):
    self.temperature = None
    valid_algo_variants = [
        "grpo",
        "drgrpo",
        "gspo-token",
        "ppo",
        "dapo",
    ]
    valid_policy_loss_fns = ["grpo", "ppo"]
    valid_reward_modes = ["reward_fn", "env"]
    if self.algo_variant not in valid_algo_variants:
      raise ValueError(
          f"algo_variant must be one of {valid_algo_variants}. "
          f"Received: {self.algo_variant!r}"
      )
    self._validate_advantage_estimator()
    if (
        self.policy_loss_fn not in valid_policy_loss_fns
        and self.policy_loss_fn not in function_registry.list_policy_loss_fns()
    ):
      raise ValueError(
          f"policy_loss_fn must be one of {valid_policy_loss_fns} or registered"
          f" in function_registry. Received: {self.policy_loss_fn}"
      )
    if (
        self.reward_mode not in valid_reward_modes
        and self.reward_mode not in function_registry.list_reward_managers()
    ):
      raise ValueError(
          f"reward_mode must be one of {valid_reward_modes} or registered"
          f" in function_registry. Received: {self.reward_mode!r}"
      )
    if self.num_generations <= 0:
      raise ValueError(
          f"num_generations must be positive. Received: {self.num_generations}"
      )
    if self.reward_num_workers < -1:
      raise ValueError(
          "reward_num_workers must be >= 0, or -1 for one worker per CPU."
          f" Received: {self.reward_num_workers}"
      )
    if self.reward_worker_timeout_seconds <= 0:
      raise ValueError(
          "reward_worker_timeout_seconds must be > 0."
          f" Received: {self.reward_worker_timeout_seconds}"
      )
    common_configs.validate_routed_experts_encode_config(
        self.routed_experts_encode_mode,
        self.routed_experts_num_experts,
    )
    self._validate_drop_zero_variance_groups()
    self._validate_sampler_is_and_rs_options()
    self._validate_mimo_config()

    # Automatically prints configuration upon initialization.
    self.print_config()

  @property
  def requires_reference_kl(self) -> bool:
    """Whether reference-model KL log-probabilities must be computed."""
    return self.beta != 0.0 or self.force_compute_kl

  def _validate_advantage_estimator(self) -> None:
    """Validates `advantage_estimator` against built-in and registered names."""
    valid_advantage_estimators = ["grpo", "gae", "drgrpo", "rloo", "grpo-loo"]
    if (
        self.advantage_estimator not in valid_advantage_estimators
        and self.advantage_estimator
        not in function_registry.list_advantage_estimators()
    ):
      raise ValueError(
          f"advantage_estimator must be one of {valid_advantage_estimators} or"
          " registered in function_registry. Received:"
          f" {self.advantage_estimator}"
      )

  def _validate_drop_zero_variance_groups(self) -> None:
    """Validates the options for dropping zero-variance prompt groups."""
    if not isinstance(self.drop_zero_variance_groups, bool):
      raise TypeError(
          "drop_zero_variance_groups must be a bool, got"
          f" {self.drop_zero_variance_groups!r}."
      )
    if self.drop_zero_variance_groups:
      if self.advantage_estimator == "gae":
        raise ValueError(
            "drop_zero_variance_groups requires a group-relative"
            " advantage_estimator, not 'gae'."
        )
      if self.num_generations < 2:
        raise ValueError(
            "drop_zero_variance_groups requires num_generations >= 2; got"
            f" {self.num_generations}."
        )
    limit = self.max_consecutive_filtered_groups
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
    ):
      raise ValueError(
          "max_consecutive_filtered_groups must be a positive int or None,"
          f" got {limit!r}."
      )

  def _validate_mimo_config(self) -> None:
    """Validates the optional MiMo advantage configuration.

    Auto-instantiates defaults when `advantage_estimator == "mimo"` and `mimo`
    is `None`. Raises `NotImplementedError` if MiMo advantage shaping is
    enabled, since the end-to-end feature is pending implementation.

    Raises:
      TypeError: If `mimo` is neither `MimoAdvantageConfig` nor `None`.
      NotImplementedError: If `mimo` is set or `advantage_estimator == "mimo"`,
        because MiMo advantage shaping is pending implementation.
    """
    if self.mimo is not None and not isinstance(
        self.mimo, MimoAdvantageConfig
    ):
      raise TypeError(
          "mimo must be a MimoAdvantageConfig or None. Received:"
          f" {type(self.mimo).__name__}"
      )
    if self.mimo is None and self.advantage_estimator == "mimo":
      self.mimo = MimoAdvantageConfig()
    if self.mimo is not None:
      raise NotImplementedError(
          "MiMo advantage shaping configuration (`mimo` /"
          " `advantage_estimator='mimo'`) is pending implementation and cannot"
          " be used yet."
      )

  def _validate_sampler_is_and_rs_options(self):
    """Checks sampler-vs-trainer error masking, IS and RS.

    Raises:
      ValueError: If an option is unsupported, incomplete, or out of order.
    """
    if (
        self.seq_logprob_error_threshold is not None
        and self.seq_logprob_error_threshold < 1.0
    ):
      raise ValueError(
          "seq_logprob_error_threshold must be >= 1.0 when set (since "
          "exp(|logp_diff|) >= 1.0). Received: "
          f"{self.seq_logprob_error_threshold}"
      )
    if self.sampler_is not in (None, "token"):
      raise ValueError(
          "sampler_is should be either None or 'token'. Received: "
          f"{self.sampler_is}"
      )
    if (
        self.sampler_is_threshold is not None
        and self.sampler_is_threshold <= 0.0
    ):
      raise ValueError(
          "sampler_is_threshold must be > 0 when set, or None for unclipped"
          f" token IS ratios. Received: {self.sampler_is_threshold}"
      )
    if self.sampler_rs not in (None, "geometric", "token"):
      raise ValueError(
          "sampler_rs should be None, 'geometric', or 'token'. Received: "
          f"{self.sampler_rs}"
      )
    lo = self.sampler_rs_min
    hi = self.sampler_rs_max
    if (lo is None) != (hi is None):
      raise ValueError(
          "sampler_rs_min and sampler_rs_max must be set together, since a"
          f" keep-band needs both ends. Received: min={lo}, max={hi}"
      )
    if lo is not None and hi is not None:
      if lo < 0.0:
        raise ValueError(f"sampler_rs_min must be >= 0.0. Received: {lo}")
      if lo > hi:
        raise ValueError(
            "sampler_rs_min must not exceed sampler_rs_max. Received:"
            f" min={lo}, max={hi}"
        )
    if self.sampler_rs is not None and lo is None:
      raise ValueError(
          "sampler_rs requires a keep-band. Set sampler_rs_min and"
          " sampler_rs_max."
      )
    validate_score_centering_options(self)

  def print_config(self):
    """Prints all configuration fields, working dynamically for child classes."""
    logging.info(f"Initializing {self.__class__.__name__}:")
    for field in dataclasses.fields(self):
      value = getattr(self, field.name)
      logging.info(f"  {field.name}: {value}")


def validate_score_centering_options(config: AlgorithmConfig) -> None:
  """Validates `score_centering*` options on `config`."""
  if config.score_centering_top_k < 1 or config.score_centering_eps <= 0:
    raise ValueError(
        "score_centering_top_k must be >= 1 and score_centering_eps > 0."
    )
  if not config.score_centering:
    return
  if config.policy_loss_fn != "grpo":
    raise ValueError(
        "score_centering is only implemented by the 'grpo' policy loss."
    )
  if config.num_iterations != 1:
    raise ValueError("score_centering requires num_iterations == 1.")
  if config.sampler_rs is not None:
    raise ValueError("score_centering does not support sampler_rs.")
  if config.sampler_is == "token" and config.sampler_is_threshold is None:
    raise ValueError(
        "score_centering is a no-op with unclipped token IS"
        " (sampler_is_threshold=None)."
    )


def validate_score_centering_rollout(
    config: AlgorithmConfig,
    rollout_engine: object,
    rollout_config: common_configs.RolloutConfig,
    packing_enabled: bool,
) -> None:
  """Validates `score_centering` rollout and packing requirements."""
  if not config.score_centering:
    return
  if (
      rollout_engine != "vllm"
      or (config.use_rollout_logps and not rollout_config.return_logprobs)
      or rollout_config.num_logprobs < max(2, config.score_centering_top_k)
      or packing_enabled
  ):
    raise ValueError(
        "score_centering requires the vLLM rollout with"
        " num_logprobs >= max(2, score_centering_top_k) (and"
        " return_logprobs=True when use_rollout_logps=True) on the train"
        " RolloutConfig, and no sequence packing."
    )


@dataclasses.dataclass(kw_only=True)
class GRPOConfig(AlgorithmConfig):
  """Configuration for GRPO algorithms.

  Attributes:
    algo_variant: The algorithm variant to use. Default: `grpo`.
    advantage_estimator: The advantage estimator to use. Default: `grpo`.
    policy_loss_fn: The policy loss function to use. Default: `grpo`.
    loss_agg_mode: The aggregation mode for the loss function. Supported values
      include `token-mean`, `sequence-mean-token-mean`,
      `sequence-mean-token-scale`, `seq-mean-token-sum`, and
      `sequence-mean-token-sum-norm`. Default: `sequence-mean-token-mean`.
    reward_mode: The reward computation mode to use (`reward_fn` or `env`).
      Default: `reward_fn`.
    loss_algo: use GRPO or GSPO for loss computation. GRPO loss is per-batch
      normalized instead of per-response normalized as mentioned in the paper.
      For GSPO, we use gspo-token loss which is more flexible.
    num_generations: The number of times the policy generates multiple responses
      for a given prompt within a single training step. This corresponds to 'G'
      in Algorithm 1 in the `paper <https://arxiv.org/abs/2402.03300>`_. A
      higher value means more samples are used to compute relative advantages.
    num_iterations: The number of iterations per batch (𝜇 in GRPO algo 1).
    beta: The coefficient for the KL divergence penalty (𝛽) in the GRPO loss
      function. This term prevents policy updates from deviating too far from
      the reference model. A value of 0.0 means no KL penalty is applied.
    kl_loss_mode: The divergence mode used for the differentiable KL penalty
      slot in the GRPO loss (`"low_var_kl"`, `"mse_kl"`, or `"kl"`). Default:
      `"low_var_kl"` (Schulman's k3 estimator `(r - 1) - log r`), which pulls
      the policy toward the reference model while keeping the logged KL unbiased
      when unclipped; set `kl_clamp_value` to bound `exp(diff)` outliers. Note
      that `"kl"` (k1, `logp - ref_logp`) has a constant per-token gradient
      independent of `ref_per_token_logps` (zero expected on-policy gradient)
      when added directly to the differentiable loss.
    epsilon: Epsilon value for clipping (𝜀 in GRPO loss in paper). Similar to
      PPO, it ensures stable updates.
    epsilon_high: Epsilon value for upper bound clipping.
    epsilon_c: Dual-clip PPO/GRPO lower bound for clipping when advantages are
      negative.
    sampler_is: Optional importance-sampling reweighting between the rollout
      sampler and trainer actor. Set to `"token"` to use trainer recomputed
      logps as old-policy logps and multiply the policy loss by detached
      per-token sampler/trainer correction weights `p_trainer_t / q_sampler_t`.
    sampler_is_threshold: Optional upper bound on per-token IS weights when
      `sampler_is="token"`. Set to `None` for unclipped token ratios (capped
      only at `exp(20)` for numerical safety). Default: `2.0`.
    sampler_rs: Optional rejection-sampling gate between the rollout sampler and
      trainer actor (orthogonal to `sampler_is`). Supported values are
      `"geometric"` (sequence-level gate that zeroes weights on sequences whose
      geometric-mean sampler/trainer ratio `exp(mean_t(log p_trainer_t - log
      q_sampler_t))` falls outside `[sampler_rs_min, sampler_rs_max]`; pairing
      `sampler_is="token"` with `sampler_rs="geometric"` implements
      sequence-masked TIS `seq-mask-tis`), `"token"` (token-level IcePop gate
      that zeroes weights on tokens whose ratio `exp(log p_trainer_t - log
      q_sampler_t)` falls outside `[sampler_rs_min, sampler_rs_max]`), or `None`
      (disables rejection sampling).
    sampler_rs_min: Lower edge of the `[sampler_rs_min, sampler_rs_max]`
      rejection-sampling keep-band.
    sampler_rs_max: Upper edge of the `[sampler_rs_min, sampler_rs_max]`
      rejection-sampling keep-band.
    seq_logprob_error_threshold: Drop a sequence when the sampler and the
      trainer disagree about its tokens by more than this, measured as `mean_t
      exp|log p_trainer - log q_sampler|`. `None` disables the gate. Requires
      rollout log-probabilities.

  References:
    - GRPO: https://arxiv.org/abs/2402.03300
    - DAPO: https://arxiv.org/abs/2503.14476
    - GSPO: https://arxiv.org/abs/2507.18071
  """

  algo_variant: str = "grpo"
  advantage_estimator: str = "grpo"
  policy_loss_fn: str = "grpo"
  loss_agg_mode: str = "sequence-mean-token-mean"
  reward_mode: str = "reward_fn"
  loss_algo: str = "grpo"
  num_generations: int = 2
  num_iterations: int = 1
  beta: float = 0.04
  kl_loss_mode: str = "low_var_kl"
  epsilon: float = 0.2
  epsilon_high: float | None = None
  epsilon_c: float | None = None

  def __post_init__(self):
    if self.epsilon_high is None:
      self.epsilon_high = self.epsilon

    if self.num_generations <= 1:
      raise ValueError(
          "num_generations must be greater than 1. Received: "
          f"{self.num_generations}"
      )

    super().__post_init__()

    if self.loss_algo not in ["grpo", "gspo-token"]:
      raise ValueError(
          "loss_algo should be either grpo or gspo-token. Received: "
          f"{self.loss_algo}"
      )


@dataclasses.dataclass(kw_only=True)
class PPOConfig(AlgorithmConfig):
  """Configuration for PPO algorithms.

  Attributes:
    algo_variant: The algorithm variant to use. Default: `ppo`.
    advantage_estimator: The advantage estimator to use. Default: `gae`.
    policy_loss_fn: The policy loss function to use. Default: `ppo`.
    value_loss_fn: The value loss function to use. Default: `ppo`.
    reward_mode: The reward computation mode to use. Default: `reward_fn`.
    num_iterations: The number of optimization epochs per batch of rollouts.
      This corresponds to the number of times the policy updates its weights for
      a given batch of rollouts.
    gamma: The discount factor for future rewards in GAE.
    gae_lambda: The lambda parameter for Generalized Advantage Estimation (GAE).
    beta: The coefficient for the KL divergence penalty.
    epsilon: Epsilon value for clipping the ratio for the policy objective.
    epsilon_low: Lower bound for clipping the ratio for the policy objective.
      Set to `epsilon` if not provided.
    epsilon_high: Upper bound for clipping the ratio for the policy objective.
      Set to `epsilon` if not provided.
    epsilon_c: Lower bound for clipping for dual-clip PPO. If not provided, we
      don't do dual-clip PPO. Reference: https://arxiv.org/abs/1912.09729.
    entropy_coef: Entropy coefficient for the policy loss. Set to `None` or
      `0.0` to disable entropy regularization.
    clip_range_value: The range for clipping the value function loss.
    kl_method: The method for computing per-token KL divergence subtracted from
      detached per-token rewards before GAE. Must be one of `["kl", "mse_kl",
      "low_var_kl"]`. Default: `"kl"` (Schulman's k1 estimator, `logp -
      ref_logp`), which is the only mode whose detached reward-slot gradient
      equals `∇KL(p || q)` with positive-definite Fisher curvature on the
      simplex tangent space (PSD in logits) at `p == q`; `"low_var_kl"` (k3)
      yields `∇(KL(p || q) - KL(q || p))` with zero Hessian at `p == q` in a
      detached reward slot.
  """

  algo_variant: str = "ppo"
  advantage_estimator: str = "gae"
  policy_loss_fn: str = "ppo"
  value_loss_fn: str = "ppo"
  reward_mode: str = "reward_fn"
  num_iterations: int = 1

  # PPO loss and advantage computation configs.
  gamma: float = 1.0
  gae_lambda: float = 0.95
  beta: float = 0.04
  epsilon: float = 0.2
  epsilon_low: float | None = None
  epsilon_high: float | None = None
  epsilon_c: float | None = None
  entropy_coef: float | None = None
  clip_range_value: float = 0.2
  kl_method: str = "kl"

  def __post_init__(self):
    self.epsilon_low = (
        self.epsilon_low if self.epsilon_low is not None else self.epsilon
    )
    self.epsilon_high = (
        self.epsilon_high if self.epsilon_high is not None else self.epsilon
    )

    if self.epsilon_c is not None and self.epsilon_c <= 1.0:
      raise ValueError(
          f"`epsilon_c` must be greater than 1. Received: {self.epsilon_c}."
      )

    if self.kl_method not in ["kl", "mse_kl", "low_var_kl"]:
      raise ValueError(
          f"Invalid KL method: {self.kl_method}. Must be one of"
          " ['kl', 'mse_kl', 'low_var_kl']."
      )

    valid_value_loss_fns = ["ppo"]
    if (
        self.value_loss_fn not in valid_value_loss_fns
        and self.value_loss_fn not in function_registry.list_value_loss_fns()
    ):
      raise ValueError(
          f"value_loss_fn must be one of {valid_value_loss_fns} or registered"
          f" in function_registry. Received: {self.value_loss_fn}"
      )

    super().__post_init__()


@dataclasses.dataclass(kw_only=True)
class DAPOConfig(GRPOConfig):
  """Configuration for DAPO.

  Attributes:
   algo_variant: The algorithm variant to use.
   advantage_estimator: The advantage estimator to use.
   policy_loss_fn: The policy loss function to use.
   loss_agg_mode: The aggregation mode for the loss function.
   loss_algo: The loss algorithm to use. To be deprecated.
   num_generations: The number of times the policy generates multiple responses
     for a given prompt within a single training step. This corresponds to 'G'
     in Algorithm 1 in the paper. A higher value means more samples are used to
     compute relative advantages.
   num_iterations: The number of iterations per batch (𝜇 in GRPO algo 1).
   beta: The coefficient for the KL divergence penalty (𝛽) in the GRPO loss
     function. This term prevents policy updates from deviating too far from the
     reference model. A value of 0.0 means no KL penalty is applied. Always 0.0
     for DAPO.
   epsilon: Epsilon value for clipping (𝜀 in GRPO loss in paper). Similar to
     PPO, it ensures stable updates.
   epsilon_high: Epsilon value for upper bound clipping.
   drop_zero_variance_groups: Whether to drop prompt groups whose rewards tie
     and sample replacement prompts (DAPO's dynamic sampling). On by default for
     DAPO. Applied by the distributed `StandardRLProgram`; `DAPOLearner` does
     not apply it yet.
   max_consecutive_filtered_groups: Raise `RuntimeError` after this many
     consecutive groups are filtered (zero-variance or all-infra-failure) in
     `StandardRLProgram`. `None` disables the zero-variance guard;
     all-infra-failure group drops still default to 32.
   overlong_buffer: The overlong buffer to use for overlong reward shaping.
   References: - DAPO:
     https://arxiv.org/pdf/2503.14476
  """

  algo_variant: str = "dapo"
  advantage_estimator: str = "grpo"
  policy_loss_fn: str = "grpo"
  loss_agg_mode: str = "token-mean"
  reward_mode: str = "reward_fn"
  num_generations: int = 2
  num_iterations: int = 1
  beta: float = 0.0  # No KL term.
  epsilon: float = 0.2
  epsilon_high: float = 0.28  # Clip higher
  # TODO(sizhi): Drop zero-variance groups in `DAPOLearner` too.
  drop_zero_variance_groups: bool = True
  max_consecutive_filtered_groups: int | None = None
  overlong_buffer: Optional[Dict[str, Any]] = dataclasses.field(
      default_factory=lambda: {
          "enable": True,
          "overlong_buffer_length": 4096,  # Threshold before penalties apply.
          "overlong_buffer_penalty": 1.0,
          "max_response_length": 20480,  # Hard maximum generation length.
      }
  )

  if TYPE_CHECKING:
    # Type-checker-only alias so legacy `DAPOConfig(dynamic_sampling=...)` and
    # `cfg.dynamic_sampling` type-check without adding a runtime dataclass field
    # or `InitVar` (which breaks `dataclasses.replace`).
    dynamic_sampling: bool = True
  else:

    @property
    def dynamic_sampling(self) -> bool:
      """Deprecated alias for `drop_zero_variance_groups`."""
      warnings.warn(
          "DAPOConfig.dynamic_sampling is deprecated; use"
          " drop_zero_variance_groups instead.",
          DeprecationWarning,
          stacklevel=2,
      )
      return self.drop_zero_variance_groups

  def __post_init__(self):
    if self.beta != 0.0:
      raise ValueError(
          "DAPO does not use a KL penalty, so beta must be 0.0. Received:"
          f" {self.beta}"
      )
    if self.epsilon_high < self.epsilon:
      raise ValueError("epsilon_high must be greater than or equal to epsilon.")

    if self.overlong_buffer is not None and self.overlong_buffer.get("enable"):
      buffer = self.overlong_buffer
      required = [
          "overlong_buffer_length",
          "overlong_buffer_penalty",
          "max_response_length",
      ]

      missing = [k for k in required if buffer.get(k) is None]
      if missing:
        raise ValueError(f"overlong_buffer is enabled but missing: {missing}")

      if buffer["overlong_buffer_penalty"] < 0:
        raise ValueError("overlong_buffer_penalty must be non-negative.")

      if buffer["overlong_buffer_length"] <= 0:
        raise ValueError("overlong_buffer_length must be positive.")

      if buffer["max_response_length"] <= 0:
        raise ValueError("max_response_length must be positive.")

    super().__post_init__()


def _alias_dynamic_sampling_init(init_fn):
  """Preserves deprecated `dynamic_sampling` keyword on `DAPOConfig`."""

  @functools.wraps(init_fn)
  def _wrapped(self, *args, **kwargs):
    if "dynamic_sampling" in kwargs:
      if "drop_zero_variance_groups" in kwargs:
        raise ValueError(
            "Cannot specify both 'drop_zero_variance_groups' and"
            " 'dynamic_sampling'. Please use 'drop_zero_variance_groups' only."
        )
      warnings.warn(
          "DAPOConfig(dynamic_sampling=...) is deprecated; use"
          " drop_zero_variance_groups instead.",
          DeprecationWarning,
          stacklevel=2,
      )
      kwargs["drop_zero_variance_groups"] = kwargs.pop("dynamic_sampling")
    return init_fn(self, *args, **kwargs)

  return _wrapped


setattr(
    DAPOConfig,
    "__init__",
    _alias_dynamic_sampling_init(DAPOConfig.__init__),
)


@dataclasses.dataclass(kw_only=True)
class DrGRPOConfig(GRPOConfig):
  """Configuration for DrGRPO."""

  # https://arxiv.org/abs/2503.20783
  algo_variant: str = dataclasses.field(default="drgrpo", init=False)
  advantage_estimator: str = dataclasses.field(default="drgrpo", init=False)
  loss_agg_mode: str = dataclasses.field(default="sequence-mean-token-scale")
