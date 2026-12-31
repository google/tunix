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

"""Unit tests for TrainerWorker.

Verifies TrainerWorker RPC request unpacking (TrainRequest), delegation to
AbstractTrainer (fwd_bwd, eval_step, update), response metadata stamping, and
per-token log-prob scorer run through AbstractTrainer.fwd_only.
"""

import asyncio
import dataclasses
import enum
import functools
import inspect
import os
import pickle
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import flax.struct
import jax
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk._logs import export as sdk_logs_export
from opentelemetry.sdk.metrics import export as sdk_metrics_export
import optax
from tunix.rl.algo import algo_core
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import rpc_utils
from tunix.rl.common import train_common as rl_common
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.worker import otel_metrics
from tunix.rl.infra.worker import trainer_worker
from tunix.rl.train import abstract_trainer
from tunix.rl.train import peft_trainer_v2
from tunix.sft import flops_spec
from tunix.sft import utils as sft_utils
from tunix.tests.rl import otel_testing
from tunix.tests import test_common as tc

# CPU environment setup to simulate multi device env. Use 4 devices so pytest
# collection does not downgrade XLA_FLAGS below what sibling RL tests need.
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"


class _ImmediateToken:

  def block_until_ready(self) -> "_ImmediateToken":
    return self


_IMMEDIATE_TOKEN = _ImmediateToken()


class FakeTrainer(abstract_trainer.AbstractTrainer):

  def __init__(self):
    self.compile_calls = []
    self.fwd_bwd_calls = []
    self.eval_step_calls = []
    # Payloads passed to `fwd_only`.
    self.fwd_only_calls = []
    self.fwd_only_fn = None
    self.model = tc.ToyTransformer(config=tc.ModelConfig(), rngs=nnx.Rngs(0))
    self.policy_version = 3
    self.step_count = 10
    self.target_state = None
    self.target_metadata = None
    self.gen_model_input_fn = None

  def compile(self, dummy_data=None):
    self.compile_calls.append(dummy_data)

  def with_loss_fn(self, loss_fn, has_aux=False):
    self.loss_fn = loss_fn
    self.has_aux = has_aux

  def with_gen_model_input_fn(self, gen_model_input_fn):
    self.gen_model_input_fn = gen_model_input_fn

  def fwd_bwd(self, payload):
    self.fwd_bwd_calls.append(payload)
    return _IMMEDIATE_TOKEN

  def update(self):
    self.step_count += 1
    return self.step_count

  def eval_step(self, payload):
    self.eval_step_calls.append(payload)

  def with_fwd_only_fn(self, fn):
    self.fwd_only_fn = fn
    return self

  def fwd_only(self, payload):
    if self.fwd_only_fn is None:
      raise ValueError("FakeTrainer.fwd_only needs with_fwd_only_fn() first.")
    self.fwd_only_calls.append(payload)
    return self.fwd_only_fn(self.model, payload)

  def save_checkpoint(self, metadata=None, *, step=None, force=False):
    pass

  def restore_checkpoint(self, *, step=None):
    return {}

  def get_metrics(self):
    return datatypes.MetricsBuffer(
        id=self.step_count, scalar_metrics={"loss": 0.25}
    )

  def prepare_weight_sync(self, *, sync_request=None):
    pass

  def set_target_metadata(
      self, metadata: datatypes.WeightSyncTargetMetadata
  ) -> None:
    self.target_metadata = metadata
    self.target_state = metadata.state

  def set_target_state(self, target_state: Any) -> None:
    self.target_state = target_state

  def close(self):
    pass


class TrainerWorkerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.fake_trainer = FakeTrainer()
    self.worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer,
        worker_id="trainer_0",
    )
    self.addCleanup(self.worker.stop)
    self.worker.initialize()

  def test_trainer_factory_deferred_until_initialize(self):
    calls = []

    def _factory():
      calls.append("called")
      return self.fake_trainer

    worker = trainer_worker.TrainerWorker(
        trainer_factory=_factory, worker_id="lazy_trainer"
    )
    gen_fn = lambda x: {"input": x}
    worker.with_gen_model_input_fn(gen_fn)
    self.assertEmpty(calls)
    self.assertEqual(worker.state, datatypes.WorkerState.PENDING)
    self.assertEqual(worker.heartbeat().policy_version, 0)
    self.assertEqual(worker.info().resources["trainer"], "UninitializedTrainer")

    worker.initialize()
    self.assertEqual(calls, ["called"])
    self.assertEqual(worker.state, datatypes.WorkerState.READY)
    self.assertEqual(worker.heartbeat().policy_version, 3)
    self.assertEqual(worker.info().resources["trainer"], "FakeTrainer")
    self.assertIs(self.fake_trainer.gen_model_input_fn, gen_fn)

  def test_initialize_and_info_omit_retired_capability_flags(self):
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer,
        worker_id="cap_trainer",
    )
    retired_caps = (
        "accepts_callable_loss",
        "requires_target_state",
        "needs_aot_compile",
    )
    for key in retired_caps:
      self.assertNotIn(key, worker.info().resources)

    init_resp = worker.initialize()
    for key in retired_caps:
      self.assertNotIn(key, init_resp.metadata)

    reinit_resp = worker.initialize()
    self.assertTrue(reinit_resp.metadata["ready"])
    for key in retired_caps:
      self.assertNotIn(key, reinit_resp.metadata)
      self.assertNotIn(key, worker.info().resources)

  def test_initialize_failure_sets_error_state(self):
    def _failing_factory():
      raise RuntimeError("weight load failed")

    worker = trainer_worker.TrainerWorker(
        trainer_factory=_failing_factory, worker_id="bad_trainer"
    )
    with self.assertRaisesRegex(RuntimeError, "weight load failed"):
      worker.initialize()
    self.assertEqual(worker.state, datatypes.WorkerState.ERROR)
    self.assertEqual(worker.heartbeat().last_error, "weight load failed")

    # Verify a failure in a pending hook leaves _trainer as None so a retry
    # re-runs initialization cleanly.
    should_fail = True
    orig_with_loss_fn = self.fake_trainer.with_loss_fn

    def _flaky_with_loss_fn(loss_fn, has_aux=False):
      if should_fail:
        raise RuntimeError("loss hook failed")
      orig_with_loss_fn(loss_fn, has_aux)

    self.fake_trainer.with_loss_fn = _flaky_with_loss_fn
    retry_worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer, worker_id="retry_trainer"
    )
    retry_worker.with_loss_fn(lambda m, **kw: kw)
    with self.assertRaisesRegex(RuntimeError, "loss hook failed"):
      retry_worker.initialize()
    self.assertIsNone(retry_worker._trainer)
    self.assertEqual(retry_worker.state, datatypes.WorkerState.ERROR)

    should_fail = False
    retry_worker._state = datatypes.WorkerState.PENDING
    retry_worker.initialize()
    self.assertIs(retry_worker._trainer, self.fake_trainer)
    self.assertEqual(retry_worker.state, datatypes.WorkerState.READY)
    self.assertIsNotNone(self.fake_trainer.loss_fn)

  def test_with_loss_fn_binds_logps_chunk_size(self):
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer, logps_chunk_size=2048
    )
    worker.with_loss_fn(lambda model, **kwargs: kwargs, has_aux=True)
    worker.initialize()

    self.assertTrue(self.fake_trainer.has_aux)
    self.assertEqual(
        self.fake_trainer.loss_fn(None, pad_id=0),
        {"pad_id": 0, "compute_logps_chunk_size": 2048},
    )

  def test_with_loss_fn_per_call_chunk_size_wins(self):
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer, logps_chunk_size=2048
    )
    worker.with_loss_fn(lambda model, **kwargs: kwargs)
    worker.initialize()

    kwargs = self.fake_trainer.loss_fn(None, compute_logps_chunk_size=512)

    self.assertEqual(kwargs["compute_logps_chunk_size"], 512)

  def test_with_loss_fn_unchanged_without_chunk_size(self):
    fn = lambda model, **kwargs: kwargs
    self.worker.with_loss_fn(fn)

    self.assertIs(self.fake_trainer.loss_fn, fn)

  def test_configure_rejects_non_algorithm_config(self):
    with self.assertRaisesRegex(TypeError, "AlgorithmConfig"):
      self.worker.configure("not_an_algo_config")  # type: ignore[arg-type]

  def test_configure_resolves_actor_and_critic_strings_and_defaults(self):
    cfg = algorithm_config.GRPOConfig(beta=0.0)
    cfg.temperature = 1.0
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer,
        logps_chunk_size=4,
    )
    resp = worker.configure(cfg, role=datatypes.Role.ACTOR, pad_id=3, eos_id=4)
    self.assertTrue(resp.metadata["configured"])
    worker.initialize()
    self.assertTrue(self.fake_trainer.has_aux)
    self.assertIs(self.fake_trainer.loss_fn.func, algo_core.grpo_loss_fn)
    self.assertEqual(
        self.fake_trainer.loss_fn.keywords, {"compute_logps_chunk_size": 4}
    )
    self.assertEqual(
        self.fake_trainer.gen_model_input_fn("batch"),
        {
            "train_example": "batch",
            "algo_config": cfg,
            "pad_id": 3,
            "eos_id": 4,
        },
    )

    ppo_cfg = algorithm_config.PPOConfig()
    critic_resp = self.worker.configure(
        ppo_cfg,
        loss_fn="ppo",
        role=datatypes.Role.CRITIC,
        pad_id=5,
        eos_id=6,
    )
    self.assertTrue(critic_resp.metadata["configured"])
    self.assertIs(self.fake_trainer.loss_fn, algo_core.ppo_value_loss_fn)
    self.assertEqual(
        self.fake_trainer.gen_model_input_fn("batch"),
        {
            "train_example": "batch",
            "clip_range_value": ppo_cfg.clip_range_value,
            "pad_id": 5,
            "eos_id": 6,
        },
    )

    with self.assertRaisesRegex(ValueError, "requires a PPOConfig"):
      self.worker.configure(cfg, loss_fn="ppo", role=datatypes.Role.CRITIC)

  def test_configure_wraps_and_validates_policy_loss_fn(self):
    cfg = algorithm_config.GRPOConfig(beta=0.0)
    cfg.temperature = 1.0
    seen_inputs = []

    def _custom_policy_loss(
        inputs: algorithm_config.PolicyLossInputs[jax.Array],
        config: algorithm_config.AlgorithmConfig,
    ) -> algorithm_config.PolicyLossOutput[jax.Array]:
      del config
      seen_inputs.append(inputs)
      loss = -jnp.sum(inputs.per_token_logps * inputs.completion_mask)
      denom = jnp.sum(inputs.completion_mask)
      return algorithm_config.PolicyLossOutput(
          loss_sum=loss,
          denominator=denom,
          metrics={"custom_metric": jnp.sum(inputs.completion_mask)},
          token_denom=denom,
      )

    resp = self.worker.configure(
        cfg,
        loss_fn=_custom_policy_loss,
        role=datatypes.Role.ACTOR,
        pad_id=0,
        eos_id=0,
    )
    self.assertTrue(resp.metadata["configured"])
    # Dry-run executed once on [2, 4] CPU inputs during registration.
    self.assertLen(seen_inputs, 1)
    self.assertEqual(seen_inputs[0].per_token_logps.shape, (2, 4))
    self.assertIsNotNone(seen_inputs[0].old_per_token_logps)
    self.assertIsNone(seen_inputs[0].ref_per_token_logps)

    example = rl_common.TrainExample(
        prompt_ids=np.array([[1, 2], [1, 2]], dtype=np.int32),
        prompt_mask=np.ones((2, 2), dtype=np.float32),
        completion_ids=np.array([[3, 4], [5, 6]], dtype=np.int32),
        completion_mask=np.ones((2, 2), dtype=np.float32),
        advantages=np.array([1.0, -1.0], dtype=np.float32),
        ref_per_token_logps=None,
        old_per_token_logps=np.full((2, 2), -0.5, dtype=np.float32),
    )
    model_kwargs = self.fake_trainer.gen_model_input_fn(example)
    out = self.fake_trainer.loss_fn(self.fake_trainer.model, **model_kwargs)
    self.assertIsInstance(out, sft_utils.LossOutput)
    self.assertIsInstance(out.primary_loss, sft_utils.WeightedMetric)
    self.assertIn("custom_metric", out.aux_metrics)
    self.assertIn("entropy", out.aux_metrics)

    # Bad return types fail immediately during configure dry-run.
    for bad_fn, msg in (
        (lambda inputs, c: "not_output", "PolicyLossOutput"),
        (
            lambda inputs, c: algorithm_config.PolicyLossOutput(
                loss_sum=1.0, denominator=jnp.array(1.0)  # pyrefly: ignore[bad-argument-type]
            ),
            "loss_sum must be a jax.Array",
        ),
        (
            lambda inputs, c: algorithm_config.PolicyLossOutput(
                loss_sum=jnp.array(1.0), denominator=1.0  # pyrefly: ignore[bad-argument-type]
            ),
            "denominator must be a jax.Array",
        ),
        (
            lambda inputs, c: algorithm_config.PolicyLossOutput(
                loss_sum=jnp.array(1.0),
                denominator=jnp.array(1.0),
                metrics={"bad": 1.0},  # pyrefly: ignore[bad-argument-type]
            ),
            "metrics\\['bad'\\] must be a jax.Array",
        ),
    ):
      with self.subTest(msg=msg):
        with self.assertRaisesRegex(TypeError, msg):
          self.worker.configure(cfg, loss_fn=bad_fn)

  def test_configure_invokes_policy_loss_plugin_validate_before_dry_run(self):
    cfg = algorithm_config.GRPOConfig(beta=0.0)
    cfg.temperature = 1.0
    events: list[str] = []

    class _FailingPlugin:

      def validate(
          self, algo_config: algorithm_config.AlgorithmConfig
      ) -> None:
        del algo_config
        events.append("failing_validate")
        raise ValueError("unsupported config")

      def __call__(
          self,
          inputs: algorithm_config.PolicyLossInputs[jax.Array],
          algo_config: algorithm_config.AlgorithmConfig,
      ) -> algorithm_config.PolicyLossOutput[jax.Array]:
        del algo_config
        events.append("failing_call")
        return algorithm_config.PolicyLossOutput(
            loss_sum=-jnp.sum(inputs.per_token_logps),
            denominator=jnp.sum(inputs.completion_mask),
        )

    with self.assertRaisesRegex(ValueError, "unsupported config"):
      self.worker.configure(cfg, loss_fn=_FailingPlugin())
    self.assertEqual(events, ["failing_validate"])

    events.clear()

    class _ValidPlugin:

      def validate(
          self, algo_config: algorithm_config.AlgorithmConfig
      ) -> None:
        del algo_config
        events.append("validate")

      def __call__(
          self,
          inputs: algorithm_config.PolicyLossInputs[jax.Array],
          algo_config: algorithm_config.AlgorithmConfig,
      ) -> algorithm_config.PolicyLossOutput[jax.Array]:
        del algo_config
        events.append("call")
        return algorithm_config.PolicyLossOutput(
            loss_sum=-jnp.sum(inputs.per_token_logps * inputs.completion_mask),
            denominator=jnp.sum(inputs.completion_mask),
        )

    resp = self.worker.configure(cfg, loss_fn=_ValidPlugin())
    self.assertTrue(resp.metadata["configured"])
    self.assertEqual(events, ["validate", "call"])

  def test_configure_policy_loss_forwards_packed_and_is_fields(self):
    cfg = algorithm_config.GRPOConfig(beta=0.0)
    cfg.temperature = 1.0
    seen_inputs = []

    def _packed_policy_loss(
        inputs: algorithm_config.PolicyLossInputs[jax.Array],
        config: algorithm_config.AlgorithmConfig,
    ) -> algorithm_config.PolicyLossOutput[jax.Array]:
      del config
      seen_inputs.append(inputs)
      weights = (
          inputs.sampler_is_weights
          if inputs.sampler_is_weights is not None
          else jnp.ones_like(inputs.per_token_logps)
      )
      loss = -jnp.sum(inputs.per_token_logps * inputs.completion_mask * weights)
      denom = jnp.sum(inputs.completion_mask)
      return algorithm_config.PolicyLossOutput(
          loss_sum=loss,
          denominator=denom,
          metrics={"custom_metric": jnp.sum(weights)},
          token_denom=denom,
      )

    self.worker.configure(
        cfg,
        loss_fn=_packed_policy_loss,
        role=datatypes.Role.ACTOR,
        pad_id=0,
        eos_id=0,
    )
    packed_example = rl_common.TrainExample(
        prompt_ids=np.zeros((1, 0), dtype=np.int32),
        prompt_mask=np.zeros((1, 0), dtype=np.float32),
        completion_ids=np.array([[3, 4, 5, 0]], dtype=np.int32),
        completion_mask=np.array([[1.0, 1.0, 1.0, 0.0]], dtype=np.float32),
        advantages=np.array([[1.0, 1.0, -1.0, 0.0]], dtype=np.float32),
        ref_per_token_logps=None,
        old_per_token_logps=np.full((1, 4), -0.5, dtype=np.float32),
        segment_ids=np.array([[1, 1, 2, 0]], dtype=np.int32),
        segment_positions=np.array([[0, 1, 0, 0]], dtype=np.int32),
        num_segments=3,
        sampler_is_weights=np.array([[0.8, 1.2, 0.5, 0.0]], dtype=np.float32),
        sampler_agreement_applied=True,
    )
    model_kwargs = self.fake_trainer.gen_model_input_fn(packed_example)
    out = self.fake_trainer.loss_fn(self.fake_trainer.model, **model_kwargs)
    self.assertIsInstance(out, sft_utils.LossOutput)
    self.assertLen(seen_inputs, 2)
    packed_in = seen_inputs[1]
    self.assertIsNotNone(packed_in.segment_ids)
    np.testing.assert_array_equal(
        np.asarray(packed_in.segment_ids),
        np.array([[1, 1, 2, 0]], dtype=np.int32),
    )
    self.assertEqual(packed_in.num_segments, 3)
    self.assertIsNotNone(packed_in.sampler_is_weights)
    np.testing.assert_allclose(
        np.asarray(packed_in.sampler_is_weights),
        np.array([[0.8, 1.2, 0.5, 0.0]], dtype=np.float32),
    )
    self.assertTrue(packed_in.sampler_agreement_applied)

  def test_configure_policy_loss_forwards_completion_attention_mask(self):
    cfg = algorithm_config.GRPOConfig(beta=0.0)
    cfg.temperature = 1.0

    def _policy_loss(
        inputs: algorithm_config.PolicyLossInputs[jax.Array],
        config: algorithm_config.AlgorithmConfig,
    ) -> algorithm_config.PolicyLossOutput[jax.Array]:
      del config
      return algorithm_config.PolicyLossOutput(
          loss_sum=-jnp.sum(inputs.per_token_logps * inputs.completion_mask),
          denominator=jnp.sum(inputs.completion_mask),
      )

    self.worker.configure(
        cfg,
        loss_fn=_policy_loss,
        role=datatypes.Role.ACTOR,
        pad_id=0,
        eos_id=0,
    )
    # `pad_id` is 0: the second completion token is a real 0 and the last one
    # is padding.
    payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array([[0, 1, 2]], dtype=np.int32),
        prompt_mask=np.array([[0, 1, 1]], dtype=np.float32),
        completion_ids=np.array([[3, 0, 4, 0]], dtype=np.int32),
        completion_mask=np.array([[1, 1, 1, 0]], dtype=np.float32),
        advantages=np.ones((1, 4), dtype=np.float32),
        completion_attention_mask=np.array([[True, True, True, False]]),
        old_per_token_logps=np.full((1, 4), -0.5, dtype=np.float32),
    )
    model_kwargs = self.fake_trainer.gen_model_input_fn(payload)
    with mock.patch.object(
        rl_common,
        "compute_per_token_logps",
        wraps=rl_common.compute_per_token_logps,
    ) as compute:
      self.fake_trainer.loss_fn(self.fake_trainer.model, **model_kwargs)
    self.assertEqual(compute.call_args.kwargs["token_mask"].dtype, jnp.bool_)
    np.testing.assert_array_equal(
        compute.call_args.kwargs["token_mask"], [[0, 1, 1, 1, 1, 1, 0]]
    )

  def test_compile_forwards_dummy_data_to_trainer(self):
    dummy = {"dummy": 1}
    with self.assertLogs(level="INFO") as logs:
      resp = self.worker.compile(dummy)
    self.assertTrue(resp.metadata["compiled"])
    self.assertEqual(self.worker.state, datatypes.WorkerState.READY)
    self.assertEqual(self.fake_trainer.compile_calls, [dummy])
    joined_logs = "\n".join(logs.output)
    self.assertIn("Starting trainer compilation", joined_logs)
    self.assertIn("has_dummy_data=True", joined_logs)
    self.assertIn("Finished trainer compilation", joined_logs)

  def test_compile_resolves_dummy_routed_experts_for_maxtext_engine(self):
    encode_fn = functools.partial(
        trainer_worker.packing.encode_routed_experts,
        mode="auto",
        batched=True,
    )

    class _MaxTextCfg:
      num_decoder_layers = 40
      num_experts_per_tok = 8
      num_experts = 256

    class _BaseModel:
      config = _MaxTextCfg()

    class _AdapterModel:
      # Mirrors `maxtext.utils.model_creation_utils.from_pretrained(...,
      # wrap_with_tunix_adapter=True)`, which explicitly sets `model.config =
      # None` on `TunixMaxTextAdapter`.
      config = None
      base = _BaseModel()

    # 1. Public `trainer.model.base.config` (TunixMaxTextAdapter) with real
    # `packing.encode_routed_experts` -> 5D uint10 `(2, 8, 40, 2, 5)`.
    self.fake_trainer.model = _AdapterModel()
    dummy = datatypes.RLTrainerPayload(
        prompt_ids=np.zeros((2, 4), dtype=np.int32),
        prompt_mask=np.ones((2, 4), dtype=np.int32),
        completion_ids=np.zeros((2, 4), dtype=np.int32),
        completion_mask=np.ones((2, 4), dtype=np.int32),
        advantages=np.zeros((2, 8), dtype=np.float32),
        routed_experts=np.zeros((2, 8, 0, 0), dtype=np.int16),
        metadata={"routed_experts_encode_fn": encode_fn, "tag": "moe"},
    )
    resp = self.worker.compile(dummy)
    self.assertTrue(resp.metadata["compiled"])
    self.assertLen(self.fake_trainer.compile_calls, 1)
    compiled_payload = self.fake_trainer.compile_calls[0]
    self.assertEqual(compiled_payload.routed_experts.shape, (2, 8, 40, 2, 5))
    self.assertEqual(compiled_payload.routed_experts.dtype, np.uint8)
    self.assertEqual(compiled_payload.metadata, {"tag": "moe"})

    # 2. No `routed_experts_encode_fn` -> raw `(2, 8, 40, 8)` int16 with
    # metadata preserved unchanged.
    self.fake_trainer.compile_calls.clear()
    raw_dummy = dataclasses.replace(dummy, metadata={"keep": 1})
    self.worker.compile(raw_dummy)
    raw_compiled = self.fake_trainer.compile_calls[0]
    self.assertEqual(raw_compiled.routed_experts.shape, (2, 8, 40, 8))
    self.assertEqual(raw_compiled.routed_experts.dtype, np.int16)
    self.assertEqual(raw_compiled.metadata, {"keep": 1})

    # 3. Native `trainer.model.config.num_layers` path (`num_experts <= 255`)
    # -> 4D uint8 `(2, 8, 12, 4)`.
    class _NativeCfg:
      num_layers = 12
      num_experts_per_tok = 4
      num_experts = 64

    class _NativeModel:
      config = _NativeCfg()

    self.fake_trainer.model = _NativeModel()
    self.fake_trainer.compile_calls.clear()
    self.worker.compile(dummy)
    native_compiled = self.fake_trainer.compile_calls[0]
    self.assertEqual(native_compiled.routed_experts.shape, (2, 8, 12, 4))
    self.assertEqual(native_compiled.routed_experts.dtype, np.uint8)
    self.assertEqual(native_compiled.metadata, {"tag": "moe"})

    # 4. Non-empty `routed_experts` is forwarded untouched.
    self.fake_trainer.compile_calls.clear()
    non_empty = dataclasses.replace(
        dummy,
        routed_experts=np.ones((2, 8, 12, 4), dtype=np.int16),
        metadata={"keep": 2},
    )
    self.worker.compile(non_empty)
    passthrough = self.fake_trainer.compile_calls[0]
    self.assertIs(passthrough, non_empty)
    self.assertIs(
        abstract_trainer.resolve_dummy_routed_experts(
            self.fake_trainer, compiled_payload
        ),
        compiled_payload,
    )

    # 5. Malformed rank < 2 zero-sized placeholder fails loud.
    malformed = dataclasses.replace(
        dummy, routed_experts=np.zeros((0,), dtype=np.int16)
    )
    with self.assertRaisesRegex(ValueError, "rank >= 2"):
      abstract_trainer.resolve_dummy_routed_experts(
          self.fake_trainer, malformed
      )

    # 6. Model without any non-None config fails loud with a clear ValueError.
    class _ConfiglessModel:
      config = None

    self.fake_trainer.model = _ConfiglessModel()
    with self.assertRaisesRegex(ValueError, "non-None"):
      abstract_trainer.resolve_dummy_routed_experts(self.fake_trainer, dummy)

  def test_offload_markers_and_stop_serializes_with_inflight_step(self):
    attr = "_tunix_offload_to_thread"
    for offloaded_name in (
        "initialize",
        "compile",
        "start",
        "stop",
        "with_loss_fn",
        "with_gen_model_input_fn",
        "set_target_metadata",
        "set_target_state",
        "set_rollout_mesh_shapes",
        "fwd_bwd",
        "update",
        "eval_step",
        "run_eval",
        "per_token_logps",
        "save_checkpoint",
        "restore_checkpoint",
        "prepare_weight_sync",
        "get_metrics",
    ):
      self.assertTrue(
          getattr(getattr(self.worker, offloaded_name), attr, False),
          msg=f"{offloaded_name} should opt in to worker-thread offloading",
      )
    # Neither on the worker thread nor inline: it runs on a thread of its own.
    self.assertTrue(
        inspect.iscoroutinefunction(self.worker.release_weight_sync)
    )
    for inline_name in ("heartbeat", "info"):
      self.assertFalse(
          getattr(getattr(self.worker, inline_name), attr, False),
          msg=f"{inline_name} must remain inline on the event loop",
      )

    entered_step = threading.Event()
    release_step = threading.Event()
    close_called = threading.Event()

    def _blocking_fwd_bwd(payload):
      del payload
      entered_step.set()
      if not release_step.wait(timeout=10.0):
        raise TimeoutError("release_step timed out")
      return _IMMEDIATE_TOKEN

    def _recording_close():
      close_called.set()

    self.fake_trainer.fwd_bwd = _blocking_fwd_bwd
    self.fake_trainer.close = _recording_close
    req = datatypes.TrainRequest(
        request_id="req-lock",
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.array([[1]], dtype=np.int32),
            prompt_mask=np.ones((1, 1), dtype=np.float32),
            completion_ids=np.array([[2]], dtype=np.int32),
            completion_mask=np.array([[1]], dtype=np.float32),
            advantages=np.array([1.0], dtype=np.float32),
        ),
    )
    step_thread = threading.Thread(
        target=lambda: self.worker.fwd_bwd(request=req)
    )
    stop_thread = threading.Thread(target=self.worker.stop)
    step_thread.start()
    self.assertTrue(entered_step.wait(timeout=5.0))
    # heartbeat() and info() must remain non-blocking while _trainer_lock is
    # held by an in-flight fwd_bwd step.
    self.assertEqual(self.worker.heartbeat().state, datatypes.WorkerState.READY)
    self.assertEqual(self.worker.info().worker_id, "trainer_0")

    stop_thread.start()
    self.assertFalse(close_called.wait(timeout=0.05))
    release_step.set()
    step_thread.join(timeout=5.0)
    stop_thread.join(timeout=5.0)
    self.assertFalse(step_thread.is_alive())
    self.assertFalse(stop_thread.is_alive())
    self.assertTrue(close_called.is_set())
    self.assertEqual(self.worker.state, datatypes.WorkerState.STOPPED)

  def test_with_loss_fn_chunked_grpo_loss_matches_unchunked(self):
    batch, prompt_len, completion_len = 2, 3, 4
    example = datatypes.RLTrainerPayload(
        prompt_ids=np.arange(1, 1 + batch * prompt_len, dtype=np.int32).reshape(
            batch, prompt_len
        ),
        prompt_mask=np.ones((batch, prompt_len), dtype=np.int32),
        completion_ids=np.arange(
            1, 1 + batch * completion_len, dtype=np.int32
        ).reshape(batch, completion_len),
        completion_mask=np.ones((batch, completion_len), dtype=np.int32),
        advantages=np.array([1.0, -1.0], dtype=np.float32),
    )
    algo_config = algorithm_config.GRPOConfig(beta=0.0)
    algo_config.temperature = 1.0

    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer, logps_chunk_size=3
    )
    worker.with_loss_fn(algo_core.grpo_loss_fn)
    worker.initialize()
    chunked_fn = self.fake_trainer.loss_fn
    self.assertEqual(chunked_fn.keywords, {"compute_logps_chunk_size": 3})

    kwargs = dict(
        train_example=example, algo_config=algo_config, pad_id=0, eos_id=0
    )
    chunked = chunked_fn(self.fake_trainer.model, **kwargs)
    unchunked = algo_core.grpo_loss_fn(self.fake_trainer.model, **kwargs)

    np.testing.assert_allclose(
        np.asarray(chunked.primary_loss.compute()),
        np.asarray(unchunked.primary_loss.compute()),
        rtol=1e-5,
        atol=1e-5,
    )

  def test_fwd_bwd_with_train_request(self):
    payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array([[1, 2], [1, 2]], dtype=np.int32),
        prompt_mask=np.ones((2, 2), dtype=np.float32),
        completion_ids=np.array([[3, 4], [3, 4]], dtype=np.int32),
        completion_mask=np.array([[1, 1], [1, 0]], dtype=np.float32),
        advantages=np.array([1.0, 2.0], dtype=np.float32),
        metadata={"step": 1},
    )
    request = datatypes.TrainRequest(
        request_id="req-train-123",
        payload=payload,
        metadata={"batch_id": "b0"},
    )

    resp = self.worker.fwd_bwd(request=request)

    self.assertIsInstance(resp, datatypes.Response)
    self.assertEqual(resp.request_id, "req-train-123")
    self.assertEqual(resp.metadata["worker_id"], "trainer_0")
    self.assertEqual(resp.metadata["batch_id"], "b0")
    self.assertEqual(resp.metadata["policy_version"], 3)
    self.assertTrue(resp.metadata["queued"])
    self.assertLen(self.fake_trainer.fwd_bwd_calls, 1)
    self.assertIs(self.fake_trainer.fwd_bwd_calls[0], payload)

  def test_eval_step_with_train_request(self):
    payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array([[1]], dtype=np.int32),
        prompt_mask=np.ones((1, 1), dtype=np.float32),
        completion_ids=np.array([[2]], dtype=np.int32),
        completion_mask=np.array([[1]], dtype=np.float32),
        advantages=np.array([1.0], dtype=np.float32),
    )
    request = datatypes.TrainRequest(
        request_id="req-eval-456",
        payload=payload,
        metadata={"eval_split": "val"},
    )

    resp = self.worker.eval_step(request=request)

    self.assertIsInstance(resp, datatypes.Response)
    self.assertEqual(resp.request_id, "req-eval-456")
    self.assertEqual(resp.metadata["eval_split"], "val")
    self.assertTrue(resp.metadata["evaluated"])
    self.assertLen(self.fake_trainer.eval_step_calls, 1)
    self.assertIs(self.fake_trainer.eval_step_calls[0], payload)

  def test_update_returns_step_count(self):
    step, metrics = self.worker.update()
    self.assertEqual(step, 11)
    self.assertEqual(
        metrics,
        datatypes.MetricsBuffer(id=11, scalar_metrics={"loss": 0.25}),
    )

  def test_set_target_metadata_configures_trainer(self):
    metadata = datatypes.WeightSyncTargetMetadata(
        state={"params": datatypes.WeightSyncParamSpec((4, 4), "bfloat16")},
    )
    resp = self.worker.set_target_metadata(metadata=metadata)

    self.assertIsInstance(resp, datatypes.Response)
    self.assertTrue(resp.metadata["target_metadata_configured"])
    self.assertEqual(self.fake_trainer.target_metadata, metadata)
    self.assertEqual(self.fake_trainer.target_state, metadata.state)

  def test_set_target_metadata_hf_manifest_requires_supports_hf_mapping(self):
    hf_metadata = datatypes.WeightSyncTargetMetadata(
        state=None,
        hf_manifest='{"rules": []}',
        param_dtypes=(("layers.2.w", "bfloat16"), ("layers.10.w", "float32")),
    )
    with self.assertRaisesRegex(NotImplementedError, "supports_hf_mapping"):
      self.worker.set_target_metadata(metadata=hf_metadata)
    self.assertIsNone(self.fake_trainer.target_metadata)

    self.fake_trainer.supports_hf_mapping = True
    resp = self.worker.set_target_metadata(metadata=hf_metadata)
    self.assertTrue(resp.metadata["target_metadata_configured"])
    self.assertEqual(self.fake_trainer.target_metadata, hf_metadata)

  def test_set_target_metadata_rejects_invalid_type(self):
    with self.assertRaisesRegex(
        TypeError, "Expected metadata to be a WeightSyncTargetMetadata"
    ):
      self.worker.set_target_metadata(metadata={"params": 1})  # pyrefly: ignore[bad-argument-type]
    self.assertIsNone(self.fake_trainer.target_metadata)

  def test_set_target_state_configures_trainer(self):
    target_state = {"params": np.zeros((4, 4))}
    resp = self.worker.set_target_state(target_state=target_state)

    self.assertIsInstance(resp, datatypes.Response)
    self.assertTrue(resp.metadata["target_state_configured"])
    self.assertEqual(self.fake_trainer.target_state, target_state)

  def test_save_checkpoint_metadata_is_optional(self):
    with mock.patch.object(
        self.fake_trainer, "save_checkpoint", autospec=True
    ) as save:
      self.worker.save_checkpoint(step=42, force=True)
    save.assert_called_once_with(None, step=42, force=True)

  def test_set_target_state_falls_back_to_abstract_default(self):
    with mock.patch.object(
        FakeTrainer,
        "set_target_state",
        abstract_trainer.AbstractTrainer.set_target_state,
    ):
      resp = self.worker.set_target_state(target_state={"params": 1})
    self.assertTrue(resp.metadata["target_state_configured"])
    self.assertIsNone(self.fake_trainer.target_state)

  def test_set_rollout_mesh_shapes_forwards_when_supported_and_noops_otherwise(
      self,
  ):
    resp_noop = self.worker.set_rollout_mesh_shapes(
        mesh_shapes={"token_embedder.embedding": [8, 1]},
        replicate_max_bytes=16 * 1024 * 1024,
    )
    self.assertFalse(resp_noop.metadata["rollout_mesh_shapes_configured"])

    calls = []

    class _AlignableTrainer(FakeTrainer):

      def set_rollout_mesh_shapes(self, mesh_shapes, **kwargs):
        calls.append((mesh_shapes, kwargs))

    alignable_trainer = _AlignableTrainer()
    alignable_worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: alignable_trainer,
        worker_id="trainer_alignable",
    )
    self.addCleanup(alignable_worker.stop)
    alignable_worker.initialize()

    resp_explicit = alignable_worker.set_rollout_mesh_shapes(
        mesh_shapes={"token_embedder.embedding": [8, 1]},
        replicate_max_bytes=8 * 1024 * 1024,
    )
    self.assertTrue(resp_explicit.metadata["rollout_mesh_shapes_configured"])

    # When replicate_max_bytes is None, omit it so trainer default applies.
    resp_default = alignable_worker.set_rollout_mesh_shapes(
        mesh_shapes={"token_embedder.embedding": [4, 2]},
    )
    self.assertTrue(resp_default.metadata["rollout_mesh_shapes_configured"])
    self.assertEqual(
        calls,
        [
            (
                {"token_embedder.embedding": [8, 1]},
                {"replicate_max_bytes": 8 * 1024 * 1024},
            ),
            ({"token_embedder.embedding": [4, 2]}, {}),
        ],
    )

    for bad_max_bytes in (True, False, -1, 1.5):
      with self.subTest(bad_max_bytes=bad_max_bytes):
        with self.assertRaisesRegex(
            ValueError, "replicate_max_bytes must be a non-negative int"
        ):
          alignable_worker.set_rollout_mesh_shapes(
              mesh_shapes={"w": [1]},
              replicate_max_bytes=bad_max_bytes,
          )

    with mock.patch.object(
        alignable_trainer,
        "set_rollout_mesh_shapes",
        side_effect=RuntimeError("called after round 0"),
    ):
      with self.assertRaisesRegex(RuntimeError, "called after round 0"):
        alignable_worker.set_rollout_mesh_shapes(mesh_shapes={"w": [2]})

  def _expected_logps(self, request, chunk_size=0):
    graphdef, state = nnx.split(self.fake_trainer.model)
    return np.asarray(
        rl_common.compute_per_token_logps(
            graphdef,
            state,
            prompt_tokens=jnp.asarray(request.prompt_tokens),
            completion_tokens=jnp.asarray(request.completion_tokens),
            pad_id=request.pad_id,
            eos_id=request.eos_id,
            stop_gradient=True,
            temperature=request.temperature,
            chunk_size=chunk_size,
            segment_ids=(
                None
                if request.segment_ids is None
                else jnp.asarray(request.segment_ids)
            ),
            segment_positions=(
                None
                if request.segment_positions is None
                else jnp.asarray(request.segment_positions)
            ),
        )
    )

  def _unpacked_request(self, temperature=1.0):
    batch, prompt_len, completion_len = 3, 3, 4
    return datatypes.LogprobsRequest(
        prompt_tokens=np.arange(
            1, 1 + batch * prompt_len, dtype=np.int32
        ).reshape(batch, prompt_len),
        completion_tokens=np.arange(
            1, 1 + batch * completion_len, dtype=np.int32
        ).reshape(batch, completion_len),
        temperature=temperature,
        pad_id=0,
        eos_id=0,
    )

  def test_per_token_logps_matches_reference_scorer(self):
    request = self._unpacked_request()

    result = self.worker.per_token_logps(items=request)

    self.assertIsInstance(result, datatypes.LogprobsResponse)
    self.assertEqual(result.request_id, request.request_id)
    self.assertEqual(result.model_version, self.fake_trainer.policy_version)
    self.assertIsInstance(result.per_token_logps, np.ndarray)
    self.assertEqual(result.per_token_logps.dtype, np.float32)
    self.assertEqual(result.per_token_logps.shape, (3, 4))
    # Whole request in one forward by default.
    self.assertLen(self.fake_trainer.fwd_only_calls, 1)
    np.testing.assert_allclose(
        result.per_token_logps,
        self._expected_logps(request),
        rtol=1e-4,
        atol=1e-4,
    )

  def test_per_token_logps_micro_batches_in_order(self):
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer,
        worker_id="trainer_1",
        logps_micro_batch_size=2,
    )
    worker.initialize()
    request = self._unpacked_request()

    result = worker.per_token_logps(items=request)

    self.assertLen(self.fake_trainer.fwd_only_calls, 2)
    first_payload = self.fake_trainer.fwd_only_calls[0]
    second_payload = self.fake_trainer.fwd_only_calls[1]
    self.assertIsInstance(first_payload, datatypes.LogprobsScoringPayload)
    np.testing.assert_array_equal(
        first_payload.completion_ids, request.completion_tokens[:2]
    )
    np.testing.assert_array_equal(
        second_payload.completion_ids, request.completion_tokens[2:]
    )
    np.testing.assert_allclose(
        result.per_token_logps,
        self._expected_logps(request),
        rtol=1e-4,
        atol=1e-4,
    )

  def test_per_token_logps_temperature_and_chunked_vocab(self):
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer,
        worker_id="trainer_2",
        logps_chunk_size=3,
    )
    worker.initialize()
    request = self._unpacked_request(temperature=0.7)

    result = worker.per_token_logps(items=request)

    payload = self.fake_trainer.fwd_only_calls[0]
    self.assertEqual(payload.pad_id, 0)
    self.assertEqual(payload.eos_id, 0)
    self.assertEqual(payload.temperature, 0.7)
    np.testing.assert_allclose(
        result.per_token_logps,
        self._expected_logps(request, chunk_size=3),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        result.per_token_logps,
        self._expected_logps(request),
        rtol=1e-4,
        atol=1e-4,
    )

  def test_per_token_logps_packed_request(self):
    request = datatypes.LogprobsRequest(
        prompt_tokens=np.zeros((2, 0), dtype=np.int32),
        completion_tokens=np.array([[3, 4, 5], [3, 4, 0]], dtype=np.int32),
        temperature=1.0,
        pad_id=0,
        eos_id=0,
        segment_ids=np.array([[1, 1, 1], [1, 1, 0]], dtype=np.int32),
        segment_positions=np.array([[0, 1, 2], [0, 1, 0]], dtype=np.int32),
    )

    result = self.worker.per_token_logps(items=request)

    self.assertEqual(result.per_token_logps.shape, (2, 3))
    np.testing.assert_allclose(
        result.per_token_logps,
        self._expected_logps(request),
        rtol=1e-4,
        atol=1e-4,
    )

  def test_per_token_logps_empty_batch_raises(self):
    request = datatypes.LogprobsRequest(
        prompt_tokens=np.zeros((0, 3), dtype=np.int32),
        completion_tokens=np.zeros((0, 4), dtype=np.int32),
        temperature=1.0,
        pad_id=0,
        eos_id=0,
    )
    with self.assertRaises(ValueError):
      self.worker.per_token_logps(items=request)
    self.assertEmpty(self.fake_trainer.fwd_only_calls)
    self.assertEqual(self.worker.state, datatypes.WorkerState.ERROR)

  def test_per_token_logps_requires_pad_and_eos(self):
    request = datatypes.LogprobsRequest(
        prompt_tokens=np.zeros((1, 0), dtype=np.int32),
        completion_tokens=np.array([[3, 4]], dtype=np.int32),
        temperature=1.0,
    )
    with self.assertRaises(ValueError):
      self.worker.per_token_logps(items=request)
    self.assertEmpty(self.fake_trainer.fwd_only_calls)

  def test_per_token_logps_without_routing_passes_none(self):
    self.worker.per_token_logps(items=self._unpacked_request())
    payload = self.fake_trainer.fwd_only_calls[0]
    self.assertIsNone(payload.routed_experts)
    self.assertIsNone(payload.token_mask)

  def test_per_token_logps_payload_uses_scoring_payload_without_rl_masks(self):
    request = self._unpacked_request(temperature=0.7)
    self.worker.per_token_logps(items=request)
    payload = self.fake_trainer.fwd_only_calls[0]
    self.assertIsInstance(payload, datatypes.LogprobsScoringPayload)
    np.testing.assert_array_equal(payload.prompt_ids, request.prompt_tokens)
    np.testing.assert_array_equal(
        payload.completion_ids, request.completion_tokens
    )
    self.assertEqual(payload.pad_id, request.pad_id)
    self.assertEqual(payload.eos_id, request.eos_id)
    self.assertEqual(payload.temperature, request.temperature)
    self.assertFalse(hasattr(payload, "prompt_mask"))
    self.assertFalse(hasattr(payload, "completion_mask"))
    self.assertFalse(hasattr(payload, "advantages"))

  def test_per_token_logps_forwards_token_mask_per_micro_batch(self):
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer,
        logps_micro_batch_size=2,
    )
    worker.initialize()
    # Explicit validity for left-padded prompts and right-padded completions.
    token_mask = np.array(
        [[0, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 0, 0]],
        dtype=np.int32,
    )
    request = dataclasses.replace(
        self._unpacked_request(), token_mask=token_mask
    )
    with mock.patch.object(
        rl_common,
        "compute_per_token_logps",
        wraps=rl_common.compute_per_token_logps,
    ) as compute:
      worker.per_token_logps(items=request)
    scored = [call.kwargs["token_mask"] for call in compute.call_args_list]
    self.assertLen(scored, 2)
    for chunk in scored:
      self.assertEqual(chunk.dtype, jnp.bool_)
    np.testing.assert_array_equal(scored[0], token_mask[:2].astype(np.bool_))
    np.testing.assert_array_equal(scored[1], token_mask[2:].astype(np.bool_))

  def test_per_token_logps_rejects_mismatched_token_mask_shape(self):
    for bad_shape in ((4, 7), (2, 7), (3, 6)):
      with self.subTest(bad_shape=bad_shape):
        worker = trainer_worker.TrainerWorker(
            trainer_factory=lambda: self.fake_trainer,
            logps_micro_batch_size=2,
        )
        worker.initialize()
        request = dataclasses.replace(
            self._unpacked_request(),
            token_mask=np.ones(bad_shape, dtype=np.bool_),
        )
        with self.assertRaisesRegex(ValueError, "token_mask shape"):
          worker.per_token_logps(items=request)
        self.assertEmpty(self.fake_trainer.fwd_only_calls)

  def test_per_token_logps_rejects_segment_metadata_with_token_mask(self):
    request = datatypes.LogprobsRequest(
        request_id="packed_with_mask",
        prompt_tokens=np.zeros((2, 0), dtype=np.int32),
        completion_tokens=np.ones((2, 4), dtype=np.int32),
        temperature=1.0,
        pad_id=0,
        eos_id=1,
        segment_ids=np.ones((2, 4), dtype=np.int32),
        segment_positions=np.zeros((2, 4), dtype=np.int32),
        token_mask=np.ones((2, 4), dtype=np.bool_),
    )
    with self.assertRaisesRegex(ValueError, "not both"):
      self.worker.per_token_logps(items=request)
    self.assertEmpty(self.fake_trainer.fwd_only_calls)

  def test_per_token_logps_forwards_routed_experts_per_micro_batch(self):
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer,
        worker_id="trainer_3",
        logps_micro_batch_size=2,
    )
    worker.initialize()
    request = self._unpacked_request()
    batch, seq_len = 3, 3 + 4
    # Row i routes every token to expert i, so a mis-sliced row is visible.
    routed = np.broadcast_to(
        np.arange(batch, dtype=np.int32).reshape(batch, 1, 1, 1),
        (batch, seq_len, 2, 2),
    )
    request = dataclasses.replace(request, routed_experts=routed)

    result = worker.per_token_logps(items=request)

    self.assertLen(self.fake_trainer.fwd_only_calls, 2)
    first_payload = self.fake_trainer.fwd_only_calls[0]
    second_payload = self.fake_trainer.fwd_only_calls[1]
    self.assertEqual(first_payload.routed_experts.dtype, np.int16)
    np.testing.assert_array_equal(first_payload.routed_experts, routed[:2])
    np.testing.assert_array_equal(second_payload.routed_experts, routed[2:])
    # The fake model does not accept `forced_routed_experts`, so scoring is
    # unchanged; the routing is only forwarded.
    np.testing.assert_allclose(
        result.per_token_logps,
        self._expected_logps(request),
        rtol=1e-4,
        atol=1e-4,
    )

    # Also verify compact uint8 (4D) and uint10 (5D) routed_experts are kept
    # in compact uint8 form without widening to int16.
    for shape in ((batch, seq_len, 2, 4), (batch, seq_len, 2, 1, 5)):
      self.fake_trainer.fwd_only_calls.clear()
      compact_routed = np.ones(shape, dtype=np.uint8)
      compact_req = dataclasses.replace(request, routed_experts=compact_routed)
      worker.per_token_logps(items=compact_req)
      self.assertLen(self.fake_trainer.fwd_only_calls, 2)
      payload0 = self.fake_trainer.fwd_only_calls[0]
      payload1 = self.fake_trainer.fwd_only_calls[1]
      self.assertEqual(payload0.routed_experts.dtype, np.uint8)
      self.assertEqual(payload0.routed_experts.shape, (2,) + shape[1:])
      self.assertEqual(payload1.routed_experts.dtype, np.uint8)
      self.assertEqual(payload1.routed_experts.shape, (1,) + shape[1:])

  def test_per_token_logps_end_to_end_with_real_peft_trainer(self):
    tc.safe_set_n_cpu_devices(2)
    mesh = shd.Mesh(
        devices=np.array(jax.devices()[:2]).reshape(2, 1),
        axis_names=("fsdp", "tp"),
    )
    model = tc.ToyTransformer(config=tc.ModelConfig(), rngs=nnx.Rngs(0))
    config = peft_trainer_v2.TrainingConfig(
        eval_every_n_steps=100, max_steps=100
    )
    real_trainer = peft_trainer_v2.PeftTrainer(model, optax.sgd(1e-3), config)
    with self.assertRaises(ValueError):
      FakeTrainer().fwd_only(
          datatypes.LogprobsScoringPayload(
              prompt_ids=np.zeros((2, 2), dtype=np.int32),
              completion_ids=np.ones((2, 2), dtype=np.int32),
              pad_id=0,
              eos_id=1,
              temperature=1.0,
          )
      )

    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: real_trainer,
        worker_id="real_peft_trainer",
        logps_micro_batch_size=2,
        logps_chunk_size=2,
    )
    worker.initialize()
    self.assertIsNone(real_trainer._jitted_fwd_only_fn)

    unpacked_req = datatypes.LogprobsRequest(
        prompt_tokens=np.arange(1, 13, dtype=np.int32).reshape(4, 3),
        completion_tokens=np.arange(1, 17, dtype=np.int32).reshape(4, 4),
        temperature=0.8,
        pad_id=0,
        eos_id=0,
    )
    packed_req = datatypes.LogprobsRequest(
        prompt_tokens=np.zeros((4, 0), dtype=np.int32),
        completion_tokens=np.array(
            [[3, 4, 5, 0], [3, 4, 0, 0], [6, 7, 8, 9], [1, 2, 0, 0]],
            dtype=np.int32,
        ),
        temperature=0.8,
        pad_id=0,
        eos_id=0,
        segment_ids=np.array(
            [[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0]],
            dtype=np.int32,
        ),
        segment_positions=np.array(
            [[0, 1, 2, 0], [0, 1, 0, 0], [0, 1, 2, 3], [0, 1, 0, 0]],
            dtype=np.int32,
        ),
    )

    with mesh:
      unpacked_resp = worker.per_token_logps(items=unpacked_req)
      self.assertIsNotNone(real_trainer._jitted_fwd_only_fn)

      packed_resp = worker.per_token_logps(items=packed_req)
      self.assertIsNotNone(real_trainer._jitted_fwd_only_fn)

    graphdef, state = nnx.split(model)
    for req, resp in ((unpacked_req, unpacked_resp), (packed_req, packed_resp)):
      expected = np.asarray(
          rl_common.compute_per_token_logps(
              graphdef,
              state,
              prompt_tokens=jnp.asarray(req.prompt_tokens),
              completion_tokens=jnp.asarray(req.completion_tokens),
              pad_id=req.pad_id,
              eos_id=req.eos_id,
              stop_gradient=True,
              temperature=req.temperature,
              chunk_size=2,
              segment_ids=(
                  None
                  if req.segment_ids is None
                  else jnp.asarray(req.segment_ids)
              ),
              segment_positions=(
                  None
                  if req.segment_positions is None
                  else jnp.asarray(req.segment_positions)
              ),
          )
      )
      np.testing.assert_allclose(
          resp.per_token_logps, expected, rtol=1e-4, atol=1e-4
      )


class TrainerWorkerExecutionContextTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.events = []

    class TrackingContext:

      def __init__(self, events):
        self._events = events

      def __enter__(self):
        self._events.append("enter_ctx")
        return self

      def __exit__(self, *args):
        self._events.append("exit_ctx")

    self.ctx = TrackingContext(self.events)
    self.fake_trainer = FakeTrainer()

    def _factory():
      self.events.append("create_trainer")
      return self.fake_trainer

    self.worker = trainer_worker.TrainerWorker(
        trainer_factory=_factory,
        worker_id="trainer_ctx",
        execution_context=self.ctx,
    )

  def test_trainer_factory_runs_within_execution_context_on_initialize(self):
    self.assertEmpty(self.events)
    self.worker.initialize()
    self.assertEqual(self.events, ["enter_ctx", "create_trainer", "exit_ctx"])

  def test_all_worker_operations_run_within_execution_context(self):
    self.events.clear()
    self.worker.initialize()
    self.assertEqual(self.events, ["enter_ctx", "create_trainer", "exit_ctx"])

    # Verify per_token_logps runs inside execution_context.
    self.events.clear()
    logps_req = datatypes.LogprobsRequest(
        prompt_tokens=np.zeros((1, 0), dtype=np.int32),
        completion_tokens=np.array([[3, 4]], dtype=np.int32),
        temperature=1.0,
        pad_id=0,
        eos_id=1,
    )
    self.worker.per_token_logps(items=logps_req)
    self.assertEqual(self.events, ["enter_ctx", "exit_ctx"])

    # Verify fwd_bwd runs inside execution_context.
    self.events.clear()
    train_req = datatypes.TrainRequest(
        request_id="req-1",
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.array([[1]], dtype=np.int32),
            prompt_mask=np.ones((1, 1), dtype=np.float32),
            completion_ids=np.array([[2]], dtype=np.int32),
            completion_mask=np.array([[1]], dtype=np.float32),
            advantages=np.array([1.0], dtype=np.float32),
        ),
    )
    self.worker.fwd_bwd(request=train_req)
    self.assertEqual(self.events, ["enter_ctx", "exit_ctx"])

    # Verify update, checkpoints, weight sync, and stop operations.
    for op in [
        self.worker.update,
        lambda: self.worker.save_checkpoint(metadata={"step": 1}),
        lambda: self.worker.restore_checkpoint(step=1),
        self.worker.prepare_weight_sync,
        lambda: asyncio.run(self.worker.release_weight_sync()),
        self.worker.stop,
    ]:
      self.events.clear()
      op()
      self.assertEqual(self.events, ["enter_ctx", "exit_ctx"])

  def test_execution_context_exits_cleanly_on_exception(self):
    self.worker.initialize()
    self.events.clear()

    def _failing_save(*args, **kwargs):
      del args, kwargs
      self.events.append("save_failed")
      raise RuntimeError("Disk full")

    self.fake_trainer.save_checkpoint = _failing_save
    with self.assertRaisesRegex(RuntimeError, "Disk full"):
      self.worker.save_checkpoint(metadata={"step": 1})

    self.assertEqual(self.events, ["enter_ctx", "save_failed", "exit_ctx"])

  def test_repeated_stop_closes_trainer_once(self):
    self.worker.initialize()
    close_calls = []
    self.fake_trainer.close = lambda: close_calls.append(1)

    first = self.worker.stop()
    second = self.worker.stop()

    self.assertEqual(self.worker.state, datatypes.WorkerState.STOPPED)
    self.assertNotIn("already_stopped", first.metadata)
    self.assertTrue(second.metadata["already_stopped"])
    self.assertEqual(close_calls, [1])

  def test_stop_keeps_failure_signal_without_reclosing_if_close_raises(self):
    self.worker.initialize()
    close_calls = []

    def _failing_close():
      close_calls.append(1)
      raise RuntimeError("checkpoint flush failed")

    self.fake_trainer.close = _failing_close
    observed_aborts = []
    self.worker.set_on_stop(observed_aborts.append)

    # A clean (non-abort) stop whose close fails is escalated to an abort.
    with self.assertRaisesRegex(RuntimeError, "checkpoint flush failed"):
      self.worker.stop()

    self.assertEqual(self.worker.state, datatypes.WorkerState.STOPPED)
    self.assertEqual(close_calls, [1])
    self.assertEqual(observed_aborts, [True])
    self.assertEqual(
        self.worker.heartbeat().last_error, "checkpoint flush failed"
    )

    # Local teardown (`worker_service.stop()`) does not re-close the trainer,
    # but still surfaces the earlier failure with the abort flag latched.
    with self.assertRaisesRegex(
        RuntimeError, "failed to stop cleanly earlier: checkpoint flush failed"
    ):
      self.worker.stop()
    self.assertEqual(close_calls, [1])
    self.assertEqual(observed_aborts, [True, True])


class TrainerWorkerOTelMetricsTest(parameterized.TestCase):
  """Verifies direct OpenTelemetry SDK instruments emitted by TrainerWorker."""

  def setUp(self):
    super().setUp()
    self.reader = sdk_metrics_export.InMemoryMetricReader()
    self.meter_provider = sdk_metrics.MeterProvider(
        metric_readers=[self.reader]
    )
    self.addCleanup(self.meter_provider.shutdown)
    self.fake_trainer = FakeTrainer()
    self.worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer,
        worker_id="trainer_otel_0",
        otel_meter_provider=self.meter_provider,
    )
    self.addCleanup(self.worker.stop)
    self.worker.initialize()

  def test_emits_step_duration_tokens_processed_and_weight_sync_duration(self):
    # 1. Padded RLTrainerPayload with BatchAssembler-stamped token counts:
    # total=14, valid=9, padded=5.
    padded_rl_req = datatypes.TrainRequest(
        request_id="req-padded",
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32),
            prompt_mask=np.array(
                [[0.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float32
            ),
            completion_ids=np.array(
                [[10, 11, 12, 0], [20, 21, 0, 0]], dtype=np.int32
            ),
            completion_mask=np.array(
                [[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=np.float32
            ),
            advantages=np.array([1.0, -1.0], dtype=np.float32),
            metadata={"valid_tokens": 9, "capacity_tokens": 14},
        ),
    )
    # 2. Sequence-packed RLTrainerPayload with BatchAssembler-stamped token
    # counts: total=6, valid=4, padded=2.
    packed_rl_req = datatypes.TrainRequest(
        request_id="req-packed",
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.zeros((1, 0), dtype=np.int32),
            prompt_mask=np.zeros((1, 0), dtype=np.float32),
            completion_ids=np.array([[1, 2, 3, 4, 0, 0]], dtype=np.int32),
            completion_mask=np.array(
                [[0.0, 1.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float32
            ),
            advantages=np.zeros((1, 6), dtype=np.float32),
            segment_ids=np.array([[1, 1, 2, 2, 0, 0]], dtype=np.int32),
            segment_positions=np.array([[0, 1, 0, 1, 0, 0]], dtype=np.int32),
            metadata={"valid_tokens": 4, "capacity_tokens": 6},
        ),
    )
    # 3. SFTTrainerPayload without BatchAssembler token metadata: records
    # step.duration without emitting token counts.
    sft_req = datatypes.TrainRequest(
        request_id="req-sft",
        payload=datatypes.SFTTrainerPayload(
            token_ids=np.array([[1, 2, 3, 0]], dtype=np.int32),
            token_mask=np.array([[1.0, 1.0, 1.0, 0.0]], dtype=np.float32),
        ),
    )

    # Pin exact duration windows via `otel_metrics.perf_counter_s`:
    # - fwd_bwd #1: [1.0, 1.1] -> 0.1s
    # - fwd_bwd #2: [2.0, 2.2] -> 0.2s
    # - fwd_bwd #3: [3.0, 3.3] -> 0.3s (sum = 0.6s, count = 3)
    # - update (including get_metrics): [4.0, 4.25] -> 0.25s
    # - eval_step: [5.0, 5.15] -> 0.15s
    # - per_token_logps: [6.0, 6.4] -> 0.4s
    # - save_checkpoint: [7.0, 7.5] -> 0.5s
    # - prepare_weight_sync ("send"): [8.0, 8.35] -> 0.35s
    # - release_weight_sync ("release"): [9.0, 9.05] -> 0.05s
    orig_get_metrics = self.fake_trainer.get_metrics
    with mock.patch.object(
        otel_metrics,
        "perf_counter_s",
        side_effect=[
            1.0,
            1.1,
            2.0,
            2.2,
            3.0,
            3.3,
            4.0,
            4.25,
            5.0,
            5.15,
            6.0,
            6.4,
            7.0,
            7.5,
            8.0,
            8.35,
            9.0,
            9.05,
        ],
    ) as perf_mock:
      with mock.patch.object(
          self.fake_trainer,
          "get_metrics",
          autospec=True,
          side_effect=lambda: (
              self.assertEqual(perf_mock.call_count, 7) or orig_get_metrics()
          ),
      ):
        self.worker.fwd_bwd(request=padded_rl_req)
        self.worker.fwd_bwd(request=packed_rl_req)
        self.worker.fwd_bwd(request=sft_req)
        self.worker.update()
      self.worker.eval_step(request=sft_req)
      self.worker.per_token_logps(
          items=datatypes.LogprobsRequest(
              prompt_tokens=np.zeros((1, 0), dtype=np.int32),
              completion_tokens=np.array([[3, 4]], dtype=np.int32),
              temperature=1.0,
              pad_id=0,
              eos_id=1,
          )
      )
      self.worker.save_checkpoint(metadata={"step": 11}, step=11)
      self.worker.prepare_weight_sync()
      asyncio.run(self.worker.release_weight_sync())

    metrics = otel_testing.collect_metrics(self.reader)

    # Verify tokens.processed: valid = 9 + 4 = 13, padded = 5 + 2 = 7
    tokens_by_type = {
        attrs["token_type"]: (val, attrs)
        for val, _, attrs in metrics["tunix.trainer.tokens.processed"]
    }
    self.assertEqual(
        tokens_by_type["valid"],
        (13, {"worker_id": "trainer_otel_0", "token_type": "valid"}),
    )
    self.assertEqual(
        tokens_by_type["padded"],
        (7, {"worker_id": "trainer_otel_0", "token_type": "padded"}),
    )

    # Verify step.duration phases and exact recorded durations
    step_by_phase = {
        attrs["phase"]: (val, cnt, attrs)
        for val, cnt, attrs in metrics["tunix.trainer.step.duration"]
    }
    self.assertCountEqual(
        step_by_phase.keys(),
        [
            "fwd_bwd",
            "fwd_bwd_device",
            "optimizer_step",
            "eval_step",
            "per_token_logps",
            "checkpoint_save",
        ],
    )
    self.assertAlmostEqual(step_by_phase["fwd_bwd"][0], 0.6, places=5)
    self.assertEqual(step_by_phase["fwd_bwd"][1], 3)
    self.assertEqual(step_by_phase["fwd_bwd_device"][1], 3)
    self.assertGreaterEqual(step_by_phase["fwd_bwd_device"][0], 0.0)
    self.assertAlmostEqual(step_by_phase["optimizer_step"][0], 0.25, places=5)
    self.assertEqual(step_by_phase["optimizer_step"][1], 1)
    self.assertAlmostEqual(step_by_phase["eval_step"][0], 0.15, places=5)
    self.assertEqual(step_by_phase["eval_step"][1], 1)
    self.assertAlmostEqual(step_by_phase["per_token_logps"][0], 0.4, places=5)
    self.assertEqual(step_by_phase["per_token_logps"][1], 1)
    self.assertAlmostEqual(step_by_phase["checkpoint_save"][0], 0.5, places=5)
    self.assertEqual(step_by_phase["checkpoint_save"][1], 1)
    for _, _, phase_attrs in step_by_phase.values():
      self.assertEqual(phase_attrs["worker_id"], "trainer_otel_0")

    # Verify weight_sync.duration (both prepare "send" and "release")
    ws_by_dir = {
        attrs["direction"]: (val, cnt, attrs)
        for val, cnt, attrs in metrics["tunix.trainer.weight_sync.duration"]
    }
    self.assertCountEqual(ws_by_dir.keys(), ["send", "release"])
    self.assertAlmostEqual(ws_by_dir["send"][0], 0.35, places=5)
    self.assertEqual(ws_by_dir["send"][1], 1)
    self.assertAlmostEqual(ws_by_dir["release"][0], 0.05, places=5)
    self.assertEqual(ws_by_dir["release"][1], 1)
    for _, _, ws_attrs in ws_by_dir.values():
      self.assertEqual(ws_attrs["worker_id"], "trainer_otel_0")
    self.assertCountEqual(
        metrics,
        [
            "tunix.trainer.step.duration",
            "tunix.trainer.tokens.processed",
            "tunix.trainer.weight_sync.duration",
            "tunix.trainer.idle_current_sec",
            "tunix.trainer.idle_total_sec",
        ],
    )

  def test_packed_payload_token_mask_flops_and_peak_wiring(self):
    @dataclasses.dataclass(frozen=True)
    class _ExternalSpec:
      fwd_bwd_tflops_per_token: float
      fwd_only_tflops_per_token: float
      attn_fwd_tflops_per_token_sq: float = 0.0
      local_attn_fwd_tflops_per_token_sq: float = 0.0
      sliding_window_size: int | None = None

    class _FlopsFakeTrainer(FakeTrainer):

      def __init__(self, spec_fn=None):
        super().__init__()
        self._spec_fn = spec_fn

      def flops_spec(self):
        if self._spec_fn is not None:
          return self._spec_fn()
        return _ExternalSpec(
            fwd_bwd_tflops_per_token=6000.0 / 1e12,
            fwd_only_tflops_per_token=2000.0 / 1e12,
            attn_fwd_tflops_per_token_sq=128.0 / 1e12,
        )

    def _make_trainer():
      return _FlopsFakeTrainer()

    clock_t = [10.0]
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)
    fake_tpu = mock.Mock(device_kind="TPU v6e", coords=(0, 0, 0), slice_index=0)
    with mock.patch.object(jax, "devices", return_value=[fake_tpu]):
      worker = trainer_worker.TrainerWorker(
          trainer_factory=_make_trainer,
          worker_id="trainer_packed_flops",
          otel_meter_provider=provider,
          idle_clock=lambda: clock_t[0],
          allocated_chips=4,
      )
      self.addCleanup(worker.stop)
      worker.initialize()

    # 2 packed rows with 3 active segments and 9 valid tokens (`num_sequences=3`
    # overrides static `num_segments=65` bucket bound).
    seg_ids = np.array([[1, 1, 1, 2, 2, 0], [1, 1, 1, 1, 0, 0]], dtype=np.int32)
    clock_t[0] = 12.0
    worker.fwd_bwd(
        datatypes.TrainRequest(
            request_id="req-packed",
            payload=datatypes.RLTrainerPayload(
                prompt_ids=np.array(
                    [[1, 2, 3, 4, 5, 0], [6, 7, 8, 9, 0, 0]], dtype=np.int32
                ),
                prompt_mask=np.ones((2, 6), dtype=np.float32),
                completion_ids=np.zeros((2, 6), dtype=np.int32),
                completion_mask=np.zeros((2, 6), dtype=np.float32),
                advantages=np.zeros((2, 6), dtype=np.float32),
                segment_ids=seg_ids,
                num_segments=65,
                metadata={
                    "valid_tokens": 9,
                    "capacity_tokens": 12,
                    "num_sequences": 3,
                },
            ),
        )
    )
    # Packed `per_token_logps` counts non-zero `segment_ids` (incl. pad_id=0).
    clock_t[0] = 15.0
    worker.per_token_logps(
        datatypes.LogprobsRequest(
            prompt_tokens=np.array([[0, 2, 3], [6, 7, 8]], dtype=np.int32),
            completion_tokens=np.array([[4, 5, 0], [9, 0, 0]], dtype=np.int32),
            temperature=1.0,
            pad_id=0,
            eos_id=1,
            segment_ids=seg_ids,
            segment_positions=np.zeros_like(seg_ids),
        )
    )
    # `token_mask` counts valid tokens (4, 1 active row) and ignores filler row
    # + all-False masks.
    worker.per_token_logps(
        datatypes.LogprobsRequest(
            prompt_tokens=np.array([[0, 2], [0, 0]], dtype=np.int32),
            completion_tokens=np.array([[3, 4], [0, 0]], dtype=np.int32),
            temperature=1.0,
            pad_id=0,
            eos_id=0,
            token_mask=np.array(
                [[True, True, True, True], [False, False, False, False]],
                dtype=np.bool_,
            ),
        )
    )
    worker.per_token_logps(
        datatypes.LogprobsRequest(
            prompt_tokens=np.array([[1, 2]], dtype=np.int32),
            completion_tokens=np.array([[3, 4]], dtype=np.int32),
            temperature=1.0,
            pad_id=0,
            eos_id=1,
            token_mask=np.zeros((1, 4), dtype=np.bool_),
        )
    )
    metrics = otel_testing.collect_metrics(reader)
    flops_by_op = {
        attrs["op"]: val
        for val, _, attrs in metrics["tunix.trainer.flops.total"]
    }
    expected_packed_fwd = 9.0 * (2000.0 + 128.0 * 3.0) / 1e12
    expected_mask_fwd = 4.0 * (2000.0 + 128.0 * 4.0) / 1e12
    self.assertAlmostEqual(
        flops_by_op["fwd_bwd"], 3.0 * expected_packed_fwd, places=15
    )
    self.assertAlmostEqual(
        flops_by_op["per_token_logps"],
        expected_packed_fwd + expected_mask_fwd,
        places=15,
    )
    peak_by_scope = {
        attrs["scope"]: val
        for val, _, attrs in metrics["tunix.trainer.peak_tflops_sec"]
    }
    self.assertAlmostEqual(
        peak_by_scope["wall"], 4.0 * 918.0 * 5.0, places=5
    )

    # MFU auto-configuration must fail open if `flops_spec()` raises.
    def _boom():
      raise RuntimeError("unsupported custom model")

    fail_open_worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: _FlopsFakeTrainer(spec_fn=_boom),
        worker_id="trainer_mfu_fail_open",
        otel_meter_provider=provider,
    )
    self.addCleanup(fail_open_worker.stop)
    resp = fail_open_worker.initialize()
    self.assertTrue(resp.metadata["initialized"])
    self.assertEqual(fail_open_worker.state, datatypes.WorkerState.READY)

  def test_no_flops_spec_skips_both_flops_and_peak_tflops_on_tpu(self):
    self.assertNotIsInstance(FakeTrainer(), flops_spec.SupportsFlopsSpec)

    clock_t = [10.0]
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)
    fake_tpu = mock.Mock(device_kind="TPU v6e", coords=(0, 0, 0), slice_index=0)
    with mock.patch.object(jax, "devices", return_value=[fake_tpu]):
      worker = trainer_worker.TrainerWorker(
          trainer_factory=FakeTrainer,
          worker_id="trainer_no_flops_spec_tpu",
          otel_meter_provider=provider,
          idle_clock=lambda: clock_t[0],
          allocated_chips=4,
      )
      self.addCleanup(worker.stop)
      resp = worker.initialize()
      self.assertTrue(resp.metadata["initialized"])

    clock_t[0] = 15.0
    worker.fwd_bwd(
        datatypes.TrainRequest(
            request_id="req-no-model",
            payload=datatypes.RLTrainerPayload(
                prompt_ids=np.array([[1, 2]], dtype=np.int32),
                prompt_mask=np.ones((1, 2), dtype=np.float32),
                completion_ids=np.array([[3, 4]], dtype=np.int32),
                completion_mask=np.ones((1, 2), dtype=np.float32),
                advantages=np.array([1.0], dtype=np.float32),
                metadata={
                    "valid_tokens": 4,
                    "capacity_tokens": 4,
                    "num_sequences": 1,
                },
            ),
        )
    )
    metrics = otel_testing.collect_metrics(reader)
    self.assertNotIn("tunix.trainer.flops.total", metrics)
    self.assertNotIn("tunix.trainer.peak_tflops_sec", metrics)

  def test_token_metadata_validation_and_failed_fwd_bwd_edge_cases(self):
    # 1. Multi-turn RLTrainerPayload with loss-masked observation tokens
    # (`completion_mask == 0` on turn 1 observation): BatchAssembler stamps
    # `valid_tokens=3, capacity_tokens=4` so observation tokens count as valid.
    first_rl_req = datatypes.TrainRequest(
        request_id="req-first-rl",
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.array([[10]], dtype=np.int32),
            prompt_mask=np.array([[1.0]], dtype=np.float32),
            completion_ids=np.array([[11, 12, 0]], dtype=np.int32),
            completion_mask=np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
            advantages=np.zeros((1, 3), dtype=np.float32),
            metadata={"valid_tokens": 3, "capacity_tokens": 4},
        ),
    )
    # 2. Second RLTrainerPayload: valid=4, capacity=5 (padded=1).
    second_rl_req = datatypes.TrainRequest(
        request_id="req-second-rl",
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.array([[1, 2]], dtype=np.int32),
            prompt_mask=np.array([[1.0, 1.0]], dtype=np.float32),
            completion_ids=np.array([[3, 4, 0]], dtype=np.int32),
            completion_mask=np.array([[1.0, 1.0, 0.0]], dtype=np.float32),
            advantages=np.zeros((1, 3), dtype=np.float32),
            metadata={"valid_tokens": 4, "capacity_tokens": 5},
        ),
    )
    self.worker.fwd_bwd(request=first_rl_req)
    with mock.patch.object(
        self.fake_trainer,
        "fwd_bwd",
        autospec=True,
        side_effect=RuntimeError("nan loss"),
    ):
      with self.assertRaisesRegex(RuntimeError, "nan loss"):
        self.worker.fwd_bwd(request=first_rl_req)
    # `WorkerState.ERROR` has no public transition back to `INITIALIZING` or
    # `READY` (`WorkerState.can_transition_to`).
    self.worker._state = datatypes.WorkerState.READY
    self.worker.fwd_bwd(request=second_rl_req)

    # The worker stays READY across a round, so a failing
    # `release_weight_sync` leaves it READY; it must still record no
    # `direction="release"` sample.
    self.worker.prepare_weight_sync()
    self.assertEqual(self.worker.state, datatypes.WorkerState.READY)
    with mock.patch.object(
        self.fake_trainer,
        "release_weight_sync",
        autospec=True,
        side_effect=RuntimeError("release failed"),
    ):
      with self.assertRaisesRegex(RuntimeError, "release failed"):
        asyncio.run(self.worker.release_weight_sync())
    self.assertEqual(self.worker.state, datatypes.WorkerState.READY)

    with self.worker._otel.idle_tracker.sync_window():  # pylint: disable=protected-access
      pass
    metrics = otel_testing.collect_metrics(self.reader)
    tokens_by_type = {
        attrs["token_type"]: val
        for val, _, attrs in metrics["tunix.trainer.tokens.processed"]
    }
    # valid = 3 + 4 = 7; padded = 1 + 1 = 2.
    # The failed `fwd_bwd` recorded 0 tokens and 0 step durations.
    self.assertEqual(tokens_by_type, {"valid": 7, "padded": 2})
    step_by_phase = {
        attrs["phase"]: cnt
        for _, cnt, attrs in metrics["tunix.trainer.step.duration"]
    }
    self.assertEqual(step_by_phase, {"fwd_bwd": 2, "fwd_bwd_device": 2})
    ws_by_dir = {
        attrs["direction"]: cnt
        for _, cnt, attrs in metrics["tunix.trainer.weight_sync.duration"]
    }
    self.assertEqual(ws_by_dir, {"send": 1})

  @parameterized.named_parameters(
      ("only_valid_tokens", {"valid_tokens": 3}, ValueError),
      ("only_capacity_tokens", {"capacity_tokens": 4}, ValueError),
      (
          "negative_valid_tokens",
          {"valid_tokens": -1, "capacity_tokens": 4},
          ValueError,
      ),
      (
          "valid_exceeds_capacity",
          {"valid_tokens": 6, "capacity_tokens": 5},
          ValueError,
      ),
      (
          "bool_valid_tokens",
          {"valid_tokens": True, "capacity_tokens": 4},
          TypeError,
      ),
      (
          "float_valid_tokens",
          {"valid_tokens": 3.5, "capacity_tokens": 4},
          TypeError,
      ),
      (
          "str_capacity_tokens",
          {"valid_tokens": 3, "capacity_tokens": "4"},
          TypeError,
      ),
      ("non_mapping_metadata", None, TypeError),
      (
          "bool_num_sequences",
          {"valid_tokens": 3, "capacity_tokens": 4, "num_sequences": True},
          TypeError,
      ),
      (
          "str_num_sequences",
          {"valid_tokens": 3, "capacity_tokens": 4, "num_sequences": "2"},
          TypeError,
      ),
      (
          "zero_num_sequences",
          {"valid_tokens": 3, "capacity_tokens": 4, "num_sequences": 0},
          ValueError,
      ),
      (
          "negative_num_sequences",
          {"valid_tokens": 3, "capacity_tokens": 4, "num_sequences": -1},
          ValueError,
      ),
  )
  def test_extract_payload_tokens_validation_edge_cases(
      self, bad_payload_metadata, expected_exc
  ):
    bad_req = datatypes.TrainRequest(
        request_id="req-bad",
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.array([[1]], dtype=np.int32),
            prompt_mask=np.array([[1.0]], dtype=np.float32),
            completion_ids=np.array([[2]], dtype=np.int32),
            completion_mask=np.array([[1.0]], dtype=np.float32),
            advantages=np.zeros((1, 1), dtype=np.float32),
            metadata=bad_payload_metadata,
        ),
    )
    # 1. On a PENDING worker, fail-early validation runs before `_ensure_ready`
    # so lazy `initialize()` is never triggered.
    factory_calls = []
    pending_worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: (factory_calls.append(1) or self.fake_trainer),
        worker_id="pending_trainer",
        otel_meter_provider=self.meter_provider,
    )
    with self.assertRaises(expected_exc):
      pending_worker.fwd_bwd(request=bad_req)
    self.assertEmpty(factory_calls)
    self.assertEqual(pending_worker.state, datatypes.WorkerState.PENDING)

    # 2. On an already READY worker, fail-early validation leaves
    # `state == READY`, does not invoke `trainer.fwd_bwd`, and records no push
    # metrics; only the always-on idle observables are exported.
    with self.assertRaises(expected_exc):
      self.worker.fwd_bwd(request=bad_req)
    self.assertEmpty(self.fake_trainer.fwd_bwd_calls)
    self.assertEqual(self.worker.state, datatypes.WorkerState.READY)
    collected = otel_testing.collect_metrics(self.reader)
    self.assertCountEqual(
        collected,
        [
            "tunix.trainer.idle_current_sec",
            "tunix.trainer.idle_total_sec",
        ],
    )
    for series in collected.values():
      self.assertEqual(
          [attrs["worker_id"] for _, _, attrs in series], ["trainer_otel_0"]
      )

  def test_token_metadata_boundary_back_compat_and_uninitialized_release(self):
    # 1. Uninitialized worker: `release_weight_sync` is a no-op and must not
    # emit a `direction="release"` sample.
    uninit_worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer,
        worker_id="trainer_otel_0",
        otel_meter_provider=self.meter_provider,
    )
    self.assertIsNone(asyncio.run(uninit_worker.release_weight_sync()))

    # 2. Boundary `valid_tokens == capacity_tokens` records `padded == 0`.
    full_req = datatypes.TrainRequest(
        request_id="req-full",
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.array([[1, 2]], dtype=np.int32),
            prompt_mask=np.array([[1.0, 1.0]], dtype=np.float32),
            completion_ids=np.array([[3, 4]], dtype=np.int32),
            completion_mask=np.array([[1.0, 1.0]], dtype=np.float32),
            advantages=np.zeros((1, 2), dtype=np.float32),
            metadata={"valid_tokens": 4, "capacity_tokens": 4},
        ),
    )
    self.worker.fwd_bwd(request=full_req)

    # 3. Boundary `valid_tokens == 0` and `np.int64` token counts:
    # records `valid += 0 + 3 = 3`, `padded += 4 + 2 = 6`.
    zero_valid_req = dataclasses.replace(
        full_req,
        request_id="req-zero-valid",
        payload=dataclasses.replace(
            full_req.payload,
            metadata={"valid_tokens": 0, "capacity_tokens": 4},
        ),
    )
    np_int_req = dataclasses.replace(
        full_req,
        request_id="req-np-int",
        payload=dataclasses.replace(
            full_req.payload,
            metadata={
                "valid_tokens": np.int64(3),
                "capacity_tokens": np.int64(5),
            },
        ),
    )
    self.worker.fwd_bwd(request=zero_valid_req)
    self.worker.fwd_bwd(request=np_int_req)

    # 4. Back-compat: `RLTrainerPayload` without token metadata keys succeeds
    # without recording extra token samples.
    legacy_rl_req = datatypes.TrainRequest(
        request_id="req-legacy-rl",
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.array([[1, 2]], dtype=np.int32),
            prompt_mask=np.array([[1.0, 1.0]], dtype=np.float32),
            completion_ids=np.array([[3, 4]], dtype=np.int32),
            completion_mask=np.array([[1.0, 1.0]], dtype=np.float32),
            advantages=np.zeros((1, 2), dtype=np.float32),
            metadata={"step": 1},
        ),
    )
    self.worker.fwd_bwd(request=legacy_rl_req)

    # 5. Negligible-overhead no-op mode when `opentelemetry` is not installed
    # (`otel_metrics.otel_api is None`): all RPCs succeed without emitting
    # metrics, while boundary validation still fails fast.
    with mock.patch.object(otel_metrics, "otel_api", None):
      disabled_worker = trainer_worker.TrainerWorker(
          trainer_factory=lambda: self.fake_trainer,
          worker_id="trainer_disabled",
          otel_meter_provider=self.meter_provider,
      )
      disabled_worker.initialize()
      self.addCleanup(disabled_worker.stop)
      self.assertFalse(disabled_worker._otel._meter.enabled)
      disabled_worker.fwd_bwd(request=full_req)
      disabled_worker.update()
      disabled_worker.eval_step(request=legacy_rl_req)
      disabled_worker.per_token_logps(
          items=datatypes.LogprobsRequest(
              prompt_tokens=np.zeros((1, 0), dtype=np.int32),
              completion_tokens=np.array([[3, 4]], dtype=np.int32),
              temperature=1.0,
              pad_id=0,
              eos_id=1,
          )
      )
      disabled_worker.save_checkpoint(metadata={"step": 1}, step=1)
      disabled_worker.restore_checkpoint(step=1)
      disabled_worker.prepare_weight_sync()
      asyncio.run(disabled_worker.release_weight_sync())

    metrics = otel_testing.collect_metrics(self.reader)
    self.assertNotIn("tunix.trainer.weight_sync.duration", metrics)
    tokens_by_type = {
        attrs["token_type"]: val
        for val, _, attrs in metrics["tunix.trainer.tokens.processed"]
    }
    self.assertEqual(tokens_by_type, {"valid": 7, "padded": 6})

  def test_end_to_end_batch_assembler_to_trainer_worker_otel_parity(self):
    # `unbatched_1` has a leading `completion_mask == 0` (multi-turn
    # observation token at index 0), verifying that both assemblers count all 5
    # sequence tokens (`len(prompt_ids)=2 + len(completion_ids)=3`) as valid.
    unbatched_1 = datatypes.RLTrainerPayload(
        prompt_ids=np.array([1, 2], dtype=np.int32),
        prompt_mask=np.ones(2, dtype=np.float32),
        completion_ids=np.array([10, 11, 12], dtype=np.int32),
        completion_mask=np.array([0.0, 1.0, 1.0], dtype=np.float32),
        advantages=np.ones(3, dtype=np.float32),
    )
    unbatched_2 = datatypes.RLTrainerPayload(
        prompt_ids=np.array([3], dtype=np.int32),
        prompt_mask=np.ones(1, dtype=np.float32),
        completion_ids=np.array([20, 21], dtype=np.int32),
        completion_mask=np.ones(2, dtype=np.float32),
        advantages=np.ones(2, dtype=np.float32),
    )
    padded_asm = batch_assembly.PaddedBatchAssembler(
        batch_size=2,
        max_prompt_length=3,
        max_response_length=4,
        pad_id=0,
        num_generations=1,
        mini_batch_size=2,
    )
    packed_asm = batch_assembly.SequencePackedBatchAssembler(
        batch_size=1,
        max_packed_len=12,
        pad_id=0,
        num_generations=1,
        mini_batch_size=2,
    )
    (padded_mb,) = list(padded_asm.feed([unbatched_1, unbatched_2]))
    (packed_mb,) = list(packed_asm.feed([unbatched_1, unbatched_2]))

    for idx, mb in enumerate((padded_mb, packed_mb)):
      self.assertNotIn("mb_ready_time_s", mb.payload.metadata)
      # Mirror `DistributedRLEngine.train_step` wrapping `mb.payload` and
      # copying `mb.payload.metadata` into `TrainRequest.metadata`.
      req = datatypes.TrainRequest(
          request_id=f"req-e2e-{idx}",
          payload=mb.payload,
          metadata=dict(mb.payload.metadata),
      )
      self.worker.fwd_bwd(request=req)

    # Derive expected token counts directly from the raw fed items rather than
    # `mb.padding_stats`:
    # - Per assembler, raw valid tokens = (2 + 3) + (1 + 2) = 8 -> 16 total.
    # - Padded capacity = 2 * (3 + 4) = 14 (6 padded); packed capacity = 1 * 12
    #   = 12 (4 padded) -> 10 padded total.
    raw_valid_per_assembler = (
        unbatched_1.prompt_ids.size
        + unbatched_1.completion_ids.size
        + unbatched_2.prompt_ids.size
        + unbatched_2.completion_ids.size
    )
    expected_valid = 2 * raw_valid_per_assembler
    expected_padded = (2 * (3 + 4) - raw_valid_per_assembler) + (
        1 * 12 - raw_valid_per_assembler
    )
    self.assertEqual((expected_valid, expected_padded), (16, 10))
    metrics = otel_testing.collect_metrics(self.reader)
    tokens_by_type = {
        attrs["token_type"]: val
        for val, _, attrs in metrics["tunix.trainer.tokens.processed"]
    }
    self.assertEqual(
        tokens_by_type,
        {"valid": expected_valid, "padded": expected_padded},
    )

  def test_run_eval_records_per_batch_step_duration_and_native_hook(self):
    sft_payload = datatypes.SFTTrainerPayload(
        token_ids=np.array([[1, 2]], dtype=np.int32),
        token_mask=np.array([[1.0, 1.0]], dtype=np.float32),
    )
    self.worker.run_eval(eval_ds=[sft_payload, sft_payload])
    with mock.patch.object(
        self.fake_trainer, "run_eval", create=True
    ) as native_eval:
      self.worker.run_eval(eval_ds=[sft_payload])
      native_eval.assert_called_once_with([sft_payload])

    metrics = otel_testing.collect_metrics(self.reader)
    step_by_phase = {
        attrs["phase"]: cnt
        for _, cnt, attrs in metrics["tunix.trainer.step.duration"]
    }
    self.assertEqual(step_by_phase, {"eval_step": 2})

  def test_live_idle_observables_across_cold_start_sync_rpcs_and_multi_worker(
      self,
  ):
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)

    clock_a = [0.0]
    clock_b = [100.0]
    trainer_a = FakeTrainer()
    trainer_b = FakeTrainer()
    worker_a = trainer_worker.TrainerWorker(
        trainer_factory=lambda: trainer_a,
        worker_id="trainer_a",
        otel_meter_provider=provider,
        idle_clock=lambda: clock_a[0],
    )
    worker_b = trainer_worker.TrainerWorker(
        trainer_factory=lambda: trainer_b,
        worker_id="trainer_b",
        otel_meter_provider=provider,
        idle_clock=lambda: clock_b[0],
    )
    self.addCleanup(worker_a.stop)
    self.addCleanup(worker_b.stop)

    def _read_idle() -> (
        tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]
    ):
      m = otel_testing.collect_metrics(reader)
      cur = {
          (attrs["worker_id"], attrs["phase"]): val
          for val, _, attrs in m.get("tunix.trainer.idle_current_sec", ())
      }
      tot = {
          (attrs["worker_id"], attrs["phase"]): val
          for val, _, attrs in m.get("tunix.trainer.idle_total_sec", ())
      }
      return cur, tot

    # 1. Cold-start before initialize(): neither PENDING worker emits series.
    clock_a[0] = 5.0
    self.assertEqual(_read_idle(), ({}, {}))

    # 2. Initialize worker_a at t=10.0, sit idle 2.0s, then scrape mid-compile:
    # only phase="warmup" is emitted before the first completed update().
    clock_a[0] = 10.0
    worker_a.initialize()
    clock_a[0] = 12.0
    self.assertEqual(
        _read_idle(),
        ({("trainer_a", "warmup"): 2.0}, {("trainer_a", "warmup"): 2.0}),
    )

    mid_compile_snapshot: list[
        tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]
    ] = []

    def _compile_hook(_):
      clock_a[0] = 25.0
      mid_compile_snapshot.append(_read_idle())
      clock_a[0] = 30.0

    with mock.patch.object(trainer_a, "compile", side_effect=_compile_hook):
      clock_a[0] = 12.0
      worker_a.compile({"dummy": 1})
    self.assertEqual(
        mid_compile_snapshot,
        [({("trainer_a", "warmup"): 0.0}, {("trainer_a", "warmup"): 2.0})],
    )

    # 3. Open warmup wait [30.0 -> 42.0] (covering Step-0 cold start and
    # restart rehydration) ticks live without any fwd_bwd, release_weight_sync
    # (refresh_free_time=False) preserves open idle, and a failed update()
    # keeps phase="warmup".
    clock_a[0] = 42.0
    self.assertEqual(
        _read_idle(),
        ({("trainer_a", "warmup"): 12.0}, {("trainer_a", "warmup"): 14.0}),
    )
    clock_a[0] = 45.0
    asyncio.run(worker_a.release_weight_sync())
    self.assertEqual(
        _read_idle(),
        ({("trainer_a", "warmup"): 15.0}, {("trainer_a", "warmup"): 17.0}),
    )
    with mock.patch.object(
        trainer_a, "update", side_effect=RuntimeError("transient")
    ):
      with self.assertRaisesRegex(RuntimeError, "transient"):
        worker_a.update()
    worker_a._state = datatypes.WorkerState.READY
    self.assertEqual(
        _read_idle(),
        ({("trainer_a", "warmup"): 0.0}, {("trainer_a", "warmup"): 17.0}),
    )

    # 4. Async fwd_bwd blocking on device token reports 0.0 current idle
    # mid-execution without blocking OTel scrapes; once the first update()
    # finishes, warmup stops emitting and steady starts cleanly at 0.0.
    entered = threading.Event()
    release = threading.Event()
    done = threading.Event()
    self.addCleanup(release.set)

    class _BlockingToken:

      def block_until_ready(self):
        entered.set()
        release.wait()
        clock_a[0] = 60.0
        done.set()
        return self

    sft_req = datatypes.TrainRequest(
        request_id="req-live",
        payload=datatypes.SFTTrainerPayload(
            token_ids=np.array([[1, 2]], dtype=np.int32),
            token_mask=np.array([[1.0, 1.0]], dtype=np.float32),
        ),
    )
    clock_a[0] = 50.0
    with mock.patch.object(trainer_a, "fwd_bwd", return_value=_BlockingToken()):
      worker_a.fwd_bwd(request=sft_req)
    self.assertTrue(entered.wait(timeout=5.0))
    self.assertEqual(
        _read_idle(),
        ({("trainer_a", "warmup"): 0.0}, {("trainer_a", "warmup"): 22.0}),
    )
    release.set()
    self.assertTrue(done.wait(timeout=5.0))
    _, upd_metrics = worker_a.update()
    self.assertEqual(upd_metrics.microbatch_data_waits, (5.0,))
    self.assertEqual(
        _read_idle(),
        ({("trainer_a", "steady"): 0.0}, {("trainer_a", "steady"): 0.0}),
    )

    # 5. Multi-worker sharing one MeterProvider (worker_a in steady, worker_b
    # in warmup after restore_checkpoint) + clean unregister on stop().
    clock_b[0] = 100.0
    worker_b.initialize()
    worker_b.restore_checkpoint(step=42)
    clock_a[0] = 63.0
    clock_b[0] = 104.0
    self.assertEqual(
        _read_idle(),
        (
            {("trainer_a", "steady"): 3.0, ("trainer_b", "warmup"): 4.0},
            {("trainer_a", "steady"): 3.0, ("trainer_b", "warmup"): 4.0},
        ),
    )
    worker_b.stop()
    clock_a[0] = 65.0
    self.assertEqual(
        _read_idle(),
        ({("trainer_a", "steady"): 5.0}, {("trainer_a", "steady"): 5.0}),
    )

  def test_restore_checkpoint_reenters_warmup_before_load_and_keeps_monotonic(
      self,
  ):
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(provider.shutdown)

    clock = [10.0]
    fake_trainer = FakeTrainer()
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: fake_trainer,
        worker_id="trainer_restart",
        otel_meter_provider=provider,
        idle_clock=lambda: clock[0],
    )
    self.addCleanup(worker.stop)

    def _read_idle() -> (
        tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]
    ):
      m = otel_testing.collect_metrics(reader)
      cur = {
          (attrs["worker_id"], attrs["phase"]): val
          for val, _, attrs in m.get("tunix.trainer.idle_current_sec", ())
      }
      tot = {
          (attrs["worker_id"], attrs["phase"]): val
          for val, _, attrs in m.get("tunix.trainer.idle_total_sec", ())
      }
      return cur, tot

    # Cold start in warmup, idle 4.0s, then complete first update -> steady.
    worker.initialize()
    clock[0] = 14.0
    self.assertEqual(
        _read_idle(),
        (
            {("trainer_restart", "warmup"): 4.0},
            {("trainer_restart", "warmup"): 4.0},
        ),
    )
    worker.update()
    clock[0] = 20.0
    self.assertEqual(
        _read_idle(),
        (
            {("trainer_restart", "steady"): 6.0},
            {("trainer_restart", "steady"): 6.0},
        ),
    )

    # Orchestrator restart calls restore_checkpoint() on the live steady worker:
    # phase switches to warmup BEFORE checkpoint load so load counts under
    # warmup, current_sec resets to 0.0, and warmup total resumes from 4.0.
    mid_restore_snapshots: list[
        tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]
    ] = []

    def _slow_restore(step=None):
      clock[0] = 25.0
      mid_restore_snapshots.append(_read_idle())
      clock[0] = 30.0
      return {"step": step}

    with mock.patch.object(
        fake_trainer, "restore_checkpoint", side_effect=_slow_restore
    ):
      worker.restore_checkpoint(step=7)
    self.assertEqual(
        mid_restore_snapshots,
        [(
            {("trainer_restart", "warmup"): 0.0},
            {("trainer_restart", "warmup"): 4.0},
        )],
    )

    clock[0] = 35.0
    self.assertEqual(
        _read_idle(),
        (
            {("trainer_restart", "warmup"): 5.0},
            {("trainer_restart", "warmup"): 9.0},
        ),
    )

    # Post-restart update() returns to steady, resetting current_sec to 0.0 and
    # continuing steady total monotonically from 6.0.
    worker.update()
    clock[0] = 38.0
    self.assertEqual(
        _read_idle(),
        (
            {("trainer_restart", "steady"): 3.0},
            {("trainer_restart", "steady"): 9.0},
        ),
    )

    # Failed restore_checkpoint() still transitions to warmup (documented
    # tradeoff) and releases busy state cleanly.
    with mock.patch.object(
        fake_trainer,
        "restore_checkpoint",
        side_effect=RuntimeError("corrupt ckpt"),
    ):
      with self.assertRaisesRegex(RuntimeError, "corrupt ckpt"):
        worker.restore_checkpoint(step=8)
    clock[0] = 40.0
    self.assertEqual(
        _read_idle(),
        (
            {("trainer_restart", "warmup"): 2.0},
            {("trainer_restart", "warmup"): 11.0},
        ),
    )

  def test_restore_checkpoint_records_step_duration_and_skips_on_error(self):
    with mock.patch.object(
        otel_metrics,
        "perf_counter_s",
        side_effect=[10.0, 10.65, 11.0],
    ):
      self.assertEqual(self.worker.restore_checkpoint(step=12), {})
      with mock.patch.object(
          self.fake_trainer,
          "restore_checkpoint",
          autospec=True,
          side_effect=RuntimeError("corrupt ckpt"),
      ):
        with self.assertRaisesRegex(RuntimeError, "corrupt ckpt"):
          self.worker.restore_checkpoint(step=13)

    metrics = otel_testing.collect_metrics(self.reader)
    step_by_phase = {
        attrs["phase"]: (val, cnt, attrs)
        for val, cnt, attrs in metrics["tunix.trainer.step.duration"]
    }
    self.assertCountEqual(step_by_phase.keys(), ["checkpoint_restore"])
    self.assertAlmostEqual(
        step_by_phase["checkpoint_restore"][0], 0.65, places=5
    )
    self.assertEqual(step_by_phase["checkpoint_restore"][1], 1)
    self.assertEqual(
        step_by_phase["checkpoint_restore"][2]["worker_id"], "trainer_otel_0"
    )


@flax.struct.dataclass
class _StructuralMetricsBuffer:
  id: Any
  weighted_metrics: dict[str, sft_utils.WeightedMetric] = flax.struct.field(
      default_factory=dict
  )
  scalar_metrics: dict[str, np.ndarray] = flax.struct.field(
      default_factory=dict
  )
  aggregation_fns: dict[str, Any] = flax.struct.field(
      default_factory=dict, pytree_node=False
  )
  mode: str | enum.Enum = flax.struct.field(default="train", pytree_node=False)


class TrainerWorkerDataWaitTelemetryTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._now = 0.0
    self.fake_trainer = FakeTrainer()
    self.worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: self.fake_trainer,
        worker_id="trainer_wait",
        idle_clock=lambda: self._now,
    )
    self.addCleanup(self.worker.stop)
    self._now = 1.0
    self.worker.initialize()

  def _train_req(
      self, request_id: str = "req-mb", metadata: dict[str, Any] | None = None
  ) -> datatypes.TrainRequest:
    return datatypes.TrainRequest(
        request_id=request_id,
        metadata=metadata or {},
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.array([[1, 2]], dtype=np.int32),
            prompt_mask=np.ones((1, 2), dtype=np.float32),
            completion_ids=np.array([[3, 4]], dtype=np.int32),
            completion_mask=np.ones((1, 2), dtype=np.float32),
            advantages=np.array([1.0], dtype=np.float32),
        ),
    )

  def test_checkpoint_weight_staging_and_logps_excluded_from_wait(self):
    self._now = 1.2
    self.worker.fwd_bwd(self._train_req("req-0"))
    self._now = 1.5
    self.worker.update()

    # save_checkpoint occupies the trainer until 3.0.
    self._now = 3.0
    self.worker.save_checkpoint(metadata={"step": 1})
    self._now = 3.75
    self.worker.fwd_bwd(self._train_req("req-after-ckpt"))
    self._now = 4.0
    _, ckpt_metrics = self.worker.update()
    self.assertEqual(ckpt_metrics.microbatch_data_waits, (0.75,))

    # Weight staging occupies the trainer until 5.0; release does not.
    self._now = 5.0
    self.worker.prepare_weight_sync()
    self._now = 5.5
    asyncio.run(self.worker.release_weight_sync())
    self._now = 6.25
    self.worker.fwd_bwd(self._train_req("req-after-sync"))
    self._now = 6.50
    _, sync_metrics = self.worker.update()
    self.assertEqual(sync_metrics.microbatch_data_waits, (1.25,))

    # Standalone per_token_logps occupies the trainer until 7.0.
    self.fake_trainer.with_fwd_only_fn(
        lambda model, payload: jnp.zeros((1, 2), dtype=jnp.float32)
    )
    self._now = 7.0
    self.worker.per_token_logps(
        datatypes.LogprobsRequest(
            request_id="logps-1",
            prompt_tokens=np.array([[1, 2]], dtype=np.int32),
            completion_tokens=np.array([[3, 4]], dtype=np.int32),
            temperature=1.0,
            pad_id=0,
            eos_id=1,
        )
    )
    self._now = 7.4
    self.worker.fwd_bwd(self._train_req("req-after-logps"))
    self._now = 7.6
    _, logps_metrics = self.worker.update()
    self.assertLen(logps_metrics.microbatch_data_waits, 1)
    self.assertAlmostEqual(logps_metrics.microbatch_data_waits[0], 0.4)

  def test_fwd_bwd_returning_none_does_not_crash_and_emits_no_waits(self):
    self.fake_trainer.fwd_bwd = lambda payload: None
    self._now = 1.5
    self.worker.fwd_bwd(self._train_req("req-none"))
    self._now = 2.0
    _, metrics = self.worker.update()
    self.assertEqual(metrics.microbatch_data_waits, ())

  def test_idempotent_initialize_and_standalone_get_metrics_preserve_waits(
      self,
  ):
    self._now = 1.5
    self.worker.fwd_bwd(self._train_req("req-idem"))

    # Calling initialize() when already READY or standalone get_metrics() must
    # neither clear nor flush the in-progress step's wait metrics.
    self._now = 1.6
    self.worker.initialize()
    standalone_buf = self.worker.get_metrics()
    self.assertEqual(standalone_buf.microbatch_data_waits, ())

    self._now = 2.0
    _, update_buf = self.worker.update()
    self.assertLen(update_buf.microbatch_data_waits, 1)
    self.assertAlmostEqual(update_buf.microbatch_data_waits[0], 0.5)

  def test_structural_metrics_buffer_wraps_to_wire_safe_metrics_buffer(self):
    class _EngineMode(str, enum.Enum):
      TRAIN = "train"

    self.fake_trainer.get_metrics = lambda: _StructuralMetricsBuffer(
        id=7,
        weighted_metrics={
            "loss": sft_utils.WeightedMetric(
                unreduced_sum=np.asarray(3.0, dtype=np.float32),
                denominator=np.asarray(2.0, dtype=np.float32),
            )
        },
        scalar_metrics={"grad_norm": np.asarray(1.25, dtype=np.float32)},
        mode=_EngineMode.TRAIN,
    )
    self._now = 1.3
    self.worker.fwd_bwd(self._train_req("req-dev"))
    self._now = 1.4
    with mock.patch.object(jax, "device_get", autospec=True) as mock_device_get:
      step, metrics = self.worker.update()
      self.fake_trainer.get_metrics = lambda: _StructuralMetricsBuffer(
          id=8,
          scalar_metrics={"eval_loss": np.asarray(0.5, dtype=np.float32)},
          mode="eval",
      )
      eval_metrics = self.worker.get_metrics()
    mock_device_get.assert_not_called()

    self.assertEqual(step, 11)
    self.assertIsInstance(metrics, datatypes.MetricsBuffer)
    self.assertIs(type(metrics.mode), str)
    self.assertEqual(metrics.mode, "train")
    self.assertIs(type(eval_metrics.mode), str)
    self.assertEqual(eval_metrics.mode, "eval")
    rpc_utils.validate_wire_safe(metrics)
    rpc_utils.validate_wire_safe(eval_metrics)
    roundtripped = pickle.loads(pickle.dumps(metrics))
    self.assertIs(type(roundtripped.mode), str)
    self.assertEqual(roundtripped.mode, "train")
    self.assertIsInstance(
        metrics.weighted_metrics["loss"].unreduced_sum, np.ndarray
    )
    self.assertAlmostEqual(float(metrics.scalar_metrics["grad_norm"]), 1.25)
    self.assertLen(metrics.microbatch_data_waits, 1)
    self.assertAlmostEqual(metrics.microbatch_data_waits[0], 0.3)

  @parameterized.named_parameters(
      ("update", "update"),
      ("eval_step", "eval_step"),
      ("run_eval", "run_eval"),
      ("run_eval_native", "run_eval_native"),
      ("compile", "compile"),
      ("restore_checkpoint", "restore_checkpoint"),
      ("failed_update", "failed_update"),
  )
  def test_occupying_rpcs_advance_device_idle_anchor(self, rpc_case: str):
    req = self._train_req("req-occupy")
    self._now = 5.0
    if rpc_case == "update":
      self.worker.update()
    elif rpc_case == "eval_step":
      self.worker.eval_step(req)
    elif rpc_case == "run_eval":
      self.worker.run_eval(eval_ds=[req.payload])
    elif rpc_case == "run_eval_native":
      with mock.patch.object(
          self.fake_trainer, "run_eval", create=True
      ) as native_eval:
        self.worker.run_eval(eval_ds=[req.payload])
        native_eval.assert_called_once_with([req.payload])
    elif rpc_case == "compile":
      self.worker.compile({"dummy": 1})
    elif rpc_case == "restore_checkpoint":
      self.worker.restore_checkpoint(step=1)
    elif rpc_case == "failed_update":
      with mock.patch.object(
          self.fake_trainer,
          "update",
          autospec=True,
          side_effect=RuntimeError("update failed"),
      ):
        with self.assertRaisesRegex(RuntimeError, "update failed"):
          self.worker.update()
      self.worker._state = datatypes.WorkerState.READY

    self._now = 5.35
    self.worker.fwd_bwd(self._train_req("req-after-occupy"))
    self._now = 5.50
    _, metrics = self.worker.update()
    self.assertLen(metrics.microbatch_data_waits, 1)
    self.assertAlmostEqual(metrics.microbatch_data_waits[0], 0.35)

  def test_trainer_rpcs_emit_batch_and_worker_otel_events(self):
    exporter = sdk_logs_export.InMemoryLogRecordExporter()
    provider = sdk_logs.LoggerProvider()
    provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(exporter)
    )
    self.addCleanup(provider.shutdown)
    metric_reader = sdk_metrics_export.InMemoryMetricReader()
    meter_provider = sdk_metrics.MeterProvider(metric_readers=[metric_reader])
    self.addCleanup(meter_provider.shutdown)
    worker = trainer_worker.TrainerWorker(
        trainer_factory=self.worker._trainer_factory,
        worker_id="trainer_otel_ev_0",
        otel_meter_provider=meter_provider,
        otel_logger_provider=provider,
    )
    worker.initialize()
    self.addCleanup(worker.stop)
    batch_ctx = lineage.LineageContext(
        tracking_id="batch_0",
        parent_tracking_ids=["traj_p0_0", "traj_p0_1"],
    )
    req = datatypes.TrainRequest(
        request_id="req-lin",
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.array([[1, 2]], dtype=np.int32),
            prompt_mask=np.array([[1.0, 1.0]], dtype=np.float32),
            completion_ids=np.array([[3, 4]], dtype=np.int32),
            completion_mask=np.array([[1.0, 1.0]], dtype=np.float32),
            advantages=np.zeros((1, 2), dtype=np.float32),
            metadata={"lineage": batch_ctx},
        ),
        metadata={"lineage": batch_ctx},
    )
    worker.per_token_logps(
        items=datatypes.LogprobsRequest(
            request_id="actor-lin",
            prompt_tokens=np.zeros((1, 0), dtype=np.int32),
            completion_tokens=np.array([[3, 4]], dtype=np.int32),
            temperature=1.0,
            pad_id=0,
            eos_id=1,
            model_role="actor",
            metadata={"lineage": batch_ctx},
        )
    )
    worker.fwd_bwd(request=req)
    worker.update()
    worker.save_checkpoint(metadata={"step": 1})

    self.assertEmpty(batch_ctx.events)
    records = [r.log_record for r in exporter.get_finished_logs()]
    # Single-track emission: all trainer records emit on `trainer:<worker_id>`
    # and link to `batch_0` via `tunix.batch_id` (no duplicate `batch_0` logs).
    self.assertEmpty(
        [r for r in records if r.attributes["tunix.tracking_id"] == "batch_0"]
    )
    worker_recs = [
        r
        for r in records
        if r.attributes["tunix.tracking_id"] == "trainer:trainer_otel_ev_0"
        and r.attributes["tunix.parent_tracking_ids"] == ("trainer_workers",)
        and r.attributes["tunix.component"] == "worker.trainer"
    ]
    self.assertLen(worker_recs, len(records))
    self.assertEqual(
        [r.attributes["tunix.operation"] for r in worker_recs],
        [
            "per_token_logps_start",
            "per_token_logps_done",
            "fwd_bwd_start",
            "fwd_bwd_done",
            "optimizer_step_start",
            "optimizer_step_done",
            "checkpoint_save_start",
            "checkpoint_save_done",
        ],
    )
    done_by_op = {
        r.attributes["tunix.operation"]: r.attributes
        for r in worker_recs
        if r.attributes["tunix.operation"].endswith("_done")
    }
    self.assertContainsSubset(
        {
            "tunix.worker_id": "trainer_otel_ev_0",
            "tunix.batch_id": "batch_0",
            "tunix.request_id": "actor-lin",
            "tunix.model_role": "actor",
            "tunix.batch_size": 1,
            "tunix.ok": True,
        }.items(),
        done_by_op["per_token_logps_done"].items(),
    )
    self.assertContainsSubset(
        {
            "tunix.worker_id": "trainer_otel_ev_0",
            "tunix.batch_id": "batch_0",
            "tunix.request_id": "req-lin",
            "tunix.device_tracked": True,
            "tunix.ok": True,
        }.items(),
        done_by_op["fwd_bwd_done"].items(),
    )
    step_counts = {
        attrs["phase"]: cnt
        for _, cnt, attrs in otel_testing.collect_metrics(metric_reader)[
            "tunix.trainer.step.duration"
        ]
    }
    self.assertEqual(step_counts["fwd_bwd_device"], 1)
    self.assertContainsSubset(
        {
            "tunix.worker_id": "trainer_otel_ev_0",
            "tunix.train_step": 11,
            "tunix.ok": True,
        }.items(),
        done_by_op["optimizer_step_done"].items(),
    )
    self.assertContainsSubset(
        {
            "tunix.worker_id": "trainer_otel_ev_0",
            "tunix.step": 1,
            "tunix.ok": True,
        }.items(),
        done_by_op["checkpoint_save_done"].items(),
    )

    exporter.clear()
    worker.save_checkpoint(metadata={"step": 1}, step=5)
    worker.save_checkpoint(metadata={"step": 1}, step=0)
    worker.save_checkpoint(metadata={"step": np.int64(7)})
    for ignored_step in (True, np.bool_(True), 1.5, "bad"):
      worker.save_checkpoint(metadata={"step": ignored_step})
    ckpt_steps = [
        r.log_record.attributes.get("tunix.step")
        for r in exporter.get_finished_logs()
        if r.log_record.attributes["tunix.operation"] == "checkpoint_save_done"
    ]
    self.assertEqual(ckpt_steps, [5, 0, 7, None, None, None, None])

    exporter.clear()
    with mock.patch.object(
        self.fake_trainer,
        "fwd_bwd",
        autospec=True,
        side_effect=RuntimeError("fwd boom"),
    ):
      with self.assertRaisesRegex(RuntimeError, "fwd boom"):
        worker.fwd_bwd(request=self._train_req("req-fail"))
    failed_fwd = [
        r.log_record.attributes
        for r in exporter.get_finished_logs()
        if r.log_record.attributes["tunix.tracking_id"]
        == "trainer:trainer_otel_ev_0"
        and r.log_record.attributes["tunix.operation"] == "fwd_bwd_done"
    ]
    self.assertLen(failed_fwd, 1)
    self.assertContainsSubset(
        {
            "tunix.request_id": "req-fail",
            "tunix.device_tracked": False,
            "tunix.ok": False,
        }.items(),
        failed_fwd[0].items(),
    )

  def test_fwd_bwd_rejects_malformed_lineage_before_trainer_mutation(self):
    exporter = sdk_logs_export.InMemoryLogRecordExporter()
    provider = sdk_logs.LoggerProvider()
    provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(exporter)
    )
    self.addCleanup(provider.shutdown)
    fake = FakeTrainer()
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: fake,
        worker_id="trainer_bad_lineage",
        otel_logger_provider=provider,
    )
    worker.initialize()
    self.addCleanup(worker.stop)

    req = datatypes.TrainRequest(
        request_id="req-bad",
        payload=datatypes.RLTrainerPayload(
            prompt_ids=np.array([[1, 2]], dtype=np.int32),
            prompt_mask=np.array([[1.0, 1.0]], dtype=np.float32),
            completion_ids=np.array([[3, 4]], dtype=np.int32),
            completion_mask=np.array([[1.0, 1.0]], dtype=np.float32),
            advantages=np.zeros((1, 2), dtype=np.float32),
        ),
        metadata={"lineage": "malformed-not-lineage-context"},
    )
    with self.assertRaises(TypeError):
      worker.fwd_bwd(request=req)
    self.assertEqual(worker.state, datatypes.WorkerState.READY)
    self.assertEmpty(fake.fwd_bwd_calls)

  def test_per_token_logps_rejects_malformed_lineage_without_poisoning_worker(
      self,
  ):
    exporter = sdk_logs_export.InMemoryLogRecordExporter()
    provider = sdk_logs.LoggerProvider()
    provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(exporter)
    )
    self.addCleanup(provider.shutdown)
    fake = FakeTrainer()
    fake.with_fwd_only_fn(
        lambda model, payload: jnp.zeros_like(
            payload.completion_ids, dtype=jnp.float32
        )
    )
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: fake,
        worker_id="trainer_logps_bad_lineage",
        otel_logger_provider=provider,
    )
    worker.initialize()
    self.addCleanup(worker.stop)

    req = datatypes.LogprobsRequest(
        request_id="req-logps-bad",
        prompt_tokens=np.zeros((1, 0), dtype=np.int32),
        completion_tokens=np.array([[3, 4]], dtype=np.int32),
        temperature=1.0,
        pad_id=0,
        eos_id=1,
        model_role="actor",
        metadata={"lineage": "malformed-not-lineage-context"},
    )
    with self.assertRaises(TypeError):
      worker.per_token_logps(items=req)
    self.assertEqual(worker.state, datatypes.WorkerState.READY)
    self.assertEmpty(fake.fwd_only_calls)

  def test_stop_abort_does_not_wait_for_wedged_event_observer(self):
    entered = threading.Event()
    release = threading.Event()
    wait_threads: list[str] = []
    provider = sdk_logs.LoggerProvider()
    provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(
            sdk_logs_export.InMemoryLogRecordExporter()
        )
    )
    self.addCleanup(provider.shutdown)

    class _WedgedToken:

      def block_until_ready(self) -> None:
        wait_threads.append(threading.current_thread().name)
        entered.set()
        release.wait(timeout=10.0)

    fake = FakeTrainer()
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: fake,
        worker_id="trainer_abort_stop",
        otel_logger_provider=provider,
    )
    worker.initialize()
    self.addCleanup(worker.stop)
    self.addCleanup(worker._otel.close, wait=True)  # pylint: disable=protected-access
    self.assertTrue(worker._events.enabled)  # pylint: disable=protected-access
    stop_thread = threading.Thread(
        target=lambda: worker.stop(abort=True), daemon=True
    )
    self.addCleanup(lambda: stop_thread.is_alive() and stop_thread.join(5.0))
    self.addCleanup(release.set)
    with mock.patch.object(
        fake, "fwd_bwd", autospec=True, return_value=_WedgedToken()
    ):
      worker.fwd_bwd(request=self._train_req("req-wedged"))
    self.assertTrue(entered.wait(timeout=5.0))
    observer = worker._otel._idle_tracker._thread  # pylint: disable=protected-access
    self.assertIsNotNone(observer)
    self.assertTrue(observer.is_alive())
    self.assertEqual(wait_threads, ["device_idle_tracker"])
    stop_thread.start()
    stop_thread.join(timeout=2.0)
    self.assertFalse(stop_thread.is_alive())

  def test_restore_checkpoint_emits_otel_events_and_error_path(self):
    exporter = sdk_logs_export.InMemoryLogRecordExporter()
    provider = sdk_logs.LoggerProvider()
    provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(exporter)
    )
    self.addCleanup(provider.shutdown)
    fake = FakeTrainer()
    worker = trainer_worker.TrainerWorker(
        trainer_factory=lambda: fake,
        worker_id="trainer_ckpt_restore",
        otel_logger_provider=provider,
    )
    worker.initialize()
    self.addCleanup(worker.stop)

    # 1. `step=None` restores latest checkpoint and records resolved step on
    # `_done` while omitting `step` from `_start`.
    with mock.patch.object(
        fake,
        "restore_checkpoint",
        autospec=True,
        return_value={"step": 42, "custom": "ok"},
    ):
      self.assertEqual(
          worker.restore_checkpoint(), {"step": 42, "custom": "ok"}
      )
    recs = [r.log_record for r in exporter.get_finished_logs()]
    self.assertEqual(
        [r.attributes["tunix.operation"] for r in recs],
        ["checkpoint_restore_start", "checkpoint_restore_done"],
    )
    for r in recs:
      self.assertEqual(
          r.attributes["tunix.tracking_id"], "trainer:trainer_ckpt_restore"
      )
      self.assertEqual(
          r.attributes["tunix.parent_tracking_ids"], ("trainer_workers",)
      )
      self.assertEqual(r.attributes["tunix.component"], "worker.trainer")
    self.assertNotIn("tunix.step", recs[0].attributes)
    self.assertContainsSubset(
        {
            "tunix.worker_id": "trainer_ckpt_restore",
            "tunix.step": 42,
            "tunix.ok": True,
        }.items(),
        recs[1].attributes.items(),
    )
    self.assertGreaterEqual(recs[1].attributes["tunix.duration_s"], 0.0)

    # 2. Explicit `step=5` with empty return preserves `step=5` on both events.
    exporter.clear()
    self.assertEqual(worker.restore_checkpoint(step=5), {})
    recs = [r.log_record.attributes for r in exporter.get_finished_logs()]
    self.assertEqual(recs[0]["tunix.step"], 5)
    self.assertEqual(recs[1]["tunix.step"], 5)
    self.assertTrue(recs[1]["tunix.ok"])

    # 3. Explicit `step=9` with actual restored `np.int64(7)` records requested
    # step on `_start` and actual restored step on `_done`.
    exporter.clear()
    with mock.patch.object(
        fake,
        "restore_checkpoint",
        autospec=True,
        return_value={"step": np.int64(7)},
    ):
      worker.restore_checkpoint(step=9)
    recs = [r.log_record.attributes for r in exporter.get_finished_logs()]
    self.assertEqual(recs[0]["tunix.step"], 9)
    self.assertEqual(recs[1]["tunix.step"], 7)

    # 3b. Falsy `step=0` is preserved both on explicit request and fresh-start
    # `{"step": 0}` return.
    exporter.clear()
    self.assertEqual(worker.restore_checkpoint(step=0), {})
    recs = [r.log_record.attributes for r in exporter.get_finished_logs()]
    self.assertEqual(recs[0]["tunix.step"], 0)
    self.assertEqual(recs[1]["tunix.step"], 0)

    exporter.clear()
    with mock.patch.object(
        fake,
        "restore_checkpoint",
        autospec=True,
        return_value={"step": 0},
    ):
      self.assertEqual(worker.restore_checkpoint(), {"step": 0})
    recs = [r.log_record.attributes for r in exporter.get_finished_logs()]
    self.assertNotIn("tunix.step", recs[0])
    self.assertEqual(recs[1]["tunix.step"], 0)

    # 4. Non-integer / bool step values and non-mapping returns are ignored.
    exporter.clear()
    for bad_return in (
        {"step": True},
        {"step": np.bool_(True)},
        {"step": 1.5},
        {"step": "bad"},
        None,
    ):
      with mock.patch.object(
          fake,
          "restore_checkpoint",
          autospec=True,
          return_value=bad_return,
      ):
        worker.restore_checkpoint()
    done_steps = [
        r.log_record.attributes.get("tunix.step")
        for r in exporter.get_finished_logs()
        if r.log_record.attributes["tunix.operation"]
        == "checkpoint_restore_done"
    ]
    self.assertEqual(done_steps, [None, None, None, None, None])

    # 5. Error path emits `_start` + `_done` with `ok=False`.
    exporter.clear()
    with mock.patch.object(
        fake,
        "restore_checkpoint",
        autospec=True,
        side_effect=RuntimeError("restore boom"),
    ):
      with self.assertRaisesRegex(RuntimeError, "restore boom"):
        worker.restore_checkpoint(step=11)
    recs = [r.log_record.attributes for r in exporter.get_finished_logs()]
    self.assertEqual(
        [r["tunix.operation"] for r in recs],
        ["checkpoint_restore_start", "checkpoint_restore_done"],
    )
    self.assertEqual(recs[0]["tunix.step"], 11)
    self.assertContainsSubset(
        {
            "tunix.worker_id": "trainer_ckpt_restore",
            "tunix.step": 11,
            "tunix.ok": False,
        }.items(),
        recs[1].items(),
    )


if __name__ == "__main__":
  absltest.main()
