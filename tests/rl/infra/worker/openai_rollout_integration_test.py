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

"""Live-HTTP end-to-end integration tests for RolloutWorker OpenAI serving."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
import os
import subprocess
import sys
from typing import Any, cast
import unittest

if os.environ.get("_OPENAI_ROLLOUT_LAZY_SUBPROCESS") == "1":
  # pylint: disable=g-import-not-at-top
  from tunix.rl.common import registry as _probe_registry
  from tunix.rl.infra.worker import rollout_worker as _probe_worker
  from tunix.rl.rollout import openai_wire as _probe_wire
  # pylint: enable=g-import-not-at-top

  @_probe_registry.ENV_REGISTRY.register("_lazy_probe_env")
  class _LazyProbeEnv:
    pass

  @_probe_registry.AGENT_REGISTRY.register("_lazy_probe_agent")
  class _LazyProbeAgent:
    pass

  for _cfg in (
      _probe_worker.RolloutConfig(),
      _probe_worker.RolloutConfig(
          openai_server_config=_probe_wire.OpenAIServerConfig(
              mode=_probe_wire.OpenAIServerMode.DISABLED
          )
      ),
  ):
    _w = _probe_worker.RolloutWorker(
        worker_id="lazy-probe",
        sampler=cast(Any, object()),
        tokenizer=object(),
        chat_parser=object(),
        env_name="_lazy_probe_env",
        agent_name="_lazy_probe_agent",
        config=_cfg,
    )
    assert _w.openai_server is None
    assert _w.openai_base_url is None
  _forbidden = (
      "aiohttp",
      "tunix.rl.rollout.openai_server",
      "tunix.rl.rollout.openai_renderer",
      "tunix.rl.rollout.openai_session_driver",
  )
  _leaked = [
      mod
      for mod in sys.modules
      if any(
          mod == prefix or mod.startswith(f"{prefix}.") for prefix in _forbidden
      )
  ]
  if _leaked:
    raise AssertionError(f"Unexpected eager OpenAI/HTTP imports: {_leaked}")
  sys.exit(0)

# pylint: disable=g-import-not-at-top
from absl.testing import absltest
import aiohttp
import numpy as np
from tunix.generate import tokenizer_adapter
from tunix.rl.common import datatypes
from tunix.rl.infra.worker import rollout_worker
from tunix.rl.rollout import openai_types
from tunix.rl.rollout import openai_wire
from tunix.rl.rollout import sampler as sampler_lib
from tunix.rl.rollout import session_runner
from tunix.tests.rl import openai_chat_testing
from tunix.tests.rl import test_utils

# pylint: enable=g-import-not-at-top


class _AdaptableFakeTokenizer(openai_chat_testing.FakeJinjaTokenizer):
  """FakeJinjaTokenizer implementing TokenizerAdapter's minimal id hooks."""

  def __init__(
      self,
      inner: openai_chat_testing.FakeJinjaTokenizer,
      *,
      name_or_path: str = "",
  ) -> None:
    super().__init__(
        inner.chat_template,
        special_tokens=inner._special_tokens,  # pylint: disable=protected-access
        eos_token_id=inner.eos_token_id,
        bos_token=inner._bos_token,  # pylint: disable=protected-access
    )
    self.name_or_path = name_or_path

  def bos_id(self) -> int:
    return 0

  def eos_id(self) -> int:
    eos = self.eos_token_id
    return int(eos) if isinstance(eos, int) else 0

  def pad_id(self) -> int:
    return 0


class _LiveHttpSampler(test_utils.MockBaseSamplerImpl):
  """Deterministic async `Sampler` for live-HTTP worker integration tests."""

  def __init__(
      self,
      tokenizer: openai_chat_testing.FakeJinjaTokenizer,
      *,
      reply_fn: Callable[[sampler_lib.SamplingRequest, int], list[int]],
      routed_experts_shape: tuple[int, int] | None = None,
      on_sample_start: (
          Callable[[sampler_lib.SamplingRequest, int], Any] | None
      ) = None,
  ) -> None:
    super().__init__(default_delay=0.0)
    self._tokenizer = tokenizer
    self._reply_fn = reply_fn
    self._routed_shape = routed_experts_shape
    self._on_sample_start = on_sample_start
    self.requests: list[sampler_lib.SamplingRequest] = []
    self.released_routes: list[str] = []

  @property
  def supports_stop_strings(self) -> bool:
    return True

  @property
  def supports_sampling_overrides(self) -> bool:
    return True

  @property
  def routed_experts_excludes_last_token(self) -> bool:
    return True

  def routed_experts_shape(self) -> tuple[int, int] | None:
    return self._routed_shape

  def release_route(self, route_key: str) -> None:
    self.released_routes.append(route_key)

  async def sample(
      self,
      sampling_requests: (
          sampler_lib.SamplingRequest | Sequence[sampler_lib.SamplingRequest]
      ),
  ) -> sampler_lib.SamplingResponse | list[sampler_lib.SamplingResponse]:
    if isinstance(sampling_requests, sampler_lib.SamplingRequest):
      return await self._sample_one(sampling_requests)
    return [await self._sample_one(req) for req in sampling_requests]

  async def _sample_one(
      self, req: sampler_lib.SamplingRequest
  ) -> sampler_lib.SamplingResponse:
    call_idx = len(self.requests)
    self.requests.append(req)
    if self._on_sample_start is not None:
      hook_result = self._on_sample_start(req, call_idx)
      if asyncio.iscoroutine(hook_result):
        await hook_result
    prompt_ids = np.asarray(req.prompt, dtype=np.int32)
    gen_ids = np.asarray(self._reply_fn(req, call_idx), dtype=np.int32)
    if req.max_tokens is not None and gen_ids.size > req.max_tokens:
      gen_ids = gen_ids[: req.max_tokens]
    logprobs = np.full(gen_ids.shape, -0.25, dtype=np.float32)
    routed: np.ndarray | None = None
    if self._routed_shape is not None:
      layers, top_k = self._routed_shape
      prefill_delta = int(prompt_ids.size) - int(
          req.routed_experts_prompt_start
      )
      n_rows = prefill_delta + max(0, int(gen_ids.size) - 1)
      routed = np.zeros((n_rows, layers, top_k), dtype=np.int32)
    return sampler_lib.SamplingResponse(
        text=self._tokenizer.decode(gen_ids.tolist()),
        prompt_token_ids=prompt_ids,
        token_ids=gen_ids,
        logprobs=logprobs,
        routed_experts=routed,
        finish_reason="stop",
    )


class _TwoTurnStagedRunner:
  """Live HTTP runner exercising two turns + `end_generation()` before grade."""

  def __init__(
      self,
      *,
      ep1_grading_entered: asyncio.Event,
      ep2_started_sampling: asyncio.Event,
      worker_ref: list[rollout_worker.RolloutWorker],
      observed_reserved_in_grading: list[int],
      observed_phases_in_grading: list[dict[Any, int]],
  ) -> None:
    self._ep1_grading_entered = ep1_grading_entered
    self._ep2_started_sampling = ep2_started_sampling
    self._worker_ref = worker_ref
    self._observed_reserved = observed_reserved_in_grading
    self._observed_phases = observed_phases_in_grading

  async def run(
      self,
      *,
      request: datatypes.RolloutRequest,
      endpoint: session_runner.SessionEndpoint,
      episode_timeout_s: float,
      teardown_timeout_s: float,
  ) -> session_runner.SessionOutcome:
    del episode_timeout_s, teardown_timeout_s
    headers = {"Authorization": f"Bearer {endpoint.api_key}"}
    url = f"{endpoint.base_url}/chat/completions"
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": str(request.prompt)}
    ]
    async with aiohttp.ClientSession() as client:
      for turn in range(2):
        payload = {"model": endpoint.model, "messages": messages}
        async with client.post(url, json=payload, headers=headers) as resp:
          if resp.status != 200:
            raise RuntimeError(f"Unexpected HTTP {resp.status}")
          body = await resp.json()
        reply = body["choices"][0]["message"]["content"]
        messages.append({"role": "assistant", "content": reply})
        if turn == 0:
          messages.append({"role": "user", "content": "follow up"})

    endpoint.end_generation()
    if request.request_id == "req-1":
      worker = self._worker_ref[0]
      self._observed_reserved.append(
          int(worker.get_metrics()["staging/reserved_bytes"])
      )
      self._ep1_grading_entered.set()
      # Must unblock while Episode 1 is still grading, proving Episode 2
      # acquired the freed inference permit before Stage-2 grading finished.
      await asyncio.wait_for(self._ep2_started_sampling.wait(), timeout=5.0)
      self._observed_phases.append(dict(worker.manager.inflight_phase_counts()))

    return session_runner.SessionOutcome(
        exit_reason=session_runner.RunnerExitReason.COMPLETED,
        reward=1.0 if request.request_id == "req-1" else 0.5,
        metrics={"turns": 2.0},
        diagnostics={"req_id": request.request_id},
    )


class _EndpointCaptureRunner:
  """Exposes the session endpoint so an external HTTP client can probe it."""

  def __init__(self, endpoint_ready: asyncio.Event) -> None:
    self._endpoint_ready = endpoint_ready
    self.endpoint: session_runner.SessionEndpoint | None = None

  async def run(
      self,
      *,
      request: datatypes.RolloutRequest,
      endpoint: session_runner.SessionEndpoint,
      episode_timeout_s: float,
      teardown_timeout_s: float,
  ) -> session_runner.SessionOutcome:
    del request, episode_timeout_s, teardown_timeout_s
    self.endpoint = endpoint
    self._endpoint_ready.set()
    await asyncio.sleep(60.0)
    return session_runner.SessionOutcome(
        exit_reason=session_runner.RunnerExitReason.HARNESS_ERROR
    )


class OpenAIRolloutIntegrationTest(unittest.IsolatedAsyncioTestCase):
  """End-to-end live-HTTP and lifecycle tests for RolloutWorker OpenAI modes."""

  def _register_runner(
      self, name: str, factory: session_runner.SessionRunnerFactory
  ) -> None:
    session_runner.register_session_runner(name, factory, overwrite=True)
    self.addCleanup(
        lambda: (
            session_runner.unregister_session_runner(name)
            if name in session_runner.SESSION_RUNNER_REGISTRY
            else None
        )
    )

  def _make_worker(
      self,
      *,
      worker_id: str,
      sampler: sampler_lib.Sampler,
      tokenizer: Any,
      mode: openai_wire.OpenAIServerMode,
      runner_name: str = "",
      model_profile: str | None = "llama3",
      served_model_name: str = "tunix-policy",
      max_concurrency: int = 4,
      **config_kwargs: Any,
  ) -> rollout_worker.RolloutWorker:
    return rollout_worker.RolloutWorker(
        worker_id=worker_id,
        sampler=sampler,
        tokenizer=tokenizer,
        chat_parser=None,
        env_name="",
        agent_name="",
        max_concurrency=max_concurrency,
        config=rollout_worker.RolloutConfig(
            openai_server_config=openai_wire.OpenAIServerConfig(
                mode=mode,
                bind_host="127.0.0.1",
                bind_port=0,
                runner_name=runner_name,
                model_profile=model_profile,
                served_model_name=served_model_name,
            ),
            **config_kwargs,
        ),
    )

  def test_disabled_mode_does_not_import_aiohttp_or_openai_server(self):
    env = {**os.environ, "_OPENAI_ROLLOUT_LAZY_SUBPROCESS": "1"}
    if sys.executable and not sys.argv[0].endswith(".par"):
      path_entries = [p for p in sys.path if p]
      if env.get("PYTHONPATH"):
        path_entries.append(env["PYTHONPATH"])
      env["PYTHONPATH"] = os.pathsep.join(path_entries)
      cmd = [sys.executable, __file__]
    else:
      cmd = [sys.argv[0]]
    proc = subprocess.run(
        cmd, env=env, check=False, capture_output=True, text=True
    )
    self.assertEqual(
        proc.returncode,
        0,
        msg=f"stdout={proc.stdout}\nstderr={proc.stderr}",
    )

  def test_rl_session_validation_unwraps_tokenizer_adapter_and_infers_profile(
      self,
  ):
    llama_tok = openai_chat_testing.make_llama3_tokenizer()
    sampler = _LiveHttpSampler(llama_tok, reply_fn=lambda req, idx: [128009])
    self._register_runner(
        "test_failfast_runner", lambda: _EndpointCaptureRunner(asyncio.Event())
    )

    with self.assertRaisesRegex(ValueError, "partial_rollout=True"):
      self._make_worker(
          worker_id="w-failfast",
          sampler=sampler,
          tokenizer=llama_tok,
          mode=openai_wire.OpenAIServerMode.RL_SESSION,
          runner_name="test_failfast_runner",
          partial_rollout=False,
      )

    with self.assertRaisesRegex(KeyError, "not registered"):
      self._make_worker(
          worker_id="w-missing-runner",
          sampler=sampler,
          tokenizer=llama_tok,
          mode=openai_wire.OpenAIServerMode.RL_SESSION,
          runner_name="nonexistent_runner_xyz",
          partial_rollout=True,
      )

    # Verify `TokenizerAdapter` unwrapping and profile inference from
    # `rollout_vllm_model_version` as well as `tokenizer.name_or_path`.
    raw_qwen = _AdaptableFakeTokenizer(
        openai_chat_testing.make_qwen3_tokenizer(),
        name_or_path="Qwen/Qwen3-8B",
    )
    wrapped = tokenizer_adapter.TokenizerAdapter(raw_qwen)
    for vllm_version in ("Qwen/Qwen3-8B", ""):
      with self.subTest(vllm_version=vllm_version):
        worker = self._make_worker(
            worker_id="w-qwen-unwrap",
            sampler=sampler,
            tokenizer=wrapped,
            mode=openai_wire.OpenAIServerMode.RL_SESSION,
            runner_name="test_failfast_runner",
            model_profile=None,
            partial_rollout=True,
            rollout_vllm_model_version=vllm_version,
        )
        self.assertIsNotNone(worker.openai_server)
        renderer = worker.openai_server._renderer  # pylint: disable=protected-access
        self.assertIsNotNone(renderer)
        self.assertIs(renderer._tokenizer, raw_qwen)  # pylint: disable=protected-access
        self.assertEqual(
            renderer.profile, openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3"]
        )

  async def test_rl_session_e2e_two_stage_release_staging_and_phases(self):
    tok = openai_chat_testing.make_llama3_tokenizer()
    eos_id = 128009
    ep1_turn0_sampling = asyncio.Event()
    ep1_turn0_release = asyncio.Event()
    ep1_grading_entered = asyncio.Event()
    ep2_started_sampling = asyncio.Event()
    ep2_release_sampling = asyncio.Event()
    worker_ref: list[rollout_worker.RolloutWorker] = []
    observed_phases: list[dict[Any, int]] = []
    observed_reserved: list[int] = []

    async def _on_sample_start(
        req: sampler_lib.SamplingRequest, call_idx: int
    ) -> None:
      del req
      if call_idx == 0:
        observed_phases.append(
            dict(worker_ref[0].manager.inflight_phase_counts())
        )
        ep1_turn0_sampling.set()
        await asyncio.wait_for(ep1_turn0_release.wait(), timeout=5.0)
      elif call_idx == 2:
        # Episode 2 Turn 0: must happen while Episode 1 is still in grading.
        self.assertTrue(ep1_grading_entered.is_set())
        ep2_started_sampling.set()
        await asyncio.wait_for(ep2_release_sampling.wait(), timeout=5.0)

    sampler = _LiveHttpSampler(
        tok,
        reply_fn=lambda req, idx: tok.encode(
            f"reply-{idx}", add_special_tokens=False
        )
        + [eos_id],
        routed_experts_shape=(2, 2),
        on_sample_start=_on_sample_start,
    )
    runner_name = "test_two_turn_staged_runner"
    self._register_runner(
        runner_name,
        lambda: _TwoTurnStagedRunner(
            ep1_grading_entered=ep1_grading_entered,
            ep2_started_sampling=ep2_started_sampling,
            worker_ref=worker_ref,
            observed_reserved_in_grading=observed_reserved,
            observed_phases_in_grading=observed_phases,
        ),
    )

    worker = self._make_worker(
        worker_id="rollout-rl-e2e",
        sampler=sampler,
        tokenizer=tok,
        mode=openai_wire.OpenAIServerMode.RL_SESSION,
        runner_name=runner_name,
        max_concurrency=1,
        partial_rollout=True,
        max_prompt_length=128,
        max_response_length=128,
        max_tokens_to_generate=32,
        kv_cache_size=256,
        return_logprobs=True,
        return_routed_experts=True,
        routed_experts_encode_mode="int16",
        staging_max_bytes=16 * 1024 * 1024,
    )
    worker_ref.append(worker)
    try:
      await worker.start()
      base_url = worker.openai_base_url
      self.assertIsNotNone(base_url)
      self.assertEqual(worker.info().resources["openai_base_url"], base_url)
      # Idempotent second `start()` succeeds cleanly without rebinding.
      await worker.start()
      self.assertEqual(worker.openai_base_url, base_url)

      reqs = [
          datatypes.RolloutRequest(
              request_id="req-1",
              prompt="solve problem 1",
              prompt_id="p1",
              group_index=0,
              max_response_length=128,
              stage_routed_experts=True,
          ),
          datatypes.RolloutRequest(
              request_id="req-2",
              prompt="solve problem 2",
              prompt_id="p2",
              group_index=0,
              max_response_length=128,
              stage_routed_experts=True,
          ),
      ]
      gen_task = asyncio.create_task(worker.generate(reqs))
      await asyncio.wait_for(ep1_turn0_sampling.wait(), timeout=5.0)
      ep1_turn0_release.set()
      await asyncio.wait_for(ep2_started_sampling.wait(), timeout=5.0)
      # Let Episode 1 snapshot phases while Episode 2 is actively sampling.
      await asyncio.sleep(0.05)
      ep2_release_sampling.set()

      responses = cast(
          list[datatypes.RolloutResponse],
          await asyncio.wait_for(gen_task, timeout=5.0),
      )
      self.assertEqual(len(responses), 2)
      self.assertEqual(
          observed_phases[0], {"sampling": 1, "paused": 0, "env": 0}
      )
      # Episode 2 entered sampling while Episode 1 was still in Stage-2 grading.
      self.assertEqual(
          observed_phases[1], {"sampling": 1, "paused": 0, "env": 1}
      )
      self.assertEqual(
          worker.manager.inflight_phase_counts(),
          {"sampling": 0, "paused": 0, "env": 0},
      )
      # Staging reservation stayed held during Stage-2 grading, then dropped to
      # 0 bytes reserved once both episodes finalized.
      self.assertEqual(len(observed_reserved), 1)
      self.assertGreater(observed_reserved[0], 0)
      self.assertEqual(worker.get_metrics()["staging/reserved_bytes"], 0)
      self.assertGreater(worker.get_metrics()["staging/used_bytes"], 0)

      ref_ids: list[int] = []
      for resp, expected_reward in zip(responses, (1.0, 0.5), strict=True):
        self.assertEqual(resp.status, "COMPLETED")
        item = resp.payload
        self.assertIsInstance(item, datatypes.TrajectoryItem)
        assert isinstance(item, datatypes.TrajectoryItem)
        self.assertEqual(item.traj["status"], "SUCCEEDED")
        self.assertEqual(item.traj["trajectory_reward"], expected_reward)
        self.assertEqual(len(item.traj["assistant_turn_lengths"]), 2)
        self.assertEqual(item.traj["session_metrics"]["turns"], 2.0)
        self.assertEqual(
            item.traj["session_metrics"]["tito_prefix_hit_rate"], 1.0
        )
        self.assertGreater(len(item.traj["prompt_tokens"]), 0)
        self.assertGreater(len(item.traj["conversation_tokens"]), 0)
        self.assertEqual(
            len(item.traj["conversation_tokens"]),
            len(item.traj["conversation_masks"]),
        )
        self.assertIsNotNone(item.routed_experts_ref)
        assert item.routed_experts_ref is not None
        ref_ids.append(item.routed_experts_ref.ref_id)

      used_bytes = worker.get_metrics()["staging/used_bytes"]
      self.assertGreater(used_bytes, 0)
      staged = worker.fetch_staged(
          ref_ids, expected_instance_id=worker.instance_id
      )
      self.assertIsNotNone(staged)
      assert staged is not None
      self.assertEqual(set(staged.keys()), set(ref_ids))
      self.assertEqual(worker.release_staged(ref_ids), used_bytes)
      self.assertEqual(worker.get_metrics()["staging/used_bytes"], 0)
    finally:
      worker.stop()
      await worker.stop_openai_server()

  async def test_rl_session_worker_stop_returns_http_503(self):
    tok = openai_chat_testing.make_llama3_tokenizer()
    in_sampler = asyncio.Event()
    endpoint_ready = asyncio.Event()
    runner = _EndpointCaptureRunner(endpoint_ready)

    async def _block_in_sampler(
        req: sampler_lib.SamplingRequest, call_idx: int
    ) -> None:
      del req, call_idx
      in_sampler.set()
      await asyncio.sleep(60.0)

    sampler = _LiveHttpSampler(
        tok,
        reply_fn=lambda req, idx: [128009],
        on_sample_start=_block_in_sampler,
    )
    runner_name = "test_stop_503_runner"
    self._register_runner(runner_name, lambda: runner)
    worker = self._make_worker(
        worker_id="rollout-stop-503",
        sampler=sampler,
        tokenizer=tok,
        mode=openai_wire.OpenAIServerMode.RL_SESSION,
        runner_name=runner_name,
        partial_rollout=True,
    )
    try:
      await worker.start()
      req = datatypes.RolloutRequest(
          request_id="req-stop",
          prompt="wait forever",
          prompt_id="p-stop",
          group_index=0,
      )
      gen_task = asyncio.create_task(worker.generate(req))
      await asyncio.wait_for(endpoint_ready.wait(), timeout=5.0)
      endpoint = runner.endpoint
      assert endpoint is not None

      async def _external_post() -> tuple[int, dict[str, Any]]:
        headers = {"Authorization": f"Bearer {endpoint.api_key}"}
        async with aiohttp.ClientSession() as client:
          async with client.post(
              f"{endpoint.base_url}/chat/completions",
              headers=headers,
              json={
                  "model": endpoint.model,
                  "messages": [{"role": "user", "content": "wait forever"}],
              },
          ) as resp:
            return resp.status, await resp.json()

      http_task = asyncio.create_task(_external_post())
      await asyncio.wait_for(in_sampler.wait(), timeout=5.0)

      stop_resp = worker.stop()
      self.assertTrue(stop_resp.metadata["stopped"])
      self.assertIsNone(worker.openai_base_url)

      http_status, body = await asyncio.wait_for(http_task, timeout=5.0)
      await asyncio.wait_for(
          asyncio.gather(gen_task, return_exceptions=True), timeout=5.0
      )
      self.assertEqual(http_status, 503)
      self.assertEqual(body["error"]["code"], "server_stopped")
      # Restarting a stopped server must fail fast instead of returning a URL.
      with self.assertRaisesRegex(RuntimeError, "Cannot start a stopped"):
        await worker.start_openai_server()
    finally:
      await worker.stop_openai_server()

  async def test_stateless_eval_e2e_truncation_and_weight_sync_pause_resume(
      self,
  ):
    tok = openai_chat_testing.make_llama3_tokenizer()
    eos_id = 128009
    turn1_entered = asyncio.Event()
    turn1_release = asyncio.Event()
    turn2_entered = asyncio.Event()

    async def _on_sample_start(
        req: sampler_lib.SamplingRequest, call_idx: int
    ) -> None:
      del req
      if call_idx == 1:
        turn1_entered.set()
        await asyncio.wait_for(turn1_release.wait(), timeout=5.0)
      elif call_idx == 2:
        turn2_entered.set()

    def _reply_fn(req: sampler_lib.SamplingRequest, call_idx: int) -> list[int]:
      del req
      if call_idx == 0:
        # 10 non-EOS tokens -> truncated by `default_max_tokens=4`.
        return tok.encode("0123456789", add_special_tokens=False)
      return tok.encode(f"eval-{call_idx}", add_special_tokens=False) + [eos_id]

    sampler = _LiveHttpSampler(
        tok, reply_fn=_reply_fn, on_sample_start=_on_sample_start
    )
    worker = self._make_worker(
        worker_id="rollout-stateless-eval",
        sampler=sampler,
        tokenizer=tok,
        mode=openai_wire.OpenAIServerMode.STATELESS_EVAL,
        served_model_name="eval-llama3",
        kv_cache_size=256,
        max_tokens_to_generate=4,
        drain_timeout_s=5.0,
    )
    try:
      await worker.start()
      base_url = worker.openai_base_url
      self.assertIsNotNone(base_url)
      assert base_url is not None

      with self.assertRaisesRegex(RuntimeError, "STATELESS_EVAL"):
        await worker.generate(
            datatypes.RolloutRequest(
                request_id="bad", prompt="hi", prompt_id="p", group_index=0
            )
        )

      async with aiohttp.ClientSession() as client:
        # 1. Health + models + default_max_tokens truncation.
        async with client.get(f"{base_url}/healthz") as resp:
          self.assertEqual(resp.status, 200)
        async with client.get(f"{base_url}/v1/models") as resp:
          self.assertEqual(resp.status, 200)
          models_body = await resp.json()
          self.assertEqual(models_body["data"][0]["id"], "eval-llama3")

        async with client.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": "eval-llama3",
                "messages": [{"role": "user", "content": "truncate me"}],
            },
        ) as resp:
          self.assertEqual(resp.status, 200)
          body0 = await resp.json()
        self.assertEqual(sampler.requests[0].max_tokens, 4)
        self.assertEqual(body0["choices"][0]["finish_reason"], "length")
        self.assertEqual(body0["usage"]["completion_tokens"], 4)

        # 2. Pause/drain on `pre_weight_sync` + route release + resume on
        # `post_weight_sync`.
        async def _post_eval(content: str, sid: str) -> dict[str, Any]:
          async with client.post(
              f"{base_url}/v1/chat/completions",
              headers={"X-Tunix-Session-Id": sid},
              json={
                  "model": "eval-llama3",
                  "max_tokens": 16,
                  "temperature": 0.0,
                  "top_p": 0.5,
                  "messages": [{"role": "user", "content": content}],
              },
          ) as resp:
            self.assertEqual(resp.status, 200)
            return await resp.json()

        req1_task = asyncio.create_task(_post_eval("turn 1", "eval-sess-1"))
        await asyncio.wait_for(turn1_entered.wait(), timeout=5.0)

        sync_req = datatypes.WeightSyncRequest(
            policy_version=1, extra_config={"req_id": "ws-1", "uuid": 1}
        )
        pre_task = asyncio.create_task(worker.pre_weight_sync(sync_req))
        await asyncio.sleep(0.05)
        self.assertFalse(pre_task.done())

        # New request arriving while paused stays gated behind the pause gate.
        req2_task = asyncio.create_task(_post_eval("turn 2", "eval-sess-2"))
        await asyncio.sleep(0.05)
        self.assertFalse(turn2_entered.is_set())

        # Release turn 1 -> `pre_weight_sync` drains and releases pinned routes.
        turn1_release.set()
        body1 = await asyncio.wait_for(req1_task, timeout=5.0)
        await asyncio.wait_for(pre_task, timeout=5.0)
        self.assertEqual(body1["choices"][0]["message"]["content"], "eval-1")
        self.assertIn("eval-sess-1", sampler.released_routes)
        self.assertFalse(turn2_entered.is_set())

        await worker.post_weight_sync(sync_req)
        body2 = await asyncio.wait_for(req2_task, timeout=5.0)
        self.assertEqual(body2["choices"][0]["message"]["content"], "eval-2")
        self.assertEqual(sampler.requests[1].temperature, 0.0)
        self.assertEqual(sampler.requests[1].top_p, 0.5)

        # 3. `abort_weight_sync` also reopens the pause gate.
        abort_req = datatypes.WeightSyncRequest(
            policy_version=2, extra_config={"req_id": "ws-2", "uuid": 2}
        )
        await worker.pre_weight_sync(abort_req)
        await worker.abort_weight_sync(abort_req)
        body3 = await asyncio.wait_for(
            _post_eval("after abort", "eval-sess-3"), timeout=5.0
        )
        self.assertEqual(body3["choices"][0]["message"]["content"], "eval-3")
    finally:
      worker.stop()
      await worker.stop_openai_server()

  async def test_stateless_eval_drain_timeout_resumes_pause_gate(self):
    tok = openai_chat_testing.make_llama3_tokenizer()
    eos_id = 128009
    turn0_entered = asyncio.Event()
    turn0_release = asyncio.Event()

    async def _on_sample_start(
        req: sampler_lib.SamplingRequest, call_idx: int
    ) -> None:
      del req
      if call_idx == 0:
        turn0_entered.set()
        await asyncio.wait_for(turn0_release.wait(), timeout=5.0)

    sampler = _LiveHttpSampler(
        tok,
        reply_fn=lambda req, idx: tok.encode(
            f"ok-{idx}", add_special_tokens=False
        )
        + [eos_id],
        on_sample_start=_on_sample_start,
    )
    worker = self._make_worker(
        worker_id="rollout-drain-timeout",
        sampler=sampler,
        tokenizer=tok,
        mode=openai_wire.OpenAIServerMode.STATELESS_EVAL,
        served_model_name="eval-llama3",
        kv_cache_size=256,
        max_tokens_to_generate=16,
        drain_timeout_s=0.05,
    )
    try:
      await worker.start()
      base_url = worker.openai_base_url
      assert base_url is not None
      async with aiohttp.ClientSession() as client:

        async def _post(text: str) -> dict[str, Any]:
          async with client.post(
              f"{base_url}/v1/chat/completions",
              json={
                  "model": "eval-llama3",
                  "messages": [{"role": "user", "content": text}],
              },
          ) as resp:
            self.assertEqual(resp.status, 200)
            return await resp.json()

        slow_task = asyncio.create_task(_post("slow"))
        await asyncio.wait_for(turn0_entered.wait(), timeout=5.0)

        with self.assertRaises(TimeoutError):
          await worker.pre_weight_sync(
              datatypes.WeightSyncRequest(
                  policy_version=1, extra_config={"req_id": "ws-to", "uuid": 1}
              )
          )

        # Pause gate must be reopened on drain timeout so new requests do not
        # wedge permanently.
        fast_body = await asyncio.wait_for(_post("after timeout"), timeout=5.0)
        self.assertEqual(fast_body["choices"][0]["message"]["content"], "ok-1")
        turn0_release.set()
        slow_body = await asyncio.wait_for(slow_task, timeout=5.0)
        self.assertEqual(slow_body["choices"][0]["message"]["content"], "ok-0")
    finally:
      worker.stop()
      await worker.stop_openai_server()


if __name__ == "__main__":
  absltest.main()
