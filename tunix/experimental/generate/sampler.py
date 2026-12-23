# Copyright 2026 The Tunix Authors.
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

"""Sampler backed by the continuous batching engine."""

import asyncio
from collections.abc import Sequence
import dataclasses
import itertools
import threading
from typing import Any

from absl import logging
from flax import nnx
from flax.nnx import statelib
import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
from tunix.common import configs as common_configs
from tunix.experimental.generate import driver as driver_lib
from tunix.experimental.generate import engine as engine_lib
from tunix.experimental.generate import request as request_lib
from tunix.generate import base_sampler
from tunix.generate import tokenizer_adapter
from tunix.generate import utils
from tunix.rl.rollout import sampler as sampler_lib


def _build_engine(
    transformer: nnx.Module,
    tokenizer: tokenizer_adapter.TokenizerAdapter,
    rollout_config: common_configs.RolloutConfig,
    mesh: jax.sharding.Mesh,
    max_model_len: int | None,
) -> engine_lib.LLMEngine:
  """Returns an engine running `transformer` as `rollout_config` describes.

  Args:
    transformer: The model to sample from. Its `cache_geometries` returns the
      geometry of each of its KV caches.
    tokenizer: The tokenizer for text prompts.
    rollout_config: The engine's settings.
    mesh: The mesh the model runs on.
    max_model_len: The maximum number of tokens a sequence may hold. Defaults to
      `rollout_config.max_prompt_length + rollout_config.max_tokens_to_generate`.

  Raises:
    ValueError: If `rollout_config.rollout_vanilla_v2_hbm_utilization` is
      invalid or device HBM is insufficient.
  """
  eos_token_ids: set[int] = set()
  if tokenizer.eos_id() is not None:
    eos_token_ids.add(tokenizer.eos_id())
  if rollout_config.eos_tokens:
    eos_token_ids.update(rollout_config.eos_tokens)
  engine_rollout_config = dataclasses.replace(
      rollout_config, eos_tokens=list(eos_token_ids)
  )
  if max_model_len is None:
    max_model_len = (
        rollout_config.max_prompt_length
        + rollout_config.max_tokens_to_generate
    )
  return engine_lib.LLMEngine(
      transformer,
      rollout_config=engine_rollout_config,
      mesh=mesh,
      max_model_len=max_model_len,
  )


class Sampler(base_sampler.BaseSampler):
  """Samples from an `LLMEngine` running in this process.

  In server mode, a `VanillaInProcessDriver` runs the engine on a background
  thread, so concurrent calls share a continuous batch. Otherwise, each call
  steps the engine itself until its requests finish, and concurrent calls take
  turns.
  """

  def __init__(
      self,
      transformer: nnx.Module,
      tokenizer: Any,
      rollout_config: common_configs.RolloutConfig,
      mesh: jax.sharding.Mesh,
      max_model_len: int | None = None,
      *,
      server_poll_interval_s: float = 0.004,
  ):
    """Initializes the sampler, building its `LLMEngine` and optional driver.

    Args:
      transformer: The model to sample from. Must have a `config` with a `dtype`
        and implement `cache_geometries()`.
      tokenizer: A `TokenizerAdapter`, or a raw tokenizer to wrap in one.
      rollout_config: The engine and server-mode settings. Its `eos_tokens` are
        merged with `tokenizer.eos_id()`, and its `rollout_vanilla_v2_*` fields
        configure KV cache sizing, continuous batching, and server mode.
      mesh: The mesh the model runs on.
      max_model_len: The maximum number of tokens a sequence may hold (prompt +
        generated). Defaults to `rollout_config.max_prompt_length +
        rollout_config.max_tokens_to_generate`.
      server_poll_interval_s: How long the background loop waits for new work
        before looking again, in seconds. Only used when
        `rollout_config.rollout_vanilla_v2_server_mode` is True.
    """
    if not isinstance(tokenizer, tokenizer_adapter.TokenizerAdapter):
      tokenizer = tokenizer_adapter.TokenizerAdapter(tokenizer)
    self._tokenizer = tokenizer
    self._engine = _build_engine(
        transformer, tokenizer, rollout_config, mesh, max_model_len
    )
    # Serializes offline calls and weight changes. In server mode, the driver
    # serializes them instead.
    self._engine_lock = threading.Lock()
    self._request_counter = itertools.count()
    self._driver: driver_lib.VanillaInProcessDriver | None = None
    if rollout_config.rollout_vanilla_v2_server_mode:
      self._driver = driver_lib.VanillaInProcessDriver(
          self._engine,
          poll_interval_s=server_poll_interval_s,
          submission_threshold=rollout_config.rollout_vanilla_v2_server_mode_submission_threshold,
          submission_timeout_s=rollout_config.rollout_vanilla_v2_server_mode_submission_timeout_s,
      )
      self._driver.start()

  @property
  def mesh(self) -> jax.sharding.Mesh:
    return self._engine.mesh

  @property
  def is_server_mode(self) -> bool:
    """Whether this sampler runs requests through a background driver."""
    return self._driver is not None

  def tokenize(self, input_string: str) -> list[int]:
    input_ids = self._tokenizer.encode(input_string)
    bos_tok = (
        [self._tokenizer.bos_id()]
        if self._tokenizer.bos_id() is not None
        else []
    )
    return self._tokenizer.dedup_bos_ids(bos_tok + input_ids)

  def stop(self) -> None:
    """Stops the engine loop."""
    if self._driver is not None:
      self._driver.shutdown()

  # --- Inference ---
  def __call__(
      self,
      input_strings: str | Sequence[str] | None = None,
      max_generation_steps: int = 0,
      max_prompt_length: int | None = None,
      temperature: float = 0.0,
      top_p: float | None = None,
      top_k: int | None = None,
      beam_size: int | None = None,
      seed: int | None = None,
      multi_sampling: int = 1,
      return_logits: bool = False,
      echo: bool = False,
      pad_output: bool = False,
      return_logprobs: bool = False,
      prompt_token_ids: Sequence[Sequence[int] | np.ndarray] | None = None,
      route_key: int | str | None = None,
      *,
      timeout: float | None = None,
  ) -> base_sampler.SamplerOutput:
    """Samples a completion for each prompt, blocking until all finish.

    Args:
      input_strings: The text prompt, or prompts, to sample from. Mutually
        exclusive with `prompt_token_ids`.
      max_generation_steps: Maximum number of tokens to generate per prompt.
      max_prompt_length: Target width for `padded_prompt_tokens`. Rounded up to
        a power of 2 when None or smaller than the longest prompt.
      temperature: Sampling temperature. 0.0 selects greedy decoding.
      top_p: Nucleus sampling threshold, in (0, 1]. None disables top-p.
      top_k: Top-k sampling limit. None uses the engine's `max_top_k`.
      beam_size: Unsupported; rejected by the engine.
      seed: Deprecated and ignored; the engine uses its own sampling seed.
      multi_sampling: Number of independent samples to draw per prompt.
      return_logits: Whether to return per-step logits.
      echo: Whether `pad_output` pads to `padded_prompt_len +
        max_generation_steps` instead of `max_generation_steps` (the generated
        tokens themselves never include the prompt, matching `VllmSampler` when
        `echo` is True).
      pad_output: Whether to right-pad generated token, logit and logprob arrays
        to a uniform length.
      return_logprobs: Whether to return per-token log-probabilities.
      prompt_token_ids: Pre-tokenized prompts, used instead of `input_strings`.
      route_key: Optional key of the requests' data parallel rank. Requests with
        the same key run in the same rank, and so can share its prefix cache.
      timeout: Optional per-call deadline in seconds (server mode only). On
        expiry, all requests submitted by this call are cancelled in the driver
        and `TimeoutError` is raised.

    Returns:
      A `SamplerOutput` with the completions in the order the prompts were
      given (and, under `multi_sampling`, grouped by prompt).
    """
    if self._driver is None and timeout is not None:
      raise ValueError('timeout is only supported in server mode.')
    if multi_sampling < 1:
      raise ValueError(
          f'multi_sampling must be at least 1, got {multi_sampling}.'
      )
    if seed is not None:
      logging.warning(
          'Setting a specific request seed is deprecated and ignored; got'
          ' seed=%s.',
          seed,
      )

    if prompt_token_ids is not None and input_strings is not None:
      raise ValueError(
          'Cannot specify both input_strings and prompt_token_ids.'
      )
    expected_prompt_ids: list[np.ndarray] | None = None
    if prompt_token_ids is not None and len(prompt_token_ids) > 0:
      expected_prompt_ids = [
          np.asarray(ids, dtype=np.int32) for ids in prompt_token_ids
      ]
      prompts = [ids.tolist() for ids in expected_prompt_ids]
    elif input_strings is not None and len(input_strings) > 0:
      strings = (
          [input_strings]
          if isinstance(input_strings, str)
          else list(input_strings)
      )
      prompts = [self.tokenize(s) for s in strings]
    else:
      raise ValueError(
          'Either input_strings or prompt_token_ids must be provided and'
          ' non-empty.'
      )

    sampling_params = request_lib.SamplingParams(
        max_tokens=max_generation_steps,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        beam_size=beam_size,
        return_logprobs=return_logprobs,
        return_logits=return_logits,
    )
    requests: list[request_lib.EngineRequest] = []
    for prompt in prompts:
      for _ in range(multi_sampling):
        requests.append(
            request_lib.EngineRequest(
                request_id=str(next(self._request_counter)),
                prompt_token_ids=prompt,
                sampling_params=sampling_params,
                route_key=route_key,
            )
        )

    if self._driver is not None:
      outputs = self._generate_server_mode(requests, timeout=timeout)
    else:
      outputs = self._generate_offline(requests)

    if expected_prompt_ids is not None:
      repeated_prompt_ids: list[np.ndarray] = []
      for prompt_ids in expected_prompt_ids:
        for _ in range(multi_sampling):
          repeated_prompt_ids.append(prompt_ids)
      utils.check_prompt_echo(
          repeated_prompt_ids,
          outputs,
          backend_name='LLMEngine',
      )

    padded_prompt_tokens, prompt_lengths, padded_prompt_len = (
        utils.left_pad_prompt_tokens(
            [output.prompt_token_ids for output in outputs],
            max_prompt_length,
            self._tokenizer.pad_id(),
        )
    )

    tokens = [output.token_ids for output in outputs]

    logits: list[np.ndarray] | None = None
    if return_logits:
      logits = []
      for output in outputs:
        if output.logits is None:
          raise ValueError(
              'Not all outputs have logits, but return_logits is True.'
          )
        logits.append(output.logits)

    logprobs: list[np.ndarray] | None = None
    if return_logprobs:
      logprobs = []
      for output in outputs:
        if output.logprobs is None:
          raise ValueError(
              'Not all outputs have logprobs, but return_logprobs is True.'
          )
        logprobs.append(output.logprobs)

    top_token_ids: list[np.ndarray] | None = None
    top_logprobs: list[np.ndarray] | None = None
    if return_logprobs and outputs and outputs[0].top_token_ids is not None:
      top_token_ids, top_logprobs = [], []
      for output in outputs:
        if output.top_token_ids is None or output.top_logprobs is None:
          raise ValueError('Not all outputs have top logprobs.')
        top_token_ids.append(output.top_token_ids)
        top_logprobs.append(output.top_logprobs)

    if pad_output:
      target_len = (
          padded_prompt_len + max_generation_steps
          if echo
          else max_generation_steps
      )
      pad_id = self._tokenizer.pad_id()
      tokens = [
          utils.pad_to_length(t, target_len, pad_value=pad_id) for t in tokens
      ]
      if logits is not None:
        logits = [
            utils.pad_to_length(req_logits, target_len)
            for req_logits in logits
        ]
      if logprobs is not None:
        logprobs = [
            utils.pad_to_length(req_logprobs, target_len)
            for req_logprobs in logprobs
        ]

    return base_sampler.SamplerOutput(
        text=[
            self._tokenizer.decode(output.token_ids.tolist())
            for output in outputs
        ],
        tokens=tokens,
        padded_prompt_tokens=padded_prompt_tokens,
        prompt_lengths=prompt_lengths,
        logprobs=logprobs,  # pyrefly: ignore[bad-argument-type]
        logits=(
            [jnp.asarray(req_logits) for req_logits in logits]
            if logits is not None
            else None
        ),
        topk_token_ids=top_token_ids,
        topk_logprobs=top_logprobs,
    )

  def generate(
      self,
      requests: Sequence[request_lib.EngineRequest],
      *,
      timeout: float | None = None,
  ) -> list[sampler_lib.SamplingResponse]:
    """Samples a completion for each request, blocking until all finish.

    Args:
      requests: The requests to sample.
      timeout: Optional per-call deadline in seconds (server mode only). On
        expiry, all requests submitted by this call are cancelled in the driver
        and `TimeoutError` is raised.

    Returns:
      The response to each request, in order.
    """
    if self._driver is None and timeout is not None:
      raise ValueError('timeout is only supported in server mode.')
    requests = list(requests)
    if self._driver is not None:
      outputs = self._generate_server_mode(requests, timeout=timeout)
    else:
      outputs = self._generate_offline(requests)
    return [self._to_sampling_response(output) for output in outputs]

  async def sample(
      self,
      sampling_requests: (
          request_lib.EngineRequest | Sequence[request_lib.EngineRequest]
      ),
  ) -> sampler_lib.SamplingResponse | list[sampler_lib.SamplingResponse]:
    """Samples a completion for each request, like `generate` but async.

    Outside server mode, cancelling a call does not stop its requests, which
    run to completion on a worker thread.

    Args:
      sampling_requests: The request, or requests, to sample.

    Returns:
      The response to each request, in order, or a single response if given a
      single request.
    """
    is_single = isinstance(sampling_requests, request_lib.EngineRequest)
    requests = [sampling_requests] if is_single else list(sampling_requests)

    if self._driver is not None:
      outputs = await self._sample_on_driver(self._driver, requests)
      responses = [self._to_sampling_response(output) for output in outputs]
    else:
      responses = await asyncio.to_thread(self.generate, requests)

    return responses[0] if is_single else responses

  async def _sample_on_driver(
      self,
      driver: driver_lib.VanillaInProcessDriver,
      requests: list[request_lib.EngineRequest],
  ) -> list[request_lib.EngineResponse]:
    if not driver.is_running:
      raise RuntimeError('Sampler driver loop is not running.')
    request_futures = driver.submit_requests(requests)

    # Shielded, so that cancelling this call withdraws the requests through
    # the driver below rather than cancelling the futures under it.
    gathered = asyncio.gather(*map(asyncio.wrap_future, request_futures))
    try:
      return await asyncio.shield(gathered)
    except asyncio.CancelledError:
      for request in requests:
        driver.cancel(request.request_id)
      raise

  def _generate_server_mode(
      self,
      requests: list[request_lib.EngineRequest],
      *,
      timeout: float | None = None,
  ) -> list[request_lib.EngineResponse]:
    assert self._driver is not None
    if not self._driver.is_running:
      raise RuntimeError('Sampler driver loop is not running.')
    deadline = utils.resolve_timeout_deadline(timeout)
    request_futures = self._driver.submit_requests(requests)
    try:
      return [
          utils.wait_for_future_with_deadline(future, deadline, timeout)
          for future in request_futures
      ]
    except BaseException:
      for request in requests:
        self._driver.cancel(request.request_id)
      raise

  def _generate_offline(
      self, requests: list[request_lib.EngineRequest]
  ) -> list[request_lib.EngineResponse]:
    with self._engine_lock:
      added_ids: list[str] = []
      try:
        for request in requests:
          self._engine.add_request(request)
          added_ids.append(request.request_id)
      except BaseException:
        for request_id in added_ids:
          self._engine.abort_request(request_id)
        raise

      outputs: dict[str, request_lib.EngineResponse] = {}
      while self._engine.has_unfinished_requests():
        for output in self._engine.step():
          outputs[output.request_id] = output

    return [outputs[request.request_id] for request in requests]

  def _to_sampling_response(
      self, output: request_lib.EngineResponse
  ) -> sampler_lib.SamplingResponse:
    return sampler_lib.SamplingResponse(
        request_id=output.request_id,
        text=self._tokenizer.decode(output.token_ids.tolist()),
        prompt_token_ids=output.prompt_token_ids,
        token_ids=output.token_ids,
        logprobs=output.logprobs,
        topk_token_ids=output.top_token_ids,
        topk_logprobs=output.top_logprobs,
        logits=output.logits,
        finish_reason=output.finish_reason,
    )

  # --- Weights ---
  @property
  def transformer(self) -> nnx.Module:
    graphdef, state = self._engine.model_def_and_state()
    return nnx.merge(graphdef, state)  # pyrefly: ignore[no-matching-overload]

  @property
  def transformer_state(self) -> statelib.State:
    """The weights the engine runs, which every step reads in place.

    Mutating this state in place requires no concurrent requests in flight
    (prefer `update_params` in server mode).
    """
    return self._engine.transformer_state

  def update_params(
      self,
      updated_weights: jaxtyping.PyTree,
      filter_types: tuple[Any, ...] | None = None,
  ) -> None:
    """Syncs new weights into the engine, between its steps."""
    if self._driver is not None:
      self._driver.update_params(updated_weights, filter_types)
    else:
      with self._engine_lock:
        self._engine.update_params(updated_weights, filter_types)

  def reinitialize_cache(self) -> None:
    """Discards the engine's KV caches after `transformer_state` changes in place.

    Mutating `transformer_state` in place requires no concurrent requests in
    flight (prefer `update_params` in server mode).
    """
    if self._driver is not None:
      self._driver.reset_kv_caches()
    else:
      with self._engine_lock:
        self._engine.reset_kv_caches()

  def delete_cache(self) -> None:
    """Deletes the engine's physical device KV page buffers to free HBM."""
    if self._driver is not None:
      self._driver.delete_kv_caches()
    else:
      with self._engine_lock:
        self._engine.delete_kv_caches()
