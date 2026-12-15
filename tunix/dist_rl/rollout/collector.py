# Copyright 2026 Google LLC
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

"""Trajectory Collector Engine wrapping TrajectoryCollectEngine with pause/resume/cancel control."""

import asyncio
import inspect
import time
from typing import Any, Callable, Collection, List, Mapping, Optional, Sequence
from absl import logging
import numpy as np
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.common import timeouts
from tunix.dist_rl.rollout import sampler as sampler_lib
from tunix.dist_rl.trajectory import base_store as store
from tunix.dist_rl.trajectory import converter as converter_lib
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.trajectory import trajectory_collect_engine as rl_collect_engine
from tunix.rl.rollout import base_rollout


def _build_prompt(chat_parser: Any, chat_completions: Any) -> Any:
  """Vanilla samplers take a string; parse chat messages when needed."""
  if chat_parser and not isinstance(chat_completions, str):
    return chat_parser.parse(
        chat_completions, add_generation_prompt=True, is_first_msg=True
    )
  return chat_completions


def _validate_max_prompt_length(value: int | None) -> int | None:
  """Validates optional positive `max_prompt_length` bound."""
  if value is None:
    return None
  if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise ValueError(
        f"max_prompt_length must be a positive int or None, got {value!r}."
    )
  return value


def response_budget_facts(
    response_tokens: Sequence[int] | np.ndarray,
    max_response_length: int,
    eos_ids: Collection[int],
) -> tuple[int, bool]:
  """Computes `(raw_length, clipped)` for a generated response token sequence.

  A response is considered truncated (`clipped = True`) when its token length
  reaches or exceeds `max_response_length` without stopping on a configured EOS
  token (`int(response_tokens[-1]) in eos_ids`).

  TODO(tunix-dev): Move to a shared module and unify with
  `GRPOLearner._process_results` in `tunix/rl/agentic/agentic_grpo_learner.py`
  once agentic GRPO plumbs configured stop sets (`RolloutConfig.eos_tokens`).

  Args:
    response_tokens: Sequence or 1D array of response token IDs (including
      environment/tool turns).
    max_response_length: Maximum allowed response tokens for this rollout.
    eos_ids: Set of valid stop token IDs configured for the sampler.

  Returns:
    A tuple `(raw_length, clipped)` where `raw_length` is clamped to
    `max_response_length`.
  """
  if max_response_length <= 0:
    raise ValueError(
        f"max_response_length must be positive, got {max_response_length}"
    )
  raw_length = len(response_tokens)
  stopped_on_eos = (
      0 < raw_length <= max_response_length
      and int(response_tokens[-1]) in eos_ids
  )
  clipped = raw_length >= max_response_length and not stopped_on_eos
  return min(raw_length, max_response_length), clipped


class TrajectoryCollectorEngine:
  """Wrapper around TrajectoryCollectEngine providing lifecycle controls and Trajectory conversion."""

  def __init__(
      self,
      traj_id: str,
      request: datatypes.RolloutRequest,
      sampler: sampler_lib.Sampler,
      env_client: Any,
      agent: Any,
      tokenizer: Any,
      chat_parser: Any,
      eos_ids: Collection[int] | None = None,
      partial_rollout: bool = False,
      policy_version_fn: Callable[[], int] | None = None,
      trajectory_store: Optional[store.TrajectoryWriter] = None,
      store_routed_experts: bool = False,
      routed_experts_encode_mode: datatypes.RoutedExpertsEncodeMode = "auto",
      routed_experts_num_experts: int | None = None,
      max_prompt_length: int | None = None,
      max_images: int | None = None,
      max_audio_clips: int | None = None,
      max_audio_length: int | None = None,
  ):
    if (
        sampler is None
        or env_client is None
        or agent is None
        or tokenizer is None
        or chat_parser is None
    ):
      raise ValueError(
          "TrajectoryCollectorEngine requires valid sampler, env_client, agent,"
          " tokenizer, and chat_parser arguments (none can be None)."
      )
    datatypes.validate_routed_experts_encode_config(
        routed_experts_encode_mode,
        routed_experts_num_experts,
    )
    self.traj_id = traj_id
    self.request = request
    self.sampler = sampler
    self.env = env_client
    self.agent = agent
    self.tokenizer = tokenizer
    self.chat_parser = chat_parser
    self.trajectory_store = trajectory_store
    self.store_routed_experts: bool = bool(store_routed_experts)
    self.routed_experts_encode_mode: datatypes.RoutedExpertsEncodeMode = (
        routed_experts_encode_mode
    )
    self.routed_experts_num_experts: int | None = routed_experts_num_experts
    self.max_prompt_length: int | None = _validate_max_prompt_length(
        max_prompt_length
    )
    self.max_images: int | None = (
        None if max_images is None else int(max_images)
    )
    self.max_audio_clips: int | None = (
        None if max_audio_clips is None else int(max_audio_clips)
    )
    self.max_audio_length: int | None = (
        None if max_audio_length is None else int(max_audio_length)
    )
    self._sampler_sample_params = frozenset(
        inspect.signature(sampler.sample).parameters
    ) if callable(getattr(sampler, "sample", None)) else frozenset()
    self.is_paused: bool = False
    self.is_cancelled: bool = False
    self.is_done: bool = False
    self.partial_rollout: bool = bool(partial_rollout)
    self._policy_version_fn: Callable[[], int] | None = policy_version_fn
    self._unpaused = asyncio.Event()
    self._unpaused.set()
    self._episode_cache_salt: str | None = None
    self._inner_engine: Optional[rl_collect_engine.TrajectoryCollectEngine] = (
        None
    )
    self.max_response_length = request.max_response_length
    # The stop set the sampler was configured with, which is what decides
    # whether a rollout ended on its own. Defined at the recipe level via
    # `RolloutConfig.eos_tokens` (e.g. `<|im_end|>` for Qwen chat models) rather
    # than forced from the base tokenizer.
    self.eos_ids = frozenset(int(token_id) for token_id in eos_ids or ())
    metadata = request.metadata or {}
    timeout = metadata.get("episode_timeout")
    self.episode_timeout = float(
        timeout if timeout is not None else timeouts.DEFAULT_EPISODE_TIMEOUT_S
    )
    if self.episode_timeout <= 0:
      raise ValueError("episode_timeout must be positive.")
    overlong_filter = metadata.get("overlong_filter")
    if overlong_filter is None:
      self.overlong_filter = False
    elif isinstance(overlong_filter, bool):
      self.overlong_filter = overlong_filter
    else:
      raise TypeError(
          "overlong_filter must be a boolean, got"
          f" {type(overlong_filter).__name__}: {overlong_filter!r}."
      )
    self.metadata = None
    if self.trajectory_store is not None:
      try:
        self.metadata = converter_lib.create_trajectory_metadata(
            self.traj_id,
            self.request,
            self.agent,
            target_policy_versions=[self.request.target_policy_version],
        )
      except Exception:  # pylint: disable=broad-exception-caught
        logging.warning(
            "Failed to create trajectory metadata for %s.",
            self.traj_id,
            exc_info=True,
        )

  async def run_episode(self) -> agent_types.TrajectoryItem:
    """Executes multi-turn agentic rollout episode and returns TrajectoryItem."""
    self._episode_cache_salt = None
    sampler_time_s = 0.0
    is_first_model_call = True
    episode_images: np.ndarray | None = None
    episode_audios: list[np.ndarray] | None = None

    # Note: model_call is an async coroutine callback invoked directly by
    # TrajectoryCollectEngine on the asyncio event loop without blocking
    # threads.
    async def model_call(
        chat_completions, env=None, max_generation_steps=None, **kwargs
    ):
      nonlocal sampler_time_s, is_first_model_call, episode_images, episode_audios
      is_turn0, is_first_model_call = is_first_model_call, False
      await self._unpaused.wait()
      generation_kwargs = dict(self.request.generation_kwargs)
      # NB: extra kwargs can be passed in from trajectory_collect_engine.
      generation_kwargs.update(kwargs)
      prompt_token_ids = generation_kwargs.pop("prompt_token_ids", None)
      request_max_generation_steps = generation_kwargs.pop(
          "max_generation_steps", None
      )
      req_max_tokens = (
          request_max_generation_steps
          if request_max_generation_steps is not None
          else generation_kwargs.get("max_tokens")
      )

      if max_generation_steps is not None and req_max_tokens is not None:
        effective_max_tokens = min(max_generation_steps, req_max_tokens)
      elif max_generation_steps is not None:
        effective_max_tokens = max_generation_steps
      elif req_max_tokens is not None:
        effective_max_tokens = req_max_tokens
      else:
        raise ValueError(
            "TrajectoryCollectorEngine requires"
            " request.max_response_length, request.generation_kwargs"
            " ('max_generation_steps' or 'max_tokens'), or the model_call"
            " callback to specify max_generation_steps."
        )

      generation_kwargs["max_tokens"] = effective_max_tokens

      seed = generation_kwargs.get("seed", None)

      req_policy_version = int(self.request.target_policy_version or 0)
      turn_policy_version = (
          max(req_policy_version, int(self._policy_version_fn()))
          if self._policy_version_fn is not None
          else req_policy_version
      )
      if self._inner_engine is not None:
        self._inner_engine.policy_version = turn_policy_version

      cache_salt = generation_kwargs.pop("cache_salt", None)
      if self.partial_rollout:
        if self._episode_cache_salt is None:
          self._episode_cache_salt = f"policy_v{turn_policy_version}"
        if cache_salt is None:
          cache_salt = self._episode_cache_salt

      sampling_params = sampler_lib.SamplingParams(
          max_tokens=effective_max_tokens,
          temperature=generation_kwargs.get("temperature", 0.0),
          top_p=generation_kwargs.get("top_p", None),
          top_k=generation_kwargs.get("top_k", None),
          seed=seed,
          return_logprobs=generation_kwargs.get("return_logprobs", False),
          return_routed_experts=generation_kwargs.get(
              "return_routed_experts", False
          ),
          routed_experts_prompt_start=generation_kwargs.get(
              "routed_experts_prompt_start", 0
          ),
          cache_salt=cache_salt,
      )
      prompt_payload = (
          np.asarray(prompt_token_ids, dtype=np.int32)
          if prompt_token_ids is not None
          else _build_prompt(self.chat_parser, chat_completions)
      )
      # A visual environment may append to the original image list each
      # time it inserts an image observation into the token history.
      raw_images = None
      raw_videos = None
      visual_embeds = None
      deepstack_embeds = None
      mrope_positions = None
      prepared_images = None

      if getattr(type(env), "get_rollout_media", None) is not None:
        vision_encoder = getattr(
            getattr(self.sampler, "transformer", None), "vision_encoder", None
        )
        media = env.get_rollout_media(
            prompt_payload=prompt_payload,
            tokenizer=self.tokenizer,
            vision_encoder=vision_encoder,
            is_vllm=(
                "vllm" in type(self.sampler).__name__.lower()
            ),
        )
        if media:
          raw_images = media.get("images")
          raw_videos = media.get("videos")
          visual_embeds = media.get("visual_embeds")
          deepstack_embeds = media.get("deepstack_embeds")
          mrope_positions = media.get("mrope_positions")
          if media.get("prepared_images") is not None:
            prepared_images = np.asarray(
                media["prepared_images"], dtype=np.float32
            )
      else:
        images = self.request.images
        if getattr(type(env), "get_rollout_images", None) is not None:
          images = env.get_rollout_images()
        prepared_images = (
            np.asarray(images, dtype=np.float32) if images is not None else None
        )
      if prepared_images is not None and (
          prepared_images.ndim != 4
          or not all(prepared_images.shape)
          or prepared_images.shape[-1] != 3
          or not np.isfinite(prepared_images).all()
      ):
        raise ValueError("Prepared images must be finite [N, H, W, 3] pixels.")
      if episode_images is not None and (
          prepared_images is None
          or not np.array_equal(
              episode_images, prepared_images[: episode_images.shape[0]]
          )
      ):
        raise ValueError("A later turn must preserve earlier rollout images.")
      audios = None
      if getattr(type(env), "get_rollout_audios", None) is not None:
        audios = env.get_rollout_audios()
        if audios is not None:
          if isinstance(audios, np.ndarray):
            episode_audios = [np.asarray(audios, dtype=np.float32).reshape(-1)]
          else:
            episode_audios = [
                np.asarray(clip, dtype=np.float32).reshape(-1)
                for clip in audios
            ]
      sampling_req = sampler_lib.SamplingRequest(
          request_id=self.traj_id,
          prompt=prompt_payload,
          max_tokens=sampling_params.max_tokens,
          cache_salt=sampling_params.cache_salt,
          routed_experts_prompt_start=sampling_params.routed_experts_prompt_start,
          sampling_params=sampling_params,
          images=raw_images,
          videos=raw_videos,
          prepared_images=prepared_images,
          visual_embeds=visual_embeds,
          deepstack_embeds=deepstack_embeds,
          mrope_positions=mrope_positions,
          audios=audios,
      )
      sample_kwargs = dict(generation_kwargs)
      if (
          "include_eos" in self._sampler_sample_params
          and "include_eos" not in sample_kwargs
          and not sample_kwargs.get("echo", False)
          and not sample_kwargs.get("pad_output", False)
      ):
        sample_kwargs["include_eos"] = True
      if (
          "max_prompt_length" in self._sampler_sample_params
          and "max_prompt_length" not in sample_kwargs
          and self.max_prompt_length is not None
      ):
        sample_kwargs["max_prompt_length"] = self.max_prompt_length
      if (
          "max_images" in self._sampler_sample_params
          and "max_images" not in sample_kwargs
          and self.max_images is not None
          and prepared_images is not None
      ):
        sample_kwargs["max_images"] = self.max_images
      if (
          "max_audio_clips" in self._sampler_sample_params
          and "max_audio_clips" not in sample_kwargs
          and self.max_audio_clips is not None
          and audios is not None
      ):
        sample_kwargs["max_audio_clips"] = self.max_audio_clips
      if (
          "max_audio_length" in self._sampler_sample_params
          and "max_audio_length" not in sample_kwargs
          and self.max_audio_length is not None
          and audios is not None
      ):
        sample_kwargs["max_audio_length"] = self.max_audio_length
      sample_start = time.perf_counter()
      try:
        res = await self.sampler.sample(sampling_req, **sample_kwargs)
      finally:
        sampler_time_s += time.perf_counter() - sample_start
      if prepared_images is not None:
        episode_images = prepared_images.copy()
      text = res if isinstance(res, str) else getattr(res, "text", str(res))
      tokens = getattr(res, "token_ids", np.array([], dtype=np.int32))
      logprobs = getattr(res, "logprobs", None)
      if sampling_params.return_logprobs:
        # Missing assistant scores must not reach Token-mode collection, which
        # fills absent scores with zeros for callers that did not request them.
        # Validate the returned stream; token values cannot identify padding
        # because a real sampled token (including EOS) may equal the pad id.
        token_ids = np.asarray(tokens)
        if token_ids.ndim != 1 or token_ids.dtype.kind not in "iu":
          raise ValueError(
              "Requested logprobs require one-dimensional sampled token IDs."
          )
        if logprobs is None:
          raise ValueError(
              "Sampler omitted logprobs although return_logprobs=True."
          )
        scores = np.asarray(logprobs)
        if scores.shape != token_ids.shape or scores.dtype.kind not in "fiu":
          raise ValueError(
              "Sampler logprobs must be numeric and match sampled token IDs."
          )
        with np.errstate(over="ignore", invalid="ignore"):
          logprobs = scores.astype(np.float32)
        if not np.all(np.isfinite(logprobs)):
          raise ValueError("Sampler logprobs must be finite in float32.")
      routed_experts = getattr(res, "routed_experts", None)
      raw_prompt_tokens = getattr(res, "prompt_token_ids", None)
      prompt_tokens = np.asarray(
          raw_prompt_tokens if raw_prompt_tokens is not None else [],
          dtype=np.int32,
      ).reshape(-1)
      prompt_len = int(prompt_tokens.size)
      if (
          self.max_prompt_length is not None
          and is_turn0
          and prompt_len > self.max_prompt_length
      ):
        raise ValueError(
            f"Turn-0 prompt length ({prompt_len} tokens) for {self.traj_id}"
            f" exceeds configured max_prompt_length ({self.max_prompt_length})."
        )
      if prompt_tokens.size:
        prompt_tokens = prompt_tokens.reshape(1, -1)
      else:
        prompt_tokens = np.array([[0]], dtype=np.int32)

      return base_rollout.RolloutOutput(
          text=[text],
          logits=None,
          tokens=[tokens],
          left_padded_prompt_tokens=prompt_tokens,
          prompt_lengths=np.asarray([prompt_len], dtype=np.int32),
          logprobs=[logprobs] if logprobs is not None else None,
          routed_experts=[routed_experts]
          if routed_experts is not None
          else None,
      )

    if not self.agent or not self.env:
      raise RuntimeError(
          "RolloutCollector requires valid registered agent and env instances"
          " to run an episode."
      )
    inner_engine = rl_collect_engine.TrajectoryCollectEngine(
        agent=self.agent,
        env=self.env,
        model_call=model_call,  # pyrefly: ignore[bad-argument-type]
        tokenizer=self.tokenizer,
        chat_parser=self.chat_parser,
        max_response_length=self.max_response_length,
        timeout=self.episode_timeout,
        overlong_filter=self.overlong_filter,
        policy_version=self.request.target_policy_version,
        trajectory_store=self.trajectory_store,
        metadata=self.metadata,
        store_routed_experts=self.store_routed_experts,
        routed_experts_encode_mode=self.routed_experts_encode_mode,
        routed_experts_num_experts=self.routed_experts_num_experts,
    )
    self._inner_engine = inner_engine
    rl_traj = await inner_engine.collect(mode="Token")
    episode_images = self._align_episode_images(rl_traj, episode_images)
    if episode_audios:
      max_audio_len = max((int(a.size) for a in episode_audios), default=0)
      if max_audio_len > 0:
        audio_arr = np.zeros(
            (len(episode_audios), max_audio_len), dtype=np.float32
        )
        audio_lens = np.zeros((len(episode_audios),), dtype=np.int32)
        for clip_idx, clip in enumerate(episode_audios):
          audio_arr[clip_idx, : clip.size] = clip
          audio_lens[clip_idx] = clip.size
        rl_traj["audios"] = audio_arr
        rl_traj["audio_lengths"] = audio_lens
    if getattr(type(self.env), "finalize_visual_features", None) is not None:
      vision_encoder = getattr(
          getattr(self.sampler, "transformer", None), "vision_encoder", None
      )
      sampler_model_path = getattr(
          getattr(self.sampler, "config", None),
          "rollout_vllm_model_version",
          None,
      )
      vis_features = self.env.finalize_visual_features(
          rl_traj=rl_traj,
          vision_encoder=vision_encoder,
          model_path=sampler_model_path,
      )
      if vis_features:
        for key in ("visual_embeds", "deepstack_embeds", "mrope_positions"):
          if vis_features.get(key) is not None:
            rl_traj[key] = vis_features[key]
    self.is_done = True
    return self._convert_to_trajectory(
        rl_traj, sampler_time_s=sampler_time_s, images=episode_images
    )

  def _align_episode_images(
      self,
      rl_traj: dict[str, Any],
      episode_images: np.ndarray | None,
  ) -> np.ndarray | None:
    """Keeps `episode_images` aligned with image soft tokens in `rl_traj`.

    If an environment appended an observation with image soft tokens on a turn
    that was never sampled (for example, `MAX_STEPS_REACHED` or timeout right
    after `env.step`), sync from `env.get_rollout_images()` when present or
    validate that placeholder tokens and pixels match exactly.
    """
    if episode_images is None:
      return None
    soft_token_id = getattr(self.tokenizer, "_soft_token_id", None)
    if soft_token_id is None:
      return episode_images
    prompt_toks = np.asarray(rl_traj.get("prompt_tokens", ()), dtype=np.int32)
    conv_toks = np.asarray(
        rl_traj.get("conversation_tokens", ()), dtype=np.int32
    )
    total_placeholders = int(
        np.count_nonzero(prompt_toks == soft_token_id)
        + np.count_nonzero(conv_toks == soft_token_id)
    )
    if total_placeholders == 0:
      return episode_images
    tokens_per_image = None
    vision_cfg = getattr(
        getattr(self.env, "processor", None), "config", None
    )
    if vision_cfg is not None:
      tokens_per_image = getattr(vision_cfg, "num_mm_tokens_per_image", None)
    if tokens_per_image is None:
      # Fallback when env does not expose SigLIP config directly.
      prompt_placeholders = int(np.count_nonzero(prompt_toks == soft_token_id))
      if prompt_placeholders > 0 and episode_images.shape[0] > 0:
        if prompt_placeholders % episode_images.shape[0] == 0:
          tokens_per_image = prompt_placeholders // episode_images.shape[0]
    if not tokens_per_image or total_placeholders % tokens_per_image != 0:
      return episode_images
    expected_images = total_placeholders // tokens_per_image
    if expected_images == episode_images.shape[0]:
      return episode_images
    if (
        expected_images > episode_images.shape[0]
        and getattr(type(self.env), "get_rollout_images", None) is not None
    ):
      env_images = np.asarray(self.env.get_rollout_images(), dtype=np.float32)
      if (
          env_images.ndim == 4
          and env_images.shape[0] >= expected_images
          and np.array_equal(
              episode_images, env_images[: episode_images.shape[0]]
          )
      ):
        return env_images[:expected_images].copy()
    raise ValueError(
        f"Visual trajectory {self.traj_id} has {expected_images} image token "
        f"blocks ({total_placeholders} placeholders) but "
        f"{episode_images.shape[0]} captured rollout images."
    )

  def _annotate_response_budget(
      self, rl_traj: Mapping[str, Any], metadata: dict[str, Any]
  ) -> None:
    """Records whether this rollout was truncated by the response budget.

    Written here rather than by the consumer because only the producer knows
    the budget actually enforced: `max_response_length` is read per request,
    and `DistributedRLEngine` lets a dataset item override the default.

    Sets two keys in `metadata`, both computed by `response_budget_facts`:
      * `clipped`: reached the budget without stopping on a configured EOS.
      * `raw_length`: response tokens including env/tool turns, clamped to the
        budget (the rLLM/VERL `response_length` convention).

    Both are left unset when no budget was enforced, no EOS id is known, or
    there is no token stream, so consumers can tell "not truncated" from
    "unknown". Each of those skips warns once, because an absent metric is
    otherwise indistinguishable from a zero one on a dashboard. An empty stream
    is annotated rather than skipped: it is a rollout that produced nothing,
    and keeps its place in the group denominator.

    TODO(tunix-dev): Prefer `TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED`, which
    already reaches the consumer via `traj["status"]`, over this last-token
    heuristic. Deferred because that status is not EOS-aware and is evaluated
    per turn, so adopting it would shift the reported metric. Note
    `finish_reason` exists only on the sampler responses here; agentic has
    never had such a field.

    Args:
      rl_traj: Token-mode trajectory mapping, read-only.
      metadata: TrajectoryItem metadata dictionary to annotate in place.
    """
    skipped = "Not annotating clipped/raw_length for rollout %s: %s."
    if self.max_response_length is None:
      logging.log_first_n(
          logging.WARNING,
          skipped,
          1,
          self.traj_id,
          "the request carries no max_response_length, so no budget was"
          " enforced",
      )
      return
    if self.max_response_length <= 0:
      # A non-positive budget is a misconfiguration rather than "no budget":
      # every rollout would score as having reached it.
      logging.log_first_n(
          logging.WARNING,
          skipped,
          1,
          self.traj_id,
          f"max_response_length is {self.max_response_length!r}, which is"
          " not a usable budget",
      )
      return
    if not self.eos_ids:
      logging.log_first_n(
          logging.WARNING,
          skipped,
          1,
          self.traj_id,
          "no eos_tokens are configured in RolloutConfig, so termination"
          " cannot be detected",
      )
      return
    tokens = rl_traj.get("conversation_tokens")
    if tokens is None:
      logging.log_first_n(
          logging.WARNING,
          skipped,
          1,
          self.traj_id,
          "the trajectory carries no conversation_tokens",
      )
      return

    tokens_arr = np.asarray(tokens, dtype=np.int32).reshape(-1)
    raw_length, clipped = response_budget_facts(
        tokens_arr, self.max_response_length, self.eos_ids
    )
    # Chat parsers like Gemma / Gemma 4 append a non-sampled newline suffix
    # (`\n`) after `<end_of_turn>` / `<turn|>`. Do not mark an exact-budget
    # EOS + newline termination as clipped.
    if clipped:
      suffix = getattr(self.chat_parser, "newline_tokens", None) or ()
      if (
          suffix
          and len(tokens_arr) > len(suffix)
          and len(tokens_arr) <= self.max_response_length
          and tokens_arr[-len(suffix) :].tolist() == list(suffix)
          and int(tokens_arr[-len(suffix) - 1]) in self.eos_ids
      ):
        clipped = False
    metadata["raw_length"] = raw_length
    metadata["clipped"] = clipped

  def _convert_to_trajectory(
      self,
      rl_traj: dict[str, Any],
      *,
      sampler_time_s: float | None = None,
      images: np.ndarray | None = None,
  ) -> agent_types.TrajectoryItem:
    """Converts internal Token-mode rollout trajectory to agent_types.TrajectoryItem."""
    if not isinstance(rl_traj, dict):
      raise TypeError(
          f"Expected rl_traj to be a dict, got {type(rl_traj).__name__}"
      )
    if sampler_time_s is not None:
      rl_traj["sampler_time_s"] = sampler_time_s

    # Metadata carries only request-scoped context. Everything about the
    # episode itself stays on `traj`, which is the single source of truth and
    # matches how `agentic_grpo_learner` consumes rollouts. Mirroring episode
    # fields here previously let the copy drift from the original: the mirrored
    # reward was read instead of the real one, and the mirrored text held the
    # whole conversation rather than the model's answer.
    metadata = dict(self.request.metadata or {})
    metadata.pop("env_config", None)
    metadata["prompt_id"] = self.request.prompt_id
    metadata["group_index"] = self.request.group_index
    metadata["status"] = rl_traj.get("status", "")

    if metadata.pop("record_episode_summary", False):
      steps = self.agent.trajectory.steps
      blocked = [
          step.info or {}
          for step in steps
          if (step.info or {}).get("guard_blocked")
      ]
      rl_traj["episode_summary"] = {
          "num_steps": len(steps),
          "guard_blocked_steps": len(blocked),
          "guard_reasons": sorted(
              {str(info.get("guard_reason") or "unknown") for info in blocked}
          ),
      }

    self._annotate_response_budget(rl_traj, metadata)

    return agent_types.TrajectoryItem(
        prompt_id=self.request.prompt_id,
        group_index=self.request.group_index,
        start_step=0,
        traj=rl_traj,
        metadata=metadata,
        images=images,
    )

  def pause(self) -> None:
    self.is_paused = True
    self._unpaused.clear()

  def resume(self) -> None:
    self.is_paused = False
    self._unpaused.set()

  def cancel(self) -> None:
    """Marks the episode as cancelled and persists CANCELLED metadata to the store."""
    if self.is_done:
      return
    self.is_cancelled = True
    self.is_done = True
    if self.agent is not None:
      self.agent.trajectory.status = agent_types.TrajectoryStatus.CANCELLED
    if self._inner_engine is not None:
      self._inner_engine.record_metadata()
      self._inner_engine.trajectory_store = None
    self.trajectory_store = None

  def get_accumulated_token_ids(self) -> List[int]:
    """Returns token IDs of historical turns for Raiden KV-cache transfer."""
    return []
