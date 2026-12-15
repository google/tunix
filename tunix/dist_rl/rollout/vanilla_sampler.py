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

"""Vanilla sampler for LLM generation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import dataclasses
import functools
import inspect
import operator
from typing import Any
import warnings

from absl import logging
import flax
from flax import nnx
from flax.nnx import filterlib
from flax.nnx import graph
from flax.nnx import statelib
import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
import transformers
from tunix.common import configs
from tunix.dist_rl.rollout import sampler as base_sampler_lib
from tunix.dist_rl.rollout.raiden_weight_sync_mixin import (
    RaidenDestinationWeightSyncMixin,
)
from tunix.dist_rl.weight_sync import weight_sync
from tunix.generate import utils
import tunix.generate.beam_search as beam_search_lib
import tunix.generate.tokenizer_adapter as tok_adapter
from tunix.processors import audio_processor
from tunix.processors import image_processor
from tunix.rl import reshard
from tunix.rl import utils as rl_utils

import sentencepiece as spm

LayerCache = dict[str, jaxtyping.Array]
Cache = dict[str, LayerCache]


@flax.struct.dataclass
class _SamplingState:
  """Internal sampling state."""

  # Decoding step.
  decoding_step: jnp.int32  # pyrefly: ignore[not-a-type]

  # Fixed-size buffer for accumulating the output tokens.
  token_buffer: jnp.ndarray  # [B, L]

  # Boolean mask indicating valid tokens (True) vs left-padding (False).
  input_mask: jnp.ndarray  # [B, L]

  # Position indices, based on ignoring pad tokens.
  positions: jnp.ndarray  # [B, L]

  # Model state for conditioning the model on autoregressively.
  cache: Cache

  # Is decoding done on the given sequence?
  done: jnp.ndarray  # [B]

  # Total sampling steps (including the prompt).
  total_sampling_steps: int

  # Fixed-size buffer for accumulating the output logits.
  logits_buffer: jnp.ndarray | None  # [B, L, V]

  # Fixed-size buffer for accumulating the output logprobs.
  logprobs_buffer: jnp.ndarray | None  # [B, L]

  # List of tokens that are forbidden to be generated.
  forbidden_token_ids: tuple[int, ...] | None

  # Random seed for sampling.
  seed: jax.Array

  # Number of input tokens with padding.
  num_input_tokens: int = flax.struct.field(pytree_node=False)

  # Only present when beam search is enabled.
  beam_search_sampling_state: (
      beam_search_lib._BeamSearchSamplingState | None
  ) = None


def _compute_sampled_logprobs(
    logits: jnp.ndarray, next_token: jnp.ndarray
) -> jnp.ndarray:
  """Computes the log-probability of each sampled `next_token` from `logits`."""
  logp = jax.nn.log_softmax(logits, axis=-1)
  logp_sampled = jnp.take_along_axis(logp, next_token[..., None], axis=-1)
  return jnp.squeeze(logp_sampled, axis=-1)


def sample_top_p(
    logits: jnp.ndarray,
    key: jax.Array,
    temperature: float,
    top_p: float,
    top_k: int | None,
    return_logprobs: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray | None]:
  """Sample a token using top-p sampling."""
  # Upcast to float32 for numerical stability of softmax and subsequent cumsum.
  next_token_logits = logits[:, -1].astype(jnp.float32) / temperature

  # top_k=0 or None both mean "no top-k filtering" — use full vocabulary.
  k = next_token_logits.shape[-1] if top_k is None or top_k <= 0 else top_k
  # Skip softmax and sorting if top_p is 1.0 and top_k is full vocab.
  if top_p >= 1.0 and k == next_token_logits.shape[-1]:
    next_token = jax.random.categorical(key, logits=next_token_logits)
  else:
    logits_sorted, indices = jax.lax.top_k(next_token_logits, k=k)
    probs_sorted = jax.nn.softmax(logits_sorted, axis=-1)
    cumsum_probs = jnp.cumsum(probs_sorted, axis=-1)
    mask = cumsum_probs - probs_sorted > top_p
    logits_sorted = jnp.where(mask, -jnp.inf, logits_sorted)

    next_token_idx = jax.random.categorical(key, logits=logits_sorted)
    next_token = jnp.take_along_axis(indices, next_token_idx[..., None], axis=-1)
    next_token = jnp.squeeze(next_token, axis=-1)

  logp_sampled = (
      _compute_sampled_logprobs(next_token_logits, next_token)
      if return_logprobs
      else None
  )
  return next_token, logp_sampled


def sample_best(
    logits: jnp.ndarray, return_logprobs: bool = False
) -> tuple[jnp.ndarray, jnp.ndarray | None]:
  next_token_logits = logits[:, -1]
  next_token = jnp.argmax(next_token_logits, axis=-1)
  logp_sampled = (
      _compute_sampled_logprobs(
          next_token_logits.astype(jnp.float32), next_token
      )
      if return_logprobs
      else None
  )
  return next_token, logp_sampled


def _decode_unpadded_outputs(
    tokenizer: tok_adapter.TokenizerAdapter,
    out_tokens: Sequence[np.ndarray],
    eos_ids: jax.Array,
    *,
    include_eos: bool,
) -> list[str]:
  """Decodes completion tokens while omitting a trailing EOS from text."""
  if not include_eos:
    return [tokenizer.decode(tokens.tolist()) for tokens in out_tokens]
  eos_set = frozenset(np.asarray(eos_ids).tolist())
  texts = []
  for tokens in out_tokens:
    visible = (
        tokens[:-1]
        if len(tokens) > 0 and int(tokens[-1]) in eos_set
        else tokens
    )
    texts.append(tokenizer.decode(visible.tolist()))
  return texts


def _init_cache(
    n_layers: int,
    cache_size: int,
    batch_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: jnp.dtype,
) -> Cache:
  """Create KV cache for the transformer.

  Args:
    n_layers: The number of attention layers.
    cache_size: The size of the cache.
    batch_size: The batch size.
    num_kv_heads: The number of KV attention heads.
    head_dim: The dimension of the KV attention head.
    dtype: The data type of the cache.

  Returns:
    The KV cache for one attention block.
  """

  shape = (batch_size, cache_size, num_kv_heads, head_dim)
  # Jax array is immutable, so updates to each layer creates new arrays.
  return {
      f'layer_{i}': {
          'k': jnp.zeros(shape, dtype=dtype),
          'v': jnp.zeros(shape, dtype=dtype),
          'end_index': jnp.zeros((batch_size,), dtype=jnp.int32),
      }
      for i in range(n_layers)
  }


class VanillaSampler(
    RaidenDestinationWeightSyncMixin, base_sampler_lib.Sampler
):
  """Sampler for transformer model.

  Supported Weight Synchronization Modes:
    1. Raiden Mode (`weight_sync_mode == RAIDEN`):
       Delegates high-performance decentralized P2P / DCN weight synchronization
       to `RaidenWeightSyncDelegate`. Binds destination memory buffers using
       `self.transformer_state` and executes phased synchronization lifecycle
       hooks (`bind`, `pre`, `sync`, `post`).
    2. In-Memory Direct Mode (`weight_sync_mode == IN_MEMORY`):
       Synchronizes weights in-place without Raiden transport. When a weight
       payload is received in `sync_request.weights`, updates
       `self.transformer_state` directly.
  """

  def __init__(
      self,
      server_id: str,
      config: configs.RolloutConfig,
      transformer: nnx.Module,
      tokenizer: (
          transformers.PreTrainedTokenizerBase | spm.SentencePieceProcessor
      ),
      image_processor: image_processor.ImageProcessor | None = None,
      raiden_sync_delegate: Any = None,
  ):
    """Initializes the sampler.

    Args:
      server_id: Unique identifier for this sampler server slice.
      config: Rollout configuration for this worker.
      transformer: an instance of the transformer.
      tokenizer: HuggingFace or SentencePiece tokenizer for the given model.
      image_processor: The image processor.
      raiden_sync_delegate: Optional Raiden weight sync delegate.
    """
    if config.kv_cache_size <= 0:
      raise ValueError(
          f'VanillaSampler [{server_id}] requires positive'
          f' config.kv_cache_size, got {config.kv_cache_size}.'
      )
    self.server_id = server_id
    self.config: configs.RolloutConfig = config
    self.tokenizer = tok_adapter.TokenizerAdapter(tokenizer)
    self.image_processor = image_processor
    self.cache_size: int = self.config.kv_cache_size
    self.raiden_sync_delegate = raiden_sync_delegate
    self.weight_sync_mode = self.config.weight_sync_mode
    self.enable_raiden = (
        self.weight_sync_mode == weight_sync.WeightSyncMode.RAIDEN
    )

    if self.enable_raiden and self.raiden_sync_delegate is None:
      from tunix.dist_rl.weight_sync import raiden_weight_sync_delegate  # pylint: disable=g-import-not-at-top

      self.raiden_sync_delegate = (
          raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
              server_id=self.server_id,
              partial_rollout=self.config.partial_rollout,
          )
      )

    if not self.enable_raiden and self.raiden_sync_delegate:
      logging.warning(
          'VanillaSampler [%s] raiden_sync_delegate is set but'
          ' enable_raiden is False.',
          self.server_id,
      )

    self._transformer_graphdef: graph.NodeDef = nnx.graphdef(transformer)  # pyrefly: ignore[bad-assignment]
    self._transformer_state: statelib.State = nnx.variables(transformer)
    self._flattened_transformer_state: list[statelib.State] = jax.tree.leaves(
        self._transformer_state,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )
    # We separate out state and graph def so that the state can be passed as an
    # argument to _decode_fn, resulting in it not being treated as a static
    # arg. This greatly reduces the size of the HLO and reduces compile time.
    #
    # We donate the sampling_state (argnum 1) containing the KV cache arrays.
    # JAX arrays are immutable, so updating the cache at each decoding step
    # would normally force JAX to allocate a new memory buffer and copy old
    # contents. Since the KV cache memory footprint scales with batch size and
    # prompt+decoding length (reaching gigabytes), this continuous reallocation
    # and copying triggers massive memory overhead and OOMs. Donating the input
    # state allows the XLA compiler to reuse the memory buffer in-place,
    # completely avoiding allocation/copy overhead.
    self._compiled_decode_fn = jax.jit(
        self._decode_fn,
        donate_argnums=(1,),
        static_argnames=('temperature',),
    )
    self._compiled_prefill_fn = jax.jit(
        self._prefill_fn,
        donate_argnums=(1,),
        static_argnames=('echo', 'temperature'),
    )
    self._supports_decode_only_last_token: bool = (
        'decode_only_last_token'
        in inspect.signature(transformer.__call__).parameters
    )
    self.eos_ids: jax.Array = jnp.array(
        self.config.eos_tokens or [self.tokenizer.eos_id()]
    )
    if self.config.seed is None:
      self._rng: jax.Array = jax.random.PRNGKey(0)
    elif isinstance(self.config.seed, int):
      self._rng = jax.random.PRNGKey(self.config.seed)
    else:
      self._rng = self.config.seed

  def model_def_and_state(self) -> tuple[graph.NodeDef, list[statelib.State]]:
    """Returns the transformer graphdef and state."""
    return self._transformer_graphdef, self._flattened_transformer_state

  @property
  def transformer(self) -> nnx.Module:
    return nnx.merge(  # pyrefly: ignore[no-matching-overload]
        self._transformer_graphdef, self._flattened_transformer_state
    )

  @property
  def transformer_state(self) -> statelib.State:
    return self._transformer_state

  @transformer_state.setter
  def transformer_state(self, state: statelib.State) -> None:

    def get_all_param_types(tree: statelib.State) -> set[type[nnx.Variable]]:
      param_types = set()
      jax.tree_util.tree_map(
          lambda x: param_types.add(type(x)),
          tree,
          is_leaf=lambda x: isinstance(x, nnx.Variable),
      )
      return param_types

    def check_tree_structure(
        tree1: statelib.State, tree2: statelib.State
    ) -> None:
      if jax.tree_util.tree_structure(tree1) != jax.tree_util.tree_structure(
          tree2
      ):
        raise ValueError(
            'New state must have the same structure as the old state.'
            f' {jax.tree_util.tree_structure(tree1)} vs'
            f' {jax.tree_util.tree_structure(tree2)}'
        )

      def check_shape_dtype_sharding(x: jax.Array, y: jax.Array) -> bool:

        def equivalent_sharding(x: jax.Array, y: jax.Array) -> bool:
          # Lift the condition on memory_kind due to offloading.
          # Besides it seems jax.jit might change some shardings of the params
          # to equivalent representation so here we check if the specs are
          # equivalent instead of checking the identity.
          if isinstance(
              x.sharding, jax.sharding.SingleDeviceSharding
          ) and isinstance(y.sharding, jax.sharding.SingleDeviceSharding):
            return x.sharding.device_set == y.sharding.device_set
          if not (
              isinstance(x.sharding, jax.sharding.NamedSharding)
              and isinstance(y.sharding, jax.sharding.NamedSharding)
          ):
            return False
          if x.sharding.mesh != y.sharding.mesh:
            return False
          mesh = x.sharding.mesh
          diff_spec = list(set(x.sharding.spec) - set(y.sharding.spec))
          for spec in diff_spec:
            if spec and mesh.shape[spec] != 1:
              return False
          return True

        return (
            jnp.shape(x) == jnp.shape(y)
            and x.dtype == y.dtype
            and equivalent_sharding(x, y)
        )

      if not all(
          jax.tree_util.tree_leaves(
              jax.tree_util.tree_map(check_shape_dtype_sharding, tree1, tree2)
          )
      ):
        raise ValueError(
            'New state must have the same shape, dtype and sharding as the old'
            f' state. {tree1} vs {tree2}'
        )

    param_types = get_all_param_types(state)

    if nnx.Param in param_types:
      # Full state replacement.
      check_tree_structure(self._transformer_state, state)
      self._transformer_state = state
    else:
      # LoRA state replacement.
      if not (len(param_types) == 1 and nnx.LoRAParam in param_types):
        raise ValueError(
            'Only LoRAParam is supported. Received invalid `param_types`: '
            f'{param_types}'
        )
      original_lora_params = statelib.filter_state(
          self._transformer_state, nnx.LoRAParam
      )
      check_tree_structure(original_lora_params, state)
      base_state = statelib.filter_state(
          self._transformer_state, filterlib.Not(nnx.LoRAParam)
      )
      self._transformer_state = statelib.merge_state(base_state, state)

    self.refresh_state_leaves()

  def refresh_state_leaves(self) -> None:
    """Recomputes cached state leaves after in-place weight updates."""
    self._flattened_transformer_state = jax.tree.leaves(
        self._transformer_state,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )

  def delete_cache(self) -> None:
    """No-op for VanillaSampler (KV cache is allocated per sample call)."""

  def reset_prefix_cache(self) -> None:
    """No-op for VanillaSampler (no persistent prefix cache)."""

  def reinitialize_cache(self) -> None:
    """Refreshes cached state leaves after weight sync."""
    self.refresh_state_leaves()

  def update_params(
      self,
      updated_weights: jaxtyping.PyTree,
      filter_types: tuple[Any, ...] | None = None,
  ) -> None:
    """Updates model parameters in the sampler."""
    if filter_types is not None:
      dst_params = nnx.state(self.transformer, filter_types)
      dst_leaves = jax.tree.leaves(dst_params)
      if dst_leaves and all(
          isinstance(x, jax.Array)
          and isinstance(x.sharding, jax.sharding.NamedSharding)
          for x in dst_leaves
      ):
        resharded_params = reshard.reshard_pytree(updated_weights, dst_params)
      else:
        resharded_params = updated_weights
    else:
      resharded_params = updated_weights
    flat_new_params, _ = rl_utils.to_flat_dict(resharded_params)
    # TODO(linchai): Cast on rollout devices when from lower precision to
    # higher precision.
    new_params_precision = jax.tree.leaves(flat_new_params)[0].dtype
    rollout_precision = jax.tree.leaves(self.transformer_state)[0].dtype
    if new_params_precision != rollout_precision:
      flat_new_params = jax.tree.map(
          lambda x: x.astype(rollout_precision), flat_new_params
      )
    flat_old_params, tree_def = rl_utils.to_flat_dict(
        self.transformer_state
    )
    merged_params = functools.reduce(
        operator.ior, [flat_old_params, flat_new_params], {}
    )
    merged_params = jax.tree.unflatten(tree_def, merged_params.values())
    new_model = nnx.merge(self._transformer_graphdef, merged_params)  # pyrefly: ignore[no-matching-overload]
    self.transformer_state = nnx.variables(new_model, nnx.Param)

  @property
  def dtype(self) -> jnp.dtype:
    if hasattr(self.transformer, 'config') and (
        hasattr(self.transformer.config, 'dtype')
    ):
      return self.transformer.config.dtype
    return self._flattened_transformer_state[0].dtype

  # --- Lifecycle & Topology ---
  def initialize(self) -> None:
    """No-op for VanillaSampler (JIT wrappers are created in `__init__`)."""

  async def start(self, **kwargs) -> str | None | Any:
    """Starts the sampling engine or local loop."""
    del kwargs
    return True

  async def stop(self, **kwargs) -> str | None | Any:
    del kwargs
    return True

  async def pause(self, **kwargs) -> str | None | Any:
    """Pauses inference processing on this worker slice."""
    del kwargs
    return True

  async def resume(self, **kwargs) -> str | None | Any:
    """Resumes inference processing on this worker slice."""
    del kwargs
    return True

  async def get_mesh(self, **kwargs) -> Any:
    """Returns the underlying device mesh topology."""
    del kwargs
    return None

  # --- Internal JAX Sampling Primitives ---
  def init_sample_state(
      self,
      all_input_ids: jax.Array,
      total_sampling_steps: int,
      forbidden_token_ids: tuple[int, ...] | None,
      prompt_lengths: jax.Array | None = None,
      buffer_length: int | None = None,
      decode_start_positions: jax.Array | None = None,
  ) -> _SamplingState:
    """Initializes the sampling state given input prompts."""
    batch_size = all_input_ids.shape[0]
    num_input_tokens = all_input_ids.shape[1]
    allocated_steps = (
        int(buffer_length)
        if buffer_length is not None
        else int(total_sampling_steps)
    )
    if allocated_steps < total_sampling_steps:
      raise ValueError(
          f'buffer_length ({allocated_steps}) must be >= total_sampling_steps '
          f'({total_sampling_steps}).'
      )

    token_buffer = jnp.full(
        (
            batch_size,
            allocated_steps,
        ),
        self.tokenizer.pad_id(),
        dtype=jnp.int32,
    )
    input_mask = jnp.ones_like(token_buffer, dtype=jnp.bool_)
    token_buffer = token_buffer.at[:, :num_input_tokens].set(all_input_ids)
    if prompt_lengths is not None:
      prompt_mask = jnp.arange(num_input_tokens)[None, :] >= (
          num_input_tokens - prompt_lengths[:, None]
      )
    else:
      prompt_mask = all_input_ids != self.tokenizer.pad_id()
    input_mask = input_mask.at[:, :num_input_tokens].set(prompt_mask)
    positions = utils.build_positions_from_mask(input_mask)
    if decode_start_positions is not None and allocated_steps > num_input_tokens:
      decode_offsets = jnp.arange(
          allocated_steps - num_input_tokens, dtype=jnp.int32
      )[None, :]
      decode_pos = (
          decode_start_positions.astype(jnp.int32)[:, None] + decode_offsets
      )
      positions = positions.at[:, num_input_tokens:].set(decode_pos)

    done = jnp.zeros((batch_size,), dtype=jnp.bool_)

    if hasattr(self.transformer, 'init_cache'):
      cache = self.transformer.init_cache(
          batch_size, self.cache_size, self.dtype
      )
    else:
      warnings.warn(
          'Using deprecated _init_cache in Tunix sampler. Models are now'
          ' required to have their own init_cache attribute.',
          DeprecationWarning,
      )
      model_cfg = self.transformer.config  # pyrefly: ignore[missing-attribute]
      cache = _init_cache(
          n_layers=model_cfg.num_layers,
          cache_size=self.cache_size,
          batch_size=batch_size,
          num_kv_heads=model_cfg.num_kv_heads,
          head_dim=model_cfg.head_dim,
          dtype=self.dtype,
      )

    if self.config.return_logits:
      logits_buffer = jnp.zeros(
          (batch_size, allocated_steps, self.transformer.num_embed),  # pyrefly: ignore[missing-attribute]
          dtype=jnp.float32,
      )
    else:
      logits_buffer = None

    if self.config.return_logprobs:
      logprobs_buffer = jnp.zeros(
          (batch_size, allocated_steps),
          dtype=jnp.float32,
      )
    else:
      logprobs_buffer = None

    self._rng, seed = jax.random.split(self._rng)

    return _SamplingState(
        decoding_step=num_input_tokens - 1,
        num_input_tokens=int(num_input_tokens),
        token_buffer=token_buffer,
        input_mask=input_mask,
        positions=positions,
        logits_buffer=logits_buffer,
        logprobs_buffer=logprobs_buffer,
        cache=cache,
        done=done,
        total_sampling_steps=total_sampling_steps,
        forbidden_token_ids=forbidden_token_ids,
        seed=seed,
        beam_search_sampling_state=None,
    )

  def tokenize(self, input_string: str) -> np.ndarray | list[int]:
    """Tokenizes the input string."""
    input_ids = self.tokenizer.encode(input_string)
    bos_tok = [self.tokenizer.bos_id()] if self.tokenizer.bos_id() else []
    input_ids = np.array(
        self.tokenizer.dedup_bos_ids(bos_tok + input_ids), dtype=np.int32
    )
    return input_ids

  def _sample(
      self,
      logits: jnp.ndarray,
      eos: jax.Array,
      cache: Cache,
      sampler_state: _SamplingState,
      temperature: float | None = None,
  ) -> _SamplingState:
    """Samples a token from the logits."""

    logits = logits[:, -1][:, None, :]  # B, 1, V
    decoding_step = sampler_state.decoding_step
    token_buffer = sampler_state.token_buffer
    done = sampler_state.done
    logits_buffer = sampler_state.logits_buffer
    logprobs_buffer = sampler_state.logprobs_buffer
    beam_search_state = sampler_state.beam_search_sampling_state
    if sampler_state.forbidden_token_ids:
      logits = logits.at[:, :, sampler_state.forbidden_token_ids].set(-jnp.inf)

    if self.config.beam_size is not None:
      beam_search_state, updated_args = beam_search_lib.beam_search_step(
          logits=logits,
          done=done,
          token_buffer=token_buffer,
          cache=cache,
          logits_buffer=logits_buffer,
          state=beam_search_state,  # pyrefly: ignore[bad-argument-type]
          pad_token_id=eos[0],
          decoding_step=decoding_step,
          logprobs_buffer=logprobs_buffer,
      )
      cache = updated_args['cache']
      token_buffer = updated_args['token_buffer']
      done = updated_args['done']
      logits_buffer = updated_args['logits_buffer']
      logprobs_buffer = updated_args['logprobs_buffer']
    else:
      eff_temp = (
          self.config.temperature if temperature is None else float(temperature)
      )
      if eff_temp <= 0.0 or self.config.top_p is None:
        next_token_candidate, logp = sample_best(
            logits, return_logprobs=(logprobs_buffer is not None)
        )
      else:
        key = jax.random.fold_in(sampler_state.seed, decoding_step)
        next_token_candidate, logp = sample_top_p(
            logits,
            key,
            eff_temp,
            self.config.top_p,
            self.config.top_k,
            return_logprobs=(logprobs_buffer is not None),
        )
      token_buffer = token_buffer.at[:, decoding_step + 1].set(
          next_token_candidate
      )
      if logprobs_buffer is not None:
        logprobs_buffer = logprobs_buffer.at[:, decoding_step + 1].set(logp)

    done = done | jnp.isin(token_buffer[:, decoding_step + 1], eos)
    return dataclasses.replace(
        sampler_state,
        decoding_step=decoding_step + 1,
        token_buffer=token_buffer,
        logits_buffer=logits_buffer,
        logprobs_buffer=logprobs_buffer,
        cache=cache,
        done=done,
        beam_search_sampling_state=beam_search_state,
    )

  def _prefill_fn(
      self,
      params: list[statelib.State],
      sampler_state: _SamplingState,
      images: jnp.ndarray | None = None,
      audios: Any = None,
      visual_embeds: jnp.ndarray | None = None,
      deepstack_embeds: jnp.ndarray | None = None,
      mrope_positions: jnp.ndarray | None = None,
      echo: bool = True,
      temperature: float | None = None,
  ) -> _SamplingState:
    """Performs prefill."""
    batch_size = sampler_state.token_buffer.shape[0]
    slice_start = (0, 0)
    slice_sizes = (batch_size, sampler_state.num_input_tokens)

    tokens = jax.lax.dynamic_slice(
        sampler_state.token_buffer, slice_start, slice_sizes
    )
    step_positions = (
        mrope_positions
        if mrope_positions is not None
        else jax.lax.dynamic_slice(
            sampler_state.positions, slice_start, slice_sizes
        )
    )
    input_mask = jax.lax.dynamic_slice(
        sampler_state.input_mask, slice_start, slice_sizes
    )

    transformer = nnx.merge(self._transformer_graphdef, params)  # pyrefly: ignore[no-matching-overload]
    if hasattr(transformer, 'get_attention_mask'):
      attention_mask = transformer.get_attention_mask(
          tokens, inputs_mask=input_mask
      )
      seq_len = attention_mask.shape[-1]
      padding = self.cache_size - seq_len
      attention_mask = jnp.pad(
          attention_mask,
          (*((0, 0) for _ in range(attention_mask.ndim - 1)), (0, padding)),
      )
    else:
      attention_mask = utils.make_causal_attn_mask(
          input_mask, self.cache_size
      )

    kwargs = {}
    if images is not None:
      kwargs['images'] = images
    if audios is not None:
      kwargs['audios'] = audios
    if visual_embeds is not None:
      kwargs['visual_embeds'] = visual_embeds
    if deepstack_embeds is not None:
      kwargs['deepstack_embeds'] = deepstack_embeds
    decode_only_last_token = self._supports_decode_only_last_token and not echo
    if decode_only_last_token:
      kwargs['decode_only_last_token'] = True
    logits, cache = transformer(
        tokens,
        step_positions,
        sampler_state.cache,
        attention_mask,
        **kwargs,
    )
    token_buffer = sampler_state.token_buffer
    done = sampler_state.done
    positions = sampler_state.positions
    state_input_mask = sampler_state.input_mask
    beam_search_sampling_state = None
    if sampler_state.logits_buffer is not None:
      start_idx = (
          sampler_state.num_input_tokens if decode_only_last_token else 1
      )
      logits_buffer = jax.lax.dynamic_update_slice(
          sampler_state.logits_buffer,
          logits.astype(sampler_state.logits_buffer.dtype),
          (0, start_idx, 0),
      )
    else:
      logits_buffer = None

    if self.config.beam_size is not None:
      # init beam state in prefill instead of init as one minor optimization
      # to avoid running unnecessary prefill for
      # duplicated input prompt per beam.
      beam_size = int(self.config.beam_size)
      beam_search_sampling_state, updated_args = (
          beam_search_lib.init_batched_beam_state(
              logits=logits,
              input_token_buffer=sampler_state.token_buffer,
              initial_cache=cache,
              done=sampler_state.done,
              positions=sampler_state.positions,
              logits_buffer=sampler_state.logits_buffer,
              beam_size=beam_size,
          )
      )
      logits = updated_args['logits']
      cache = updated_args['cache']
      token_buffer = updated_args['token_buffer']
      done = updated_args['done']
      positions = updated_args['positions']
      logits_buffer = updated_args['logits_buffer']
      state_input_mask = jnp.repeat(sampler_state.input_mask, beam_size, axis=0)

    updated_sampling_state = dataclasses.replace(
        sampler_state,
        token_buffer=token_buffer,
        input_mask=state_input_mask,
        positions=positions,
        logits_buffer=logits_buffer,
        cache=cache,
        done=done,
        beam_search_sampling_state=beam_search_sampling_state,
    )
    return self._sample(
        logits=logits,
        cache=cache,
        eos=self.eos_ids,
        sampler_state=updated_sampling_state,
        temperature=temperature,
    )

  def _decode_fn(
      self,
      params: list[statelib.State],
      sampling_state: _SamplingState,
      temperature: float | None = None,
  ) -> _SamplingState:
    """Internal generating function (to be jitted)."""

    def sample_with_params(sampler_state: _SamplingState) -> _SamplingState:
      return self._sample_step(params, sampler_state, temperature=temperature)

    def cond_fn(sampler_state: _SamplingState) -> jax.Array:
      return (
          sampler_state.decoding_step < sampler_state.total_sampling_steps - 1
      ) & jnp.any(jnp.logical_not(sampler_state.done))

    return jax.lax.while_loop(cond_fn, sample_with_params, sampling_state)

  def _sample_step(
      self,
      params: list[statelib.State],
      sampler_state: _SamplingState,
      temperature: float | None = None,
  ) -> _SamplingState:
    """Performs a single sampling step."""
    decoding_step = sampler_state.decoding_step
    last_token = sampler_state.token_buffer[:, decoding_step, None]
    step_positions = sampler_state.positions[:, decoding_step, None]

    input_mask = jnp.logical_not(sampler_state.input_mask)
    attention_mask = utils.compute_attention_masks(
        decoding_step, self.cache_size, input_mask
    )

    transformer = nnx.merge(self._transformer_graphdef, params)  # pyrefly: ignore[no-matching-overload]
    logits, cache = transformer(
        last_token,
        positions=step_positions,
        cache=sampler_state.cache,
        attention_mask=attention_mask,
    )
    updated_sampler_state = self._sample(
        logits=logits,
        cache=cache,
        eos=self.eos_ids,
        sampler_state=sampler_state,
        temperature=temperature,
    )

    if updated_sampler_state.logits_buffer is not None:
      next_logits = jnp.squeeze(logits, 1)
      logits_buffer = updated_sampler_state.logits_buffer.at[
          :, decoding_step + 1
      ].set(next_logits)
      updated_sampler_state = dataclasses.replace(
          updated_sampler_state,
          logits_buffer=logits_buffer,
      )
    return updated_sampler_state

  # --- Inference ---
  async def sample(
      self,
      sampling_requests: (
          base_sampler_lib.SamplingRequest
          | Sequence[base_sampler_lib.SamplingRequest]
      ),
      *,
      max_prompt_length: int | None = None,
      max_images: int | None = None,
      echo: bool = False,
      pad_output: bool = False,
      include_eos: bool = False,
      forbidden_tokens: Iterable[int] | None = None,
      images: (
          str
          | np.ndarray
          | list[str | np.ndarray | list[str | np.ndarray] | None]
          | jnp.ndarray
          | None
      ) = None,
      audios: (
          np.ndarray | list[np.ndarray | list[np.ndarray] | None] | None
      ) = None,
      max_audio_length: int | None = None,
      max_audio_clips: int | None = None,
      temperature: float | None = None,
      require_unfiltered: bool = False,
      **kwargs,
  ) -> (
      base_sampler_lib.SamplingResponse
      | list[base_sampler_lib.SamplingResponse]
  ):
    """Generates completions for a single SamplingRequest or a batch.

    Args:
      sampling_requests: A single SamplingRequest or sequence of requests.
      max_prompt_length: maximum length of the prompt. Specify to avoid
        recompilation on different prompt lengths.
      echo: whgether to return the prompt as part of the output sample.
      pad_output: whether to pad the output to maximum length. If this set as
        True, the output len will be max_generation_steps if echo is False,
        otherwise it will be max_generation_steps + max_prompt_length. The
        padding now only supports right padding. Can modify to support left
        padding if needed.
      include_eos: Keep the sampled EOS token and its score in unpadded,
        completion-only output. This preserves the termination action for RL,
        including an immediate EOS. Defaults to False for compatibility.
      forbidden_tokens: Optional Iterable of token IDs that are disallowed.
      images: input images to process. Can be a string/array, list of
        strings/arrays, or list of list of strings/arrays depending on whether
        there is one, multiple, or varying number of images per batch.
      audios: Raw audio waveforms. Can be a single array (batch_size=1), list of
        arrays (multiple samples in a batch, each sample with one clip), or a
        list of list of arrays (multiple clips for multiple samples in a batch).
        A mix of these is also allowed. E.g. `[a1, [a2, a3], []]` would mean the
        first sample has 1 audio clip (a1), the second sample has 2 audio clips
        (a2 and a3), and the third sample has 0 audio clips.
      max_audio_length: Maximum length of audio waveforms. If specified, audio
        input to the model will be padded upto this length. Specify to avoid
        recompilation on different audio lengths across calls.
      max_audio_clips: Maximum number of audio clips in a sample. If specified,
        audio input to the model will be padded upto this count. Specify to
        avoid recompilation on different number of clips across calls.
      require_unfiltered: Require actual temperature-one full-distribution
        sampling and token logprobs for OPD. Checks the worker's static decode
        configuration, which owns sampling on this backend.
      **kwargs: Additional unused keyword arguments.

    Returns:
      A single SamplingResponse or a list of SamplingResponse objects.
    """
    if include_eos and (
        echo or pad_output or self.config.beam_size is not None
    ):
      raise ValueError(
          'include_eos requires unpadded completion-only, non-beam output.'
      )
    if require_unfiltered:
      # Native decoding reads the static worker config, rather than per-turn
      # SamplingParams. A correct request alone cannot establish correctness.
      forbidden_tokens = (
          tuple(forbidden_tokens) if forbidden_tokens is not None else None
      )
      utils.validate_unfiltered_sampling({
          **kwargs,
          'temperature': (
              self.config.temperature if temperature is None else temperature
          ),
          'top_p': self.config.top_p,
          'top_k': 0 if self.config.top_k is None else self.config.top_k,
          'beam_size': self.config.beam_size,
          'forbidden_tokens': forbidden_tokens,
      })
      if not self.config.return_logprobs:
        raise ValueError('Unfiltered OPD sampling requires token logprobs.')
      if echo or pad_output:
        raise ValueError('OPD requires unpadded completion-only output.')
      if images is not None or audios is not None:
        raise ValueError('OPD currently supports text-only sampling.')
    del kwargs
    is_sequence = not isinstance(
        sampling_requests, base_sampler_lib.SamplingRequest
    )
    requests: Sequence[base_sampler_lib.SamplingRequest] = (
        sampling_requests if is_sequence else [sampling_requests]
    )

    prompts: list[str] = []
    prompt_token_ids_batch: list[Sequence[int] | np.ndarray] = []
    has_token_prompts = False
    has_str_prompts = False
    max_gen_steps_list: list[int] = []

    for req in requests:
      prompt = req.prompt
      if isinstance(prompt, str):
        has_str_prompts = True
        prompts.append(prompt)
      else:
        has_token_prompts = True
        prompt_token_ids_batch.append(prompt)

      max_tokens = (
          req.sampling_params.max_tokens
          if req.sampling_params is not None
          else self.config.max_tokens_to_generate
      )
      max_gen_steps_list.append(max_tokens)

    if has_str_prompts and has_token_prompts:
      raise ValueError(
          'Provide either string prompts or token-id prompts, not both in the'
          ' same batch.'
      )

    if images is None and any(req.images is not None for req in requests):
      images = [req.images for req in requests]
    if audios is None and any(req.audios is not None for req in requests):
      audios = [req.audios for req in requests]
    prepared_images = [req.prepared_images for req in requests]

    max_generation_steps = (
        max(max_gen_steps_list)
        if max_gen_steps_list
        else self.config.max_tokens_to_generate
    )
    return_logits = self.config.return_logits
    return_logprobs = self.config.return_logprobs
    beam_size = self.config.beam_size

    exact_input = has_token_prompts
    tokens = utils.resolve_prompt_tokens(
        None if exact_input else prompts,
        prompt_token_ids_batch if exact_input else None,
        self.tokenize,
        max_generation_steps=max_generation_steps,
        max_total_length=self.cache_size,
        max_length_name='cache_size',
        single_output_per_row=beam_size is None,
    )

    forbidden_token_ids = tuple(forbidden_tokens) if forbidden_tokens else None

    is_gemma4 = self.transformer.__class__.__name__ == 'Gemma4'

    processed_images = None
    if any(value is not None for value in prepared_images):
      vision = getattr(
          getattr(self.transformer, 'config', None), 'vision_config', None
      )
      if self.transformer.__class__.__name__ != 'Gemma3' or vision is None:
        raise ValueError('Prepared image rollout requires a Gemma 3 VLM.')
      if require_unfiltered or images is not None or audios is not None:
        raise ValueError(
            'Prepared images cannot be combined with raw media or OPD.'
        )
      image_shape = (vision.image_height, vision.image_width, 3)
      counts = []
      for prompt_ids, pixels in zip(tokens, prepared_images, strict=True):
        if pixels is not None and (
            pixels.ndim != 4
            or pixels.shape[1:] != image_shape
            or pixels.shape[0] == 0
        ):
          raise ValueError(
              f'Expected [N, {image_shape}] prepared image pixels.'
          )
        count = pixels.shape[0] if pixels is not None else 0
        placeholder_count = np.count_nonzero(
            np.asarray(prompt_ids) == vision.soft_token_placeholder
        )
        if placeholder_count != count * vision.num_mm_tokens_per_image:
          raise ValueError(
              'Gemma 3 image placeholders do not match the received images.'
          )
        counts.append(count)
      image_bucket = max(counts)
      configured_max_images = (
          max_images
          if max_images is not None
          else getattr(self.config, 'max_images', None)
      )
      if configured_max_images is not None:
        if max(counts) > int(configured_max_images):
          raise ValueError(
              f'Received {max(counts)} images, exceeding max_images='
              f'{configured_max_images}.'
          )
        image_bucket = int(configured_max_images)
      padded = np.zeros(
          (len(requests), image_bucket, *image_shape), dtype=np.float32
      )
      for index, pixels in enumerate(prepared_images):
        if pixels is not None:
          padded[index, : counts[index]] = pixels
      processed_images = jnp.asarray(padded)
    elif is_gemma4 and images is not None:
      processed_images, tokens = image_processor.process_gemma4_inputs(
          images,
          tokens,
          self.transformer.vision_encoder,  # pyrefly: ignore[missing-attribute]
          self.tokenizer.pad_id(),
      )

    elif images is not None:
      processed_images = self.image_processor(images)  # pyrefly: ignore[bad-argument-type, not-callable]
      processed_images = jnp.array(processed_images)

    processed_audios = None
    if audios is not None:
      if is_gemma4:
        effective_max_audio_length = (
            max_audio_length
            if max_audio_length is not None
            else getattr(self.config, 'max_audio_length', None)
        )
        effective_max_audio_clips = (
            max_audio_clips
            if max_audio_clips is not None
            else getattr(self.config, 'max_audio_clips', None)
        )
        processed_audios, tokens = audio_processor.process_gemma4_inputs(
            audios=audios,  # pyrefly: ignore[bad-argument-type]
            tokens=tokens,
            audio_encoder=self.transformer.audio_encoder,  # pyrefly: ignore[missing-attribute]
            max_audio_length=effective_max_audio_length,
            max_audio_clips=effective_max_audio_clips,
        )
      else:
        raise NotImplementedError('Audio support only implemented for Gemma4.')

    max_allowed_prompt_length = self.cache_size - max_generation_steps
    effective_max_prompt_length = max_prompt_length
    if effective_max_prompt_length is not None:
      raw_max_len = max((len(t) for t in tokens), default=0)
      if raw_max_len > effective_max_prompt_length:
        # Multi-turn continuations can grow beyond Turn-0 `max_prompt_length`.
        # Round up to a 512-token bucket within `cache_size - max_gen` so XLA
        # compiles only a few static prompt shapes instead of one per length.
        bucket = 512
        bucketed = ((raw_max_len + bucket - 1) // bucket) * bucket
        effective_max_prompt_length = min(
            max(bucketed, raw_max_len), max_allowed_prompt_length
        )
      elif effective_max_prompt_length > max_allowed_prompt_length:
        effective_max_prompt_length = max_allowed_prompt_length

    all_input_ids, prompt_lengths, max_prompt_length = (
        utils.left_pad_prompt_tokens(
            tokens,
            effective_max_prompt_length,
            self.tokenizer.pad_id(),
            max_allowed_length=max_allowed_prompt_length,
        )
    )

    total_sampling_steps = max_prompt_length + max_generation_steps
    if total_sampling_steps > self.cache_size:
      raise ValueError(
          f'Total sampling steps {total_sampling_steps} must be less than the'
          f' cache size {self.cache_size}.'
      )

    req_visual_embeds = [getattr(req, 'visual_embeds', None) for req in requests]
    req_deepstack_embeds = [
        getattr(req, 'deepstack_embeds', None) for req in requests
    ]
    req_mrope_positions = [
        getattr(req, 'mrope_positions', None) for req in requests
    ]

    batched_visual_embeds = None
    batched_deepstack_embeds = None
    if any(v is not None for v in req_visual_embeds):
      non_null_v = [np.asarray(v, dtype=np.float32) for v in req_visual_embeds if v is not None]
      max_v = max(v.shape[0] for v in non_null_v)
      dim_v = non_null_v[0].shape[1]
      v_buf = np.zeros((len(requests), max_v, dim_v), dtype=np.float32)
      for idx, v in enumerate(req_visual_embeds):
        if v is not None:
          v_arr = np.asarray(v, dtype=np.float32)
          v_buf[idx, : v_arr.shape[0]] = v_arr
      batched_visual_embeds = jnp.asarray(v_buf)
      if any(d is not None for d in req_deepstack_embeds):
        non_null_d = [np.asarray(d, dtype=np.float32) for d in req_deepstack_embeds if d is not None]
        k_ds = non_null_d[0].shape[0]
        d_buf = np.zeros((len(requests), k_ds, max_v, dim_v), dtype=np.float32)
        for idx, d in enumerate(req_deepstack_embeds):
          if d is not None:
            d_arr = np.asarray(d, dtype=np.float32)
            d_buf[idx, :, : d_arr.shape[1]] = d_arr
        batched_deepstack_embeds = jnp.asarray(d_buf)

    batched_mrope_positions = None
    decode_start_positions = None
    if any(m is not None for m in req_mrope_positions):
      mr_buf = np.zeros((len(requests), 3, max_prompt_length), dtype=np.int32)
      dec_starts = np.zeros((len(requests),), dtype=np.int32)
      for idx, m in enumerate(req_mrope_positions):
        p_len = int(prompt_lengths[idx])
        if m is not None:
          m_arr = np.asarray(m, dtype=np.int32)
          if m_arr.shape != (3, p_len):
            raise ValueError(
                f'mrope_positions shape {m_arr.shape} != (3, {p_len}).'
            )
          if p_len > 0:
            mr_buf[idx, :, max_prompt_length - p_len : max_prompt_length] = (
                m_arr
            )
            dec_starts[idx] = int(np.max(m_arr)) + 1
        else:
          if p_len > 0:
            pos = np.arange(p_len, dtype=np.int32)
            mr_buf[idx, :, max_prompt_length - p_len : max_prompt_length] = (
                pos[None, :]
            )
            dec_starts[idx] = p_len
      batched_mrope_positions = jnp.asarray(mr_buf)
      decode_start_positions = jnp.asarray(dec_starts)

    # Use a fixed `cache_size` buffer when non-beam, unpadded, and not
    # returning full vocab logits so shrinking multi-turn `max_generation_steps`
    # does not trigger XLA recompilation of `_compiled_decode_fn`.
    use_fixed_buffer = (
        not pad_output
        and self.config.beam_size is None
        and not return_logits
    )
    sampling_state = self.init_sample_state(
        jnp.array(all_input_ids),
        total_sampling_steps=total_sampling_steps,
        forbidden_token_ids=forbidden_token_ids,
        prompt_lengths=(
            jnp.asarray(prompt_lengths, dtype=jnp.int32)
            if exact_input
            else None
        ),
        buffer_length=self.cache_size if use_fixed_buffer else None,
        decode_start_positions=decode_start_positions,
    )
    req_temp: float | None = None
    if temperature is not None and float(temperature) != float(
        self.config.temperature
    ):
      req_temp = float(temperature)

    sampling_state = self._compiled_prefill_fn(
        self._flattened_transformer_state,
        sampling_state,
        images=processed_images,
        audios=processed_audios,
        visual_embeds=batched_visual_embeds,
        deepstack_embeds=batched_deepstack_embeds,
        mrope_positions=batched_mrope_positions,
        echo=echo,
        temperature=req_temp,
    )

    sampling_state = self._compiled_decode_fn(
        self._flattened_transformer_state,
        sampling_state,
        temperature=req_temp,
    )
    token_buffers = sampling_state.token_buffer
    logits_buffers = sampling_state.logits_buffer

    final_logprobs_buffer = sampling_state.logprobs_buffer

    if self.config.beam_size is not None:
      updated_args = beam_search_lib.finalize_beam_search_state(
          sampling_state.beam_search_sampling_state,
          sampling_state.token_buffer,
          sampling_state.logits_buffer,
          sampling_state.logprobs_buffer,
      )
      token_buffers = updated_args['token_buffer']
      logits_buffers = updated_args['logits_buffer']
      final_logprobs_buffer = updated_args['logprobs_buffer']
      # delete the sampling state in case the further referece
      # if need more internal states, they should be updated by
      # finalize_beam_search_state
      del sampling_state

    def _output_slice_bounds(
        token_buffer: np.ndarray, prompt_length: int
    ) -> tuple[int, int]:
      if not echo:
        start_idx = max_prompt_length
      elif exact_input:
        start_idx = max_prompt_length - int(prompt_length)
      else:
        start_idx = utils.np_find_first_non_pad_idx(
            token_buffer, self.tokenizer.pad_id()
        )
      valid_limit = min(total_sampling_steps, len(token_buffer))
      end_idx = (
          utils.np_find_first_eos_idx(
              token_buffer[max_prompt_length:valid_limit], self.eos_ids
          )
          + max_prompt_length
      )
      if include_eos:
        end_idx = min(end_idx + 1, valid_limit)
      return start_idx, end_idx

    if pad_output:
      max_len = total_sampling_steps if echo else max_generation_steps
      lengths, out_tokens, out_logits = utils.padded_fill_tokens_and_logits(
          token_buffers,
          logits_buffers,
          return_logits,
          echo,
          self.tokenizer.pad_id(),
          self.eos_ids,
          max_prompt_length,
          max_len,
          jnp.asarray(prompt_lengths, dtype=jnp.int32) if exact_input else None,
      )
      out_tokens, lengths, out_logits = jax.device_get(
          (out_tokens, lengths, out_logits)
      )
      decoded_outputs = [
          self.tokenizer.decode(tokens[:length].tolist())
          for tokens, length in zip(out_tokens, lengths)
      ]
      out_logprobs = []
      if return_logprobs:
        token_buffers = jax.device_get(token_buffers)
        final_logprobs_buffer = jax.device_get(final_logprobs_buffer)
        for i, token_buffer in enumerate(token_buffers):
          start_idx, end_idx = _output_slice_bounds(
              token_buffer, int(prompt_lengths[i])
          )
          length = end_idx - start_idx
          # Slice logprobs and pad to max_len
          sliced_logprobs = final_logprobs_buffer[i][start_idx:end_idx]
          padded_logprobs = np.pad(
              sliced_logprobs,
              (0, max_len - length),
              mode='constant',
              constant_values=0.0,
          )
          out_logprobs.append(padded_logprobs.tolist())

    else:
      out_tokens = []
      out_logits = []
      out_logprobs = []
      token_buffers = jax.device_get(token_buffers)
      if return_logprobs:
        final_logprobs_buffer = jax.device_get(final_logprobs_buffer)
      if return_logits:
        logits_buffers = jax.device_get(logits_buffers)
      for i, token_buffer in enumerate(token_buffers):
        start_idx, end_idx = _output_slice_bounds(
            token_buffer, int(prompt_lengths[i])
        )
        out_tokens.append(token_buffer[start_idx:end_idx])
        if return_logits:
          out_logits.append(logits_buffers[i][start_idx:end_idx])
        if return_logprobs:
          # Extract logprobs for the generated tokens
          out_logprobs.append(
              final_logprobs_buffer[i][start_idx:end_idx].tolist()
          )

      decoded_outputs = _decode_unpadded_outputs(
          self.tokenizer, out_tokens, self.eos_ids, include_eos=include_eos
      )

    responses: list[base_sampler_lib.SamplingResponse] = []
    pad_id = self.tokenizer.pad_id()
    eos_id_set = {int(x) for x in np.asarray(jax.device_get(self.eos_ids))}
    for i, req in enumerate(requests):
      prompt_len = int(prompt_lengths[i])
      prompt_token_ids = utils.unpad_prompt_tokens(
          all_input_ids[i],
          pad_id=pad_id,
          prompt_length=prompt_len,
      )
      tok_ids = np.asarray(out_tokens[i], dtype=np.int32)
      log_ps = (
          np.asarray(out_logprobs[i], dtype=np.float32)
          if return_logprobs
          else None
      )
      logits_i = (
          np.asarray(out_logits[i], dtype=np.float32)  # pyrefly: ignore[unsupported-operation]
          if return_logits
          else None
      )
      hit_limit = len(tok_ids) >= max_generation_steps and (
          not tok_ids.size or int(tok_ids[-1]) not in eos_id_set
      )
      responses.append(
          base_sampler_lib.SamplingResponse(
              request_id=req.request_id,
              text=decoded_outputs[i],
              prompt_token_ids=prompt_token_ids,
              token_ids=tok_ids,
              logprobs=log_ps,
              logits=logits_i,
              finish_reason='length' if hit_limit else 'stop',
          )
      )

    if is_sequence:
      return responses
    return responses[0]

  # --- Weight Synchronization & Load Info ---
  def routed_experts_shape(self) -> tuple[int, int] | None:
    """Returns None; VanillaSampler does not capture MoE routed experts."""
    return None

  async def get_transfer_status(self, req_id: str | Any, **kwargs) -> str | Any:
    """Queries status of an ongoing weight transfer or KV-cache migration."""
    del req_id, kwargs
    return 'SUCCESS'

  async def get_load_info(self, **kwargs) -> base_sampler_lib.LoadInfo:
    """Returns best-effort local sampler load information."""
    del kwargs
    return base_sampler_lib.LoadInfo()

  # --- KV-cache Migration ---
  async def migrate_kv_cache(
      self,
      source_server_id: str,
      target_server_id: str,
      token_ids: list[int],
      **kwargs,
  ) -> bool:
    """Triggers Raiden P2P KV-cache transfer across TPU slices."""
    del source_server_id, target_server_id, token_ids, kwargs
    return True
