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

"""Qwen3 model."""

import dataclasses
import enum
from functools import partial
import math
from typing import Tuple

import flax
from flax import nnx
import jax
from jax import numpy as jnp
from jax.experimental.pallas.ops.tpu import megablox
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as splash
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as mask_lib
from jax.experimental.shard_map import shard_map
from jax.interpreters import pxla
import jax.sharding as shd
from jax.sharding import PartitionSpec as P
import jaxtyping
from tunix.common import datatypes
from tunix.generate.mappings import BackendMappingMixin
from tunix.models import gpu_kernels as kernels_lib
from tunix.models import paged_attention
from tunix.models import reference_attention as reference_attention_lib
from tunix.utils import compat
from tunix.utils import env_utils
from tunix.utils import sharding_utils

env_utils.setup_sharding_environment()


K_MASK = -2.3819763e38

MeshType = shd.Mesh | shd.AbstractMesh
LayerCache = dict[str, jaxtyping.Array]
Cache = dict[str, LayerCache]
PagedCache = dict[str, jax.Array]


def round_up_to_base(x: int, base: int, threshold: int | None = None) -> int:
  if threshold is not None and x < threshold:
    return threshold
  return ((x + base - 1) // base) * base


def get_global_input_output_offsets(global_send_sizes, num_ep):
  """Calculates explicit buffer offsets for ragged_all_to_all."""
  global_input_offsets = jnp.concatenate(
      [jnp.zeros((num_ep, 1), dtype=jnp.int32), global_send_sizes[:, :-1]],
      axis=1,
  )
  global_input_offsets = jnp.cumsum(global_input_offsets, axis=1)

  global_output_offsets = jnp.concatenate(
      [jnp.zeros((1, num_ep), dtype=jnp.int32), global_send_sizes[:-1]], axis=0
  )
  global_output_offsets = jnp.cumsum(global_output_offsets, axis=0)
  return global_input_offsets, global_output_offsets


@jax.custom_vjp
def _custom_permute(x, permute_indices):
  return x[permute_indices]


def _custom_permute_fwd(x, permute_indices):
  return _custom_permute(x, permute_indices), permute_indices


def _custom_permute_bwd(res, g):
  permute_indices = res
  unpermute_indices = jnp.argsort(permute_indices)
  return g[unpermute_indices], None


_custom_permute.defvjp(_custom_permute_fwd, _custom_permute_bwd)


class RematConfig(enum.Enum):
  NONE = enum.auto()  # No remat, all activations will be stored in HBM.
  BLOCK = enum.auto()  # Remat the entire attn block.
  DECODER = enum.auto()  # Remat the entire decoder layer (attn + ffw).


class SplashAttentionImpl(enum.Enum):
  """Backend implementation to use for splash (flash) attention.

  JAX: `jax.experimental.pallas.ops.tpu.splash_attention`.
  TOKAMAX: `tokamax._src.ops.splash_attention`.
  """

  JAX = 'jax'
  TOKAMAX = 'tokamax'


def _online_update_width() -> int:
  """Returns the online-softmax KV sub-chunk width for Zero-TIM."""
  if hasattr(paged_attention, 'online_update_width'):
    return paged_attention.online_update_width()
  if jax.default_backend() == 'tpu':
    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=g-import-not-at-top

    return pltpu.get_tpu_info().mxu_column_size
  return 128


def _tokamax_splash_libs():
  """Lazy import for Tokamax splash attention libraries."""
  try:
    from tokamax._src.ops.splash_attention import splash_attention_kernel as tokamax_splash_lib  # pylint: disable=g-import-not-at-top
    from tokamax._src.ops.splash_attention import splash_attention_mask as tokamax_splash_mask_lib  # pylint: disable=g-import-not-at-top
  except ModuleNotFoundError as primary_err:
    if primary_err.name == 'tokamax':
      raise ImportError(
          "The Tokamax splash_attention backend requires the 'tokamax' package."
          ' Install it with `pip install tokamax` or keep the default'
          ' `splash_attention_impl=SplashAttentionImpl.JAX`'
      ) from primary_err
    if not (
        primary_err.name
        and primary_err.name.startswith('tokamax._src.ops.splash_attention')
    ):
      raise
    try:
      from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_kernel as tokamax_splash_lib  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
      from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_mask as tokamax_splash_mask_lib  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
    except ModuleNotFoundError as fallback_err:
      if not (
          fallback_err.name
          and fallback_err.name.startswith('tokamax._src.ops.experimental')
      ):
        raise
      raise ImportError(
          "The Tokamax splash_attention backend requires the 'tokamax' package."
          ' Install it with `pip install tokamax` or keep the default'
          ' `splash_attention_impl=SplashAttentionImpl.JAX`'
      ) from fallback_err
  return tokamax_splash_lib, tokamax_splash_mask_lib


@dataclasses.dataclass(slots=True, frozen=True)
class ShardingConfig:
  """Sharding configuration for Qwen3 model."""

  emb_vd: Tuple[str | None, ...]
  emb_dv: Tuple[str | None, ...]
  q_weight_dnh: Tuple[str | None, ...]
  kv_weight_dnh: Tuple[str | None, ...]
  o_weight_nhd: Tuple[str | None, ...]
  ffw_weight_df: Tuple[str | None, ...]
  ffw_weight_fd: Tuple[str | None, ...]
  rms_norm_weight: Tuple[str | None, ...]
  act_btd: Tuple[str | None, ...]
  act_btf: Tuple[str | None, ...]
  act_btnh: Tuple[str | None, ...]
  exp_weight_edf: Tuple[str | None, ...]
  exp_weight_efd: Tuple[str | None, ...]
  score_weight_d1: Tuple[str | None, ...] | None = None

  @staticmethod
  def get_default_sharding(is_sampling: bool = False, enable_sp: bool = False):
    fsdp = 'fsdp' if not is_sampling else None
    sp = 'sp' if (not is_sampling and enable_sp) else None
    fsdp = (fsdp, sp) if fsdp and sp else fsdp

    return ShardingConfig(
        emb_vd=P('tp', fsdp),  # pyrefly: ignore[bad-argument-type]
        emb_dv=P(fsdp, 'tp'),  # pyrefly: ignore[bad-argument-type]
        q_weight_dnh=P(fsdp, 'tp', None),  # pyrefly: ignore[bad-argument-type]
        kv_weight_dnh=P(fsdp, 'tp', None),  # pyrefly: ignore[bad-argument-type]
        o_weight_nhd=P('tp', None, fsdp),  # pyrefly: ignore[bad-argument-type]
        ffw_weight_df=P(fsdp, 'tp'),  # pyrefly: ignore[bad-argument-type]
        ffw_weight_fd=P('tp', fsdp),  # pyrefly: ignore[bad-argument-type]
        rms_norm_weight=P(  # pyrefly: ignore[bad-argument-type]
            'tp',
        ),
        act_btd=P('fsdp', sp, None if is_sampling else 'tp'),  # pyrefly: ignore[bad-argument-type]
        act_btf=P('fsdp', sp, 'tp'),  # pyrefly: ignore[bad-argument-type]
        act_btnh=P('fsdp', sp, 'tp', None),  # pyrefly: ignore[bad-argument-type]
        score_weight_d1=P(fsdp, None),  # pyrefly: ignore[bad-argument-type]
        exp_weight_edf=P('fsdp', None, 'tp'),  # pyrefly: ignore[bad-argument-type]
        exp_weight_efd=P('fsdp', 'tp', None),  # pyrefly: ignore[bad-argument-type]
    )


@dataclasses.dataclass(slots=True)
class ModelConfig:
  """Configuration for the Qwen3 model."""

  num_layers: int
  vocab_size: int
  embed_dim: int
  hidden_dim: int
  num_heads: int
  head_dim: int
  num_kv_heads: int
  rope_theta: int
  norm_eps: float
  use_tied_embedding: bool = False
  num_experts: int | None = None
  num_experts_per_tok: int | None = None
  shd_config: ShardingConfig = ShardingConfig.get_default_sharding()
  remat_config: RematConfig = RematConfig.NONE
  dtype: jnp.dtype = jnp.float32  # pyrefly: ignore[bad-assignment]
  param_dtype: jnp.dtype = jnp.float32  # pyrefly: ignore[bad-assignment]
  use_flash_attention: bool = False
  flash_attention_block_size: int = 1024
  # Backend implementation for splash (flash) attention when
  # `use_flash_attention` is True.
  splash_attention_impl: SplashAttentionImpl = SplashAttentionImpl.JAX
  # When True, configures Tokamax splash attention for Zero-TIM (matches
  # `block_kv_compute` to the TPU MXU online-softmax update width and sets
  # `fuse_reciprocal=True` so online softmax matches the paged sampler).
  is_zero_tim: bool = False

  def __post_init__(self):
    if self.is_zero_tim and (
        not self.use_flash_attention
        or self.splash_attention_impl != SplashAttentionImpl.TOKAMAX
    ):
      raise ValueError(
          'is_zero_tim=True requires use_flash_attention=True and'
          ' splash_attention_impl=SplashAttentionImpl.TOKAMAX; got'
          f' use_flash_attention={self.use_flash_attention},'
          f' splash_attention_impl={self.splash_attention_impl!r}.'
      )

  @classmethod
  def qwen3_0p6b(cls):  # qwen3-0.6B
    return cls(
        num_layers=28,
        vocab_size=151936,
        embed_dim=1024,
        hidden_dim=3072,
        num_heads=16,
        head_dim=128,
        num_kv_heads=8,
        norm_eps=1e-06,
        rope_theta=1_000_000,
        use_tied_embedding=True,
    )

  qwen3_0p6b_base = qwen3_0p6b  # qwen3-0.6B-base

  @classmethod
  def qwen3_1p7b(cls):  # qwen3-1.7B
    return cls(
        num_layers=28,
        vocab_size=151936,
        embed_dim=2048,
        hidden_dim=6144,
        num_heads=16,
        head_dim=128,
        num_kv_heads=8,
        norm_eps=1e-06,
        rope_theta=1_000_000,
        use_tied_embedding=True,
    )

  qwen3_1p7b_base = qwen3_1p7b  # qwen3-1.7B-base

  @classmethod
  def qwen3_4b(cls):  # qwen3-4B
    return cls(
        num_layers=36,
        vocab_size=151936,
        embed_dim=2560,
        hidden_dim=9728,
        num_heads=32,
        head_dim=128,
        num_kv_heads=8,
        norm_eps=1e-06,
        rope_theta=1_000_000,
        use_tied_embedding=True,
    )

  qwen3_4b_base = qwen3_4b  # qwen3-4B-base

  @classmethod
  def _qwen3_4b_2507(cls):  # Qwen3-4B-Instruct-2507 and Qwen3-4B-Thinking-2507
    return cls(
        num_layers=36,
        vocab_size=151936,
        embed_dim=2560,
        hidden_dim=9728,
        num_heads=32,
        head_dim=128,
        num_kv_heads=8,
        norm_eps=1e-06,
        rope_theta=5_000_000,
        use_tied_embedding=True,
    )

  @classmethod
  def qwen3_4b_instruct_2507(cls):  # Qwen3-4B-Instruct-2507
    return cls._qwen3_4b_2507()

  @classmethod
  def qwen3_4b_thinking_2507(cls):  # Qwen3-4B-Thinking-2507
    return cls._qwen3_4b_2507()

  @classmethod
  def qwen3_8b(cls):  # qwen3-8B
    return cls(
        num_layers=36,
        vocab_size=151936,
        embed_dim=4096,
        hidden_dim=12288,
        num_heads=32,
        head_dim=128,
        num_kv_heads=8,
        norm_eps=1e-06,
        rope_theta=1_000_000,
    )

  qwen3_8b_base = qwen3_8b  # qwen3-8B-base

  @classmethod
  def qwen3_14b(cls):  # qwen3-14B
    return cls(
        num_layers=40,
        vocab_size=151936,
        embed_dim=5120,
        hidden_dim=17408,
        num_heads=40,
        head_dim=128,
        num_kv_heads=8,
        norm_eps=1e-06,
        rope_theta=1_000_000,
    )

  qwen3_14b_base = qwen3_14b  # qwen3-14B-base

  @classmethod
  def qwen3_30b_a3b(cls):  # qwen3-30B-a3b
    return cls(
        num_layers=48,
        vocab_size=151936,
        embed_dim=2048,
        hidden_dim=768,
        num_heads=32,
        head_dim=128,
        num_kv_heads=4,
        norm_eps=1e-06,
        rope_theta=1_000_000,
        num_experts=128,
        num_experts_per_tok=8,
    )

  @classmethod
  def qwen3_32b(cls):  # qwen3-32B
    return cls(
        num_layers=64,
        vocab_size=151936,
        embed_dim=5120,
        hidden_dim=25600,
        num_heads=64,
        head_dim=128,
        num_kv_heads=8,
        norm_eps=1e-06,
        rope_theta=1_000_000,
    )

  @classmethod
  def qwen3p5_35b_a3b(cls):  # Qwen3.5-35B-A3B
    return cls(
        num_layers=40,
        vocab_size=248320,
        embed_dim=2048,
        hidden_dim=512,
        num_heads=16,
        head_dim=256,
        num_kv_heads=2,
        norm_eps=1e-06,
        rope_theta=10_000_000,
        num_experts=256,
        num_experts_per_tok=8,
    )

  @classmethod
  def qwen3p5_397b_a17b(cls):  # Qwen3.5-397B-A17B
    return cls(
        num_layers=60,
        vocab_size=248320,
        embed_dim=4096,
        hidden_dim=1024,
        num_heads=32,
        head_dim=256,
        num_kv_heads=2,
        norm_eps=1e-06,
        rope_theta=10_000_000,
        num_experts=512,
        num_experts_per_tok=10,
    )


def _get_active_mesh() -> shd.Mesh | shd.AbstractMesh:
  try:
    mesh: shd.Mesh | shd.AbstractMesh = shd.get_mesh()
  except ValueError:
    mesh = shd.get_abstract_mesh()
  if mesh.empty:
    mesh = shd.get_abstract_mesh()
  if mesh.empty:
    # TODO(tunix-dev): Remove deprecated physical_mesh fallback once callers
    # migrate to jax.set_mesh and shd.get_abstract_mesh().
    mesh = pxla.thread_resources.env.physical_mesh
  return mesh


# TODO(yatlas): Configure rollout `'dp'` sharding directly via
# `ShardingConfig.get_default_sharding(is_sampling=True)` / `BasePipeline`
# instead of remapping `'fsdp'` -> `'dp'` at activation-sharding time.
def _resolve_activation_spec(
    spec: Tuple[str | None, ...] | P,
    shape: tuple[int, ...],
    mesh: MeshType,
) -> P:
  """Resolves `spec` on `mesh`, adding `'dp'` on axis 0 and checking divisibility."""
  resolved = list(sharding_utils.spec_on_mesh(spec, mesh))  # pyrefly: ignore[bad-argument-type]
  if (
      resolved
      and spec
      and spec[0] is not None
      and 'dp' in mesh.axis_names
      and all(
          'dp' not in (ax if isinstance(ax, tuple) else (ax,))
          for ax in resolved[1:]
      )
  ):
    cur = resolved[0]
    cur_axes = (
        () if cur is None else (cur if isinstance(cur, tuple) else (cur,))
    )
    if 'dp' not in cur_axes:
      combined = tuple(
          ax for ax in mesh.axis_names if ax == 'dp' or ax in cur_axes
      )
      if shape and shape[0] % math.prod(mesh.shape[n] for n in combined) == 0:
        resolved[0] = combined if len(combined) > 1 else combined[0]
      elif (
          shape
          and cur_axes
          and shape[0] % math.prod(mesh.shape[n] for n in cur_axes) != 0
          and shape[0] % mesh.shape['dp'] == 0
      ):
        resolved[0] = 'dp'

  def _divisible_axis(ax, dim):
    if ax is None:
      return None
    names = ax if isinstance(ax, tuple) else (ax,)
    return ax if dim % math.prod(mesh.shape[n] for n in names) == 0 else None

  return P(*(_divisible_axis(ax, dim) for ax, dim in zip(resolved, shape)))


def shard(
    x: jaxtyping.ArrayLike,
    s: Tuple[str | None, ...] | P,
) -> jax.Array:
  """Constrains `x` to `_resolve_activation_spec(s, x.shape, active_mesh)`."""
  active_mesh = _get_active_mesh()
  if active_mesh.empty or jax.devices()[0].platform == 'cpu':
    return jnp.asarray(x)
  x = jnp.asarray(x)
  sharding = shd.NamedSharding(
      active_mesh, _resolve_activation_spec(s, x.shape, active_mesh)
  )
  return jax.lax.with_sharding_constraint(x, sharding)


class Einsum(nnx.Module):
  """Einsum is a convenience module for parameterized tensor multiplication."""

  def __init__(
      self,
      einsum_str: str,
      shape: flax.typing.Shape,
      *,
      rngs: nnx.Rngs,
      sharding: Tuple[str | None, ...],
      dtype: jnp.dtype,
      param_dtype: jnp.dtype,
  ):
    self.einsum_str = einsum_str
    self.shape = shape
    self.dtype = dtype
    self.w = nnx.Param(
        nnx.initializers.glorot_uniform()(
            rngs.params(), shape, dtype=param_dtype
        ),
        sharding=sharding,
    )

  @jax.named_scope('einsum')
  def __call__(self, x: jaxtyping.ArrayLike) -> jaxtyping.Array:
    x = jnp.astype(x, self.dtype)
    w = jnp.astype(self.w.value, self.dtype)
    return jnp.einsum(self.einsum_str, x, w)


class Embedder(nnx.Module):
  """Embedder module."""

  def __init__(
      self,
      vocab_size: int,
      embed_dim: int,
      *,
      rngs: nnx.Rngs,
      shd_config: ShardingConfig = ShardingConfig.get_default_sharding(),
      dtype: jnp.dtype,
      param_dtype: jnp.dtype,
  ):
    self.input_embedding = nnx.Param(
        nnx.initializers.normal(dtype=param_dtype)(
            rngs.params(), (vocab_size, embed_dim)
        ),
        sharding=shd_config.emb_vd,
    )
    self.shd_config = shd_config
    self.dtype = dtype

  @jax.named_scope('embedder_encode')
  def encode(self, x: jaxtyping.ArrayLike) -> jaxtyping.Array:
    x = self.input_embedding[(x,)]
    x = jnp.astype(x, self.dtype)
    x = shard(x, self.shd_config.act_btd)  # pyrefly: ignore[bad-argument-type]
    return x

  @jax.named_scope('embedder_decode')
  def decode(self, x: jaxtyping.ArrayLike) -> jaxtyping.Array:
    x = jnp.astype(x, self.dtype)
    w = jnp.astype(self.input_embedding.value, self.dtype)
    return jnp.dot(x, w.T)


def apply_rope(
    inputs: jaxtyping.Array,  # [B, L]
    positions: jaxtyping.Array,  # [B, L]
    head_dim: int,
    rope_theta: int = 1_000_000,
) -> jaxtyping.Array:
  """Applies RoPE."""
  fraction = 2 * jnp.arange(0, head_dim // 2, dtype=jnp.float32) / head_dim
  timescale = rope_theta**fraction

  sinusoid_inp = (
      positions[..., jnp.newaxis] / timescale[jnp.newaxis, jnp.newaxis, :]
  )
  sinusoid_inp = sinusoid_inp[..., jnp.newaxis, :]
  sin = jnp.sin(sinusoid_inp).astype(inputs.dtype)
  cos = jnp.cos(sinusoid_inp).astype(inputs.dtype)

  first_half, second_half = jnp.split(inputs, 2, axis=-1)
  first_part = first_half * cos - second_half * sin
  second_part = second_half * cos + first_half * sin
  out = jnp.concatenate([first_part, second_part], axis=-1)
  return out.astype(inputs.dtype)


class RMSNorm(nnx.Module):
  """RMSNorm layer."""

  def __init__(
      self,
      dim: int,
      *,
      norm_eps: float = 1e-06,
      rngs: nnx.Rngs,
      shd_config: ShardingConfig = ShardingConfig.get_default_sharding(),
      dtype: jnp.dtype,
      param_dtype: jnp.dtype,
  ):
    self.w = nnx.Param(
        nnx.initializers.ones_init()(
            rngs.params(), dim, param_dtype  # pyrefly: ignore[bad-argument-type]
        ),
        sharding=shd_config.rms_norm_weight,
    )
    self.norm_eps = norm_eps
    self.dtype = dtype

  @jax.named_scope('rms_norm')
  def __call__(self, x: jaxtyping.Array) -> jaxtyping.Array:
    x = jnp.astype(x, jnp.float32)
    rms = jnp.sqrt(jnp.mean(x**2, axis=-1, keepdims=True) + self.norm_eps)
    return jnp.astype(
        jnp.astype(self.w.value, jnp.float32) * (x / rms), self.dtype
    )


class Attention(nnx.Module):
  """Attention module."""

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.shd_config = config.shd_config
    self.q_proj = Einsum(
        einsum_str='BTD,DNH->BTNH',
        shape=(config.embed_dim, config.num_heads, config.head_dim),
        rngs=rngs,
        sharding=self.shd_config.q_weight_dnh,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.k_proj = Einsum(
        einsum_str='BSD,DKH->BSKH',
        shape=(config.embed_dim, config.num_kv_heads, config.head_dim),
        rngs=rngs,
        sharding=self.shd_config.kv_weight_dnh,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.v_proj = Einsum(
        einsum_str='BSD,DKH->BSKH',
        shape=(config.embed_dim, config.num_kv_heads, config.head_dim),
        rngs=rngs,
        sharding=self.shd_config.kv_weight_dnh,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.o_proj = Einsum(
        einsum_str='BTNH,NHD->BTD',
        shape=(config.num_heads, config.head_dim, config.embed_dim),
        rngs=rngs,
        sharding=self.shd_config.o_weight_nhd,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.q_norm = RMSNorm(
        config.head_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=self.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.k_norm = RMSNorm(
        config.head_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=self.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.n_rep = config.num_heads // config.num_kv_heads
    self.scale = self.head_dim**-0.5

  def block(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: jaxtyping.Array | None,
      segment_ids: jaxtyping.Array | None = None,
  ) -> tuple[LayerCache | None, jaxtyping.Array]:
    seq_len = x.shape[1]

    query_proj = self.q_norm(self.q_proj(x))
    key_proj = self.k_norm(self.k_proj(x))
    value_proj = self.v_proj(x)

    query_proj = shard(
        query_proj, self.shd_config.act_btnh  # pyrefly: ignore[bad-argument-type]
    )
    key_proj = shard(
        key_proj, self.shd_config.act_btnh  # pyrefly: ignore[bad-argument-type]
    )
    value_proj = shard(
        value_proj, self.shd_config.act_btnh  # pyrefly: ignore[bad-argument-type]
    )

    query_proj = apply_rope(
        query_proj,
        segment_pos,
        head_dim=self.head_dim,
        rope_theta=self.config.rope_theta,
    )
    key_proj = apply_rope(
        key_proj,
        segment_pos,
        head_dim=self.head_dim,
        rope_theta=self.config.rope_theta,
    )

    if cache is not None:
      end_index = cache['end_index'][0]
      slice_indices = (0, end_index % cache['v'].shape[1], 0, 0)
      value_proj = jax.lax.dynamic_update_slice(
          cache['v'],
          value_proj,
          slice_indices,
      )
      key_proj = jax.lax.dynamic_update_slice(
          cache['k'], key_proj, slice_indices
      )
      cache_value_proj = value_proj
      cache_key_proj = key_proj
    else:
      cache_value_proj = value_proj
      cache_key_proj = key_proj

    b, _, qh, _ = query_proj.shape
    _, _, kh, _ = key_proj.shape

    # NB: flash attention doesn't work for decoding step or non-zero cache
    # offset.
    use_tpu_flash = (
        self.config.use_flash_attention
        and seq_len > 1
        and cache is None
        and jax.default_backend() != 'gpu'
    )
    if self.config.is_zero_tim and (
        not use_tpu_flash
        or self.config.splash_attention_impl != SplashAttentionImpl.TOKAMAX
    ):
      raise ValueError(
          'Zero-TIM requires Tokamax flash attention on a non-GPU backend; got'
          f' backend={jax.default_backend()!r},'
          f' use_flash_attention={self.config.use_flash_attention},'
          f' splash_attention_impl={self.config.splash_attention_impl!r},'
          f' seq_len={seq_len}, cache_is_none={cache is None}.'
      )
    if (
        self.config.use_flash_attention
        and seq_len > 1
        and cache is None
        and jax.default_backend() == 'gpu'
    ):
      qkv = kernels_lib.gpu_flash_attention(
          query_proj,
          key_proj,
          value_proj,
          scale=self.scale,
          is_causal=attn_mask is None,
          mask=attn_mask,
          segment_ids=segment_ids,
          query_sharding_spec=self.shd_config.act_btnh,
      )
    elif use_tpu_flash:
      query_proj = query_proj.transpose(0, 2, 1, 3)
      key_proj = key_proj.transpose(0, 2, 1, 3)
      value_proj = value_proj.transpose(0, 2, 1, 3)

      query_proj = query_proj * self.scale

      (
          mesh,
          shd_b,
          shd_t,
          shd_n,
          shd_h,
          shd_n_kv,
          head_shards,
          q_seq_shards,
      ) = reference_attention_lib.resolve_splash_sharding(
          self.shd_config.act_btnh, b, kh
      )

      bs = self.config.flash_attention_block_size
      if self.config.splash_attention_impl == SplashAttentionImpl.TOKAMAX:
        # Tokamax splash attention takes a single 2D mask (shared across heads),
        # a `SplashConfig` for the tile sizes, and only supports sharding over
        # the query sequence dimension.
        block_kv_compute = bs
        if self.config.is_zero_tim:
          width = _online_update_width()
          if bs % width != 0:
            raise ValueError(
                'Zero-TIM requires flash_attention_block_size to be a multiple'
                f' of online_update_width ({width}); got {bs}.'
            )
          block_kv_compute = width
        tokamax_splash, tokamax_mask_lib = _tokamax_splash_libs()
        tokamax_mask = tokamax_mask_lib.make_causal_mask((seq_len, seq_len))
        splash_config = tokamax_splash.SplashConfig(
            block_q=bs,
            block_kv=bs,
            block_kv_compute=block_kv_compute,
            block_q_dkv=bs,
            block_kv_dkv=bs,
            block_kv_dkv_compute=bs,
            # use_base2 can improve performance but reduce numeric precision.
            use_base2_exp=False,
            fuse_reciprocal=True,
        )
        splash_attn_kernel = tokamax_splash.make_splash_mha(
            tokamax_mask,
            config=splash_config,
            q_seq_shards=q_seq_shards,
        )
        kernel_spec = splash_attn_kernel.manual_sharding_spec(
            shd.NamedSharding(mesh, P(shd_t))
        )
        segment_ids_cls = tokamax_splash.SegmentIds
      else:
        causal_mask = mask_lib.CausalMask((seq_len, seq_len))
        multi_head_mask = mask_lib.MultiHeadMask(
            [causal_mask for _ in range(qh)]
        )

        block_sizes = splash.BlockSizes(
            block_q=bs,
            block_kv=bs,
            block_q_dkv=bs,
            block_kv_dkv=bs,
            block_kv_dkv_compute=bs,
            block_q_dq=bs,
            block_kv_dq=bs,
        )

        splash_attn_kernel = splash.make_splash_mha(
            multi_head_mask,
            block_sizes=block_sizes,
            head_shards=head_shards,
            q_seq_shards=q_seq_shards,
        )
        kernel_spec = splash_attn_kernel.manual_sharding_spec(
            shd.NamedSharding(mesh, P(shd_n, shd_t))
        )
        segment_ids_cls = splash.SegmentIds

      shd_spec = P(shd_b, shd_n, shd_t, shd_h)
      unsharded_seq_kv = P(shd_b, shd_n_kv, None, shd_h)

      effective_segment_ids = reference_attention_lib.extract_token_mask(
          attn_mask, seq_len, segment_ids=segment_ids, dtype=jnp.int32
      )

      # Per-position segment ids let splash suppress cross-segment attention
      # (e.g. real-token to pad-token, or sequence-packing cross-boundary).
      # The pallas splash kernel only accepts a static causal mask kernel-side,
      # so per-batch dynamic padding masks have to flow in via segment_ids.
      if effective_segment_ids is not None:
        seg_spec = P(shd_b, shd_t)
        unsharded_seg_spec = P(shd_b, None)

        @partial(
            shard_map,
            mesh=mesh,
            in_specs=(
                kernel_spec,
                shd_spec,
                unsharded_seq_kv,
                unsharded_seq_kv,
                seg_spec,
                unsharded_seg_spec,
            ),
            out_specs=shd_spec,
            check_rep=False,
        )
        def sharded_splash_attn(
            kernel, q_block, k_block, v_block, q_seg_block, kv_seg_block
        ):
          seg_ids = segment_ids_cls(q=q_seg_block, kv=kv_seg_block)
          return jax.vmap(kernel)(
              q_block, k_block, v_block, segment_ids=seg_ids
          )

        qkv = sharded_splash_attn(
            splash_attn_kernel,
            query_proj,
            key_proj,
            value_proj,
            effective_segment_ids,
            effective_segment_ids,
        )
      else:

        @partial(
            shard_map,
            mesh=mesh,
            in_specs=(
                kernel_spec,
                shd_spec,
                unsharded_seq_kv,
                unsharded_seq_kv,
            ),
            out_specs=shd_spec,
            check_rep=False,
        )
        def sharded_splash_attn(kernel, q_block, k_block, v_block):
          return jax.vmap(kernel)(q_block, k_block, v_block)

        qkv = sharded_splash_attn(
            splash_attn_kernel, query_proj, key_proj, value_proj
        )
      qkv = qkv.transpose(0, 2, 1, 3)
      key_proj = key_proj.transpose(0, 2, 1, 3)
      value_proj = value_proj.transpose(0, 2, 1, 3)
    else:
      qkv = reference_attention_lib.reference_attention(
          query_proj,
          key_proj,
          value_proj,
          scale=self.scale,
          attn_mask=attn_mask,
          segment_ids=segment_ids,
          is_causal=attn_mask is None and cache is None,
          mask_value=K_MASK,
      )

    outputs = self.o_proj(qkv)
    outputs = shard(
        outputs, self.shd_config.act_btd  # pyrefly: ignore[bad-argument-type]
    )

    if cache is not None:
      new_cache = {
          'v': cache_value_proj,
          'k': cache_key_proj,
          'end_index': cache['end_index'] + seq_len,
      }
    else:
      new_cache = None

    return new_cache, outputs

  @jax.named_scope('paged_attention')
  def paged_block(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      kv_cache: jax.Array,
      metadata: paged_attention.PagedAttnMetadata,
      *,
      cache_name: str,
      mesh: MeshType,
  ) -> tuple[jax.Array, jaxtyping.Array]:
    """Attends a ragged batch through the paged KV cache.

    Args:
      x: `[num_groups, tokens_per_group, embed_dim]` the batch's tokens, one row
        per DP group.
      segment_pos: `[num_groups, tokens_per_group]` each token's position in its
        sequence.
      kv_cache: this layer's paged KV cache, in `paged_attention`'s layout.
      metadata: the batch's ragged layout and page tables.
      cache_name: the key of `kv_cache` in `metadata.page_indices`.
      mesh: the mesh to shard the kernel over, by DP group and KV head.

    Returns:
      A tuple of `(updated kv_cache, [num_groups, tokens_per_group, embed_dim]
      output)`.
    """
    num_groups, tokens_per_group, _ = x.shape
    num_tokens = num_groups * tokens_per_group
    head_dim = self.config.head_dim
    num_heads = self.config.num_heads
    num_kv_heads = self.config.num_kv_heads

    query_proj = self.q_norm(self.q_proj(x))
    key_proj = self.k_norm(self.k_proj(x))
    value_proj = self.v_proj(x)

    query_proj = shard(
        query_proj,
        self.shd_config.act_btnh,  # pyrefly: ignore[bad-argument-type]
    )
    key_proj = shard(
        key_proj,
        self.shd_config.act_btnh,  # pyrefly: ignore[bad-argument-type]
    )
    value_proj = shard(
        value_proj,
        self.shd_config.act_btnh,  # pyrefly: ignore[bad-argument-type]
    )

    queries = apply_rope(
        query_proj,
        segment_pos,
        head_dim=head_dim,
        rope_theta=self.config.rope_theta,
    ).reshape(num_tokens, num_heads, head_dim)
    keys = apply_rope(
        key_proj,
        segment_pos,
        head_dim=head_dim,
        rope_theta=self.config.rope_theta,
    ).reshape(num_tokens, num_kv_heads, head_dim)
    values = value_proj.reshape(num_tokens, num_kv_heads, head_dim)

    if self.config.is_zero_tim:
      queries = queries * self.scale
      sm_scale = 1.0
    else:
      sm_scale = self.scale

    attn_output, kv_cache = paged_attention.paged_attention(
        queries,
        keys,
        values,
        kv_cache,
        metadata,
        cache_name=cache_name,
        mesh=mesh,
        sm_scale=sm_scale,
    )

    attn_output = attn_output.reshape(
        num_groups, tokens_per_group, num_heads, head_dim
    )
    outputs = self.o_proj(attn_output)
    outputs = shard(
        outputs,
        self.shd_config.act_btd,  # pyrefly: ignore[bad-argument-type]
    )
    return kv_cache, outputs

  @jax.named_scope('attention')
  def __call__(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: jaxtyping.Array | None,
      segment_ids: jaxtyping.Array | None = None,
  ) -> tuple[LayerCache | None, jaxtyping.Array]:
    if (
        self.config.remat_config == RematConfig.BLOCK
        or self.config.remat_config == RematConfig.BLOCK.value
    ):
      graphdef, state = nnx.split(self)

      def _checkpointed_block(state, *args, **kwargs):
        module = nnx.merge(graphdef, state)
        return module.block(*args, **kwargs)

      return jax.checkpoint(_checkpointed_block)(
          state, x, segment_pos, cache, attn_mask, segment_ids=segment_ids
      )
    else:
      return self.block(
          x, segment_pos, cache, attn_mask, segment_ids=segment_ids
      )

  @property
  def head_dim(self):
    return self.o_proj.shape[1]

  @property
  def num_heads(self):
    return self.q_proj.shape[0]

  @property
  def num_kv_heads(self):
    return self.k_proj.shape[1]


class MoELayer(nnx.Module):
  """Sharded Megablox MoE layer."""

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
  ):
    self.shd_config = config.shd_config
    self.experts_per_tok = config.num_experts_per_tok
    self.num_experts = config.num_experts
    self.router = nnx.Linear(
        in_features=config.embed_dim,
        out_features=config.num_experts,  # pyrefly: ignore[bad-argument-type]
        use_bias=False,
        rngs=rngs,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.gate_proj = nnx.Param(
        nnx.initializers.normal(dtype=config.param_dtype)(
            rngs.params(),
            (config.num_experts, config.embed_dim, config.hidden_dim),
        ),
        sharding=self.shd_config.exp_weight_edf,
    )
    self.up_proj = nnx.Param(
        nnx.initializers.normal(dtype=config.param_dtype)(
            rngs.params(),
            (config.num_experts, config.embed_dim, config.hidden_dim),
        ),
        sharding=self.shd_config.exp_weight_edf,
    )
    self.down_proj = nnx.Param(
        nnx.initializers.normal(dtype=config.param_dtype)(
            rngs.params(),
            (config.num_experts, config.hidden_dim, config.embed_dim),
        ),
        sharding=self.shd_config.exp_weight_efd,
    )
    self.dtype = config.dtype

  def __call__(self, x, use_megablox=True):
    scores = self.router(x).astype(jnp.float32)  # [B,T,E]
    routing_weights, routing_idx = jax.lax.top_k(
        jax.nn.softmax(scores, axis=-1),
        self.experts_per_tok,  # pyrefly: ignore[bad-argument-type]
    )
    routing_weights = (
        routing_weights / jnp.sum(routing_weights, axis=-1, keepdims=True)
    ).astype(self.dtype)

    # TODO(tsbao): Incorporate input mask to filter out tokens that shouldn't be dispatched

    mesh = _get_active_mesh()

    # -------------------------------------------------------------
    # Fallback to Vanilla dense routing if CPU or un-meshed environment
    # -------------------------------------------------------------
    if not use_megablox or mesh.empty or jax.devices()[0].platform == 'cpu':
      dispatch_mask = jax.nn.one_hot(
          routing_idx,
          num_classes=self.num_experts,  # pyrefly: ignore[bad-argument-type]
          dtype=self.dtype,
      )  # [B, T, K, E]
      dispatch_mask = jnp.swapaxes(dispatch_mask, -1, -2)  # [B, T, E, K]
      dispatched_input = jnp.einsum(
          'BTID,BTEK->BTED', x[:, :, None, :], dispatch_mask
      ).astype(self.dtype)

      expert_outputs = []
      for i in range(self.num_experts):  # pyrefly: ignore[bad-argument-type]
        expert_input = dispatched_input[:, :, i, :]
        gate_proj = jnp.astype(self.gate_proj.value[i], self.dtype)
        up_proj = jnp.astype(self.up_proj.value[i], self.dtype)
        activations = nnx.silu(
            jnp.einsum('BTD,DF->BTF', expert_input, gate_proj)
        ) * jnp.einsum('BTD,DF->BTF', expert_input, up_proj)
        down_proj = jnp.astype(self.down_proj.value[i], self.dtype)
        expert_output = jnp.einsum('BTF,FD->BTD', activations, down_proj)
        expert_outputs.append(expert_output)

      stacked_outputs = jnp.stack(expert_outputs, axis=2)  # [B, T, E, D]
      routing_weights = jnp.tile(
          routing_weights[:, :, None, :], (1, 1, self.num_experts, 1)
      )
      routing_weights = dispatch_mask * routing_weights
      return jnp.einsum('BTED,BTEK->BTD', stacked_outputs, routing_weights)

    # -------------------------------------------------------------
    # Distributed Megablox Execution Path
    # -------------------------------------------------------------
    ep_axis = self.shd_config.exp_weight_edf[0]  # Typically 'fsdp' or 'ep'

    # Map global partition specs to local shard_map specs
    shd_act = _resolve_activation_spec(
        self.shd_config.act_btd, x.shape, mesh  # pyrefly: ignore[bad-argument-type]
    )
    # The routing arrays (weights & indices) have shape [B, T, K], lacking the D dim
    shd_routing = P(*shd_act[:-1], None)
    shd_exp_edf = sharding_utils.spec_on_mesh(
        self.shd_config.exp_weight_edf, mesh  # pyrefly: ignore[bad-argument-type]
    )
    shd_exp_efd = sharding_utils.spec_on_mesh(
        self.shd_config.exp_weight_efd, mesh  # pyrefly: ignore[bad-argument-type]
    )

    global_gate_w = self.gate_proj.value.astype(self.dtype)
    global_up_w = self.up_proj.value.astype(self.dtype)
    global_down_w = self.down_proj.value.astype(self.dtype)

    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(
            shd_act,
            shd_routing,
            shd_routing,
            shd_exp_edf,
            shd_exp_edf,
            shd_exp_efd,
        ),
        out_specs=shd_act,
        check_rep=False,
    )
    def sharded_megablox_moe(inputs, weights, indices, gate_w, up_w, down_w):
      act_tp_axis = shd_act[-1]
      weight_tp_axis = shd_exp_efd[1]

      if act_tp_axis is not None:
        inputs = jax.lax.all_gather(
            inputs, axis_name=act_tp_axis, tiled=True, axis=2
        )

      B, T, D_global = inputs.shape

      if ep_axis in mesh.axis_names:
        num_ep = jax.lax.psum(1, axis_name=ep_axis)
        ep_shard_idx = jax.lax.axis_index(ep_axis)
      else:
        num_ep = 1
        ep_shard_idx = 0

      num_local_experts = (
          self.num_experts // num_ep  # pyrefly: ignore[unsupported-operation]
      )

      flat_repeated_inputs = jnp.repeat(
          inputs.reshape(B * T, D_global),
          self.experts_per_tok,  # pyrefly: ignore[bad-argument-type]
          axis=0,
      )
      flat_selected_indices = indices.reshape(-1)

      sort_indices = jnp.argsort(flat_selected_indices)
      unsort_indices = jnp.argsort(sort_indices)

      sorted_inputs = _custom_permute(flat_repeated_inputs, sort_indices)
      sorted_expert_indices = flat_selected_indices[sort_indices]

      group_sizes = jnp.bincount(sorted_expert_indices, length=self.num_experts)

      if num_ep > 1:
        global_group_sizes = jax.lax.all_gather(
            group_sizes, axis_name=ep_axis, tiled=False, axis=0
        )
        global_send_sizes = jnp.sum(
            jnp.reshape(
                global_group_sizes, (num_ep, num_ep, num_local_experts)
            ),
            axis=-1,
            keepdims=False,
        )
        local_send_sizes = global_send_sizes[ep_shard_idx]
        local_recv_sizes = global_send_sizes[:, ep_shard_idx]

        global_in_offsets, global_out_offsets = get_global_input_output_offsets(
            global_send_sizes, num_ep
        )
        local_input_offsets = global_in_offsets[ep_shard_idx]
        local_output_offsets = global_out_offsets[ep_shard_idx]

        output_buffer_size = (
            min(self.experts_per_tok, num_local_experts)  # pyrefly: ignore[bad-specialization]
            * B
            * T
            * num_ep
        )
        output_buffer = jax.lax.empty(
            shape=(output_buffer_size, D_global), dtype=inputs.dtype
        )

        sorted_inputs = jax.lax.ragged_all_to_all(
            sorted_inputs,
            output_buffer,
            local_input_offsets,
            local_send_sizes,
            local_output_offsets,
            local_recv_sizes,
            axis_name=ep_axis,
            axis_index_groups=None,
        )

        group_start_idx = ep_shard_idx * num_local_experts
        local_expert_group_sizes = jax.lax.dynamic_slice_in_dim(
            global_group_sizes, group_start_idx, num_local_experts, axis=1
        )
        local_group_sizes = jnp.sum(local_expert_group_sizes, axis=0)

        flat_local_expert_group_sizes = local_expert_group_sizes.reshape(-1)
        local_expert_indices = jnp.mod(
            jnp.arange(flat_local_expert_group_sizes.shape[0]),
            num_local_experts,
        )
        local_expert_indices = jnp.repeat(
            local_expert_indices,
            flat_local_expert_group_sizes,
            total_repeat_length=sorted_inputs.shape[0],
        )

        local_expert_sort_indices = jnp.argsort(local_expert_indices)
        sorted_inputs = _custom_permute(
            sorted_inputs, local_expert_sort_indices
        )
      else:
        local_group_sizes = group_sizes
        local_expert_sort_indices = jnp.arange(sorted_inputs.shape[0])

      if jax.default_backend() == 'gpu':
        projected = kernels_lib.gpu_ragged_dot(
            sorted_inputs,
            gate_w,
            group_sizes=local_group_sizes,
            preferred_element_type=inputs.dtype,
        )
        middle = jax.nn.silu(projected) * kernels_lib.gpu_ragged_dot(
            sorted_inputs,
            up_w,
            group_sizes=local_group_sizes,
            preferred_element_type=inputs.dtype,
        )
        sorted_outputs = kernels_lib.gpu_ragged_dot(
            middle,
            down_w,
            group_sizes=local_group_sizes,
            preferred_element_type=inputs.dtype,
        )
      else:
        m, k_dim = sorted_inputs.shape
        n = gate_w.shape[-1]
        ffn0_tiling = (
            round_up_to_base(min(128, m), base=8, threshold=8),
            round_up_to_base(min(128, k_dim), base=128, threshold=128),
            round_up_to_base(min(128, n), base=128, threshold=128),
        )
        ffn1_tiling = (ffn0_tiling[0], ffn0_tiling[2], ffn0_tiling[1])

        projected = megablox.gmm(
            sorted_inputs,
            gate_w,
            group_sizes=local_group_sizes,
            tiling=ffn0_tiling,
            preferred_element_type=inputs.dtype,
        )
        middle = jax.nn.silu(projected) * megablox.gmm(
            sorted_inputs,
            up_w,
            group_sizes=local_group_sizes,
            tiling=ffn0_tiling,
            preferred_element_type=inputs.dtype,
        )
        sorted_outputs = megablox.gmm(
            middle,
            down_w,
            group_sizes=local_group_sizes,
            tiling=ffn1_tiling,
            preferred_element_type=inputs.dtype,
        )

      if num_ep > 1:
        sorted_outputs = _custom_permute(
            sorted_outputs, jnp.argsort(local_expert_sort_indices)
        )

        global_in_offsets, global_out_offsets = get_global_input_output_offsets(
            global_send_sizes.T, num_ep  # pylint: disable=undefined-variable  # pyrefly: ignore[unbound-name]
        )
        local_send_sizes, local_recv_sizes = local_recv_sizes, local_send_sizes  # pylint: disable=undefined-variable  # pyrefly: ignore[unbound-name]

        output_buffer = jax.lax.empty(
            shape=(B * T * self.experts_per_tok, D_global), dtype=inputs.dtype
        )
        sorted_outputs = jax.lax.ragged_all_to_all(
            sorted_outputs,
            output_buffer,
            global_in_offsets[ep_shard_idx],
            local_send_sizes,
            global_out_offsets[ep_shard_idx],
            local_recv_sizes,
            axis_name=ep_axis,
            axis_index_groups=None,
        )

      outputs = _custom_permute(sorted_outputs, unsort_indices)
      outputs = outputs.reshape(B, T, self.experts_per_tok, D_global).transpose(
          0, 1, 3, 2
      )

      final_output = jnp.einsum('btdk,btk->btd', outputs, weights)

      if weight_tp_axis is not None:
        if act_tp_axis == weight_tp_axis:
          final_output = jax.lax.psum_scatter(
              final_output,
              axis_name=weight_tp_axis,
              scatter_dimension=2,
              tiled=True,
          )
        else:
          final_output = jax.lax.psum(final_output, axis_name=weight_tp_axis)

      return final_output

    return sharded_megablox_moe(
        x,
        routing_weights,
        routing_idx,
        global_gate_w,
        global_up_w,
        global_down_w,
    )


class MLP(nnx.Module):
  """MLP module."""

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.shd_config = config.shd_config
    self.gate_proj = nnx.Linear(
        in_features=config.embed_dim,
        out_features=config.hidden_dim,
        use_bias=False,
        rngs=rngs,
        kernel_init=nnx.with_partitioning(
            nnx.initializers.zeros_init(),
            self.shd_config.ffw_weight_df,
        ),
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.up_proj = nnx.Linear(
        in_features=config.embed_dim,
        out_features=config.hidden_dim,
        use_bias=False,
        rngs=rngs,
        kernel_init=nnx.with_partitioning(
            nnx.initializers.zeros_init(),
            self.shd_config.ffw_weight_df,
        ),
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.down_proj = nnx.Linear(
        in_features=config.hidden_dim,
        out_features=config.embed_dim,
        use_bias=False,
        rngs=rngs,
        kernel_init=nnx.with_partitioning(
            nnx.initializers.zeros_init(), self.shd_config.ffw_weight_fd
        ),
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )

  def block(
      self,
      x: jaxtyping.Array,
  ) -> jaxtyping.Array:
    activations = nnx.silu(self.gate_proj(x)) * self.up_proj(x)
    activations = shard(
        activations,
        self.shd_config.act_btf,  # pyrefly: ignore[bad-argument-type]
    )
    outputs = self.down_proj(activations)
    return outputs

  @jax.named_scope('feed_forward')
  def __call__(self, x: jaxtyping.ArrayLike) -> jaxtyping.Array:
    if (
        self.config.remat_config == RematConfig.BLOCK
        or self.config.remat_config == RematConfig.BLOCK.value
    ):
      graphdef, state = nnx.split(self)

      def _checkpointed_block(state, *args, **kwargs):
        module = nnx.merge(graphdef, state)
        return module.block(*args, **kwargs)

      return jax.checkpoint(_checkpointed_block)(state, x)
    else:
      return self.block(x)  # pyrefly: ignore[bad-argument-type]


class DecoderLayer(nnx.Module):
  """DecoderLayer."""

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.input_layernorm = RMSNorm(
        config.embed_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=config.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.attn = Attention(
        config=config,
        rngs=rngs,
    )
    self.post_attention_layernorm = RMSNorm(
        config.embed_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=config.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    if config.num_experts is None:
      self.mlp = MLP(
          config=config,
          rngs=rngs,
      )
    else:
      self.mlp = MoELayer(
          config=config,
          rngs=rngs,
      )

  def _post_attention(
      self,
      x: jaxtyping.Array,
      attn_output: jaxtyping.Array,
  ) -> jaxtyping.Array:
    """Applies the residual connections, post-attention norm, and FFW/MoE."""
    attn_output = attn_output + x
    residual = attn_output
    attn_output = self.post_attention_layernorm(attn_output)
    outputs = self.mlp(attn_output)
    return residual + outputs

  def block(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: jaxtyping.Array | None = None,
      segment_ids: jaxtyping.Array | None = None,
  ) -> tuple[LayerCache | None, jaxtyping.Array]:
    inputs_normalized = self.input_layernorm(x)
    cache, attn_output = self.attn(
        inputs_normalized,
        segment_pos,
        cache,
        attn_mask,
        segment_ids=segment_ids,
    )
    return cache, self._post_attention(x, attn_output)

  def paged_block(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      kv_cache: jax.Array,
      metadata: paged_attention.PagedAttnMetadata,
      *,
      cache_name: str,
      mesh: MeshType,
  ) -> tuple[jax.Array, jaxtyping.Array]:
    """Runs the layer over a ragged batch; see `Attention.paged_block`."""
    kv_cache, attn_output = self.attn.paged_block(
        self.input_layernorm(x),
        segment_pos,
        kv_cache,
        metadata,
        cache_name=cache_name,
        mesh=mesh,
    )
    return kv_cache, self._post_attention(x, attn_output)

  def __call__(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: jaxtyping.Array | None = None,
      segment_ids: jaxtyping.Array | None = None,
  ) -> tuple[LayerCache | None, jaxtyping.Array]:
    if (
        self.config.remat_config == RematConfig.DECODER
        or self.config.remat_config == RematConfig.DECODER.value
    ):
      graphdef, state = nnx.split(self)

      def _checkpointed_block(state, *args, **kwargs):
        module = nnx.merge(graphdef, state)
        return module.block(*args, **kwargs)

      return jax.checkpoint(_checkpointed_block)(
          state, x, segment_pos, cache, attn_mask, segment_ids=segment_ids
      )
    else:
      return self.block(
          x, segment_pos, cache, attn_mask, segment_ids=segment_ids
      )


class Qwen3(BackendMappingMixin, nnx.Module):
  """Qwen3 model."""

  BACKEND_PACKAGE_PATH = __name__

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.embedder = Embedder(
        vocab_size=config.vocab_size,
        embed_dim=config.embed_dim,
        rngs=rngs,
        shd_config=self.config.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.layers = compat.ModuleList([
        DecoderLayer(config=config, rngs=rngs) for _ in range(config.num_layers)
    ])
    self.final_norm = RMSNorm(
        config.embed_dim,
        rngs=rngs,
        norm_eps=config.norm_eps,
        shd_config=self.config.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    if not config.use_tied_embedding:
      self.lm_head = Einsum(
          einsum_str='BTD,DV->BTV',
          shape=(config.embed_dim, config.vocab_size),
          rngs=rngs,
          sharding=self.config.shd_config.emb_dv,
          dtype=config.dtype,
          param_dtype=config.param_dtype,
      )

  def init_cache(
      self, batch_size: int, cache_size: int, dtype: jnp.dtype
  ) -> Cache:
    """Initializes the cache for the model."""
    config = self.config
    shape = (batch_size, cache_size, config.num_kv_heads, config.head_dim)
    # Jax array is immutable, so updates to each layer creates new arrays.
    return {
        f'layer_{i}': {
            'k': jnp.zeros(shape, dtype=config.dtype),
            'v': jnp.zeros(shape, dtype=config.dtype),
            'end_index': jnp.zeros((batch_size,), dtype=jnp.int32),
        }
        for i in range(config.num_layers)
    }

  def __call__(
      self,
      input_tokens: jaxtyping.Array,  # [B, L]
      positions: jaxtyping.Array,  # [B, L]
      cache: Cache | PagedCache | None = None,  # (sequence length L')
      attention_mask: jaxtyping.Array | None = None,  # [B, L, L']
      output_hidden_states: bool = False,
      segment_ids: jaxtyping.Array | None = None,  # [B, L]
      skip_lm_head: bool = False,
      *,
      metadata: paged_attention.PagedAttnMetadata | None = None,
      mesh: MeshType | None = None,
      logits_idxs: jaxtyping.Array | None = None,
  ) -> tuple[jaxtyping.Array, Cache | PagedCache | None]:
    """Qwen3 model.

    Args:
      input_tokens: input sequence of tokens.
      positions: input absolute positions.
      cache: Attention KV cache (`Cache` or `PagedCache`) or None.
      attention_mask: transformer input mask (dense path only).
      output_hidden_states: whether to output the hidden states (dense path
        only).
      segment_ids: optional per-position segment identifiers, [B, L]. Used by
        flash attention to suppress cross-segment attention (e.g. real-token to
        pad-token, or sequence-packing across document boundaries). Pass a 1/0
        mask to skip pad positions; pass increasing integer ids per packed
        document for sequence packing.
      skip_lm_head: whether to skip the final lm head (dense path only).
      metadata: optional paged-attention metadata; routes execution through
        `_paged_call`.
      mesh: device mesh to shard paged attention over when `metadata` is set.
      logits_idxs: optional `[num_groups, logits_per_group]` indices of tokens
        to compute logits for when `metadata` is set.

    Returns:
      predicted_logits, new_cache

      predicted_logits: output logits predicted by the model.
      new_cache: updated cache if the input cache is not None, None elsewhere.
    """
    if metadata is not None:
      if (
          attention_mask is not None
          or segment_ids is not None
          or output_hidden_states
          or skip_lm_head
      ):
        raise ValueError(
            '`attention_mask`, `segment_ids`, `output_hidden_states`, and'
            ' `skip_lm_head` are not supported with `metadata`.'
        )
      if cache is None or mesh is None:
        raise ValueError('`metadata` requires `cache` and `mesh`.')
      paged_cache: PagedCache = {}
      for k, v in cache.items():
        if not isinstance(v, jax.Array):
          raise TypeError(
              '`metadata` requires a `PagedCache` (`dict[str, jax.Array]`).'
          )
        paged_cache[k] = v
      return self._paged_call(
          input_tokens, positions, paged_cache, metadata, mesh, logits_idxs
      )

    if logits_idxs is not None or mesh is not None:
      raise ValueError('`logits_idxs` and `mesh` require `metadata`.')
    if cache is not None and not all(
        isinstance(v, dict) for v in cache.values()
    ):
      raise TypeError(
          'Without `metadata`, `cache` must be a `Cache`'
          ' (`dict[str, LayerCache]`).'
      )
    if attention_mask is None and cache is not None:
      raise ValueError(
          'Without `metadata`, `attention_mask` is required when `cache` is'
          ' provided.'
      )

    new_cache: Cache | None = None if cache is None else {}
    x = self.embedder.encode(input_tokens)

    for i, layer in enumerate(self.layers):
      layer_name = f'layer_{i}'
      layer_cache = cache[layer_name] if cache else None
      assert layer_cache is None or isinstance(layer_cache, dict)
      updated_layer_cache, x = layer(
          x,
          positions,
          layer_cache,
          attention_mask,
          segment_ids=segment_ids,
      )
      if new_cache is not None and updated_layer_cache is not None:
        new_cache[layer_name] = updated_layer_cache

    x = self.final_norm(x)
    if output_hidden_states:
      self.sow(nnx.Intermediate, 'all_hidden_states', x)

    if skip_lm_head:
      return x, new_cache

    logits = self.compute_final_logits(x)

    return logits, new_cache

  def _paged_call(
      self,
      tokens: jaxtyping.Array,
      positions: jaxtyping.Array,
      cache: PagedCache,
      metadata: paged_attention.PagedAttnMetadata,
      mesh: MeshType,
      logits_idxs: jaxtyping.Array | None = None,
  ) -> tuple[jaxtyping.Array, PagedCache]:
    """Runs a ragged batch through the paged KV cache.

    Args:
      tokens: `[num_groups, tokens_per_group]` each DP group's padded ragged
        tokens.
      positions: `[num_groups, tokens_per_group]` each token's position in its
        sequence.
      cache: the paged KV caches, keyed by `cache_geometries` name.
      metadata: the batch's ragged layout and page tables.
      mesh: the mesh to shard attention over.
      logits_idxs: `[num_groups, logits_per_group]` per-group token indices to
        compute logits for, or None for every token.

    Returns:
      A tuple of (`[num_logits, vocab_size]` logits, updated cache).
    """
    x = self.embedder.encode(tokens)
    updated_cache = dict(cache)
    for i, layer in enumerate(self.layers):
      cache_name = f'layer_{i}'
      updated_cache[cache_name], x = layer.paged_block(
          x,
          positions,
          updated_cache[cache_name],
          metadata,
          cache_name=cache_name,
          mesh=mesh,
      )

    if logits_idxs is not None:
      x = jnp.take_along_axis(x, logits_idxs[..., None], axis=1)
    logits = self.compute_final_logits(self.final_norm(x))
    return logits.reshape(-1, logits.shape[-1]), updated_cache

  @property
  def num_embed(self) -> int:
    """Returns the vocabulary size for paged rollout engines."""
    return self.config.vocab_size

  def cache_geometries(self) -> dict[str, datatypes.CacheGeometry]:
    """Returns the geometry of each layer's paged KV cache."""
    geometry = datatypes.CacheGeometry(
        num_kv_heads=self.config.num_kv_heads,
        head_dim=self.config.head_dim,
    )
    return {f'layer_{i}': geometry for i in range(self.config.num_layers)}

  def compute_final_logits(
      self,
      x: jaxtyping.Array,
  ) -> jaxtyping.Array:
    """Computes the final logits from the model output."""
    if self.config.use_tied_embedding:
      logits = self.embedder.decode(x)
    else:
      logits = self.lm_head(x)
    return jnp.astype(logits, jnp.float32)

  def get_model_input(self):
    """Returns a dummy model input for the transformer.

    This dummy input has a batch size compatible with FSDP sharding on a
    2-device axis.
    """
    dummy_batch_size = 2
    dummy_seq_len = 1
    return {
        'input_tokens': jnp.ones(
            (dummy_batch_size, dummy_seq_len), dtype=jnp.int32
        ),
        'positions': jnp.ones(
            (dummy_batch_size, dummy_seq_len), dtype=jnp.int32
        ),
        'cache': None,
        'attention_mask': jnp.ones(
            (dummy_batch_size, 1, dummy_seq_len), dtype=jnp.bool
        ),
    }
