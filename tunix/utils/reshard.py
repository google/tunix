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

"""Resharding functions."""

from concurrent import futures
import functools
# Keep this import for google internal usage.
import math  # pylint: disable=unused-import
import os
import threading
import time
from typing import Any, Callable

from absl import logging
import jax
import jaxtyping
from flax import nnx
from tunix.utils import sharding_utils


def _get_pytree_mesh_info(tree: jaxtyping.PyTree) -> jax.sharding.Mesh | None:
  """Returns the mesh info for the pytree."""
  mesh_info = set()

  def _collect(leaf: jaxtyping.PyTree):
    if isinstance(leaf, jax.Array) and getattr(leaf, 'sharding', None):
      if isinstance(leaf.sharding, jax.sharding.NamedSharding):
        mesh_info.add(leaf.sharding.mesh)
    return leaf

  jax.tree_util.tree_map(_collect, tree)
  if len(mesh_info) > 1:
    raise ValueError(
        f'All leaves of the pytree must have the same mesh. Found: {mesh_info}'
    )
  return mesh_info.pop() if mesh_info else None

# TODO(tsbao): move this to util
def callback_on_ready(
    x: jaxtyping.PyTree,
    success: Callable[[], None],
    failure: Callable[[Exception], None],
):
  """Callback to invoke when the Jax array is ready."""
  fut = futures.Future()

  def callback(f):
    e = f.exception()
    if e is None:
      success()
    else:
      failure(e)

  fut.add_done_callback(callback)

  def wait():
    try:
      jax.block_until_ready(x)
    except Exception as e:  # pylint: disable=broad-exception-caught
      fut.set_exception(e)
    else:
      fut.set_result(x)

  threading.Thread(target=wait).start()


#


_PATHWAYS_JIT_CACHE_MAXSIZE = 32
_PATHWAYS_JIT_RESHARD_CACHE: dict[Any, Callable[[Any], Any]] = {}


def _use_on_device_jit_reshard() -> bool:
  """Returns True when Pathways should use cached on-device jax.jit resharding.

  Pathways experimental sidechannel resharding targets TPU v5p+ primitives. On
  Cloud TPU v4 (or when TUNIX_PATHWAYS_JIT_RESHARD=1 is set), an identity
  jax.jit with out_shardings reshards directly across TPU HBM/ICI/DCN without
  staging full model weights through driver host memory.
  """
  env_override = os.getenv('TUNIX_PATHWAYS_JIT_RESHARD', '').strip().lower()
  if env_override in ('1', 'true', 'yes'):
    return True
  if env_override in ('0', 'false', 'no'):
    return False
  try:
    return any(
        'TPU v4' in getattr(dev, 'device_kind', '') for dev in jax.devices()
    )
  except Exception:  # pylint: disable=broad-exception-caught
    return False


def _make_jit_reshard_cache_key(
    sharding: Any,
    donate: bool,
) -> Any:
  """Builds a hashable cache key for a target sharding pytree."""
  treedef = jax.tree_util.tree_structure(sharding)
  leaves = tuple(jax.tree_util.tree_leaves(sharding))
  return (treedef, leaves, donate)


def _get_on_device_jit_reshard_fn(
    *,
    cache_resharding_plans: bool,
    donate: bool,
) -> Callable[[Any, Any], Any]:
  """Returns an on-device jax.jit reshard function safe for Cloud TPU v4."""

  def reshard_fn(
      x: Any,
      sharding: jax.sharding.Sharding | Any,
  ):
    fn = None
    key = None
    if cache_resharding_plans:
      try:
        key = _make_jit_reshard_cache_key(sharding, donate)
        fn = _PATHWAYS_JIT_RESHARD_CACHE.get(key)
      except TypeError:
        key = None
    if fn is None:
      donate_argnums = (0,) if donate else ()
      fn = jax.jit(
          lambda s: s,
          out_shardings=sharding,
          donate_argnums=donate_argnums,
      )
      if cache_resharding_plans and key is not None:
        if len(_PATHWAYS_JIT_RESHARD_CACHE) >= _PATHWAYS_JIT_CACHE_MAXSIZE:
          _PATHWAYS_JIT_RESHARD_CACHE.pop(
              next(iter(_PATHWAYS_JIT_RESHARD_CACHE))
          )
        _PATHWAYS_JIT_RESHARD_CACHE[key] = fn
    return fn(x)

  return reshard_fn


def _get_reshard_fn_pathwaysutils(
    *,
    cache_resharding_plans: bool,
    donate: bool,
    use_experimental_pre_reshard: bool,
):
  """Returns a reshard function using pathwaysutils (or jax.jit on TPU v4).

  Args:
    cache_resharding_plans: Whether to cache resharding plans.
    donate: Whether to donate the input buffer.
    use_experimental_pre_reshard: Whether to use experimental pre-reshard.

  Returns:
    A reshard function.
  """
  if 'proxy' in os.getenv('JAX_PLATFORMS', '') and _use_on_device_jit_reshard():
    logging.info(
        'Using cached on-device jax.jit Pathways resharding (Cloud TPU v4 /'
        ' TUNIX_PATHWAYS_JIT_RESHARD).'
    )
    return _get_on_device_jit_reshard_fn(
        cache_resharding_plans=cache_resharding_plans,
        donate=donate,
    )

  # This import is expected to fail sometimes internally if pathwaysutils is
  # not linked to the binary.
  try:
    from pathwaysutils.experimental import reshard as experimental_reshard  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
  except ImportError:
    logging.info(
        'Cannot import PathwaysUtils and experimental reshard API.'
    )
    raise
  else:
    if 'proxy' not in os.getenv('JAX_PLATFORMS', ''):
      raise EnvironmentError(
          'Pathways proxy is not available. Make sure you have enabled Pathways'
          ' proxy as jax backend, e.g. os.environ["JAX_PLATFORMS"] = "proxy".'
      )

    def reshard_fn(
        x: Any,
        sharding: jax.sharding.Sharding | Any,
    ):
      if use_experimental_pre_reshard:
        in_sharding = jax.tree_util.tree_map(
            lambda x: x.sharding,
            x,
        )
        return (
            experimental_reshard.sidechannel_reshard_with_intermediate_sharding(
                x,
                in_sharding,
                sharding,
                donate=donate,
                cache_resharding_plans=cache_resharding_plans,
            )
        )
      else:
        return experimental_reshard.reshard(
            x,
            sharding,
            donate=donate,
            may_alias=None,
            cache_resharding_plans=cache_resharding_plans,
        )

  return reshard_fn


def _get_reshard_fn_jax_device_put(
    *,
    donate: bool,
    cache_resharding_plans: bool = False,  # pylint: disable=unused-argument
    use_experimental_pre_reshard: bool = False,  # pylint: disable=unused-argument
):
  return functools.partial(
      jax.device_put,
      donate=donate,
  )


def _get_reshard_fn(
    cache_resharding_plans: bool,
    donate: bool,
    use_experimental_pre_reshard: bool,
    get_reshard_fns: list[Callable[..., Any]],
):
  """Returns a reshard function.

  Args:
    cache_resharding_plans: Whether to cache resharding plans.
    donate: Whether to donate the input buffer.
    use_experimental_pre_reshard: Whether to use experimental pre-reshard.
    get_reshard_fns: A list of reshard functions to try to use.

  Returns:
    A reshard function.
  """
  for get_reshard_fn in get_reshard_fns:
    try:
      reshard_fn = get_reshard_fn(
          cache_resharding_plans=cache_resharding_plans,
          donate=donate,
          use_experimental_pre_reshard=use_experimental_pre_reshard,
      )
    except (ImportError, EnvironmentError):
      logging.debug('Could not support {get_reshard_fn=}.', exc_info=True)
    else:
      return reshard_fn

  raise ValueError('Could not find a reshard function from {get_reshard_fns=}.')

def reshard_pytree(
    source: jaxtyping.PyTree,
    target: jaxtyping.PyTree,
    cache_plan: bool = True,
    donate_input: bool = False,
    use_experimental_pre_reshard: bool = True,
) -> jaxtyping.PyTree:
  """Reshard input pytree from source sharding and mesh to target sharding and mesh.

  From source to target, both the sharding and mesh can be different.

  Args:
    source: The input source pytree to reshard.
    target: The target pytree to reshard to. Contains target mesh and named
      sharding information. This can be a pytree containing jax.Array or
      jax.sharding.NamedSharding.
    cache_plan: Whether to cache the resharding plan. This can largely speed up
      the resharding process. Turn off with caution.
    donate_input: Whether to donate the input (source) to the reshard.
    use_experimental_pre_reshard: Whether to use the experimental pre-reshard
      API.

  Returns:
    The resharded pytree.
  """

  def _get_dst_sharding(x):
    if isinstance(
        x, jax.sharding.NamedSharding | jax.sharding.SingleDeviceSharding
    ):
      return x
    else:
      return jax.sharding.NamedSharding(
          x.sharding.mesh,
          x.sharding.spec,
          memory_kind=x.sharding.memory_kind,
      )

  dst_shardings = jax.tree_util.tree_map(
      _get_dst_sharding,
      target,
  )

  reshard_fn = _get_reshard_fn(
      cache_resharding_plans=cache_plan,
      donate=donate_input,
      use_experimental_pre_reshard=use_experimental_pre_reshard,
      get_reshard_fns=[
          #
          _get_reshard_fn_pathwaysutils,
          _get_reshard_fn_jax_device_put,
      ],
  )

  start = time.time()
  def _is_prng_key(x):
    """Check if an array is a JAX PRNG key."""
    return hasattr(x, 'dtype') and jax.dtypes.issubdtype(
        x.dtype, jax.dtypes.prng_key
    )

  impl_tree = jax.tree.map(
      lambda x: jax.random.key_impl(x) if _is_prng_key(x) else None,
      source,
  )
  unwrapped_tree = jax.tree.map(
      lambda x: jax.random.key_data(x) if _is_prng_key(x) else x,
      source,
  )

  resharded_tree = reshard_fn(
      unwrapped_tree,
      dst_shardings,
  )

  resharded_array = jax.tree.map(
      lambda val, impl: (
          jax.random.wrap_key_data(val, impl=impl) if impl is not None else val
      ),
      resharded_tree,
      impl_tree,
  )

  callback_on_ready(
      resharded_array,
      lambda: logging.info('Reshard finished in %.2fs', time.time() - start),
      lambda e: logging.error(
          'Reshard failed in %.2fs: %s', time.time() - start, e
      ),
  )
  return resharded_array


def get_shardings_on_mesh(
    state: jaxtyping.PyTree, mesh: jax.sharding.Mesh, memory_kind: str
) -> jaxtyping.PyTree:
  """Returns each variable's partition spec in `state` as a sharding on `mesh`.

  Axes that `mesh` does not have are replicated; see
  `sharding_utils.spec_on_mesh`.

  Args:
    state: The variables to shard.
    mesh: The mesh to shard them on.
    memory_kind: The memory kind to place them in.
  """
  return jax.tree.map(
      lambda spec: jax.sharding.NamedSharding(
          mesh,
          sharding_utils.spec_on_mesh(spec, mesh),
          memory_kind=memory_kind,
      ),
      nnx.get_partition_spec(state),
  )


def delete_unaliased(arrays: jaxtyping.PyTree, keep: jaxtyping.PyTree) -> None:
  """Deletes the buffers of `arrays` that no array in `keep` shares.

  Donation is a hint that backends may ignore, and a reshard may reuse a buffer
  of its input, e.g. a CPU shard of a replicated array.

  Args:
    arrays: The arrays to delete.
    keep: The arrays whose buffers must stay alive.
  """
  try:
    kept_buffers: set[int] = set()
    for x in jax.tree.leaves(keep):
      for shard in x.addressable_shards:
        kept_buffers.add(shard.data.unsafe_buffer_pointer())
    for x in jax.tree.leaves(arrays):
      if x.is_deleted():
        continue
      if any(
          shard.data.unsafe_buffer_pointer() in kept_buffers
          for shard in x.addressable_shards
      ):
        continue
      x.delete()
  except jax.errors.JaxRuntimeError as e:
    if 'PjRt-compatible backend only' in str(e):
      return
    raise


def reshard_in_place(
    source: jaxtyping.PyTree, target: jaxtyping.PyTree
) -> jaxtyping.PyTree:
  """Reshards `source` to the `target` shardings, freeing the buffers of `source`.

  Args:
    source: The arrays to reshard. Their buffers are freed, except those the
      result reuses.
    target: The sharding of each resharded array.

  Returns:
    The resharded arrays.
  """
  resharded = reshard_pytree(source, target, donate_input=True)
  jax.block_until_ready(resharded)
  delete_unaliased(source, keep=resharded)
  return resharded


def reshard_model_to_mesh(model: nnx.Module, mesh: jax.sharding.Mesh):
  """Reshard the lora model if the mesh is specified and the lora model mesh is not the same as the input mesh."""
  model_mesh = _get_pytree_mesh_info(nnx.state(model))
  if mesh is not None and model_mesh != mesh:
    with mesh:
      graph_def, state = nnx.split(model)
      default_memory_kind = jax.devices()[0].default_memory().kind
      dst_shardings = jax.tree_util.tree_map(
          lambda x: jax.sharding.NamedSharding(
              mesh,
              x,
              memory_kind=default_memory_kind,
          ),
          nnx.get_partition_spec(state),
      )
      model = nnx.merge(graph_def, reshard_pytree(state, dst_shardings))
  return model
