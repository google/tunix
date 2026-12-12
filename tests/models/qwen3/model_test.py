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

"""Focused Qwen3 forward tests."""

import dataclasses
import os
import threading
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
from jax.interpreters import pxla
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np
from tunix.common import datatypes
from tunix.experimental.generate import configs as generate_configs
from tunix.experimental.generate import kv_cache_manager
from tunix.experimental.generate import testing_utils
from tunix.models import paged_attention
from tunix.models.qwen3 import model as qwen3_model


def _make_randomized_qwen3(
    *,
    num_layers: int = 2,
    num_kv_heads: int = 2,
    use_tied_embedding: bool = True,
    num_experts: int | None = None,
    num_experts_per_tok: int | None = None,
    shd_config: qwen3_model.ShardingConfig | None = None,
    seed: int = 0,
) -> qwen3_model.Qwen3:
  config = qwen3_model.ModelConfig(
      num_layers=num_layers,
      vocab_size=64,
      embed_dim=32,
      hidden_dim=64,
      num_heads=4,
      head_dim=16,
      num_kv_heads=num_kv_heads,
      rope_theta=5_000_000,
      norm_eps=1e-6,
      use_tied_embedding=use_tied_embedding,
      num_experts=num_experts,
      num_experts_per_tok=num_experts_per_tok,
      use_flash_attention=False,
      shd_config=(
          shd_config
          if shd_config is not None
          else qwen3_model.ShardingConfig.get_default_sharding()
      ),
  )
  model = qwen3_model.Qwen3(config, rngs=nnx.Rngs(seed))
  state = nnx.state(model, nnx.Param)
  leaves, treedef = jax.tree.flatten(state)
  keys = jax.random.split(jax.random.PRNGKey(seed + 1), len(leaves))
  nnx.update(
      model,
      jax.tree.unflatten(
          treedef,
          [
              0.1 * jax.random.normal(k, x.shape, x.dtype)
              for k, x in zip(keys, leaves, strict=True)
          ],
      ),
  )
  return model


class Qwen3RopeThetaTest(absltest.TestCase):

  def test_attention_uses_configured_rope_theta(self):
    def attention_output(rope_theta):
      config = qwen3_model.ModelConfig(
          num_layers=1,
          vocab_size=32,
          embed_dim=16,
          hidden_dim=32,
          num_heads=2,
          head_dim=8,
          num_kv_heads=1,
          rope_theta=rope_theta,
          norm_eps=1e-6,
      )
      attention = qwen3_model.Attention(config, rngs=nnx.Rngs(42))
      x = jax.random.normal(jax.random.key(7), (1, 4, 16))
      positions = jnp.array([[0, 1024, 2048, 3072]], dtype=jnp.int32)
      mask = jnp.tril(jnp.ones((1, 4, 4), dtype=jnp.bool_))
      _, output = attention.block(x, positions, None, mask)
      return np.asarray(output)

    output_1m = attention_output(1_000_000)
    output_5m = attention_output(5_000_000)
    self.assertGreater(np.max(np.abs(output_1m - output_5m)), 1e-4)


class Qwen3SetMeshResolutionTest(absltest.TestCase):

  def test_shard_and_moe_resolve_mesh_from_jax_set_mesh(self):
    mesh = shd.Mesh(np.array(jax.devices()[:2]), ("tp",))
    config = qwen3_model.ModelConfig(
        num_layers=1,
        vocab_size=32,
        embed_dim=16,
        hidden_dim=32,
        num_heads=2,
        head_dim=8,
        num_kv_heads=1,
        rope_theta=1_000_000,
        norm_eps=1e-6,
        num_experts=2,
        num_experts_per_tok=1,
    )
    moe = qwen3_model.MoELayer(config, rngs=nnx.Rngs(0))
    x = jnp.ones((1, 2, 16), dtype=jnp.float32)
    fake_tpu_device = mock.Mock(platform="tpu")

    seen_physical_empty = None
    eager_sharding = None
    jit_sharding = None
    seen_shard_map_mesh = None
    worker_exc: BaseException | None = None

    def _fake_shard_map(fn, *, mesh, **kwargs):
      nonlocal seen_shard_map_mesh
      del fn, kwargs
      seen_shard_map_mesh = mesh
      return lambda inputs, *_args: inputs

    def _run():
      nonlocal seen_physical_empty, eager_sharding, jit_sharding, worker_exc
      try:
        with jax.set_mesh(mesh):
          seen_physical_empty = pxla.thread_resources.env.physical_mesh.empty
          with (
              mock.patch.object(
                  jax, "devices", autospec=True, return_value=[fake_tpu_device]
              ),
              mock.patch.object(
                  qwen3_model,
                  "shard_map",
                  autospec=True,
                  side_effect=_fake_shard_map,
              ),
          ):
            # Exercise the real `jax.lax.with_sharding_constraint` both eagerly
            # (requires concrete `Mesh`, not `AbstractMesh`) and under `jit`.
            eager_out = qwen3_model.shard(x, (None, None, "tp"))
            eager_sharding = eager_out.sharding
            jit_out = jax.jit(
                lambda arr: qwen3_model.shard(arr, (None, None, "tp"))
            )(x)
            jit_sharding = jit_out.sharding
            jax.jit(lambda arr: moe(arr, use_megablox=True))(x)
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        worker_exc = exc

    worker = threading.Thread(target=_run)
    worker.start()
    worker.join(timeout=30)
    self.assertFalse(worker.is_alive())
    if worker_exc is not None:
      raise worker_exc

    # `jax.set_mesh` does not populate `physical_mesh`; both `shard` (eager and
    # jitted) and `MoELayer` must still resolve the active mesh.
    self.assertTrue(seen_physical_empty)
    expected_eager_sharding = shd.NamedSharding(
        mesh, shd.PartitionSpec(None, None, "tp")
    )
    expected_jit_spec = (
        shd.PartitionSpec(None, None, "tp")
        if mesh.shape["tp"] > 1
        else shd.PartitionSpec()
    )
    self.assertEqual(eager_sharding, expected_eager_sharding)
    self.assertEqual(jit_sharding, shd.NamedSharding(mesh, expected_jit_spec))
    self.assertEqual(seen_shard_map_mesh, mesh.abstract_mesh)


def _fake_gmm(lhs, rhs, *, group_sizes, tiling, preferred_element_type):
  """Pure-JAX grouped matmul fake for CPU MoE tests."""
  del tiling
  num_tokens = lhs.shape[0]
  ends = jnp.cumsum(group_sizes)
  starts = ends - group_sizes
  token_idx = jnp.arange(num_tokens)
  out = jnp.zeros((num_tokens, rhs.shape[-1]), dtype=preferred_element_type)
  for e in range(group_sizes.shape[0]):
    mask = (token_idx >= starts[e]) & (token_idx < ends[e])
    prod = jnp.matmul(
        lhs, rhs[e], preferred_element_type=preferred_element_type
    )
    out = jnp.where(mask[:, None], prod, out)
  return out


class Qwen3PagedAttentionTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="tied_dense",
          use_tied_embedding=True,
          num_experts=None,
          num_experts_per_tok=None,
      ),
      dict(
          testcase_name="untied_dense",
          use_tied_embedding=False,
          num_experts=None,
          num_experts_per_tok=None,
      ),
      dict(
          testcase_name="moe",
          use_tied_embedding=False,
          num_experts=4,
          num_experts_per_tok=2,
      ),
  )
  def test_paged_forward_matches_dense_prefill_and_decode(
      self,
      use_tied_embedding: bool,
      num_experts: int | None,
      num_experts_per_tok: int | None,
  ):
    model = _make_randomized_qwen3(
        num_layers=2,
        use_tied_embedding=use_tied_embedding,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
    )
    geometries = model.cache_geometries()
    self.assertEqual(
        geometries,
        {
            "layer_0": datatypes.CacheGeometry(
                num_kv_heads=2, head_dim=16, window_size=None
            ),
            "layer_1": datatypes.CacheGeometry(
                num_kv_heads=2, head_dim=16, window_size=None
            ),
        },
    )

    lens = [6, 3]
    full_seqs = [
        jax.random.randint(
            jax.random.PRNGKey(10 + i), (n + 1,), 0, model.config.vocab_size
        )
        for i, n in enumerate(lens)
    ]
    seqs = [seq[:-1] for seq in full_seqs]
    decode_tokens = jnp.array([seq[-1] for seq in full_seqs])

    dense_prefill_logits = []
    dense_decode_logits = []
    for seq in full_seqs:
      n = seq.shape[0]
      logits, _ = model(
          seq[None],
          jnp.arange(n, dtype=jnp.int32)[None],
          None,
          jnp.tril(jnp.ones((n, n), dtype=jnp.bool_))[None],
      )
      dense_prefill_logits.append(logits[0, :-1])
      dense_decode_logits.append(logits[0, -1:])

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("tp",))
    with jax.set_mesh(mesh):
      manager = kv_cache_manager.KVCacheManager(
          generate_configs.CacheConfig(
              max_device_size_gib=(1 << 20) / (1 << 30),
              page_size=4,
              dtype=jnp.float32,
          ),
          geometries,
      )
    cache = manager.get_physical_pages()
    pages_0 = np.array([[0, 1], [2, -1], [-1, -1]], dtype=np.int32)
    pages_1 = np.array([[3, 0], [1, -1], [-1, -1]], dtype=np.int32)
    metadata = paged_attention.PagedAttnMetadata(
        page_indices={"layer_0": pages_0, "layer_1": pages_1},
        kv_lens=np.array([*lens, 0], dtype=np.int32),
        query_lens=np.array([*lens, 0], dtype=np.int32),
        distribution=np.array([[0, 0, 2]], dtype=jnp.int32),
    )
    padded_tokens = jnp.concatenate([*seqs, jnp.zeros((2,), jnp.int32)])[None]
    padded_positions = jnp.concatenate([
        *(jnp.arange(n, dtype=jnp.int32) for n in lens),
        jnp.zeros((2,), jnp.int32),
    ])[None]
    paged_logits, new_cache = model(
        padded_tokens,
        padded_positions,
        cache=cache,
        metadata=metadata,
        mesh=mesh,
    )
    self.assertEqual(set(new_cache), set(cache))
    np.testing.assert_allclose(
        paged_logits[: sum(lens)],
        jnp.concatenate(dense_prefill_logits),
        rtol=1e-4,
        atol=1e-4,
    )

    last_token_idxs = jnp.array([[lens[0] - 1, sum(lens) - 1]], dtype=jnp.int32)
    last_token_logits, _ = model(
        padded_tokens,
        padded_positions,
        cache=cache,
        metadata=metadata,
        mesh=mesh,
        logits_idxs=last_token_idxs,
    )
    np.testing.assert_allclose(
        last_token_logits,
        paged_logits[last_token_idxs[0]],
        rtol=1e-4,
        atol=1e-4,
    )

    decode_metadata = paged_attention.PagedAttnMetadata(
        page_indices={"layer_0": pages_0, "layer_1": pages_1},
        kv_lens=np.array([*(n + 1 for n in lens), 0], dtype=np.int32),
        query_lens=np.array([1, 1, 0], dtype=np.int32),
        distribution=np.array([[2, 2, 2]], dtype=np.int32),
    )
    paged_decode_logits, _ = model(
        jnp.concatenate([decode_tokens, jnp.zeros((1,), jnp.int32)])[None],
        jnp.array([[*lens, 0]], dtype=jnp.int32),
        cache=new_cache,
        metadata=decode_metadata,
        mesh=mesh,
        logits_idxs=jnp.array([[0, 1]], dtype=jnp.int32),
    )
    np.testing.assert_allclose(
        paged_decode_logits,
        jnp.concatenate(dense_decode_logits),
        rtol=1e-4,
        atol=1e-4,
    )

    with self.assertRaisesRegex(TypeError, "PagedCache"):
      model(
          padded_tokens,
          padded_positions,
          cache=model.init_cache(1, 4, jnp.float32),
          metadata=metadata,
          mesh=mesh,
      )
    with self.assertRaisesRegex(TypeError, "Cache"):
      model(padded_tokens, padded_positions, cache=cache)

  def test_paged_call_invalid_args(self):
    model = _make_randomized_qwen3(num_layers=1)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("tp",))
    with jax.set_mesh(mesh):
      cache = kv_cache_manager.KVCacheManager(
          generate_configs.CacheConfig(
              max_device_size_gib=(1 << 20) / (1 << 30),
              page_size=4,
              dtype=jnp.float32,
          ),
          model.cache_geometries(),
      ).get_physical_pages()
    metadata = paged_attention.PagedAttnMetadata(
        page_indices={"layer_0": np.array([[0]], dtype=np.int32)},
        kv_lens=np.array([2], dtype=np.int32),
        query_lens=np.array([2], dtype=np.int32),
        distribution=np.array([[0, 0, 1]], dtype=np.int32),
    )
    tokens = jnp.array([[1, 2]], dtype=jnp.int32)
    positions = jnp.array([[0, 1]], dtype=jnp.int32)
    mask = jnp.ones((1, 2, 2), dtype=jnp.bool_)

    cases = [
        (dict(cache=None, metadata=metadata, mesh=mesh), "requires `cache`"),
        (dict(cache=cache, metadata=metadata, mesh=None), "requires `cache`"),
        (
            dict(
                cache=cache, attention_mask=mask, metadata=metadata, mesh=mesh
            ),
            "not supported with `metadata`",
        ),
        (
            dict(
                cache=cache,
                skip_lm_head=True,
                metadata=metadata,
                mesh=mesh,
            ),
            "not supported with `metadata`",
        ),
        (
            dict(cache=None, attention_mask=mask, mesh=mesh),
            "require `metadata`",
        ),
        (
            dict(cache=model.init_cache(1, 4, jnp.float32)),
            "`attention_mask` is required",
        ),
    ]
    for kwargs, msg in cases:
      with self.assertRaisesRegex(ValueError, msg):
        model(tokens, positions, **kwargs)
    causal_logits, _ = model(
        tokens,
        positions,
        cache=None,
        attention_mask=jnp.tril(jnp.ones((1, 2, 2), dtype=jnp.bool_)),
    )
    unmasked_logits, _ = model(tokens, positions)
    np.testing.assert_allclose(
        unmasked_logits, causal_logits, rtol=1e-5, atol=1e-5
    )

  def test_llm_engine_dp_tp_greedy_generation_matches_dense(self):
    if len(jax.devices()) >= 4:
      dp_mesh = jax.sharding.Mesh(
          np.array(jax.devices()[:4]).reshape(2, 2), ("dp", "tp")
      )
      prompts = {0: [3, 7, 11, 5], 1: [9, 2, 14, 6]}
    else:
      dp_mesh = None
      prompts = {0: [3, 7, 11, 5]}
    with dp_mesh if dp_mesh is not None else mock.MagicMock():
      model = _make_randomized_qwen3(num_layers=2)
    max_new_tokens = 4

    expected_by_id = {}
    for rank, prompt in prompts.items():
      seq = list(prompt)
      for _ in range(max_new_tokens):
        n = len(seq)
        logits, _ = model(
            jnp.array([seq], dtype=jnp.int32),
            jnp.arange(n, dtype=jnp.int32)[None],
            None,
            jnp.tril(jnp.ones((n, n), dtype=jnp.bool_))[None],
        )
        seq.append(int(jnp.argmax(logits[0, -1])))
      expected_by_id[f"req-{rank}"] = seq[len(prompt) :]

    engine = testing_utils.make_engine(
        model,
        dp_mesh=dp_mesh,
        max_model_len=32,
        max_device_size_gib=(4 << 20) / (1 << 30),
        eos_token_ids=frozenset(),
    )
    for rank, prompt in prompts.items():
      engine.add_request(
          testing_utils.make_request(
              f"req-{rank}", prompt, max_tokens=max_new_tokens, route_key=rank
          )
      )
    outputs = []
    while engine.has_unfinished_requests():
      outputs.extend(engine.step())
    self.assertEqual({out.request_id for out in outputs}, set(expected_by_id))
    for out in outputs:
      self.assertEqual(out.token_ids.tolist(), expected_by_id[out.request_id])

  def test_paged_call_dp_tp_num_kv_heads_lt_tp_and_moe(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 devices.")
    dp_tp_mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2), ("dp", "tp")
    )
    model = _make_randomized_qwen3(
        num_layers=1,
        num_kv_heads=1,
        num_experts=4,
        num_experts_per_tok=2,
        shd_config=qwen3_model.ShardingConfig.get_default_sharding(
            is_sampling=True
        ),
    )
    with jax.set_mesh(dp_tp_mesh):
      cache = kv_cache_manager.KVCacheManager(
          generate_configs.CacheConfig(
              max_device_size_gib=(1 << 20) / (1 << 30),
              page_size=4,
              dtype=jnp.float32,
          ),
          model.cache_geometries(),
      ).get_physical_pages()
    metadata = paged_attention.PagedAttnMetadata(
        page_indices={"layer_0": np.array([[0], [1]], dtype=np.int32)},
        kv_lens=np.array([2, 2], dtype=np.int32),
        query_lens=np.array([2, 2], dtype=np.int32),
        distribution=np.array([[0, 0, 1], [0, 0, 1]], dtype=np.int32),
    )
    tokens = jnp.array([[1, 2], [3, 4]], dtype=jnp.int32)
    positions = jnp.array([[0, 1], [0, 1]], dtype=jnp.int32)

    expected_logits, _ = model(
        tokens, positions, cache=cache, metadata=metadata, mesh=dp_tp_mesh
    )
    graphdef, state = nnx.split(model)

    @jax.jit
    def _run_paged(st, toks, pos, kv):
      return nnx.merge(graphdef, st)(
          toks, pos, cache=kv, metadata=metadata, mesh=dp_tp_mesh
      )

    with (
        jax.set_mesh(dp_tp_mesh),
        mock.patch.object(
            jax,
            "devices",
            autospec=True,
            return_value=[mock.Mock(platform="tpu")],
        ),
        mock.patch.object(
            qwen3_model.megablox,
            "gmm",
            autospec=True,
            side_effect=_fake_gmm,
        ) as mock_gmm,
    ):
      logits, _ = _run_paged(state, tokens, positions, cache)

    self.assertGreater(mock_gmm.call_count, 0)
    np.testing.assert_allclose(logits, expected_logits, rtol=1e-4, atol=1e-4)

  def test_is_zero_tim_config_validation(self):
    base = qwen3_model.ModelConfig(
        num_layers=1,
        vocab_size=64,
        embed_dim=32,
        hidden_dim=64,
        num_heads=4,
        head_dim=8,
        num_kv_heads=2,
        rope_theta=10_000,
        norm_eps=1e-6,
    )
    with self.assertRaisesRegex(ValueError, "use_flash_attention=True"):
      dataclasses.replace(base, is_zero_tim=True)
    with self.assertRaisesRegex(ValueError, "SplashAttentionImpl.TOKAMAX"):
      dataclasses.replace(base, use_flash_attention=True, is_zero_tim=True)

    zt_cfg = dataclasses.replace(
        base,
        use_flash_attention=True,
        splash_attention_impl=qwen3_model.SplashAttentionImpl.TOKAMAX,
        flash_attention_block_size=192,
        is_zero_tim=True,
    )
    attn = qwen3_model.Attention(zt_cfg, rngs=nnx.Rngs(0))
    x = jnp.zeros((1, 16, 32), dtype=jnp.float32)
    pos = jnp.arange(16, dtype=jnp.int32)[None, :]
    with self.assertRaisesRegex(ValueError, "online_update_width"):
      attn(x, pos, cache=None, attn_mask=None)
    with self.assertRaisesRegex(ValueError, "Tokamax flash attention"):
      attn(x[:, :1], pos[:, :1], cache=None, attn_mask=None)


if __name__ == "__main__":
  if "--xla_force_host_platform_device_count" not in os.environ.get(
      "XLA_FLAGS", ""
  ):
    jax.config.update("jax_num_cpu_devices", 4)
  absltest.main()
