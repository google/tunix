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

if "--xla_force_host_platform_device_count" not in os.environ.get(
    "XLA_FLAGS", ""
):
  jax.config.update("jax_num_cpu_devices", 4)


def _make_randomized_qwen3(
    *,
    num_layers: int = 2,
    use_tied_embedding: bool = True,
    num_experts: int | None = None,
    num_experts_per_tok: int | None = None,
    seed: int = 0,
) -> qwen3_model.Qwen3:
  config = qwen3_model.ModelConfig(
      num_layers=num_layers,
      vocab_size=64,
      embed_dim=32,
      hidden_dim=64,
      num_heads=4,
      head_dim=16,
      num_kv_heads=2,
      rope_theta=1_000_000,
      norm_eps=1e-6,
      use_tied_embedding=use_tied_embedding,
      num_experts=num_experts,
      num_experts_per_tok=num_experts_per_tok,
      use_flash_attention=False,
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

  def test_paged_call_validation_fails_fast(self):
    model = _make_randomized_qwen3(num_layers=1)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("tp",))
    with jax.set_mesh(mesh):
      manager = kv_cache_manager.KVCacheManager(
          generate_configs.CacheConfig(
              max_device_size_gib=(1 << 20) / (1 << 30),
              page_size=4,
              dtype=jnp.float32,
          ),
          model.cache_geometries(),
      )
    paged_cache = manager.get_physical_pages()
    metadata = paged_attention.PagedAttnMetadata(
        page_indices={"layer_0": np.array([[0]], dtype=np.int32)},
        kv_lens=np.array([2], dtype=np.int32),
        query_lens=np.array([2], dtype=np.int32),
        distribution=np.array([[0, 0, 1]], dtype=np.int32),
    )
    tokens = jnp.array([[1, 2]], dtype=jnp.int32)
    positions = jnp.array([[0, 1]], dtype=jnp.int32)

    with self.assertRaisesRegex(
        ValueError, "requires `cache`, `positions`, and `mesh`"
    ):
      model(tokens, positions, cache=None, metadata=metadata, mesh=mesh)
    with self.assertRaisesRegex(
        ValueError, "requires `cache`, `positions`, and `mesh`"
    ):
      model(tokens, positions, cache=paged_cache, metadata=metadata, mesh=None)
    with self.assertRaisesRegex(TypeError, "PagedCache"):
      model(
          tokens,
          positions,
          cache=model.init_cache(1, 4, jnp.float32),
          metadata=metadata,
          mesh=mesh,
      )
    with self.assertRaisesRegex(ValueError, "not supported with `metadata`"):
      model(
          tokens,
          positions,
          cache=paged_cache,
          attention_mask=jnp.ones((1, 2, 2), dtype=jnp.bool_),
          metadata=metadata,
          mesh=mesh,
      )
    with self.assertRaisesRegex(ValueError, "not supported with `metadata`"):
      model(
          tokens,
          positions,
          cache=paged_cache,
          skip_lm_head=True,
          metadata=metadata,
          mesh=mesh,
      )
    with self.assertRaisesRegex(TypeError, "Cache"):
      model(tokens, positions, cache=paged_cache)
    with self.assertRaisesRegex(ValueError, "`attention_mask` is required"):
      model(
          tokens,
          positions,
          cache=model.init_cache(1, 4, jnp.float32),
          segment_ids=jnp.ones_like(tokens),
      )
    with self.assertRaisesRegex(ValueError, "require `metadata`"):
      model(
          tokens,
          positions,
          cache=None,
          attention_mask=jnp.ones((1, 2, 2), dtype=jnp.bool_),
          logits_idxs=jnp.array([[0]], dtype=jnp.int32),
      )

    causal_logits, _ = model(
        tokens,
        positions,
        cache=None,
        attention_mask=jnp.tril(jnp.ones((1, 2, 2), dtype=jnp.bool_)),
    )
    unmasked_causal_logits, _ = model(tokens, positions)
    packed_logits, _ = model(
        tokens,
        positions,
        cache=None,
        segment_ids=jnp.ones_like(tokens),
    )
    np.testing.assert_allclose(
        unmasked_causal_logits, causal_logits, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        packed_logits, causal_logits, rtol=1e-5, atol=1e-5
    )

  def test_llm_engine_greedy_generation_matches_dense_autoregressive(self):
    model = _make_randomized_qwen3(num_layers=2)
    prompt = [3, 7, 11, 5]
    max_new_tokens = 4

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
    expected_generated = seq[len(prompt) :]

    engine = testing_utils.make_engine(
        model,
        max_model_len=32,
        max_device_size_gib=(1 << 20) / (1 << 30),
        eos_token_ids=frozenset(),
    )
    engine.add_request(
        testing_utils.make_request("req-0", prompt, max_tokens=max_new_tokens)
    )
    outputs = []
    while engine.has_unfinished_requests():
      outputs.extend(engine.step())
    self.assertLen(outputs, 1)
    self.assertEqual(outputs[0].token_ids.tolist(), expected_generated)

  def test_llm_engine_dp_tp_mesh_matches_dense_autoregressive(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 devices.")
    dp_mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2), ("dp", "tp")
    )
    with dp_mesh:
      model = _make_randomized_qwen3(num_layers=2)
    prompt = [3, 7, 11, 5]
    max_new_tokens = 4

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
    expected_generated = seq[len(prompt) :]

    engine = testing_utils.make_engine(
        model,
        dp_mesh=dp_mesh,
        max_model_len=32,
        max_device_size_gib=(4 << 20) / (1 << 30),
        eos_token_ids=frozenset(),
    )
    for rank in range(2):
      engine.add_request(
          testing_utils.make_request(
              f"req-{rank}", prompt, max_tokens=max_new_tokens, route_key=rank
          )
      )
    outputs = []
    while engine.has_unfinished_requests():
      outputs.extend(engine.step())
    self.assertLen(outputs, 2)
    for out in outputs:
      self.assertEqual(out.token_ids.tolist(), expected_generated)

  def test_shard_maps_fsdp_to_dp_on_dp_tp_rollout_mesh_and_drops_missing_axes(
      self,
  ):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 devices.")
    devices = np.array(jax.devices()[:4])
    dp_tp_mesh = jax.sharding.Mesh(devices.reshape(2, 2), ("dp", "tp"))
    tp_only_mesh = jax.sharding.Mesh(devices[:2], ("tp",))
    x = jnp.zeros((2, 4, 8), dtype=jnp.float32)

    with (
        mock.patch.object(
            jax, "devices", return_value=[mock.Mock(platform="gpu")]
        ),
        mock.patch.object(
            jax.lax, "with_sharding_constraint", side_effect=lambda arr, s: s
        ) as mock_wsc,
    ):
      with dp_tp_mesh:
        dp_sharding = qwen3_model.shard(x, ("fsdp", None, "tp"))
      self.assertEqual(
          dp_sharding,
          jax.sharding.NamedSharding(
              dp_tp_mesh, jax.sharding.PartitionSpec("dp", None, "tp")
          ),
      )

      with tp_only_mesh:
        tp_sharding = qwen3_model.shard(x, ("fsdp", None, "tp"))
      self.assertEqual(
          tp_sharding,
          jax.sharding.NamedSharding(
              tp_only_mesh, jax.sharding.PartitionSpec(None, None, "tp")
          ),
      )
      self.assertEqual(mock_wsc.call_count, 2)

  def test_moe_layer_shard_map_resolves_specs_on_dp_tp_mesh(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 devices.")
    dp_tp_mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2), ("dp", "tp")
    )
    moe_model = _make_randomized_qwen3(
        num_layers=1, num_experts=4, num_experts_per_tok=2
    )
    moe_layer = moe_model.layers[0].mlp
    x = jnp.ones(
        (2, 4, moe_model.config.embed_dim), dtype=moe_model.config.dtype
    )

    def _fake_gmm(lhs, rhs, *, group_sizes, tiling, preferred_element_type):
      del group_sizes, tiling
      return jnp.zeros((lhs.shape[0], rhs.shape[-1]), preferred_element_type)

    with (
        dp_tp_mesh,
        mock.patch.object(
            jax, "devices", return_value=[mock.Mock(platform="tpu")]
        ),
        mock.patch.object(
            qwen3_model.megablox, "gmm", side_effect=_fake_gmm
        ) as mock_gmm,
    ):
      out = moe_layer(x, use_megablox=True)

    self.assertEqual(out.shape, x.shape)
    self.assertGreater(mock_gmm.call_count, 0)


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


if __name__ == "__main__":
  absltest.main()
