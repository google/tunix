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
"""Unit and 4-chip TPU tests for `CanonMoELayer` inside `Qwen3Canon`.

Verifies:
1. Parameter-tree parity with stock `Qwen3` MoE and HF safetensors manifests.
2. Forward closeness and full per-parameter gradient parity vs stock `Qwen3`.
3. `row_mask` invariance on padded batches.
4. End-to-end 3-party Zero-TIM bitwise equality (`A == B == C`) on 4x v5p across
   both `Mesh(1, 4)` (`fsdp=1, tp=4, EP=4`) and `Mesh(2, 2)` (`fsdp=2, tp=2,
   EP=4`) using `LLMEngine` (Batched RPA + `moe_decode`/`moe_block`),
   `_dense_via_ragged` (Splash + `moe_block`), and `jax.value_and_grad` with
   `RematConfig.DECODER` and `fp32` master parameters.
5. Multi-axis `Mesh(2, 2)` (`fsdp=2, tp=2, EP=4`) gradient cosine and norm-ratio
   parity against single-device stock `Qwen3` MoE on every parameter leaf.
"""

from concurrent import futures
from typing import Any, cast
from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from tunix.common import configs as common_configs
from tunix.experimental.generate import driver as driver_lib
from tunix.experimental.generate import engine as engine_lib
from tunix.experimental.generate import request as request_lib
from tunix.experimental.zero_tim_kernel.bench.qwen3 import qwen3_model_canon as qwen3_canon
from tunix.models import hf_mapping
from tunix.models import safetensors_loader
from tunix.models.qwen3 import model as qwen3_stock
from tunix.models.qwen3 import params as qwen3_params
from tunix.rl import algo_core
from tunix.rl import common as rl_common
from tunix.rl import trainer as rl_trainer
from tunix.rl.agentic import agentic_grpo_learner
from tunix.rl.agentic import agentic_rl_learner
from tunix.sft import utils as sft_utils


def _make_moe_config(
    *,
    num_layers: int = 2,
    embed_dim: int = 256,
    hidden_dim: int = 256,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    vocab_size: int = 512,
    num_experts: int = 8,
    num_experts_per_tok: int = 2,
    remat_config: qwen3_stock.RematConfig = qwen3_stock.RematConfig.NONE,
    shd_config: qwen3_stock.ShardingConfig | None = None,
    param_dtype: jnp.dtype = jnp.dtype(jnp.float32),
) -> qwen3_stock.ModelConfig:
  return qwen3_stock.ModelConfig(
      num_layers=num_layers,
      vocab_size=vocab_size,
      embed_dim=embed_dim,
      hidden_dim=hidden_dim,
      num_heads=num_heads,
      head_dim=head_dim,
      num_kv_heads=num_kv_heads,
      norm_eps=1e-6,
      rope_theta=10_000_000,
      num_experts=num_experts,
      num_experts_per_tok=num_experts_per_tok,
      use_tied_embedding=False,
      dtype=jnp.dtype(jnp.bfloat16),
      param_dtype=param_dtype,
      remat_config=remat_config,
      shd_config=(
          qwen3_canon.get_tp_ep_sharding_config()
          if shd_config is None
          else shd_config
      ),
  )


def _flatten_params(model: nnx.Module) -> dict[str, jax.Array]:
  _, state = nnx.split(model, nnx.Param)
  leaves, _ = jax.tree_util.tree_flatten_with_path(state.to_pure_dict())
  return {safetensors_loader.path_to_key(path): val for path, val in leaves}


def _left_padded_batch(
    seqs: list[list[int]],
    width: int,
    pad_id: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  b = len(seqs)
  tokens = np.full((b, width), pad_id, dtype=np.int32)
  positions = np.zeros((b, width), dtype=np.int32)
  valid = np.zeros((b, width), dtype=bool)
  for i, seq in enumerate(seqs):
    n = len(seq)
    tokens[i, width - n :] = np.asarray(seq, dtype=np.int32)
    positions[i, width - n :] = np.arange(n, dtype=np.int32)
    valid[i, width - n :] = True
  causal = np.tril(np.ones((width, width), dtype=bool))[None, :, :]
  attn_mask = causal & valid[:, :, None] & valid[:, None, :]
  return (
      jnp.asarray(tokens),
      jnp.asarray(positions),
      jnp.asarray(attn_mask),
      jnp.asarray(valid),
  )


def _drive_engine(
    engine: engine_lib.LLMEngine,
    prompts: list[list[int]],
    *,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, request_lib.EngineResponse]:
  for i, prompt in enumerate(prompts):
    engine.add_request(
        request_lib.EngineRequest(
            request_id=str(i),
            prompt_token_ids=list(prompt),
            sampling_params=request_lib.SamplingParams(
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_k=None,
                top_p=1.0,
                return_logprobs=True,
            ),
        )
    )
  outputs: dict[str, request_lib.EngineResponse] = {}
  while len(outputs) < len(prompts):
    for out in engine.step():
      outputs[out.request_id] = out
  return outputs


class Qwen3MoECanonTest(parameterized.TestCase):

  def test_param_tree_matches_stock_and_hf_manifest(self):
    cfg = _make_moe_config()
    stock = qwen3_stock.Qwen3(cfg, rngs=nnx.Rngs(params=0))
    canon = qwen3_canon.Qwen3Canon(cfg, rngs=nnx.Rngs(params=0))
    stock_flat = _flatten_params(stock)
    canon_flat = _flatten_params(canon)
    self.assertEqual(set(canon_flat.keys()), set(stock_flat.keys()))
    for k in canon_flat:
      self.assertEqual(canon_flat[k].shape, stock_flat[k].shape, msg=k)
      self.assertEqual(canon_flat[k].dtype, stock_flat[k].dtype, msg=k)

    # Verify every parameter in Qwen3Canon is targeted by the HF MoE manifest.
    manifest = qwen3_params.build_from_hf_manifest(cfg)
    spec = hf_mapping.parse_manifest(manifest)
    expected_targets = {
        key for rule in spec['rules'] for key in rule['target_keys']
    }
    self.assertEqual(set(canon_flat.keys()), expected_targets)

  def test_forward_and_grad_match_stock_cpu(self):
    cfg = _make_moe_config(num_layers=2, remat_config=qwen3_stock.RematConfig.DECODER)
    stock = qwen3_stock.Qwen3(cfg, rngs=nnx.Rngs(params=0))
    canon = qwen3_canon.Qwen3Canon(cfg, rngs=nnx.Rngs(params=0))
    qwen3_canon.init_non_zero_mlp_weights(canon, seed=17)
    qwen3_canon.copy_weights(canon, stock)

    rng = np.random.RandomState(3)
    tokens = jnp.asarray(rng.randint(1, cfg.vocab_size, size=(2, 12)), jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(12, dtype=jnp.int32)[None, :], (2, 12))
    idx = jnp.arange(12, dtype=jnp.int32)
    causal = jnp.broadcast_to((idx[:, None] >= idx[None, :])[None], (2, 12, 12))

    canon_logits, _ = jax.jit(lambda m: m(tokens, positions, None, causal))(canon)
    stock_logits, _ = jax.jit(lambda m: m(tokens, positions, None, causal))(stock)
    np.testing.assert_allclose(
        np.asarray(canon_logits, np.float32),
        np.asarray(stock_logits, np.float32),
        rtol=5e-2,
        atol=5e-2,
    )

    def grad_dict(model):
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def loss_fn(p):
        m = nnx.merge(graphdef, p, rest)
        logits, _ = m(tokens, positions, None, causal)
        lps = jax.nn.log_softmax(logits[:, :-1].astype(jnp.float32), axis=-1)
        picked = jnp.take_along_axis(lps, tokens[:, 1:, None], axis=-1)[..., 0]
        return -jnp.mean(picked)

      grads = jax.jit(jax.grad(loss_fn))(params)
      leaves, _ = jax.tree_util.tree_flatten_with_path(grads.to_pure_dict())
      return {
          safetensors_loader.path_to_key(path): np.asarray(val, np.float32)
          for path, val in leaves
      }

    g_canon = grad_dict(canon)
    g_stock = grad_dict(stock)
    self.assertEqual(set(g_canon.keys()), set(g_stock.keys()))
    for key in sorted(g_canon):
      ga, gb = g_canon[key], g_stock[key]
      self.assertTrue(np.all(np.isfinite(ga)), msg=f'non-finite grad for {key}')
      na, nb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
      if nb < 1e-6:
        continue
      cos = float(np.sum(ga * gb) / (na * nb + 1e-12))
      ratio = na / (nb + 1e-12)
      self.assertGreater(cos, 0.98, msg=f'{key}: cos={cos}, ratio={ratio}')
      self.assertBetween(ratio, 0.85, 1.15, msg=f'{key}: cos={cos}, ratio={ratio}')

  def test_row_mask_invariance_cpu(self):
    cfg = _make_moe_config(num_layers=1)
    model = qwen3_canon.Qwen3Canon(
        cfg,
        rngs=nnx.Rngs(params=0),
        ragged_learner_bridge=True,
    )
    qwen3_canon.init_non_zero_mlp_weights(model, seed=29)
    seqs = [[5, 9, 17, 23, 31], [11, 4, 8]]
    tok_a, pos_a, mask_a, valid_a = _left_padded_batch(seqs, width=8, pad_id=0)
    tok_b, pos_b, mask_b, valid_b = _left_padded_batch(seqs, width=8, pad_id=123)
    seg = valid_a.astype(jnp.int32)

    logits_a, _ = jax.jit(
        lambda t, p, m: model(t, p, None, m, segment_ids=seg)
    )(tok_a, pos_a, mask_a)
    logits_b, _ = jax.jit(
        lambda t, p, m: model(t, p, None, m, segment_ids=seg)
    )(tok_b, pos_b, mask_b)
    v = np.asarray(valid_a)
    np.testing.assert_array_equal(
        np.asarray(logits_a)[v], np.asarray(logits_b)[v]
    )
    np.testing.assert_array_equal(np.asarray(logits_a)[~v], 0.0)
    np.testing.assert_array_equal(np.asarray(logits_b)[~v], 0.0)

  @parameterized.named_parameters(
      ('fsdp1_tp4_ep4', 1, 4),
      ('fsdp2_tp2_ep4', 2, 2),
  )
  def test_three_party_zero_tim_tpu(self, fsdp: int, tp: int):
    if jax.default_backend() != 'tpu' or jax.device_count() < 4:
      self.skipTest('requires 4 TPU devices')
    devices = np.asarray(jax.devices()[:4]).reshape(fsdp, tp)
    mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))

    # Production Qwen3-30B-A3B per-layer dims (D=2048, F=768, Q=32, KV=4,
    # H=128, K=8) with L=2, E=16, V=4096 (V/TP >= 1024 for halo log-softmax).
    cfg = _make_moe_config(
        num_layers=2,
        embed_dim=2048,
        hidden_dim=768,
        num_heads=32,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=4096,
        num_experts=16,
        num_experts_per_tok=8,
        remat_config=qwen3_stock.RematConfig.DECODER,
        shd_config=qwen3_canon.get_tp_ep_sharding_config(
            tp_axis='tp', ep_axes=('fsdp', 'tp'), data_axis='fsdp'
        ),
        param_dtype=jnp.dtype(jnp.float32),
    )
    with mesh:
      model = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
          ragged_learner_bridge=True,
      )
      qwen3_canon.init_non_zero_mlp_weights(model, seed=101)

    # Path A: real vanilla_v2 LLMEngine (Batched RPA + moe_decode / moe_block).
    temperature = 0.8
    max_new_tokens = 8
    rng = np.random.RandomState(42)
    prompts = [
        rng.randint(2, cfg.vocab_size, size=n).tolist()
        for n in (19, 31, 13, 27)
    ]
    rollout_cfg = common_configs.RolloutConfig(
        top_k=None,
        top_p=1.0,
        temperature=temperature,
        return_logprobs=True,
        rollout_vanilla_v2_kv_cache_page_size=128,
        rollout_vanilla_v2_max_num_seqs=4,
        rollout_vanilla_v2_max_num_batched_tokens=256,
        rollout_vanilla_v2_chunked_prefill_length=128,
        rollout_vanilla_v2_num_scheduler_steps=1,
        rollout_vanilla_v2_zero_tim=True,
        rollout_vanilla_v2_hbm_utilization=0.1,
    )
    engine = engine_lib.LLMEngine(
        model,
        rollout_config=rollout_cfg,
        mesh=mesh,
        max_model_len=256,
    )
    # Verify weight sync accepts EP-sharded `P(('fsdp', 'tp'), None, None)` params.
    _, actor_params = nnx.split(model, nnx.Param)
    engine._model_runner.update_params(actor_params)

    outputs = _drive_engine(
        engine,
        prompts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )

    # Build left-padded prompts + right-padded completions (learner format).
    prompt_width = 32
    comp_width = max_new_tokens
    total_width = prompt_width + comp_width
    b = len(prompts)
    full_tokens = np.zeros((b, total_width), dtype=np.int32)
    positions = np.zeros((b, total_width), dtype=np.int32)
    valid = np.zeros((b, total_width), dtype=bool)
    sampler_lps = np.zeros((b, comp_width), dtype=np.float32)
    comp_mask = np.zeros((b, comp_width), dtype=bool)
    for i, prompt in enumerate(prompts):
      out = outputs[str(i)]
      gen = np.asarray(out.token_ids, dtype=np.int32)
      lp = np.asarray(out.logprobs, dtype=np.float32)
      p_len = len(prompt)
      c_len = len(gen)
      full_tokens[i, prompt_width - p_len : prompt_width] = prompt
      full_tokens[i, prompt_width : prompt_width + c_len] = gen
      valid[i, prompt_width - p_len : prompt_width + c_len] = True
      positions[i, prompt_width - p_len : prompt_width + c_len] = np.arange(
          p_len + c_len, dtype=np.int32
      )
      sampler_lps[i, :c_len] = lp
      comp_mask[i, :c_len] = True

    tokens_j = jnp.asarray(full_tokens)
    pos_j = jnp.asarray(positions)
    seg_j = jnp.asarray(valid, dtype=jnp.int32)
    comp_mask_j = jnp.asarray(comp_mask)
    target_ids_j = tokens_j[:, prompt_width:]
    temp_rows = jnp.full(target_ids_j.shape, temperature, dtype=jnp.float32)

    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def score_fn(param_state):
      m = nnx.merge(graphdef, param_state, rest)
      logits, _ = m(
          tokens_j,
          pos_j,
          None,
          None,
          segment_ids=seg_j,
          mesh=mesh,
      )
      comp_logits = logits[:, prompt_width - 1 : -1, :]
      return m.token_logprobs(comp_logits, target_ids_j, temp_rows, mesh=mesh)

    def train_loss_fn(param_state):
      lps = score_fn(param_state)
      loss = -jnp.sum(jnp.where(comp_mask_j, lps, 0.0)) / jnp.sum(comp_mask_j)
      return loss, lps

    with mesh:
      # Path B: learner anchor forward (Splash + moe_block).
      lps_b = np.asarray(jax.jit(score_fn)(params), dtype=np.float32)
      # Path C: learner value_and_grad forward + backward (RematConfig.DECODER).
      (_, lps_c_j), grads = jax.jit(
          jax.value_and_grad(train_loss_fn, has_aux=True)
      )(params)
      lps_c = np.asarray(lps_c_j, dtype=np.float32)

    a_live = sampler_lps[comp_mask]
    b_live = lps_b[comp_mask]
    c_live = lps_c[comp_mask]
    np.testing.assert_array_equal(
        a_live, b_live, err_msg=f'Path A vs B drift (fsdp={fsdp}, tp={tp})'
    )
    np.testing.assert_array_equal(
        b_live, c_live, err_msg=f'Path B vs C drift (fsdp={fsdp}, tp={tp})'
    )
    for path, leaf in jax.tree_util.tree_flatten_with_path(grads.to_pure_dict())[0]:
      arr = np.asarray(leaf, np.float32)
      key = safetensors_loader.path_to_key(path)
      self.assertTrue(np.all(np.isfinite(arr)), msg=f'non-finite grad {key}')
      self.assertGreater(
          float(np.linalg.norm(arr)), 0.0, msg=f'zero grad {key}'
      )

  def test_multi_axis_ep_grads_match_stock_tpu(self):
    if jax.default_backend() != 'tpu' or jax.device_count() < 4:
      self.skipTest('requires 4 TPU devices')
    devices = np.asarray(jax.devices()[:4]).reshape(2, 2)
    mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))

    cfg_ref = _make_moe_config(
        num_layers=2,
        embed_dim=256,
        hidden_dim=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=2048,
        num_experts=8,
        num_experts_per_tok=2,
        remat_config=qwen3_stock.RematConfig.NONE,
        shd_config=qwen3_stock.ShardingConfig.get_default_sharding(
            is_sampling=True
        ),
        param_dtype=jnp.dtype(jnp.float32),
    )
    cfg_ep = _make_moe_config(
        num_layers=2,
        embed_dim=256,
        hidden_dim=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=2048,
        num_experts=8,
        num_experts_per_tok=2,
        remat_config=qwen3_stock.RematConfig.DECODER,
        shd_config=qwen3_canon.get_tp_ep_sharding_config(
            tp_axis='tp', ep_axes=('fsdp', 'tp'), data_axis='fsdp'
        ),
        param_dtype=jnp.dtype(jnp.float32),
    )

    # Build reference stock model on device 0, copy identical weights into EP model.
    with jax.default_device(jax.devices()[0]):
      ref_model = qwen3_stock.Qwen3(cfg_ref, rngs=nnx.Rngs(params=0))
      qwen3_canon.init_non_zero_mlp_weights(ref_model, seed=73)
      _, ref_params = nnx.split(ref_model, nnx.Param)

    with mesh:
      ep_model = qwen3_canon.Qwen3Canon(
          cfg_ep,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
          ragged_learner_bridge=True,
      )
      _, ep_abs = nnx.split(ep_model, nnx.Param)
      ep_shardings = nnx.get_named_sharding(ep_abs, mesh)
      sharded_params = jax.tree.map(
          lambda p, s: jax.device_put(np.asarray(p), s),
          ref_params.to_pure_dict(),
          ep_shardings.to_pure_dict(),
      )
      nnx.update(ep_model, sharded_params)

    rng = np.random.RandomState(19)
    seqs = [
        rng.randint(2, cfg_ep.vocab_size, size=n).tolist()
        for n in (24, 18, 29, 15)
    ]
    tokens, positions, attn_mask, valid = _left_padded_batch(seqs, width=32)
    seg_ids = valid.astype(jnp.int32)
    loss_mask = valid[:, 1:]

    ref_gd, ref_p, ref_rest = nnx.split(ref_model, nnx.Param, ...)

    def ref_loss(p):
      m = nnx.merge(ref_gd, p, ref_rest)
      logits, _ = m(tokens, positions, None, attn_mask)
      lps = jax.nn.log_softmax(logits[:, :-1].astype(jnp.float32), axis=-1)
      picked = jnp.take_along_axis(lps, tokens[:, 1:, None], axis=-1)[..., 0]
      return -jnp.sum(jnp.where(loss_mask, picked, 0.0)) / jnp.sum(loss_mask)

    with jax.default_device(jax.devices()[0]):
      g_ref = jax.jit(jax.grad(ref_loss))(ref_p)

    ep_gd, ep_p, ep_rest = nnx.split(ep_model, nnx.Param, ...)
    temp_one = jnp.ones(tokens[:, 1:].shape, dtype=jnp.float32)

    def ep_loss(p):
      m = nnx.merge(ep_gd, p, ep_rest)
      logits, _ = m(tokens, positions, None, None, segment_ids=seg_ids, mesh=mesh)
      picked = m.token_logprobs(
          logits[:, :-1], tokens[:, 1:], temp_one, mesh=mesh
      )
      return -jnp.sum(jnp.where(loss_mask, picked, 0.0)) / jnp.sum(loss_mask)

    with mesh:
      g_ep = jax.jit(jax.grad(ep_loss))(ep_p)

    ref_flat = {
        safetensors_loader.path_to_key(path): np.asarray(val, np.float32)
        for path, val in jax.tree_util.tree_flatten_with_path(
            g_ref.to_pure_dict()
        )[0]
    }
    ep_flat = {
        safetensors_loader.path_to_key(path): np.asarray(val, np.float32)
        for path, val in jax.tree_util.tree_flatten_with_path(
            g_ep.to_pure_dict()
        )[0]
    }
    self.assertEqual(set(ep_flat.keys()), set(ref_flat.keys()))
    for key in sorted(ep_flat):
      ga, gb = ep_flat[key], ref_flat[key]
      self.assertTrue(np.all(np.isfinite(ga)), msg=f'non-finite grad {key}')
      na, nb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
      if nb < 1e-6:
        continue
      cos = float(np.sum(ga * gb) / (na * nb + 1e-12))
      ratio = na / (nb + 1e-12)
      # 2-layer bf16 backprop vs stock Qwen3 (XLA attention + gmm) can flip a
      # top-k routing boundary by 1 ULP on random weights; deepest layer-0 /
      # embedder leaves reach cos ~0.975, all other params >0.99.
      self.assertGreater(cos, 0.95, msg=f'{key}: cos={cos}, ratio={ratio}')
      self.assertBetween(ratio, 0.90, 1.10, msg=f'{key}: cos={cos}, ratio={ratio}')

  def test_three_party_zero_tim_chunked_prefill_and_ep_tpu(self):
    if jax.default_backend() != 'tpu' or jax.device_count() < 4:
      self.skipTest('requires 4 TPU devices')
    devices = np.asarray(jax.devices()[:4]).reshape(2, 2)
    mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))

    cfg = _make_moe_config(
        num_layers=2,
        embed_dim=2048,
        hidden_dim=768,
        num_heads=32,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=4096,
        num_experts=16,
        num_experts_per_tok=8,
        remat_config=qwen3_stock.RematConfig.DECODER,
        shd_config=qwen3_canon.get_tp_ep_sharding_config(
            tp_axis='tp', ep_axes=('fsdp', 'tp'), data_axis='fsdp'
        ),
        param_dtype=jnp.dtype(jnp.float32),
    )
    with mesh:
      model = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
          ragged_learner_bridge=True,
      )
      qwen3_canon.init_non_zero_mlp_weights(model, seed=103)

    temperature = 0.7
    rng = np.random.RandomState(99)
    # Mix of short (<128), single-chunk-cross (150..250), and multi-chunk (>256)
    # prompts so Batched RPA runs chunked prefills, full prefills, and decodes
    # concurrently across 2 DP groups (`fsdp=2`) and multiple KV pages.
    prompt_lens = (150, 290, 95, 310, 175, 250, 60, 270)
    prompts = [
        rng.randint(2, cfg.vocab_size, size=n).tolist() for n in prompt_lens
    ]
    rollout_cfg = common_configs.RolloutConfig(
        top_k=None,
        top_p=1.0,
        temperature=temperature,
        return_logprobs=True,
        rollout_vanilla_v2_kv_cache_page_size=128,
        rollout_vanilla_v2_max_num_seqs=8,
        rollout_vanilla_v2_max_num_batched_tokens=512,
        rollout_vanilla_v2_chunked_prefill_length=128,
        rollout_vanilla_v2_num_scheduler_steps=1,
        rollout_vanilla_v2_zero_tim=True,
        rollout_vanilla_v2_hbm_utilization=0.15,
    )
    engine = engine_lib.LLMEngine(
        model,
        rollout_config=rollout_cfg,
        mesh=mesh,
        max_model_len=512,
    )
    # Turn 0: generate 16 tokens per prompt.
    outputs_t0 = _drive_engine(
        engine, prompts, max_new_tokens=16, temperature=temperature
    )
    # Turn 1: append synthetic env observation tokens (length 12..30) and
    # generate 16 more tokens, matching multi-turn FrozenLake trajectories.
    env_toks = [
        rng.randint(2, cfg.vocab_size, size=12 + 2 * i).tolist()
        for i in range(len(prompts))
    ]
    turn1_prompts = [
        prompts[i] + list(outputs_t0[str(i)].token_ids) + env_toks[i]
        for i in range(len(prompts))
    ]
    outputs_t1 = _drive_engine(
        engine, turn1_prompts, max_new_tokens=16, temperature=temperature
    )

    # Assemble learner `[B=8, P=384 + C=128 = 512]` so trainer runs `_forward_ep`
    # (`8 * 512 * 8 = 32768 >> REPLICATE_MAX_ENTRIES=8192`) + Splash `S=512`.
    prompt_width = 384
    comp_width = 128
    total_width = prompt_width + comp_width
    b = len(prompts)
    full_tokens = np.zeros((b, total_width), dtype=np.int32)
    positions = np.zeros((b, total_width), dtype=np.int32)
    valid = np.zeros((b, total_width), dtype=bool)
    sampler_lps = np.zeros((b, comp_width), dtype=np.float32)
    comp_mask = np.zeros((b, comp_width), dtype=bool)
    for i, prompt in enumerate(prompts):
      g0 = np.asarray(outputs_t0[str(i)].token_ids, dtype=np.int32)
      lp0 = np.asarray(outputs_t0[str(i)].logprobs, dtype=np.float32)
      env = np.asarray(env_toks[i], dtype=np.int32)
      g1 = np.asarray(outputs_t1[str(i)].token_ids, dtype=np.int32)
      lp1 = np.asarray(outputs_t1[str(i)].logprobs, dtype=np.float32)
      comp = np.concatenate([g0, env, g1])
      p_len = len(prompt)
      c_len = len(comp)
      full_tokens[i, prompt_width - p_len : prompt_width] = prompt
      full_tokens[i, prompt_width : prompt_width + c_len] = comp
      valid[i, prompt_width - p_len : prompt_width + c_len] = True
      positions[i, prompt_width - p_len : prompt_width + c_len] = np.arange(
          p_len + c_len, dtype=np.int32
      )
      sampler_lps[i, : len(g0)] = lp0
      comp_mask[i, : len(g0)] = True
      t1_start = len(g0) + len(env)
      sampler_lps[i, t1_start : t1_start + len(g1)] = lp1
      comp_mask[i, t1_start : t1_start + len(g1)] = True

    tokens_j = jnp.asarray(full_tokens)
    pos_j = jnp.asarray(positions)
    seg_j = jnp.asarray(valid, dtype=jnp.int32)
    comp_mask_j = jnp.asarray(comp_mask)
    target_ids_j = tokens_j[:, prompt_width:]
    temp_rows = jnp.full(target_ids_j.shape, temperature, dtype=jnp.float32)

    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def score_fn(param_state):
      m = nnx.merge(graphdef, param_state, rest)
      logits, _ = m(
          tokens_j,
          pos_j,
          None,
          None,
          segment_ids=seg_j,
          mesh=mesh,
      )
      comp_logits = logits[:, prompt_width - 1 : -1, :]
      return m.token_logprobs(comp_logits, target_ids_j, temp_rows, mesh=mesh)

    def train_loss_fn(param_state):
      lps = score_fn(param_state)
      loss = -jnp.sum(jnp.where(comp_mask_j, lps, 0.0)) / jnp.sum(comp_mask_j)
      return loss, lps

    with mesh:
      lps_b = np.asarray(jax.jit(score_fn)(params), dtype=np.float32)
      (_, lps_c_j), _ = jax.jit(
          jax.value_and_grad(train_loss_fn, has_aux=True)
      )(params)
      lps_c = np.asarray(lps_c_j, dtype=np.float32)

    diff_ab = np.where(comp_mask, np.abs(sampler_lps - lps_b), 0.0)
    exact_frac = float(np.mean(diff_ab[comp_mask] == 0.0))
    max_diff = float(np.max(diff_ab))
    if max_diff > 0.0:
      bad_lines = []
      for i in range(b):
        bad_pos = np.where(comp_mask[i] & (diff_ab[i] > 0.0))[0]
        if bad_pos.size:
          bad_lines.append(
              f'seq={i} (p_len={prompt_lens[i]}, env={len(env_toks[i])}): '
              f'{bad_pos.size}/{int(comp_mask[i].sum())} bad, '
              f'first_bad_comp_idx={bad_pos[:8].tolist()}, '
              f'max_diff={float(diff_ab[i].max()):.6g}'
          )
      self.fail(
          f'Path A vs B drift: exact_frac={exact_frac:.6f}, '
          f'max_diff={max_diff:.6g}\n' + '\n'.join(bad_lines)
      )
    np.testing.assert_array_equal(lps_b[comp_mask], lps_c[comp_mask])

  def test_three_party_zero_tim_server_mode_halo_stress_tpu(self):
    if jax.default_backend() != 'tpu' or jax.device_count() < 4:
      self.skipTest('requires 4 TPU devices')
    devices = np.asarray(jax.devices()[:4]).reshape(2, 2)
    mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))

    # Non-1024-aligned `V / TP` (`4224 / 2 = 2112 = 2 * 1024 + 64`) exercises
    # `_shifted_tile_stage` halo exchange in `canonical_logsoftmax`, combined
    # with `E = 32` (`e_loc = 8`), `server_mode` concurrent multi-turn arrivals,
    # variable-length chunked prefills, EOS stops, and `rl_common.compute_per_token_logps`.
    cfg = _make_moe_config(
        num_layers=2,
        embed_dim=2048,
        hidden_dim=768,
        num_heads=32,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=4224,
        num_experts=32,
        num_experts_per_tok=8,
        remat_config=qwen3_stock.RematConfig.DECODER,
        shd_config=qwen3_canon.get_tp_ep_sharding_config(
            tp_axis='tp', ep_axes=('fsdp', 'tp'), data_axis='fsdp'
        ),
        param_dtype=jnp.dtype(jnp.float32),
    )
    with mesh:
      model = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
          ragged_learner_bridge=True,
      )
      qwen3_canon.init_non_zero_mlp_weights(model, seed=211)

    temperature = 0.7
    pad_id = 0
    eos_id = 4223
    rollout_cfg = common_configs.RolloutConfig(
        top_k=None,
        top_p=1.0,
        temperature=temperature,
        return_logprobs=True,
        eos_tokens=[eos_id],
        rollout_vanilla_v2_kv_cache_page_size=128,
        rollout_vanilla_v2_max_num_seqs=4,
        rollout_vanilla_v2_max_num_batched_tokens=1024,
        rollout_vanilla_v2_chunked_prefill_length=256,
        rollout_vanilla_v2_num_scheduler_steps=1,
        rollout_vanilla_v2_zero_tim=True,
        rollout_vanilla_v2_hbm_utilization=0.12,
    )
    engine = engine_lib.LLMEngine(
        model,
        rollout_config=rollout_cfg,
        mesh=mesh,
        max_model_len=2048,
    )
    driver = driver_lib.VanillaInProcessDriver(engine)
    driver.start()
    try:
      rng = np.random.RandomState(314)
      num_episodes = 16
      init_lens = rng.randint(120, 620, size=num_episodes).tolist()
      init_prompts = [
          rng.randint(2, cfg.vocab_size - 2, size=n).tolist() for n in init_lens
      ]
      env_chunks = [
          [
              rng.randint(2, cfg.vocab_size - 2, size=int(rng.randint(20, 90))).tolist()
              for _ in range(2)
          ]
          for _ in range(num_episodes)
      ]
      turn_gen_lens = [
          [int(rng.randint(12, 48)) for _ in range(3)]
          for _ in range(num_episodes)
      ]

      def _run_episode(ep_idx: int):
        prompt = list(init_prompts[ep_idx])
        cur_prompt = list(prompt)
        comp_tokens = []
        comp_mask = []
        comp_lps = []
        for turn in range(3):
          req = request_lib.EngineRequest(
              request_id=f'ep{ep_idx}_t{turn}',
              prompt_token_ids=list(cur_prompt),
              sampling_params=request_lib.SamplingParams(
                  max_tokens=turn_gen_lens[ep_idx][turn],
                  temperature=temperature,
                  top_k=None,
                  top_p=1.0,
                  return_logprobs=True,
              ),
          )
          resp = driver.submit_request(req).result()
          gen = np.asarray(resp.token_ids, dtype=np.int32).tolist()
          lps = np.asarray(resp.logprobs, dtype=np.float32).tolist()
          comp_tokens.extend(gen)
          comp_mask.extend([1] * len(gen))
          comp_lps.extend(lps)
          cur_prompt.extend(gen)
          if turn < 2:
            env = env_chunks[ep_idx][turn]
            comp_tokens.extend(env)
            comp_mask.extend([0] * len(env))
            comp_lps.extend([0.0] * len(env))
            cur_prompt.extend(env)
        return prompt, comp_tokens, comp_mask, comp_lps

      with futures.ThreadPoolExecutor(max_workers=16) as pool:
        episodes = list(pool.map(_run_episode, range(num_episodes)))
    finally:
      driver.shutdown()

    prompt_width = 1024
    comp_width = 1024
    p_arr = np.full((num_episodes, prompt_width), pad_id, dtype=np.int32)
    c_arr = np.full((num_episodes, comp_width), pad_id, dtype=np.int32)
    p_mask = np.zeros((num_episodes, prompt_width), dtype=bool)
    c_attn_mask = np.zeros((num_episodes, comp_width), dtype=bool)
    c_loss_mask = np.zeros((num_episodes, comp_width), dtype=bool)
    sampler_lps = np.zeros((num_episodes, comp_width), dtype=np.float32)
    for i, (prompt, comp, mask, lps) in enumerate(episodes):
      p_len = len(prompt)
      c_len = len(comp)
      p_arr[i, prompt_width - p_len :] = prompt
      p_mask[i, prompt_width - p_len :] = True
      c_arr[i, :c_len] = comp
      c_attn_mask[i, :c_len] = True
      c_loss_mask[i, :c_len] = np.asarray(mask, dtype=bool)
      sampler_lps[i, :c_len] = lps

    token_mask = jnp.asarray(np.concatenate([p_mask, c_attn_mask], axis=1))
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    with mesh:
      lps_b = np.asarray(
          rl_common.compute_per_token_logps(
              graphdef,
              nnx.state(model),
              prompt_tokens=jnp.asarray(p_arr),
              completion_tokens=jnp.asarray(c_arr),
              pad_id=pad_id,
              eos_id=eos_id,
              stop_gradient=True,
              temperature=temperature,
              token_mask=token_mask,
          ),
          dtype=np.float32,
      )

    diff = np.where(c_loss_mask, np.abs(sampler_lps - lps_b), 0.0)
    exact_frac = float(np.mean(diff[c_loss_mask] == 0.0))
    max_diff = float(np.max(diff))
    if max_diff > 0.0:
      bad_lines = []
      for i in range(num_episodes):
        bad = np.where(c_loss_mask[i] & (diff[i] > 0.0))[0]
        if bad.size:
          bad_lines.append(
              f'ep={i} (p_len={len(episodes[i][0])}, c_len={len(episodes[i][1])}): '
              f'{bad.size}/{int(c_loss_mask[i].sum())} bad, '
              f'first_bad={bad[:8].tolist()}, max_diff={float(diff[i].max()):.6g}'
          )
      self.fail(
          f'Server-mode halo stress drift: exact_frac={exact_frac:.6f}, '
          f'max_diff={max_diff:.6g}\n' + '\n'.join(bad_lines)
      )

  def test_grpo_loss_fn_peft_trainer_zero_tim_tpu(self):
    if jax.default_backend() != 'tpu' or jax.device_count() < 4:
      self.skipTest('requires 4 TPU devices')
    devices = np.asarray(jax.devices()[:4]).reshape(2, 2)
    mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))

    cfg = _make_moe_config(
        num_layers=2,
        embed_dim=2048,
        hidden_dim=768,
        num_heads=32,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=4224,
        num_experts=32,
        num_experts_per_tok=8,
        remat_config=qwen3_stock.RematConfig.DECODER,
        shd_config=qwen3_canon.get_tp_ep_sharding_config(
            tp_axis='tp', ep_axes=('fsdp', 'tp'), data_axis='fsdp'
        ),
        param_dtype=jnp.dtype(jnp.float32),
    )
    with mesh:
      model = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
          ragged_learner_bridge=True,
      )
      qwen3_canon.init_non_zero_mlp_weights(model, seed=313)

    temperature = 0.7
    pad_id = 0
    eos_id = 4223
    rollout_cfg = common_configs.RolloutConfig(
        top_k=None,
        top_p=1.0,
        temperature=temperature,
        return_logprobs=True,
        eos_tokens=[eos_id],
        rollout_vanilla_v2_kv_cache_page_size=128,
        rollout_vanilla_v2_max_num_seqs=4,
        rollout_vanilla_v2_max_num_batched_tokens=1024,
        rollout_vanilla_v2_chunked_prefill_length=256,
        rollout_vanilla_v2_num_scheduler_steps=1,
        rollout_vanilla_v2_zero_tim=True,
        rollout_vanilla_v2_hbm_utilization=0.12,
    )
    engine = engine_lib.LLMEngine(
        model,
        rollout_config=rollout_cfg,
        mesh=mesh,
        max_model_len=2048,
    )

    algo_config = agentic_grpo_learner.GRPOConfig(
        num_generations=4,
        num_iterations=1,
        max_response_length=512,
        beta=0.0,
        epsilon=0.003,
        epsilon_high=0.005,
        loss_algo='gspo-token',
        sampler_is='token',
        sampler_is_threshold=2.0,
        use_rollout_logps=True,
    )
    algo_config.temperature = temperature

    train_cfg = common_configs.RLTrainingConfig(
        actor_optimizer=optax.adamw(learning_rate=1e-3),
        eval_every_n_steps=10**9,
        max_steps=4,
        mini_batch_size=4,
        train_micro_batch_size=2,
        compute_logps_micro_batch_size=2,
    )
    with mesh:
      trainer = rl_trainer.Trainer(
          model=model,
          optimizer=train_cfg.actor_optimizer,
          training_config=train_cfg,
          custom_checkpoint_metadata_fn=lambda: {'global_step': 1, 'role': 'actor'},
      )
    trainer.is_managed_externally = True
    trainer.with_loss_fn(
        lambda m, train_example, algo_config: algo_core.grpo_loss_fn(
            m,
            train_example,
            algo_config=algo_config,
            pad_id=pad_id,
            eos_id=eos_id,
            compute_logps_chunk_size=0,
        ),
        has_aux=True,
    )
    trainer.with_gen_model_input_fn(
        cast(Any, lambda x: {'train_example': x, 'algo_config': algo_config})
    )
    trainer.with_rl_metrics_to_log(
        cast(
            Any,
            {
                'sampler_trainer/exact_frac': rl_common.global_weighted_mean,
                'sampler_trainer/logp_diff_max': np.max,
                'train_vs_old/exact_frac': rl_common.mean_of_means,
                'train_vs_old/logp_diff_max': np.max,
            },
        )
    )

    def _collect_two_microbatches(step_seed: int):
      rng = np.random.RandomState(step_seed)
      num_eps = 8
      prompt_width = 512
      comp_width = 512
      driver = driver_lib.VanillaInProcessDriver(engine)
      driver.start()
      try:
        def _ep(idx: int):
          p = rng.randint(2, cfg.vocab_size - 2, size=int(rng.randint(150, 350))).tolist()
          cur = list(p)
          ct, cm, clp = [], [], []
          for turn in range(2):
            req = request_lib.EngineRequest(
                request_id=f's{step_seed}_e{idx}_t{turn}',
                prompt_token_ids=list(cur),
                sampling_params=request_lib.SamplingParams(
                    max_tokens=int(rng.randint(16, 40)),
                    temperature=temperature,
                    top_k=None,
                    top_p=1.0,
                    return_logprobs=True,
                ),
            )
            resp = driver.submit_request(req).result()
            gen = np.asarray(resp.token_ids, dtype=np.int32).tolist()
            lps = np.asarray(resp.logprobs, dtype=np.float32).tolist()
            ct.extend(gen)
            cm.extend([1] * len(gen))
            clp.extend(lps)
            cur.extend(gen)
            if turn == 0:
              # Include mid-sequence eos_id + env tokens just like FrozenLake!
              env = [eos_id] + rng.randint(2, cfg.vocab_size - 2, size=24).tolist()
              ct.extend(env)
              cm.extend([0] * len(env))
              clp.extend([0.0] * len(env))
              cur.extend(env)
          return p, ct, cm, clp

        with futures.ThreadPoolExecutor(max_workers=8) as pool:
          eps = list(pool.map(_ep, range(num_eps)))
      finally:
        driver.shutdown()

      micros = []
      for mb in range(2):
        sub = eps[mb * 4 : (mb + 1) * 4]
        p_arr = np.full((4, prompt_width), pad_id, dtype=np.int32)
        c_arr = np.full((4, comp_width), pad_id, dtype=np.int32)
        p_msk = np.zeros((4, prompt_width), dtype=bool)
        c_attn = np.zeros((4, comp_width), dtype=bool)
        c_loss = np.zeros((4, comp_width), dtype=np.int32)
        o_lps = np.zeros((4, comp_width), dtype=np.float32)
        for i, (p, ct, cm, clp) in enumerate(sub):
          p_arr[i, prompt_width - len(p) :] = p
          p_msk[i, prompt_width - len(p) :] = True
          c_arr[i, : len(ct)] = ct
          c_attn[i, : len(ct)] = True
          c_loss[i, : len(ct)] = cm
          o_lps[i, : len(ct)] = clp
        micros.append(
            agentic_rl_learner.TrainExample(
                prompt_ids=jnp.asarray(p_arr),
                prompt_mask=jnp.asarray(p_msk),
                completion_ids=jnp.asarray(c_arr),
                completion_mask=jnp.asarray(c_loss),
                ref_per_token_logps=None,
                advantages=jnp.asarray([1.0, -1.0, 0.5, -0.5], dtype=jnp.float32),
                old_per_token_logps=jnp.asarray(o_lps),
                policy_version=np.zeros((4,), dtype=np.int32),
                completion_attention_mask=jnp.asarray(c_attn),
                sampler_agreement_applied=False,
            )
        )
      return micros

    # Step 0 (theta_0) AND Step 1 (theta_1 after in-place AdamW update!).
    for step_idx in range(2):
      micros = _collect_two_microbatches(step_seed=500 + step_idx)
      engine.delete_kv_caches()
      with mesh:
        trainer.train(micros, eval_ds=None)
      buf = trainer._prev_buffered_train_metrics or trainer._buffered_train_metrics
      self.assertIsNotNone(buf)
      am = buf.additional_metrics
      ef_metrics = am['sampler_trainer/exact_frac'][0]
      mds = [
          float(np.asarray(rl_common._metric_scalar(v)))
          for v in am['sampler_trainer/logp_diff_max'][0]
      ]
      for mb_i, (ef_m, md) in enumerate(zip(ef_metrics, mds)):
        self.assertIsInstance(ef_m, sft_utils.WeightedMetric)
        assert isinstance(ef_m, sft_utils.WeightedMetric)
        exact_cnt = float(np.asarray(ef_m.unreduced_sum))
        total_cnt = float(np.asarray(ef_m.denominator))
        self.assertGreater(total_cnt, 0.0, msg=f'step={step_idx} mb={mb_i}')
        self.assertEqual(
            exact_cnt,
            total_cnt,
            msg=f'step={step_idx} mb={mb_i} exact={exact_cnt}/{total_cnt} max_diff={md}',
        )
        self.assertEqual(
            md,
            0.0,
            msg=f'step={step_idx} mb={mb_i} exact={exact_cnt}/{total_cnt} max_diff={md}',
        )
      engine.reset_kv_caches()


if __name__ == '__main__':
  absltest.main()
