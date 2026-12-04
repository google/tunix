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

"""The Zero-TIM canonical dispatch of `paged_attention` (CPU)."""

import sys
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from tunix.models import paged_attention
from tunix.models import paged_attention_jax


_CACHE = "cache"


def _inputs(
    q_lens,
    kv_lens=None,
    *,
    num_q_heads=8,
    num_kv_heads=4,
    head_dim=128,
    page_size=16,
    pages_per_seq=8,
    packing=2,
    max_num_tokens=None,
    active=None,
    dtype=jnp.bfloat16,
    seed=0,
):
  """Random operands of `len(q_lens)` sequences (as `paged_attention_test`)."""
  kv_lens = kv_lens or q_lens
  num_seqs = len(q_lens)
  active = num_seqs if active is None else active
  max_num_tokens = max_num_tokens or sum(q_lens)
  rng = np.random.default_rng(seed)
  pages = num_seqs * pages_per_seq + 3
  table = np.full((num_seqs, pages_per_seq), -1, np.int32)
  free = rng.permutation(pages)
  for s, n in enumerate(kv_lens):
    used = -(-n // page_size)
    table[s, :used], free = free[:used], free[used:]
  rand = lambda *shape: jnp.asarray(rng.normal(size=shape), dtype)
  return dict(
      queries=rand(max_num_tokens, num_q_heads, head_dim),
      keys=rand(max_num_tokens, num_kv_heads, head_dim),
      values=rand(max_num_tokens, num_kv_heads, head_dim),
      kv_cache=rand(
          pages, page_size, 2 * num_kv_heads // packing, packing, head_dim
      ),
      metadata=paged_attention.PagedAttnMetadata(
          page_indices={_CACHE: jnp.asarray(table)},
          kv_lens=jnp.asarray(kv_lens, jnp.int32),
          query_lens=jnp.asarray(q_lens, jnp.int32),
          distribution=jnp.asarray([[0, 0, active]], jnp.int32),
      ),
  )


def _fake_batched_rpa_modules(fake_kernel) -> dict[str, types.ModuleType]:
  """`sys.modules` entries resolving vendored Batched RPA to `fake_kernel`."""
  names = [
      "tunix.experimental.zero_tim_hijax",
      "tunix.experimental.zero_tim_hijax.tokamax",
      "tunix.experimental.zero_tim_hijax.tokamax.batched_rpa",
      "tunix.experimental.zero_tim_hijax.tokamax.batched_rpa.wrapper",
  ]
  modules = {name: types.ModuleType(name) for name in names}
  modules[names[-1]].ragged_paged_attention = fake_kernel  # pytype: disable=attribute-error
  for parent, child in zip(names, names[1:]):
    setattr(modules[parent], child.rsplit(".", 1)[1], modules[child])
  return modules


def _fake_tokamax_modules(fake_kernel) -> dict[str, types.ModuleType]:
  """`sys.modules` entries that resolve `tokamax.ops` to `fake_kernel`."""
  tokamax_mod = types.ModuleType("tokamax")
  ops_mod = types.ModuleType("tokamax.ops")
  ops_mod.ragged_paged_attention = fake_kernel  # pytype: disable=attribute-error
  tokamax_mod.ops = ops_mod  # pytype: disable=attribute-error
  return {"tokamax": tokamax_mod, "tokamax.ops": ops_mod}


class ZeroTimControlsTest(parameterized.TestCase):
  """`canonical=` / `kv_compute_size=` dispatch of `paged_attention`."""

  def _run(self, inputs, **kwargs):
    return paged_attention.paged_attention(
        **inputs, cache_name=_CACHE, backend="cpu", **kwargs
    )

  def test_canonical_preserves_decode_prefill_distribution_on_cpu(self):
    inputs = _inputs([1, 1, 5, 23], [30, 70, 5, 23])
    inputs["metadata"] = inputs["metadata"].replace(
        distribution=jnp.asarray([[2, 2, 4]], jnp.int32)
    )
    seen = []
    real = paged_attention_jax.paged_attention

    def spy(*args, **kwargs):
      seen.append(np.asarray(args[7]))  # distribution
      return real(*args, **kwargs)

    with mock.patch.object(paged_attention_jax, "paged_attention", spy):
      stock_out, stock_cache = self._run(inputs)
      canon_out, canon_cache = self._run(inputs, canonical=True)

    np.testing.assert_array_equal(seen[0], [2, 2, 4])
    np.testing.assert_array_equal(seen[1], [2, 2, 4])
    np.testing.assert_array_equal(np.asarray(canon_out), np.asarray(stock_out))
    np.testing.assert_array_equal(
        np.asarray(canon_cache), np.asarray(stock_cache)
    )

  @parameterized.named_parameters(
      ("default_kv_compute_size", None, 128),
      ("explicit_256", 256, 256),
  )
  def test_canonical_routes_tpu_to_vendored_batched_rpa(
      self, kv_compute_size, expected_kv_compute_size
  ):
    """Canonical TPU calls use vendored Batched RPA with is_zero_tim=True."""
    inputs = _inputs([1, 7], [20, 7])
    inputs["metadata"] = inputs["metadata"].replace(
        distribution=jnp.asarray([[1, 1, 2]], jnp.int32)
    )
    captured = {}

    def fake_batched_rpa(*args, **kwargs):
      captured["distribution"] = np.asarray(args[7])
      captured["kwargs"] = kwargs
      return jnp.zeros_like(args[0]), args[3]

    with mock.patch.dict(
        sys.modules, _fake_batched_rpa_modules(fake_batched_rpa)
    ):
      out, _ = paged_attention.paged_attention(
          **inputs,
          cache_name=_CACHE,
          backend="tpu",
          canonical=True,
          kv_compute_size=kv_compute_size,
          sm_scale=1.0,
      )

    self.assertEqual(out.shape, inputs["queries"].shape)
    # Batched RPA handles decode and prefill natively without forcing [0, 0, k].
    np.testing.assert_array_equal(captured["distribution"], [1, 1, 2])
    self.assertTrue(captured["kwargs"]["is_zero_tim"])
    self.assertEqual(
        captured["kwargs"]["kv_compute_size"], expected_kv_compute_size
    )
    self.assertTrue(captured["kwargs"]["update_kv_cache"])
    self.assertEqual(captured["kwargs"]["sm_scale"], 1.0)

  def test_stock_tpu_keeps_tokamax_ops_path(self):
    """Non-canonical TPU calls still route to `tokamax.ops`."""
    inputs = _inputs([1, 7], [20, 7])
    inputs["metadata"] = inputs["metadata"].replace(
        distribution=jnp.asarray([[1, 1, 2]], jnp.int32)
    )
    captured = {}

    def fake_tokamax(*args, **kwargs):
      captured["distribution"] = np.asarray(args[7])
      captured["kwargs"] = kwargs
      return jnp.zeros_like(args[0]), args[3]

    with mock.patch.dict(sys.modules, _fake_tokamax_modules(fake_tokamax)):
      paged_attention.paged_attention(
          **inputs, cache_name=_CACHE, backend="tpu", canonical=False
      )

    np.testing.assert_array_equal(captured["distribution"], [1, 1, 2])
    self.assertEqual(captured["kwargs"]["implementation"], "mosaic_tpu")
    self.assertNotIn("is_zero_tim", captured["kwargs"])


if __name__ == "__main__":
  absltest.main()
