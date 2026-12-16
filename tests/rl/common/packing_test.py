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

"""Tests for the type-agnostic packing core logic."""

import contextlib
import dataclasses
import importlib.abc
import importlib.machinery
import importlib.util
import os
import pathlib
import signal
import sys
import tempfile
import time
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.common import configs as common_configs
from tunix.rl.agentic.agents import agent_types
from tunix.rl.common import packing


def _item(
    prompt, completion, *, mask=None, adv=0.0, per_token=None, routed=None
):
  completion = np.asarray(completion, dtype=np.int32)
  return packing.PackItem(
      prompt_ids=np.asarray(prompt, dtype=np.int32),
      completion_ids=completion,
      completion_mask=(
          np.ones(completion.shape[0], dtype=np.float32)
          if mask is None
          else np.asarray(mask, dtype=np.float32)
      ),
      advantages=np.full(completion.shape[0], adv, dtype=np.float32),
      per_token=per_token or {},
      routed_experts=routed,
  )


def _routed(num_tokens, value, *, num_layers=2, top_k=2):
  return np.full((num_tokens, num_layers, top_k), value, dtype=np.int16)


class PackItemInvariantTest(absltest.TestCase):

  def test_rejects_completion_mask_of_wrong_legnth(self):
    with self.assertRaisesRegex(ValueError, "completion_mask must have length"):
      packing.PackItem(
          prompt_ids=np.arange(4, dtype=np.int32),
          completion_ids=np.arange(6, dtype=np.int32),
          completion_mask=np.ones(4, dtype=np.float32),
          advantages=np.zeros(6, dtype=np.float32),
      )

  def test_rejects_advantages_of_wrong_length(self):
    with self.assertRaisesRegex(ValueError, "advantages must have length"):
      packing.PackItem(
          prompt_ids=np.arange(2, dtype=np.int32),
          completion_ids=np.arange(3, dtype=np.int32),
          completion_mask=np.ones(3, dtype=np.float32),
          advantages=np.zeros(5, dtype=np.float32),
      )

  def test_rejects_2d_array(self):
    with self.assertRaisesRegex(ValueError, "must be a 1D numpy array"):
      packing.PackItem(
          prompt_ids=np.zeros((1, 2), dtype=np.int32),
          completion_ids=np.arange(3, dtype=np.int32),
          completion_mask=np.ones(3, dtype=np.float32),
          advantages=np.zeros(3, dtype=np.float32),
      )

  def test_rejects_unknown_per_token_field(self):
    with self.assertRaisesRegex(ValueError, "Unknown per-token field"):
      _item([1, 2], [3, 4], per_token={"invalid_key": np.zeros(2, np.float32)})

  def test_rejects_non_1d_per_token(self):
    with self.assertRaisesRegex(ValueError, "1D numpy array"):
      _item([1, 2], [3, 4], per_token={"returns": np.zeros((2, 1), np.float32)})

  def test_rejects_per_token_of_wrong_length(self):
    with self.assertRaisesRegex(
        ValueError, "must be a 1D numpy array or shape"
    ):
      _item([1, 2], [3, 4], per_token={"returns": np.zeros(5, np.float32)})

  def test_rejects_routed_experts_shorter_than_sequence_minus_one(self):
    # Routing is sequence-aligned (p + c - 1 or p + c), not completion-aligned
    # (c).
    with self.assertRaisesRegex(
        ValueError, r"\(p \+ c - 1 or p \+ c, num_layers, top_k\)"
    ):
      _item([1, 2], [3, 4], routed=_routed(2, 0))

  def test_rejects_routed_experts_exceeding_sequence_length(self):
    with self.assertRaisesRegex(
        ValueError, r"\(p \+ c - 1 or p \+ c, num_layers, top_k\)"
    ):
      _item([1, 2], [3, 4], routed=_routed(5, 0))

  def test_accepts_prefix_routed_experts(self):
    item = _item([1, 2], [3, 4], routed=_routed(3, 0))
    self.assertEqual(item.routed_experts.shape, (3, 2, 2))

  def test_rejects_routed_experts_of_wrong_rank(self):
    with self.assertRaisesRegex(ValueError, "routed_experts"):
      _item([1], [2], routed=np.zeros((2, 4), dtype=np.int16))

  def test_rejects_unpaired_or_invalid_topk(self):
    with self.assertRaisesRegex(ValueError, "set together"):
      packing.PackItem(
          prompt_ids=np.array([1], dtype=np.int32),
          completion_ids=np.array([2], dtype=np.int32),
          completion_mask=np.array([1.0], dtype=np.float32),
          advantages=np.array([1.0], dtype=np.float32),
          old_topk_token_ids=np.array([[2, 3]], dtype=np.int32),
      )
    with self.assertRaisesRegex(ValueError, "set together"):
      packing.PackItem(
          prompt_ids=np.array([1], dtype=np.int32),
          completion_ids=np.array([2], dtype=np.int32),
          completion_mask=np.array([1.0], dtype=np.float32),
          advantages=np.array([1.0], dtype=np.float32),
          old_topk_logps=np.array([[-0.5, -1.0]], dtype=np.float32),
      )
    for ids, logps, msg in (
        (
            np.array([2, 3], dtype=np.int32),
            np.array([[-0.5, -1.0]], dtype=np.float32),
            "2D numpy array",
        ),
        (
            np.zeros((2, 2), dtype=np.int32),
            np.zeros((2, 2), dtype=np.float32),
            "2D numpy array",
        ),
        (
            np.zeros((1, 0), dtype=np.int32),
            np.zeros((1, 0), dtype=np.float32),
            "2D numpy array",
        ),
        (
            np.zeros((1, 2), dtype=np.int32),
            np.zeros((1, 3), dtype=np.float32),
            "does not match",
        ),
    ):
      with self.subTest(msg=msg, ids_shape=ids.shape, logps_shape=logps.shape):
        with self.assertRaisesRegex(ValueError, msg):
          packing.PackItem(
              prompt_ids=np.array([1], dtype=np.int32),
              completion_ids=np.array([2], dtype=np.int32),
              completion_mask=np.array([1.0], dtype=np.float32),
              advantages=np.array([1.0], dtype=np.float32),
              old_topk_token_ids=ids,
              old_topk_logps=logps,
          )

  def test_normalizes_topk_dtype_and_contiguity(self):
    ids_f = np.asfortranarray(np.array([[2, 3], [4, 5]], dtype=np.int64))
    logps_f = np.asfortranarray(
        np.array([[-0.1, -1.0], [-0.2, -1.5]], dtype=np.float64)
    )
    item = packing.PackItem(
        prompt_ids=np.array([1], dtype=np.int32),
        completion_ids=np.array([2, 4], dtype=np.int32),
        completion_mask=np.array([1.0, 1.0], dtype=np.float32),
        advantages=np.array([0.5, 0.5], dtype=np.float32),
        old_topk_token_ids=ids_f,
        old_topk_logps=logps_f,
    )
    assert item.old_topk_token_ids is not None
    assert item.old_topk_logps is not None
    self.assertEqual(item.old_topk_token_ids.dtype, np.int32)
    self.assertEqual(item.old_topk_logps.dtype, np.float32)
    self.assertTrue(item.old_topk_token_ids.flags.c_contiguous)
    self.assertTrue(item.old_topk_logps.flags.c_contiguous)


class PackCarriedFieldsTest(absltest.TestCase):

  def test_all_or_nothing(self):
    self.assertEqual(packing.carried_per_token_fields([_item([1], [2])]), ())
    both = [
        _item([1], [2], per_token={"returns": np.zeros(1, np.float32)}),
        _item([3], [4], per_token={"returns": np.zeros(1, np.float32)}),
    ]
    self.assertEqual(
        packing.carried_per_token_fields(both),
        ("returns",),
    )

  def test_partial_population_errors(self):
    items = [
        _item([1], [2], per_token={"returns": np.zeros(1, np.float32)}),
        _item([3], [4]),
    ]
    with self.assertRaisesRegex(ValueError, "Some but not all"):
      packing.carried_per_token_fields(items)


class PackCoreTest(absltest.TestCase):

  def test_row_layout(self):
    items = [
        _item([1, 2], [3, 4, 5], adv=1.5),
        _item([6], [7, 8], adv=0.5),
    ]
    [[row]] = packing.pack_core(items, budget=10, pack_size=1)
    np.testing.assert_array_equal(row.ids, [1, 2, 3, 4, 5, 6, 7, 8, 0, 0])
    np.testing.assert_array_equal(
        row.segment_ids, [1, 1, 1, 1, 1, 2, 2, 2, 0, 0]
    )
    np.testing.assert_array_equal(
        row.segment_positions, [0, 1, 2, 3, 4, 0, 1, 2, 0, 0]
    )
    np.testing.assert_array_equal(
        row.prompt_mask, [1, 1, 0, 0, 0, 1, 0, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        row.completion_mask, [0, 0, 1, 1, 1, 0, 1, 1, 0, 0]
    )
    np.testing.assert_array_equal(
        row.segment_ids > 0, [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    )
    np.testing.assert_allclose(
        row.advantages, [0.0, 0.0, 1.5, 1.5, 1.5, 0.0, 0.5, 0.5, 0.0, 0.0]
    )
    self.assertEqual(row.num_real_segments, 2)

  def test_reserve_non_action_mask_zeros(self):
    items = [_item([1], [2, 3, 4], mask=[1, 0, 1], adv=2.0)]
    [[row]] = packing.pack_core(items, budget=6, pack_size=1)
    np.testing.assert_array_equal(row.ids, [1, 2, 3, 4, 0, 0])
    np.testing.assert_array_equal(row.prompt_mask, [1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(row.completion_mask, [0, 1, 0, 1, 0, 0])
    np.testing.assert_array_equal(row.segment_ids, [1, 1, 1, 1, 0, 0])
    np.testing.assert_allclose(row.advantages, [0, 2, 2, 2, 0, 0])

  def test_packed_chunk_with_dummy_rows(self):
    items = [_item([1], [2])]
    [rows] = packing.pack_core(items, budget=4, pack_size=3)
    self.assertLen(rows, 3)
    self.assertEqual(rows[0].num_real_segments, 1)
    for row in rows[1:]:
      self.assertEqual(row.num_real_segments, 0)
      np.testing.assert_array_equal(row.completion_mask, np.zeros(4))
      np.testing.assert_array_equal(row.prompt_mask, np.zeros(4))
      np.testing.assert_array_equal(row.segment_ids, np.zeros(4))

  def test_oversized_sequence_errors(self):
    with self.assertRaisesRegex(ValueError, "exceeding budget"):
      packing.pack_core([_item(np.arange(5), np.arange(5))], budget=8)

  def test_max_segments_bound_row_segment_count(self):
    items = [_item([i], [i]) for i in range(4)]
    chunks = packing.pack_core(
        items, budget=64, pack_size=1, max_segments_per_packed_row=2
    )
    self.assertLen(chunks, 2)
    for [row] in chunks:
      self.assertEqual(row.num_real_segments, 2)

  def test_every_item_is_packed_only_once(self):
    rng = np.random.default_rng(0)
    items = [
        _item(
            np.arange(int(rng.integers(1, 8))),
            np.arange(int(rng.integers(1, 8))),
        )
        for _ in range(37)
    ]
    chunks = packing.pack_core(items, budget=32, pack_size=2)
    total_segments = sum(r.num_real_segments for c in chunks for r in c)
    self.assertEqual(total_segments, len(items))
    total_tokens = sum(
        int((r.segment_ids > 0).sum()) for c in chunks for r in c
    )
    self.assertEqual(total_tokens, sum(i.num_tokens for i in items))

  def test_empty_items_returns_empty_list(self):
    self.assertEmpty(packing.pack_core([], budget=16))

  def test_invalid_arguments_raise(self):
    item = _item([1], [2])
    with self.assertRaisesRegex(ValueError, "Budget must be positive"):
      packing.pack_core([item], budget=0)
    with self.assertRaisesRegex(ValueError, "Pack size must be positive"):
      packing.pack_core([item], budget=10, pack_size=0)
    with self.assertRaisesRegex(
        ValueError, "Max segments per packed row must be positive"
    ):
      packing.pack_core([item], budget=10, max_segments_per_packed_row=0)

  def test_pack_bin_exceeds_budget_raises(self):
    items = [_item([1] * 5, [2] * 6)]  # num_tokens = 11 > 10
    with self.assertRaisesRegex(ValueError, "exceeds budget"):
      packing.pack_bin(items, budget=10, pad_id=0, carried=())

  def test_carried_per_token_fields_in_packed_row(self):
    items = [
        _item(
            [1, 2],
            [3, 4],
            adv=1.0,
            per_token={
                "returns": np.array([2.0, 2.5], dtype=np.float32),
                "old_values": np.array([1.0, 1.2], dtype=np.float32),
            },
        ),
        _item(
            [5],
            [6],
            adv=0.5,
            per_token={
                "returns": np.array([3.0], dtype=np.float32),
                "old_values": np.array([2.0], dtype=np.float32),
            },
        ),
    ]
    [[row]] = packing.pack_core(items, budget=8, pack_size=1)
    # Total tokens: (2+2) + (1+1) = 6 tokens, 2 padded.
    # Item 1 completion spans [2:4], Item 2 completion spans [5:6].
    np.testing.assert_allclose(
        row.per_token["returns"], [0.0, 0.0, 2.0, 2.5, 0.0, 3.0, 0.0, 0.0]
    )
    np.testing.assert_allclose(
        row.per_token["old_values"], [0.0, 0.0, 1.0, 1.2, 0.0, 2.0, 0.0, 0.0]
    )

  def test_custom_pad_id(self):
    items = [_item([1], [2])]
    [[row]] = packing.pack_core(items, budget=5, pad_id=99)
    np.testing.assert_array_equal(row.ids, [1, 2, 99, 99, 99])

  def test_exact_budget_item(self):
    items = [_item([1, 2], [3, 4, 5, 6])]  # total = 6 tokens
    [[row]] = packing.pack_core(items, budget=6)
    np.testing.assert_array_equal(row.ids, [1, 2, 3, 4, 5, 6])
    self.assertTrue(np.all(row.segment_ids == 1))
    self.assertEqual(row.num_real_segments, 1)

  def test_policy_version_propagation(self):
    item = packing.PackItem(
        prompt_ids=np.array([1], dtype=np.int32),
        completion_ids=np.array([2], dtype=np.int32),
        completion_mask=np.array([1], dtype=np.float32),
        advantages=np.array([1.0], dtype=np.float32),
        policy_version=np.array([42]),
    )
    [[row]] = packing.pack_core([item], budget=4)
    np.testing.assert_array_equal(row.policy_version, np.array([42]))

  def test_pack_chunk_rows_share_contiguous_base_buffers(self):
    items = [
        _item(
            [1, 2],
            [3, 4],
            adv=1.0,
            per_token={"returns": np.array([2.0, 3.0], dtype=np.float32)},
        ),
        _item(
            [5, 6],
            [7, 8],
            adv=0.5,
            per_token={"returns": np.array([4.0, 5.0], dtype=np.float32)},
        ),
    ]
    [rows] = packing.pack_core(items, budget=4, pack_size=2)
    self.assertIsInstance(rows, packing.PackedChunk)
    self.assertLen(rows, 2)
    for attr in (
        "ids",
        "prompt_mask",
        "completion_mask",
        "advantages",
        "segment_ids",
        "segment_positions",
    ):
      base = getattr(rows, attr)
      self.assertEqual(base.shape, (2, 4))
      self.assertIs(getattr(rows[0], attr).base, base)
      self.assertIs(getattr(rows[1], attr).base, base)
    returns_base = rows.per_token["returns"]
    self.assertEqual(returns_base.shape, (2, 4))
    self.assertIs(rows[0].per_token["returns"].base, returns_base)
    self.assertIs(rows[1].per_token["returns"].base, returns_base)

  def test_invalid_segment_alignment_boundary_raises(self):
    with self.assertRaisesRegex(
        ValueError, "segment_alignment_boundary must be positive"
    ):
      packing.pack_core(
          [_item([1], [2])], budget=10, segment_alignment_boundary=0
      )

  def test_cpp_extension_and_python_fallback_produce_identical_chunks(self):
    self.assertIsNotNone(packing._packing_ext)
    rng = np.random.default_rng(123)
    valid_items = [
        _item(
            np.arange(p_len := int(rng.integers(1, 25)), dtype=np.int32),
            np.arange(c_len := int(rng.integers(1, 35)), dtype=np.int32),
            adv=float(rng.uniform(-1.0, 1.0)),
            per_token={"returns": np.ones(c_len, dtype=np.float32) * 0.5},
            routed=_routed(p_len + c_len - 1, idx % 7),
        )
        for idx in range(24)
    ]
    cpp_chunks = packing.pack_core(
        valid_items, budget=128, pack_size=3, segment_alignment_boundary=16
    )
    orig_ext = packing._packing_ext
    try:
      packing._packing_ext = None
      py_chunks = packing.pack_core(
          valid_items, budget=128, pack_size=3, segment_alignment_boundary=16
      )
    finally:
      packing._packing_ext = orig_ext

    self.assertEqual(len(cpp_chunks), len(py_chunks))
    for c_chunk, p_chunk in zip(cpp_chunks, py_chunks):
      np.testing.assert_array_equal(c_chunk.ids, p_chunk.ids)
      np.testing.assert_array_equal(c_chunk.prompt_mask, p_chunk.prompt_mask)
      np.testing.assert_array_equal(
          c_chunk.completion_mask, p_chunk.completion_mask
      )
      np.testing.assert_allclose(c_chunk.advantages, p_chunk.advantages)
      np.testing.assert_array_equal(c_chunk.segment_ids, p_chunk.segment_ids)
      np.testing.assert_array_equal(
          c_chunk.segment_positions, p_chunk.segment_positions
      )
      np.testing.assert_allclose(
          c_chunk.per_token["returns"], p_chunk.per_token["returns"]
      )
      np.testing.assert_array_equal(
          c_chunk.routed_experts, p_chunk.routed_experts
      )
      self.assertEqual(c_chunk.num_real_segments, p_chunk.num_real_segments)

  def test_missing_packing_ext_falls_back_while_corrupt_so_raises_import_error(
      self,
  ):
    assert packing.__file__ is not None
    packing_src_path = pathlib.Path(packing.__file__)
    target_names = frozenset({
        "tunix.rl.common._packing_ext",
        f"{packing.__package__}._packing_ext",
    })

    class _MissingExtFinder(importlib.abc.MetaPathFinder):

      def find_spec(self, fullname, path, target=None):
        del path, target
        if fullname in target_names:
          raise ModuleNotFoundError(
              f"No module named {fullname!r}", name=fullname
          )
        return None

    saved_modules = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name in target_names
    }
    # `from <package> import _packing_ext` reads a bound package attribute
    # before it consults `sys.meta_path`, so unbind it from each parent package
    # for the probes below to reach the finders.
    saved_attrs = {}
    for name in target_names:
      parent_name, _, attr = name.rpartition(".")
      parent = sys.modules.get(parent_name)
      if parent is not None and attr in parent.__dict__:
        saved_attrs[(parent_name, attr)] = parent.__dict__.pop(attr)
    try:
      with mock.patch.object(
          sys, "meta_path", [_MissingExtFinder(), *sys.meta_path]
      ):
        unbuilt_spec = importlib.util.spec_from_file_location(
            "_tunix_packing_unbuilt_probe", packing_src_path
        )
        assert unbuilt_spec is not None and unbuilt_spec.loader is not None
        unbuilt_mod = importlib.util.module_from_spec(unbuilt_spec)
        sys.modules[unbuilt_spec.name] = unbuilt_mod
        try:
          unbuilt_spec.loader.exec_module(unbuilt_mod)
        finally:
          sys.modules.pop(unbuilt_spec.name, None)
        self.assertIsNone(unbuilt_mod._packing_ext)
        [[row]] = unbuilt_mod.pack_core(
            [
                unbuilt_mod.PackItem(
                    prompt_ids=np.array([1, 2], dtype=np.int32),
                    completion_ids=np.array([3, 4], dtype=np.int32),
                    completion_mask=np.ones(2, dtype=np.float32),
                    advantages=np.ones(2, dtype=np.float32),
                )
            ],
            budget=6,
            pack_size=1,
        )
        np.testing.assert_array_equal(row.ids, [1, 2, 3, 4, 0, 0])

      with tempfile.TemporaryDirectory() as tmp_dir:
        corrupt_so = pathlib.Path(tmp_dir) / "_packing_ext.abi3.so"
        corrupt_so.write_bytes(b"corrupt-elf-shared-object")

        class _CorruptExtFinder(importlib.abc.MetaPathFinder):

          def find_spec(self, fullname, path, target=None):
            del path, target
            if fullname in target_names:
              loader = importlib.machinery.ExtensionFileLoader(
                  fullname, str(corrupt_so)
              )
              return importlib.util.spec_from_loader(fullname, loader)
            return None

        with mock.patch.object(
            sys, "meta_path", [_CorruptExtFinder(), *sys.meta_path]
        ):
          broken_spec = importlib.util.spec_from_file_location(
              "_tunix_packing_corrupt_probe", packing_src_path
          )
          assert broken_spec is not None and broken_spec.loader is not None
          broken_mod = importlib.util.module_from_spec(broken_spec)
          sys.modules[broken_spec.name] = broken_mod
          try:
            with self.assertRaises(ImportError) as cm:
              broken_spec.loader.exec_module(broken_mod)
            self.assertNotIsInstance(cm.exception, ModuleNotFoundError)
          finally:
            sys.modules.pop(broken_spec.name, None)
    finally:
      sys.modules.update(saved_modules)
      for (parent_name, attr), value in saved_attrs.items():
        setattr(sys.modules[parent_name], attr, value)


class PackRoutedExpertsTest(absltest.TestCase):

  def test_no_routing_leaves_rows_without_routed_experts(self):
    [rows] = packing.pack_core([_item([1], [2])], budget=4, pack_size=2)
    for row in rows:
      self.assertIsNone(row.routed_experts)

  def test_routing_is_sequence_aligned_and_dummy_rows_unset(self):
    experts1 = np.arange(3 * 2 * 2, dtype=np.int16).reshape(3, 2, 2)
    experts2 = np.arange(100, 100 + 2 * 2 * 2, dtype=np.int16).reshape(2, 2, 2)
    items = [
        _item([1], [2, 3], routed=experts1),
        _item([4], [5], routed=experts2),
    ]
    [rows] = packing.pack_core(items, budget=6, pack_size=2)
    row0, row1 = rows
    self.assertEqual(row0.routed_experts.shape, (6, 2, 2))
    self.assertEqual(row0.routed_experts.dtype, np.int16)
    np.testing.assert_array_equal(row0.routed_experts[:3], experts1)
    np.testing.assert_array_equal(row0.routed_experts[3:5], experts2)
    np.testing.assert_array_equal(
        row0.routed_experts[5:], agent_types.UNSET_ROUTED_EXPERT
    )
    # The dummy row in the same chunk keeps the same structure, all unset.
    self.assertEqual(row1.routed_experts.shape, (6, 2, 2))
    np.testing.assert_array_equal(
        row1.routed_experts, agent_types.UNSET_ROUTED_EXPERT
    )
    # Rows are views into one contiguous `[n_bins, budget, L, K]` buffer.
    self.assertEqual(rows.routed_experts.shape, (2, 6, 2, 2))
    self.assertIs(row0.routed_experts.base, rows.routed_experts)
    self.assertIs(row1.routed_experts.base, rows.routed_experts)

  def test_routing_less_item_is_unset_without_dropping_chunk_routing(self):
    items = [
        _item([1], [2, 3], routed=_routed(3, 7)),
        _item([4], [5]),
    ]
    [[row]] = packing.pack_core(items, budget=6, pack_size=1)
    np.testing.assert_array_equal(row.routed_experts[:3], 7)
    np.testing.assert_array_equal(
        row.routed_experts[3:], agent_types.UNSET_ROUTED_EXPERT
    )

  def test_prefix_routed_experts_leaves_trailing_segment_tokens_unset(self):
    experts1 = np.arange(3 * 2 * 2, dtype=np.int16).reshape(3, 2, 2)
    experts2 = np.arange(100, 100 + 2 * 2 * 2, dtype=np.int16).reshape(2, 2, 2)
    items = [
        _item([1, 2], [3, 4], routed=experts1),
        _item([5], [6, 7], routed=experts2),
    ]
    [[row]] = packing.pack_core(items, budget=8, pack_size=1)
    np.testing.assert_array_equal(row.routed_experts[:3], experts1)
    np.testing.assert_array_equal(
        row.routed_experts[3:4], agent_types.UNSET_ROUTED_EXPERT
    )
    np.testing.assert_array_equal(row.routed_experts[4:6], experts2)
    np.testing.assert_array_equal(
        row.routed_experts[6:], agent_types.UNSET_ROUTED_EXPERT
    )

  def test_mismatched_routing_shapes_raise(self):
    items = [
        _item([1], [2], routed=_routed(2, 0, top_k=2)),
        _item([3], [4], routed=_routed(2, 0, top_k=4)),
    ]
    with self.assertRaisesRegex(ValueError, "disagree on routed_experts"):
      packing.pack_core(items, budget=8)

  def test_routed_experts_shape(self):
    self.assertIsNone(packing.routed_experts_shape([_item([1], [2])]))
    self.assertEqual(
        packing.routed_experts_shape(
            [_item([1], [2]), _item([3], [4], routed=_routed(2, 0, top_k=8))]
        ),
        (2, 8),
    )


class PackSegmentAlignmentTest(absltest.TestCase):

  def test_align_offset(self):
    self.assertEqual(packing.align_offset(0, 64), 0)
    self.assertEqual(packing.align_offset(1, 64), 64)
    self.assertEqual(packing.align_offset(64, 64), 64)
    self.assertEqual(packing.align_offset(65, 64), 128)
    self.assertEqual(packing.align_offset(7, 1), 7)

  def test_default_is_unaligned(self):
    self.assertEqual(packing.DEFAULT_SEGMENT_ALIGNMENT_BOUNDARY, 1)

  def test_segments_start_on_alignment_boundary_with_padded_gaps(self):
    # FFD sorts descending by length:
    #   seg 1 (70 = 20p + 50c): [0:70],    gap [70:128]
    #   seg 2 (50 = 10p + 40c): [128:178], gap [178:192]
    #   seg 3 (20 =  5p + 15c): [192:212], trailing pad [212:256]
    pad_id = 77
    items = [
        _item([11] * 10, [12] * 40, adv=1.5, routed=_routed(50, 1)),
        _item([21] * 20, [22] * 50, adv=2.5, routed=_routed(70, 2)),
        _item([31] * 5, [32] * 15, adv=3.5, routed=_routed(20, 3)),
    ]
    [[row]] = packing.pack_core(
        items,
        budget=256,
        pack_size=1,
        pad_id=pad_id,
        segment_alignment_boundary=64,
    )
    self.assertEqual(row.num_real_segments, 3)
    for seg_id, start, length, routed_value in (
        (1, 0, 70, 2),
        (2, 128, 50, 1),
        (3, 192, 20, 3),
    ):
      idx = np.flatnonzero(row.segment_ids == seg_id)
      np.testing.assert_array_equal(idx, np.arange(start, start + length))
      np.testing.assert_array_equal(
          row.segment_positions[idx], np.arange(length)
      )
      np.testing.assert_array_equal(row.routed_experts[idx], routed_value)
    for lo, hi in ((70, 128), (178, 192), (212, 256)):
      np.testing.assert_array_equal(row.segment_ids[lo:hi], 0)
      np.testing.assert_array_equal(row.segment_positions[lo:hi], 0)
      np.testing.assert_array_equal(row.completion_mask[lo:hi], 0)
      np.testing.assert_array_equal(row.prompt_mask[lo:hi], 0)
      np.testing.assert_array_equal(row.advantages[lo:hi], 0)
      np.testing.assert_array_equal(row.ids[lo:hi], pad_id)
      np.testing.assert_array_equal(
          row.routed_experts[lo:hi], agent_types.UNSET_ROUTED_EXPERT
      )

  def test_exact_multiple_leaves_no_gap(self):
    items = [
        _item(np.ones(24), np.ones(40)),  # 64 tokens.
        _item(np.ones(10), np.ones(20)),  # 30 tokens.
    ]
    [[row]] = packing.pack_core(
        items, budget=128, pack_size=1, segment_alignment_boundary=64
    )
    np.testing.assert_array_equal(row.segment_ids[:64], 1)
    np.testing.assert_array_equal(row.segment_ids[64:94], 2)
    np.testing.assert_array_equal(row.segment_ids[94:], 0)

  def test_alignment_counts_against_budget(self):
    # 10 + 10 tokens fit a 64-token row unaligned, but aligned the second
    # segment would need [64:74], so it spills to the next chunk.
    items = [_item(np.ones(4), np.ones(6)), _item(np.ones(4), np.ones(6))]
    self.assertLen(packing.pack_core(items, budget=64, pack_size=1), 1)
    chunks = packing.pack_core(
        items, budget=64, pack_size=1, segment_alignment_boundary=64
    )
    self.assertLen(chunks, 2)
    for [row] in chunks:
      self.assertEqual(row.num_real_segments, 1)

  def test_full_budget_first_segment_needs_no_alignment(self):
    [[row]] = packing.pack_core(
        [_item(np.ones(100), np.ones(156))],
        budget=256,
        segment_alignment_boundary=64,
    )
    np.testing.assert_array_equal(row.segment_ids, 1)

  def test_every_item_is_packed_only_once_with_alignment(self):
    rng = np.random.default_rng(0)
    items = [
        _item(
            np.arange(int(rng.integers(1, 40))),
            np.arange(int(rng.integers(1, 40))),
        )
        for _ in range(37)
    ]
    chunks = packing.pack_core(
        items, budget=256, pack_size=2, segment_alignment_boundary=16
    )
    self.assertEqual(
        sum(r.num_real_segments for c in chunks for r in c), len(items)
    )
    self.assertEqual(
        sum(int((r.segment_ids > 0).sum()) for c in chunks for r in c),
        sum(i.num_tokens for i in items),
    )
    for c in chunks:
      for r in c:
        starts = np.flatnonzero(r.segment_positions == 0)
        starts = starts[r.segment_ids[starts] > 0]
        np.testing.assert_array_equal(starts % 16, 0)

  def test_pack_bin_rejects_bin_that_overflows_once_aligned(self):
    items = [_item(np.ones(4), np.ones(6)), _item(np.ones(4), np.ones(6))]
    with self.assertRaisesRegex(ValueError, "exceeds budget"):
      packing.pack_bin(
          items, budget=64, pad_id=0, carried=(), segment_alignment_boundary=64
      )
    with self.assertRaisesRegex(ValueError, "exceeds budget"):
      packing.pack_bin(
          items, budget=16, pad_id=0, carried=(), segment_alignment_boundary=64
      )

  def test_invalid_inputs_raise_value_error_in_cpp_extension(self):
    self.assertIsNotNone(packing._packing_ext)
    bad_mask = _item([1, 2], [3, 4, 5])
    object.__setattr__(
        bad_mask, "completion_mask", np.array([1.0], dtype=np.float32)
    )
    with self.assertRaisesRegex(ValueError, "completion_mask and advantages"):
      packing.pack_chunk([[bad_mask]], budget=8, pad_id=0, carried=())

    bad_pt = _item([1, 2], [3, 4, 5])
    bad_pt.per_token["logps"] = np.array([0.1], dtype=np.float32)
    with self.assertRaisesRegex(ValueError, "per_token array length"):
      packing.pack_chunk([[bad_pt]], budget=8, pad_id=0, carried=("logps",))

    bad_routed = _item([1, 2], [3, 4])
    object.__setattr__(
        bad_routed, "routed_experts", np.zeros((4, 2), dtype=np.int16)
    )
    with self.assertRaisesRegex(ValueError, "at least 3 dimensions"):
      packing._packing_ext.pack_chunk_fast(
          [[bad_routed]], [], 8, 0, 1, (2, 2)
      )

    with self.assertRaisesRegex(ValueError, "pack_size must be positive"):
      packing._packing_ext.pack_sequence_chunks_fast(
          [_item([1], [2])], [], 8, 0, 4, 0, 1, 0
      )

  def test_encode_and_decode_routed_experts_uint8_uint10_int16(self):
    self.assertIsNotNone(packing._packing_ext)
    rng = np.random.default_rng(123)

    # 1. Mode 1: uint8 (max expert <= 254, any K)
    raw_u8 = rng.integers(-1, 255, size=(12, 4, 6), dtype=np.int16)
    raw_u8[2] = agent_types.UNSET_ROUTED_EXPERT
    enc_u8 = packing.encode_routed_experts(raw_u8)
    self.assertEqual(enc_u8.dtype, np.uint8)
    self.assertEqual(enc_u8.shape, (12, 4, 6))
    np.testing.assert_array_equal(enc_u8[2], 0)
    dec_u8 = packing.decode_routed_experts(enc_u8)
    self.assertEqual(dec_u8.dtype, np.int16)
    np.testing.assert_array_equal(dec_u8, raw_u8)

    # 2. Mode 2: uint10 (255 <= max expert <= 1022, K % 4 == 0)
    raw_u10 = rng.integers(-1, 1023, size=(10, 4, 8), dtype=np.int16)
    raw_u10[0, 0, 0] = 511
    raw_u10[3] = agent_types.UNSET_ROUTED_EXPERT
    enc_u10 = packing.encode_routed_experts(raw_u10)
    self.assertEqual(enc_u10.dtype, np.uint8)
    self.assertEqual(enc_u10.shape, (10, 4, 2, 5))
    np.testing.assert_array_equal(enc_u10[3], 0)
    dec_u10 = packing.decode_routed_experts(enc_u10)
    self.assertEqual(dec_u10.dtype, np.int16)
    np.testing.assert_array_equal(dec_u10, raw_u10)

    # 3. Fallback: int16 (max expert >= 1023 or K % 4 != 0 when max >= 255)
    raw_i16 = rng.integers(-1, 2048, size=(6, 4, 8), dtype=np.int32)
    raw_i16[0, 0, 0] = 1500
    enc_i16 = packing.encode_routed_experts(raw_i16)
    self.assertEqual(enc_i16.dtype, np.int16)
    self.assertEqual(enc_i16.shape, (6, 4, 8))
    np.testing.assert_array_equal(
        packing.decode_routed_experts(enc_i16), raw_i16.astype(np.int16)
    )
    # 255 <= max <= 1022 with K % 4 != 0 (e.g., K=1, 2, 3, 5, 6, 7, 10 for
    # tail-only rem=1/2/3 and Qwen3.5-397B-A17B) packs into byte-exact uint10
    # (T, L, 1, ceil(10*K/8)).
    non_div4_cases: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k_non_div4 in (1, 2, 3, 5, 6, 7, 10):
      raw_k_non_div4 = rng.integers(
          -1, 512, size=(5, 3, k_non_div4), dtype=np.int16
      )
      raw_k_non_div4[0, 0, 0] = 300
      raw_k_non_div4[1] = agent_types.UNSET_ROUTED_EXPERT
      enc_auto = packing.encode_routed_experts(raw_k_non_div4, mode="auto")
      expected_bytes = (10 * k_non_div4 + 7) // 8
      self.assertEqual(enc_auto.dtype, np.uint8)
      self.assertEqual(enc_auto.shape, (5, 3, 1, expected_bytes))
      self.assertEqual(
          packing.routed_experts_logical_shape(enc_auto, batched=False),
          (5, 3, k_non_div4),
      )
      np.testing.assert_array_equal(
          packing.decode_routed_experts(enc_auto, batched=False),
          raw_k_non_div4,
      )
      enc_explicit = packing.encode_routed_experts(
          raw_k_non_div4, mode="uint10"
      )
      np.testing.assert_array_equal(enc_explicit, enc_auto)
      non_div4_cases[k_non_div4] = (raw_k_non_div4, enc_auto)

    # 4. K == 5 disambiguation between unbatched (T, L, 5) and batched
    # (B, T, L, 5) for both C++ and Python fallback.
    raw_k5_unbatched = rng.integers(-1, 255, size=(7, 3, 5), dtype=np.int16)
    raw_k5_batched = rng.integers(-1, 255, size=(2, 7, 3, 5), dtype=np.int16)
    enc_k5_unbatched = packing.encode_routed_experts(raw_k5_unbatched)
    enc_k5_batched = packing.encode_routed_experts(raw_k5_batched)
    self.assertEqual(enc_k5_unbatched.shape, (7, 3, 5))
    self.assertEqual(enc_k5_batched.shape, (2, 7, 3, 5))
    self.assertEqual(
        packing.routed_experts_logical_shape(enc_k5_unbatched, batched=False),
        (7, 3, 5),
    )
    self.assertEqual(
        packing.routed_experts_logical_shape(enc_k5_batched, batched=True),
        (2, 7, 3, 5),
    )
    np.testing.assert_array_equal(
        packing.decode_routed_experts(enc_k5_unbatched, batched=False),
        raw_k5_unbatched,
    )
    np.testing.assert_array_equal(
        packing.decode_routed_experts(enc_k5_batched, batched=True),
        raw_k5_batched,
    )

    # Verify Python fallback parity with C++ extension.
    orig_ext = packing._packing_ext
    try:
      packing._packing_ext = None
      py_u8 = packing.encode_routed_experts(raw_u8)
      py_u10 = packing.encode_routed_experts(raw_u10)
      np.testing.assert_array_equal(py_u8, enc_u8)
      np.testing.assert_array_equal(py_u10, enc_u10)
      np.testing.assert_array_equal(
          packing.decode_routed_experts(py_u8, batched=False), raw_u8
      )
      np.testing.assert_array_equal(
          packing.decode_routed_experts(py_u10, batched=False), raw_u10
      )
      np.testing.assert_array_equal(
          packing.decode_routed_experts(enc_k5_unbatched, batched=False),
          raw_k5_unbatched,
      )
      np.testing.assert_array_equal(
          packing.decode_routed_experts(enc_k5_batched, batched=True),
          raw_k5_batched,
      )
      for k_non_div4, (raw_k_non_div4, enc_auto) in non_div4_cases.items():
        py_auto = packing.encode_routed_experts(raw_k_non_div4, mode="auto")
        expected_bytes = (10 * k_non_div4 + 7) // 8
        self.assertEqual(py_auto.dtype, np.uint8)
        self.assertEqual(py_auto.shape, (5, 3, 1, expected_bytes))
        np.testing.assert_array_equal(py_auto, enc_auto)
        np.testing.assert_array_equal(
            packing.decode_routed_experts(py_auto, batched=False),
            raw_k_non_div4,
        )
    finally:
      packing._packing_ext = orig_ext

  def test_pack_chunk_preserves_uint8_uint10_and_widens_mixed_encodings(self):
    raw1_u8 = np.array(
        [[[0, 5, 10, 15]], [[20, 25, 30, 35]], [[-1, -1, -1, -1]]],
        dtype=np.int16,
    )
    raw2_u8 = np.array(
        [[[1, 2, 3, 4]], [[200, 201, 202, 254]]],
        dtype=np.int16,
    )
    item1_u8 = dataclasses.replace(
        _item([1, 2], [3]),
        routed_experts=packing.encode_routed_experts(raw1_u8),
    )
    item2_u8 = dataclasses.replace(
        _item([4], [5]), routed_experts=packing.encode_routed_experts(raw2_u8)
    )
    chunk_u8 = packing.pack_chunk(
        [[item1_u8, item2_u8]], budget=8, pad_id=0, carried=()
    )
    self.assertEqual(chunk_u8.routed_experts.dtype, np.uint8)
    self.assertEqual(chunk_u8.routed_experts.shape, (1, 8, 1, 4))
    # Unset trailing padding is 0x00 in uint8 mode.
    np.testing.assert_array_equal(chunk_u8.routed_experts[0, 5:], 0)
    decoded_u8 = packing.decode_routed_experts(
        chunk_u8.routed_experts, batched=True
    )
    np.testing.assert_array_equal(decoded_u8[0, :3], raw1_u8)
    np.testing.assert_array_equal(decoded_u8[0, 3:5], raw2_u8)
    np.testing.assert_array_equal(
        decoded_u8[0, 5:], agent_types.UNSET_ROUTED_EXPERT
    )

    # Pure uint10 chunk preserves 5D uint8 [B, T, L, K//4, 5].
    raw1_u10 = np.array(
        [[[0, 300, 511, 1022]], [[10, 20, 30, 40]], [[-1, -1, -1, -1]]],
        dtype=np.int16,
    )
    item1_u10 = dataclasses.replace(
        _item([1, 2], [3]),
        routed_experts=packing.encode_routed_experts(raw1_u10),
    )
    chunk_u10 = packing.pack_chunk(
        [[item1_u10]], budget=6, pad_id=0, carried=()
    )
    self.assertEqual(chunk_u10.routed_experts.dtype, np.uint8)
    self.assertEqual(chunk_u10.routed_experts.shape, (1, 6, 1, 1, 5))
    np.testing.assert_array_equal(chunk_u10.routed_experts[0, 2:], 0)
    decoded_u10 = packing.decode_routed_experts(
        chunk_u10.routed_experts, batched=True
    )
    np.testing.assert_array_equal(decoded_u10[0, :3], raw1_u10)
    np.testing.assert_array_equal(
        decoded_u10[0, 3:], agent_types.UNSET_ROUTED_EXPERT
    )

    # Mixed uint8 + uint10 in the same chunk widens losslessly to uint10.
    chunk_mixed = packing.pack_chunk(
        [[item1_u8, item1_u10]], budget=8, pad_id=0, carried=()
    )
    self.assertEqual(chunk_mixed.routed_experts.dtype, np.uint8)
    self.assertEqual(chunk_mixed.routed_experts.shape, (1, 8, 1, 1, 5))
    decoded_mixed = packing.decode_routed_experts(
        chunk_mixed.routed_experts, batched=True
    )
    np.testing.assert_array_equal(decoded_mixed[0, :3], raw1_u8)
    np.testing.assert_array_equal(decoded_mixed[0, 3:6], raw1_u10)
    np.testing.assert_array_equal(
        decoded_mixed[0, 6:], agent_types.UNSET_ROUTED_EXPERT
    )

  def test_encode_routed_experts_num_experts_validation_and_transcoding(self):
    raw_u8_vals = np.array(
        [[[0, 5, 10, 15]], [[20, 25, 30, 35]], [[-1, -1, -1, -1]]],
        dtype=np.int16,
    )
    orig_ext = packing._packing_ext
    for use_cpp in (True, False):
      with self.subTest(use_cpp=use_cpp):
        if use_cpp and orig_ext is None:
          continue
        try:
          packing._packing_ext = orig_ext if use_cpp else None
          # 1. Invalid num_experts values raise ValueError.
          for bad_num in (0, -1, True, False):
            with self.assertRaisesRegex(
                ValueError, "num_experts must be a positive int"
            ):
              packing.encode_routed_experts(
                  raw_u8_vals, mode="auto", num_experts=bad_num
              )

          # 2. max_val >= num_experts raises ValueError loudly.
          with self.assertRaisesRegex(
              ValueError, "routed_experts contains expert ID .* >= num_experts"
          ):
            packing.encode_routed_experts(
                raw_u8_vals, mode="auto", num_experts=35
            )

          # 3. Deterministic tier selection via num_experts=256 (0..255 > 254)
          # forces uint10 even when max_val == 35 <= 254.
          enc_u10 = packing.encode_routed_experts(
              raw_u8_vals, mode="auto", num_experts=256
          )
          self.assertEqual(enc_u10.dtype, np.uint8)
          self.assertEqual(enc_u10.shape, (3, 1, 1, 5))
          np.testing.assert_array_equal(
              packing.decode_routed_experts(enc_u10, batched=False),
              raw_u8_vals,
          )

          # 4. Pre-encoded pass-through vs transcoding when mode / num_experts
          # requests a different tier.
          enc_u8 = packing.encode_routed_experts(
              raw_u8_vals, mode="auto", num_experts=128
          )
          self.assertEqual(enc_u8.dtype, np.uint8)
          self.assertEqual(enc_u8.shape, (3, 1, 4))
          # Compatible call returns same buffer (zero-copy).
          passthru = packing.encode_routed_experts(
              enc_u8, mode="auto", num_experts=128
          )
          self.assertIs(passthru, enc_u8)
          # Requesting uint10 or num_experts=256 transcodes pre-encoded uint8 to
          # uint10.
          transcoded_u10 = packing.encode_routed_experts(
              enc_u8, mode="auto", num_experts=256
          )
          self.assertEqual(transcoded_u10.shape, (3, 1, 1, 5))
          np.testing.assert_array_equal(
              packing.decode_routed_experts(transcoded_u10, batched=False),
              raw_u8_vals,
          )
          # Requesting mode="int16" transcodes pre-encoded uint10 back to int16.
          transcoded_i16 = packing.encode_routed_experts(enc_u10, mode="int16")
          self.assertEqual(transcoded_i16.dtype, np.int16)
          np.testing.assert_array_equal(transcoded_i16, raw_u8_vals)
          # Pre-encoded input still validates max_val < num_experts.
          with self.assertRaisesRegex(
              ValueError, "routed_experts contains expert ID .* >= num_experts"
          ):
            packing.encode_routed_experts(enc_u8, mode="auto", num_experts=30)
        finally:
          packing._packing_ext = orig_ext

  def test_encode_routed_experts_batched_k5_and_routed_experts_encoding(self):
    rng = np.random.default_rng(2026)
    # Batched 4D array with K == 5: shape (B=2, T=7, L=3, K=5).
    raw_batched_k5 = rng.integers(-1, 200, size=(2, 7, 3, 5), dtype=np.int16)
    raw_batched_k5[:, -1] = -1
    # Unbatched 3D array with K == 8: shape (T=7, L=3, K=8).
    raw_unbatched_k8 = rng.integers(-1, 600, size=(7, 3, 8), dtype=np.int16)
    raw_unbatched_k8[0, 0, 0] = 511
    # Batched 4D array with K == 8: shape (B=2, T=7, L=3, K=8).
    raw_batched_k8 = rng.integers(-1, 600, size=(2, 7, 3, 8), dtype=np.int16)
    raw_batched_k8[0, 0, 0, 0] = 511

    orig_ext = packing._packing_ext
    for use_cpp in (True, False):
      with self.subTest(use_cpp=use_cpp):
        if use_cpp and orig_ext is None:
          continue
        try:
          packing._packing_ext = orig_ext if use_cpp else None
          enc_batched_k5 = packing.encode_routed_experts(
              raw_batched_k5, mode="auto", batched=True
          )
          self.assertEqual(enc_batched_k5.dtype, np.uint8)
          self.assertEqual(enc_batched_k5.shape, (2, 7, 3, 5))
          self.assertEqual(
              packing.routed_experts_encoding(enc_batched_k5, batched=True),
              "uint8",
          )
          # Re-encoding batched 4D uint8 (B, T, L, 5) with batched=True must NOT
          # misclassify it as unbatched 4D uint10 [T, L, K//4, 5].
          for mode in ("auto", "uint8"):
            re_u8 = packing.encode_routed_experts(
                enc_batched_k5, mode=mode, batched=True
            )
            self.assertEqual(re_u8.dtype, np.uint8)
            self.assertEqual(re_u8.shape, (2, 7, 3, 5))
            np.testing.assert_array_equal(
                packing.decode_routed_experts(re_u8, batched=True),
                raw_batched_k5,
            )
          re_i16 = packing.encode_routed_experts(
              enc_batched_k5, mode="int16", batched=True
          )
          self.assertEqual(re_i16.dtype, np.int16)
          self.assertEqual(re_i16.shape, (2, 7, 3, 5))
          np.testing.assert_array_equal(re_i16, raw_batched_k5)
          re_u10 = packing.encode_routed_experts(
              enc_batched_k5, mode="uint10", batched=True
          )
          self.assertEqual(re_u10.dtype, np.uint8)
          self.assertEqual(re_u10.shape, (2, 7, 3, 1, 7))
          np.testing.assert_array_equal(
              packing.decode_routed_experts(re_u10, batched=True),
              raw_batched_k5,
          )

          # Verify routed_experts_encoding on unbatched vs batched uint10/int16.
          enc_unbatched_u10 = packing.encode_routed_experts(
              raw_unbatched_k8, mode="uint10", batched=False
          )
          self.assertEqual(
              packing.routed_experts_encoding(enc_unbatched_u10, batched=False),
              "uint10",
          )
          self.assertEqual(
              packing.routed_experts_encoding(raw_unbatched_k8, batched=False),
              "int16",
          )
          enc_batched_u10 = packing.encode_routed_experts(
              raw_batched_k8, mode="uint10", batched=True
          )
          self.assertEqual(enc_batched_u10.shape, (2, 7, 3, 2, 5))
          self.assertEqual(
              packing.routed_experts_encoding(enc_batched_u10, batched=True),
              "uint10",
          )
          self.assertEqual(
              packing.routed_experts_encoding(raw_batched_k8, batched=True),
              "int16",
          )
          re_batched_i16 = packing.encode_routed_experts(
              enc_batched_u10, mode="int16", batched=True
          )
          np.testing.assert_array_equal(re_batched_i16, raw_batched_k8)
        finally:
          packing._packing_ext = orig_ext


class ParallelPackingPoolTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.assertIsNotNone(packing._packing_ext)
    self._orig_threads = packing._packing_ext.get_packing_threads()
    packing._packing_ext.set_packing_threads(4)

  def tearDown(self):
    if packing._packing_ext is not None:
      packing._packing_ext.set_packing_threads(self._orig_threads)
    super().tearDown()

  def test_set_packing_threads_validation(self):
    self.assertEqual(packing._packing_ext.get_packing_threads(), 4)
    self.assertEqual(
        packing._packing_ext.MIN_BYTES_PER_THREAD, 2 * 1024 * 1024
    )
    self.assertEqual(
        packing._packing_ext.MIN_PARALLEL_BYTES,
        2 * packing._packing_ext.MIN_BYTES_PER_THREAD,
    )
    max_t = packing._packing_ext.MAX_PACKING_THREADS
    for invalid_n in (0, -1, max_t + 1):
      with self.assertRaisesRegex(ValueError, "num_threads must be in"):
        packing._packing_ext.set_packing_threads(invalid_n)
    self.assertEqual(packing._packing_ext.get_packing_threads(), 4)
    self.assertIsNotNone(packing._packing_ext)

  def test_parallel_chunk_population_across_routed_encodings(self):
    rng = np.random.default_rng(2026)
    n_bins = 8
    budget = 4096
    top_k = 8
    num_layers = 16
    min_bytes_per_token = 28 + num_layers * top_k
    self.assertGreaterEqual(
        n_bins * budget * min_bytes_per_token,
        packing._packing_ext.MIN_PARALLEL_BYTES,
    )
    self.assertGreaterEqual(packing._packing_ext.MAX_PACKING_THREADS, 1)
    modes = (
        "int16",
        "uint8",
        "uint10",
        "mixed_u8_u10",
        "mixed_u8_i16",
        "mixed_u10_i16",
    )
    for mode in modes:
      with self.subTest(mode=mode):
        items: list[packing.PackItem] = []
        for idx in range(20):
          p_len = int(rng.integers(128, 384))
          c_len = int(rng.integers(512, 1024))
          seq_len = p_len + c_len
          prompt_ids = rng.integers(1, 1000, size=p_len, dtype=np.int32)
          completion_ids = rng.integers(1, 1000, size=c_len, dtype=np.int32)
          completion_mask = np.ones(c_len, dtype=np.float32)
          advantages = rng.standard_normal(c_len).astype(np.float32)
          old_logps = rng.standard_normal(c_len).astype(np.float32)

          if idx == 3:
            routed = None
          else:
            if mode == "uint8":
              item_tier = "uint8"
            elif mode == "uint10":
              item_tier = "uint10"
            elif mode == "int16":
              item_tier = "int16"
            elif mode == "mixed_u8_u10":
              item_tier = "uint8" if idx % 2 == 0 else "uint10"
            elif mode == "mixed_u8_i16":
              item_tier = "uint8" if idx % 2 == 0 else "int16"
            else:  # mixed_u10_i16
              item_tier = "uint10" if idx % 2 == 0 else "int16"

            max_exp = 200 if item_tier == "uint8" else 800
            raw_r = rng.integers(
                -1,
                max_exp,
                size=(seq_len - 1, num_layers, top_k),
                dtype=np.int16,
            )
            if item_tier == "int16":
              routed = raw_r
            elif item_tier == "uint8":
              routed = packing.encode_routed_experts(raw_r, mode="uint8")
            else:
              routed = packing.encode_routed_experts(raw_r, mode="uint10")

          items.append(
              packing.PackItem(
                  prompt_ids=prompt_ids,
                  completion_ids=completion_ids,
                  completion_mask=completion_mask,
                  advantages=advantages,
                  per_token={"old_per_token_logps": old_logps},
                  routed_experts=routed,
              )
          )

        cpp_chunks = packing.pack_core(
            items,
            budget=budget,
            pack_size=n_bins,
            pad_id=0,
            segment_alignment_boundary=64,
        )
        orig_ext = packing._packing_ext
        try:
          packing._packing_ext = None
          py_chunks = packing.pack_core(
              items,
              budget=budget,
              pack_size=n_bins,
              pad_id=0,
              segment_alignment_boundary=64,
          )
        finally:
          packing._packing_ext = orig_ext

        self.assertEqual(len(cpp_chunks), len(py_chunks))
        for cpp_c, py_c in zip(cpp_chunks, py_chunks):
          np.testing.assert_array_equal(cpp_c.ids, py_c.ids)
          np.testing.assert_array_equal(cpp_c.prompt_mask, py_c.prompt_mask)
          np.testing.assert_array_equal(
              cpp_c.completion_mask, py_c.completion_mask
          )
          np.testing.assert_array_equal(cpp_c.advantages, py_c.advantages)
          np.testing.assert_array_equal(cpp_c.segment_ids, py_c.segment_ids)
          np.testing.assert_array_equal(
              cpp_c.segment_positions, py_c.segment_positions
          )
          np.testing.assert_array_equal(
              cpp_c.per_token["old_per_token_logps"],
              py_c.per_token["old_per_token_logps"],
          )
          np.testing.assert_array_equal(
              cpp_c.routed_experts, py_c.routed_experts
          )

  def test_overlong_routed_experts_rejected_in_cpp_and_python(self):
    bad_item = _item([1, 2], [3, 4], routed=_routed(4, 1))
    object.__setattr__(bad_item, "routed_experts", _routed(5, 1))
    # 1. C++ single-row path.
    with self.assertRaisesRegex(ValueError, "exceeds segment token length"):
      packing.pack_chunk([[bad_item]], budget=8, pad_id=0, carried=())

    # 2. Pure-Python fallback path.
    orig_ext = packing._packing_ext
    try:
      packing._packing_ext = None
      with self.assertRaisesRegex(ValueError, "exceeds segment token length"):
        packing.pack_chunk([[bad_item]], budget=8, pad_id=0, carried=())
    finally:
      packing._packing_ext = orig_ext

    # 3. C++ multi-row parallel worker pool path (>= 4 * MIN_BYTES_PER_THREAD,
    # 4 threads) with the bad item in the last row so the exception crosses a
    # background worker thread via `worker_exc_` and rethrows as ValueError.
    good_parallel = _item(
        [1, 2], [3, 4], routed=np.ones((4, 32, 8), dtype=np.int16)
    )
    bad_parallel = _item(
        [1, 2], [3, 4], routed=np.ones((4, 32, 8), dtype=np.int16)
    )
    object.__setattr__(
        bad_parallel, "routed_experts", np.ones((5, 32, 8), dtype=np.int16)
    )
    parallel_bins = [
        [good_parallel],
        [good_parallel],
        [good_parallel],
        [bad_parallel],
    ]
    budget = 4096
    bytes_per_token = 24 + 32 * 8 * 2
    self.assertGreaterEqual(
        len(parallel_bins) * budget * bytes_per_token,
        4 * packing._packing_ext.MIN_BYTES_PER_THREAD,
    )
    with self.assertRaisesRegex(ValueError, "exceeds segment token length"):
      packing.pack_chunk(parallel_bins, budget=budget, pad_id=0, carried=())

  def test_fork_safety_resets_worker_pool_in_child(self):
    if packing._packing_ext.THREAD_SANITIZER:
      self.skipTest(
          "ThreadSanitizer does not support starting threads after"
          " multi-threaded fork without exec"
      )
    if not hasattr(os, "fork"):
      self.skipTest("os.fork not supported on this platform")

    rng = np.random.default_rng(999)
    n_bins = 4
    budget = 4096
    bytes_per_token = 24 + 32 * 8
    self.assertGreaterEqual(
        n_bins * budget * bytes_per_token,
        packing._packing_ext.MIN_PARALLEL_BYTES,
    )
    bins = [
        [
            _item(
                rng.integers(1, 100, size=512, dtype=np.int32),
                rng.integers(1, 100, size=1024, dtype=np.int32),
                routed=packing.encode_routed_experts(
                    rng.integers(0, 128, size=(1536, 32, 8), dtype=np.int16),
                    mode="uint8",
                ),
            )
        ]
        for _ in range(n_bins)
    ]
    # Warm up the persistent worker pool in the parent process before forking.
    parent_chunk = packing.pack_chunk(
        bins, budget=budget, pad_id=0, carried=()
    )

    pid = os.fork()
    if pid == 0:
      # Child process: must re-initialize its worker pool and produce identical
      # output without deadlocking on the parent's futexes.
      try:
        child_chunk = packing.pack_chunk(
            bins, budget=budget, pad_id=0, carried=()
        )
        ok = np.array_equal(
            child_chunk.ids, parent_chunk.ids
        ) and np.array_equal(
            child_chunk.routed_experts, parent_chunk.routed_experts
        )
        os._exit(0 if ok else 1)
      except BaseException:  # pylint: disable=broad-exception-caught
        os._exit(2)
    else:
      deadline = time.monotonic() + 30.0
      status = None
      while time.monotonic() < deadline:
        waited_pid, waited_status = os.waitpid(pid, os.WNOHANG)
        if waited_pid == pid:
          status = waited_status
          break
        time.sleep(0.01)
      if status is None:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        self.fail("Child process timed out after fork()")
      self.assertTrue(
          os.WIFEXITED(status), f"Child did not exit cleanly: {status}"
      )
      self.assertEqual(os.WEXITSTATUS(status), 0)


class ValidatePackingBudgetTest(absltest.TestCase):

  def test_accepts_budget_that_fits_a_maximal_sequence(self):
    packing.validate_packing_budget(
        max_token_budget=4096, max_prompt_length=1024, max_response_length=1024
    )
    # Exactly one maximal sequence per row is the boundary case, still valid.
    packing.validate_packing_budget(
        max_token_budget=2048, max_prompt_length=1024, max_response_length=1024
    )

  def test_raises_when_a_maximal_sequence_cannot_fit(self):
    # Without this check the run reaches pack_sequences' per-sequence raise only
    # once a maximal sequence actually shows up, potentially hours in.
    with self.assertRaisesRegex(ValueError, "max_seq_token_per_tpu >= 2048"):
      packing.validate_packing_budget(
          max_token_budget=1024,
          max_prompt_length=1024,
          max_response_length=1024,
      )


class TokenIdsTest(parameterized.TestCase):

  @parameterized.parameters(
      ([0, 3],),
      ((0, np.int64(3)),),
      (np.array([0, 3], dtype=np.uint64),),
      (np.array([0, 3], dtype=np.int64),),
  )
  def test_as_token_ids_returns_owned_1d_int32_copy(self, value):
    out = packing.as_token_ids(value)
    self.assertEqual(out.dtype, np.int32)
    np.testing.assert_array_equal(out, [0, 3])
    if isinstance(value, np.ndarray):
      value[0] = 999
      self.assertEqual(int(out[0]), 0)

  def test_as_token_ids_rejects_non_1d(self):
    with self.assertRaisesRegex(ValueError, "token ids must be 1-D"):
      packing.as_token_ids(np.zeros((2, 3), dtype=np.int32))
    with self.assertRaisesRegex(ValueError, "token ids must be 1-D"):
      packing.as_token_ids(7)

  def test_unpad_prompt_slices_trailing_tokens_and_handles_non_positive_length(
      self,
  ):
    source = np.array([0, 0, 4, 0, 5], dtype=np.int32)
    unpadded = packing.unpad_prompt(source, 4)
    self.assertEqual(unpadded.dtype, np.int32)
    np.testing.assert_array_equal(unpadded, [0, 4, 0, 5])
    source[:] = 888
    np.testing.assert_array_equal(unpadded, [0, 4, 0, 5])

    for zero_or_neg in (0, -2):
      empty = packing.unpad_prompt(source, zero_or_neg)
      self.assertEqual(empty.dtype, np.int32)
      self.assertEqual(empty.shape, (0,))

  def test_alloc_batched_routed_experts_all_modes_and_invalid(self):
    buf_u8 = packing.alloc_batched_routed_experts(2, 6, (3, 8), "uint8")
    self.assertEqual(buf_u8.dtype, np.uint8)
    self.assertEqual(buf_u8.shape, (2, 6, 3, 8))
    np.testing.assert_array_equal(buf_u8, 0)
    np.testing.assert_array_equal(
        packing.decode_routed_experts(buf_u8, batched=True), -1
    )

    buf_u10_div4 = packing.alloc_batched_routed_experts(2, 6, (3, 8), "uint10")
    self.assertEqual(buf_u10_div4.dtype, np.uint8)
    self.assertEqual(buf_u10_div4.shape, (2, 6, 3, 2, 5))
    np.testing.assert_array_equal(
        packing.decode_routed_experts(buf_u10_div4, batched=True), -1
    )

    buf_u10_tail = packing.alloc_batched_routed_experts(2, 6, (3, 10), "uint10")
    self.assertEqual(buf_u10_tail.dtype, np.uint8)
    self.assertEqual(buf_u10_tail.shape, (2, 6, 3, 1, 13))
    np.testing.assert_array_equal(
        packing.decode_routed_experts(buf_u10_tail, batched=True), -1
    )

    buf_i16 = packing.alloc_batched_routed_experts(2, 6, (3, 10), "int16")
    self.assertEqual(buf_i16.dtype, np.int16)
    self.assertEqual(buf_i16.shape, (2, 6, 3, 10))
    np.testing.assert_array_equal(buf_i16, -1)

    bad_mode = "bad"
    with self.assertRaisesRegex(
        ValueError, "Unsupported routed_experts wire encoding"
    ):
      packing.alloc_batched_routed_experts(2, 6, (3, 8), bad_mode)  # pyrefly: ignore[bad-argument-type]

  def test_routed_experts_bytes_per_token_matches_encode_routed_experts(self):
    seq_len = 5
    num_layers = 3
    tier_specs = (
        ("uint8", 128),
        ("uint10", 384),
        ("int16", 2048),
    )
    orig_ext = packing._packing_ext
    for use_cpp in (True, False):
      if use_cpp and orig_ext is None:
        continue
      try:
        packing._packing_ext = orig_ext if use_cpp else None
        for top_k in (6, 8, 9):
          for enc, num_experts in tier_specs:
            raw = np.zeros((seq_len, num_layers, top_k), dtype=np.int16)
            encoded_explicit = packing.encode_routed_experts(
                raw, mode=enc, num_experts=num_experts
            )
            encoded_auto = packing.encode_routed_experts(
                raw, mode="auto", num_experts=num_experts
            )
            assert encoded_explicit is not None and encoded_auto is not None
            expected_bytes = (
                packing.routed_experts_bytes_per_token(num_layers, top_k, enc)
                * seq_len
            )
            self.assertEqual(encoded_explicit.nbytes, expected_bytes)
            self.assertEqual(encoded_auto.nbytes, expected_bytes)
      finally:
        packing._packing_ext = orig_ext


class PadTopKTest(absltest.TestCase):

  def test_pad_topk_slices_pads_and_validates(self):
    ids, logps = packing.pad_topk(
        [np.array([[4, 6, 7], [5, 8, 9]], dtype=np.int32)],
        [np.array([[-0.2, -1.0, -2.0], [-0.4, -1.2, -2.2]], dtype=np.float32)],
        lengths=[2],
        max_length=4,
        k=2,
        batch_size=2,
    )
    np.testing.assert_array_equal(ids[0], [[4, 6], [5, 8], [0, 0], [0, 0]])
    np.testing.assert_array_equal(ids[1], 0)
    self.assertTrue(np.isneginf(logps[0, 2:]).all())
    self.assertTrue(np.isneginf(logps[1]).all())
    with self.assertRaisesRegex(ValueError, "top-k logprobs"):
      packing.pad_topk([None], [None], [2], max_length=4, k=2)

  def test_pack_core_preserves_topk_and_validates(self):
    item_a = packing.PackItem(
        prompt_ids=np.array([1], dtype=np.int32),
        completion_ids=np.array([3, 4], dtype=np.int32),
        completion_mask=np.array([1.0, 1.0], dtype=np.float32),
        advantages=np.array([0.5, 0.5], dtype=np.float32),
        old_topk_token_ids=np.array([[3, 9], [4, 8]], dtype=np.int32),
        old_topk_logps=np.array([[-0.1, -2.0], [-0.2, -1.5]], dtype=np.float32),
    )
    item_b = packing.PackItem(
        prompt_ids=np.array([5], dtype=np.int32),
        completion_ids=np.array([6], dtype=np.int32),
        completion_mask=np.array([1.0], dtype=np.float32),
        advantages=np.array([-0.5], dtype=np.float32),
        old_topk_token_ids=np.array([[6, 7]], dtype=np.int32),
        old_topk_logps=np.array([[-0.3, -1.2]], dtype=np.float32),
    )
    # item_a (len 3) sits at [0:3] with completion at [1:3]; index 3 is a
    # 1-token alignment gap; item_b (len 2) sits at [4:6] with completion at
    # [5:6].
    for use_cpp in (True, False):
      with self.subTest(use_cpp=use_cpp), _packing_backend(use_cpp):
        (chunk,) = packing.pack_core(
            [item_a, item_b],
            budget=10,
            pack_size=1,
            segment_alignment_boundary=4,
        )
        row = chunk[0]
        assert (
            row.old_topk_token_ids is not None
            and row.old_topk_logps is not None
        )
        np.testing.assert_array_equal(row.old_topk_token_ids[:1], 0)
        np.testing.assert_array_equal(
            row.old_topk_token_ids[1:3], [[3, 9], [4, 8]]
        )
        np.testing.assert_array_equal(row.old_topk_token_ids[3:5], 0)
        np.testing.assert_array_equal(row.old_topk_token_ids[5:6], [[6, 7]])
        np.testing.assert_array_equal(row.old_topk_token_ids[6:], 0)
        self.assertTrue(np.isneginf(row.old_topk_logps[:1]).all())
        np.testing.assert_allclose(
            row.old_topk_logps[1:3], [[-0.1, -2.0], [-0.2, -1.5]]
        )
        self.assertTrue(np.isneginf(row.old_topk_logps[3:5]).all())
        np.testing.assert_allclose(row.old_topk_logps[5:6], [[-0.3, -1.2]])
        self.assertTrue(np.isneginf(row.old_topk_logps[6:]).all())

        # With pad_position="start", shift=4 moves [0:6] -> [4:10], leaving
        # [0:4] and the alignment gap at [7:8] padded with 0 / -inf.
        (start_chunk,) = packing.pack_core(
            [item_a, item_b],
            budget=10,
            pack_size=1,
            segment_alignment_boundary=4,
            pad_position="start",
            pad_align=4,
        )
        start_row = start_chunk[0]
        assert (
            start_row.old_topk_token_ids is not None
            and start_row.old_topk_logps is not None
        )
        np.testing.assert_array_equal(start_row.old_topk_token_ids[:5], 0)
        np.testing.assert_array_equal(
            start_row.old_topk_token_ids[5:7], [[3, 9], [4, 8]]
        )
        np.testing.assert_array_equal(start_row.old_topk_token_ids[7:9], 0)
        np.testing.assert_array_equal(
            start_row.old_topk_token_ids[9:10], [[6, 7]]
        )
        self.assertTrue(np.isneginf(start_row.old_topk_logps[:5]).all())
        np.testing.assert_allclose(
            start_row.old_topk_logps[5:7], [[-0.1, -2.0], [-0.2, -1.5]]
        )
        self.assertTrue(np.isneginf(start_row.old_topk_logps[7:9]).all())
        np.testing.assert_allclose(
            start_row.old_topk_logps[9:10], [[-0.3, -1.2]]
        )

    assert packing._packing_ext is not None
    chunks_with_bins, leftovers = packing.pack_chunks_with_bins_fast(
        [item_a, item_b],
        carried=(),
        budget=10,
        pack_size=1,
        max_segments=4,
        pad_id=0,
        segment_alignment_boundary=4,
    )
    self.assertEqual(leftovers, [])
    self.assertLen(chunks_with_bins, 1)
    fast_chunk, _ = chunks_with_bins[0]
    with _packing_backend(False):
      (py_chunk,) = packing.pack_core(
          [item_a, item_b],
          budget=10,
          pack_size=1,
          segment_alignment_boundary=4,
      )
    np.testing.assert_array_equal(
        fast_chunk.old_topk_token_ids, py_chunk.old_topk_token_ids
    )
    np.testing.assert_array_equal(
        fast_chunk.old_topk_logps, py_chunk.old_topk_logps
    )

  def test_cpp_topk_parity_edge_cases_and_validation(self):
    self.assertIsNotNone(packing._packing_ext)
    empty_comp = packing.PackItem(
        prompt_ids=np.array([1, 2], dtype=np.int32),
        completion_ids=np.zeros(0, dtype=np.int32),
        completion_mask=np.zeros(0, dtype=np.float32),
        advantages=np.zeros(0, dtype=np.float32),
        old_topk_token_ids=np.zeros((0, 2), dtype=np.int32),
        old_topk_logps=np.zeros((0, 2), dtype=np.float32),
    )
    with_routed = packing.PackItem(
        prompt_ids=np.array([7], dtype=np.int32),
        completion_ids=np.array([8, 9], dtype=np.int32),
        completion_mask=np.array([1.0, 1.0], dtype=np.float32),
        advantages=np.array([1.0, -1.0], dtype=np.float32),
        routed_experts=np.arange(3 * 2 * 2, dtype=np.int16).reshape(3, 2, 2),
        old_topk_token_ids=np.array([[8, 1], [9, 2]], dtype=np.int32),
        old_topk_logps=np.array([[-0.2, -1.1], [-0.4, -0.9]], dtype=np.float32),
    )
    # Empty bin + zero-completion item + routed_experts + alignment + start pad.
    bins = [[], [empty_comp, with_routed]]
    with _packing_backend(True):
      cpp_chunk = packing.pack_chunk(
          bins,
          budget=12,
          pad_id=0,
          carried=(),
          segment_alignment_boundary=4,
          pad_position="start",
          pad_align=4,
      )
      cpp_empty = packing.pack_chunk([[]], budget=4, pad_id=0, carried=())
    with _packing_backend(False):
      py_chunk = packing.pack_chunk(
          bins,
          budget=12,
          pad_id=0,
          carried=(),
          segment_alignment_boundary=4,
          pad_position="start",
          pad_align=4,
      )
    self.assertIsNone(cpp_empty.old_topk_token_ids)
    self.assertIsNone(cpp_empty.old_topk_logps)
    np.testing.assert_array_equal(
        cpp_chunk.old_topk_token_ids, py_chunk.old_topk_token_ids
    )
    np.testing.assert_array_equal(
        cpp_chunk.old_topk_logps, py_chunk.old_topk_logps
    )
    np.testing.assert_array_equal(
        cpp_chunk.routed_experts, py_chunk.routed_experts
    )

    # Multi-row chunk >= MIN_PARALLEL_BYTES (4 MiB) exercises ParallelFor.
    rng = np.random.default_rng(0)
    big_items = []
    for _ in range(8):
      c_len = 32768
      p_len = 8192
      big_items.append(
          packing.PackItem(
              prompt_ids=rng.integers(1, 100, size=p_len, dtype=np.int32),
              completion_ids=rng.integers(1, 100, size=c_len, dtype=np.int32),
              completion_mask=np.ones(c_len, dtype=np.float32),
              advantages=np.ones(c_len, dtype=np.float32),
              old_topk_token_ids=rng.integers(
                  0, 100, size=(c_len, 4), dtype=np.int32
              ),
              old_topk_logps=-rng.random(size=(c_len, 4)).astype(np.float32),
          )
      )
    with _packing_backend(True):
      (cpp_big,) = packing.pack_core(big_items, budget=49152, pack_size=8)
    with _packing_backend(False):
      (py_big,) = packing.pack_core(big_items, budget=49152, pack_size=8)
    np.testing.assert_array_equal(
        cpp_big.old_topk_token_ids, py_big.old_topk_token_ids
    )
    np.testing.assert_array_equal(cpp_big.old_topk_logps, py_big.old_topk_logps)

    # C++ rejects mixed present/absent and width mismatch (including leftovers).
    no_topk = packing.PackItem(
        prompt_ids=np.array([1], dtype=np.int32),
        completion_ids=np.array([2, 3], dtype=np.int32),
        completion_mask=np.ones(2, dtype=np.float32),
        advantages=np.ones(2, dtype=np.float32),
    )
    wide = packing.PackItem(
        prompt_ids=np.array([1], dtype=np.int32),
        completion_ids=np.array([2, 3], dtype=np.int32),
        completion_mask=np.ones(2, dtype=np.float32),
        advantages=np.ones(2, dtype=np.float32),
        old_topk_token_ids=np.zeros((2, 3), dtype=np.int32),
        old_topk_logps=np.zeros((2, 3), dtype=np.float32),
    )
    with self.assertRaisesRegex(ValueError, "missing at indices"):
      packing.pack_chunks_with_bins_fast(
          [with_routed, no_topk],
          carried=(),
          budget=4,
          pack_size=1,
          max_segments=2,
          pad_id=0,
          segment_alignment_boundary=1,
      )
    with self.assertRaisesRegex(ValueError, "width"):
      packing.pack_chunks_with_bins_fast(
          [with_routed, wide],
          carried=(),
          budget=4,
          pack_size=1,
          max_segments=2,
          pad_id=0,
          segment_alignment_boundary=1,
      )
    # Leftover-only mismatch (min_buffered_tokens keeps both unplaced).
    with self.assertRaisesRegex(ValueError, "width"):
      packing.pack_chunks_with_bins_fast(
          [with_routed, wide],
          carried=(),
          budget=10,
          pack_size=1,
          max_segments=2,
          pad_id=0,
          segment_alignment_boundary=1,
          min_buffered_tokens=100,
      )

    # Direct C++ pack_chunk_fast rejects malformed top-k on mutated PackItem.
    def _bad_item(bad_ids, bad_logps):
      it = packing.PackItem(
          prompt_ids=np.array([1], dtype=np.int32),
          completion_ids=np.array([2, 3], dtype=np.int32),
          completion_mask=np.ones(2, dtype=np.float32),
          advantages=np.ones(2, dtype=np.float32),
      )
      object.__setattr__(it, "old_topk_token_ids", bad_ids)
      object.__setattr__(it, "old_topk_logps", bad_logps)
      return it

    valid_ids = np.zeros((2, 2), dtype=np.int32)
    valid_lp = np.zeros((2, 2), dtype=np.float32)
    for bad_ids, bad_lp, err_pat in (
        (valid_ids, None, "set together"),
        (None, valid_lp, "set together"),
        (np.zeros((2,), dtype=np.int32), valid_lp, "2D"),
        (np.zeros((3, 2), dtype=np.int32), valid_lp, "shape"),
        (
            np.zeros((2, 0), dtype=np.int32),
            np.zeros((2, 0), dtype=np.float32),
            "k >= 1",
        ),
        (np.zeros((2, 3), dtype=np.int32), valid_lp, "does not match"),
        (np.zeros((2, 2), dtype=np.int64), valid_lp, "int32"),
        (valid_ids, np.zeros((2, 2), dtype=np.float64), "float32"),
    ):
      with self.assertRaisesRegex(ValueError, err_pat):
        packing._packing_ext.pack_chunk_fast(
            [[_bad_item(bad_ids, bad_lp)]], [], 4, 0, 1, None, False, 1
        )


def _random_bins(rng, *, budget, segment_alignment_boundary, pack_size):
  """Random bins, filled as `fill_one_chunk` fills them.

  Includes empty items, prompt-only or completion-only items, random carried
  per-token fields, and `int16` / `uint8` / `uint10` (`K % 4 == 0` and
  `K % 4 != 0`) routed experts.

  Args:
    rng: NumPy random generator.
    budget: Tokens per row.
    segment_alignment_boundary: The packer's segment alignment.
    pack_size: Number of rows in the chunk.

  Returns:
    Tuple of `(bins, carried)`.
  """
  carried = tuple(f for f in packing.PER_TOKEN_FIELDS if rng.random() < 0.5)
  routed_mode = str(
      rng.choice(["none", "int16", "uint8", "uint10_4", "uint10_6"])
  )
  top_k = {"none": 0, "int16": 2, "uint8": 3, "uint10_4": 4, "uint10_6": 6}[
      routed_mode
  ]
  encode_mode = (
      "uint10" if routed_mode.startswith("uint10") else routed_mode
  )
  items = []
  for _ in range(int(rng.integers(1, 10))):
    if rng.random() < 0.1:
      p = c = 0
    else:
      n = int(rng.integers(1, max(2, budget // int(rng.integers(1, 5)))))
      p = int(rng.integers(0, n + 1))
      c = n - p
    routed = None
    if routed_mode != "none" and rng.random() < 0.85:
      raw = rng.integers(0, 64, (p + c, 3, top_k)).astype(np.int16)
      routed = packing.encode_routed_experts(
          raw, mode=encode_mode, batched=False
      )
    items.append(
        packing.PackItem(
            prompt_ids=rng.integers(5, 1000, p).astype(np.int32),
            completion_ids=rng.integers(5, 1000, c).astype(np.int32),
            completion_mask=(rng.random(c) < 0.8).astype(np.float32),
            advantages=rng.standard_normal(c).astype(np.float32),
            per_token={
                f: rng.standard_normal(c).astype(np.float32) for f in carried
            },
            policy_version=np.array([int(rng.integers(0, 9))]),
            routed_experts=routed,
        )
    )
  bins, _ = packing.fill_one_chunk(
      items,
      pack_size=pack_size,
      budget=budget,
      max_segments=8,
      segment_alignment_boundary=segment_alignment_boundary,
  )
  return bins, carried


def _row_arrays(chunk):
  """Every `[rows, budget, ...]` array of a PackedChunk, by name."""
  arrays = {
      name: np.asarray(getattr(chunk, name))
      for name in (
          "ids",
          "prompt_mask",
          "completion_mask",
          "advantages",
          "segment_ids",
          "segment_positions",
      )
  }
  for name, values in chunk.per_token.items():
    arrays[f"per_token/{name}"] = np.asarray(values)
  if chunk.routed_experts is not None:
    arrays["routed_experts"] = np.asarray(chunk.routed_experts)
  return arrays


def _rotated_like_pad_first(end, *, pad_align):
  """The "end" chunk's rows, each rotated right by its rounded trailing padding."""
  arrays = _row_arrays(end)
  budget = arrays["ids"].shape[1]
  shifts = []
  for seg in arrays["segment_ids"]:
    real = np.flatnonzero(seg > 0)
    trailing = budget - 1 - int(real[-1]) if real.size else 0
    shifts.append(trailing // pad_align * pad_align)
  rotated = {
      name: np.stack([np.roll(a[r], s, axis=0) for r, s in enumerate(shifts)])
      for name, a in arrays.items()
  }
  return rotated, shifts


@contextlib.contextmanager
def _packing_backend(use_cpp: bool):
  orig_ext = packing._packing_ext
  if use_cpp:
    assert orig_ext is not None
    yield
    return
  try:
    packing._packing_ext = None
    yield
  finally:
    packing._packing_ext = orig_ext


class PadPositionTest(parameterized.TestCase):
  """pad_position="start": each packed row's padding goes in front of it."""

  def _assert_same_chunk(self, got, want):
    got_arrays, want_arrays = _row_arrays(got), _row_arrays(want)
    self.assertCountEqual(got_arrays, want_arrays)
    for name, value in want_arrays.items():
      self.assertEqual(got_arrays[name].dtype, value.dtype, name)
      np.testing.assert_array_equal(got_arrays[name], value, err_msg=name)
    self.assertEqual(got.num_real_segments, want.num_real_segments)
    self.assertEqual(len(got.policy_versions), len(want.policy_versions))
    for a, b in zip(got.policy_versions, want.policy_versions):
      self.assertIs(a, b)

  def test_defaults_and_reexports(self):
    self.assertEqual(packing.DEFAULT_PAD_POSITION, "end")
    self.assertEqual(packing.DEFAULT_PAD_ALIGN, 4096)
    self.assertEqual(packing.PAD_POSITIONS, ("end", "start"))
    self.assertIs(
        packing.resolve_pack_pad_align, common_configs.resolve_pack_pad_align
    )
    self.assertIs(
        packing.validate_pack_padding_config,
        common_configs.validate_pack_padding_config,
    )

  @parameterized.parameters(True, False)
  def test_start_row_layout(self, use_cpp):
    items = [
        _item([1, 2], [3, 4, 5], adv=1.5),
        _item([6], [7, 8], adv=0.5),
    ]
    with _packing_backend(use_cpp):
      [row] = packing.pack_chunk(
          [items],
          budget=16,
          pad_id=0,
          carried=(),
          segment_alignment_boundary=1,
          pad_position="start",
          pad_align=4,
      )
    # 8 tokens and 8 of padding: the row moves right by 8.
    np.testing.assert_array_equal(row.ids, [0] * 8 + [1, 2, 3, 4, 5, 6, 7, 8])
    np.testing.assert_array_equal(row.segment_ids, [0] * 8 + [1] * 5 + [2] * 3)
    np.testing.assert_array_equal(
        row.segment_positions, [0] * 8 + [0, 1, 2, 3, 4, 0, 1, 2]
    )
    np.testing.assert_array_equal(
        row.prompt_mask, [0] * 8 + [1, 1, 0, 0, 0, 1, 0, 0]
    )
    np.testing.assert_array_equal(
        row.completion_mask, [0] * 8 + [0, 0, 1, 1, 1, 0, 1, 1]
    )
    np.testing.assert_allclose(
        row.advantages, [0] * 8 + [0, 0, 1.5, 1.5, 1.5, 0, 0.5, 0.5]
    )
    self.assertEqual(row.num_real_segments, 2)

  @parameterized.parameters(True, False)
  def test_start_rounds_the_shift_down_to_pad_align(self, use_cpp):
    # 7 tokens leave 9 of padding: pad_align 4 moves the row by 8, and one
    # padding token stays at the end.
    with _packing_backend(use_cpp):
      [row] = packing.pack_chunk(
          [[_item([1, 2, 3], [4, 5, 6, 7])]],
          budget=16,
          pad_id=0,
          carried=(),
          segment_alignment_boundary=1,
          pad_position="start",
          pad_align=4,
      )
    np.testing.assert_array_equal(row.ids, [0] * 8 + [1, 2, 3, 4, 5, 6, 7, 0])
    np.testing.assert_array_equal(row.segment_ids, [0] * 8 + [1] * 7 + [0])

  @parameterized.parameters(True, False)
  def test_start_keeps_segment_starts_aligned(self, use_cpp):
    # With 64-token alignment the "end" row holds [0, 30) and [64, 84) and 428
    # tokens of padding; pad_align 128 moves it by 384.
    items = [
        _item(np.arange(1, 11), np.arange(1, 21)),
        _item(np.arange(1, 6), np.arange(1, 16)),
    ]
    with _packing_backend(use_cpp):
      [row] = packing.pack_chunk(
          [items],
          budget=512,
          pad_id=0,
          carried=(),
          segment_alignment_boundary=64,
          pad_position="start",
          pad_align=128,
      )
    np.testing.assert_array_equal(
        np.flatnonzero(row.segment_ids == 1), np.arange(384, 414)
    )
    np.testing.assert_array_equal(
        np.flatnonzero(row.segment_ids == 2), np.arange(448, 468)
    )

  @parameterized.parameters(True, False)
  def test_start_moves_by_the_default_pad_align(self, use_cpp):
    with _packing_backend(use_cpp):
      [row] = packing.pack_chunk(
          [[_item(np.arange(1, 11), np.arange(1, 21))]],
          budget=8192,
          pad_id=0,
          carried=(),
          segment_alignment_boundary=64,
          pad_position="start",
      )
      # 30 tokens leave 8162 of padding: the row moves by lcm(4096, 64) = 4096.
      np.testing.assert_array_equal(
          np.flatnonzero(row.segment_ids), np.arange(4096, 4126)
      )
      # With segment_alignment_boundary=96, pad_align=None resolves to
      # lcm(4096, 96) = 12288.
      [row_lcm] = packing.pack_chunk(
          [[_item(np.arange(1, 11), np.arange(1, 21))]],
          budget=16384,
          pad_id=0,
          carried=(),
          segment_alignment_boundary=96,
          pad_position="start",
      )
      np.testing.assert_array_equal(
          np.flatnonzero(row_lcm.segment_ids), np.arange(12288, 12318)
      )

  @parameterized.parameters(True, False)
  def test_start_measures_the_padding_after_the_last_real_token(self, use_cpp):
    # The shift is the padding after the row's last token, rounded down to
    # pad_align; trailing, leading, and middle zero-token segments preserve
    # exact segment numbering and alignment.
    bins = [
        [_item(np.arange(1, 41), np.arange(1, 61)), _item([], [])],
        [_item([], []), _item(np.arange(1, 41), np.arange(1, 61))],
        [
            _item(np.arange(1, 6), np.arange(1, 6)),
            _item([], []),
            _item(np.arange(1, 6), np.arange(1, 6)),
        ],
    ]
    with _packing_backend(use_cpp):
      end = packing.pack_chunk(
          bins,
          budget=300,
          pad_id=0,
          carried=(),
          segment_alignment_boundary=64,
      )
      chunk = packing.pack_chunk(
          bins,
          budget=300,
          pad_id=0,
          carried=(),
          segment_alignment_boundary=64,
          pad_position="start",
          pad_align=64,
      )
    want, _ = _rotated_like_pad_first(end, pad_align=64)
    got = _row_arrays(chunk)
    for name, value in want.items():
      np.testing.assert_array_equal(got[name], value, err_msg=name)
    np.testing.assert_array_equal(
        np.flatnonzero(chunk.segment_ids[0]), np.arange(192, 292)
    )
    np.testing.assert_array_equal(
        np.flatnonzero(chunk.segment_ids[1] == 2), np.arange(192, 292)
    )
    np.testing.assert_array_equal(
        np.flatnonzero(chunk.segment_ids[2] == 1), np.arange(192, 202)
    )
    np.testing.assert_array_equal(
        np.flatnonzero(chunk.segment_ids[2] == 3), np.arange(256, 266)
    )

  @parameterized.parameters(True, False)
  def test_start_overflow_and_bad_routed_length_raise(self, use_cpp):
    with _packing_backend(use_cpp):
      # Real segment overflow reports the unshifted bin size.
      with self.assertRaisesRegex(
          ValueError, r"pack_bin: bin size 10 exceeds budget 8\."
      ):
        packing.pack_chunk(
            [[_item([1, 2, 3, 4], [5, 6, 7, 8, 9, 10])]],
            budget=8,
            pad_id=0,
            carried=(),
            segment_alignment_boundary=1,
            pad_position="start",
            pad_align=4,
        )
      # Trailing empty segment whose alignment pushes past budget still raises.
      with self.assertRaisesRegex(
          ValueError, r"pack_bin: bin size 128 exceeds budget 120\."
      ):
        packing.pack_chunk(
            [[_item(np.arange(1, 41), np.arange(1, 61)), _item([], [])]],
            budget=120,
            pad_id=0,
            carried=(),
            segment_alignment_boundary=64,
            pad_position="start",
            pad_align=64,
        )
      # Empty segment with non-empty routed_experts still raises under shift>0.
      bad_empty = _item([], [])
      object.__setattr__(
          bad_empty, "routed_experts", np.zeros((1, 2, 2), dtype=np.int16)
      )
      with self.assertRaisesRegex(
          ValueError,
          r"routed_experts token length 1 exceeds segment token length 0",
      ):
        packing.pack_chunk(
            [[_item([1, 2], [3, 4]), bad_empty]],
            budget=16,
            pad_id=0,
            carried=(),
            segment_alignment_boundary=4,
            pad_position="start",
            pad_align=4,
        )

  @parameterized.parameters(True, False)
  def test_start_moves_routing_and_per_token_values_with_their_tokens(
      self, use_cpp
  ):
    routing = np.arange(3 * 2 * 2, dtype=np.int16).reshape(3, 2, 2)
    item = packing.PackItem(
        prompt_ids=np.array([1], dtype=np.int32),
        completion_ids=np.array([2, 3], dtype=np.int32),
        completion_mask=np.ones(2, dtype=np.float32),
        advantages=np.ones(2, dtype=np.float32),
        per_token={"returns": np.array([1.0, 2.0], dtype=np.float32)},
        routed_experts=routing,
    )
    with _packing_backend(use_cpp):
      [row] = packing.pack_chunk(
          [[item]],
          budget=8,
          pad_id=0,
          carried=("returns",),
          segment_alignment_boundary=1,
          pad_position="start",
          pad_align=4,
      )
    # 3 tokens and 5 of padding: the row moves right by 4.
    np.testing.assert_array_equal(row.ids, [0, 0, 0, 0, 1, 2, 3, 0])
    np.testing.assert_allclose(
        row.per_token["returns"], [0, 0, 0, 0, 0, 1, 2, 0]
    )
    np.testing.assert_array_equal(row.routed_experts[4:7], routing)
    np.testing.assert_array_equal(
        row.routed_experts[:4], agent_types.UNSET_ROUTED_EXPERT
    )
    np.testing.assert_array_equal(
        row.routed_experts[7:], agent_types.UNSET_ROUTED_EXPERT
    )

  @parameterized.named_parameters(
      ("int16_cpp", "int16", 6, True),
      ("int16_py", "int16", 6, False),
      ("uint8_cpp", "uint8", 6, True),
      ("uint8_py", "uint8", 6, False),
      ("uint10_div4_cpp", "uint10", 8, True),
      ("uint10_div4_py", "uint10", 8, False),
      ("uint10_tail_cpp", "uint10", 6, True),
      ("uint10_tail_py", "uint10", 6, False),
  )
  def test_start_preserves_encoded_routed_experts(self, enc, top_k, use_cpp):
    raw = np.arange(3 * 2 * top_k, dtype=np.int16).reshape(3, 2, top_k) % 64
    with _packing_backend(use_cpp):
      encoded = packing.encode_routed_experts(raw, mode=enc, batched=False)
      item = _item([1], [2, 3], routed=encoded)
      chunk = packing.pack_chunk(
          [[item], []],
          budget=8,
          pad_id=0,
          carried=(),
          segment_alignment_boundary=1,
          pad_position="start",
          pad_align=4,
      )
      decoded = packing.decode_routed_experts(
          chunk.routed_experts, batched=True
      )
    np.testing.assert_array_equal(decoded[0, 4:7], raw)
    np.testing.assert_array_equal(
        decoded[0, :4], agent_types.UNSET_ROUTED_EXPERT
    )
    np.testing.assert_array_equal(
        decoded[0, 7:], agent_types.UNSET_ROUTED_EXPERT
    )
    np.testing.assert_array_equal(decoded[1], agent_types.UNSET_ROUTED_EXPERT)

  @parameterized.parameters(True, False)
  def test_start_is_the_end_row_rotated_by_its_rounded_padding(self, use_cpp):
    rng = np.random.default_rng(0)
    shifted_rows = 0
    with _packing_backend(use_cpp):
      for _ in range(200):
        sam = int(rng.choice([1, 8, 64, 128]))
        budget = int(rng.choice([256, 300, 1000, 1024, 4096, 8192]))
        pad_align = sam * int(rng.choice([1, 2, 4, 16]))
        bins, carried = _random_bins(
            rng,
            budget=budget,
            segment_alignment_boundary=sam,
            pack_size=int(rng.integers(1, 5)),
        )
        kwargs = dict(
            budget=budget,
            pad_id=3,
            carried=carried,
            segment_alignment_boundary=sam,
        )
        end = packing.pack_chunk(bins, **kwargs)
        start = packing.pack_chunk(
            bins, pad_position="start", pad_align=pad_align, **kwargs
        )
        want, shifts = _rotated_like_pad_first(end, pad_align=pad_align)
        got = _row_arrays(start)
        self.assertCountEqual(got, want)
        for name, value in want.items():
          self.assertEqual(got[name].dtype, value.dtype, name)
          np.testing.assert_array_equal(got[name], value, err_msg=name)
        self.assertEqual(start.num_real_segments, end.num_real_segments)
        for a, b in zip(start.policy_versions, end.policy_versions):
          self.assertIs(a, b)
        for r, shift in enumerate(shifts):
          self.assertFalse(got["segment_ids"][r, :shift].any())
          np.testing.assert_array_equal(got["ids"][r, :shift], 3)
          seg_starts = np.flatnonzero(
              (got["segment_ids"][r] > 0) & (got["segment_positions"][r] == 0)
          )
          np.testing.assert_array_equal(seg_starts % sam, 0)
        shifted_rows += sum(s > 0 for s in shifts)
    self.assertGreater(shifted_rows, 100)

  @parameterized.parameters(True, False)
  def test_start_keeps_each_token_with_its_values(self, use_cpp):
    rng = np.random.default_rng(1)
    with _packing_backend(use_cpp):
      for _ in range(50):
        bins, carried = _random_bins(
            rng, budget=4096, segment_alignment_boundary=64, pack_size=3
        )
        chunk = packing.pack_chunk(
            bins,
            budget=4096,
            pad_id=3,
            carried=carried,
            segment_alignment_boundary=64,
            pad_position="start",
            pad_align=512,
        )
        for r, bin_items in enumerate(bins):
          real_items = [item for item in bin_items if item.num_tokens]
          for seg, item in enumerate(real_items, start=1):
            p = item.prompt_ids.shape[0]
            where = np.flatnonzero(chunk.segment_ids[r] == seg)
            self.assertLen(where, item.num_tokens)
            self.assertEqual(where[-1] - where[0] + 1, item.num_tokens)
            np.testing.assert_array_equal(
                chunk.ids[r, where],
                np.concatenate([item.prompt_ids, item.completion_ids]),
            )
            np.testing.assert_array_equal(
                chunk.segment_positions[r, where], np.arange(item.num_tokens)
            )
            np.testing.assert_array_equal(chunk.prompt_mask[r, where[:p]], 1.0)
            np.testing.assert_array_equal(chunk.prompt_mask[r, where[p:]], 0.0)
            np.testing.assert_array_equal(
                chunk.completion_mask[r, where[p:]], item.completion_mask
            )
            np.testing.assert_array_equal(
                chunk.advantages[r, where[p:]], item.advantages
            )
            for name in carried:
              np.testing.assert_array_equal(
                  chunk.per_token[name][r, where[p:]], item.per_token[name]
              )
            if item.routed_experts is not None:
              np.testing.assert_array_equal(
                  chunk.routed_experts[r, where], item.routed_experts
              )

  @parameterized.parameters(True, False)
  def test_end_accepts_default_or_none_pad_align(self, use_cpp):
    bins = [[_item([1, 2], [3, 4])]]
    with _packing_backend(use_cpp):
      default = packing.pack_chunk(
          bins,
          budget=16,
          pad_id=3,
          carried=(),
          segment_alignment_boundary=4,
      )
      explicit_none = packing.pack_chunk(
          bins,
          budget=16,
          pad_id=3,
          carried=(),
          segment_alignment_boundary=4,
          pad_position="end",
          pad_align=None,
      )
      self._assert_same_chunk(explicit_none, default)

  @parameterized.product(
      use_cpp=(True, False),
      pad_align=(packing.DEFAULT_PAD_ALIGN, 128, 0, -1),
  )
  def test_end_rejects_explicit_pad_align(self, use_cpp, pad_align):
    bins = [[_item([1, 2], [3, 4])]]
    with _packing_backend(use_cpp):
      with self.assertRaisesRegex(
          ValueError, "only applies with pack_pad_position='start'"
      ):
        packing.pack_chunk(
            bins,
            budget=16,
            pad_id=3,
            carried=(),
            segment_alignment_boundary=4,
            pad_position="end",
            pad_align=pad_align,
        )

  def test_cpp_and_python_bit_exact_parity_for_start_padding(self):
    rng = np.random.default_rng(7)
    for _ in range(50):
      sam = int(rng.choice([1, 8, 64]))
      budget = int(rng.choice([256, 300, 1024, 4096]))
      pad_align = sam * int(rng.choice([1, 2, 4, 8]))
      bins, carried = _random_bins(
          rng,
          budget=budget,
          segment_alignment_boundary=sam,
          pack_size=int(rng.integers(1, 5)),
      )
      kwargs = dict(
          budget=budget,
          pad_id=3,
          carried=carried,
          segment_alignment_boundary=sam,
          pad_position="start",
          pad_align=pad_align,
      )
      with _packing_backend(True):
        cpp_chunk = packing.pack_chunk(bins, **kwargs)
      with _packing_backend(False):
        py_chunk = packing.pack_chunk(bins, **kwargs)
      self._assert_same_chunk(cpp_chunk, py_chunk)

  def test_start_parallel_worker_pool_parity(self):
    ext = packing._packing_ext
    self.assertIsNotNone(ext)
    # 8 rows * 32768 tokens * 28 bytes/token (6 base + 1 per_token) ~= 7.3 MiB
    # > MIN_PARALLEL_BYTES (4 MiB), exercising PackingWorkerPool::ParallelFor.
    n_rows = 8
    budget = 32768
    sam = 64
    pad_align = 1024
    rng = np.random.default_rng(13)
    bins = []
    for r in range(n_rows):
      if r == n_rows - 1:
        bins.append([])
        continue
      n_segs = 1 + (r % 3)
      row_items = []
      for _ in range(n_segs):
        p_len = int(rng.integers(32, 512))
        c_len = int(rng.integers(32, 512))
        row_items.append(
            _item(
                rng.integers(1, 1000, size=p_len, dtype=np.int32),
                rng.integers(1, 1000, size=c_len, dtype=np.int32),
                adv=float(rng.standard_normal()),
                per_token={
                    "returns": rng.standard_normal(c_len).astype(np.float32)
                },
            )
        )
      bins.append(row_items)
    kwargs = dict(
        budget=budget,
        pad_id=5,
        carried=("returns",),
        segment_alignment_boundary=sam,
        pad_position="start",
        pad_align=pad_align,
    )
    orig_threads = ext.get_packing_threads()
    try:
      ext.set_packing_threads(min(4, ext.MAX_PACKING_THREADS))
      with _packing_backend(True):
        cpp_chunk = packing.pack_chunk(bins, **kwargs)
    finally:
      ext.set_packing_threads(orig_threads)
    with _packing_backend(False):
      py_chunk = packing.pack_chunk(bins, **kwargs)
    self._assert_same_chunk(cpp_chunk, py_chunk)
    # Every non-empty row actually shifted right by a positive multiple of
    # pad_align.
    for r in range(n_rows - 1):
      first_real = int(np.flatnonzero(cpp_chunk.segment_ids[r] > 0)[0])
      self.assertGreater(first_real, 0)
      self.assertEqual(first_real % pad_align, 0)
    self.assertFalse(cpp_chunk.segment_ids[n_rows - 1].any())

  def test_pack_core_and_fast_chunks_start_padding_parity(self):
    items = [
        _item(np.arange(1, 11), np.arange(11, 21), adv=1.0),
        _item(np.arange(1, 6), np.arange(6, 16), adv=-0.5),
        _item(np.arange(1, 31), np.arange(31, 61), adv=0.25),
    ]
    kwargs = dict(
        budget=256,
        pack_size=2,
        pad_id=0,
        segment_alignment_boundary=16,
        pad_position="start",
        pad_align=64,
    )
    with _packing_backend(True):
      cpp_chunks = packing.pack_core(items, **kwargs)
      fast_chunks_with_bins, leftover = packing.pack_chunks_with_bins_fast(
          items,
          carried=(),
          budget=256,
          pack_size=2,
          max_segments=256,
          pad_id=0,
          segment_alignment_boundary=16,
          pad_position="start",
          pad_align=64,
      )
    with _packing_backend(False):
      py_chunks = packing.pack_core(items, **kwargs)
    self.assertEmpty(leftover)
    self.assertLen(cpp_chunks, len(py_chunks))
    self.assertLen(fast_chunks_with_bins, len(py_chunks))
    for cpp_c, (fast_c, _), py_c in zip(
        cpp_chunks, fast_chunks_with_bins, py_chunks
    ):
      self._assert_same_chunk(cpp_c, py_c)
      self._assert_same_chunk(fast_c, py_c)

  @parameterized.named_parameters(
      ("zero_align", 0, 64),
      ("negative_align", -64, 64),
      ("not_multiple_of_sam", 100, 64),
      ("zero_sam", 64, 0),
  )
  def test_cpp_ext_validates_pad_first_args(self, pad_align, sam):
    ext = packing._packing_ext
    self.assertIsNotNone(ext)
    items = [_item([1, 2], [3, 4])]
    with self.assertRaisesRegex(ValueError, "must be (a )?positive"):
      ext.pack_chunk_fast([items], [], 128, 0, sam, None, True, pad_align)
    with self.assertRaisesRegex(ValueError, "must be (a )?positive"):
      ext.pack_sequence_chunks_fast(
          items, [], 128, 1, 128, 0, sam, 0, True, pad_align
      )

  @parameterized.parameters(True, False)
  def test_rows_that_cannot_move_are_unchanged(self, use_cpp):
    bins = [
        [_item(np.arange(1, 5), np.arange(1, 5))],
        [_item([1], [2, 3])],
        [],
        [_item([], [])],
    ]
    kwargs = dict(
        budget=8, pad_id=0, carried=(), segment_alignment_boundary=1
    )
    with _packing_backend(use_cpp):
      self._assert_same_chunk(
          packing.pack_chunk(
              bins, pad_position="start", pad_align=8, **kwargs
          ),
          packing.pack_chunk(bins, **kwargs),
      )
      empty_bins = packing.pack_chunk(
          [], pad_position="start", pad_align=4, **kwargs
      )
      self.assertEmpty(empty_bins)

  @parameterized.named_parameters(
      ("unknown_position_cpp", "middle", None, 64, True),
      ("unknown_position_py", "middle", None, 64, False),
      ("capitalized_position_cpp", "Start", None, 64, True),
      ("capitalized_position_py", "Start", None, 64, False),
      ("zero_align_cpp", "start", 0, 64, True),
      ("zero_align_py", "start", 0, 64, False),
      ("negative_align_cpp", "start", -64, 64, True),
      ("negative_align_py", "start", -64, 64, False),
      ("bool_align_cpp", "start", True, 1, True),
      ("bool_align_py", "start", True, 1, False),
      ("str_align_cpp", "start", "64", 64, True),
      ("str_align_py", "start", "64", 64, False),
      ("float_align_cpp", "start", 64.0, 64, True),
      ("float_align_py", "start", 64.0, 64, False),
      ("align_not_a_multiple_cpp", "start", 100, 64, True),
      ("align_not_a_multiple_py", "start", 100, 64, False),
      ("align_below_segment_alignment_cpp", "start", 32, 64, True),
      ("align_below_segment_alignment_py", "start", 32, 64, False),
      ("end_with_explicit_align_cpp", "end", 4096, 64, True),
      ("end_with_explicit_align_py", "end", 4096, 64, False),
  )
  def test_invalid_settings_raise(self, pad_position, pad_align, sam, use_cpp):
    items = [_item([1, 2], [3])]
    kwargs = dict(
        pad_position=pad_position,
        pad_align=pad_align,
        segment_alignment_boundary=sam,
    )
    with self.assertRaisesRegex(ValueError, "pack_pad_"):
      packing.validate_pack_padding_config(
          pad_position, pad_align, segment_alignment_boundary=sam
      )
    with _packing_backend(use_cpp):
      with self.assertRaisesRegex(ValueError, "pack_pad_"):
        packing.pack_chunk([items], budget=8192, pad_id=0, carried=(), **kwargs)
      with self.assertRaisesRegex(ValueError, "pack_pad_"):
        packing.pack_chunk([], budget=8192, pad_id=0, carried=(), **kwargs)

  @parameterized.named_parameters(
      ("equal_64", 64, 64),
      ("large_multiple_4096", 4096, 64),
      ("unit_boundary", 100, 1),
      ("odd_equal_3", 3, 3),
  )
  def test_start_accepts_any_multiple_of_the_segment_alignment(
      self, pad_align, sam
  ):
    self.assertEqual(
        packing.validate_pack_padding_config(
            "start", pad_align, segment_alignment_boundary=sam
        ),
        ("start", pad_align),
    )

  @parameterized.named_parameters(
      ("default_end_packing_off", "end", None, 64, None, False, ("end", None)),
      (
          "start_np_integer_align",
          "start",
          np.int64(128),
          64,
          4096,
          True,
          ("start", 128),
      ),
      ("start_no_budget_cap", "start", 4096, 64, None, True, ("start", 4096)),
  )
  def test_validate_pack_padding_config_valid(
      self, pad_position, pad_align, sam, max_packed_len, packing_enabled, want
  ):
    self.assertEqual(
        packing.validate_pack_padding_config(
            pad_position,
            pad_align,
            segment_alignment_boundary=sam,
            max_packed_len=max_packed_len,
            packing_enabled=packing_enabled,
        ),
        want,
    )

  @parameterized.named_parameters(
      (
          "start_with_packing_disabled",
          "start",
          None,
          64,
          None,
          False,
          "does not pack",
      ),
      (
          "explicit_align_with_packing_disabled",
          "end",
          128,
          64,
          None,
          False,
          "does not pack",
      ),
      (
          "align_ge_max_packed_len",
          "start",
          4096,
          64,
          4096,
          True,
          "never moves a row",
      ),
      (
          "explicit_align_with_end",
          "end",
          128,
          64,
          4096,
          True,
          "only applies with pack_pad_position='start'",
      ),
      (
          "non_positive_sam_with_packing_disabled",
          "end",
          None,
          0,
          None,
          False,
          "segment_alignment_boundary",
      ),
      (
          "bool_sam_with_packing_disabled",
          "end",
          None,
          True,
          None,
          False,
          "segment_alignment_boundary",
      ),
  )
  def test_validate_pack_padding_config_invalid(
      self,
      pad_position,
      pad_align,
      sam,
      max_packed_len,
      packing_enabled,
      regex,
  ):
    with self.assertRaisesRegex(ValueError, regex):
      packing.validate_pack_padding_config(
          pad_position,
          pad_align,
          segment_alignment_boundary=sam,
          max_packed_len=max_packed_len,
          packing_enabled=packing_enabled,
      )


if __name__ == "__main__":
  absltest.main()
