# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for HFManifestConverter."""

import json
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax.numpy as jnp
import numpy as np
from tunix.models import hf_mapping
from tunix.rl.weight_sync import hf_manifest_converter
from tunix.rl.weight_sync import weight_utils


class _TinyManifestModel(nnx.Module):

  def __init__(self, to_hf: dict[str, object]):
    self._to_hf = to_hf

  def to_hf_manifest(self):
    return self._to_hf


class HFManifestConverterTest(absltest.TestCase):

  def test_compiles_once_canonicalizes_and_casts_mixed_precision(self):
    to_hf = {
        "rules": [
            {
                "source_keys": ["w"],
                "target_keys": ["hf.w"],
                "ops": [{"transpose": {"axes": [1, 0]}}],
            },
            {
                "source_keys": ["norm"],
                "target_keys": ["hf.norm"],
                "ops": [],
            },
        ]
    }
    from_hf = json.dumps({
        "rules": [
            {
                "source_keys": ["hf.w"],
                "target_keys": ["model.layers.10.w"],
                "ops": [{"reshape": {"src_shape": [2, 2], "dst_shape": [4]}}],
            },
            {
                "source_keys": ["hf.norm"],
                "target_keys": ["model.layers.2.norm"],
                "ops": [],
            },
        ]
    })
    param_dtypes = (
        ("layers.2.norm", "float32"),
        ("layers.10.w", "bfloat16"),
    )
    converter = hf_manifest_converter.HFManifestConverter(from_hf, param_dtypes)
    self.assertEqual(converter.hf_manifest, from_hf)
    self.assertEqual(converter.param_dtypes, param_dtypes)
    self.assertTrue(converter.matches(from_hf, param_dtypes))
    self.assertFalse(
        converter.matches(from_hf, (("layers.2.norm", "bfloat16"),))
    )

    model = _TinyManifestModel(to_hf)
    state = nnx.State({
        "w": nnx.Param(jnp.arange(4, dtype=jnp.float32).reshape(2, 2)),
        "norm": nnx.Param(jnp.array([1.0, 2.0], dtype=jnp.bfloat16)),
    })

    with mock.patch.object(
        hf_mapping, "to_hf_impl", wraps=hf_mapping.to_hf_impl
    ) as traced:
      out1 = converter.convert(model, state)
      out2 = converter.convert(model, state)
    self.assertEqual(traced.call_count, 1)
    self.assertIsInstance(out1, weight_utils.OrderedWeights)
    self.assertEqual(tuple(out1.keys()), ("layers.2.norm", "layers.10.w"))
    self.assertEqual(out1["layers.2.norm"].dtype, jnp.float32)
    self.assertEqual(out1["layers.10.w"].dtype, jnp.bfloat16)
    np.testing.assert_array_equal(out1["layers.2.norm"], [1.0, 2.0])
    self.assertEqual(out1["layers.10.w"].tolist(), [0.0, 2.0, 1.0, 3.0])
    self.assertEqual(tuple(out2.keys()), tuple(out1.keys()))

  def test_preserves_indexed_and_model_prefixed_source_keys(self):
    to_hf = {
        "rules": [
            {
                "source_keys": ["audio_encoder.feature.subsampling_0.kernel"],
                "target_keys": ["hf.audio.subsampling_0.weight"],
                "ops": [],
            },
            {
                "source_keys": ["audio_encoder.feature.norm_0.scale"],
                "target_keys": ["hf.audio.norm_0.weight"],
                "ops": [],
            },
            {
                "source_keys": ["model.embed_tokens.weight"],
                "target_keys": ["hf.embed_tokens.weight"],
                "ops": [],
            },
        ]
    }
    from_hf = json.dumps({
        "rules": [
            {
                "source_keys": ["hf.audio.subsampling_0.weight"],
                "target_keys": ["audio_encoder.feature.subsampling.0.kernel"],
                "ops": [],
            },
            {
                "source_keys": ["hf.audio.norm_0.weight"],
                "target_keys": ["audio_encoder.feature.norm.0.scale"],
                "ops": [],
            },
            {
                "source_keys": ["hf.embed_tokens.weight"],
                "target_keys": ["model.embed_tokens.weight"],
                "ops": [],
            },
        ]
    })
    param_dtypes = (
        ("audio_encoder.feature.subsampling.0.kernel", "float32"),
        ("audio_encoder.feature.norm.0.scale", "float32"),
        ("embed_tokens.weight", "float32"),
    )
    model = _TinyManifestModel(to_hf)
    converter = hf_manifest_converter.HFManifestConverter(from_hf, param_dtypes)
    subsampling = jnp.arange(6, dtype=jnp.float32).reshape(2, 3)
    norm = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    embed = jnp.arange(8, dtype=jnp.float32).reshape(4, 2)

    nnx_state = nnx.State({
        "audio_encoder": {
            "feature": {
                "subsampling_0": {"kernel": nnx.Param(subsampling)},
                "norm_0": {"scale": nnx.Param(norm)},
            }
        },
        "model": {"embed_tokens": {"weight": nnx.Param(embed)}},
    })
    dict_state = {
        "audio_encoder": {
            "feature": {
                "subsampling_0": {"kernel": subsampling},
                "norm_0": {"scale": norm},
            }
        },
        "model": {"embed_tokens": {"weight": embed}},
    }

    for kind, state in (("nnx_state", nnx_state), ("nested_dict", dict_state)):
      with self.subTest(kind=kind):
        out = converter.convert(model, state)
        self.assertEqual(tuple(out.keys()), tuple(k for k, _ in param_dtypes))
        np.testing.assert_array_equal(
            out["audio_encoder.feature.subsampling.0.kernel"], subsampling
        )
        np.testing.assert_array_equal(
            out["audio_encoder.feature.norm.0.scale"], norm
        )
        np.testing.assert_array_equal(out["embed_tokens.weight"], embed)

  def test_rejects_missing_unknown_colliding_empty_and_non_float_mismatch(self):
    to_hf = {
        "rules": [{
            "source_keys": ["w"],
            "target_keys": ["hf.w"],
            "ops": [],
        }]
    }
    from_hf = json.dumps({
        "rules": [{
            "source_keys": ["hf.w"],
            "target_keys": ["model.dst.w"],
            "ops": [],
        }]
    })
    model = _TinyManifestModel(to_hf)

    # Missing destination key.
    missing_conv = hf_manifest_converter.HFManifestConverter(
        from_hf, (("dst.w", "float32"), ("dst.missing", "float32"))
    )
    with self.assertRaisesRegex(ValueError, "missing destination keys"):
      missing_conv.convert(model, {"w": jnp.ones((2, 2), dtype=jnp.float32)})

    # Unknown converted key.
    unknown_conv = hf_manifest_converter.HFManifestConverter(from_hf, ())
    with self.assertRaisesRegex(ValueError, "no destination counterpart"):
      unknown_conv.convert(model, {"w": jnp.ones((2, 2), dtype=jnp.float32)})

    # Duplicate and empty source keys.
    valid_conv = hf_manifest_converter.HFManifestConverter(
        from_hf, (("dst.w", "float32"),)
    )
    with self.assertRaisesRegex(ValueError, "Duplicate source parameter key"):
      valid_conv.convert(
          model,
          {
              "a.b": jnp.ones((2, 2), dtype=jnp.float32),
              "a": {"b": jnp.ones((2, 2), dtype=jnp.float32)},
          },
      )
    with self.assertRaisesRegex(ValueError, "flattened to an empty key"):
      valid_conv.convert(model, {"": jnp.ones((2, 2), dtype=jnp.float32)})

    # Non-floating dtype mismatch.
    int_conv = hf_manifest_converter.HFManifestConverter(
        from_hf, (("dst.w", "int32"),)
    )
    with self.assertRaisesRegex(ValueError, "non-floating dtype mismatch"):
      int_conv.convert(model, {"w": jnp.ones((2, 2), dtype=jnp.float32)})

    # Colliding canonical destination keys.
    colliding_to_hf = {
        "rules": [
            {"source_keys": ["w1"], "target_keys": ["hf.w1"], "ops": []},
            {"source_keys": ["w2"], "target_keys": ["hf.w2"], "ops": []},
        ]
    }
    colliding_from_hf = json.dumps({
        "rules": [
            {"source_keys": ["hf.w1"], "target_keys": ["model.w"], "ops": []},
            {"source_keys": ["hf.w2"], "target_keys": ["base.w"], "ops": []},
        ]
    })
    colliding_conv = hf_manifest_converter.HFManifestConverter(
        colliding_from_hf, (("w", "float32"),)
    )
    with self.assertRaisesRegex(ValueError, "collide on canonical key"):
      colliding_conv.convert(
          _TinyManifestModel(colliding_to_hf),
          {
              "w1": jnp.ones((2,), dtype=jnp.float32),
              "w2": jnp.ones((2,), dtype=jnp.float32),
          },
      )

    # Empty canonical destination key.
    empty_dst_from_hf = json.dumps({
        "rules": [
            {"source_keys": ["hf.w"], "target_keys": ["model"], "ops": []},
        ]
    })
    empty_dst_conv = hf_manifest_converter.HFManifestConverter(
        empty_dst_from_hf, ()
    )
    with self.assertRaisesRegex(ValueError, "canonicalized to an empty key"):
      empty_dst_conv.convert(model, {"w": jnp.ones((2,), dtype=jnp.float32)})


if __name__ == "__main__":
  absltest.main()
