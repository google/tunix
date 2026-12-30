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

"""Unit and zero-dependency isolation tests for `tunix.weights.manifest`."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

from absl.testing import absltest
from tunix.weights import manifest as weight_manifest

_FORBIDDEN_IMPORT_PREFIXES = (
    "jax",
    "flax",
    "numpy",
    "ml_dtypes",
    "tunix.models",
    "tunix.generate",
    "tunix.rl",
)


class ManifestTest(absltest.TestCase):
  """Tests PrimOp schema, validation, inversion, templates, and stdlib isolation."""

  def test_import_and_helpers_are_stdlib_only(self):
    if sys.executable:
      code = (
          "import sys; "
          f"sys.path[:] = {sys.path!r}; "
          "from tunix.weights import manifest; "
          "tpls = manifest.render_json_templates("
          "'[{\"id\": \"w\", \"source_pattern\": [\"a.{i}\"], "
          "\"target_pattern\": [\"b.{i}\"], "
          "\"ops\": [{\"transpose\": {\"axes\": [1, 0]}}]}]'); "
          "m = manifest.generate_manifest("
          "'demo', tpls, axes={'i': 2}, sharding_rules={'w': ('tp', None)}); "
          "inv = manifest.invert_manifest(m); "
          "spec = manifest.WeightMappingSpec.from_json("
          "manifest.WeightMappingSpec.from_dict(inv).to_json()); "
          "assert manifest.active_source_keys(spec) == {'b.0', 'b.1'}; "
          f"prefixes = {_FORBIDDEN_IMPORT_PREFIXES!r}; "
          "bad = [mod for mod in sys.modules if any("
          "mod == p or mod.startswith(p + '.') for p in prefixes)]; "
          "assert not bad, f'unexpected imports: {bad}'"
      )
      proc = subprocess.run(
          [sys.executable, "-c", code],
          check=False,
          capture_output=True,
          text=True,
      )
      self.assertEqual(
          proc.returncode,
          0,
          msg=f"stdout={proc.stdout}\nstderr={proc.stderr}",
      )
      return

    templates = weight_manifest.render_json_templates(
        '[{"id": "w", "source_pattern": ["a.{i}"],'
        ' "target_pattern": ["b.{i}"],'
        ' "ops": [{"transpose": {"axes": [1, 0]}}]}]'
    )
    generated = weight_manifest.generate_manifest(
        "demo",
        templates,
        axes={"i": 2},
        sharding_rules={"w": ("tp", None)},
    )
    inv = weight_manifest.invert_manifest(generated)
    spec = weight_manifest.WeightMappingSpec.from_json(
        weight_manifest.WeightMappingSpec.from_dict(inv).to_json()
    )
    self.assertEqual(weight_manifest.active_source_keys(spec), {"b.0", "b.1"})
    bad = [
        mod
        for mod in sys.modules
        if any(
            mod == prefix or mod.startswith(f"{prefix}.")
            for prefix in _FORBIDDEN_IMPORT_PREFIXES
        )
    ]
    self.assertEmpty(bad, msg=f"Unexpected imports: {bad}")

  def test_all_prim_ops_invert_round_trip(self):
    manifest = {
        "schema_version": weight_manifest.SCHEMA_VERSION,
        "model_type": "test_prim_ops",
        "rules": [
            {
                "source_keys": ["k1"],
                "target_keys": ["t1"],
                "ops": [
                    {"transpose": {"axes": [2, 0, 1]}},
                    {
                        "reshape": {
                            "src_shape": [4, 2, 3],
                            "dst_shape": [8, 3],
                        }
                    },
                    {"pad": {"axis": 0, "sizes": [8, 2]}},
                    {"unpad": {"axis": 0, "sizes": [8, 2]}},
                    {"repeat": {"axis": 1, "times": 2}},
                    {"unrepeat": {"axis": 1, "times": 2}},
                    {
                        "cast": {
                            "src_dtype": "float32",
                            "dst_dtype": "bfloat16",
                        }
                    },
                ],
                "sharding": ["tp", None],
            },
            {
                "source_keys": ["a", "b"],
                "target_keys": ["ab_concat"],
                "ops": [{"concat": {"axis": 0, "sizes": [4, 4]}}],
            },
            {
                "source_keys": ["ab_split"],
                "target_keys": ["s0", "s1"],
                "ops": [{"split": {"axis": 0, "sizes": [3, 5]}}],
            },
            {
                "source_keys": ["e0", "e1"],
                "target_keys": ["e_stack"],
                "ops": [{"stack": {"axis": 0}}],
            },
            {
                "source_keys": ["e_unstack"],
                "target_keys": ["u0", "u1"],
                "ops": [{"unstack": {"axis": 0}}],
            },
            {
                "source_keys": ["id_src"],
                "target_keys": ["id_dst"],
                "ops": [{"scale": {"factor": 2.0}}],
            },
        ],
        "tied_keys": [["embed", "lm_head"]],
        "dropped_keys": ["rotary_emb.inv_freq"],
    }
    inv = weight_manifest.invert_manifest(manifest)
    self.assertEqual(inv["tied_keys"], [])
    self.assertIn("lm_head", inv["dropped_keys"])
    self.assertNotIn("sharding", inv["rules"][0])
    round_trip = weight_manifest.invert_manifest(inv)
    expected_rules = [
        {k: v for k, v in r.items() if k != "sharding"}
        for r in manifest["rules"]
    ]
    self.assertEqual(round_trip["rules"], expected_rules)

  def test_spec_dataclass_and_parse_manifest(self):
    spec = weight_manifest.WeightMappingSpec(
        rules=(
            weight_manifest.ParamRule(
                source_keys=("hf.w",),
                target_keys=("tunix.w",),
                ops=({"transpose": {"axes": [1, 0]}},),
                sharding=("tp", None),
            ),
            weight_manifest.ParamRule(
                source_keys=("shared.norm",),
                target_keys=("shared.norm",),
                ops=({"scale": {"factor": 2.0}},),
            ),
        ),
        tied_keys=(("embed", "lm_head"),),
        dropped_keys=("unused",),
        model_type="test_model",
    )
    as_dict = spec.to_dict()
    self.assertEqual(as_dict["model_type"], "test_model")
    self.assertTrue(spec.to_json().startswith('{"dropped_keys":'))
    self.assertEqual(weight_manifest.parse_manifest(spec), as_dict)
    self.assertEqual(weight_manifest.parse_manifest(spec.to_json()), as_dict)
    self.assertEqual(
        weight_manifest.WeightMappingSpec.from_json(spec.to_json()), spec
    )

    inv = weight_manifest.invert_manifest(spec)
    self.assertEqual(inv["rules"][0]["source_keys"], ["tunix.w"])
    self.assertEqual(inv["rules"][0]["target_keys"], ["hf.w"])
    self.assertEqual(inv["rules"][1]["ops"], [{"scale": {"factor": 0.5}}])
    self.assertEqual(inv["tied_keys"], [])
    self.assertIn("lm_head", inv["dropped_keys"])

  def test_generate_manifest_and_template_expansion(self):
    templates = weight_manifest.render_json_templates(
        """[
          {
            "id": "embed_tokens",
            "source_pattern": ["model.embed_tokens.weight"],
            "target_pattern": ["embedder.input_embedding"],
            "ops": [{"cast": {"src_dtype": "bfloat16", "dst_dtype": "float32"}}]
          },
          {
            "id": "q_proj",
            "source_pattern": ["model.layers.{i}.self_attn.q_proj.weight"],
            "target_pattern": ["layers.{i}.attn.q_proj.w"],
            "ops": [
              {"transpose": {"axes": [1, 0]}},
              {"reshape": {"src_shape": [$d, $d], "dst_shape": [$d, $n, $h]}},
              {"repeat": {"axis": 1, "times": 2}}
            ]
          },
          {
            "id": "moe_gate_up",
            "axes": {"i": [1]},
            "source_pattern": [
              "model.layers.{i}.mlp.experts.{e}.gate.weight",
              "model.layers.{i}.mlp.experts.{e}.up.weight"
            ],
            "target_pattern": ["layers.{i}.mlp.gate_up_proj"],
            "ops": [
              {"concat": {"axis": 1, "sizes": [$s, $s]}},
              {"stack": {"axis": 0}}
            ]
          }
        ]""",
        "",
        d=16,
        n=4,
        h=4,
        s=8,
    )
    manifest = weight_manifest.generate_manifest(
        model_type="generic_moe",
        template_rules=templates,
        axes={"i": 2, "e": 2},
        sharding_rules={"q_proj": ["fsdp", "tp", None]},
        tied_keys=[("embedder.input_embedding", "lm_head.w")],
        dropped_keys=["rotary_emb.inv_freq"],
    )
    self.assertEqual(manifest["model_type"], "generic_moe")
    self.assertEqual(
        manifest["tied_keys"], [["embedder.input_embedding", "lm_head.w"]]
    )
    self.assertEqual(manifest["dropped_keys"], ["rotary_emb.inv_freq"])
    self.assertLen(manifest["rules"], 4)
    self.assertEqual(
        manifest["rules"][1]["ops"][1],
        {"reshape": {"src_shape": [16, 16], "dst_shape": [16, 4, 4]}},
    )
    self.assertEqual(manifest["rules"][1]["sharding"], ["fsdp", "tp", None])
    self.assertEqual(
        manifest["rules"][3]["source_keys"],
        [
            "model.layers.1.mlp.experts.0.gate.weight",
            "model.layers.1.mlp.experts.0.up.weight",
            "model.layers.1.mlp.experts.1.gate.weight",
            "model.layers.1.mlp.experts.1.up.weight",
        ],
    )
    inv = weight_manifest.invert_manifest(manifest)
    self.assertEqual(inv["tied_keys"], [])
    self.assertIn("lm_head.w", inv["dropped_keys"])
    self.assertEqual(
        weight_manifest.invert_manifest(inv)["rules"],
        [
            {k: v for k, v in r.items() if k != "sharding"}
            for r in manifest["rules"]
        ],
    )
    src_keys = weight_manifest.active_source_keys(manifest)
    self.assertIn("model.embed_tokens.weight", src_keys)
    self.assertNotIn("rotary_emb.inv_freq", src_keys)
    self.assertEqual(
        weight_manifest.generate_manifest("empty", [])["rules"], []
    )
    self.assertEqual(
        weight_manifest.active_source_keys({"rules": []}), frozenset()
    )
    dropped_src = weight_manifest.active_source_keys({
        "rules": [
            {"source_keys": ["keep.w"], "target_keys": ["k.w"], "ops": []},
            {"source_keys": ["drop.w"], "target_keys": ["d.w"], "ops": []},
        ],
        "dropped_keys": ["drop.w"],
    })
    self.assertEqual(dropped_src, frozenset({"keep.w"}))

    # Engine-level variant affixes are template placeholders: one template
    # expands to any prefix / suffix layout via explicit template vars.
    affix_json = """[
      {
        "source_pattern": ["${lm}embed_tokens.weight"],
        "target_pattern": ["embedder.input_embedding"],
        "ops": []
      },
      {
        "source_pattern": ["${lm}layers.{i}.experts.gate_up_proj${moe}"],
        "target_pattern": ["layers.{i}.moe.gating_einsum"],
        "ops": [{"transpose": {"axes": [1, 0]}}]
      }
    ]"""
    wrapped_m = weight_manifest.generate_manifest(
        model_type="affix_test/wrapped",
        template_rules=weight_manifest.render_json_templates(
            affix_json, lm="model.language_model.", moe=""
        ),
        axes={"i": 1},
        dropped_keys=["lm_head.weight"],
    )
    self.assertEqual(
        wrapped_m["rules"][0]["source_keys"],
        ["model.language_model.embed_tokens.weight"],
    )
    self.assertEqual(
        wrapped_m["rules"][1]["source_keys"],
        ["model.language_model.layers.0.experts.gate_up_proj"],
    )
    rewritten_m = weight_manifest.generate_manifest(
        model_type="affix_test/bare",
        template_rules=weight_manifest.render_json_templates(
            affix_json, lm="", moe=".weight"
        ),
        axes={"i": 1},
        dropped_keys=["lm_head.weight"],
    )
    self.assertEqual(
        rewritten_m["rules"][0]["source_keys"], ["embed_tokens.weight"]
    )
    self.assertEqual(
        rewritten_m["rules"][1]["source_keys"],
        ["layers.0.experts.gate_up_proj.weight"],
    )
    self.assertEqual(rewritten_m["dropped_keys"], ["lm_head.weight"])
    self.assertEqual(rewritten_m["model_type"], "affix_test/bare")
    # A layout that does not define every affix of the template fails fast.
    with self.assertRaises(KeyError):
      weight_manifest.render_json_templates(affix_json, lm="model.")

  def test_validation_rejects_invalid_ops_and_rules(self):
    bad_ops: tuple[tuple[str, dict[str, Any]], ...] = (
        ("unknown_op", {}),
        ("stack", {"axis": "0"}),
        ("stack", {"axis": True}),
        ("unstack", {"axis": "0"}),
        ("unstack", {"axis": False}),
        ("transpose", {"axes": []}),
        ("transpose", {"axes": [0, 0]}),
        ("reshape", {"src_shape": [], "dst_shape": []}),
        ("reshape", {"src_shape": [2], "dst_shape": []}),
        ("reshape", {"src_shape": [-2, -3], "dst_shape": [6]}),
        ("reshape", {"src_shape": [6], "dst_shape": [-2, -3]}),
        ("reshape", {"src_shape": [2, 3], "dst_shape": [2, 2]}),
        ("concat", {"axis": "0", "sizes": [2, 2]}),
        ("concat", {"axis": True, "sizes": [2, 2]}),
        ("concat", {"axis": 0, "sizes": []}),
        ("concat", {"axis": 0, "sizes": [0, 2]}),
        ("split", {"axis": "0", "sizes": [2, 2]}),
        ("split", {"axis": True, "sizes": [2, 2]}),
        ("split", {"axis": 0, "sizes": []}),
        ("split", {"axis": 0, "sizes": [0, 2]}),
        ("pad", {"axis": "0", "sizes": [1, 1]}),
        ("pad", {"axis": True, "sizes": [1, 1]}),
        ("pad", {"axis": 0, "sizes": [4]}),
        ("pad", {"axis": 0, "sizes": [1, -1]}),
        ("unpad", {"axis": "0", "sizes": [1, 1]}),
        ("unpad", {"axis": True, "sizes": [1, 1]}),
        ("unpad", {"axis": 0, "sizes": [4]}),
        ("unpad", {"axis": 0, "sizes": [1, -1]}),
        ("repeat", {"axis": "0", "times": 2}),
        ("repeat", {"axis": True, "times": 2}),
        ("repeat", {"axis": 0, "times": True}),
        ("repeat", {"axis": 0, "times": 0}),
        ("unrepeat", {"axis": "0", "times": 2}),
        ("unrepeat", {"axis": True, "times": 2}),
        ("unrepeat", {"axis": 0, "times": False}),
        ("unrepeat", {"axis": 0, "times": 0}),
        ("cast", {"src_dtype": "float32", "dst_dtype": ""}),
        ("scale", {"factor": 0.0}),
        ("scale", {"factor": float("inf")}),
        ("scale", {"factor": float("nan")}),
    )
    for op_name, bad_kw in bad_ops:
      with self.assertRaises(ValueError):
        weight_manifest.validate_op(op_name, bad_kw)
      with self.assertRaises(ValueError):
        weight_manifest.invert_op(op_name, bad_kw)

    with self.assertRaises(ValueError):
      weight_manifest.ParamRule(source_keys=(), target_keys=("a",))
    with self.assertRaises(ValueError):
      weight_manifest.ParamRule.from_dict(
          {"source_keys": ["a"], "target_keys": ["b"], "ops": [], "extra": 1}
      )

    bad_rules: tuple[dict[str, Any], ...] = (
        {"source_keys": [], "target_keys": ["a"], "ops": []},
        {"source_keys": "abc", "target_keys": ["a"], "ops": []},
        {
            "source_keys": ["a"],
            "target_keys": ["b"],
            "ops": [],
            "sharding": "tp",
        },
        {"source_keys": ["a"], "target_keys": ["b"], "ops": "not_a_list"},
        {"source_keys": ["a"], "target_keys": ["b"], "ops": [{}]},
        {"source_keys": ["a"], "target_keys": ["b"], "ops": [{"unknown": {}}]},
    )
    for bad_rule in bad_rules:
      with self.assertRaises(ValueError):
        weight_manifest.validate_rule(bad_rule)

    bad_manifests: tuple[Any, ...] = (
        {"schema_version": "0.0", "rules": []},
        "[]",
        "123",
        {"rules": [], "dropped_keys": "abc"},
        {"rules": [], "tied_keys": ["ab"]},
        {"rules": "not_a_list"},
        {"rules": [{"source_keys": [], "target_keys": ["a"], "ops": []}]},
    )
    for bad_manifest in bad_manifests:
      with self.assertRaises(ValueError):
        weight_manifest.parse_manifest(bad_manifest)


if __name__ == "__main__":
  absltest.main()
