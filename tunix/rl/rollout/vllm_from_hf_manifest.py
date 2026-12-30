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

"""Declarative PrimOp `HF -> vllm_jax` weight-mapping manifests."""

# TODO(b/583676207): Delegate to `tpu_inference` once it exposes native
# `HF -> backend` `weight_mapping` manifests (analogous to `vllm-torchtpu` in
# b/581880626).
# TODO(b/599846230): Migrate Qwen3 manifest construction to
# `tunix.weights.vllm_jax.qwen3.build_manifest` (keeping only the live
# `dst_shapes` prefix/leaf-suffix adapter at the rollout boundary, and updating
# synthetic unit test fixtures for `head_dim` padding).

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, Protocol

from tunix.models import hf_mapping

_QWEN3_VLLM_JAX_FROM_HF_BASE_JSON = """[
  {
    "source_pattern": ["model.embed_tokens.weight"],
    "target_pattern": ["embed_tokens.weight"],
    "ops": []
  },
  {
    "source_pattern": ["model.norm.weight"],
    "target_pattern": ["norm.weight"],
    "ops": []
  },
  {
    "source_pattern": ["model.layers.{i}.input_layernorm.weight"],
    "target_pattern": ["layers.{i}.input_layernorm.weight"],
    "ops": []
  },
  {
    "source_pattern": ["model.layers.{i}.post_attention_layernorm.weight"],
    "target_pattern": ["layers.{i}.post_attention_layernorm.weight"],
    "ops": []
  },
  {
    "source_pattern": ["model.layers.{i}.self_attn.q_norm.weight"],
    "target_pattern": ["layers.{i}.self_attn.q_norm.weight"],
    "ops": []
  },
  {
    "source_pattern": ["model.layers.{i}.self_attn.k_norm.weight"],
    "target_pattern": ["layers.{i}.self_attn.k_norm.weight"],
    "ops": []
  },
  {
    "source_pattern": ["model.layers.{i}.self_attn.k_proj.weight"],
    "target_pattern": ["layers.{i}.self_attn.k_proj.weight"],
    "ops": [
      {"transpose": {"axes": [1, 0]}},
      {"reshape": {"src_shape": [$d, $kh], "dst_shape": [$d, $k, $h]}}
    ]
  },
  {
    "source_pattern": ["model.layers.{i}.self_attn.v_proj.weight"],
    "target_pattern": ["layers.{i}.self_attn.v_proj.weight"],
    "ops": [
      {"transpose": {"axes": [1, 0]}},
      {"reshape": {"src_shape": [$d, $kh], "dst_shape": [$d, $k, $h]}}
    ]
  },
  {
    "source_pattern": ["model.layers.{i}.self_attn.o_proj.weight"],
    "target_pattern": ["layers.{i}.self_attn.o_proj.weight"],
    "ops": [
      {"transpose": {"axes": [1, 0]}},
      {"reshape": {"src_shape": [$nh, $d], "dst_shape": [$n, $h, $d]}}
    ]
  },
  {
    "source_pattern": ["model.layers.{i}.mlp.gate_proj.weight"],
    "target_pattern": ["layers.{i}.mlp.gate_proj.weight"],
    "ops": [{"transpose": {"axes": [1, 0]}}]
  },
  {
    "source_pattern": ["model.layers.{i}.mlp.up_proj.weight"],
    "target_pattern": ["layers.{i}.mlp.up_proj.weight"],
    "ops": [{"transpose": {"axes": [1, 0]}}]
  },
  {
    "source_pattern": ["model.layers.{i}.mlp.down_proj.weight"],
    "target_pattern": ["layers.{i}.mlp.down_proj.weight"],
    "ops": [{"transpose": {"axes": [1, 0]}}]
  }
]"""

_QWEN3_VLLM_JAX_FROM_HF_Q_PROJ_DNH_JSON = """[
  {
    "source_pattern": ["model.layers.{i}.self_attn.q_proj.weight"],
    "target_pattern": ["layers.{i}.self_attn.q_proj.weight"],
    "ops": [
      {"transpose": {"axes": [1, 0]}},
      {"reshape": {"src_shape": [$d, $nh], "dst_shape": [$d, $n, $h]}}
    ]
  }
]"""

_QWEN3_VLLM_JAX_FROM_HF_Q_PROJ_NDH_JSON = """[
  {
    "source_pattern": ["model.layers.{i}.self_attn.q_proj.weight"],
    "target_pattern": ["layers.{i}.self_attn.q_proj.weight"],
    "ops": [
      {"reshape": {"src_shape": [$nh, $d], "dst_shape": [$n, $h, $d]}},
      {"transpose": {"axes": [0, 2, 1]}}
    ]
  }
]"""

_QWEN3_VLLM_JAX_FROM_HF_LM_HEAD_JSON = """[
  {
    "source_pattern": ["lm_head.weight"],
    "target_pattern": ["lm_head.weight"],
    "ops": [{"transpose": {"axes": [1, 0]}}]
  }
]"""

_QWEN3_VLLM_JAX_FROM_HF_TIED_LM_HEAD_JSON = """[
  {
    "source_pattern": ["model.embed_tokens.weight"],
    "target_pattern": ["lm_head.weight"],
    "ops": [{"transpose": {"axes": [1, 0]}}]
  }
]"""

_WEIGHT_LEAF_SUFFIXES: Final[frozenset[str]] = frozenset(
    {"weight", "kernel", "w", "scale", "embedding"}
)


class Qwen3ConfigLike(Protocol):
  """Structural config contract for dense Qwen3 `HF -> vllm_jax` manifests."""

  num_layers: int
  embed_dim: int
  num_heads: int
  num_kv_heads: int
  head_dim: int
  use_tied_embedding: bool
  num_experts: int | None


VllmJaxManifestBuilder = Callable[
    [Any, Mapping[str, Sequence[int]] | None], dict[str, Any]
]


def _same_stem_weight_keys(
    stem: str, by_stem: Mapping[str, Sequence[str]]
) -> list[str]:
  return [
      cand
      for cand in by_stem.get(stem, ())
      if cand.rsplit(".", 1)[-1] in _WEIGHT_LEAF_SUFFIXES
  ]


def _resolve_vllm_jax_target_key(
    key: str,
    dst_shapes: Mapping[str, Sequence[int]],
    by_stem: Mapping[str, Sequence[str]],
) -> str:
  """Resolves a canonical `vllm_jax` target key against live `dst_shapes`."""
  if key in dst_shapes:
    return key
  stem = key.rsplit(".", 1)[0] if "." in key else ""
  matches = _same_stem_weight_keys(stem, by_stem)
  if len(matches) == 1:
    return matches[0]
  raise ValueError(
      f"vllm_jax target {key!r} does not match any live rollout parameter"
      f" (same-stem weight candidates: {matches!r})."
  )


def build_qwen3_vllm_jax_from_hf_manifest(
    cfg: Qwen3ConfigLike,
    dst_shapes: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
  """Builds the declarative PrimOp `HF -> vllm_jax` manifest for dense Qwen3.

  Target keys use canonical `param_key` names (with `tpu_inference`'s leading
  `model.` prefix stripped). When `dst_shapes` is provided, leaf suffixes (e.g.
  `.weight` vs `.embedding`/`.kernel`), `LAYOUT_Q_PROJ_AS_NDH`, and optional
  materialized tied `lm_head` fan-out are adapted to the live rollout state and
  verified for 1:1 coverage.

  Args:
    cfg: Dense Qwen3 model configuration.
    dst_shapes: Optional mapping of canonical rollout parameter keys to their
      live array shapes.

  Returns:
    Declarative `HF -> vllm_jax` manifest dict.

  Raises:
    ValueError: If `cfg` is a Qwen3 MoE model, or if `dst_shapes` does not
      match the manifest's target keys.
  """
  if cfg.num_experts is not None and cfg.num_experts > 0:
    raise ValueError(
        "build_vllm_jax_from_hf_manifest does not support Qwen3 MoE"
        f" (num_experts={cfg.num_experts})."
    )
  d, n, k, h = cfg.embed_dim, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
  by_stem: dict[str, list[str]] = {}
  if dst_shapes is not None:
    for key in dst_shapes:
      if "." in key:
        by_stem.setdefault(key.rsplit(".", 1)[0], []).append(key)

  use_ndh = False
  if dst_shapes is not None and cfg.num_layers > 0 and n != d:
    q0_stem = "layers.0.self_attn.q_proj"
    if f"{q0_stem}.weight" in dst_shapes:
      q0_key = f"{q0_stem}.weight"
    else:
      q0_candidates = _same_stem_weight_keys(q0_stem, by_stem)
      q0_key = q0_candidates[0] if len(q0_candidates) == 1 else None
    if q0_key is not None and tuple(dst_shapes[q0_key]) == (n, d, h):
      use_ndh = True

  has_materialized_lm_head = dst_shapes is not None and (
      "lm_head.weight" in dst_shapes
      or bool(_same_stem_weight_keys("lm_head", by_stem))
  )
  if not cfg.use_tied_embedding:
    lm_head_json = _QWEN3_VLLM_JAX_FROM_HF_LM_HEAD_JSON
    dropped_keys: list[str] = []
  elif has_materialized_lm_head:
    lm_head_json = _QWEN3_VLLM_JAX_FROM_HF_TIED_LM_HEAD_JSON
    dropped_keys = []
  else:
    lm_head_json = ""
    dropped_keys = ["lm_head.weight"]

  templates = hf_mapping.render_json_templates(
      _QWEN3_VLLM_JAX_FROM_HF_BASE_JSON,
      (
          _QWEN3_VLLM_JAX_FROM_HF_Q_PROJ_NDH_JSON
          if use_ndh
          else _QWEN3_VLLM_JAX_FROM_HF_Q_PROJ_DNH_JSON
      ),
      lm_head_json,
      d=d,
      n=n,
      k=k,
      h=h,
      nh=n * h,
      kh=k * h,
  )
  manifest = hf_mapping.generate_manifest(
      model_type="qwen3_vllm_jax",
      template_rules=templates,
      axes={"i": cfg.num_layers},
      dropped_keys=dropped_keys,
  )
  if dst_shapes is None:
    return manifest

  rules = [
      {
          **rule,
          "target_keys": [
              _resolve_vllm_jax_target_key(t, dst_shapes, by_stem)
              for t in rule["target_keys"]
          ],
      }
      for rule in manifest["rules"]
  ]
  covered: set[str] = set()
  for rule in rules:
    covered.update(rule["target_keys"])
  uncovered = sorted(set(dst_shapes) - covered)
  if uncovered:
    raise ValueError(
        "vllm_jax rollout parameter(s) have no HF source in Qwen3 manifest:"
        f" {uncovered[:5]!r}"
    )
  return {**manifest, "rules": rules}


_VLLM_JAX_MANIFEST_BUILDERS: Final[Mapping[str, VllmJaxManifestBuilder]] = {
    "qwen3": build_qwen3_vllm_jax_from_hf_manifest,
}


def resolve_vllm_jax_from_hf_manifest_builder(
    model_family: str,
) -> VllmJaxManifestBuilder:
  """Returns the `HF -> vllm_jax` manifest builder for `model_family`."""
  builder = _VLLM_JAX_MANIFEST_BUILDERS.get(model_family)
  if builder is None:
    raise ValueError(
        "vllm_jax HF manifest is not supported for model family"
        f" {model_family!r} (supported:"
        f" {sorted(_VLLM_JAX_MANIFEST_BUILDERS)!r})."
    )
  return builder


def build_vllm_jax_from_hf_manifest(
    model_family: str,
    model_cfg: Any,
    dst_shapes: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
  """Builds the declarative `HF -> vllm_jax` manifest for `model_family`."""
  return resolve_vllm_jax_from_hf_manifest_builder(model_family)(
      model_cfg, dst_shapes
  )
