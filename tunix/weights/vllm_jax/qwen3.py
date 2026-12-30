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

"""Declarative `HF -> vLLM-JAX` weight manifest builder for dense Qwen3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import types
from typing import Any, Final, Protocol, runtime_checkable


@runtime_checkable
class Qwen3HfConfig(Protocol):
  """Minimal Hugging Face Qwen3 config contract."""

  @property
  def vocab_size(self) -> int:
    ...

  @property
  def hidden_size(self) -> int:
    ...

  @property
  def intermediate_size(self) -> int:
    ...

  @property
  def num_hidden_layers(self) -> int:
    ...

  @property
  def num_attention_heads(self) -> int:
    ...

  @property
  def num_key_value_heads(self) -> int | None:
    ...

  @property
  def head_dim(self) -> int | None:
    ...

  @property
  def tie_word_embeddings(self) -> bool:
    ...

  @property
  def attention_bias(self) -> bool:
    ...


@runtime_checkable
class Qwen3TunixConfig(Protocol):
  """Minimal Tunix dense Qwen3 `ModelConfig` contract."""

  @property
  def vocab_size(self) -> int:
    ...

  @property
  def embed_dim(self) -> int:
    ...

  @property
  def hidden_dim(self) -> int:
    ...

  @property
  def num_layers(self) -> int:
    ...

  @property
  def num_heads(self) -> int:
    ...

  @property
  def num_kv_heads(self) -> int:
    ...

  @property
  def head_dim(self) -> int:
    ...

  @property
  def use_tied_embedding(self) -> bool:
    ...

  @property
  def num_experts(self) -> int | None:
    ...


@runtime_checkable
class _HasNumExperts(Protocol):
  """Structural probe for MoE configs exposing `num_experts`."""

  @property
  def num_experts(self) -> int | None:
    ...


_QWEN3_FROM_HF_BASE_JSON: Final[str] = """[
  {
    "id": "embed_tokens",
    "source_pattern": ["model.embed_tokens.weight"],
    "target_pattern": ["model.embed_tokens.weight"],
    "ops": [
      {"pad": {"axis": 0, "sizes": [0, $vocab_padding_size]}}
    ]
  },
  {
    "id": "norm",
    "source_pattern": ["model.norm.weight"],
    "target_pattern": ["model.norm.weight"],
    "ops": []
  },
  {
    "id": "input_layernorm",
    "source_pattern": ["model.layers.{i}.input_layernorm.weight"],
    "target_pattern": ["model.layers.{i}.input_layernorm.weight"],
    "ops": []
  },
  {
    "id": "post_attention_layernorm",
    "source_pattern": ["model.layers.{i}.post_attention_layernorm.weight"],
    "target_pattern": ["model.layers.{i}.post_attention_layernorm.weight"],
    "ops": []
  },
  {
    "id": "q_norm",
    "source_pattern": ["model.layers.{i}.self_attn.q_norm.weight"],
    "target_pattern": ["model.layers.{i}.self_attn.q_norm.weight"],
    "ops": [
      {"pad": {"axis": 0, "sizes": [0, $head_dim_padding_size]}}
    ]
  },
  {
    "id": "k_norm",
    "source_pattern": ["model.layers.{i}.self_attn.k_norm.weight"],
    "target_pattern": ["model.layers.{i}.self_attn.k_norm.weight"],
    "ops": [
      {"pad": {"axis": 0, "sizes": [0, $head_dim_padding_size]}}
    ]
  },
  {
    "id": "k_proj",
    "source_pattern": ["model.layers.{i}.self_attn.k_proj.weight"],
    "target_pattern": ["model.layers.{i}.self_attn.k_proj.weight"],
    "ops": [
      {"reshape": {"src_shape": [$kv_proj_dim, $hidden_size], "dst_shape": [$num_kv_heads, $head_dim, $hidden_size]}},
      {"pad": {"axis": 1, "sizes": [0, $head_dim_padding_size]}},
      {"transpose": {"axes": [2, 0, 1]}},
      {"repeat": {"axis": 1, "times": $kv_head_repeat_factor}}
    ]
  },
  {
    "id": "v_proj",
    "source_pattern": ["model.layers.{i}.self_attn.v_proj.weight"],
    "target_pattern": ["model.layers.{i}.self_attn.v_proj.weight"],
    "ops": [
      {"reshape": {"src_shape": [$kv_proj_dim, $hidden_size], "dst_shape": [$num_kv_heads, $head_dim, $hidden_size]}},
      {"pad": {"axis": 1, "sizes": [0, $head_dim_padding_size]}},
      {"transpose": {"axes": [2, 0, 1]}},
      {"repeat": {"axis": 1, "times": $kv_head_repeat_factor}}
    ]
  },
  {
    "id": "o_proj",
    "source_pattern": ["model.layers.{i}.self_attn.o_proj.weight"],
    "target_pattern": ["model.layers.{i}.self_attn.o_proj.weight"],
    "ops": [
      {"reshape": {"src_shape": [$hidden_size, $q_proj_dim], "dst_shape": [$hidden_size, $num_heads, $head_dim]}},
      {"pad": {"axis": 2, "sizes": [0, $head_dim_padding_size]}},
      {"transpose": {"axes": [1, 2, 0]}},
      {"repeat": {"axis": 0, "times": $q_head_repeat_factor}},
      {"scale": {"factor": $inv_q_head_repeat_factor}}
    ]
  },
  {
    "id": "gate_proj",
    "source_pattern": ["model.layers.{i}.mlp.gate_proj.weight"],
    "target_pattern": ["model.layers.{i}.mlp.gate_proj.weight"],
    "ops": [{"transpose": {"axes": [1, 0]}}]
  },
  {
    "id": "up_proj",
    "source_pattern": ["model.layers.{i}.mlp.up_proj.weight"],
    "target_pattern": ["model.layers.{i}.mlp.up_proj.weight"],
    "ops": [{"transpose": {"axes": [1, 0]}}]
  },
  {
    "id": "down_proj",
    "source_pattern": ["model.layers.{i}.mlp.down_proj.weight"],
    "target_pattern": ["model.layers.{i}.mlp.down_proj.weight"],
    "ops": [{"transpose": {"axes": [1, 0]}}]
  }
]"""

_QWEN3_FROM_HF_Q_PROJ_DNH_JSON: Final[str] = """[
  {
    "id": "q_proj",
    "source_pattern": ["model.layers.{i}.self_attn.q_proj.weight"],
    "target_pattern": ["model.layers.{i}.self_attn.q_proj.weight"],
    "ops": [
      {"reshape": {"src_shape": [$q_proj_dim, $hidden_size], "dst_shape": [$num_heads, $head_dim, $hidden_size]}},
      {"pad": {"axis": 1, "sizes": [0, $head_dim_padding_size]}},
      {"transpose": {"axes": [2, 0, 1]}},
      {"repeat": {"axis": 1, "times": $q_head_repeat_factor}}
    ]
  }
]"""

_QWEN3_FROM_HF_Q_PROJ_NDH_JSON: Final[str] = """[
  {
    "id": "q_proj",
    "source_pattern": ["model.layers.{i}.self_attn.q_proj.weight"],
    "target_pattern": ["model.layers.{i}.self_attn.q_proj.weight"],
    "ops": [
      {"reshape": {"src_shape": [$q_proj_dim, $hidden_size], "dst_shape": [$num_heads, $head_dim, $hidden_size]}},
      {"pad": {"axis": 1, "sizes": [0, $head_dim_padding_size]}},
      {"transpose": {"axes": [0, 2, 1]}},
      {"repeat": {"axis": 0, "times": $q_head_repeat_factor}}
    ]
  }
]"""

_QWEN3_FROM_HF_LM_HEAD_JSON: Final[str] = """[
  {
    "id": "lm_head",
    "source_pattern": ["lm_head.weight"],
    "target_pattern": ["lm_head.weight"],
    "ops": [
      {"pad": {"axis": 0, "sizes": [0, $vocab_padding_size]}},
      {"transpose": {"axes": [1, 0]}}
    ]
  }
]"""

_QWEN3_FROM_HF_MATERIALIZE_TIED_LM_HEAD_JSON: Final[str] = """[
  {
    "id": "lm_head",
    "source_pattern": ["model.embed_tokens.weight"],
    "target_pattern": ["lm_head.weight"],
    "ops": [
      {"pad": {"axis": 0, "sizes": [0, $vocab_padding_size]}},
      {"transpose": {"axes": [1, 0]}}
    ]
  }
]"""

_QWEN3_SHARDING_RULES: Mapping[str, tuple[str | None, ...]] = (
    types.MappingProxyType({
        "embed_tokens": ("model", None),
        "norm": (None,),
        "input_layernorm": (None,),
        "post_attention_layernorm": (None,),
        "q_norm": (None,),
        "k_norm": (None,),
        "q_proj": (None, "model", None),
        "k_proj": (None, "model", None),
        "v_proj": (None, "model", None),
        "o_proj": ("model", None, None),
        "gate_proj": (None, "model"),
        "up_proj": (None, "model"),
        "down_proj": ("model", None),
        "lm_head": (None, None),
    })
)


def _validate_positive_int(name: str, value: int) -> int:
  """Validates that `value` is a strictly positive int (not bool)."""
  if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise ValueError(f"{name} must be a positive int, got {value!r}")
  return value


def _validate_dense_num_experts(num_experts: int | None) -> None:
  """Validates that `num_experts` represents a dense Qwen3 model (`None`/`0`)."""
  if num_experts is None:
    return
  if (
      isinstance(num_experts, bool)
      or not isinstance(num_experts, int)
      or num_experts != 0
  ):
    raise ValueError(
        "vLLM-JAX HF manifest does not support Qwen3 MoE; num_experts must be"
        f" None or 0, got {num_experts!r}."
    )


@dataclasses.dataclass(frozen=True)
class Qwen3ManifestConfig:
  """Canonical dense Qwen3 config for `HF -> vLLM-JAX` manifests."""

  vocab_size: int
  hidden_size: int
  intermediate_size: int
  num_layers: int
  num_heads: int
  num_kv_heads: int
  head_dim: int
  tie_word_embeddings: bool

  def __post_init__(self) -> None:
    _validate_positive_int("vocab_size", self.vocab_size)
    _validate_positive_int("hidden_size", self.hidden_size)
    _validate_positive_int("intermediate_size", self.intermediate_size)
    _validate_positive_int("num_layers", self.num_layers)
    _validate_positive_int("num_heads", self.num_heads)
    _validate_positive_int("num_kv_heads", self.num_kv_heads)
    _validate_positive_int("head_dim", self.head_dim)
    if self.num_heads % self.num_kv_heads != 0:
      raise ValueError(
          f"num_heads ({self.num_heads}) must be divisible by num_kv_heads"
          f" ({self.num_kv_heads})."
      )

  @classmethod
  def from_hf_config(
      cls,
      hf_config: Qwen3HfConfig,
      *,
      vocab_size: int | None = None,
  ) -> Qwen3ManifestConfig:
    """Normalizes a Hugging Face Qwen3 config into `Qwen3ManifestConfig`."""
    num_experts = (
        hf_config.num_experts if isinstance(hf_config, _HasNumExperts) else None
    )
    _validate_dense_num_experts(num_experts)
    if hf_config.attention_bias:
      raise ValueError(
          "tpu_inference Qwen3Attention does not support attention_bias=True."
      )
    hidden_size = hf_config.hidden_size
    num_heads = hf_config.num_attention_heads
    num_kv_heads = (
        num_heads
        if hf_config.num_key_value_heads is None
        else hf_config.num_key_value_heads
    )
    if hf_config.head_dim is None:
      _validate_positive_int("hidden_size", hidden_size)
      _validate_positive_int("num_attention_heads", num_heads)
      if hidden_size % num_heads != 0:
        raise ValueError(
            f"hidden_size ({hidden_size}) must be divisible by"
            f" num_attention_heads ({num_heads}) when head_dim is None."
        )
      head_dim = hidden_size // num_heads
    else:
      head_dim = hf_config.head_dim
    return cls(
        vocab_size=hf_config.vocab_size if vocab_size is None else vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hf_config.intermediate_size,
        num_layers=hf_config.num_hidden_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tie_word_embeddings=bool(hf_config.tie_word_embeddings),
    )

  @classmethod
  def from_tunix_config(
      cls, tunix_config: Qwen3TunixConfig
  ) -> Qwen3ManifestConfig:
    """Normalizes a Tunix Qwen3 `ModelConfig` into `Qwen3ManifestConfig`."""
    _validate_dense_num_experts(tunix_config.num_experts)
    return cls(
        vocab_size=tunix_config.vocab_size,
        hidden_size=tunix_config.embed_dim,
        intermediate_size=tunix_config.hidden_dim,
        num_layers=tunix_config.num_layers,
        num_heads=tunix_config.num_heads,
        num_kv_heads=tunix_config.num_kv_heads,
        head_dim=tunix_config.head_dim,
        tie_word_embeddings=bool(tunix_config.use_tied_embedding),
    )


def _head_repeat_factor(num_heads: int, head_sharding_size: int) -> int:
  """Computes head replication factor matching `tpu_inference` sharding."""
  if num_heads >= head_sharding_size:
    if num_heads % head_sharding_size != 0:
      raise ValueError(
          f"Number of heads ({num_heads}) must be divisible by"
          f" head_sharding_size ({head_sharding_size})."
      )
    return 1
  if head_sharding_size % num_heads != 0:
    raise ValueError(
        f"head_sharding_size ({head_sharding_size}) must be divisible by number"
        f" of heads ({num_heads})."
    )
  return head_sharding_size // num_heads


def _strip_identity_ops(
    ops: Sequence[Mapping[str, Mapping[str, Any]]],
) -> list[dict[str, dict[str, Any]]]:
  """Drops no-op `pad` (`[0, 0]`), `repeat` (`times == 1`), and `scale` (`1.0`)."""
  stripped_ops: list[dict[str, dict[str, Any]]] = []
  for op in ops:
    if "pad" in op and list(op["pad"]["sizes"]) == [0, 0]:
      continue
    if "repeat" in op and int(op["repeat"]["times"]) == 1:
      continue
    if "scale" in op and float(op["scale"]["factor"]) == 1.0:
      continue
    stripped_ops.append({str(key): dict(value) for key, value in op.items()})
  return stripped_ops


def build_manifest(
    config: Qwen3ManifestConfig,
    *,
    tp_size: int = 1,
    head_sharding_size: int | None = None,
    q_proj_as_ndh: bool = False,
    materialize_tied_lm_head: bool = False,
) -> dict[str, Any]:
  """Builds the canonical `HF -> vLLM-JAX` manifest (un-mangled `model.*`).

  Args:
    config: Canonical dense Qwen3 model config.
    tp_size: Tensor-parallel shard count used to pad `vocab_size` to a multiple
      of `tp_size` (and as the default for `head_sharding_size`).
    head_sharding_size: Shard count for attention-head replication; defaults to
      `tp_size`. `head_dim` stays 64 when `head_dim == 64`, otherwise pads up to
      a multiple of 128.
    q_proj_as_ndh: If True, emits `q_proj` in `(num_heads *
      q_head_repeat_factor, hidden_size, padded_head_dim)` layout with
      `("model", None, None)` sharding instead of `(hidden_size, num_heads *
      q_head_repeat_factor, padded_head_dim)` with `(None, "model", None)`
      sharding.
    materialize_tied_lm_head: If True (only valid when
      `config.tie_word_embeddings=True`), emits a fan-out rule mapping
      `model.embed_tokens.weight` to `lm_head.weight` with empty `dropped_keys`.
      Callers passing the resulting manifest to `hf_mapping.invert_manifest()`
      must filter out that fan-out rule first (duplicated source keys would
      invert to duplicate `target_keys`), and HF inputs must omit
      `lm_head.weight`.

  Returns:
    Declarative `weight_mapping` manifest dict for `model_type="qwen3"`.

  Raises:
    ValueError: If `tp_size` or `head_sharding_size` is not a positive int,
      head counts are incompatible with `head_sharding_size`, or
      `materialize_tied_lm_head=True` is passed with
      `config.tie_word_embeddings=False`.
  """
  # TODO(b/599846230): Move the stdlib manifest schema/rendering helpers out of
  # `tunix.models.hf_mapping` into `tunix.weights` and import at module top.
  from tunix.models import hf_mapping  # pylint: disable=g-import-not-at-top

  _validate_positive_int("tp_size", tp_size)
  effective_head_sharding_size = (
      tp_size if head_sharding_size is None else head_sharding_size
  )
  _validate_positive_int("head_sharding_size", effective_head_sharding_size)
  if materialize_tied_lm_head and not config.tie_word_embeddings:
    raise ValueError(
        "materialize_tied_lm_head=True requires tie_word_embeddings=True."
    )

  padded_vocab_size = ((config.vocab_size + tp_size - 1) // tp_size) * tp_size
  vocab_padding_size = padded_vocab_size - config.vocab_size
  padded_head_dim = (
      64 if config.head_dim == 64 else ((config.head_dim + 127) // 128) * 128
  )
  head_dim_padding_size = padded_head_dim - config.head_dim
  q_head_repeat_factor = _head_repeat_factor(
      config.num_heads, effective_head_sharding_size
  )
  kv_head_repeat_factor = _head_repeat_factor(
      config.num_kv_heads, effective_head_sharding_size
  )

  if not config.tie_word_embeddings:
    lm_head_json = _QWEN3_FROM_HF_LM_HEAD_JSON
    dropped_keys: list[str] = []
  elif materialize_tied_lm_head:
    lm_head_json = _QWEN3_FROM_HF_MATERIALIZE_TIED_LM_HEAD_JSON
    dropped_keys = []
  else:
    lm_head_json = ""
    dropped_keys = ["lm_head.weight"]

  q_proj_json = (
      _QWEN3_FROM_HF_Q_PROJ_NDH_JSON
      if q_proj_as_ndh
      else _QWEN3_FROM_HF_Q_PROJ_DNH_JSON
  )
  rendered_rules = hf_mapping.render_json_templates(
      _QWEN3_FROM_HF_BASE_JSON,
      q_proj_json,
      lm_head_json,
      hidden_size=config.hidden_size,
      num_heads=config.num_heads,
      num_kv_heads=config.num_kv_heads,
      head_dim=config.head_dim,
      q_proj_dim=config.num_heads * config.head_dim,
      kv_proj_dim=config.num_kv_heads * config.head_dim,
      vocab_padding_size=vocab_padding_size,
      head_dim_padding_size=head_dim_padding_size,
      q_head_repeat_factor=q_head_repeat_factor,
      kv_head_repeat_factor=kv_head_repeat_factor,
      inv_q_head_repeat_factor=str(1.0 / q_head_repeat_factor),
  )
  template_rules = [
      {**rule, "ops": _strip_identity_ops(rule["ops"])}
      for rule in rendered_rules
  ]
  sharding_rules = (
      {**_QWEN3_SHARDING_RULES, "q_proj": ("model", None, None)}
      if q_proj_as_ndh
      else _QWEN3_SHARDING_RULES
  )
  return hf_mapping.generate_manifest(
      model_type="qwen3",
      template_rules=template_rules,
      axes={"i": config.num_layers},
      sharding_rules=sharding_rules,
      dropped_keys=dropped_keys,
  )
