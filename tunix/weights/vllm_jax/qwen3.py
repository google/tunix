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

"""Canonical config contracts for dense Qwen3 `HF -> vLLM-JAX` manifests."""

from __future__ import annotations

import dataclasses
from typing import Protocol, runtime_checkable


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


def _validate_positive_int(name: str, value: int) -> None:
  if value <= 0:
    raise ValueError(f"{name} must be positive, got {value!r}")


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
  attention_bias: bool = False
  num_experts: int | None = None

  def __post_init__(self) -> None:
    if self.num_experts is not None and self.num_experts > 0:
      raise ValueError(
          "vLLM-JAX HF manifest does not support Qwen3 MoE"
          f" (num_experts={self.num_experts})."
      )
    if self.attention_bias:
      raise ValueError(
          "tpu_inference Qwen3Attention does not support attention_bias=True."
      )
    _validate_positive_int("vocab_size", self.vocab_size)
    _validate_positive_int("hidden_size", self.hidden_size)
    _validate_positive_int("intermediate_size", self.intermediate_size)
    _validate_positive_int("num_layers", self.num_layers)
    _validate_positive_int("num_heads", self.num_heads)
    _validate_positive_int("num_kv_heads", self.num_kv_heads)
    _validate_positive_int("head_dim", self.head_dim)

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
    d_model = hf_config.hidden_size
    num_heads = hf_config.num_attention_heads
    num_kv_heads = (
        num_heads
        if hf_config.num_key_value_heads is None
        else hf_config.num_key_value_heads
    )
    if hf_config.head_dim is None:
      _validate_positive_int("hidden_size", d_model)
      _validate_positive_int("num_attention_heads", num_heads)
      if d_model % num_heads != 0:
        raise ValueError(
            f"hidden_size ({d_model}) must be divisible by num_attention_heads"
            f" ({num_heads}) when head_dim is None."
        )
      head_dim = d_model // num_heads
    else:
      head_dim = hf_config.head_dim
    return cls(
        vocab_size=hf_config.vocab_size if vocab_size is None else vocab_size,
        hidden_size=d_model,
        intermediate_size=hf_config.intermediate_size,
        num_layers=hf_config.num_hidden_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tie_word_embeddings=hf_config.tie_word_embeddings,
        attention_bias=hf_config.attention_bias,
        num_experts=num_experts,
    )

  @classmethod
  def from_tunix_config(
      cls, tunix_config: Qwen3TunixConfig
  ) -> Qwen3ManifestConfig:
    """Normalizes a Tunix Qwen3 `ModelConfig` into `Qwen3ManifestConfig`."""
    return cls(
        vocab_size=tunix_config.vocab_size,
        hidden_size=tunix_config.embed_dim,
        intermediate_size=tunix_config.hidden_dim,
        num_layers=tunix_config.num_layers,
        num_heads=tunix_config.num_heads,
        num_kv_heads=tunix_config.num_kv_heads,
        head_dim=tunix_config.head_dim,
        tie_word_embeddings=tunix_config.use_tied_embedding,
        attention_bias=False,
        num_experts=tunix_config.num_experts,
    )
