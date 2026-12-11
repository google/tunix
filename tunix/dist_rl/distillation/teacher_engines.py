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

"""Registry of built-in HTTP teacher codecs for OPD."""

from __future__ import annotations

from collections.abc import Mapping
import types
from typing import Final

from tunix.dist_rl.distillation import teacher
from tunix.dist_rl.distillation import vllm_teacher

_BUILTIN_CODECS: Final[tuple[teacher.TeacherCodec, ...]] = (
    vllm_teacher.VLLM_CODEC,
)

_CODECS_BY_ENGINE: Final[Mapping[str, teacher.TeacherCodec]] = (
    types.MappingProxyType({codec.name: codec for codec in _BUILTIN_CODECS})
)

SUPPORTED_TEACHER_ENGINES: Final[tuple[str, ...]] = tuple(_CODECS_BY_ENGINE)


def get_codec(engine: str) -> teacher.TeacherCodec:
  """Returns the wire codec for a configured `opd_config.teacher_engine`."""
  try:
    return _CODECS_BY_ENGINE[engine]
  except KeyError:
    raise ValueError(
        f"Unsupported teacher engine {engine!r}; expected one of"
        f" {SUPPORTED_TEACHER_ENGINES}."
    ) from None
