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

"""Shared import prelude for unit and integration tests that import vLLM."""

import importlib
import importlib.metadata
import sys
from typing import Any
from unittest import mock

_prepared = False


def prepare_vllm_import() -> None:
  """Installs optional dependency shims required before importing `vllm`.

  Safe to call from multiple test modules in the same process (idempotent).
  """
  global _prepared
  if _prepared:
    return

  try:
    importlib.import_module("transformers")
  except ImportError:
    pass

  try:
    importlib.import_module("openai_harmony")
  except ImportError:
    # openai_harmony is not installed in every environment these tests run in,
    # so stub it only when missing; where it is installed, a stub would shadow
    # the real package. vLLM uses openai_harmony.Message as a pydantic field
    # type (ChatCompletionMessageParam), so Message must be a type pydantic can
    # build a schema for rather than a MagicMock attribute.
    openai_harmony_stub = mock.MagicMock()
    openai_harmony_stub.Message = Any
    sys.modules["openai_harmony"] = openai_harmony_stub

  for name in (
      "xgrammar",
      "xgrammar.structural_tag",
      "xgrammar.openai_tool_call_schema",
  ):
    try:
      importlib.import_module(name)
    except ImportError:
      sys.modules[name] = mock.MagicMock()

  # Import before vllm so vLLM patches it directly instead of adding an import
  # hook, which breaks under TAP's import profiler.
  importlib.import_module("torch._inductor.pattern_matcher")

  orig_meta_version = importlib.metadata.version

  def _version_shim(distribution_name: str) -> str:
    if distribution_name == "transformers":
      return "5.0.0"
    return orig_meta_version(distribution_name)

  importlib.metadata.version = _version_shim
  _prepared = True
