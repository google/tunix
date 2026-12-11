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
"""The device mesh a kernel call runs under."""

from __future__ import annotations

import jax
from jax.interpreters import pxla


def active_mesh() -> jax.sharding.Mesh | jax.sharding.AbstractMesh | None:
  """The active mesh (`get_mesh`, `get_abstract_mesh`, or `physical_mesh`).

  Returns `None` when no multi-device mesh is active.
  """
  try:
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = (
        jax.sharding.get_mesh()
    )
  except ValueError:
    mesh = None
  if mesh is None or mesh.empty:
    mesh = jax.sharding.get_abstract_mesh()
  if mesh is None or mesh.empty:
    # Fallback for callers still using the deprecated `with mesh:` context.
    mesh = pxla.thread_resources.env.physical_mesh
  if mesh is None or mesh.empty or mesh.size == 1:
    return None
  return mesh
