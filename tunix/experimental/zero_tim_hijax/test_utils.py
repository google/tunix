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
"""Shared helpers for the Zero-TIM tests (CPU in Pallas interpret mode, or TPU).

The canonical ops' bitwise guarantees are TPU/Mosaic properties.  On CPU the
tests check what interpret mode can prove: a row computed inside a larger
batch, or on another mesh, is bitwise the row computed alone, which holds on
any deterministic backend when both runs use the same tiles.
"""

from __future__ import annotations

from collections.abc import Callable
import os
from typing import Any
import unittest

import jax
from jax import lax
from jax.experimental import hijax
import jax.numpy as jnp
import numpy as np

# The canonical engine bundle runs XLA with excess precision disabled (root
# cause R3): without it XLA may keep bf16 intermediates in f32 across
# fused elementwise chains, differently per program.
EXCESS_PRECISION_FLAG = "--xla_allow_excess_precision=false"
_EXCESS_PRECISION_PREFIX = "--xla_allow_excess_precision="

_UINT_BY_ITEMSIZE = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}

# Why configure_cpu() could not apply its device count, if it could not.
_unapplied_reason: str | None = None


def configure_cpu(num_devices: int = 1) -> None:
  """Configures the CPU backend; call from ``setUpModule``.

  Under Bazel every test module is its own process and the settings always
  apply.  A shared test process (the OSS CI runs one pytest process per test
  directory) may already have initialized the backend in an earlier module;
  then the settings are best effort and tests that need more devices than
  exist are skipped by ``mesh``.  An explicit
  ``--xla_allow_excess_precision=...`` in ``XLA_FLAGS`` is left alone.

  Args:
    num_devices: The number of CPU devices the module's tests need.
  """
  global _unapplied_reason
  flags = os.environ.get("XLA_FLAGS", "")
  if _EXCESS_PRECISION_PREFIX not in flags:
    os.environ["XLA_FLAGS"] = f"{flags} {EXCESS_PRECISION_FLAG}".strip()
  if num_devices > 1:
    try:
      jax.config.update("jax_num_cpu_devices", num_devices)
    except RuntimeError as e:  # The backend is already initialized.
      _unapplied_reason = str(e)


def mesh(
    shape: tuple[int, ...],
    axis_names: tuple[str, ...],
    axis_type: jax.sharding.AxisType = jax.sharding.AxisType.Auto,
) -> jax.sharding.Mesh:
  """A mesh over the first ``prod(shape)`` devices."""
  count = int(np.prod(shape))
  devices = jax.devices()
  if len(devices) < count:
    message = f"need {count} devices, have {len(devices)}"
    if _unapplied_reason is not None:
      raise unittest.SkipTest(f"{message} ({_unapplied_reason})")
    raise RuntimeError(message)
  return jax.sharding.Mesh(
      np.asarray(devices[:count]).reshape(shape),
      axis_names,
      axis_types=(axis_type,) * len(axis_names),
  )


def random_bf16(
    rng: np.random.Generator, shape, scale: float = 1.0
) -> jax.Array:
  return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)


def assert_bitwise_equal(actual, expected) -> None:
  """Asserts identical dtype, shape and bit patterns."""
  actual = np.asarray(actual)
  expected = np.asarray(expected)
  if actual.dtype != expected.dtype:
    raise AssertionError(f"dtype {actual.dtype} != {expected.dtype}")
  if actual.shape != expected.shape:
    raise AssertionError(f"shape {actual.shape} != {expected.shape}")
  uint = _UINT_BY_ITEMSIZE[actual.dtype.itemsize]
  np.testing.assert_array_equal(actual.view(uint), expected.view(uint))


def count_primitives(
    fn: Callable[..., object], *args: object
) -> dict[str, int]:
  """Counts the equations of ``fn``'s jaxpr, bodies included, by primitive.

  ``HiPrim`` applications count under their class name, and dots without
  batch dimensions also under ``raw_dot_general``.

  Args:
    fn: the function to trace.
    *args: its arguments.
  """
  counts: dict[str, int] = {}

  def visit(jaxpr: Any) -> None:
    for eqn in jaxpr.eqns:
      prim = eqn.params.get("_prim")
      name = (
          type(prim).__name__
          if isinstance(prim, hijax.HiPrim)
          else eqn.primitive.name
      )
      counts[name] = counts.get(name, 0) + 1
      if eqn.primitive is lax.dot_general_p:
        _, (lhs_b, rhs_b) = eqn.params["dimension_numbers"]
        if not lhs_b and not rhs_b:
          counts["raw_dot_general"] = counts.get("raw_dot_general", 0) + 1
      for val in eqn.params.values():
        for body in val if isinstance(val, tuple) else (val,):
          if hasattr(body, "eqns"):  # A jaxpr, e.g. a scan's body.
            visit(body)

  visit(jax.make_jaxpr(fn)(*args))
  return counts
