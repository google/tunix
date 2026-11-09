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
"""Standalone CPU showcase of Zero-TIM jaxpr canonicalization.

Traces a small JAX function and prints the original jaxpr alongside the
canonicalized jaxpr produced by `intercept._build_canonical_jaxpr`.
"""

from absl import app
import jax
import jax.numpy as jnp
from tunix.experimental.zero_tim_hijax import intercept
from tunix.experimental.zero_tim_hijax.utils import common


def _sample_fn(x: jax.Array, w: jax.Array) -> jax.Array:
  return jnp.sum(x @ w, axis=-1)


def main(argv) -> None:
  del argv
  x = jax.ShapeDtypeStruct((4, 128), jnp.bfloat16)
  w = jax.ShapeDtypeStruct((128, 64), jnp.bfloat16)

  closed = jax.make_jaxpr(_sample_fn)(x, w)
  print("=== Original jaxpr ===")
  print(closed.jaxpr)

  env = {
      var: common.TrackedVal(val)
      for var, val in zip(closed.jaxpr.constvars, closed.consts)
  }
  canon = intercept._build_canonical_jaxpr(closed.jaxpr, env)  # pylint: disable=protected-access
  print("\n=== Canonicalized jaxpr ===")
  print(canon.jaxpr)


if __name__ == "__main__":
  app.run(main)
