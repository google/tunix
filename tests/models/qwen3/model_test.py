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

"""Focused Qwen3 forward tests."""

import os
import threading
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
from jax.interpreters import pxla
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np
from tunix.models.qwen3 import model as qwen3_model


class Qwen3RopeThetaTest(absltest.TestCase):

  def test_attention_uses_configured_rope_theta(self):
    def attention_output(rope_theta):
      config = qwen3_model.ModelConfig(
          num_layers=1,
          vocab_size=32,
          embed_dim=16,
          hidden_dim=32,
          num_heads=2,
          head_dim=8,
          num_kv_heads=1,
          rope_theta=rope_theta,
          norm_eps=1e-6,
      )
      attention = qwen3_model.Attention(config, rngs=nnx.Rngs(42))
      x = jax.random.normal(jax.random.key(7), (1, 4, 16))
      positions = jnp.array([[0, 1024, 2048, 3072]], dtype=jnp.int32)
      mask = jnp.tril(jnp.ones((1, 4, 4), dtype=jnp.bool_))
      _, output = attention.block(x, positions, None, mask)
      return np.asarray(output)

    output_1m = attention_output(1_000_000)
    output_5m = attention_output(5_000_000)
    self.assertGreater(np.max(np.abs(output_1m - output_5m)), 1e-4)


class Qwen3SetMeshResolutionTest(absltest.TestCase):

  def test_shard_and_moe_resolve_mesh_from_jax_set_mesh(self):
    mesh = shd.Mesh(np.array(jax.devices()[:2]), ("tp",))
    config = qwen3_model.ModelConfig(
        num_layers=1,
        vocab_size=32,
        embed_dim=16,
        hidden_dim=32,
        num_heads=2,
        head_dim=8,
        num_kv_heads=1,
        rope_theta=1_000_000,
        norm_eps=1e-6,
        num_experts=2,
        num_experts_per_tok=1,
    )
    moe = qwen3_model.MoELayer(config, rngs=nnx.Rngs(0))
    x = jnp.ones((1, 2, 16), dtype=jnp.float32)
    fake_tpu_device = mock.Mock(platform="tpu")

    seen_physical_empty = None
    eager_sharding = None
    jit_sharding = None
    seen_shard_map_mesh = None
    worker_exc: BaseException | None = None

    def _fake_shard_map(fn, *, mesh, **kwargs):
      nonlocal seen_shard_map_mesh
      del fn, kwargs
      seen_shard_map_mesh = mesh
      return lambda inputs, *_args: inputs

    def _run():
      nonlocal seen_physical_empty, eager_sharding, jit_sharding, worker_exc
      try:
        with jax.set_mesh(mesh):
          seen_physical_empty = pxla.thread_resources.env.physical_mesh.empty
          with (
              mock.patch.object(
                  jax, "devices", autospec=True, return_value=[fake_tpu_device]
              ),
              mock.patch.object(
                  qwen3_model,
                  "shard_map",
                  autospec=True,
                  side_effect=_fake_shard_map,
              ),
          ):
            # Exercise the real `jax.lax.with_sharding_constraint` both eagerly
            # (requires concrete `Mesh`, not `AbstractMesh`) and under `jit`.
            eager_out = qwen3_model.shard(x, (None, None, "tp"))
            eager_sharding = eager_out.sharding
            jit_out = jax.jit(
                lambda arr: qwen3_model.shard(arr, (None, None, "tp"))
            )(x)
            jit_sharding = jit_out.sharding
            jax.jit(lambda arr: moe(arr, use_megablox=True))(x)
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        worker_exc = exc

    worker = threading.Thread(target=_run)
    worker.start()
    worker.join(timeout=30)
    self.assertFalse(worker.is_alive())
    if worker_exc is not None:
      raise worker_exc

    # `jax.set_mesh` does not populate `physical_mesh`; both `shard` (eager and
    # jitted) and `MoELayer` must still resolve the active mesh.
    self.assertTrue(seen_physical_empty)
    expected_eager_sharding = shd.NamedSharding(
        mesh, shd.PartitionSpec(None, None, "tp")
    )
    expected_jit_spec = (
        shd.PartitionSpec(None, None, "tp")
        if mesh.shape["tp"] > 1
        else shd.PartitionSpec()
    )
    self.assertEqual(eager_sharding, expected_eager_sharding)
    self.assertEqual(jit_sharding, shd.NamedSharding(mesh, expected_jit_spec))
    self.assertEqual(seen_shard_map_mesh, mesh.abstract_mesh)


if __name__ == "__main__":
  if "--xla_force_host_platform_device_count" not in os.environ.get(
      "XLA_FLAGS", ""
  ):
    jax.config.update("jax_num_cpu_devices", 2)
  absltest.main()
