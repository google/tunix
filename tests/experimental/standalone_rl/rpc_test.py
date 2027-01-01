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

import asyncio
import os
import pickle

from absl.testing import absltest
import numpy as np

from tunix.experimental.standalone_rl import rpc


class _MaliciousPayload:

  def __reduce__(self):
    return (os.system, ("echo pwned",))


class RpcTest(absltest.TestCase):

  def test_multiplexed_calls_and_numpy_payloads(self):
    async def _run():
      async def _slow_add(x: int, delay_s: float) -> int:
        await asyncio.sleep(delay_s)
        return x + 1

      def _echo_array(arr: np.ndarray) -> np.ndarray:
        return arr * 2

      server = rpc.RpcServer(
          {"slow_add": _slow_add, "echo_array": _echo_array},
          host="127.0.0.1",
          port=0,
          auth_token="shared-secret",
      )
      await server.start()
      client = rpc.RpcClient(
          f"127.0.0.1:{server.port}", auth_token="shared-secret"
      )
      try:
        await client.connect(timeout_s=5.0)
        res_slow, res_fast, res_arr = await asyncio.gather(
            client.call("slow_add", 10, 0.05),
            client.call("slow_add", 20, 0.0),
            client.call("echo_array", np.arange(8, dtype=np.int32)),
        )
        self.assertEqual(11, res_slow)
        self.assertEqual(21, res_fast)
        np.testing.assert_array_equal(
            res_arr, np.arange(8, dtype=np.int32) * 2
        )
      finally:
        await client.close()
        await server.close()

    asyncio.run(_run())

  def test_remote_error_propagates(self):
    async def _run():
      async def _boom() -> None:
        raise ValueError("bad input")

      server = rpc.RpcServer({"boom": _boom}, host="127.0.0.1", port=0)
      await server.start()
      client = rpc.RpcClient(f"127.0.0.1:{server.port}")
      try:
        await client.connect(timeout_s=5.0)
        with self.assertRaisesRegex(
            rpc.RpcRemoteError, "ValueError.*bad input"
        ):
          await client.call("boom")
      finally:
        await client.close()
        await server.close()

    asyncio.run(_run())

  def test_hmac_mismatch_closes_connection(self):
    async def _run():
      server = rpc.RpcServer(
          {"ping": lambda: "pong"},
          host="127.0.0.1",
          port=0,
          auth_token="correct-secret",
      )
      await server.start()
      bad_client = rpc.RpcClient(
          f"127.0.0.1:{server.port}", auth_token="wrong-secret"
      )
      try:
        await bad_client.connect(timeout_s=5.0)
        with self.assertRaises(ConnectionError):
          await bad_client.call("ping", timeout_s=5.0)
      finally:
        await bad_client.close()
        await server.close()

    asyncio.run(_run())

  def test_restricted_unpickler_rejects_arbitrary_callable(self):
    raw = pickle.dumps(_MaliciousPayload(), protocol=pickle.HIGHEST_PROTOCOL)
    with self.assertRaisesRegex(pickle.UnpicklingError, "Disallowed class"):
      rpc._restricted_loads(raw)  # pylint: disable=protected-access

  def test_client_reconnects_after_server_restart(self):
    async def _run():
      server1 = rpc.RpcServer(
          {"ping": lambda: "v1"}, host="127.0.0.1", port=0
      )
      await server1.start()
      port = server1.port
      client = rpc.RpcClient(f"127.0.0.1:{port}", default_timeout_s=5.0)
      server2: rpc.RpcServer | None = None
      try:
        await client.connect(timeout_s=5.0)
        self.assertEqual("v1", await client.call("ping"))
        await server1.close()
        # Allow reader loop to observe EOF and tear down stale writer.
        await asyncio.sleep(0.05)

        server2 = rpc.RpcServer(
            {"ping": lambda: "v2"}, host="127.0.0.1", port=port
        )
        await server2.start()
        self.assertEqual("v2", await client.call("ping"))
      finally:
        await client.close()
        if server2 is not None:
          await server2.close()

    asyncio.run(_run())


if __name__ == "__main__":
  absltest.main()
