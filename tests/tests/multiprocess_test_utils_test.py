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

"""Tests for `tunix.tests.multiprocess_test_utils`."""

import os
import pickle
import socket
import time
from typing import Any
from unittest import mock

from absl.testing import absltest
import jax
from jax.experimental import multihost_utils
import numpy as np
from tunix.tests import multiprocess_test_utils

import multiprocessing


def _describe(process_id: int, scale: int) -> dict[str, Any]:
  """The JAX setup of this process, and an all-gather over all processes."""
  gathered = multihost_utils.process_allgather(np.int32(scale * process_id))
  return {
      "process_index": jax.process_index(),
      "process_count": jax.process_count(),
      "platforms": sorted({d.platform for d in jax.devices()}),
      "local_devices": jax.local_device_count(),
      "devices": jax.device_count(),
      "gathered": np.asarray(gathered).tolist(),
  }


def _fail_on_process_1(process_id: int) -> None:
  """Process 1 fails; process 0 then waits for it in a collective."""
  if process_id == 1:
    os.write(1, b"native output of process 1\n")
    print("process 1 is about to fail")
    raise ValueError("process 1 failed on purpose")
  multihost_utils.sync_global_devices("process 1 never gets here")


def _sleep(process_id: int) -> None:
  del process_id
  time.sleep(600)


@absltest.skipIf(
    not multiprocess_test_utils.forkserver_available(),
    "run_jax_processes requires the forkserver start method",
)
class RunJaxProcessesTest(absltest.TestCase):

  def test_runs_the_target_on_every_process(self):
    results = multiprocess_test_utils.run_jax_processes(
        _describe, num_processes=2, num_cpu_devices=3, kwargs={"scale": 5}
    )
    self.assertEqual(
        results,
        [
            {
                "process_index": process_id,
                "process_count": 2,
                "platforms": ["cpu"],
                "local_devices": 3,
                "devices": 6,
                "gathered": [0, 5],
            }
            for process_id in range(2)
        ],
    )

  def test_a_failed_process_stops_the_job(self):
    with self.assertRaises(AssertionError) as cm:
      multiprocess_test_utils.run_jax_processes(
          _fail_on_process_1, timeout_s=120
      )
    message = str(cm.exception)
    # Process 0 was stopped as soon as process 1 failed, not at the timeout.
    self.assertIn("2-process JAX job failed", message)
    self.assertIn("--- process 0 (exit code", message)
    self.assertIn("--- process 1 (exit code 1) ---", message)
    self.assertIn("native output of process 1", message)
    self.assertIn("process 1 is about to fail", message)
    self.assertIn("ValueError: process 1 failed on purpose", message)

  def test_processes_are_killed_when_the_job_times_out(self):
    start = time.monotonic()
    with self.assertRaisesRegex(
        AssertionError, "2-process JAX job timed out after 3s"
    ):
      multiprocess_test_utils.run_jax_processes(_sleep, timeout_s=3)
    self.assertLess(time.monotonic() - start, 60)

  def test_retries_on_a_new_port_when_the_coordinator_port_is_taken(self):
    # The port `_free_port` returns can be taken before the coordinator binds
    # it, e.g. by another test under pytest-xdist.
    with socket.socket() as holder:
      holder.bind(("127.0.0.1", 0))
      holder.listen()
      free_port = multiprocess_test_utils._free_port
      ports = [holder.getsockname()[1]]
      with mock.patch.object(
          multiprocess_test_utils,
          "_free_port",
          side_effect=lambda: ports.pop() if ports else free_port(),
      ) as get_port:
        results = multiprocess_test_utils.run_jax_processes(
            _describe, kwargs={"scale": 1}
        )
    self.assertEqual(get_port.call_count, 2)
    self.assertEqual([r["gathered"] for r in results], [[0, 1], [0, 1]])

  def test_target_must_be_picklable_by_reference(self):
    with self.assertRaises((pickle.PicklingError, AttributeError)):
      multiprocess_test_utils.run_jax_processes(lambda process_id: None)


class ForkserverAvailableTest(absltest.TestCase):

  def test_asks_for_the_forkserver_context_only(self):
    with mock.patch.object(
        multiprocess_test_utils,
        "_forkserver_context",
        side_effect=ValueError("cannot find context for 'forkserver'"),
    ) as get_context:
      self.assertFalse(multiprocess_test_utils.forkserver_available())
    get_context.assert_called_once_with()


if __name__ == "__main__":
  absltest.main()
