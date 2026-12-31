# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for Kubernetes distributed runtime contexts."""

import argparse
from collections.abc import Mapping
import os
import sys
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import portpicker
from tunix.deployment.runtime import context
from tunix.deployment.runtime.contexts import k8s_context


class K8sContextTest(parameterized.TestCase):

  def test_resolve_discovery_address(self):
    with mock.patch.dict(os.environ, {}, clear=True):
      resolved = k8s_context.resolve_discovery_address("door:12345")
      self.assertEqual(resolved, "door-proc-0-0.door:12345")

  def test_resolve_discovery_address_direct_ipv6_and_ipv4(self):
    with mock.patch.dict(os.environ, {}, clear=True):
      self.assertEqual(
          k8s_context.resolve_discovery_address("[2001:db8::1]:12345"),
          "[2001:db8::1]:12345",
      )
      self.assertEqual(
          k8s_context.resolve_discovery_address("10.0.0.5:12345"),
          "10.0.0.5:12345",
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="ipv6",
          override="[2001:db8::1]:30000",
          expected="[2001:db8::1]:30000",
      ),
      dict(
          testcase_name="hostname",
          override="orch.internal:30000",
          expected="orch.internal:30000",
      ),
      dict(
          testcase_name="ipv4",
          override="10.1.2.3:30000",
          expected="10.1.2.3:30000",
      ),
  )
  def test_resolve_discovery_address_env_override(
      self, override: str, expected: str
  ):
    with mock.patch.dict(
        os.environ, {k8s_context.DISCOVERY_ADDR_ENV: override}, clear=True
    ):
      self.assertEqual(
          k8s_context.resolve_discovery_address("ignored:12345"),
          expected,
      )

  @parameterized.named_parameters(
      dict(testcase_name="missing_port", address="door"),
      dict(testcase_name="empty_host", address=":8476"),
      dict(testcase_name="empty_bracketed_host", address="[]:8476"),
      dict(testcase_name="port_zero", address="door:0"),
      dict(testcase_name="port_overflow", address="door:70000"),
      dict(testcase_name="non_numeric_port", address="door:abc"),
      dict(
          testcase_name="non_ascii_port",
          address="door:\u0668\u0664\u0667\u0666",
      ),
      dict(testcase_name="stray_closing_bracket", address="10.0.0.1]:8476"),
      dict(testcase_name="stray_opening_bracket", address="door[0]:8476"),
      dict(testcase_name="whitespace_in_host", address="door :8476"),
      dict(testcase_name="slash_in_host", address="a/b:8476"),
      dict(testcase_name="control_char_in_host", address="door\x00:8476"),
      dict(testcase_name="bracketed_missing_port", address="[2001:db8::1]"),
      dict(testcase_name="bracketed_non_ip", address="[not-an-ip]:8476"),
      dict(testcase_name="bracketed_ipv4", address="[10.0.0.1]:8476"),
      dict(testcase_name="unbracketed_ipv6", address="2001:db8::1"),
      dict(
          testcase_name="unbracketed_ipv6_with_port",
          address="2001:db8::1:80",
      ),
      dict(testcase_name="unbracketed_loopback_ipv6", address="::1"),
  )
  def test_resolve_discovery_address_rejects_malformed(self, address: str):
    with mock.patch.dict(os.environ, {}, clear=True):
      with self.assertRaises(ValueError):
        k8s_context.resolve_discovery_address(address)

  @parameterized.named_parameters(
      dict(testcase_name="missing_port", override="bad-no-port"),
      dict(testcase_name="bracketed_non_ip", override="[not-an-ip]:8476"),
      dict(
          testcase_name="unbracketed_ipv6_with_port",
          override="2001:db8::1:80",
      ),
      dict(testcase_name="stray_closing_bracket", override="10.0.0.1]:8476"),
      dict(
          testcase_name="non_ascii_port",
          override="orch.internal:\u0668\u0664\u0667\u0666",
      ),
  )
  def test_resolve_discovery_address_rejects_malformed_override(
      self, override: str
  ):
    with mock.patch.dict(
        os.environ, {k8s_context.DISCOVERY_ADDR_ENV: override}, clear=True
    ):
      with self.assertRaises(ValueError):
        k8s_context.resolve_discovery_address("door:12345")

  def test_resolve_self_hostname_lws_leader_ipv6(self):
    with mock.patch.dict(
        os.environ, {"LWS_LEADER_ADDRESS": "2001:db8::2"}, clear=True
    ):
      self.assertEqual(k8s_context.resolve_self_hostname(), "[2001:db8::2]")
    with mock.patch.dict(
        os.environ, {"LWS_LEADER_ADDRESS": "[2001:db8::2]"}, clear=True
    ):
      self.assertEqual(k8s_context.resolve_self_hostname(), "[2001:db8::2]")

  def test_resolve_self_hostname_success(self):
    envs = {
        "JOBSET_NAME": "myjobset",
        "REPLICATED_JOB_NAME": "worker",
        "JOB_INDEX": "0",
        "POD_INDEX": "2",
    }
    with mock.patch.dict(os.environ, envs, clear=True):
      fqdn = k8s_context.resolve_self_hostname()
      self.assertEqual(fqdn, "myjobset-worker-0-2.myjobset")

  def test_resolve_self_hostname_lws_leader_address(self):
    envs = {
        "LWS_LEADER_ADDRESS": "10.0.0.1",
    }
    with mock.patch.dict(os.environ, envs, clear=True):
      fqdn = k8s_context.resolve_self_hostname()
      self.assertEqual(fqdn, "10.0.0.1")

  def test_resolve_self_hostname_missing_env(self):
    envs = {
        "JOBSET_NAME": "myjobset",
    }
    with mock.patch.dict(os.environ, envs, clear=True):
      with self.assertRaises(ValueError):
        k8s_context.resolve_self_hostname()

  def test_k8s_jax_context_pathways(self):
    envs = {
        "JAX_PLATFORMS": "proxy",
        "JAX_BACKEND_TARGET": "0.0.0.0:8000",
    }
    mock_pw = mock.MagicMock()
    with mock.patch.dict(os.environ, envs, clear=True):
      with mock.patch.dict(sys.modules, {"pathwaysutils": mock_pw}):
        k8s_context.K8sJaxContext().initialize()
        mock_pw.initialize.assert_called_once()

  def test_k8s_jax_context_ray(self):
    envs = {
        "TPU_MULTIHOST_BACKEND": "ray",
    }
    mock_jax = mock.MagicMock()
    mock_pw = mock.MagicMock()
    with mock.patch.dict(os.environ, envs, clear=True):
      with mock.patch.dict(
          sys.modules, {"jax": mock_jax, "pathwaysutils": mock_pw}
      ):
        k8s_context.K8sJaxContext().initialize()
        mock_jax.distributed.initialize.assert_not_called()
        mock_pw.initialize.assert_not_called()

  def test_k8s_jax_context_mcjax(self):
    envs = {}
    mock_jax = mock.MagicMock()
    with mock.patch.dict(os.environ, envs, clear=True):
      with mock.patch.dict(sys.modules, {"jax": mock_jax}):
        k8s_context.K8sJaxContext().initialize()
        mock_jax.distributed.initialize.assert_called_once_with()

  def test_k8s_jax_context_explicit_multihost_ipv6(self):
    envs = {
        k8s_context.JAX_COORDINATOR_ADDR_ENV: "[2001:db8::1]:8476",
        k8s_context.JAX_NUM_PROCESSES_ENV: "2",
        k8s_context.JAX_PROCESS_ID_ENV: "1",
    }
    mock_jax = mock.MagicMock()
    with mock.patch.dict(os.environ, envs, clear=True):
      with mock.patch.dict(sys.modules, {"jax": mock_jax}):
        k8s_context.K8sJaxContext().initialize()
        mock_jax.distributed.initialize.assert_called_once_with(
            coordinator_address="[2001:db8::1]:8476",
            num_processes=2,
            process_id=1,
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="num_processes_only",
          envs={k8s_context.JAX_NUM_PROCESSES_ENV: "1"},
      ),
      dict(
          testcase_name="with_process_id_zero",
          envs={
              k8s_context.JAX_NUM_PROCESSES_ENV: "1",
              k8s_context.JAX_PROCESS_ID_ENV: "0",
          },
      ),
      dict(
          testcase_name="with_valid_coordinator",
          envs={
              k8s_context.JAX_COORDINATOR_ADDR_ENV: "[2001:db8::1]:8476",
              k8s_context.JAX_NUM_PROCESSES_ENV: "1",
              k8s_context.JAX_PROCESS_ID_ENV: "0",
          },
      ),
  )
  def test_k8s_jax_context_skips_single_host_when_num_processes_is_one(
      self, envs: Mapping[str, str]
  ):
    mock_jax = mock.MagicMock()
    with mock.patch.dict(os.environ, envs, clear=True):
      with mock.patch.dict(sys.modules, {"jax": mock_jax}):
        k8s_context.K8sJaxContext().initialize()
        mock_jax.distributed.initialize.assert_not_called()

  @parameterized.named_parameters(
      dict(
          testcase_name="coordinator_only",
          envs={k8s_context.JAX_COORDINATOR_ADDR_ENV: "10.0.0.1:8476"},
      ),
      dict(
          testcase_name="process_id_only",
          envs={k8s_context.JAX_PROCESS_ID_ENV: "0"},
      ),
      dict(
          testcase_name="num_processes_zero",
          envs={k8s_context.JAX_NUM_PROCESSES_ENV: "0"},
      ),
      dict(
          testcase_name="num_processes_non_numeric",
          envs={k8s_context.JAX_NUM_PROCESSES_ENV: "two"},
      ),
      dict(
          testcase_name="num_processes_non_ascii",
          envs={
              k8s_context.JAX_COORDINATOR_ADDR_ENV: "10.0.0.1:8476",
              k8s_context.JAX_NUM_PROCESSES_ENV: "\u0662",
              k8s_context.JAX_PROCESS_ID_ENV: "0",
          },
      ),
      dict(
          testcase_name="single_process_invalid_process_id",
          envs={
              k8s_context.JAX_NUM_PROCESSES_ENV: "1",
              k8s_context.JAX_PROCESS_ID_ENV: "1",
          },
      ),
      dict(
          testcase_name="single_process_malformed_coordinator",
          envs={
              k8s_context.JAX_COORDINATOR_ADDR_ENV: "2001:db8::1:80",
              k8s_context.JAX_NUM_PROCESSES_ENV: "1",
          },
      ),
      dict(
          testcase_name="multihost_missing_coordinator",
          envs={
              k8s_context.JAX_NUM_PROCESSES_ENV: "2",
              k8s_context.JAX_PROCESS_ID_ENV: "0",
          },
      ),
      dict(
          testcase_name="multihost_missing_process_id",
          envs={
              k8s_context.JAX_COORDINATOR_ADDR_ENV: "10.0.0.1:8476",
              k8s_context.JAX_NUM_PROCESSES_ENV: "2",
          },
      ),
      dict(
          testcase_name="multihost_signed_process_id",
          envs={
              k8s_context.JAX_COORDINATOR_ADDR_ENV: "10.0.0.1:8476",
              k8s_context.JAX_NUM_PROCESSES_ENV: "2",
              k8s_context.JAX_PROCESS_ID_ENV: "+0",
          },
      ),
      dict(
          testcase_name="multihost_non_numeric_process_id",
          envs={
              k8s_context.JAX_COORDINATOR_ADDR_ENV: "10.0.0.1:8476",
              k8s_context.JAX_NUM_PROCESSES_ENV: "2",
              k8s_context.JAX_PROCESS_ID_ENV: "abc",
          },
      ),
      dict(
          testcase_name="multihost_non_ascii_process_id",
          envs={
              k8s_context.JAX_COORDINATOR_ADDR_ENV: "10.0.0.1:8476",
              k8s_context.JAX_NUM_PROCESSES_ENV: "2",
              k8s_context.JAX_PROCESS_ID_ENV: "\u0660",
          },
      ),
      dict(
          testcase_name="multihost_process_id_out_of_range",
          envs={
              k8s_context.JAX_COORDINATOR_ADDR_ENV: "10.0.0.1:8476",
              k8s_context.JAX_NUM_PROCESSES_ENV: "2",
              k8s_context.JAX_PROCESS_ID_ENV: "2",
          },
      ),
      dict(
          testcase_name="multihost_coordinator_no_port",
          envs={
              k8s_context.JAX_COORDINATOR_ADDR_ENV: "not-a-host-port",
              k8s_context.JAX_NUM_PROCESSES_ENV: "2",
              k8s_context.JAX_PROCESS_ID_ENV: "0",
          },
      ),
      dict(
          testcase_name="multihost_coordinator_bracketed_non_ip",
          envs={
              k8s_context.JAX_COORDINATOR_ADDR_ENV: "[not-an-ip]:8476",
              k8s_context.JAX_NUM_PROCESSES_ENV: "2",
              k8s_context.JAX_PROCESS_ID_ENV: "0",
          },
      ),
      dict(
          testcase_name="multihost_coordinator_unbracketed_ipv6",
          envs={
              k8s_context.JAX_COORDINATOR_ADDR_ENV: "2001:db8::1:80",
              k8s_context.JAX_NUM_PROCESSES_ENV: "2",
              k8s_context.JAX_PROCESS_ID_ENV: "0",
          },
      ),
  )
  def test_k8s_jax_context_rejects_invalid_explicit_env(
      self, envs: Mapping[str, str]
  ):
    mock_jax = mock.MagicMock()
    with mock.patch.dict(os.environ, envs, clear=True):
      with mock.patch.dict(sys.modules, {"jax": mock_jax}):
        with self.assertRaises(ValueError):
          k8s_context.K8sJaxContext().initialize()
        mock_jax.distributed.initialize.assert_not_called()

  def test_k8s_discovery_context_register(self):
    envs = {
        "JOBSET_NAME": "myjobset",
        "REPLICATED_JOB_NAME": "worker",
        "JOB_INDEX": "0",
        "POD_INDEX": "1",
    }
    port = portpicker.pick_unused_port()
    args = argparse.Namespace(
        discovery_port=port,
        discovery_addrs="door:8888",
    )

    with mock.patch.dict(os.environ, envs, clear=True):
      with k8s_context.K8sDiscoveryContext(args) as disc_ctx:
        with mock.patch.object(
            k8s_context.discovery, "register", autospec=True
        ) as mock_reg:
          disc_ctx.register(b"pod-meta")
          mock_reg.assert_called_once_with(
              "door-proc-0-0.door:8888",
              "myjobset-worker-0-1.myjobset",
              port,
              b"pod-meta",
              address_resolver=None,
          )

  def test_k8s_discovery_context_register_lws(self):
    envs = {
        "LWS_LEADER_ADDRESS": "lws-leader-host",
    }
    port = portpicker.pick_unused_port()
    args = argparse.Namespace(
        discovery_port=port,
        discovery_addrs="door:8888",
    )

    with mock.patch.dict(os.environ, envs, clear=True):
      with k8s_context.K8sDiscoveryContext(args) as disc_ctx:
        with mock.patch.object(
            k8s_context.discovery, "register", autospec=True
        ) as mock_reg:
          disc_ctx.register(b"pod-meta")
          mock_reg.assert_called_once_with(
              "door-proc-0-0.door:8888",
              "lws-leader-host",
              port,
              b"pod-meta",
              address_resolver=None,
          )

  def test_k8s_process_context(self):
    args = argparse.Namespace(
        discovery_port=portpicker.pick_unused_port(),
        discovery_addrs="door:8888",
    )
    proc_ctx = k8s_context.K8sProcessContext(args)
    with proc_ctx as entered:
      self.assertIs(entered, proc_ctx)
      self.assertIsInstance(proc_ctx.jax, k8s_context.K8sJaxContext)
      self.assertIsInstance(proc_ctx.ipc, k8s_context.K8sIpcContext)

  def test_k8s_discovery_context_detects_restart(self):
    orch_port = portpicker.pick_unused_port()
    envs = {"LWS_LEADER_ADDRESS": "lws-leader-host"}
    worker_args = argparse.Namespace(
        discovery_port=portpicker.pick_unused_port(),
        discovery_addrs=f"door:{orch_port}",
    )
    orch_args = argparse.Namespace(discovery_port=orch_port, discovery_addrs="")
    seen: list[str] = []
    with (
        mock.patch.dict(os.environ, envs, clear=True),
        mock.patch.object(
            k8s_context,
            "resolve_discovery_address",
            return_value=f"127.0.0.1:{orch_port}",
        ),
    ):
      worker_ctx = k8s_context.K8sDiscoveryContext(worker_args)
      self.assertFalse(worker_ctx.check_session_changed())
      with k8s_context.K8sDiscoveryContext(orch_args) as orch_a:
        orch_a.on_register(lambda h, p, m: seen.append("A"))
        worker_ctx.register(b"meta")
        self.assertEqual(seen, ["A"])
        self.assertFalse(worker_ctx.check_session_changed())

      self.assertFalse(worker_ctx.check_session_changed())

      with k8s_context.K8sDiscoveryContext(orch_args) as orch_b:
        orch_b.on_register(lambda h, p, m: seen.append("B"))
        self.assertTrue(worker_ctx.check_session_changed())


if __name__ == "__main__":
  absltest.main()
