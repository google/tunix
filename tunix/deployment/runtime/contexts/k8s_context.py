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

"""Kubernetes-specific distributed runtime context implementations."""

import argparse
import dataclasses
import ipaddress
import logging
import os
from typing import Any, Callable

from tunix.deployment.runtime import context
from tunix.deployment.runtime.discovery import discovery

DISCOVERY_ADDR_ENV = "TUNIX_DISCOVERY_ADDR"
JAX_COORDINATOR_ADDR_ENV = "JAX_COORDINATOR_ADDRESS"
JAX_NUM_PROCESSES_ENV = "JAX_NUM_PROCESSES"
JAX_PROCESS_ID_ENV = "JAX_PROCESS_ID"


@dataclasses.dataclass(frozen=True)
class _ExplicitJaxDistConfig:
  """Validated explicit JAX distributed initialization parameters."""

  coordinator_address: str | None
  num_processes: int
  process_id: int


def _is_ascii_decimal(value: str) -> bool:
  """Returns whether `value` consists solely of ASCII decimal digits."""
  return value.isascii() and value.isdecimal()


def _split_host_port(
    address: str,
) -> tuple[str, str, ipaddress.IPv4Address | ipaddress.IPv6Address | None]:
  """Splits `'host:port'` or `'[ipv6]:port'` into `(host, port, ip)`."""
  raw = address.strip()
  bracketed = raw.startswith("[")
  if bracketed:
    host, sep, port = raw[1:].partition("]:")
    if not sep:
      raise ValueError(
          f"Malformed bracketed address {address!r}; expected '[ipv6]:port'."
      )
  else:
    if raw.count(":") != 1:
      raise ValueError(
          f"Malformed address {address!r}; expected 'host:port' or"
          " '[ipv6]:port'."
      )
    host, port = raw.rsplit(":", 1)
    if any(
        char in "[]/" or char.isspace() or not char.isprintable()
        for char in host
    ):
      raise ValueError(
          f"Malformed address {address!r}; expected 'host:port' or"
          " '[ipv6]:port'."
      )
  if not host or not _is_ascii_decimal(port) or not 1 <= int(port) <= 65535:
    raise ValueError(
        f"Malformed address {address!r}; expected non-empty host and port in"
        " [1, 65535]."
    )
  try:
    ip = ipaddress.ip_address(host)
  except ValueError:
    ip = None
  if bracketed and not isinstance(ip, ipaddress.IPv6Address):
    raise ValueError(
        f"Bracketed address {address!r} must contain a valid IPv6 address."
    )
  return host, port, ip


def _format_host_port(
    host: str,
    port: str,
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None,
) -> str:
  """Formats `(host, port)`, bracketing IPv6 literals."""
  if isinstance(ip, ipaddress.IPv6Address):
    return f"[{host}]:{port}"
  return f"{host}:{port}"


def _parse_explicit_jax_dist_config() -> _ExplicitJaxDistConfig | None:
  """Reads optional explicit JAX multi-host environment variables."""
  coord_addr = os.environ.get(JAX_COORDINATOR_ADDR_ENV, "").strip()
  num_procs_raw = os.environ.get(JAX_NUM_PROCESSES_ENV, "").strip()
  proc_id_raw = os.environ.get(JAX_PROCESS_ID_ENV, "").strip()
  if not any((coord_addr, num_procs_raw, proc_id_raw)):
    return None
  if not _is_ascii_decimal(num_procs_raw) or int(num_procs_raw) < 1:
    raise ValueError(
        f"{JAX_NUM_PROCESSES_ENV} must be an integer >= 1 when explicit JAX"
        f" distributed env vars are set, got {num_procs_raw!r}."
    )
  num_procs = int(num_procs_raw)
  if num_procs == 1:
    if proc_id_raw not in ("", "0"):
      raise ValueError(
          f"{JAX_PROCESS_ID_ENV}={proc_id_raw!r} is invalid for"
          f" {JAX_NUM_PROCESSES_ENV}=1."
      )
    if coord_addr:
      _split_host_port(coord_addr)
    return _ExplicitJaxDistConfig(
        coordinator_address=None, num_processes=1, process_id=0
    )
  if not coord_addr or not _is_ascii_decimal(proc_id_raw):
    raise ValueError(
        f"Multi-host initialization ({JAX_NUM_PROCESSES_ENV}={num_procs})"
        f" requires both {JAX_COORDINATOR_ADDR_ENV} and integer"
        f" {JAX_PROCESS_ID_ENV}."
    )
  proc_id = int(proc_id_raw)
  if not 0 <= proc_id < num_procs:
    raise ValueError(
        f"{JAX_PROCESS_ID_ENV}={proc_id} is out of range for"
        f" {JAX_NUM_PROCESSES_ENV}={num_procs}."
    )
  host, port, ip = _split_host_port(coord_addr)
  return _ExplicitJaxDistConfig(
      coordinator_address=_format_host_port(host, port, ip),
      num_processes=num_procs,
      process_id=proc_id,
  )


def resolve_discovery_address(discovery_address: str) -> str:
  """Resolves the discovery server hostname and port from a discovery address.

  Checks `TUNIX_DISCOVERY_ADDR` first for an explicit `'host:port'` or
  `'[ipv6]:port'` override. Otherwise accepts direct IP addresses (including
  `'[ipv6]:port'`) or formats a Kubernetes JobSet `'discovery_id:port'` as
  `'{discovery_id}-proc-0-0.{discovery_id}:{port}'`.

  Args:
    discovery_address: Address formatted as `'discovery_id:port'`, `'ip:port'`,
      or `'[ipv6]:port'`.

  Returns:
    Fully resolved discovery server address formatted as `'hostname:port'` or
    `'[ipv6]:port'`.
  """
  override = os.environ.get(DISCOVERY_ADDR_ENV, "").strip()
  if override:
    host, port, ip = _split_host_port(override)
    return _format_host_port(host, port, ip)

  host, port, ip = _split_host_port(discovery_address)
  if ip is not None:
    return _format_host_port(host, port, ip)
  # this should be consistent with deployment/yaml_generator.py and
  # templates in deployment/yamls/.
  # the discovery server runs in the same pod as the main process, that is, run
  # on the "proc" replicated job at pod index 0-0.
  hostname = f"{host}-proc-0-0.{host}"
  return f"{hostname}:{port}"


def resolve_self_hostname() -> str:
  """Resolves the FQDN hostname of this pod from Kubernetes environment variables.

  Returns:
    Fully qualified domain name (FQDN) or bracketed IPv6 address for this pod.

  Raises:
    ValueError: If required Kubernetes pod environment variables are missing.
  """
  if "LWS_LEADER_ADDRESS" in os.environ:
    addr = os.environ["LWS_LEADER_ADDRESS"].strip()
    if addr and not addr.startswith("["):
      try:
        if isinstance(ipaddress.ip_address(addr), ipaddress.IPv6Address):
          return f"[{addr}]"
      except ValueError:
        pass
    return addr
  else:
    required_envs = [
        "JOBSET_NAME",
        "REPLICATED_JOB_NAME",
        "JOB_INDEX",
        "POD_INDEX",
    ]
    missing_envs = [env for env in required_envs if env not in os.environ]
    if missing_envs:
      raise ValueError(
          f"Missing required environment variable(s): {', '.join(missing_envs)}"
      )

    jobset_name = os.environ["JOBSET_NAME"]
    replicated_job = os.environ["REPLICATED_JOB_NAME"]
    job_index = os.environ["JOB_INDEX"]
    pod_index = os.environ["POD_INDEX"]

    # Constructing a fully qualified domain name (FQDN)
    fqdn = f"{jobset_name}-{replicated_job}-{job_index}-{pod_index}.{jobset_name}"
    return fqdn


class K8sJaxContext(context.JaxContext):
  """JAX distributed runtime initializer for Kubernetes pods."""

  def initialize(self) -> None:
    """Initializes Pathways or standard JAX distributed runtime based on environment."""
    if "proxy" in os.environ.get("JAX_PLATFORMS", "") and os.environ.get(
        "JAX_BACKEND_TARGET"
    ):
      logging.info("initializing Pathways runtime")

      import pathwaysutils

      pathwaysutils.initialize()
    elif "ray" in os.environ.get("TPU_MULTIHOST_BACKEND", ""):
      pass
    else:
      explicit = _parse_explicit_jax_dist_config()
      if explicit is not None and explicit.num_processes <= 1:
        logging.info(
            "skipping jax.distributed.initialize() for single-host process"
            " (%s=%d)",
            JAX_NUM_PROCESSES_ENV,
            explicit.num_processes,
        )
        return
      logging.info("initializing multi-controller JAX runtime")

      import jax

      if explicit is not None:
        jax.distributed.initialize(
            coordinator_address=explicit.coordinator_address,
            num_processes=explicit.num_processes,
            process_id=explicit.process_id,
        )
      else:
        jax.distributed.initialize()


class K8sDiscoveryContext(context.DiscoveryContext):
  """Kubernetes discovery context managing registration and server hosting."""

  def __init__(self, args: argparse.Namespace) -> None:
    """Initializes the Kubernetes discovery context.

    Args:
      args: Parsed command-line arguments containing discovery options.
    """
    self._args = args
    self._server = discovery.DiscoveryServer()

  def __enter__(self) -> "K8sDiscoveryContext":
    """Enters the discovery context manager scope."""
    return self

  def __exit__(
      self,
      exc_type: Any | None,
      exc: Any | None,
      tb: Any | None,
  ) -> None:
    """Stops the discovery server if started."""
    if self._server.is_started():
      self._server.stop()
      logging.info("discovery server stopped")

  def on_register(self, callback: Callable[[str, int, bytes], None]) -> None:
    """Starts the discovery server on the configured port and registers the callback.

    Args:
      callback: Invoked when a peer registers with this server.
    """
    self._server.start(self._args.discovery_port, callback)
    logging.info(
        "discovery server started on port %s", self._args.discovery_port
    )

  def register(self, metadata: bytes) -> None:
    """Registers this Kubernetes pod with the remote discovery server.

    Args:
      metadata: Serialized metadata describing this pod.
    """
    server_address = resolve_discovery_address(self._args.discovery_addrs)

    hostname = resolve_self_hostname()

    logging.info("register to discovery server at %s", server_address)
    discovery.register(
        server_address, hostname, self._args.discovery_port, metadata
    )
    logging.info("registered to discovery server at %s", server_address)


class K8sIpcContext(context.IpcContext):
  """Kubernetes inter-process communication context."""

  def __init__(self, args: argparse.Namespace) -> None:
    """Initializes the Kubernetes IPC context.

    Args:
      args: Parsed command-line arguments containing discovery options.
    """
    self._discovery = K8sDiscoveryContext(args)

  def __enter__(self) -> "K8sIpcContext":
    """Enters the IPC context manager scope."""
    self._discovery.__enter__()
    return self

  def __exit__(
      self,
      exc_type: Any | None,
      exc: Any | None,
      tb: Any | None,
  ) -> None:
    """Exits the IPC context manager scope."""
    self._discovery.__exit__(exc_type, exc, tb)

  @property
  def discovery(self) -> context.DiscoveryContext:
    """Returns the Kubernetes discovery context."""
    return self._discovery


class K8sProcessContext(context.ProcessContext):
  """Handles the implementation differences across platforms for Kubernetes."""

  def __init__(self, args: argparse.Namespace) -> None:
    """Initializes the Kubernetes process context.

    Args:
      args: Parsed command-line arguments.
    """
    self._jax = K8sJaxContext()
    self._ipc = K8sIpcContext(args)

  def __enter__(self) -> "K8sProcessContext":
    """Enters the Kubernetes process context manager scope."""
    self._ipc.__enter__()
    return self

  def __exit__(
      self,
      exc_type: Any | None,
      exc: Any | None,
      tb: Any | None,
  ) -> None:
    """Exits the Kubernetes process context manager scope."""
    self._ipc.__exit__(exc_type, exc, tb)

  @property
  def jax(self) -> context.JaxContext:
    """Returns the Kubernetes JAX runtime context."""
    return self._jax

  @property
  def ipc(self) -> context.IpcContext:
    """Returns the Kubernetes IPC context."""
    return self._ipc
