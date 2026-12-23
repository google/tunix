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

"""Local execution distributed runtime context implementations."""

import argparse
from typing import Any

from tunix.deployment.runtime import context
from tunix.deployment.runtime.discovery import discovery


def resolve_discovery_address(discovery_address: str) -> str:
  """Resolves a local discovery server address to localhost.

  Args:
    discovery_address: Discovery address string formatted as 'id:port'.

  Returns:
    Resolved address formatted as 'localhost:port'.
  """
  # hostname is always "localhost", just extract the port
  _, discovery_port = discovery_address.split(":")
  return f"localhost:{discovery_port}"


class LocalDiscoveryContext(discovery.GrpcDiscoveryContext):
  """Discovery context for local single-machine execution."""

  def register(self, metadata: bytes) -> None:
    """Registers this process with the local discovery server.

    Args:
      metadata: Serialized metadata describing this worker.
    """
    server_address = resolve_discovery_address(self._args.discovery_addrs)
    self._register_with_server(server_address, "localhost", metadata)


class LocalIpcContext(context.IpcContext):
  """Inter-process communication context for local execution."""

  def __init__(self, args: argparse.Namespace) -> None:
    """Initializes the local IPC context.

    Args:
      args: Parsed command-line arguments containing discovery options.
    """
    self._discovery = LocalDiscoveryContext(args)

  def __enter__(self) -> "LocalIpcContext":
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
    """Returns the local discovery context."""
    return self._discovery


class LocalProcessContext(context.ProcessContext):
  """Handles the implementation differences across platforms for local execution."""

  def __init__(self, args: argparse.Namespace) -> None:
    """Initializes the local process context.

    Args:
      args: Parsed command-line arguments.
    """
    self._jax = context.JaxContext()
    self._ipc = LocalIpcContext(args)

  def __enter__(self) -> "LocalProcessContext":
    """Enters the process context manager scope."""
    self._ipc.__enter__()
    return self

  def __exit__(
      self,
      exc_type: Any | None,
      exc: Any | None,
      tb: Any | None,
  ) -> None:
    """Exits the process context manager scope."""
    self._ipc.__exit__(exc_type, exc, tb)

  @property
  def jax(self) -> context.JaxContext:
    """Returns the JAX runtime context."""
    return self._jax

  @property
  def ipc(self) -> context.IpcContext:
    """Returns the local IPC context."""
    return self._ipc
