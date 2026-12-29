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

"""Public client entry point for Trajectory Store.

Exposes `TrajectoryStore` (including `from_config`), `FileTrajectoryStore`,
`InMemoryTrajectoryStore`, `TrajectoryReader`, `TrajectoryWriter`,
`MetadataT`, and store exceptions, and registers the bundled file and
in-memory backends. Import the sibling `store` module to register the
optional SQL backend. Import these entry points rather than internal
submodules.
"""

from tunix.trajectory import base_store as _base_store
from tunix.trajectory import file_store as _file_store
from tunix.trajectory import in_memory_store as _in_memory_store

FileTrajectoryStore = _file_store.FileTrajectoryStore
InMemoryTrajectoryStore = _in_memory_store.InMemoryTrajectoryStore
MetadataT = _base_store.MetadataT
TrajectoryNotFoundError = _base_store.TrajectoryNotFoundError
TrajectoryMetadataNotFoundError = _base_store.TrajectoryMetadataNotFoundError
TrajectoryMetricsNotFoundError = _base_store.TrajectoryMetricsNotFoundError
TrajectoryReader = _base_store.TrajectoryReader
TrajectoryWriter = _base_store.TrajectoryWriter
TrajectoryStore = _base_store.TrajectoryStore

__all__ = [
    "FileTrajectoryStore",
    "InMemoryTrajectoryStore",
    "MetadataT",
    "TrajectoryMetadataNotFoundError",
    "TrajectoryMetricsNotFoundError",
    "TrajectoryNotFoundError",
    "TrajectoryReader",
    "TrajectoryStore",
    "TrajectoryWriter",
]
