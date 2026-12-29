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

"""Unit tests for TunixTrajectoryStore."""

from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
from tunix.trajectory import file_store
from tunix.trajectory import in_memory_store
from tunix.trajectory import trajectory_store
from tunix.trajectory import trajectory_testing
from tunix.trajectory import trajectory_types


class TunixTrajectoryStoreTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.tmp_dir = self.create_tempdir().full_path

  def _config_for_backend(
      self, backend: str, **overrides: Any
  ) -> dict[str, Any]:
    if backend == "memory":
      return {"backend": "memory", **overrides}
    if backend == "file":
      return {
          "backend": "file",
          "root_dir": self.tmp_dir,
          "run_id": "run_1",
          **overrides,
      }
    raise ValueError(f"Unsupported backend: {backend!r}")

  @parameterized.named_parameters(
      ("memory", "memory", in_memory_store.InMemoryTrajectoryStore),
      ("file", "file", file_store.FileTrajectoryStore),
  )
  def test_from_config_binds_tunix_metadata_across_backends(
      self, backend: str, expected_cls: type[Any]
  ) -> None:
    opened = trajectory_store.TunixTrajectoryStore.from_config(
        self._config_for_backend(backend)
    )
    if opened is None:
      self.fail("Expected a TrajectoryStore instance, got None.")
    self.addCleanup(opened.close)

    self.assertIsInstance(opened, expected_cls)
    self.assertIs(
        opened.bound_metadata_cls, trajectory_types.TunixTrajectoryMetadata
    )
    with self.assertRaisesRegex(
        TypeError,
        f"{expected_cls.__name__} is bound to metadata type"
        " TunixTrajectoryMetadata, got TrajectoryMetadata",
    ):
      opened.update_metadata(cast(Any, trajectory_testing.METADATA_1))

  def test_from_config_validates_tunix_exclude_step_arrays(self) -> None:
    opened = trajectory_store.TunixTrajectoryStore.from_config(
        self._config_for_backend(
            "file", exclude_step_arrays=["env_tokens", "logprobs"]
        )
    )
    if opened is None:
      self.fail("Expected a TrajectoryStore instance, got None.")
    self.addCleanup(opened.close)

    self.assertEqual(
        opened.exclude_step_arrays, frozenset({"env_tokens", "logprobs"})
    )
    with self.assertRaisesRegex(ValueError, r"Unsupported.*'message'"):
      trajectory_store.TunixTrajectoryStore.from_config(
          self._config_for_backend(
              "file", exclude_step_arrays=["logprobs", "message"]
          )
      )
    with self.assertRaisesRegex(TypeError, r"not a string"):
      trajectory_store.TunixTrajectoryStore.from_config(
          self._config_for_backend("file", exclude_step_arrays="logprobs")
      )


if __name__ == "__main__":
  absltest.main()
