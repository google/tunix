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

"""Unit tests for `FSHandler`."""

from __future__ import annotations

import asyncio
import os
from unittest import mock

from absl.testing import absltest
from etils import epath
import jax
import numpy as np
from tunix.rl.common import datatypes
from tunix.rl.weight_sync import fs_handler
from tunix.rl.weight_sync import fs_synchronizer
from tunix.rl.weight_sync import weight_sync

os.environ.setdefault("JAX_PLATFORMS", "cpu")

_SRC = weight_sync.WorkUnitId("trainer")
_DST = weight_sync.WorkUnitId("rollout")


class FSHandlerTest(absltest.TestCase):

  def _stage_checkpoint(
      self, checkpoint_format: str = "safetensors"
  ) -> weight_sync.WorkUnitMetadata:
    """Saves a finalized Safetensors or Orbax checkpoint and returns metadata."""
    sync = fs_synchronizer.FSSynchronizer(
        job_name="trainer",
        config=fs_synchronizer.FSSynchronizerConfig(
            staging_dir=self.create_tempdir().full_path,
            checkpoint_format=checkpoint_format,
        ),
    )
    sync.bind({"layers.0.w": jax.device_put(np.ones((2, 2), np.float32))})
    sync.d2h(
        datatypes.WeightSyncRequest(
            policy_version=1, extra_config={"req_id": "r1", "uuid": 1}
        )
    )
    return sync.work_unit_metadata()

  def _handler(
      self, src_meta: weight_sync.WorkUnitMetadata
  ) -> fs_handler.FSHandler:
    handler = fs_handler.FSHandler()
    handler.register_work_unit(weight_sync.WorkUnitMetadata(unit=_DST))
    handler.register_work_unit(src_meta)
    return handler

  def test_mode_reports_fs(self):
    handler = fs_handler.FSHandler()
    self.assertIs(handler.mode, weight_sync.WeightSyncMode.FS)
    self.assertFalse(handler.releases_source_after_transfer)
    self.assertFalse(handler.retains_source_registration)

  def test_transfer_validates_registered_units(self):
    handler = self._handler(
        weight_sync.WorkUnitMetadata(unit=_SRC, artifact_uri="/tmp/x")
    )
    self.assertIn(
        "at least one source", handler.transfer([], [_DST]).message
    )
    self.assertIn(
        "at least one destination", handler.transfer([_SRC], []).message
    )
    unknown = weight_sync.WorkUnitId("unknown")
    self.assertIn(
        "Unregistered destination", handler.transfer([_SRC], [unknown]).message
    )
    self.assertIn(
        "Unregistered source", handler.transfer([unknown], [_DST]).message
    )

  def test_transfer_requires_fresh_artifact_each_round(self):
    handler = self._handler(weight_sync.WorkUnitMetadata(unit=_SRC))
    res = handler.transfer([_SRC], [_DST], req_id="no-artifact")
    self.assertFalse(res.success)
    self.assertIn("fresh artifact_uri", res.message)

    handler.register_work_unit(self._stage_checkpoint())
    first = handler.transfer([_SRC], [_DST], req_id="r1")
    self.assertTrue(first.success, first.message)
    self.assertEqual(first.req_id, "r1")
    stale = handler.transfer([_SRC], [_DST], req_id="r2")
    self.assertFalse(stale.success)
    self.assertIn("fresh artifact_uri", stale.message)

  def test_transfer_rejects_conflicting_source_artifacts(self):
    other_src = weight_sync.WorkUnitId("trainer", job_replica_id="1")
    handler = self._handler(
        weight_sync.WorkUnitMetadata(unit=_SRC, artifact_uri="/tmp/a")
    )
    handler.register_work_unit(
        weight_sync.WorkUnitMetadata(unit=other_src, artifact_uri="/tmp/b")
    )
    res = handler.transfer([_SRC, other_src], [_DST])
    self.assertFalse(res.success)
    self.assertIn("conflicting artifact_uri", res.message)

  def test_transfer_rejects_missing_or_unfinalized_checkpoint(self):
    root = epath.Path(self.create_tempdir().full_path)
    missing = self._handler(
        weight_sync.WorkUnitMetadata(
            unit=_SRC, artifact_uri=str(root / "missing")
        )
    ).transfer([_SRC], [_DST])
    self.assertFalse(missing.success)
    self.assertIn("does not exist", missing.message)

    tmp_ckpt = root / "step_1_r1.orbax-checkpoint-tmp-0"
    tmp_ckpt.mkdir()
    unfinalized = self._handler(
        weight_sync.WorkUnitMetadata(unit=_SRC, artifact_uri=str(tmp_ckpt))
    ).transfer([_SRC], [_DST])
    self.assertFalse(unfinalized.success)
    self.assertIn("not finalized", unfinalized.message)

    tmp_st = root / "step_1_r1.tmp"
    tmp_st.mkdir()
    (tmp_st / "model.safetensors").write_bytes(b"partial")
    unfinalized_st_tmp = self._handler(
        weight_sync.WorkUnitMetadata(unit=_SRC, artifact_uri=str(tmp_st))
    ).transfer([_SRC], [_DST])
    self.assertFalse(unfinalized_st_tmp.success)
    self.assertIn("not finalized", unfinalized_st_tmp.message)

    empty_ckpt = root / "step_1_empty"
    empty_ckpt.mkdir()
    unfinalized_empty = self._handler(
        weight_sync.WorkUnitMetadata(unit=_SRC, artifact_uri=str(empty_ckpt))
    ).transfer([_SRC], [_DST])
    self.assertFalse(unfinalized_empty.success)
    self.assertIn("not finalized", unfinalized_empty.message)

    orbax_ok = self._handler(
        self._stage_checkpoint(checkpoint_format="orbax")
    ).transfer([_SRC], [_DST], req_id="orbax-r1")
    self.assertTrue(orbax_ok.success, orbax_ok.message)

    sharded_st = root / "step_1_sharded_st"
    sharded_st.mkdir()
    (sharded_st / "model.safetensors.index.json").write_text(
        '{"weight_map": {"w": "model-00001-of-00001.safetensors"}}'
    )
    st_ok = self._handler(
        weight_sync.WorkUnitMetadata(unit=_SRC, artifact_uri=str(sharded_st))
    ).transfer([_SRC], [_DST], req_id="st-sharded")
    self.assertTrue(st_ok.success, st_ok.message)

  def test_transfer_inside_running_event_loop(self):
    handler = self._handler(self._stage_checkpoint())

    async def _transfer() -> weight_sync.TransferResult:
      return handler.transfer([_SRC], [_DST], req_id="in-loop")

    res = asyncio.run(_transfer())
    self.assertTrue(res.success, res.message)

  def test_transfer_reports_storage_errors_as_failed_result(self):
    handler = self._handler(self._stage_checkpoint(checkpoint_format="orbax"))
    with mock.patch(
        "orbax.checkpoint.path.step.is_path_finalized",
        autospec=True,
        side_effect=OSError("gcs timeout"),
    ):
      res = handler.transfer([_SRC], [_DST], req_id="req-io")
    self.assertFalse(res.success)
    self.assertEqual(res.req_id, "req-io")
    self.assertIn("Failed checking checkpoint artifact", res.message)

  def test_fs_handler_and_coordinator_avoid_top_level_heavy_imports(self):
    import ast  # pylint: disable=g-import-not-at-top
    import inspect  # pylint: disable=g-import-not-at-top
    from tunix.rl.weight_sync import weight_sync_coordinator  # pylint: disable=g-import-not-at-top

    forbidden = {"fs_synchronizer", "orbax", "jax"}
    for mod in (fs_handler, weight_sync_coordinator):
      tree = ast.parse(inspect.getsource(mod))
      top_imports: set[str] = set()
      for node in tree.body:
        if isinstance(node, ast.Import):
          for alias in node.names:
            top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
          if node.module:
            top_imports.add(node.module.split(".")[0])
          for alias in node.names:
            top_imports.add(alias.name)
      self.assertTrue(
          forbidden.isdisjoint(top_imports),
          f"{mod.__name__} top-level imports leak {forbidden & top_imports}",
      )


if __name__ == "__main__":
  absltest.main()
