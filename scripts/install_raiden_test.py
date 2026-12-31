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
"""Hermetic unit tests for scripts/install_raiden.sh."""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from urllib import parse as urllib_parse

_SCRIPT = pathlib.Path(__file__).with_name("install_raiden.sh")
_SYNTHETIC_PYPI_URL = (
    "https://files.pythonhosted.org/packages/aa/bb/"
    "tpu_sync_jax-0.0.1-0112-cp312-cp312-manylinux_2_31_x86_64.whl"
)
_PAYLOAD = b"fake-raiden-wheel"
_PAYLOAD_SHA256 = hashlib.sha256(_PAYLOAD).hexdigest()


def _parse_default(script_text: str, var_name: str) -> str:
  match = re.search(
      rf'^{var_name}=\${{{var_name}:-"([^"]+)"}}$', script_text, re.MULTILINE
  )
  assert match is not None, f"Missing default assignment for {var_name}"
  return match.group(1)


def _write_stub(path: pathlib.Path, calls_log: pathlib.Path, body: str) -> None:
  header = (
      "#!/bin/bash\nset -euo pipefail\n"
      f'printf "%s" "{path.name}" >> "{calls_log}"\n'
      f'for a in "$@"; do printf "\\t%s" "$a" >> "{calls_log}"; done\n'
      f'printf "\\n" >> "{calls_log}"\n'
  )
  path.write_text(header + body, encoding="utf-8")
  path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _run_install(
    root: pathlib.Path,
    *,
    env_overrides: dict[str, str],
    curl_body: str,
    gcloud_body: str,
) -> tuple[
    subprocess.CompletedProcess[str], pathlib.Path, list[tuple[str, list[str]]]
]:
  """Runs install_raiden.sh in an isolated temp dir with logged tool stubs."""
  scripts = root / "scripts"
  scripts.mkdir()
  script_copy = scripts / "install_raiden.sh"
  shutil.copy2(_SCRIPT, script_copy)

  bin_dir = root / "bin"
  bin_dir.mkdir()
  (root / "wheel.bin").write_bytes(_PAYLOAD)
  installed = root / "installed.txt"
  calls_log = root / "calls.log"

  _write_stub(bin_dir / "curl", calls_log, curl_body)
  _write_stub(bin_dir / "gcloud", calls_log, gcloud_body)
  _write_stub(bin_dir / "gsutil", calls_log, gcloud_body)
  _write_stub(
      bin_dir / "uv",
      calls_log,
      f'printf "%s" "${{@: -1}}" > "{installed}"\n',
  )
  _write_stub(
      bin_dir / "python3",
      calls_log,
      'if [[ "${1:-}" == "-c" && "${2:-}" == *"access_token"* ]]; then\n'
      '  sed -n \'s/.*"access_token"[[:space:]]*:[[:space:]]*"'
      '\\([^"]*\\)".*/\\1/p\'\n'
      "  exit 0\n"
      "fi\n"
      f'[[ -f "{installed}" ]]\n',
  )

  env = {
      "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
      "HOME": str(root),
      "TMPDIR": str(root),
      **env_overrides,
  }
  result = subprocess.run(
      ["bash", str(script_copy)],
      env=env,
      capture_output=True,
      text=True,
      check=False,
  )
  calls: list[tuple[str, list[str]]] = []
  if calls_log.is_file():
    for line in calls_log.read_text(encoding="utf-8").splitlines():
      parts = line.split("\t")
      calls.append((parts[0], parts[1:]))
  return result, installed, calls


def _curl_download_body(root: pathlib.Path, *, token: str = "") -> str:
  return (
      'url="${@: -1}"\n'
      'if [[ "$url" == *metadata.google.internal*/email ]]; then\n'
      '  printf "sa@example.iam.gserviceaccount.com"; exit 0\n'
      "fi\n"
      'if [[ "$url" == *metadata.google.internal*/token ]]; then\n'
      f'  [[ -n "{token}" ]] || exit 22\n'
      f'  printf \'{{"access_token": "%s"}}\' "{token}"; exit 0\n'
      "fi\n"
      "while [[ $# -gt 0 ]]; do\n"
      f'  if [[ "$1" == "-o" ]]; then cp "{root}/wheel.bin" "$2"; fi\n'
      "  shift\n"
      "done\n"
  )


class InstallRaidenScriptTest(unittest.TestCase):

  def test_default_pypi_url_fetches_via_curl_without_gcs_or_auth(self):
    text = _SCRIPT.read_text(encoding="utf-8")
    default_url = _parse_default(text, "RAIDEN_WHEEL_URL")
    default_sha = _parse_default(text, "RAIDEN_WHEEL_SHA256")
    parsed = urllib_parse.urlparse(default_url)
    self.assertEqual(parsed.scheme, "https")
    self.assertEqual(parsed.netloc, "files.pythonhosted.org")
    self.assertRegex(default_sha, r"^[0-9a-f]{64}$")
    # Validate PEP 427 wheel naming: multi-ABI wheels omit the optional numeric
    # build tag (`tpu_sync_jax-<ver>-cp312-cp312-<plat>.whl`), while legacy
    # single-ABI wheels include it (`tpu_sync_jax-<ver>-<digits>-cp312-...whl`).
    wheel_name = pathlib.PurePosixPath(parsed.path).name
    self.assertRegex(
        wheel_name,
        r"^tpu_(sync|raiden)_jax-[^-\s/]+-(?:\d+-)?cp\d+-cp\d+-[^-\s/]+\.whl$",
    )

    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      result, installed, calls = _run_install(
          root,
          env_overrides={"RAIDEN_WHEEL_SHA256": _PAYLOAD_SHA256},
          curl_body=_curl_download_body(root, token="should-not-be-used"),
          gcloud_body="exit 1\n",
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr + result.stdout)
      self.assertEqual(
          [tool for tool, _ in calls if tool in ("gcloud", "gsutil")], []
      )
      curl_calls = [argv for tool, argv in calls if tool == "curl"]
      self.assertEqual(len(curl_calls), 1)
      self.assertEqual(curl_calls[0][-1], default_url)
      self.assertFalse(
          any(
              "Authorization" in arg or "metadata.google" in arg
              for arg in curl_calls[0]
          )
      )
      self.assertTrue(
          installed.read_text(encoding="utf-8").endswith(wheel_name)
      )

  def test_sha256_mismatch_blocks_install_and_strips_fragment(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      result, installed, calls = _run_install(
          root,
          env_overrides={
              "RAIDEN_WHEEL_URL": f"{_SYNTHETIC_PYPI_URL}#sha256=deadbeef",
              "RAIDEN_WHEEL_SHA256": "0" * 64,
          },
          curl_body=_curl_download_body(root),
          gcloud_body="exit 1\n",
      )
      self.assertNotEqual(result.returncode, 0)
      self.assertIn("did NOT match", result.stderr)
      self.assertFalse(installed.exists())
      curl_calls = [argv for tool, argv in calls if tool == "curl"]
      self.assertEqual(len(curl_calls), 1)
      dest_arg = curl_calls[0][curl_calls[0].index("-o") + 1]
      self.assertTrue(dest_arg.endswith(".whl"))

  def test_public_url_failure_omits_gcs_hint(self):
    with tempfile.TemporaryDirectory() as tmp:
      result, _, calls = _run_install(
          pathlib.Path(tmp),
          env_overrides={"RAIDEN_WHEEL_URL": _SYNTHETIC_PYPI_URL},
          curl_body="exit 22\n",
          gcloud_body="exit 1\n",
      )
      self.assertNotEqual(result.returncode, 0)
      self.assertEqual(
          [tool for tool, _ in calls if tool in ("gcloud", "gsutil")], []
      )
      self.assertIn("build_raiden_wheel.sh", result.stderr)
      self.assertNotIn("public access prevention", result.stderr)

  def test_gcs_override_uses_gcloud_metadata_fallback_and_gcs_error_hint(self):
    gcs_https = "https://storage.googleapis.com/my-bucket/raiden/w.whl"
    gs_uri = "gs://my-bucket/raiden/w.whl"

    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      result, installed, calls = _run_install(
          root,
          env_overrides={
              "RAIDEN_WHEEL_URL": gcs_https,
              "RAIDEN_WHEEL_SHA256": _PAYLOAD_SHA256,
          },
          curl_body="exit 99\n",
          gcloud_body=f'cp "{root}/wheel.bin" "${{@: -1}}"\n',
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr + result.stdout)
      gcloud_calls = [argv for tool, argv in calls if tool == "gcloud"]
      self.assertEqual(len(gcloud_calls), 1)
      self.assertEqual(gcloud_calls[0][:3], ["storage", "cp", gs_uri])
      self.assertEqual([tool for tool, _ in calls if tool == "curl"], [])
      self.assertTrue(installed.exists())

    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      result, installed, calls = _run_install(
          root,
          env_overrides={
              "RAIDEN_WHEEL_URL": gs_uri,
              "RAIDEN_WHEEL_SHA256": _PAYLOAD_SHA256,
          },
          curl_body=_curl_download_body(root, token="gce-oauth-token"),
          gcloud_body="exit 1\n",
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr + result.stdout)
      auth_calls = [
          argv
          for tool, argv in calls
          if tool == "curl" and any("Authorization" in a for a in argv)
      ]
      self.assertEqual(len(auth_calls), 1)
      self.assertIn("Authorization: Bearer gce-oauth-token", auth_calls[0])
      self.assertEqual(auth_calls[0][-1], gcs_https)
      self.assertTrue(installed.exists())

    with tempfile.TemporaryDirectory() as tmp:
      result, _, _ = _run_install(
          pathlib.Path(tmp),
          env_overrides={"RAIDEN_WHEEL_URL": gs_uri},
          curl_body="exit 22\n",
          gcloud_body="exit 1\n",
      )
      self.assertNotEqual(result.returncode, 0)
      self.assertIn("public access prevention", result.stderr)


if __name__ == "__main__":
  unittest.main()
