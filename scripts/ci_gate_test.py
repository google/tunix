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
"""Hermetic unit tests for Tunix GitHub Actions CI gating scripts and workflows."""

from __future__ import annotations

import os
import pathlib
import stat
import subprocess
import tempfile
import unittest

import yaml

_OSS_ROOT = pathlib.Path(__file__).parent.parent
_DETECT_SCRIPT = _OSS_ROOT / ".github" / "scripts" / "detect_ci_changes.sh"
_RERUN_SCRIPT = _OSS_ROOT / ".github" / "scripts" / "rerun_ci_for_pr.sh"
_BUILD_WORKFLOW = (
    _OSS_ROOT / ".github" / "workflows" / "build_and_test_tunix.yml"
)
_LABEL_WORKFLOW = _OSS_ROOT / ".github" / "workflows" / "ci_label_trigger.yml"
_SHA_A = "a" * 40
_SHA_B = "b" * 40


def _write_executable(path: pathlib.Path, content: str) -> None:
  path.write_text(content, encoding="utf-8")
  path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _write_tool_stub(
    bin_dir: pathlib.Path,
    tool_name: str,
    calls_log: pathlib.Path,
    body: str,
) -> None:
  header = (
      "#!/bin/bash\nset -euo pipefail\n"
      f'printf "%s" "{tool_name}" >> "{calls_log}"\n'
      f'for a in "$@"; do printf "\\t%s" "$a" >> "{calls_log}"; done\n'
      f'printf "\\n" >> "{calls_log}"\n'
  )
  _write_executable(bin_dir / tool_name, header + body)


def _read_calls(calls_log: pathlib.Path) -> list[list[str]]:
  if not calls_log.is_file():
    return []
  return [
      line.split("\t")[1:]
      for line in calls_log.read_text(encoding="utf-8").splitlines()
  ]


def _parse_github_output(output_file: pathlib.Path) -> dict[str, str]:
  outputs: dict[str, str] = {}
  if not output_file.is_file():
    return outputs
  for line in output_file.read_text(encoding="utf-8").splitlines():
    key, value = line.split("=", 1)
    outputs[key] = value
  return outputs


class DetectCiChangesTest(unittest.TestCase):

  def _run_detect(
      self,
      root: pathlib.Path,
      *,
      env_overrides: dict[str, str],
      gh_body: str = "exit 1\n",
      use_github_output: bool = True,
  ) -> tuple[subprocess.CompletedProcess[str], dict[str, str], list[list[str]]]:
    bin_dir = root / "bin"
    bin_dir.mkdir(exist_ok=True)
    calls_log = root / "calls.log"
    _write_tool_stub(bin_dir, "gh", calls_log, gh_body)

    output_file = root / "github_output.txt"
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(root),
        "GITHUB_REPOSITORY": "google/tunix",
        "PR_NUMBER": "42",
        "BASE_REF": "main",
        "EVENT_NAME": "pull_request",
        "EVENT_ACTION": "opened",
        "PR_AUTHOR": "external-contributor",
        "PR_HEAD_REPO": "external-contributor/tunix",
        "RUN_ATTEMPT": "1",
        "RUN_ID": "99999",
        "API_RETRY_SLEEP_SECONDS": "0",
        **env_overrides,
    }
    if use_github_output:
      env["GITHUB_OUTPUT"] = str(output_file)

    result = subprocess.run(
        ["bash", str(_DETECT_SCRIPT)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, _parse_github_output(output_file), _read_calls(calls_log)

  def test_non_pr_events_enable_all_tests(self):
    for event_name in ("schedule", "workflow_dispatch"):
      with self.subTest(
          event_name=event_name
      ), tempfile.TemporaryDirectory() as tmp:
        result, outputs, calls = self._run_detect(
            pathlib.Path(tmp),
            env_overrides={"EVENT_NAME": event_name},
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(
            outputs, {"run_tests": "true", "run_tpu_tests": "true"}
        )
        self.assertEqual(calls, [])

  def test_non_pr_without_github_output_prints_to_stdout(self):
    with tempfile.TemporaryDirectory() as tmp:
      result, _, _ = self._run_detect(
          pathlib.Path(tmp),
          env_overrides={"EVENT_NAME": "workflow_dispatch"},
          use_github_output=False,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      self.assertIn("run_tests=true\n", result.stdout)
      self.assertIn("run_tpu_tests=true\n", result.stdout)

  def test_non_code_only_changes_skip_tests(self):
    ignored_files = (
        "README.md\n"
        "tunix/rl/NOTES.md\n"
        "docs/conf.py\n"
        "docs/api/index.rst\n"
        ".github/ISSUE_TEMPLATE/bug_report.md\n"
        ".gemini/config.yaml\n"
    )
    gh_body = (
        'if [[ "$*" == *"/pulls/42/files"* ]]; then\n'
        f'  printf "%s" "{ignored_files}"\n'
        "  exit 0\n"
        "fi\n"
        'echo "false"\n'
    )
    with tempfile.TemporaryDirectory() as tmp:
      result, outputs, _ = self._run_detect(
          pathlib.Path(tmp),
          env_overrides={},
          gh_body=gh_body,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      self.assertEqual(
          outputs, {"run_tests": "false", "run_tpu_tests": "false"}
      )

  def test_mixed_docs_and_code_or_workflow_enables_tests(self):
    for changed in (
        "README.md\ntunix/sft/trainer.py\n",
        ".github/workflows/build_and_test_tunix.yml\n",
    ):
      with self.subTest(
          changed=changed.strip()
      ), tempfile.TemporaryDirectory() as tmp:
        gh_body = (
            'if [[ "$*" == *"/pulls/42/files"* ]]; then\n'
            f'  printf "%s" "{changed}"\n'
            "  exit 0\n"
            "fi\n"
            'echo "false"\n'
        )
        result, outputs, _ = self._run_detect(
            pathlib.Path(tmp),
            env_overrides={},
            gh_body=gh_body,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(outputs["run_tests"], "true")

  def test_api_failures_and_3000_cap_fail_open(self):
    cases = [
        ("api_error", "exit 1\n"),
        ("empty_api", "exit 0\n"),
        ("cap_3000", 'seq 1 3000 | sed "s/$/.md/"\nexit 0\n'),
    ]
    for name, files_branch in cases:
      with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
        gh_body = (
            'if [[ "$*" == *"/pulls/42/files"* ]]; then\n'
            f"{files_branch}"
            "fi\n"
            'echo "false"\n'
        )
        result, outputs, _ = self._run_detect(
            pathlib.Path(tmp),
            env_overrides={},
            gh_body=gh_body,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(outputs["run_tests"], "true")
        self.assertIn("failing open", result.stdout)

  def test_copybara_pr_enables_tpu_without_label_api(self):
    gh_body = (
        'if [[ "$*" == *"/pulls/42/files"* ]]; then\n'
        '  echo "tunix/rl/grpo.py"\n'
        "  exit 0\n"
        "fi\n"
        "exit 99\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
      result, outputs, calls = self._run_detect(
          pathlib.Path(tmp),
          env_overrides={"PR_AUTHOR": "copybara-service[bot]"},
          gh_body=gh_body,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      self.assertEqual(outputs, {"run_tests": "true", "run_tpu_tests": "true"})
      self.assertEqual(len(calls), 1)

  def test_mlperf_branch_same_repo_vs_fork(self):
    gh_body = (
        'if [[ "$*" == *"/pulls/42/files"* ]]; then\n'
        '  echo "tunix/rl/grpo.py"\n'
        "  exit 0\n"
        "fi\n"
        'echo "false"\n'
    )
    with tempfile.TemporaryDirectory() as tmp:
      result, outputs, calls = self._run_detect(
          pathlib.Path(tmp),
          env_overrides={
              "BASE_REF": "atwigg/mlperf",
              "PR_HEAD_REPO": "google/tunix",
          },
          gh_body=gh_body,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      self.assertEqual(outputs["run_tpu_tests"], "true")
      self.assertEqual(len(calls), 1)

    with tempfile.TemporaryDirectory() as tmp:
      result, outputs, calls = self._run_detect(
          pathlib.Path(tmp),
          env_overrides={
              "BASE_REF": "atwigg/mlperf",
              "PR_HEAD_REPO": "external/tunix",
          },
          gh_body=gh_body,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      self.assertEqual(outputs["run_tpu_tests"], "false")
      self.assertEqual(len(calls), 2)

  def test_opened_pr_reads_live_label(self):
    for label_present in ("false", "true"):
      with self.subTest(
          label_present=label_present
      ), tempfile.TemporaryDirectory() as tmp:
        gh_body = (
            'if [[ "$*" == *"/pulls/42/files"* ]]; then\n'
            '  echo "tunix/sft/sft.py"\n'
            "  exit 0\n"
            "fi\n"
            f'echo "{label_present}"\n'
        )
        result, outputs, _ = self._run_detect(
            pathlib.Path(tmp),
            env_overrides={"EVENT_ACTION": "opened", "RUN_ATTEMPT": "1"},
            gh_body=gh_body,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(outputs["run_tpu_tests"], label_present)

  def test_synchronize_and_reopened_attempt_1_always_gate_tpu_off(self):
    gh_body = (
        'if [[ "$*" == *"/pulls/42/files"* ]]; then\n'
        '  echo "tunix/sft/sft.py"\n'
        "  exit 0\n"
        "fi\n"
        'echo "true"\n'
    )
    for action in ("synchronize", "reopened"):
      with self.subTest(action=action), tempfile.TemporaryDirectory() as tmp:
        result, outputs, calls = self._run_detect(
            pathlib.Path(tmp),
            env_overrides={"EVENT_ACTION": action, "RUN_ATTEMPT": "1"},
            gh_body=gh_body,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(outputs["run_tpu_tests"], "false")
        self.assertEqual(len(calls), 1)

  def test_synchronize_attempt_2_reads_live_label_and_recency(self):
    for label_present in ("true", "false"):
      with self.subTest(
          label_present=label_present
      ), tempfile.TemporaryDirectory() as tmp:
        gh_body = (
            'if [[ "$*" == *"/pulls/42/files"* ]]; then\n'
            '  echo "tunix/sft/sft.py"\n'
            "  exit 0\n"
            "fi\n"
            'if [[ "$*" == *"/actions/runs/99999"* ]]; then\n'
            '  echo "2026-04-01T12:00:00Z"\n'
            "  exit 0\n"
            "fi\n"
            'if [[ "$*" == *"/issues/42/events"* ]]; then\n'
            '  printf "2026-04-01T11:00:00Z\\n2026-04-01T12:01:00Z\\n"\n'
            "  exit 0\n"
            "fi\n"
            f'echo "{label_present}"\n'
        )
        result, outputs, _ = self._run_detect(
            pathlib.Path(tmp),
            env_overrides={"EVENT_ACTION": "synchronize", "RUN_ATTEMPT": "2"},
            gh_body=gh_body,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(outputs["run_tpu_tests"], label_present)

  def test_synchronize_and_reopened_attempt_2_reject_stale_label_predating_run(
      self,
  ):
    cases = [
        ("synchronize_older_label", "synchronize", "2026-04-01T11:59:59Z\n"),
        ("reopened_older_label", "reopened", "2026-04-01T11:59:59Z\n"),
        ("synchronize_no_events", "synchronize", ""),
    ]
    for name, action, events_output in cases:
      with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
        gh_body = (
            'if [[ "$*" == *"/pulls/42/files"* ]]; then\n'
            '  echo "tunix/sft/sft.py"\n'
            "  exit 0\n"
            "fi\n"
            'if [[ "$*" == *"/actions/runs/99999"* ]]; then\n'
            '  echo "2026-04-01T12:00:00Z"\n'
            "  exit 0\n"
            "fi\n"
            'if [[ "$*" == *"/issues/42/events"* ]]; then\n'
            f'  printf "%s" "{events_output}"\n'
            "  exit 0\n"
            "fi\n"
            'echo "true"\n'
        )
        result, outputs, _ = self._run_detect(
            pathlib.Path(tmp),
            env_overrides={"EVENT_ACTION": action, "RUN_ATTEMPT": "2"},
            gh_body=gh_body,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(outputs["run_tpu_tests"], "false")
        self.assertIn("predates workflow run 99999", result.stdout)

  def test_label_recency_api_errors_fail_closed(self):
    cases = [
        (
            "missing_run_id",
            {"RUN_ID": ""},
            'echo "true"\n',
            "RUN_ID (GITHUB_RUN_ID) is required",
        ),
        (
            "run_api_failure",
            {},
            (
                'if [[ "$*" == *"/actions/runs/99999"* ]]; then exit 1;'
                ' fi\necho "true"\n'
            ),
            "Could not read created_at for workflow run 99999",
        ),
        (
            "events_api_failure",
            {},
            (
                'if [[ "$*" == *"/actions/runs/99999"* ]]; then echo'
                ' "2026-04-01T12:00:00Z"; exit 0; fi\nif [[ "$*" =='
                ' *"/issues/42/events"* ]]; then exit 1; fi\necho "true"\n'
            ),
            "Could not read label events for PR #42",
        ),
    ]
    for name, extra_env, gh_body, expected_error in cases:
      with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
        result, _, _ = self._run_detect(
            pathlib.Path(tmp),
            env_overrides={
                "EVENT_ACTION": "synchronize",
                "RUN_ATTEMPT": "2",
                **extra_env,
            },
            gh_body=gh_body,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(expected_error, result.stdout + result.stderr)

  def test_label_api_failure_fails_closed(self):
    with tempfile.TemporaryDirectory() as tmp:
      result, _, calls = self._run_detect(
          pathlib.Path(tmp),
          env_overrides={"EVENT_ACTION": "opened", "RUN_ATTEMPT": "1"},
          gh_body="exit 1\n",
      )
      self.assertNotEqual(result.returncode, 0)
      self.assertIn("Could not read live labels", result.stdout + result.stderr)
      self.assertEqual(len(calls), 3)

  def test_label_api_transient_retry_succeeds(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      counter = root / "label_attempts.txt"
      gh_body = (
          'if [[ "$*" == *"/pulls/42/files"* ]]; then\n'
          '  echo "tunix/sft/sft.py"\n'
          "  exit 0\n"
          "fi\n"
          f'count=0; [[ -f "{counter}" ]] && count=$(cat "{counter}")\n'
          "count=$((count + 1))\n"
          f'echo "$count" > "{counter}"\n'
          "if (( count == 1 )); then exit 1; fi\n"
          'echo "true"\n'
      )
      result, outputs, _ = self._run_detect(
          root,
          env_overrides={"EVENT_ACTION": "opened", "RUN_ATTEMPT": "1"},
          gh_body=gh_body,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      self.assertEqual(outputs["run_tpu_tests"], "true")

  def test_code_to_docs_rename_via_api_enables_tests(self):
    gh_body = (
        'if [[ "$*" == *"/pulls/42/files?per_page=100"* ]]; then\n'
        '  printf "docs/foo.md\\ttunix/foo.py\\n"\n'
        "  exit 0\n"
        "fi\n"
        'echo "false"\n'
    )
    with tempfile.TemporaryDirectory() as tmp:
      result, outputs, _ = self._run_detect(
          pathlib.Path(tmp),
          env_overrides={},
          gh_body=gh_body,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      self.assertEqual(outputs["run_tests"], "true")
      self.assertIn("tunix/foo.py", result.stdout)

  def test_api_file_cap_counts_objects_before_expanding_renames(self):
    # 6 renamed docs files -> 12 paths after expanding previous_filename,
    # still strictly under MAX_API_FILES=10 so it must NOT fail open.
    gh_body = (
        'if [[ "$*" == *"/pulls/42/files?per_page=100"* ]]; then\n'
        "  for i in 1 2 3 4 5 6; do\n"
        '    printf "docs/new_${i}.md\\tdocs/old_${i}.md\\n"\n'
        "  done\n"
        "  exit 0\n"
        "fi\n"
        'echo "false"\n'
    )
    with tempfile.TemporaryDirectory() as tmp:
      result, outputs, _ = self._run_detect(
          pathlib.Path(tmp),
          env_overrides={"MAX_API_FILES": "10"},
          gh_body=gh_body,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      self.assertEqual(outputs["run_tests"], "false")
      self.assertIn("GitHub API, PR #42", result.stdout)


class RerunCiForPrTest(unittest.TestCase):

  def _run_rerun(
      self,
      root: pathlib.Path,
      *,
      env_overrides: dict[str, str],
      gh_body: str,
  ) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    bin_dir = root / "bin"
    bin_dir.mkdir(exist_ok=True)
    calls_log = root / "calls.log"
    _write_tool_stub(bin_dir, "gh", calls_log, gh_body)

    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(root),
        "GITHUB_REPOSITORY": "google/tunix",
        "HEAD_SHA": _SHA_A,
        "PR_NUMBER": "99",
        "POLL_INTERVAL_SECONDS": "0",
        "FIND_RUN_ATTEMPTS": "2",
        "CANCEL_WAIT_ATTEMPTS": "4",
        "FORCE_CANCEL_AFTER_ATTEMPT": "3",
        "RERUN_ATTEMPTS": "2",
        **env_overrides,
    }
    result = subprocess.run(
        ["bash", str(_RERUN_SCRIPT)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, _read_calls(calls_log)

  def test_invalid_inputs_exit_nonzero(self):
    for override in (
        {"GITHUB_REPOSITORY": "bad_repo"},
        {"HEAD_SHA": "shortsha"},
        {"PR_NUMBER": "not-a-number"},
    ):
      with self.subTest(
          override=override
      ), tempfile.TemporaryDirectory() as tmp:
        result, calls = self._run_rerun(
            pathlib.Path(tmp),
            env_overrides=override,
            gh_body="exit 0\n",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])

  def test_closed_or_superseded_pr_exits_zero_without_rerun(self):
    for state, sha in (("closed", _SHA_A), ("open", _SHA_B)):
      with self.subTest(
          state=state, sha=sha
      ), tempfile.TemporaryDirectory() as tmp:
        gh_body = f'printf "%s\\t%s\\n" "{state}" "{sha}"\n'
        result, calls = self._run_rerun(
            pathlib.Path(tmp),
            env_overrides={},
            gh_body=gh_body,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(len(calls), 1)
        self.assertFalse(any("/rerun" in " ".join(c) for c in calls))

  def test_no_run_found_exits_zero(self):
    gh_body = (
        'if [[ "$*" == *"/pulls/99"* ]]; then\n'
        f'  printf "open\\t%s\\n" "{_SHA_A}"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
      result, calls = self._run_rerun(
          pathlib.Path(tmp),
          env_overrides={},
          gh_body=gh_body,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      self.assertIn("nothing to re-run", result.stdout)
      self.assertFalse(any("/rerun" in " ".join(c) for c in calls))

  def test_action_required_skips_rerun(self):
    for status, conclusion in (
        ("action_required", "none"),
        ("completed", "action_required"),
    ):
      with self.subTest(
          status=status, conclusion=conclusion
      ), tempfile.TemporaryDirectory() as tmp:
        gh_body = (
            'if [[ "$*" == *"/pulls/99"* ]]; then\n'
            f'  printf "open\\t%s\\n" "{_SHA_A}"\n'
            "  exit 0\n"
            "fi\n"
            f'printf "777\\t{status}\\t{conclusion}\\n"\n'
        )
        result, calls = self._run_rerun(
            pathlib.Path(tmp),
            env_overrides={},
            gh_body=gh_body,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("action_required", result.stdout)
        self.assertFalse(any("/rerun" in " ".join(c) for c in calls))

  def test_completed_run_triggers_rerun(self):
    gh_body = (
        'if [[ "$*" == *"/pulls/99"* ]]; then\n'
        f'  printf "open\\t%s\\n" "{_SHA_A}"\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "$*" == *"build_and_test_tunix.yml/runs"* ]]; then\n'
        '  printf "12345\\tcompleted\\tfailure\\n"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
      result, calls = self._run_rerun(
          pathlib.Path(tmp),
          env_overrides={},
          gh_body=gh_body,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      joined = [" ".join(c) for c in calls]
      self.assertTrue(any("actions/runs/12345/rerun" in c for c in joined))
      self.assertEqual(sum("/pulls/99" in c for c in joined), 2)

  def test_head_sha_drift_before_rerun_skips_rerun(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      pr_checks = root / "pr_checks.txt"
      gh_body = (
          'if [[ "$*" == *"/pulls/99"* ]]; then\n'
          f'  n=0; [[ -f "{pr_checks}" ]] && n=$(cat "{pr_checks}")\n'
          "  n=$((n + 1))\n"
          f'  echo "$n" > "{pr_checks}"\n'
          "  if (( n == 1 )); then\n"
          f'    printf "open\\t%s\\n" "{_SHA_A}"\n'
          "  else\n"
          f'    printf "open\\t%s\\n" "{_SHA_B}"\n'
          "  fi\n"
          "  exit 0\n"
          "fi\n"
          'if [[ "$*" == *"build_and_test_tunix.yml/runs"* ]]; then\n'
          '  printf "12345\\tcompleted\\tfailure\\n"\n'
          "  exit 0\n"
          "fi\n"
          "exit 99\n"
      )
      result, calls = self._run_rerun(
          root,
          env_overrides={},
          gh_body=gh_body,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      joined = [" ".join(c) for c in calls]
      self.assertEqual(sum("/pulls/99" in c for c in joined), 2)
      self.assertFalse(any("/rerun" in c for c in joined))

  def test_cancel_and_force_cancel_errors_are_logged(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      gh_body = (
          'if [[ "$*" == *"/pulls/99"* ]]; then\n'
          f'  printf "open\\t%s\\n" "{_SHA_A}"\n'
          "  exit 0\n"
          "fi\n"
          'if [[ "$*" == *"build_and_test_tunix.yml/runs"* ]]; then\n'
          '  printf "555\\tin_progress\\tnone\\n"\n'
          "  exit 0\n"
          "fi\n"
          'if [[ "$*" == *"runs/555/cancel"* ]]; then\n'
          '  echo "gh: Forbidden cancel (HTTP 403)" >&2\n'
          "  exit 1\n"
          "fi\n"
          'if [[ "$*" == *"runs/555/force-cancel"* ]]; then\n'
          '  echo "gh: Forbidden force-cancel (HTTP 403)" >&2\n'
          "  exit 1\n"
          "fi\n"
          'if [[ "$*" == *"actions/runs/555"* ]]; then\n'
          '  printf "in_progress\\tnone\\n"\n'
          "  exit 0\n"
          "fi\n"
          "exit 1\n"
      )
      result, _ = self._run_rerun(
          root,
          env_overrides={},
          gh_body=gh_body,
      )
      self.assertNotEqual(result.returncode, 0)
      self.assertIn("Forbidden cancel (HTTP 403)", result.stdout)
      self.assertIn("Forbidden force-cancel (HTTP 403)", result.stdout)

  def test_in_progress_run_cancels_escalates_and_reruns(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      polls = root / "polls.txt"
      gh_body = (
          'if [[ "$*" == *"/pulls/99"* ]]; then\n'
          f'  printf "open\\t%s\\n" "{_SHA_A}"\n'
          "  exit 0\n"
          "fi\n"
          'if [[ "$*" == *"build_and_test_tunix.yml/runs"* ]]; then\n'
          '  printf "555\\tin_progress\\tnone\\n"\n'
          "  exit 0\n"
          "fi\n"
          'if [[ "$*" == *"runs/555/cancel"* || '
          '"$*" == *"runs/555/force-cancel"* || '
          '"$*" == *"runs/555/rerun"* ]]; then\n'
          "  exit 0\n"
          "fi\n"
          'if [[ "$*" == *"actions/runs/555"* ]]; then\n'
          f'  n=0; [[ -f "{polls}" ]] && n=$(cat "{polls}")\n'
          "  n=$((n + 1))\n"
          f'  echo "$n" > "{polls}"\n'
          "  if (( n < 3 )); then\n"
          '    printf "in_progress\\tnone\\n"\n'
          "  else\n"
          '    printf "completed\\tcancelled\\n"\n'
          "  fi\n"
          "  exit 0\n"
          "fi\n"
          "exit 1\n"
      )
      result, calls = self._run_rerun(
          root,
          env_overrides={},
          gh_body=gh_body,
      )
      self.assertEqual(result.returncode, 0, msg=result.stderr)
      joined = [" ".join(c) for c in calls]
      self.assertTrue(any("runs/555/cancel" in c for c in joined))
      self.assertTrue(any("runs/555/force-cancel" in c for c in joined))
      self.assertTrue(any("runs/555/rerun" in c for c in joined))
      self.assertEqual(sum("/pulls/99" in c for c in joined), 2)

  def test_over_30_days_error_exits_with_actionable_message(self):
    gh_body = (
        'if [[ "$*" == *"/pulls/99"* ]]; then\n'
        f'  printf "open\\t%s\\n" "{_SHA_A}"\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "$*" == *"build_and_test_tunix.yml/runs"* ]]; then\n'
        '  printf "888\\tcompleted\\tfailure\\n"\n'
        "  exit 0\n"
        "fi\n"
        'echo "This workflow run was created over a month ago" >&2\n'
        "exit 1\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
      result, _ = self._run_rerun(
          pathlib.Path(tmp),
          env_overrides={},
          gh_body=gh_body,
      )
      self.assertNotEqual(result.returncode, 0)
      self.assertIn("over 30 days old", result.stdout + result.stderr)


class WorkflowStructureTest(unittest.TestCase):

  def _load_yaml(self, path: pathlib.Path) -> dict[object, object]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    self.assertIsInstance(data, dict)
    return data

  def test_build_and_test_workflow_structure_and_gate_logic(self):
    wf = self._load_yaml(_BUILD_WORKFLOW)
    on_cfg = wf[True] if True in wf else wf["on"]
    assert isinstance(on_cfg, dict)
    pr_cfg = on_cfg["pull_request"]
    assert isinstance(pr_cfg, dict)
    self.assertNotIn("paths-ignore", pr_cfg)
    self.assertEqual(pr_cfg["types"], ["opened", "synchronize", "reopened"])

    jobs = wf["jobs"]
    assert isinstance(jobs, dict)
    detect = jobs["detect_changes"]
    assert isinstance(detect, dict)
    self.assertEqual(
        detect["permissions"],
        {
            "contents": "read",
            "pull-requests": "read",
            "issues": "read",
            "actions": "read",
        },
    )
    detect_steps = detect["steps"]
    assert isinstance(detect_steps, list)
    detect_checkout = detect_steps[0]
    self.assertEqual(
        detect_checkout["with"]["sparse-checkout"], ".github/scripts"
    )
    self.assertFalse(detect_checkout["with"]["persist-credentials"])

    build = jobs["build_tunix_package"]
    assert isinstance(build, dict)
    self.assertEqual(
        build["if"],
        "${{ !cancelled() && needs.detect_changes.result == 'success' &&"
        " needs.detect_changes.outputs.run_tests == 'true' }}",
    )

    cpu = jobs["tunix_cpu_unit_tests"]
    assert isinstance(cpu, dict)
    self.assertEqual(
        cpu["if"],
        "${{ !cancelled() && needs.detect_changes.outputs.run_tests == 'true'"
        " && needs.build_tunix_package.result == 'success' }}",
    )

    tpu = jobs["tunix_tpu_unit_tests"]
    assert isinstance(tpu, dict)
    self.assertEqual(
        tpu["if"],
        "${{ !cancelled() && needs.detect_changes.outputs.run_tests == 'true'"
        " && needs.detect_changes.outputs.run_tpu_tests == 'true' &&"
        " needs.build_tunix_package.result == 'success' }}",
    )

    gate = jobs["all_tests_passed"]
    assert isinstance(gate, dict)
    self.assertEqual(gate["name"], "All Required Tests Passed")
    self.assertEqual(gate["if"], "always()")
    self.assertEqual(
        gate["needs"],
        [
            "detect_changes",
            "build_tunix_package",
            "tunix_cpu_unit_tests",
            "tunix_tpu_unit_tests",
        ],
    )

    notify = jobs["notify_failure"]
    assert isinstance(notify, dict)
    self.assertEqual(notify["needs"], ["all_tests_passed"])
    self.assertIn("github.event_name == 'schedule'", str(notify["if"]))

    gate_steps = gate["steps"]
    assert isinstance(gate_steps, list)
    gate_script = str(gate_steps[0]["run"])

    scenarios = [
        (
            "docs_only_pass",
            {
                "DETECT_RESULT": "success",
                "BUILD_RESULT": "skipped",
                "CPU_RESULT": "skipped",
                "TPU_RESULT": "skipped",
                "RUN_TESTS": "false",
                "RUN_TPU_TESTS": "false",
            },
            0,
        ),
        (
            "full_code_pass",
            {
                "DETECT_RESULT": "success",
                "BUILD_RESULT": "success",
                "CPU_RESULT": "success",
                "TPU_RESULT": "success",
                "RUN_TESTS": "true",
                "RUN_TPU_TESTS": "true",
            },
            0,
        ),
        (
            "tpu_gated_fails_closed",
            {
                "DETECT_RESULT": "success",
                "BUILD_RESULT": "success",
                "CPU_RESULT": "success",
                "TPU_RESULT": "skipped",
                "RUN_TESTS": "true",
                "RUN_TPU_TESTS": "false",
            },
            1,
        ),
        (
            "cpu_failure_fails",
            {
                "DETECT_RESULT": "success",
                "BUILD_RESULT": "success",
                "CPU_RESULT": "failure",
                "TPU_RESULT": "success",
                "RUN_TESTS": "true",
                "RUN_TPU_TESTS": "true",
            },
            1,
        ),
        (
            "tpu_failure_fails",
            {
                "DETECT_RESULT": "success",
                "BUILD_RESULT": "success",
                "CPU_RESULT": "success",
                "TPU_RESULT": "failure",
                "RUN_TESTS": "true",
                "RUN_TPU_TESTS": "true",
            },
            1,
        ),
        (
            "cancelled_build_fails",
            {
                "DETECT_RESULT": "success",
                "BUILD_RESULT": "cancelled",
                "CPU_RESULT": "skipped",
                "TPU_RESULT": "skipped",
                "RUN_TESTS": "true",
                "RUN_TPU_TESTS": "true",
            },
            1,
        ),
        (
            "cancelled_detect_fails",
            {
                "DETECT_RESULT": "cancelled",
                "BUILD_RESULT": "skipped",
                "CPU_RESULT": "skipped",
                "TPU_RESULT": "skipped",
                "RUN_TESTS": "",
                "RUN_TPU_TESTS": "",
            },
            1,
        ),
        (
            "docs_only_with_run_tpu_true_passes",
            {
                "DETECT_RESULT": "success",
                "BUILD_RESULT": "skipped",
                "CPU_RESULT": "skipped",
                "TPU_RESULT": "skipped",
                "RUN_TESTS": "false",
                "RUN_TPU_TESTS": "true",
            },
            0,
        ),
        (
            "detect_failure_fails",
            {
                "DETECT_RESULT": "failure",
                "BUILD_RESULT": "skipped",
                "CPU_RESULT": "skipped",
                "TPU_RESULT": "skipped",
                "RUN_TESTS": "",
                "RUN_TPU_TESTS": "",
            },
            1,
        ),
        (
            "unexpected_run_tests_fails",
            {
                "DETECT_RESULT": "success",
                "BUILD_RESULT": "skipped",
                "CPU_RESULT": "skipped",
                "TPU_RESULT": "skipped",
                "RUN_TESTS": "maybe",
                "RUN_TPU_TESTS": "false",
            },
            1,
        ),
    ]
    for name, env_vars, expected_rc in scenarios:
      with self.subTest(scenario=name):
        proc = subprocess.run(
            ["bash", "-c", gate_script],
            env={"PATH": os.environ["PATH"], **env_vars},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            expected_rc,
            msg=f"{name}: stdout={proc.stdout} stderr={proc.stderr}",
        )

  def test_ci_label_trigger_workflow_structure(self):
    wf = self._load_yaml(_LABEL_WORKFLOW)
    self.assertEqual(wf["permissions"], {})

    on_cfg = wf[True] if True in wf else wf["on"]
    assert isinstance(on_cfg, dict)
    prt = on_cfg["pull_request_target"]
    assert isinstance(prt, dict)
    self.assertEqual(prt["types"], ["labeled", "synchronize", "reopened"])

    jobs = wf["jobs"]
    assert isinstance(jobs, dict)
    trigger = jobs["trigger_ci_on_ready_to_submit"]
    assert isinstance(trigger, dict)
    self.assertEqual(
        trigger["if"],
        "${{ github.event.action == 'labeled' &&"
        " github.event.pull_request.state == 'open' &&"
        " github.event.label.name == 'ready-to-submit' }}",
    )
    steps = trigger["steps"]
    assert isinstance(steps, list)
    checkout = steps[0]
    self.assertRegex(
        str(checkout["uses"]),
        r"^actions/checkout@[0-9a-f]{40}$",
    )
    self.assertEqual(checkout["with"]["sparse-checkout"], ".github/scripts")
    self.assertFalse(checkout["with"]["persist-credentials"])
    self.assertIn("rerun_ci_for_pr.sh", str(steps[1]["run"]))

    clear = jobs["clear_stale_ready_to_submit"]
    assert isinstance(clear, dict)
    self.assertEqual(clear["permissions"], {"pull-requests": "write"})
    self.assertEqual(
        clear["if"],
        "${{ (github.event.action == 'synchronize' || github.event.action =="
        " 'reopened') && github.event.pull_request.user.login !="
        " 'copybara-service[bot]' &&"
        " contains(github.event.pull_request.labels.*.name,"
        " 'ready-to-submit') }}",
    )
    clear_steps = clear["steps"]
    assert isinstance(clear_steps, list)
    self.assertEqual(
        clear_steps[0]["env"],
        {
            "GH_TOKEN": "${{ github.token }}",
            "PR_NUMBER": "${{ github.event.pull_request.number }}",
            "HEAD_SHA": "${{ github.event.pull_request.head.sha }}",
        },
    )

  def _run_clear_stale_step(
      self,
      root: pathlib.Path,
      gh_body: str,
      env_overrides: dict[str, str] | None = None,
  ) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    wf = self._load_yaml(_LABEL_WORKFLOW)
    jobs = wf["jobs"]
    assert isinstance(jobs, dict)
    clear = jobs["clear_stale_ready_to_submit"]
    assert isinstance(clear, dict)
    steps = clear["steps"]
    assert isinstance(steps, list)
    clear_script = str(steps[0]["run"])

    bin_dir = root / "bin"
    bin_dir.mkdir(exist_ok=True)
    calls_log = root / "calls.log"
    _write_tool_stub(bin_dir, "gh", calls_log, gh_body)

    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(root),
        "GITHUB_REPOSITORY": "google/tunix",
        "PR_NUMBER": "42",
        "HEAD_SHA": _SHA_A,
        "API_RETRY_SLEEP_SECONDS": "0",
        **(env_overrides or {}),
    }
    proc = subprocess.run(
        ["bash", "-c", clear_script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc, _read_calls(calls_log)

  def test_clear_stale_label_skips_delete_when_head_sha_moved(self):
    gh_body = (
        'if [[ "$*" == *"/pulls/42"* ]]; then\n'
        f'  echo "{_SHA_B}"\n'
        "  exit 0\n"
        "fi\n"
        "exit 99\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
      proc, calls = self._run_clear_stale_step(pathlib.Path(tmp), gh_body)
      self.assertEqual(proc.returncode, 0, msg=proc.stderr)
      self.assertIn("skipping stale label removal", proc.stdout)
      self.assertEqual(len(calls), 1)
      self.assertFalse(any("DELETE" in c for c in calls))

  def test_clear_stale_label_http_404_succeeds_without_retry(self):
    gh_body = (
        'if [[ "$*" == *"/pulls/42"* ]]; then\n'
        f'  echo "{_SHA_A}"\n'
        "  exit 0\n"
        "fi\n"
        'echo "gh: Label does not exist (HTTP 404)" >&2\n'
        "exit 1\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
      proc, calls = self._run_clear_stale_step(pathlib.Path(tmp), gh_body)
      self.assertEqual(proc.returncode, 0, msg=proc.stderr)
      self.assertIn("ignoring HTTP 404", proc.stdout)
      self.assertEqual(sum("DELETE" in c for c in calls), 1)

  def test_clear_stale_label_transient_500_retries_and_succeeds(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      counter = root / "attempts.txt"
      gh_body = (
          'if [[ "$*" == *"/pulls/42"* ]]; then\n'
          f'  echo "{_SHA_A}"\n'
          "  exit 0\n"
          "fi\n"
          f'n=0; [[ -f "{counter}" ]] && n=$(cat "{counter}")\n'
          "n=$((n + 1))\n"
          f'echo "$n" > "{counter}"\n'
          "if (( n == 1 )); then\n"
          '  echo "gh: Internal Server Error (HTTP 500)" >&2\n'
          "  exit 1\n"
          "fi\n"
          "exit 0\n"
      )
      proc, calls = self._run_clear_stale_step(root, gh_body)
      self.assertEqual(proc.returncode, 0, msg=proc.stderr)
      self.assertIn("Removed stale 'ready-to-submit' label", proc.stdout)
      self.assertEqual(sum("DELETE" in c for c in calls), 2)

  def test_clear_stale_label_persistent_403_and_500_fail(self):
    for status in ("403", "500"):
      with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
        gh_body = (
            'if [[ "$*" == *"/pulls/42"* ]]; then\n'
            f'  echo "{_SHA_A}"\n'
            "  exit 0\n"
            "fi\n"
            f'echo "gh: Request failed (HTTP {status})" >&2\n'
            "exit 1\n"
        )
        proc, calls = self._run_clear_stale_step(pathlib.Path(tmp), gh_body)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(sum("DELETE" in c for c in calls), 3)

  def test_clear_stale_label_non_404_with_404_in_body_fails(self):
    gh_body = (
        'if [[ "$*" == *"/pulls/42"* ]]; then\n'
        f'  echo "{_SHA_A}"\n'
        "  exit 0\n"
        "fi\n"
        'echo "gh: Server error trace_id=40499 (HTTP 500)" >&2\n'
        "exit 1\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
      proc, calls = self._run_clear_stale_step(pathlib.Path(tmp), gh_body)
      self.assertNotEqual(proc.returncode, 0)
      self.assertEqual(sum("DELETE" in c for c in calls), 3)

  def test_clear_stale_label_invalid_head_sha_or_pr_number_fails_fast(self):
    for override in (
        {"HEAD_SHA": ""},
        {"HEAD_SHA": "not-a-sha"},
        {"PR_NUMBER": ""},
        {"PR_NUMBER": "abc"},
    ):
      with self.subTest(
          override=override
      ), tempfile.TemporaryDirectory() as tmp:
        proc, calls = self._run_clear_stale_step(
            pathlib.Path(tmp),
            gh_body="exit 0\n",
            env_overrides=override,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Invalid PR_NUMBER", proc.stdout + proc.stderr)
        self.assertEqual(calls, [])

  def test_clear_stale_label_head_sha_api_failure_retries_and_fails(self):
    gh_body = (
        'if [[ "$*" == *"/pulls/42"* ]]; then\n'
        '  echo "gh: Bad Gateway (HTTP 502)" >&2\n'
        "  exit 1\n"
        "fi\n"
        "exit 99\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
      proc, calls = self._run_clear_stale_step(pathlib.Path(tmp), gh_body)
      self.assertNotEqual(proc.returncode, 0)
      self.assertIn("failed to read live head SHA", proc.stdout + proc.stderr)
      self.assertEqual(len(calls), 3)
      self.assertFalse(any("DELETE" in c for c in calls))

  def test_clear_stale_label_non_sha_live_head_response_retries_and_fails(self):
    for name, gh_body in (
        ("empty_output", "exit 0\n"),
        (
            "stderr_bleed",
            f'echo "warning: rate limit" >&2\necho "{_SHA_A}"\nexit 0\n',
        ),
    ):
      with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
        proc, calls = self._run_clear_stale_step(pathlib.Path(tmp), gh_body)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(
            "unexpected live head SHA response", proc.stdout + proc.stderr
        )
        self.assertEqual(len(calls), 3)
        self.assertFalse(any("DELETE" in c for c in calls))


if __name__ == "__main__":
  unittest.main()
