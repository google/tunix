#!/bin/bash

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

# Cancels any in-progress `Tunix Package Tests` (`build_and_test_tunix.yml`)
# pull_request run on HEAD_SHA and re-runs the newest pull_request run on
# HEAD_SHA so CI picks up live PR labels while keeping check runs attached to
# the PR checks box.

set -euo pipefail

if [[ ! "${GITHUB_REPOSITORY:-}" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] ||
  [[ ! "${HEAD_SHA:-}" =~ ^[0-9a-f]{40}$ ]] ||
  [[ ! "${PR_NUMBER:-}" =~ ^[0-9]+$ ]]; then
  echo "::error::Invalid repository ('${GITHUB_REPOSITORY:-}'), HEAD_SHA ('${HEAD_SHA:-}'), or PR_NUMBER ('${PR_NUMBER:-}')."
  exit 1
fi

POLL_INTERVAL_SECONDS="${POLL_INTERVAL_SECONDS:-5}"
FIND_RUN_ATTEMPTS="${FIND_RUN_ATTEMPTS:-6}"
CANCEL_WAIT_ATTEMPTS="${CANCEL_WAIT_ATTEMPTS:-24}"
FORCE_CANCEL_AFTER_ATTEMPT="${FORCE_CANCEL_AFTER_ATTEMPT:-12}"
RERUN_ATTEMPTS="${RERUN_ATTEMPTS:-5}"

# Exits 0 cleanly if the PR was closed or a newer commit was pushed.
verify_pr_still_matches_head() {
  local pr_meta="" pr_state="" live_head_sha="" attempt
  for attempt in 1 2 3; do
    if pr_meta=$(gh api "repos/${GITHUB_REPOSITORY}/pulls/${PR_NUMBER}" \
      --jq '[.state // "none", .head.sha // "none"] | @tsv') && [[ -n "${pr_meta}" ]]; then
      IFS=$'\t' read -r pr_state live_head_sha <<< "${pr_meta}"
      if [[ "${pr_state}" != "open" || "${live_head_sha}" != "${HEAD_SHA}" ]]; then
        echo "PR #${PR_NUMBER} state='${pr_state}' head='${live_head_sha}' no longer matches open ${HEAD_SHA}; skipping CI re-run."
        exit 0
      fi
      return 0
    fi
    if (( attempt < 3 )); then
      sleep "${POLL_INTERVAL_SECONDS}"
    fi
  done
  echo "::error::Could not read live state for PR #${PR_NUMBER} from GitHub API."
  exit 1
}

find_latest_pr_run() {
  gh api \
    "repos/${GITHUB_REPOSITORY}/actions/workflows/build_and_test_tunix.yml/runs?head_sha=${HEAD_SHA}&event=pull_request&per_page=100" \
    --jq '.workflow_runs | max_by(.id) | select(. != null) | [.id, .status // "none", .conclusion // "none"] | @tsv'
}

verify_pr_still_matches_head

latest_run=""
api_ok="false"
for (( attempt = 1; attempt <= FIND_RUN_ATTEMPTS; attempt++ )); do
  if latest_run=$(find_latest_pr_run); then
    api_ok="true"
    if [[ -n "${latest_run}" ]]; then
      break
    fi
  fi
  if (( attempt < FIND_RUN_ATTEMPTS )); then
    sleep "${POLL_INTERVAL_SECONDS}"
  fi
done

if [[ "${api_ok}" != "true" ]]; then
  echo "::error::Could not list 'Tunix Package Tests' runs for commit ${HEAD_SHA} on PR #${PR_NUMBER}."
  exit 1
fi

if [[ -z "${latest_run}" ]]; then
  echo "No 'Tunix Package Tests' pull_request run found for commit ${HEAD_SHA} on PR #${PR_NUMBER}; nothing to re-run."
  exit 0
fi

IFS=$'\t' read -r run_id run_status run_conclusion <<< "${latest_run}"

# Preserve GitHub's fork approval gate on first-time external contributors.
if [[ "${run_status}" == "action_required" || "${run_conclusion}" == "action_required" ]]; then
  echo "Run ${run_id} on PR #${PR_NUMBER} is awaiting maintainer approval (action_required); skipping automatic re-run."
  exit 0
fi

if [[ "${run_status}" != "completed" ]]; then
  echo "Run ${run_id} on PR #${PR_NUMBER} is currently '${run_status}'; cancelling before re-run."
  cancel_sent="false"
  force_cancel_sent="false"
  for (( attempt = 1; attempt <= CANCEL_WAIT_ATTEMPTS; attempt++ )); do
    if (( attempt >= FORCE_CANCEL_AFTER_ATTEMPT )) && [[ "${force_cancel_sent}" == "false" ]]; then
      echo "Run ${run_id} is still '${run_status}'; escalating to force-cancel."
      if cancel_err=$(gh api -X POST "repos/${GITHUB_REPOSITORY}/actions/runs/${run_id}/force-cancel" --silent 2>&1); then
        force_cancel_sent="true"
      else
        echo "Warning: force-cancel request for run ${run_id} failed: ${cancel_err}"
      fi
    elif (( attempt < FORCE_CANCEL_AFTER_ATTEMPT )) && [[ "${cancel_sent}" == "false" ]]; then
      if cancel_err=$(gh api -X POST "repos/${GITHUB_REPOSITORY}/actions/runs/${run_id}/cancel" --silent 2>&1); then
        cancel_sent="true"
      else
        echo "Warning: cancel request for run ${run_id} failed: ${cancel_err}"
      fi
    fi
    sleep "${POLL_INTERVAL_SECONDS}"
    if state_line=$(gh api "repos/${GITHUB_REPOSITORY}/actions/runs/${run_id}" \
      --jq '[.status // "none", .conclusion // "none"] | @tsv') && [[ -n "${state_line}" ]]; then
      IFS=$'\t' read -r run_status run_conclusion <<< "${state_line}"
      if [[ "${run_status}" == "completed" ]]; then
        break
      fi
    else
      echo "Warning: poll attempt ${attempt} for run ${run_id} failed; continuing."
    fi
  done

  if [[ "${run_status}" != "completed" ]]; then
    echo "::error::Timed out waiting for run ${run_id} to stop before re-running (status: '${run_status}')."
    exit 1
  fi
fi

output=""
for (( attempt = 1; attempt <= RERUN_ATTEMPTS; attempt++ )); do
  verify_pr_still_matches_head
  if output=$(gh api -X POST "repos/${GITHUB_REPOSITORY}/actions/runs/${run_id}/rerun" --silent 2>&1); then
    echo "Triggered re-run of 'Tunix Package Tests' run ${run_id} for PR #${PR_NUMBER}."
    exit 0
  fi
  if [[ "${output,,}" == *"over a month ago"* ]]; then
    echo "::error::Run ${run_id} is over 30 days old and can no longer be re-run by GitHub. Rebase PR #${PR_NUMBER} onto main (or push an empty commit) to start a fresh CI run."
    exit 1
  fi
  if (( attempt < RERUN_ATTEMPTS )); then
    echo "Attempt ${attempt} to re-run ${run_id} failed (${output}); retrying."
    sleep "$(( attempt * POLL_INTERVAL_SECONDS ))"
  fi
done

echo "::error::Could not re-run 'Tunix Package Tests' run ${run_id}: ${output}"
exit 1
