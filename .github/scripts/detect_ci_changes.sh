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

# Determines whether CI tests (`run_tests`) and TPU tests (`run_tpu_tests`)
# should execute for the current workflow run, writing outputs to GITHUB_OUTPUT.

set -euo pipefail

EVENT_NAME="${EVENT_NAME:-${GITHUB_EVENT_NAME:-pull_request}}"
EVENT_ACTION="${EVENT_ACTION:-}"
BASE_REF="${BASE_REF:-${GITHUB_BASE_REF:-main}}"
GITHUB_REPOSITORY="${GITHUB_REPOSITORY:-}"
PR_NUMBER="${PR_NUMBER:-}"
PR_AUTHOR="${PR_AUTHOR:-}"
PR_HEAD_REPO="${PR_HEAD_REPO:-}"
RUN_ATTEMPT="${RUN_ATTEMPT:-${GITHUB_RUN_ATTEMPT:-1}}"
RUN_ID="${RUN_ID:-${GITHUB_RUN_ID:-}}"
API_RETRY_SLEEP_SECONDS="${API_RETRY_SLEEP_SECONDS:-5}"
MAX_API_FILES="${MAX_API_FILES:-3000}"

emit_outputs() {
  local run_tests="$1"
  local run_tpu_tests="$2"
  echo "CI gate outputs: run_tests=${run_tests}, run_tpu_tests=${run_tpu_tests}"
  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    {
      echo "run_tests=${run_tests}"
      echo "run_tpu_tests=${run_tpu_tests}"
    } >> "${GITHUB_OUTPUT}"
  else
    echo "run_tests=${run_tests}"
    echo "run_tpu_tests=${run_tpu_tests}"
  fi
}

if [[ "${EVENT_NAME}" != "pull_request" ]]; then
  echo "Non-PR event (${EVENT_NAME}); enabling all tests and TPU tests."
  emit_outputs "true" "true"
  exit 0
fi

# Verifies that the latest `ready-to-submit` labeled event on PR_NUMBER is not
# older than the current workflow run's server-side creation timestamp. This
# prevents a stale label (e.g., if clear_stale_ready_to_submit failed) from
# enabling TPU tests on a later attempt of a synchronize/reopened run.
verify_label_postdates_run() {
  if [[ -z "${RUN_ID}" ]]; then
    echo "::error::RUN_ID (GITHUB_RUN_ID) is required to verify ready-to-submit label recency on ${EVENT_ACTION}."
    exit 1
  fi
  local iso_re='^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$'
  local run_created_at="" attempt
  for attempt in 1 2 3; do
    if run_created_at=$(gh api "repos/${GITHUB_REPOSITORY}/actions/runs/${RUN_ID}" \
      --jq '.created_at // ""') && [[ "${run_created_at}" =~ ${iso_re} ]]; then
      break
    fi
    run_created_at=""
    if (( attempt < 3 )); then
      echo "Warning: attempt ${attempt} to read run ${RUN_ID} created_at failed; retrying."
      sleep "${API_RETRY_SLEEP_SECONDS}"
    fi
  done
  if [[ -z "${run_created_at}" ]]; then
    echo "::error::Could not read created_at for workflow run ${RUN_ID} from GitHub API."
    exit 1
  fi

  local labeled_events="" events_ok="false"
  for attempt in 1 2 3; do
    if labeled_events=$(gh api --paginate "repos/${GITHUB_REPOSITORY}/issues/${PR_NUMBER}/events?per_page=100" \
      --jq '.[] | select(.event == "labeled" and .label.name == "ready-to-submit") | .created_at'); then
      events_ok="true"
      break
    fi
    if (( attempt < 3 )); then
      echo "Warning: attempt ${attempt} to read label events for PR #${PR_NUMBER} failed; retrying."
      sleep "${API_RETRY_SLEEP_SECONDS}"
    fi
  done
  if [[ "${events_ok}" != "true" ]]; then
    echo "::error::Could not read label events for PR #${PR_NUMBER} from GitHub API."
    exit 1
  fi

  local latest_labeled_at="" ts=""
  while IFS= read -r ts; do
    [[ "${ts}" =~ ${iso_re} ]] || continue
    if [[ -z "${latest_labeled_at}" || "${ts}" > "${latest_labeled_at}" ]]; then
      latest_labeled_at="${ts}"
    fi
  done <<< "${labeled_events}"

  if [[ -z "${latest_labeled_at}" || "${latest_labeled_at}" < "${run_created_at}" ]]; then
    echo "PR #${PR_NUMBER}: ready-to-submit label (${latest_labeled_at:-none}) predates workflow run ${RUN_ID} (${run_created_at}); gating TPU tests off."
    RUN_TPU_TESTS="false"
    return 0
  fi

  echo "PR #${PR_NUMBER}: ready-to-submit label (${latest_labeled_at}) postdates workflow run ${RUN_ID} (${run_created_at}); enabling TPU tests."
  RUN_TPU_TESTS="true"
}

# Determine TPU test gating (fail-closed on live label lookup errors).
fetch_ready_to_submit_label() {
  if [[ -z "${GITHUB_REPOSITORY}" || -z "${PR_NUMBER}" ]]; then
    echo "::error::GITHUB_REPOSITORY and PR_NUMBER are required to read live PR labels."
    exit 1
  fi
  if ! command -v gh > /dev/null 2>&1; then
    echo "::error::gh CLI is required to read live labels for PR #${PR_NUMBER}."
    exit 1
  fi
  local has_label="" attempt
  for attempt in 1 2 3; do
    if has_label=$(gh api "repos/${GITHUB_REPOSITORY}/pulls/${PR_NUMBER}" \
      --jq 'any(.labels[]; .name == "ready-to-submit")') &&
      [[ "${has_label}" == "true" || "${has_label}" == "false" ]]; then
      echo "Live PR #${PR_NUMBER} ready-to-submit label: ${has_label}"
      if [[ "${has_label}" == "true" && ("${EVENT_ACTION}" == "synchronize" || "${EVENT_ACTION}" == "reopened") ]]; then
        verify_label_postdates_run
      else
        RUN_TPU_TESTS="${has_label}"
      fi
      return 0
    fi
    if (( attempt < 3 )); then
      echo "Warning: attempt ${attempt} to read live labels for PR #${PR_NUMBER} failed; retrying."
      sleep "${API_RETRY_SLEEP_SECONDS}"
    fi
  done
  echo "::error::Could not read live labels for PR #${PR_NUMBER} from GitHub API."
  exit 1
}

RUN_TPU_TESTS="false"
if [[ "${PR_AUTHOR}" == "copybara-service[bot]" ]]; then
  echo "PR #${PR_NUMBER} authored by copybara-service[bot]; enabling TPU tests."
  RUN_TPU_TESTS="true"
elif [[ "${BASE_REF}" == "atwigg/mlperf" && -n "${GITHUB_REPOSITORY}" && "${PR_HEAD_REPO}" == "${GITHUB_REPOSITORY}" ]]; then
  echo "Same-repo PR #${PR_NUMBER} targeting atwigg/mlperf; enabling TPU tests."
  RUN_TPU_TESTS="true"
elif [[ ("${EVENT_ACTION}" == "synchronize" || "${EVENT_ACTION}" == "reopened") && "${RUN_ATTEMPT}" == "1" ]]; then
  echo "PR #${PR_NUMBER} (${EVENT_ACTION}, attempt 1): gating TPU tests off while stale 'ready-to-submit' label is cleared."
  RUN_TPU_TESTS="false"
else
  fetch_ready_to_submit_label
fi

# Determine changed files via GitHub REST API (fail open if unavailable or capped).
CHANGED_FILES=""
DIFF_SOURCE="GitHub API, PR #${PR_NUMBER:-unknown}"

list_changed_files_via_api() {
  if [[ -z "${PR_NUMBER}" || -z "${GITHUB_REPOSITORY}" ]]; then
    echo "Warning: PR_NUMBER or GITHUB_REPOSITORY is unset; failing open with run_tests=true."
    return 1
  fi
  if ! command -v gh > /dev/null 2>&1; then
    echo "Warning: gh CLI not found; failing open with run_tests=true."
    return 1
  fi
  local api_lines="" api_count=0
  if ! api_lines=$(gh api --paginate "repos/${GITHUB_REPOSITORY}/pulls/${PR_NUMBER}/files?per_page=100" \
    --jq '.[] | "\(.filename)\t\(.previous_filename // "")"'); then
    echo "Warning: GitHub API file listing failed for PR #${PR_NUMBER}; failing open with run_tests=true."
    return 1
  fi
  api_count=$(grep -c . <<< "${api_lines}" || true)
  if (( api_count == 0 )); then
    echo "Warning: GitHub API returned no files for PR #${PR_NUMBER}; failing open with run_tests=true."
    return 1
  fi
  if (( api_count >= MAX_API_FILES )); then
    echo "Warning: GitHub API returned ${api_count} files (cap ${MAX_API_FILES}); failing open with run_tests=true."
    return 1
  fi
  local expanded_files="" current_file="" prev_file=""
  while IFS=$'\t' read -r current_file prev_file; do
    [[ -z "${current_file}" ]] && continue
    expanded_files+="${current_file}"$'\n'
    if [[ -n "${prev_file}" ]]; then
      expanded_files+="${prev_file}"$'\n'
    fi
  done <<< "${api_lines}"
  CHANGED_FILES="${expanded_files}"
  DIFF_SOURCE="GitHub API, PR #${PR_NUMBER}"
}

list_changed_files_via_api || true

IGNORE_PATTERNS=(
  '(^|/).*\.md$'
  '^docs/'
  '^\.github/ISSUE_TEMPLATE/'
  '^\.gemini/'
)

is_ignored_file() {
  local path="$1"
  local pattern
  for pattern in "${IGNORE_PATTERNS[@]}"; do
    if [[ "${path}" =~ ${pattern} ]]; then
      return 0
    fi
  done
  return 1
}

RUN_TESTS="true"
file_count=0
first_non_ignored=""

while IFS= read -r file; do
  [[ -z "${file}" ]] && continue
  file_count=$((file_count + 1))
  if ! is_ignored_file "${file}"; then
    if [[ -z "${first_non_ignored}" ]]; then
      first_non_ignored="${file}"
    fi
  fi
done <<< "${CHANGED_FILES}"

if (( file_count == 0 )); then
  echo "No changed files detected or diff failed (source: ${DIFF_SOURCE}); failing open with run_tests=true."
  RUN_TESTS="true"
elif [[ -z "${first_non_ignored}" ]]; then
  echo "All ${file_count} changed file(s) match non-code ignore patterns (source: ${DIFF_SOURCE}); skipping tests."
  RUN_TESTS="false"
else
  echo "Detected non-ignored file '${first_non_ignored}' among ${file_count} changed file(s) (source: ${DIFF_SOURCE}); enabling tests."
  RUN_TESTS="true"
fi

emit_outputs "${RUN_TESTS}" "${RUN_TPU_TESTS}"
