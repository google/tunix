# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic state handling for the Tunix Gemini pull request review.

Designed to be called by `.github/workflows/gemini_review.yml` (wired in the
follow-up Phase 2 workflow/prompt CL), with these subcommands:

* `prepare` runs before the model. It decides the review mode (`skip`, `full`,
  or `incremental`), deletes pending reviews left behind by cancelled runs, and
  writes the context the prompt reads: `review_mode.json`, `review_delta.md`
  (what changed since the bot's last review), `previous_threads.json` (the
  bot's own unresolved review threads), and `other_findings.json` (the bot's
  other findings, which must not be raised again). If the GitHub API fails,
  explicit requests fall back to a full review without earlier state and
  automatic reviews are skipped.
* `apply` runs after the model. It reads the per-thread verdicts from the
  model's final response and replies to, or resolves, the bot's own threads.
  The model itself never gets reply or resolve tools. It records what it did in
  `apply_result.json`.
* `classify` reads the model step's error output and decides whether the
  failure is transient (HTTP 429 or 503) and worth one retry.
* `before-retry` runs before that retry. It reports whether the failed attempt
  already posted its review (then the retry is skipped, so the review is never
  posted twice), and otherwise deletes the attempt's pending review.
* `telemetry` runs last, whatever happened. It writes one record of the run
  (trigger, mode, delta size, outcome, failure type, inline comments posted,
  verdicts on earlier findings, durations, and the token counts of the last
  model attempt from Gemini CLI's JSON output) to the job summary and to a JSON
  file that the workflow uploads as an artifact. The record holds only counts
  and status values, no code or comment text, because the repository is public.

SECURITY: this script never checks out, builds, or executes pull request code.
It reads the pull request only through the GitHub API (via the `gh` CLI), and
treats all pull request text as untrusted data.

Workflow and prompt contract (to be enforced by the follow-up PR adding
`.github/workflows/gemini_review.yml` and the review prompt):
* `commitID`: the review-posting step must pass `head_sha` from
  `review_mode.json` (when non-empty) so `commit_id == head_sha` dedup targets
  the reviewed commit rather than a newer push.
* Per-PR serialization and step order: the workflow must serialize runs per PR
  with a `concurrency.group` (concurrency waits for a cancelled job to finish
  before starting the queued run), and must run `apply` only after both model
  attempts finish (so `before-retry` never sees `apply`-created reply reviews).
* Non-empty summary body: the prompt must require a non-empty summary review
  body (`bot_reviews` uses non-empty body to distinguish summary reviews from
  empty-body REST thread-reply reviews).
* Environment/output wiring: `apply` reads `GEMINI_RESPONSE`; `telemetry` reads
  `STARTED_AT`, `PREPARED_AT`, `FIRST_OUTCOME`, `FIRST_FAILURE_TYPE`,
  `RETRY_OUTCOME`, `ALREADY_POSTED`, `JOB_STATUS`, `TRIGGER`, `REQUESTED_MODE`,
  `RUN_ID`, and `RUN_ATTEMPT`.

Only the Python standard library and the `gh` CLI are used, so that the script
runs on a stock GitHub runner.
"""

from __future__ import annotations

import argparse
import calendar
from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import time
from typing import Any, TypeGuard, TypedDict
import urllib.parse

# Raw GitHub REST/GraphQL payloads at the external API boundary.
JsonDict = dict[str, Any]


@dataclasses.dataclass(frozen=True, slots=True)
class PullInfo:
  """Validated metadata for a pull request from the GitHub REST API."""

  head_sha: str
  base_ref: str
  author: str | None


@dataclasses.dataclass(frozen=True, slots=True)
class ModeDecision:
  """Pre-diff review mode decision returned by `decide_mode`."""

  mode: str
  reason: str
  cap_reached: bool = False
  previous_sha: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _DeltaResolution:
  """Outcome of comparing the PR diff against the last reviewed commit."""

  mode: str
  reason: str
  delta_text: str
  changed_files: list[ChangedFile]
  delta_lines: int


class DeltaEntry(TypedDict):
  filename: str
  kind: str
  old_patch: str | None
  new_patch: str | None


class ChangedFile(TypedDict):
  filename: str
  kind: str


class NormalizedComments(TypedDict):
  nodes: list[JsonDict]
  total_count: int


class NormalizedThread(TypedDict):
  """Normalized review thread from `THREADS_QUERY` with pending drops."""

  id: str
  is_resolved: bool
  is_outdated: bool
  path: str | None
  line: int | None
  original_line: int | None
  comments: NormalizedComments


class PromptComment(TypedDict):
  author: str | None
  is_bot: bool
  trusted: bool
  created_at: str | None
  body: str


class PromptThread(TypedDict):
  thread_id: str
  path: str | None
  line: int | None
  is_outdated: bool
  omitted_comments: int
  comments: list[PromptComment]


class CompactFinding(TypedDict):
  path: str | None
  line: int | None
  resolved: bool
  finding: str


class ThreadAction(TypedDict):
  thread_id: str
  verdict: str
  reply_to: int
  body: str
  resolve: bool


class ReviewModeFile(TypedDict):
  """Schema of `.gemini/review_mode.json` shared by `prepare` and `telemetry`."""

  mode: str
  reason: str
  head_sha: str
  previous_review_sha: str | None
  changed_files: list[ChangedFile]
  delta_lines: int | None
  prior_review_count: int | None
  previous_thread_count: int | None


class ReviewState(TypedDict):
  mode: str
  reason: str
  head_sha: str
  previous_review_sha: str | None
  changed_files: list[ChangedFile]
  delta_lines: int
  prior_review_count: int | None
  delta_text: str
  threads: list[PromptThread]
  other_findings: list[CompactFinding]


class ApplyResult(TypedDict):
  status: str
  verdict_counts: dict[str, int]
  replies: int
  resolved: int
  failures: int


class TelemetryRecord(TypedDict):
  """Structured counts and status values recorded for one review run."""

  schema_version: int
  repository: str | None
  pull_request: int | None
  run_id: int | None
  run_attempt: int | None
  trigger: str
  requested_mode: str
  mode: str
  mode_reason: str
  head_sha: str
  prior_bot_reviews: int | None
  delta_files: int
  delta_lines: int | None
  earlier_threads: int | None
  outcome: str
  first_attempt: str
  first_failure_type: str
  retried: bool
  retry_attempt: str
  retry_skipped_reason: str
  inline_comments: int | None
  verdicts: dict[str, int]
  thread_replies: int | None
  threads_resolved: int | None
  thread_action_failures: int | None
  apply_status: str
  job_seconds: int | None
  review_seconds: int | None
  tokens: dict[str, int]


MODE_SKIP = "skip"
MODE_FULL = "full"
MODE_INCREMENTAL = "incremental"
_MODE_COMPARE = "compare"

VERDICT_FIXED = "fixed"
VERDICT_STILL_OPEN_UNCHANGED = "still_open_unchanged"
VERDICT_STILL_OPEN_CHANGED = "still_open_changed"
VERDICT_DISPUTED_ACCEPT = "disputed_accept"
VERDICT_DISPUTED_REJECT = "disputed_reject"
VERDICTS = frozenset({
    VERDICT_FIXED,
    VERDICT_STILL_OPEN_UNCHANGED,
    VERDICT_STILL_OPEN_CHANGED,
    VERDICT_DISPUTED_ACCEPT,
    VERDICT_DISPUTED_REJECT,
})

# Hidden markers in the bot's own comments.
CAP_MARKER = "<!-- tunix-review:auto-review-limit -->"
FOLLOWUP_MARKER = "<!-- tunix-review:followup:{verdict} -->"
VERDICTS_TAG = "tunix-review-verdicts"

# Only replies from these participants (or the pull request author) count as a
# dispute of a finding.
TRUSTED_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})

DEFAULT_MAX_AUTO_REVIEWS = 5
# The compare API returns at most 300 files. A diff with exactly 300 files is
# indistinguishable from a truncated one, so it is also treated as incomplete
# (and falls back to a full review).
COMPARE_MAX_FILES = 300
# Above this size, the delta is too large to be useful in incremental mode, so
# a full review runs instead.
MAX_DELTA_CHARS = 200_000
MAX_PREVIOUS_THREADS = 30
# Each thread in the prompt keeps its first comment (the finding) and its most
# recent replies, up to this many in total.
MAX_PROMPT_THREAD_COMMENTS = 6
MAX_RESOLVED_FINDINGS = 30
# Unresolved bot threads beyond MAX_PREVIOUS_THREADS are listed only briefly,
# up to this many.
MAX_OVERFLOW_FINDINGS = 30
MAX_COMMENT_CHARS = 2_000
MAX_RESOLVED_FINDING_CHARS = 300
MAX_REASON_CHARS = 500
NO_DELTA_TEXT = "No incremental delta: this is a full review."

# Files that run-gemini-cli writes for each attempt (the last attempt
# overwrites them).
GEMINI_STDERR_LOG = os.path.join("gemini-artifacts", "stderr.log")
GEMINI_STDOUT_LOG = os.path.join("gemini-artifacts", "stdout.log")
MAX_ERROR_CHARS = 200_000
MAX_STDOUT_CHARS = 10_000_000
GH_API_TIMEOUT_SECONDS = 120

# Failure types of the model step. Only rate limiting and unavailability are
# transient enough to retry.
FAILURE_RATE_LIMITED = "rate_limited"
FAILURE_UNAVAILABLE = "unavailable"
FAILURE_TURN_LIMIT = "turn_limit"
FAILURE_OTHER = "other"
RETRYABLE_FAILURES = frozenset({FAILURE_RATE_LIMITED, FAILURE_UNAVAILABLE})
# Status codes only count next to an HTTP/status/code label (or their reason
# phrase), so that a stray number in a long debug log (a line number, a token
# count) does not make a failure retryable. Status names are case-sensitive.
_FAILURE_PATTERNS = (
    (
        FAILURE_RATE_LIMITED,
        re.compile(
            r"(?i:\b(?:HTTP|code|status)\b[\"':\s=]*429\b|too many"
            r" requests|rate limit exceeded|quota exceeded)"
            r"|\bRESOURCE_EXHAUSTED\b"
        ),
    ),
    (
        FAILURE_UNAVAILABLE,
        re.compile(
            r"(?i:\b(?:HTTP|code|status)\b[\"':\s=]*503\b|service"
            r" unavailable|model is overloaded)|\bUNAVAILABLE\b"
        ),
    ),
    (
        FAILURE_TURN_LIMIT,
        re.compile(r"(?i:max(imum)?[ _]?session[ _]?turns|turn limit)"),
    ),
)

_TOKEN_STAT_KEYS = (
    "requests",
    "prompt",
    "candidates",
    "cached",
    "thoughts",
    "total",
)

THREADS_QUERY = """
query($owner: String!, $repo: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      reviewThreads(first: 100, after: $cursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id
          isResolved
          isOutdated
          path
          line
          originalLine
          root: comments(first: 1) {
            nodes { databaseId state author { login } authorAssociation body createdAt }
          }
          tail: comments(last: 50) {
            totalCount
            nodes { databaseId state author { login } authorAssociation body createdAt }
          }
        }
      }
    }
  }
}
"""

RESOLVE_MUTATION = """
mutation($threadId: ID!) {
  resolveReviewThread(input: {threadId: $threadId}) { thread { id isResolved } }
}
"""


class GitHubError(Exception):
  """Raised when a GitHub API call fails or returns an invalid payload."""


# ------------------------------------------------------------------------------
# GitHub API access (through the `gh` CLI).
# ------------------------------------------------------------------------------


def _is_strict_int(value: object) -> TypeGuard[int]:
  return isinstance(value, int) and not isinstance(value, bool)


def _require_dict_list(data: object, context: str) -> list[JsonDict]:
  """Validates a GitHub API list-of-objects payload or raises `GitHubError`."""
  if data is None:
    return []
  if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
    raise GitHubError(f"Unexpected {context} payload: expected list of objects")
  return data


def gh_api(
    path: str,
    method: str = "GET",
    fields: Mapping[str, object] | None = None,
    paginate: bool = False,
) -> Any:
  """Calls the GitHub REST or GraphQL API with `gh api` and returns JSON.

  Args:
    path: API path, e.g. `repos/o/r/pulls/1`, or `graphql`.
    method: HTTP method.
    fields: Mapping of name to value. Strings are sent with `-f` (raw),
      everything else with `-F` (typed).
    paginate: Whether to follow pagination; the pages of a list response are
      concatenated.

  Returns:
    The decoded JSON response, or None for an empty response body.

  Raises:
    GitHubError: If the CLI fails, returns invalid JSON, or reports GraphQL
      errors.
  """
  cmd = ["gh", "api", "--method", method, path]
  if paginate:
    cmd += ["--paginate", "--slurp"]
  for name, value in (fields or {}).items():
    if value is None:
      continue
    if isinstance(value, str):
      cmd += ["-f", f"{name}={value}"]
    else:
      cmd += ["-F", f"{name}={json.dumps(value)}"]
  try:
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=GH_API_TIMEOUT_SECONDS,
    )
  except (OSError, subprocess.TimeoutExpired) as error:
    raise GitHubError(f"gh api {method} {path} failed: {error}") from error
  if result.returncode != 0:
    stderr = result.stderr.strip()
    raise GitHubError(f"gh api {method} {path} failed: {stderr}")
  if not result.stdout.strip():
    return None
  try:
    data = json.loads(result.stdout)
  except json.JSONDecodeError as error:
    raise GitHubError(
        f"gh api {method} {path} returned invalid JSON: {error}"
    ) from error
  if (
      paginate
      and isinstance(data, list)
      and all(isinstance(page, list) for page in data)
  ):
    data = list(itertools.chain.from_iterable(data))
  if isinstance(data, dict) and data.get("errors"):
    raise GitHubError(f"gh api {path} returned errors: {data['errors']}")
  return data


def fetch_pull(repository: str, number: int) -> PullInfo:
  """Fetches and validates pull request head, base ref, and author."""
  pull = gh_api(f"repos/{repository}/pulls/{number}")
  if not isinstance(pull, dict):
    raise GitHubError(f"Unexpected pull payload for {repository}#{number}")
  head = pull.get("head")
  base = pull.get("base")
  head_sha = head.get("sha") if isinstance(head, dict) else None
  base_ref = base.get("ref") if isinstance(base, dict) else None
  if (
      not isinstance(head_sha, str)
      or not head_sha
      or not isinstance(base_ref, str)
      or not base_ref
  ):
    raise GitHubError(
        f"Pull request payload for {repository}#{number} missing head/base ref"
    )
  user = pull.get("user")
  author = user.get("login") if isinstance(user, dict) else None
  if author is not None and not isinstance(author, str):
    raise GitHubError(
        f"Pull request payload for {repository}#{number} has invalid author"
    )
  return PullInfo(head_sha=head_sha, base_ref=base_ref, author=author)


def fetch_reviews(repository: str, number: int) -> list[JsonDict]:
  """Fetches and validates all review objects on a pull request."""
  data = gh_api(
      f"repos/{repository}/pulls/{number}/reviews?per_page=100",
      paginate=True,
  )
  return _require_dict_list(data, f"reviews for {repository}#{number}")


def fetch_review_threads(
    owner: str, repo: str, number: int
) -> list[NormalizedThread]:
  """Returns all review threads of the pull request, normalized."""
  threads: list[NormalizedThread] = []
  cursor: str | None = None
  while True:
    data = gh_api(
        "graphql",
        method="POST",
        fields={
            "query": THREADS_QUERY,
            "owner": owner,
            "repo": repo,
            "number": number,
            "cursor": cursor,
        },
    )
    try:
      connection = data["data"]["repository"]["pullRequest"]["reviewThreads"]
      raw_nodes = connection["nodes"]
      page_info = connection["pageInfo"]
      has_next = page_info["hasNextPage"]
      end_cursor = page_info["endCursor"]
    except (KeyError, TypeError) as error:
      raise GitHubError(
          "Unexpected GraphQL reviewThreads payload for"
          f" {owner}/{repo}#{number}"
      ) from error
    nodes = _require_dict_list(
        raw_nodes, f"reviewThreads.nodes for {owner}/{repo}#{number}"
    )
    threads.extend(normalize_thread(t) for t in nodes)
    if not has_next:
      return threads
    if not isinstance(end_cursor, str) or not end_cursor:
      raise GitHubError(
          f"GraphQL reviewThreads pagination for {owner}/{repo}#{number}"
          " missing endCursor"
      )
    cursor = end_cursor


def fetch_compare_files(
    repository: str, base_ref: str, sha: str
) -> list[JsonDict] | None:
  """Returns the merge-base diff files for `base_ref...sha`, or None."""
  # Encode slashes as `%2F` (`safe=""`) so branch names such as `a/b` are not
  # split across GitHub's REST path router (which returns HTTP 404).
  encoded_base = urllib.parse.quote(base_ref, safe="")
  encoded_sha = urllib.parse.quote(sha, safe="")
  try:
    # `per_page=1` limits the commit list, which is not used; the files are
    # always returned on the first page.
    data = gh_api(
        f"repos/{repository}/compare/{encoded_base}...{encoded_sha}?per_page=1"
    )
    if not isinstance(data, dict):
      raise GitHubError(
          f"Unexpected compare payload for {base_ref}...{sha}: expected object"
      )
    files = _require_dict_list(
        data.get("files"), f"compare files for {base_ref}...{sha}"
    )
  except GitHubError as error:
    print(f"::warning::Could not compare {base_ref}...{sha}: {error}")
    return None
  if len(files) >= COMPARE_MAX_FILES:
    print(
        f"::notice::{base_ref}...{sha} changes {len(files)} files or more; the"
        " per-file diff may be incomplete."
    )
    return None
  return files


# ------------------------------------------------------------------------------
# Pure helpers (unit tested in gemini_review_state_test.py).
# ------------------------------------------------------------------------------


def _extract_comment_nodes(
    node: Mapping[str, Any], field: str
) -> tuple[list[JsonDict], int | None]:
  """Validates a GraphQL `root`/`tail` comment connection on a thread node."""
  conn = node.get(field)
  if conn is None:
    return [], None
  if not isinstance(conn, Mapping):
    raise GitHubError(f"Unexpected thread {field} payload: expected object")
  nodes = _require_dict_list(conn.get("nodes"), f"thread {field}.nodes")
  raw_total = conn.get("totalCount")
  total = raw_total if _is_strict_int(raw_total) else None
  return nodes, total


def normalize_thread(node: JsonDict) -> NormalizedThread:
  """Merges `root` and `tail` comment connections into `comments`.

  Long threads are fetched as their first comment plus their last comments, so
  that both the finding and the latest replies are always present. Comments in
  between may be missing; `tail.totalCount` is preserved on `comments` so
  callers can report the true omitted count. Unpublished `PENDING` comments are
  dropped so draft reviews from cancelled runs never appear as earlier findings.

  Args:
    node: A review thread node from `THREADS_QUERY`.

  Returns:
    A `NormalizedThread` with `comments: {"nodes": [...], "total_count":
    <int>}`,
    oldest first and without duplicates.

  Raises:
    GitHubError: If the thread `id` or `root`/`tail` comment connections are
      malformed.
  """
  thread_id = node.get("id")
  if not isinstance(thread_id, str) or not thread_id:
    raise GitHubError(f"Review thread missing string id: {thread_id!r}")
  root_nodes, _ = _extract_comment_nodes(node, "root")
  tail_nodes, raw_total = _extract_comment_nodes(node, "tail")
  comments: list[JsonDict] = []
  seen: set[int] = set()
  pending_dropped = 0
  for comment in root_nodes + tail_nodes:
    cid = comment.get("databaseId")
    if _is_strict_int(cid):
      if cid in seen:
        continue
      seen.add(cid)
    if comment.get("state") == "PENDING":
      pending_dropped += 1
      continue
    comments.append(comment)
  total_count = (
      max(raw_total - pending_dropped, len(comments))
      if raw_total is not None
      else len(comments)
  )
  path = node.get("path")
  line = node.get("line")
  original_line = node.get("originalLine")
  return {
      "id": thread_id,
      "is_resolved": bool(node.get("isResolved")),
      "is_outdated": bool(node.get("isOutdated")),
      "path": path if isinstance(path, str) else None,
      "line": line if _is_strict_int(line) else None,
      "original_line": original_line if _is_strict_int(original_line) else None,
      "comments": {"nodes": comments, "total_count": total_count},
  }


def is_same_login(login: str | None, bot_login: str | None) -> bool:
  """Compares logins, ignoring the `[bot]` suffix and case."""
  if not login or not bot_login:
    return False
  return (
      login.removesuffix("[bot]").lower()
      == bot_login.removesuffix("[bot]").lower()
  )


def file_fingerprint(file: Mapping[str, Any]) -> str:
  """Returns a rebase-stable fingerprint of a file's change in a pull request.

  Only the added and removed lines are hashed: hunk headers (line numbers and
  enclosing function context) and surrounding context lines can change when the
  pull request is rebased onto a newer base, even though the change itself did
  not. As a deliberate trade-off for rebase stability, moving the exact same
  `+`/`-` lines to a different hunk or function in the same file without
  altering their order produces the same fingerprint.

  Args:
    file: A file entry from the GitHub compare API.

  Returns:
    A hex digest.
  """
  digest = hashlib.sha256()
  digest.update(
      f"{file.get('status')}\0{file.get('previous_filename') or ''}\0".encode()
  )
  patch = file.get("patch")
  if patch is None:
    # Binary or very large file: GitHub omits the patch, so fall back to the
    # content of the file after the change.
    digest.update(f"blob:{file.get('sha')}".encode())
  else:
    for line in patch.splitlines():
      if line.startswith(("+", "-")):
        digest.update(line.encode())
        digest.update(b"\n")
  return digest.hexdigest()


def compute_delta(
    old_files: Sequence[Mapping[str, Any]],
    new_files: Sequence[Mapping[str, Any]],
) -> list[DeltaEntry]:
  """Returns files whose change differs between two versions of a pull request.

  Args:
    old_files: Compare API file entries at the last reviewed commit.
    new_files: Compare API file entries at the current head.

  Returns:
    A list of `DeltaEntry` dicts sorted by filename.
  """
  old_by_name = {f["filename"]: f for f in old_files}
  new_by_name = {f["filename"]: f for f in new_files}
  delta: list[DeltaEntry] = []
  for filename in sorted(old_by_name.keys() | new_by_name.keys()):
    old = old_by_name.get(filename)
    new = new_by_name.get(filename)
    if old is None:
      kind = "added"
    elif new is None:
      kind = "removed"
    elif file_fingerprint(old) != file_fingerprint(new):
      kind = "changed"
    else:
      continue
    delta.append({
        "filename": filename,
        "kind": kind,
        "old_patch": old.get("patch") if old is not None else None,
        "new_patch": new.get("patch") if new is not None else None,
    })
  return delta


def _escape_untrusted_tags(text: str) -> str:
  """Neutralizes `<untrusted_*>` / `</untrusted_*>` delimiter tags."""
  return re.sub(r"<(/?untrusted_)", r"&lt;\1", text, flags=re.IGNORECASE)


def _code_span(text: str) -> str:
  """Wraps single-line `text` in a CommonMark inline code span."""
  sanitized = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
  longest = max((len(run) for run in re.findall(r"`+", sanitized)), default=0)
  fence = "`" * (longest + 1)
  if sanitized.startswith("`") or sanitized.endswith("`"):
    return f"{fence} {sanitized} {fence}"
  return f"{fence}{sanitized}{fence}"


def _inline_code(text: str) -> str:
  """Wraps untrusted single-line text in a safe Markdown inline code span."""
  return _code_span(_escape_untrusted_tags(text))


def code_fence(text: str) -> str:
  """Returns a backtick fence longer than any backtick run in `text`."""
  longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
  return "`" * max(3, longest + 1)


def render_delta(
    delta: Sequence[DeltaEntry], old_sha: str, new_sha: str
) -> str:
  """Renders the delta as Markdown for the prompt."""
  kind_text = {
      "added": "newly changed by the pull request since the last review",
      "changed": "change modified since the last review",
      "removed": (
          "no longer changed by the pull request (the earlier change was"
          " reverted)"
      ),
  }
  lines = [
      (
          f"Changes since the last review (reviewed commit `{old_sha}`, current"
          f" head `{new_sha}`)."
      ),
      (
          "Each section shows the pull request's diff for the file at the last"
          " review and now."
      ),
      "",
  ]
  for entry in delta:
    safe_name = _inline_code(entry["filename"])
    lines += [f"### {safe_name}: {kind_text[entry['kind']]}", ""]
    for label, patch in (
        ("At the last review", entry["old_patch"]),
        ("Now", entry["new_patch"]),
    ):
      if entry["kind"] == "added" and label == "At the last review":
        continue
      if entry["kind"] == "removed" and label == "Now":
        continue
      text = (
          _escape_untrusted_tags(patch)
          if patch is not None
          else "(diff not available)"
      )
      fence = code_fence(text)
      lines += [f"{label}:", "", f"{fence}diff", text, fence, ""]
  return "\n".join(lines)


def _comment_author(comment: Mapping[str, Any]) -> str | None:
  """Returns the login of a GraphQL review-thread comment author, if present."""
  author = comment.get("author")
  return author.get("login") if isinstance(author, Mapping) else None


def is_trusted_reply(
    comment: Mapping[str, Any], bot_login: str, pr_author: str | None
) -> bool:
  """Returns whether a thread reply may dispute a finding."""
  login = _comment_author(comment)
  if is_same_login(login, bot_login):
    return False
  return (
      is_same_login(login, pr_author)
      or comment.get("authorAssociation") in TRUSTED_ASSOCIATIONS
  )


def summarize_thread(
    thread: NormalizedThread, bot_login: str, pr_author: str | None
) -> PromptThread:
  """Returns the prompt view of a review thread.

  Only the first comment (the finding) and the most recent replies are kept, so
  that one long discussion cannot crowd out the review. `plan_thread_actions`
  checks the fetched root comment and latest 50 replies (from `THREADS_QUERY`).

  Args:
    thread: A normalized review thread node.
    bot_login: The bot's login.
    pr_author: Login of the pull request author.

  Returns:
    A `PromptThread` dict.
  """
  comments_conn = thread["comments"]
  comments = comments_conn["nodes"]
  kept = list(enumerate(comments))
  if len(kept) > MAX_PROMPT_THREAD_COMMENTS:
    recent = MAX_PROMPT_THREAD_COMMENTS - 1
    kept = kept[:1] + kept[-recent:]
  total_count = comments_conn["total_count"]
  return {
      "thread_id": thread["id"],
      "path": thread["path"],
      "line": thread["line"] or thread["original_line"],
      "is_outdated": thread["is_outdated"],
      "omitted_comments": max(total_count, len(comments)) - len(kept),
      "comments": [
          {
              "author": _comment_author(c),
              "is_bot": is_same_login(_comment_author(c), bot_login),
              "trusted": i > 0 and is_trusted_reply(c, bot_login, pr_author),
              "created_at": c.get("createdAt"),
              "body": (c.get("body") or "")[:MAX_COMMENT_CHARS],
          }
          for i, c in kept
      ],
  }


def _started_by_bot(thread: NormalizedThread, bot_login: str) -> bool:
  """Returns whether the bot wrote the first comment of the thread."""
  comments = thread["comments"]["nodes"]
  return bool(comments) and is_same_login(
      _comment_author(comments[0]), bot_login
  )


def select_bot_threads(
    threads: Sequence[NormalizedThread], bot_login: str
) -> list[NormalizedThread]:
  """Returns the unresolved review threads started by the bot, oldest first."""
  return [
      t
      for t in threads
      if not t["is_resolved"] and _started_by_bot(t, bot_login)
  ]


def compact_finding(thread: NormalizedThread) -> CompactFinding:
  """Returns the short prompt view of a bot finding that needs no verdict."""
  return {
      "path": thread["path"],
      "line": thread["line"] or thread["original_line"],
      "resolved": thread["is_resolved"],
      "finding": (thread["comments"]["nodes"][0].get("body") or "")[
          :MAX_RESOLVED_FINDING_CHARS
      ],
  }


def other_bot_findings(
    threads: Sequence[NormalizedThread], bot_login: str
) -> list[CompactFinding]:
  """Returns bot findings omitted from `previous_threads.json`."""
  bot_threads = [t for t in threads if _started_by_bot(t, bot_login)]
  resolved = [t for t in bot_threads if t["is_resolved"]][
      -MAX_RESOLVED_FINDINGS:
  ]
  overflow = select_bot_threads(bot_threads, bot_login)[MAX_PREVIOUS_THREADS:][
      :MAX_OVERFLOW_FINDINGS
  ]
  return [compact_finding(t) for t in resolved + overflow]


def _submitted_bot_reviews(
    reviews: Sequence[JsonDict],
    bot_login: str,
    *,
    include_empty_body: bool,
) -> list[JsonDict]:
  """Returns the bot's submitted reviews, oldest first."""
  submitted = [
      r
      for r in reviews
      if is_same_login((r.get("user") or {}).get("login"), bot_login)
      and r.get("state") != "PENDING"
      and (include_empty_body or bool((r.get("body") or "").strip()))
  ]
  return sorted(submitted, key=lambda r: r.get("submitted_at") or "")


def bot_reviews(reviews: Sequence[JsonDict], bot_login: str) -> list[JsonDict]:
  """Returns the bot's submitted summary reviews, oldest first.

  Replying to a review comment through the REST API creates a separate review
  with an empty body, so reviews with an empty body (the bot's own thread
  follow-ups) are not summary reviews and are ignored. Consequently, an
  empty-body summary review is not recognized; the review prompt must guarantee
  a non-empty summary body.

  Args:
    reviews: Review entries from the GitHub REST API.
    bot_login: The bot's login.

  Returns:
    The bot's submitted reviews with a non-empty body, sorted by submission
    time.
  """
  return _submitted_bot_reviews(reviews, bot_login, include_empty_body=False)


def decide_mode(
    requested_mode: str,
    reviews: Sequence[Mapping[str, Any]],
    head_sha: str,
    max_auto_reviews: int,
) -> ModeDecision:
  """Decides the review mode before looking at diffs."""
  raw_prev_sha = reviews[-1].get("commit_id") if reviews else None
  previous_sha: str | None = (
      raw_prev_sha if isinstance(raw_prev_sha, str) and raw_prev_sha else None
  )
  if requested_mode == MODE_FULL:
    return ModeDecision(
        MODE_FULL, "review explicitly requested", previous_sha=previous_sha
    )
  if max_auto_reviews == 0:
    return ModeDecision(
        MODE_SKIP,
        "automatic reviews are disabled (max_auto_reviews=0)",
        previous_sha=previous_sha,
    )
  if len(reviews) >= max_auto_reviews:
    return ModeDecision(
        MODE_SKIP,
        (
            f"automatic review limit reached ({len(reviews)} >="
            f" {max_auto_reviews} reviews)"
        ),
        cap_reached=True,
        previous_sha=previous_sha,
    )
  if not reviews:
    return ModeDecision(MODE_FULL, "no earlier review")
  if previous_sha is None:
    return ModeDecision(MODE_FULL, "last review has no commit id")
  if previous_sha == head_sha:
    return ModeDecision(
        MODE_SKIP,
        f"head {head_sha} was already reviewed",
        previous_sha=previous_sha,
    )
  return ModeDecision(
      _MODE_COMPARE,
      f"last review was on {previous_sha}",
      previous_sha=previous_sha,
  )


def extract_verdicts(text: str | None) -> list[JsonDict] | None:
  """Extracts the per-thread verdicts from the model's final response."""
  if not text:
    return None
  blocks = re.findall(
      r"```json[ \t]+" + VERDICTS_TAG + r"[ \t]*\n(.*?)\n```",
      text,
      flags=re.DOTALL,
  )
  if not blocks:
    return None
  try:
    data = json.loads(blocks[-1])
  except json.JSONDecodeError:
    return None
  verdicts = data.get("verdicts") if isinstance(data, dict) else None
  if not isinstance(verdicts, list):
    return None
  return [v for v in verdicts if isinstance(v, dict)]


def classify_failure(error_text: str | None) -> str:
  """Classifies the model step's error output."""
  for failure_type, pattern in _FAILURE_PATTERNS:
    if pattern.search(error_text or ""):
      return failure_type
  return FAILURE_OTHER


def count_delta_lines(delta: Sequence[Mapping[str, Any]]) -> int:
  """Returns the count of added/removed lines in current patches of `delta`."""
  total = 0
  for entry in delta:
    for line in (entry.get("new_patch") or "").splitlines():
      if line.startswith(("+", "-")):
        total += 1
  return total


def find_posted_review(
    reviews: Sequence[JsonDict],
    bot_login: str,
    head_sha: str,
    since_epoch: int,
    *,
    include_empty_body: bool,
) -> JsonDict | None:
  """Returns the bot's review submitted at or after `since_epoch`.

  When `head_sha` is empty (e.g., `prepare` fell back on a GitHub API error),
  the `commit_id` filter is skipped because runs are serialized per PR.

  Args:
    reviews: Review entries from the GitHub REST API.
    bot_login: The bot's login.
    head_sha: The commit the run reviewed (or empty if unknown).
    since_epoch: Start of the run, in seconds since the epoch.
    include_empty_body: Whether to include empty-body reviews. Pass `True` only
      before `apply` runs (e.g., `before-retry`), where an empty-body review
      cannot be an `apply` thread reply; pass `False` after `apply` (e.g.,
      `telemetry`) so thread replies are not mistaken for a summary review.
  """
  posted = [
      r
      for r in _submitted_bot_reviews(
          reviews, bot_login, include_empty_body=include_empty_body
      )
      if (not head_sha or r.get("commit_id") == head_sha)
      and _epoch(r.get("submitted_at")) >= since_epoch
  ]
  return posted[-1] if posted else None


def _epoch(timestamp: str | None) -> int:
  """Parses a GitHub `YYYY-MM-DDTHH:MM:SSZ` timestamp, or returns 0."""
  if not timestamp:
    return 0
  try:
    return calendar.timegm(time.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ"))
  except (TypeError, ValueError):
    return 0


def _parse_optional_int(value: str | int | None) -> int | None:
  """Parses an integer from an env string or int, returning None if invalid."""
  if value is None or isinstance(value, bool):
    return None
  try:
    return int(value)
  except (TypeError, ValueError):
    return None


def _classify_run_outcome(
    mode: str,
    posted_review: Mapping[str, Any] | None,
    first: str,
    retry: str,
    job_status: str,
    already_posted: str = "",
) -> str:
  """Classifies the overall review run outcome consistently with the workflow."""
  if mode == MODE_SKIP:
    return "skipped"
  if posted_review is not None or already_posted == "true":
    return "posted"
  if job_status == "cancelled" or "cancelled" in (first, retry):
    return "cancelled"
  if retry == "failure" or (first == "failure" and retry != "success"):
    return "failed"
  return "not_posted"


def build_telemetry(
    env: Mapping[str, str],
    review_mode: ReviewModeFile,
    apply_result: Mapping[str, Any],
    posted_review: Mapping[str, Any] | None,
    inline_comments: int | None,
    now: int,
    tokens: Mapping[str, int] | None = None,
) -> TelemetryRecord:
  """Builds the telemetry record of one review run (counts/statuses only)."""
  first = env.get("FIRST_OUTCOME", "")
  retry = env.get("RETRY_OUTCOME", "")
  already_posted = env.get("ALREADY_POSTED", "")
  mode = review_mode["mode"]
  outcome = _classify_run_outcome(
      mode,
      posted_review,
      first,
      retry,
      env.get("JOB_STATUS", ""),
      already_posted=already_posted,
  )
  started = _parse_optional_int(env.get("STARTED_AT"))
  prepared = _parse_optional_int(env.get("PREPARED_AT"))
  retry_skipped_reasons = {
      "true": "already_posted",
      "unknown": "api_error",
  }
  return {
      "schema_version": 1,
      "repository": env.get("REPOSITORY"),
      "pull_request": _parse_optional_int(env.get("PULL_REQUEST_NUMBER")),
      "run_id": _parse_optional_int(env.get("RUN_ID")),
      "run_attempt": _parse_optional_int(env.get("RUN_ATTEMPT")),
      "trigger": env.get("TRIGGER", ""),
      "requested_mode": env.get("REQUESTED_MODE", ""),
      "mode": mode,
      "mode_reason": review_mode["reason"],
      "head_sha": review_mode["head_sha"],
      "prior_bot_reviews": review_mode["prior_review_count"],
      "delta_files": len(review_mode["changed_files"]),
      "delta_lines": review_mode["delta_lines"],
      "earlier_threads": review_mode["previous_thread_count"],
      "outcome": outcome,
      "first_attempt": first or "skipped",
      "first_failure_type": env.get("FIRST_FAILURE_TYPE", ""),
      "retried": retry not in ("", "skipped"),
      "retry_attempt": retry or "skipped",
      "retry_skipped_reason": retry_skipped_reasons.get(already_posted, ""),
      "inline_comments": inline_comments,
      "verdicts": dict(apply_result.get("verdict_counts", {})),
      "thread_replies": apply_result.get("replies"),
      "threads_resolved": apply_result.get("resolved"),
      "thread_action_failures": apply_result.get("failures"),
      "apply_status": str(apply_result.get("status", "")),
      "job_seconds": now - started if started else None,
      "review_seconds": now - prepared if prepared else None,
      "tokens": dict(tokens) if tokens else {},
  }


def _accumulate_model_tokens(
    totals: dict[str, int], model: Mapping[str, Any]
) -> None:
  """Adds one model's request and token counts into `totals`."""
  api_stats = model.get("api")
  if isinstance(api_stats, Mapping):
    requests = api_stats.get("totalRequests")
    if _is_strict_int(requests):
      totals["requests"] += requests
  token_counts = model.get("tokens")
  if not isinstance(token_counts, Mapping):
    return
  for key, value in token_counts.items():
    if key in totals and _is_strict_int(value):
      totals[key] += value


def gemini_token_stats(stdout_text: str) -> dict[str, int]:
  """Sums the token counts in Gemini CLI's JSON output."""
  try:
    data = json.loads(stdout_text)
  except ValueError:
    return {}
  if not isinstance(data, dict):
    return {}
  stats = data.get("stats")
  models = stats.get("models") if isinstance(stats, dict) else None
  if not isinstance(models, dict) or not models:
    return {}
  totals = {key: 0 for key in _TOKEN_STAT_KEYS}
  for model in models.values():
    if isinstance(model, Mapping):
      _accumulate_model_tokens(totals, model)
  return totals


def render_telemetry_summary(record: Mapping[str, Any]) -> str:
  """Renders the telemetry record as a Markdown table for the job summary."""
  lines = [
      "### Tunix Gemini review run",
      "",
      "| Field | Value |",
      "| --- | --- |",
  ]
  for key, value in record.items():
    if isinstance(value, dict):
      value = ", ".join(f"{k}: {v}" for k, v in sorted(value.items())) or "none"
    text = "" if value is None else " ".join(str(value).split())
    lines.append(f"| {key} | {text.replace('|', '/')} |")
  return "\n".join(lines) + "\n"


def sanitize_reason(reason: object) -> str:
  """Wraps model-written text in an inline code span safe for bot replies.

  Strips HTML comments (and any residual `<!--` openers so a reason can never
  embed a hidden review marker), keeps only the first non-empty line, collapses
  whitespace, truncates before fencing, and wraps the result in a CommonMark
  inline code span. Inside a code span, GitHub Flavored Markdown disables
  links, autolinks, cross-references, mentions, images, HTML, and code fences.

  Args:
    reason: The model-written reason.

  Returns:
    A single-line inline code span, or `""` when no text remains.
  """
  text = re.sub(r"<!--.*?-->", "", str(reason or ""), flags=re.DOTALL)
  while "<!--" in text:
    text = text.replace("<!--", "")
  text = text.strip()
  text = text.splitlines()[0] if text else ""
  text = " ".join(re.sub(r"[\x00-\x1f\x7f]+", " ", text).split())
  if not text:
    return ""
  if len(text) > MAX_REASON_CHARS:
    text = text[: MAX_REASON_CHARS - 1] + "…"
  return _code_span(text)


def _format_followup_body(kind: str, short_sha: str, reason: str) -> str:
  """Formats the human-readable follow-up reply for one verdict kind."""
  suffix = f": {reason}" if reason else "."
  if kind == VERDICT_FIXED:
    return f"Addressed in `{short_sha}`{suffix}"
  if kind == VERDICT_STILL_OPEN_CHANGED:
    return f"Still applies after `{short_sha}`{suffix}"
  if kind == VERDICT_DISPUTED_ACCEPT:
    return f"Thanks, that makes sense{suffix}"
  if kind == VERDICT_DISPUTED_REJECT:
    if reason:
      return (
          f"I still think this applies: {reason} Leaving this open for a human"
          " reviewer to decide."
      )
    return (
        "I still think this applies. Leaving this open for a human reviewer to"
        " decide."
    )
  raise ValueError(f"unknown verdict kind: {kind!r}")


def _has_trusted_reply_after_bot(
    comments: Sequence[JsonDict], bot_login: str, pr_author: str | None
) -> bool:
  """Returns whether a trusted participant replied after the bot's last note."""
  last_bot_idx = max(
      (
          i
          for i, c in enumerate(comments)
          if is_same_login(_comment_author(c), bot_login)
      ),
      default=0,
  )
  return any(
      is_trusted_reply(c, bot_login, pr_author)
      for c in comments[last_bot_idx + 1 :]
  )


def _plan_single_thread_action(
    thread_id: str,
    kind: str,
    raw_reason: object,
    thread: NormalizedThread,
    bot_login: str,
    short_sha: str,
    pr_author: str | None,
) -> ThreadAction | None:
  """Plans the reply/resolve action for one validated unresolved bot thread."""
  comments = thread["comments"]["nodes"]
  if not comments or kind == VERDICT_STILL_OPEN_UNCHANGED:
    return None
  reply_to = comments[0].get("databaseId")
  if not _is_strict_int(reply_to):
    return None
  bot_has_last_word = is_same_login(_comment_author(comments[-1]), bot_login)
  trusted_reply = _has_trusted_reply_after_bot(comments, bot_login, pr_author)
  reject_marker = FOLLOWUP_MARKER.format(verdict=VERDICT_DISPUTED_REJECT)
  already_rejected = any(
      is_same_login(_comment_author(c), bot_login)
      and str(c.get("body", "")).rstrip().endswith(reject_marker)
      for c in comments
  )
  if kind == VERDICT_FIXED:
    resolve = True
  elif kind == VERDICT_STILL_OPEN_CHANGED and not bot_has_last_word:
    resolve = False
  elif kind == VERDICT_DISPUTED_ACCEPT and trusted_reply:
    resolve = True
  elif (
      kind == VERDICT_DISPUTED_REJECT
      and not bot_has_last_word
      and trusted_reply
      and not already_rejected
  ):
    resolve = False
  else:
    return None
  body = _format_followup_body(kind, short_sha, sanitize_reason(raw_reason))
  marker = FOLLOWUP_MARKER.format(verdict=kind)
  return {
      "thread_id": thread_id,
      "verdict": kind,
      "reply_to": reply_to,
      "body": f"{body}\n\n{marker}",
      "resolve": resolve,
  }


def plan_thread_actions(
    verdicts: Sequence[Mapping[str, Any]],
    live_threads: Sequence[NormalizedThread],
    allowed_thread_ids: set[str] | frozenset[str],
    bot_login: str,
    head_sha: str,
    *,
    pr_author: str | None,
) -> list[ThreadAction]:
  """Turns model verdicts into replies and resolutions, enforcing guardrails.

  Guardrails:
  * Only unresolved, bot-started threads present in `allowed_thread_ids` (the
    bot's own threads from `prepare`) are touched, re-checking live ownership
    so human threads and threads resolved by a person are never changed even if
    `previous_threads.json` is altered.
  * At most one reply per thread per run (the first verdict for a thread wins),
    and threads are never reopened.
  * No "still applies" reply while the bot already has the last word in the
    thread.
  * Dispute verdicts apply only after a reply from the pull request author or a
    repository maintainer after the bot's last comment (see `is_trusted_reply`),
    and a `disputed_reject` reply is posted at most once per thread (checking
    only bot-authored trailing markers).

  Args:
    verdicts: Verdict dicts from `extract_verdicts`.
    live_threads: Current review threads (normalized GraphQL nodes).
    allowed_thread_ids: Thread IDs listed in `previous_threads.json`.
    bot_login: The bot's login.
    head_sha: The commit the verdicts refer to.
    pr_author: Login of the pull request author.

  Returns:
    A list of `ThreadAction` dicts.
  """
  live_by_id = {t["id"]: t for t in live_threads}
  short_sha = head_sha[:7]
  seen: set[str] = set()
  actions: list[ThreadAction] = []
  for verdict in verdicts:
    thread_id = verdict.get("thread_id")
    kind = verdict.get("verdict")
    if (
        not isinstance(thread_id, str)
        or not isinstance(kind, str)
        or thread_id in seen
        or thread_id not in allowed_thread_ids
        or kind not in VERDICTS
    ):
      continue
    seen.add(thread_id)
    thread = live_by_id.get(thread_id)
    if (
        thread is None
        or thread["is_resolved"]
        or not _started_by_bot(thread, bot_login)
    ):
      continue
    action = _plan_single_thread_action(
        thread_id,
        kind,
        verdict.get("reason"),
        thread,
        bot_login,
        short_sha,
        pr_author,
    )
    if action is not None:
      actions.append(action)
  return actions


# ------------------------------------------------------------------------------
# Subcommands.
# ------------------------------------------------------------------------------


def write_output(name: str, value: str | int) -> None:
  """Writes a GitHub Actions step output."""
  output_path = os.environ.get("GITHUB_OUTPUT")
  if output_path:
    with open(output_path, "a", encoding="utf-8") as output:
      output.write(f"{name}={value}\n")
  print(f"{name}={value}")


def write_json(path: str, data: object) -> None:
  r"""Writes `data` as indented JSON safe to embed in a Markdown code fence.

  The prompt embeds these files in fixed ```json fences wrapped in XML-like
  `<untrusted_*>` delimiters, and they contain untrusted text (e.g., PR comment
  bodies and file names). Backticks are escaped as `\u0060` and `<` as `\u003c`
  (equivalent JSON) so no string can close the fence or enclosing delimiter tag.

  Args:
    path: Output file path.
    data: JSON-serializable data.
  """
  with open(path, "w", encoding="utf-8") as f:
    encoded = (
        json.dumps(data, indent=2)
        .replace("`", "\\u0060")
        .replace("<", "\\u003c")
    )
    f.write(encoded)
    f.write("\n")


def post_cap_comment_once(
    repository: str, number: int, max_auto_reviews: int, bot_login: str
) -> None:
  """Posts the auto-review limit notice unless the bot already posted one."""
  comments = _require_dict_list(
      gh_api(
          f"repos/{repository}/issues/{number}/comments?per_page=100",
          paginate=True,
      ),
      f"issue comments for {repository}#{number}",
  )
  if any(
      is_same_login((c.get("user") or {}).get("login"), bot_login)
      and str(c.get("body") or "").rstrip().endswith(CAP_MARKER)
      for c in comments
  ):
    return
  body = (
      f"🤖 This pull request reached the limit of {max_auto_reviews} automatic"
      " Tunix reviews, so new pushes will not be reviewed automatically."
      " Comment `@gemini-cli /review` or add the `gemini-review` label to"
      f" request another review.\n\n{CAP_MARKER}"
  )
  gh_api(
      f"repos/{repository}/issues/{number}/comments",
      method="POST",
      fields={"body": body},
  )


def delete_pending_reviews(
    repository: str,
    number: int,
    reviews: Sequence[Mapping[str, Any]],
    bot_login: str,
) -> None:
  """Deletes the bot's pending reviews on the pull request, best effort."""
  for review in reviews:
    if review.get("state") != "PENDING" or not is_same_login(
        (review.get("user") or {}).get("login"), bot_login
    ):
      continue
    review_id = review.get("id")
    if not _is_strict_int(review_id):
      continue
    try:
      gh_api(
          f"repos/{repository}/pulls/{number}/reviews/{review_id}",
          method="DELETE",
      )
      print(f"Deleted stale pending review {review_id}.")
    except GitHubError as error:
      print(
          f"::warning::Could not delete stale pending review {review_id}:"
          f" {error}"
      )


def _resolve_compare_delta(
    repository: str, base_ref: str, previous_sha: str, head_sha: str
) -> _DeltaResolution:
  """Compares `previous_sha` and `head_sha` against `base_ref`."""
  old_files = fetch_compare_files(repository, base_ref, previous_sha)
  new_files = fetch_compare_files(repository, base_ref, head_sha)
  if old_files is None or new_files is None:
    return _DeltaResolution(
        mode=MODE_FULL,
        reason="could not compare with the last reviewed commit",
        delta_text=NO_DELTA_TEXT,
        changed_files=[],
        delta_lines=0,
    )
  delta = compute_delta(old_files, new_files)
  if not delta:
    return _DeltaResolution(
        mode=MODE_SKIP,
        reason=f"the pull request diff is unchanged since {previous_sha}",
        delta_text=NO_DELTA_TEXT,
        changed_files=[],
        delta_lines=0,
    )
  delta_text = render_delta(delta, previous_sha, head_sha)
  changed_files: list[ChangedFile] = [
      {"filename": d["filename"], "kind": d["kind"]} for d in delta
  ]
  delta_lines = count_delta_lines(delta)
  if len(delta_text) > MAX_DELTA_CHARS:
    return _DeltaResolution(
        mode=MODE_FULL,
        reason=(
            f"the delta since {previous_sha} is too large for an incremental"
            " review"
        ),
        delta_text=NO_DELTA_TEXT,
        changed_files=changed_files,
        delta_lines=delta_lines,
    )
  return _DeltaResolution(
      mode=MODE_INCREMENTAL,
      reason=f"{len(delta)} file(s) changed since {previous_sha}",
      delta_text=delta_text,
      changed_files=changed_files,
      delta_lines=delta_lines,
  )


def gather_review_state(args: argparse.Namespace) -> ReviewState:
  """Reads the pull request through the GitHub API and decides the review mode.

  Args:
    args: Parsed `prepare` arguments.

  Returns:
    A `ReviewState` dict.

  Raises:
    GitHubError: If a GitHub API call fails or returns an invalid payload.
  """
  repository: str = args.repository
  owner, repo = repository.split("/", 1)
  number: int = args.pull_number

  pull = fetch_pull(repository, number)
  all_reviews = fetch_reviews(repository, number)
  reviews = bot_reviews(all_reviews, args.bot_login)

  decision = decide_mode(
      args.mode, reviews, pull.head_sha, args.max_auto_reviews
  )
  mode = decision.mode
  reason = decision.reason
  previous_sha = decision.previous_sha
  delta_text = NO_DELTA_TEXT
  changed_files: list[ChangedFile] = []
  delta_lines = 0

  if mode == _MODE_COMPARE:
    if previous_sha is None:
      raise ValueError("decide_mode returned compare without previous_sha")
    resolution = _resolve_compare_delta(
        repository, pull.base_ref, previous_sha, pull.head_sha
    )
    mode = resolution.mode
    reason = resolution.reason
    delta_text = resolution.delta_text
    changed_files = resolution.changed_files
    delta_lines = resolution.delta_lines

  if mode != MODE_SKIP:
    delete_pending_reviews(repository, number, all_reviews, args.bot_login)
  elif decision.cap_reached:
    try:
      post_cap_comment_once(
          repository, number, args.max_auto_reviews, args.bot_login
      )
    except GitHubError as error:
      print(
          "::warning::Could not post the automatic review limit comment:"
          f" {error}"
      )

  # Fetch threads after deleting stale pending reviews (and `normalize_thread`
  # also drops `state == "PENDING"` comments if deletion failed or was skipped).
  all_threads = fetch_review_threads(owner, repo, number)
  open_threads = select_bot_threads(all_threads, args.bot_login)
  threads = open_threads[:MAX_PREVIOUS_THREADS]
  if len(open_threads) > MAX_PREVIOUS_THREADS:
    print(
        f"::notice::{len(open_threads) - MAX_PREVIOUS_THREADS} unresolved bot"
        f" thread(s) beyond the first {MAX_PREVIOUS_THREADS} get no follow-up"
        " in this run."
    )

  return {
      "mode": mode,
      "reason": reason,
      "head_sha": pull.head_sha,
      "previous_review_sha": previous_sha,
      "changed_files": changed_files,
      "delta_lines": delta_lines,
      "prior_review_count": len(reviews),
      "delta_text": delta_text,
      "threads": [
          summarize_thread(t, args.bot_login, pull.author) for t in threads
      ],
      "other_findings": other_bot_findings(all_threads, args.bot_login),
  }


def fallback_review_state(requested_mode: str, error: Exception) -> ReviewState:
  """Returns the degraded review state when `gather_review_state` fails."""
  mode = MODE_FULL if requested_mode == MODE_FULL else MODE_SKIP
  detail = " ".join(str(error).split())
  reason = (
      f"could not read the earlier review state ({type(error).__name__}:"
      f" {detail})"
  )
  if len(reason) > MAX_REASON_CHARS:
    reason = reason[: MAX_REASON_CHARS - 1] + "…"
  return {
      "mode": mode,
      "reason": reason,
      "head_sha": "",
      "previous_review_sha": None,
      "changed_files": [],
      "delta_lines": 0,
      "prior_review_count": None,
      "delta_text": NO_DELTA_TEXT,
      "threads": [],
      "other_findings": [],
  }


def prepare(args: argparse.Namespace) -> None:
  """Decides the review mode and writes the prompt context files."""
  os.makedirs(args.output_dir, exist_ok=True)
  try:
    result = gather_review_state(args)
  except GitHubError as error:
    print(
        "::warning::Could not read the earlier review state, so it is ignored:"
        f" {error}"
    )
    result = fallback_review_state(args.mode, error)

  print(f"Review mode: {result['mode']} ({result['reason']})")
  mode_payload: ReviewModeFile = {
      "mode": result["mode"],
      "reason": result["reason"],
      "head_sha": result["head_sha"],
      "previous_review_sha": result["previous_review_sha"],
      "changed_files": result["changed_files"],
      # For telemetry only; the prompt ignores these.
      "delta_lines": result["delta_lines"],
      "prior_review_count": result["prior_review_count"],
      "previous_thread_count": len(result["threads"]),
  }
  write_json(os.path.join(args.output_dir, "review_mode.json"), mode_payload)
  with open(
      os.path.join(args.output_dir, "review_delta.md"), "w", encoding="utf-8"
  ) as f:
    f.write(result["delta_text"] + "\n")
  write_json(
      os.path.join(args.output_dir, "previous_threads.json"), result["threads"]
  )
  write_json(
      os.path.join(args.output_dir, "other_findings.json"),
      result["other_findings"],
  )
  write_output("mode", result["mode"])
  write_output("head_sha", result["head_sha"])
  write_output("previous_thread_count", len(result["threads"]))
  write_output("prepared_at", int(time.time()))


def apply(args: argparse.Namespace) -> None:
  """Applies per-thread verdicts and writes `apply_result.json`."""
  result = _apply(args)
  write_json(os.path.join(args.output_dir, "apply_result.json"), result)


def _apply(args: argparse.Namespace) -> ApplyResult:
  """Implements `apply` and returns an `ApplyResult`."""
  verdict_counts: dict[str, int] = {}
  replies = 0
  resolved = 0
  failures = 0
  repository: str = args.repository
  owner, repo = repository.split("/", 1)
  number: int = args.pull_number
  with open(
      os.path.join(args.output_dir, "previous_threads.json"), encoding="utf-8"
  ) as f:
    allowed_thread_ids = {t["thread_id"] for t in json.load(f)}
  if not allowed_thread_ids:
    print("No earlier bot threads; nothing to apply.")
    return {
        "status": "no_threads",
        "verdict_counts": verdict_counts,
        "replies": replies,
        "resolved": resolved,
        "failures": failures,
    }

  verdicts = extract_verdicts(os.environ.get("GEMINI_RESPONSE", ""))
  if verdicts is None:
    print(
        "::warning::No valid verdicts block in the model response; leaving"
        " earlier review threads unchanged."
    )
    return {
        "status": "no_verdicts",
        "verdict_counts": verdict_counts,
        "replies": replies,
        "resolved": resolved,
        "failures": failures,
    }
  for verdict in verdicts:
    kind = verdict.get("verdict")
    if isinstance(kind, str) and kind in VERDICTS:
      verdict_counts[kind] = verdict_counts.get(kind, 0) + 1

  try:
    pull = fetch_pull(repository, number)
    live_threads = fetch_review_threads(owner, repo, number)
  except GitHubError as error:
    print(
        "::warning::Could not read the review threads; leaving earlier review"
        f" threads unchanged: {error}"
    )
    return {
        "status": "read_failed",
        "verdict_counts": verdict_counts,
        "replies": replies,
        "resolved": resolved,
        "failures": failures,
    }
  actions = plan_thread_actions(
      verdicts,
      live_threads,
      allowed_thread_ids,
      args.bot_login,
      args.head_sha,
      pr_author=pull.author,
  )
  for action in actions:
    try:
      gh_api(
          f"repos/{repository}/pulls/{number}/comments/{action['reply_to']}/replies",
          method="POST",
          fields={"body": action["body"]},
      )
      replies += 1
      if action["resolve"]:
        gh_api(
            "graphql",
            method="POST",
            fields={"query": RESOLVE_MUTATION, "threadId": action["thread_id"]},
        )
        resolved += 1
      print(
          f"Thread {action['thread_id']}: {action['verdict']}"
          f" (resolved={action['resolve']})"
      )
    except GitHubError as error:
      failures += 1
      print(
          f"::warning::Could not update thread {action['thread_id']}: {error}"
      )
  print(
      f"Applied {len(actions) - failures} of {len(actions)} thread action(s)"
      f" from {len(verdicts)} verdict(s)."
  )
  return {
      "status": "applied",
      "verdict_counts": verdict_counts,
      "replies": replies,
      "resolved": resolved,
      "failures": failures,
  }


def _read_tail(path: str, max_chars: int) -> str:
  """Returns the last `max_chars` characters of a text file, or ""."""
  try:
    with open(path, encoding="utf-8", errors="replace") as f:
      return f.read()[-max_chars:]
  except OSError:
    return ""


def classify(args: argparse.Namespace) -> None:
  """Classifies the model step's failure and writes step outputs."""
  del args
  failure_type = classify_failure(
      _read_tail(GEMINI_STDERR_LOG, MAX_ERROR_CHARS)
  )
  write_output("failure_type", failure_type)
  write_output("retryable", str(failure_type in RETRYABLE_FAILURES).lower())


def before_retry(args: argparse.Namespace) -> None:
  """Checks whether the failed attempt posted a review and cleans pending."""
  try:
    reviews = fetch_reviews(args.repository, args.pull_number)
  except GitHubError as error:
    # Not "true": nothing is known to be posted, so the job must still fail if
    # no attempt posted a review.
    print(
        "::warning::Could not read the reviews, so the review is not retried:"
        f" {error}"
    )
    write_output("already_posted", "unknown")
    return
  # Contract: `apply` runs only after both model attempts finish, so any
  # non-PENDING bot review since `args.since` was submitted by the failed model
  # attempt (even if its summary body was empty).
  if (
      find_posted_review(
          reviews,
          args.bot_login,
          args.head_sha,
          args.since,
          include_empty_body=True,
      )
      is not None
  ):
    print("The failed attempt already posted its review; not retrying.")
    write_output("already_posted", "true")
    return
  delete_pending_reviews(
      args.repository, args.pull_number, reviews, args.bot_login
  )
  write_output("already_posted", "false")


def _read_json_or_empty(path: str) -> JsonDict:
  """Returns the JSON object in `path`, or {} if missing or invalid."""
  try:
    with open(path, encoding="utf-8") as f:
      data = json.load(f)
  except (OSError, ValueError):
    return {}
  return data if isinstance(data, dict) else {}


def _read_review_mode(path: str) -> ReviewModeFile:
  """Reads `review_mode.json` into a `ReviewModeFile`, defaulting if missing."""
  raw = _read_json_or_empty(path)
  raw_changed = raw.get("changed_files")
  changed_files: list[ChangedFile] = [
      {"filename": item["filename"], "kind": item["kind"]}
      for item in (raw_changed if isinstance(raw_changed, list) else [])
      if isinstance(item, dict)
      and isinstance(item.get("filename"), str)
      and isinstance(item.get("kind"), str)
  ]
  mode = raw.get("mode")
  reason = raw.get("reason")
  head_sha = raw.get("head_sha")
  prev_sha = raw.get("previous_review_sha")
  delta_lines = raw.get("delta_lines")
  prior_reviews = raw.get("prior_review_count")
  prev_threads = raw.get("previous_thread_count")
  return {
      "mode": mode if isinstance(mode, str) else "",
      "reason": reason if isinstance(reason, str) else "",
      "head_sha": head_sha if isinstance(head_sha, str) else "",
      "previous_review_sha": prev_sha if isinstance(prev_sha, str) else None,
      "changed_files": changed_files,
      "delta_lines": delta_lines if _is_strict_int(delta_lines) else None,
      "prior_review_count": (
          prior_reviews if _is_strict_int(prior_reviews) else None
      ),
      "previous_thread_count": (
          prev_threads if _is_strict_int(prev_threads) else None
      ),
  }


def telemetry(args: argparse.Namespace) -> None:
  """Writes the telemetry record of this run to job summary and `--output`."""
  review_mode = _read_review_mode(
      os.path.join(args.output_dir, "review_mode.json")
  )
  apply_result = _read_json_or_empty(
      os.path.join(args.output_dir, "apply_result.json")
  )
  posted_review: JsonDict | None = None
  inline_comments: int | None = None
  head_sha = review_mode["head_sha"]
  started = os.environ.get("STARTED_AT") or ""
  if review_mode["mode"] != MODE_SKIP and started.isdigit():
    try:
      reviews = fetch_reviews(args.repository, args.pull_number)
      posted_review = find_posted_review(
          reviews,
          args.bot_login,
          head_sha,
          int(started),
          include_empty_body=False,
      )
      if posted_review is not None:
        review_id = posted_review.get("id")
        if not _is_strict_int(review_id):
          raise GitHubError(f"Posted review missing integer id: {review_id!r}")
        comments = _require_dict_list(
            gh_api(
                f"repos/{args.repository}/pulls/{args.pull_number}/reviews/{review_id}/comments?per_page=100",
                paginate=True,
            ),
            f"review comments for {args.repository}#{args.pull_number}",
        )
        inline_comments = len(comments)
    except GitHubError as error:
      print(
          f"::warning::Could not read the posted review for telemetry: {error}"
      )
  tokens = (
      gemini_token_stats(_read_tail(GEMINI_STDOUT_LOG, MAX_STDOUT_CHARS))
      if review_mode["mode"] != MODE_SKIP
      else {}
  )
  record = build_telemetry(
      os.environ,
      review_mode,
      apply_result,
      posted_review,
      inline_comments,
      int(time.time()),
      tokens=tokens,
  )
  with open(args.output, "w", encoding="utf-8") as f:
    json.dump(record, f, indent=2)
    f.write("\n")
  summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
  if summary_path:
    with open(summary_path, "a", encoding="utf-8") as f:
      f.write(render_telemetry_summary(record))
  print(json.dumps(record, sort_keys=True))


def parse_max_auto_reviews(value: str | int | None) -> int:
  """Parses the per-PR limit of automatic reviews, falling back on invalid."""
  if value is None or not str(value).strip():
    return DEFAULT_MAX_AUTO_REVIEWS
  try:
    parsed = int(str(value).strip())
  except ValueError:
    parsed = -1
  if parsed < 0:
    print(
        f"::warning::Invalid GEMINI_MAX_AUTO_REVIEWS {value!r}; using"
        f" {DEFAULT_MAX_AUTO_REVIEWS}."
    )
    return DEFAULT_MAX_AUTO_REVIEWS
  return parsed


def _is_valid_repository(repository: str | None) -> bool:
  """Returns whether `repository` is a safe `owner/repo` slug."""
  if not repository or not re.fullmatch(
      r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository
  ):
    return False
  owner, repo = repository.split("/", 1)
  return owner not in (".", "..") and repo not in (".", "..")


def main(argv: Sequence[str] | None = None) -> int:
  description = (__doc__ or "").split("\n", 1)[0]
  parser = argparse.ArgumentParser(description=description)
  subparsers = parser.add_subparsers(dest="command", required=True)
  for name in ("prepare", "apply", "classify", "before-retry", "telemetry"):
    sub = subparsers.add_parser(name)
    sub.add_argument("--repository", default=os.environ.get("REPOSITORY"))
    sub.add_argument(
        "--pull-number", type=int, default=os.environ.get("PULL_REQUEST_NUMBER")
    )
    sub.add_argument(
        "--bot-login",
        default=os.environ.get("BOT_LOGIN") or "github-actions[bot]",
    )
    sub.add_argument("--output-dir", default=".gemini")
  subparsers.choices["prepare"].add_argument(
      "--mode", choices=["auto", MODE_FULL], default=MODE_FULL
  )
  subparsers.choices["prepare"].add_argument(
      "--max-auto-reviews",
      type=parse_max_auto_reviews,
      default=os.environ.get("MAX_AUTO_REVIEWS") or "",
  )
  subparsers.choices["apply"].add_argument("--head-sha", required=True)
  subparsers.choices["before-retry"].add_argument("--head-sha", required=True)
  subparsers.choices["before-retry"].add_argument(
      "--since", type=int, required=True, help="Run start (epoch seconds)."
  )
  subparsers.choices["telemetry"].add_argument(
      "--output", required=True, help="Path of the telemetry JSON file."
  )
  args = parser.parse_args(argv)

  if not _is_valid_repository(args.repository):
    parser.error(f"invalid --repository: {args.repository!r}")
  if not args.pull_number or args.pull_number <= 0:
    parser.error(f"invalid --pull-number: {args.pull_number!r}")

  commands = {
      "prepare": prepare,
      "apply": apply,
      "classify": classify,
      "before-retry": before_retry,
      "telemetry": telemetry,
  }
  commands[args.command](args)
  return 0


if __name__ == "__main__":
  sys.exit(main())
