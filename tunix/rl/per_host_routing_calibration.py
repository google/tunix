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

"""Calibration for the calibrated per-host router: recorder and builder.

The "calibrated" policy of `tunix.rl.per_host_routing` needs a FROZEN
calibration: per-prompt completion-length history from earlier runs, prompt
size bins, load scales and a reliability gate. This module

* records its inputs: with `PerHostRoutingConfig.record_dir` set (on
  `ClusterConfig.host_local_rollout.routing`), the GRPO learner calls
  `record_rollout` after every train rollout, which appends one JSON line per
  prompt group of this process's rows to
  `<record_dir>/routing_observations.p<process_index>.jsonl` (unset: no effect
  at all). The run id is `PerHostRoutingConfig.run_id`, else
  "<hostname>-<pid>-<start time>", fixed once per process; under the per-host
  learner every process records the run id of process 0 (one broadcast when
  recording starts), because the reliability gate holds out whole runs. Set
  `record_dir` on every process of a run or on none;
* builds one calibration from such files (`build_calibration`, or the CLI):

    python -m tunix.rl.per_host_routing_calibration \\
        --observations DIR_OR_FILE [DIR_OR_FILE ...] --output cal.json

Observation line:

    {"run": str, "step": int, "process": int, "key": prompt_key(prompt),
     "prompt_chars": int, "prompt_tokens": int,
     "completion_lengths": [int] * G, "max_tokens": int}

Calibration rules (fixed constants, no tuning; the procedure evaluated for the
LoCoJAX router, https://arxiv.org/abs/2611.16301):

* Trajectory de-dup: observations with the same prompt key and the same
  completion lengths are one trajectory (a replayed run with the same seed
  reproduces them exactly), whatever their run or step; the first one read
  wins.
* Per prompt: the number n of trajectories, the mean of the group-mean
  completion tokens, and the group-level cap rate (a group is capped if its
  longest completion reaches max_tokens; the G completions of a group are
  correlated, so the tail risk is estimated on groups, never on rows). These
  are the history entries `[n, round(mean, 3), round(cap_rate, 4)]`.
* Size predictor: 8 equal-count prompt-size bins (octile edges of x), the bin
  means of the per-prompt means (`dhat_bin`) and cap rates (`rhat_bin`).
* History credibility n / (n + kappa) with the empirical-Bayes
  kappa = sigma2_within / sigma2_between.
* Out of distribution (x outside the calibrated range +-10%): the p90 of the
  per-prompt means (`dhat_ood`) and cap rates (`rhat_ood`).
* Scales: the mean per group of p = G * x * kappa_prefill, d = G * dhat,
  t = G * x + d and r = rhat (r disabled if below 0.01). Weights: t = 1,
  p = sc_p / sc_t, d = sc_d / sc_t, r = (sc_d / sc_t) * min(1, sc_r).
* Reliability gate: over the batches (run, step) with at least 16 groups, the
  within-batch Spearman correlation (ordinal ranks) between a
  leave-one-run-out history + size prediction and the realised group means;
  `d_reliable` iff its median is at least 0.20. Without `d_reliable` the
  router falls back to the balanced snake.

Deviations from the evaluated procedure:

* Prompt size: x = round(prompt_chars * tokens_per_char), with
  tokens_per_char the median of prompt_tokens / prompt_chars over prompts,
  instead of the recorded prompt tokens. The router only sees prompt
  characters and estimates tokens the same way, so the calibration bins and
  the run-time features use the same size estimate.
* `d_reliable` is false with fewer than 2 runs that cover every process index
  of the observations: leave-one-run-out then has no history to hold out and
  would only score the size predictor. A run whose observations come from a
  subset of the processes (e.g. one recorded with a different run id on
  every process) does not count, because holding it out leaves the rest of
  its own run in the history.
* A size bin without prompts (possible with tied sizes) gets the global mean
  instead of NaN.
* Prompts are ordered by key, so within-batch rank ties (stable ordinal ranks)
  are broken by key order rather than by batch position, which observations
  from several processes do not carry.
"""

from __future__ import annotations

import argparse
import collections
from collections.abc import Sized
import dataclasses
import functools
import glob
import json
import os
import socket
import sys
import threading
import time
from typing import Any, Iterable, Mapping, Sequence

from absl import logging
import jax
from jax.experimental import multihost_utils
import numpy as np
from tunix.rl import per_host_routing

VERSION = "per-host-routing-calibration/1"
OBSERVATIONS_PREFIX = "routing_observations.p"
OBSERVATIONS_SUFFIX = ".jsonl"

NUM_SIZE_BINS = 8
RELIABILITY_MIN = 0.20
MIN_GROUPS_PER_BATCH = 16
MIN_RUNS = 2
OOD_MARGIN = 0.10
OOD_BATCH_FRAC_MAX = 0.25
NOHIST_FRAC_MAX = 0.5
KAPPA_PREFILL = 1.0
R_MIN_SCALE = 0.01
DEFAULT_POLICY = "calibrated"
# Longest run id (UTF-8 bytes) shared from process 0.
_RUN_ID_MAX_BYTES = 255


@dataclasses.dataclass(frozen=True)
class Observation:
  """One rollout of one prompt group (one observation line)."""

  run: str
  step: int
  process: int
  key: str
  prompt_chars: int
  prompt_tokens: int
  completion_lengths: tuple[int, ...]
  max_tokens: int


def _nonneg_int(record: Mapping[str, Any], name: str) -> int:
  value = record.get(name)
  if isinstance(value, bool) or not isinstance(value, int) or value < 0:
    raise ValueError(f"{name} must be a non-negative int, got {value!r}")
  return value


def _nonempty_str(record: Mapping[str, Any], name: str) -> str:
  value = record.get(name)
  if not isinstance(value, str) or not value:
    raise ValueError(f"{name} must be a non-empty string, got {value!r}")
  return value


def parse_observation(record: Mapping[str, Any]) -> Observation:
  """Validates one decoded observation line.

  Args:
    record: The decoded JSON object.

  Returns:
    The observation.

  Raises:
    ValueError: If a field is missing or has the wrong type.
  """
  if not isinstance(record, Mapping):
    raise ValueError(f"observation must be an object, got {record!r}")
  lengths = record.get("completion_lengths")
  if not isinstance(lengths, (list, tuple)) or not lengths:
    raise ValueError("completion_lengths must be a non-empty list")
  for n in lengths:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
      raise ValueError(f"completion length must be an int >= 0, got {n!r}")
  max_tokens = _nonneg_int(record, "max_tokens")
  if max_tokens < 1:
    raise ValueError("max_tokens must be >= 1")
  return Observation(
      run=_nonempty_str(record, "run"),
      step=_nonneg_int(record, "step"),
      process=_nonneg_int(record, "process"),
      key=_nonempty_str(record, "key"),
      prompt_chars=_nonneg_int(record, "prompt_chars"),
      prompt_tokens=_nonneg_int(record, "prompt_tokens"),
      completion_lengths=tuple(lengths),
      max_tokens=max_tokens,
  )


def _expand(paths: Sequence[str]) -> list[str]:
  """Files as given; a directory stands for its observation files, sorted."""
  out = []
  for path in paths:
    if os.path.isdir(path):
      pattern = os.path.join(
          glob.escape(path), f"{OBSERVATIONS_PREFIX}*{OBSERVATIONS_SUFFIX}"
      )
      out.extend(sorted(glob.glob(pattern)))
    else:
      out.append(path)
  return out


def read_observations(paths: Sequence[str]) -> tuple[list[Observation], int]:
  """Reads observation JSONL files in the given order.

  Lines that do not parse or validate (e.g. a line cut short when a process
  was killed while writing) are skipped and counted.

  Args:
    paths: Observation files, or directories holding them.

  Returns:
    The observations in file order, and the number of skipped lines.
  """
  observations, skipped = [], 0
  for path in _expand(paths):
    with open(path, encoding="utf-8") as f:
      for line in f:
        if not line.strip():
          continue
        try:
          observations.append(parse_observation(json.loads(line)))
        except ValueError:  # json.JSONDecodeError is a ValueError.
          skipped += 1
  return observations, skipped


def _quantile_edges(values: np.ndarray, k: int) -> list[float]:
  """The k - 1 inner equal-count edges (linear quantiles) of `values`."""
  values = np.sort(np.asarray(values, float))
  return [float(np.quantile(values, q / k)) for q in range(1, k)]


def _bin(value: float, edges: Sequence[float]) -> int:
  """Number of edges strictly below `value` (the router's bin rule)."""
  return int(sum(1 for e in edges if value > e))


def _spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
  """Spearman correlation with stable ordinal ranks; None if undefined."""
  a, b = np.asarray(a, float), np.asarray(b, float)
  if len(a) < 5 or a.std() == 0 or b.std() == 0:
    return None
  ra = np.argsort(np.argsort(a, kind="stable"), kind="stable")
  rb = np.argsort(np.argsort(b, kind="stable"), kind="stable")
  return float(np.corrcoef(ra, rb)[0, 1])


def _dedup(
    observations: Iterable[Observation],
) -> tuple[list[Observation], int]:
  """Observations without repeated trajectories (first wins), and #dropped."""
  seen, kept, n_dup = set(), [], 0
  for obs in observations:
    trajectory = (obs.key, obs.completion_lengths)
    if trajectory in seen:
      n_dup += 1
      continue
    seen.add(trajectory)
    kept.append(obs)
  if not kept:
    raise ValueError("no observations")
  return kept, n_dup


def _trajectories(
    kept: list[Observation],
) -> tuple[int, dict[str, list[tuple[str, int, float, int]]], dict[str, Any]]:
  """Group size G, key -> [(run, step, group mean, capped)], key -> size.

  Args:
    kept: De-duplicated observations.

  Returns:
    G; per prompt key its trajectories in read order; per prompt key the
    (prompt_chars, prompt_tokens) of its first observation.

  Raises:
    ValueError: If the observations mix group sizes.
  """
  group_sizes = sorted({len(o.completion_lengths) for o in kept})
  if len(group_sizes) != 1:
    raise ValueError(
        f"observations mix group sizes {group_sizes}; build one calibration"
        " per num_generations"
    )
  size = {}
  traj = collections.defaultdict(list)
  for o in kept:
    size.setdefault(o.key, (o.prompt_chars, o.prompt_tokens))
    lens = o.completion_lengths
    traj[o.key].append(
        (o.run, o.step, sum(lens) / len(lens), int(max(lens) >= o.max_tokens))
    )
  return group_sizes[0], traj, size


def _size_estimate(
    keys: list[str], size: Mapping[str, tuple[int, int]]
) -> tuple[float, dict[str, int]]:
  """tokens_per_char and per key x = round(prompt_chars * tokens_per_char)."""
  ratios = [size[k][1] / size[k][0] for k in keys if size[k][0]]
  if not ratios:
    raise ValueError("no observation has prompt_chars > 0")
  tpc = float(np.median(ratios))
  if tpc <= 0:
    raise ValueError(
        "the median prompt_tokens / prompt_chars is 0, so tokens_per_char"
        " cannot convert prompt chars to tokens"
    )
  return tpc, {k: int(round(size[k][0] * tpc)) for k in keys}


def _bin_means(
    values: np.ndarray, bix: np.ndarray, num_bins: int, empty: float
) -> list[float]:
  """Per size bin the mean of `values`; `empty` for a bin without prompts."""
  return [
      float(values[bix == b].mean()) if (bix == b).any() else empty
      for b in range(num_bins)
  ]


def _kappa(
    keys: list[str],
    traj: Mapping[str, list[tuple[str, int, float, int]]],
    pm: np.ndarray,
    nn: np.ndarray,
) -> tuple[float | None, float | None, float | None]:
  """(sigma2_within, sigma2_between, kappa): empirical Bayes over prompts."""
  within = [
      np.var([o[2] for o in traj[k]], ddof=1) for k in keys if len(traj[k]) >= 2
  ]
  s2w = float(np.mean(within)) if within else None
  s2b = None
  if s2w is not None and len(keys) >= 2:
    s2b = float(np.var(pm, ddof=1) - s2w / np.mean(nn))
  kappa = float(s2w / s2b) if s2b is not None and s2b > 0 else None
  return s2w, s2b, kappa


def _loro_predictions(
    keys: list[str],
    traj: Mapping[str, list[tuple[str, int, float, int]]],
    size_pred: Mapping[str, float],
    kappa: float | None,
) -> dict[tuple[str, str], float]:
  """(run, key) -> prediction of the key from the other runs and its size."""
  out = {}
  for k in keys:
    total, count = sum(o[2] for o in traj[k]), len(traj[k])
    for run in sorted({o[0] for o in traj[k]}):
      run_means = [o[2] for o in traj[k] if o[0] == run]
      n = count - len(run_means)
      pred = size_pred[k]
      if n > 0 and kappa is not None:
        w = n / (n + kappa)
        pred = w * ((total - sum(run_means)) / n) + (1 - w) * size_pred[k]
      out[(run, k)] = pred
  return out


def _reliability_rhos(
    keys: list[str],
    traj: Mapping[str, list[tuple[str, int, float, int]]],
    loro: Mapping[tuple[str, str], float],
) -> list[float]:
  """Spearman(prediction, group mean) of every batch with >= 16 groups."""
  by_batch = collections.defaultdict(list)  # (run, step) -> [(key, gmean)]
  for k in keys:
    for run, step, gmean, _ in traj[k]:
      by_batch[(run, step)].append((k, gmean))
  rhos = []
  for (run, _), members in by_batch.items():
    if len(members) < MIN_GROUPS_PER_BATCH:
      continue
    rho = _spearman(
        [loro[(run, k)] for k, _ in members], [m for _, m in members]
    )
    if rho is not None:
      rhos.append(rho)
  return rhos


def _runs_with_all_processes(
    kept: list[Observation],
) -> tuple[list[str], list[int]]:
  """The runs observed on every process index, and the process indices."""
  processes = collections.defaultdict(set)
  for o in kept:
    processes[o.run].add(o.process)
  every = set().union(*processes.values())
  return sorted(r for r, p in processes.items() if p == every), sorted(every)


def _credible(
    own: np.ndarray,
    prior: Sequence[float],
    nn: np.ndarray,
    bix: np.ndarray,
    kappa: float | None,
) -> np.ndarray:
  """Per prompt its size prior shrunk towards its own mean (full history)."""
  if kappa is None:
    return np.array([prior[b] for b in bix])
  return np.array([
      (n / (n + kappa)) * o + (kappa / (n + kappa)) * prior[b]
      for n, o, b in zip(nn, own, bix)
  ])


def build_calibration(observations: Iterable[Observation]) -> dict[str, Any]:
  """Builds one frozen routing calibration (see the module docstring).

  Args:
    observations: Observations in read order (the order decides which of
      several identical trajectories is kept).

  Returns:
    The calibration, a JSON-serializable dict with its "sha16".

  Raises:
    ValueError: If there are no observations, they mix group sizes, or no
      prompt has a size.
  """
  kept, n_dup = _dedup(observations)
  g, traj, size = _trajectories(kept)
  keys = sorted(traj)
  tpc, x_of = _size_estimate(keys, size)
  xs = np.array([x_of[k] for k in keys], float)
  pm = np.array([np.mean([o[2] for o in traj[k]]) for k in keys])
  pc = np.array([np.mean([o[3] for o in traj[k]]) for k in keys])
  nn = np.array([len(traj[k]) for k in keys], float)

  # Size predictor: equal-count size bins.
  dbins = _quantile_edges(xs, NUM_SIZE_BINS)
  bix = np.array([_bin(v, dbins) for v in xs])
  dhat_global, rhat_global = float(pm.mean()), float(pc.mean())
  dhat_bin = _bin_means(pm, bix, len(dbins) + 1, dhat_global)
  rhat_bin = _bin_means(pc, bix, len(dbins) + 1, rhat_global)
  s2w, s2b, kappa = _kappa(keys, traj, pm, nn)

  # Reliability: leave-one-run-out history + size prior, scored by the
  # within-(run, step) Spearman correlation with the realised group means.
  size_pred = {k: dhat_bin[bix[i]] for i, k in enumerate(keys)}
  rhos = _reliability_rhos(
      keys, traj, _loro_predictions(keys, traj, size_pred, kappa)
  )
  med_loro = float(np.median(rhos)) if rhos else None
  full_runs, processes = _runs_with_all_processes(kept)
  d_reliable = bool(
      len(full_runs) >= MIN_RUNS
      and med_loro is not None
      and med_loro >= RELIABILITY_MIN
  )

  # Scales from the in-sample prediction (full history).
  dfull = _credible(pm, dhat_bin, nn, bix, kappa)
  rfull = _credible(pc, rhat_bin, nn, bix, kappa)
  sc_p = float(np.mean(g * xs * KAPPA_PREFILL))
  sc_d = float(np.mean(g * dfull))
  sc_t = float(np.mean(g * xs + g * dfull))
  sc_r = float(np.mean(rfull))
  if not np.isfinite(sc_t) or sc_t <= 0:
    raise ValueError("observations have no prompt or completion tokens")

  cal = {
      "version": VERSION,
      "G": g,
      "resp_cap": max(o.max_tokens for o in kept),
      "dbins": dbins,
      "dhat_bin": dhat_bin,
      "rhat_bin": rhat_bin,
      "dhat_global": dhat_global,
      "rhat_global": rhat_global,
      "dhat_ood": float(np.quantile(pm, 0.9)),
      "rhat_ood": float(np.quantile(pc, 0.9)),
      "kappa": kappa,
      "history": {
          k: [int(nn[i]), round(float(pm[i]), 3), round(float(pc[i]), 4)]
          for i, k in enumerate(keys)
      },
      "scale": {
          "p": sc_p,
          "d": sc_d,
          "t": sc_t,
          "r": sc_r if sc_r >= R_MIN_SCALE else None,
      },
      # Bottleneck weights (token shares): packed tokens t = 1, prefill and
      # decode by their share of packed tokens, tail risk by the decode share
      # times the group cap rate (only as important as tails are common).
      "weight": {
          "t": 1.0,
          "p": sc_p / sc_t,
          "d": sc_d / sc_t,
          "r": (sc_d / sc_t) * min(1.0, sc_r),
      },
      "x_range": [float(xs.min()), float(xs.max())],
      "ood_margin": OOD_MARGIN,
      "ood_batch_frac_max": OOD_BATCH_FRAC_MAX,
      "d_reliable": d_reliable,
      "nohist_frac_max": NOHIST_FRAC_MAX,
      "kappa_prefill": KAPPA_PREFILL,
      "tokens_per_char": tpc,
      "default_policy": DEFAULT_POLICY,
      "diagnostics": {
          "n_prompts": len(keys),
          "n_observations": len(kept),
          "n_duplicate_observations": n_dup,
          "runs": sorted({o[0] for k in keys for o in traj[k]}),
          "processes": processes,
          "runs_with_all_processes": full_runs,
          "sigma2_within": s2w,
          "sigma2_between": s2b,
          "reliability_min": RELIABILITY_MIN,
          "min_groups_per_batch": MIN_GROUPS_PER_BATCH,
          "n_batches_scored": len(rhos),
          "reliability_spearman_median": med_loro,
      },
  }
  cal["sha16"] = per_host_routing.calibration_sha16(cal)
  return cal


def write_calibration(cal: Mapping[str, Any], path: str) -> None:
  """Writes the calibration as canonical JSON (sorted keys, no spaces)."""
  directory = os.path.dirname(os.path.abspath(path))
  os.makedirs(directory, exist_ok=True)
  tmp = f"{path}.tmp{os.getpid()}"
  with open(tmp, "w", encoding="utf-8") as f:
    f.write(
        json.dumps(
            dict(cal), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    )
  os.replace(tmp, path)


# ---------------------------------------------------------------- recorder


@functools.cache
def _process_run_id() -> str:
  """A run id fixed once per process: "<hostname>-<pid>-<unix time>"."""
  return f"{socket.gethostname()}-{os.getpid()}-{int(time.time())}"


@functools.cache
def _run_id_of_process_zero(local_run_id: str) -> str:
  """The run id of process 0, on every process (per-host learner).

  A collective: under the per-host learner every process records its first
  train rollout at the same point, so every process calls this once. If the
  broadcast fails, this process keeps its own run id.

  Args:
    local_run_id: This process's run id.

  Returns:
    Process 0's run id (at most 255 UTF-8 bytes of it).
  """
  data = local_run_id.encode("utf-8")[:_RUN_ID_MAX_BYTES]
  words = np.zeros(_RUN_ID_MAX_BYTES + 1, np.int32)
  words[0] = len(data)
  words[1 : len(data) + 1] = np.frombuffer(data, np.uint8)
  try:
    with jax.transfer_guard("allow"):
      words = np.asarray(multihost_utils.broadcast_one_to_all(words))
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.warning(
        "Routing observations: cannot share the run id of process 0 (%r);"
        " this process records run %s.",
        e,
        local_run_id,
    )
    return local_run_id
  shared = bytes(words[1 : int(words[0]) + 1].astype(np.uint8))
  return shared.decode("utf-8", errors="replace")


def group_observations(
    prompts: Sequence[Any],
    completion_lengths: Sequence[int],
    prompt_tokens: Sequence[int],
    num_generations: int,
    max_tokens: int,
    step: int,
    process: int,
    run: str,
) -> list[dict[str, Any]]:
  """One observation record per prompt group of a repeated rollout batch.

  Args:
    prompts: Per-row prompts; the `num_generations` rows of a prompt group are
      consecutive.
    completion_lengths: Per-row completion token counts.
    prompt_tokens: Per-row prompt token counts.
    num_generations: Rows per prompt group (G).
    max_tokens: The completion token cap of the rollout.
    step: The training step of the rollout.
    process: The process index.
    run: The run id.

  Returns:
    The observation records, in batch order.

  Raises:
    ValueError: If the rows do not form whole, consecutive prompt groups.
  """
  rows = len(prompts)
  if (
      num_generations < 1
      or rows % num_generations
      or len(completion_lengths) != rows
      or len(prompt_tokens) != rows
  ):
    raise ValueError(
        f"{rows} prompts, {len(completion_lengths)} completions and"
        f" {len(prompt_tokens)} prompt lengths do not form groups of"
        f" {num_generations}"
    )
  records = []
  for start in range(0, rows, num_generations):
    prompt = prompts[start]
    text = str(prompt)
    for row in range(start + 1, start + num_generations):
      if str(prompts[row]) != text:
        raise ValueError(f"row {row} is not in the prompt group of row {start}")
    prompt_chars = len(prompt) if isinstance(prompt, Sized) else 0
    records.append({
        "run": run,
        "step": int(step),
        "process": int(process),
        "key": per_host_routing.prompt_key(prompt),
        "prompt_chars": int(prompt_chars),
        "prompt_tokens": int(prompt_tokens[start]),
        "completion_lengths": [
            int(n) for n in completion_lengths[start : start + num_generations]
        ],
        "max_tokens": int(max_tokens),
    })
  return records


def _prompt_token_counts(rollout_output: Any, pad_id: int) -> list[int]:
  """Per-row prompt tokens: `prompt_lengths`, else the non-pad prompt ids."""
  lengths = getattr(rollout_output, "prompt_lengths", None)
  if lengths is not None:
    return [int(n) for n in np.asarray(lengths).reshape(-1)]
  padded = np.asarray(rollout_output.left_padded_prompt_tokens)
  return [int(n) for n in np.sum(padded != pad_id, axis=-1)]


class ObservationRecorder:
  """Appends observation lines to one process's observation file.

  Thread-safe. Never raises: the first error is logged once as a warning and
  disables the recorder for the rest of the process.
  """

  def __init__(self, directory: str, process_index: int, run: str):
    self.directory = directory
    self.process_index = process_index
    self.run = run
    self.path = os.path.join(
        directory, f"{OBSERVATIONS_PREFIX}{process_index}{OBSERVATIONS_SUFFIX}"
    )
    self.disabled = False
    self._lock = threading.Lock()

  def _disable(self, error: BaseException) -> None:
    self.disabled = True
    logging.warning(
        "Routing observation recording disabled on process %d (%s): %r",
        self.process_index,
        self.path,
        error,
    )

  def record(
      self,
      prompts: Sequence[Any],
      completion_lengths: Sequence[int],
      prompt_tokens: Sequence[int],
      num_generations: int,
      max_tokens: int,
      step: int,
  ) -> int:
    """Appends one line per prompt group; returns the lines written."""
    with self._lock:
      if self.disabled:
        return 0
      try:
        records = group_observations(
            prompts,
            completion_lengths,
            prompt_tokens,
            num_generations,
            max_tokens,
            step,
            self.process_index,
            self.run,
        )
        payload = "".join(
            json.dumps(r, separators=(",", ":")) + "\n" for r in records
        )
        os.makedirs(self.directory, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
          f.write(payload)
        return len(records)
      except Exception as e:  # pylint: disable=broad-exception-caught
        self._disable(e)
        return 0

  def record_rollout(
      self,
      prompts: Sequence[Any],
      rollout_output: Any,
      num_generations: int,
      max_tokens: int,
      pad_id: int,
      step: int,
  ) -> int:
    """`record` for a rollout output; only reads it (host-side lengths)."""
    if self.disabled:
      return 0
    try:
      completion_lengths = [len(t) for t in rollout_output.tokens]
      prompt_tokens = _prompt_token_counts(rollout_output, pad_id)
    except Exception as e:  # pylint: disable=broad-exception-caught
      with self._lock:
        if not self.disabled:
          self._disable(e)
      return 0
    return self.record(
        prompts,
        completion_lengths,
        prompt_tokens,
        num_generations,
        max_tokens,
        step,
    )


_recorders: dict[tuple[str, int, str], ObservationRecorder] = {}
_recorders_lock = threading.Lock()


def record_rollout(
    *,
    directory: str | None,
    prompts: Sequence[Any],
    rollout_output: Any,
    num_generations: int,
    max_tokens: int,
    pad_id: int,
    step: int,
    per_host: bool,
    run_id: str | None = None,
) -> None:
  """Records a train rollout in `directory`, if it is set.

  A no-op without a directory. Only reads its arguments and never raises, so
  training is unchanged. Its only device computation is the broadcast of
  process 0's run id on the first call under the per-host learner.

  Args:
    directory: The observation directory (`PerHostRoutingConfig.record_dir`),
      or None to record nothing.
    prompts: Per-row prompts of the rollout (G consecutive rows per group).
    rollout_output: The rollout output (`tokens`, and `prompt_lengths` or
      `left_padded_prompt_tokens`).
    num_generations: Rows per prompt group (G).
    max_tokens: The completion token cap of the rollout.
    pad_id: The pad id of `left_padded_prompt_tokens`.
    step: The training step of the rollout.
    per_host: Whether every process rolls out its own rows (per-host
      learner); every process then records under process 0's run id.
      Otherwise all processes hold the same rows and only process 0 records.
    run_id: The run id (`PerHostRoutingConfig.run_id`); None uses
      "<hostname>-<pid>-<start time>", fixed once per process.
  """
  if not directory:
    return
  try:
    process_index = jax.process_index()
    if not per_host and process_index != 0:
      return
    run = run_id or _process_run_id()
    if per_host and jax.process_count() > 1:
      run = _run_id_of_process_zero(run)
    key = (directory, process_index, run)
    with _recorders_lock:
      recorder = _recorders.get(key)
      if recorder is None:
        recorder = ObservationRecorder(*key)
        _recorders[key] = recorder
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.log_first_n(
        logging.WARNING,
        "Routing observation not recorded: %r",
        1,
        e,
    )
    return
  recorder.record_rollout(
      prompts, rollout_output, num_generations, max_tokens, pad_id, step
  )


# --------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
  """CLI: builds a calibration from observation files."""
  parser = argparse.ArgumentParser(
      prog="python -m tunix.rl.per_host_routing_calibration",
      description=(
          "Build a frozen per-host routing calibration from the observation"
          " files written with HostLocalRolloutConfig.routing.record_dir set"
          " (tunix.common.configs.PerHostRoutingConfig)."
      ),
  )
  parser.add_argument(
      "--observations",
      nargs="+",
      required=True,
      help=(
          "Observation JSONL files, or directories holding"
          f" {OBSERVATIONS_PREFIX}*{OBSERVATIONS_SUFFIX} files."
      ),
  )
  parser.add_argument(
      "--output", required=True, help="Path of the calibration JSON."
  )
  args = parser.parse_args(argv)
  observations, skipped = read_observations(args.observations)
  try:
    cal = build_calibration(observations)
  except ValueError as e:
    print(f"error: {e}", file=sys.stderr)
    return 1
  write_calibration(cal, args.output)
  diagnostics = cal["diagnostics"]
  print(
      json.dumps({
          "output": args.output,
          "sha16": cal["sha16"],
          "n_prompts": diagnostics["n_prompts"],
          "n_observations": diagnostics["n_observations"],
          "n_duplicate_observations": diagnostics["n_duplicate_observations"],
          "n_skipped_lines": skipped,
          "n_runs": len(diagnostics["runs"]),
          "d_reliable": cal["d_reliable"],
          "reliability_spearman_median": diagnostics[
              "reliability_spearman_median"
          ],
      })
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
