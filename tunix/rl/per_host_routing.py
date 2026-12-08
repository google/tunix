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

"""Calibrated prompt-group routing for the per-host learner.

Under the per-host learner (multi-process host-local rollout, see
`ClusterConfig.host_local_rollout`) every JAX process takes a shard of the
same global prompt batch, rolls it out on its own engine and then waits at
the shared train step for the slowest process. This module
decides which process (owner) rolls out which prompt group. It is a pure,
deterministic planner: no I/O, no clocks, no random state, no communication
and no use of the built-in `hash`. Every process runs `plan` on the identical
global batch with the same frozen calibration and seed, so every process
computes the identical assignment.

Policies:

* "calibrated": every prompt group j gets four costs, prefill tokens
  p_j = G * x_j * kappa_prefill, expected decode tokens d_j = G * dhat_j,
  tail risk r_j = rhat_j (predicted rate of hitting the completion cap) and
  packed trainer tokens t_j = G * x_j + d_j, where x_j is the prompt size in
  tokens. dhat_j / rhat_j come from a frozen calibration (built offline from
  earlier runs by `per_host_routing_calibration`): the prompt-size bin means,
  shrunk towards the prompt's own recorded history with the empirical-Bayes
  weight n / (n + kappa). Groups are placed largest first, each on the owner
  that minimises max over dimensions of (load + cost) / (scale * quota), with
  seeded deterministic tie-breaks and exactly equal per-owner group counts
  (the remainder, if any, rotates with the seed).
* "balanced": the length-balanced snake partition over prompt characters,
  identical to `rl_learner.balanced_shard_indices`
  (`HostLocalRolloutConfig.prompt_sharding="length_balanced"`).
* "stride": the `[process_index::process_count]` stride
  (`prompt_sharding="stride"`, the default).

The learner runs this planner for `prompt_sharding="calibrated"` only; the
other two policies are its fallbacks.

Fallbacks (recorded in `Plan.fallback_chain`): "calibrated" runs "balanced"
instead when the calibration is missing or unusable, when its decode
predictor did not pass its reliability gate, when more than `nohist_frac_max`
of the groups have no history, when more than `ood_batch_frac_max` of the
groups are outside the calibrated prompt-size range, or when a group has no
size or a G other than the calibrated one. "balanced" runs "stride" when a
group has no prompt size.

This is the routing planner evaluated in LoCoJAX
(https://arxiv.org/abs/2611.16301), restricted to the three policies above.
For calibrations whose values are finite numbers of the documented types (as
`per_host_routing_calibration` builds them), its decisions are identical to
the evaluated planner's. It is stricter about other calibrations: one with,
for example, a NaN in a size-bin table, a string or bool where a number
belongs, or a float G is unusable here, so "calibrated" runs "balanced",
where the evaluated planner coerced such values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import json
import math
from typing import Any

VERSION = "per-host-routing/1"
POLICIES = ("calibrated", "balanced", "stride")

# Calibration keys read by the policies above.
_CALIBRATION_KEYS = (
    "G",
    "x_range",
    "dbins",
    "dhat_bin",
    "rhat_bin",
    "dhat_ood",
    "rhat_ood",
    "ood_margin",
    "ood_batch_frac_max",
    "nohist_frac_max",
    "kappa",
    "history",
    "tokens_per_char",
    "d_reliable",
    "kappa_prefill",
    "scale",
    "weight",
)
# Load dimensions: prefill, decode, tail risk, packed trainer tokens.
_DIMS = ("p", "d", "r", "t")


class PlanError(ValueError):
  """Invalid planner input, or a policy that cannot run on its input."""


class _Fallback(Exception):
  """A policy cannot run on this input; the planner runs policy `to`."""

  def __init__(
      self,
      to: str,
      why: str,
      features: list[tuple[int, float, float, bool, bool]] | None = None,
  ):
    super().__init__(why)
    self.to = to
    self.why = why
    self.features = features


@dataclasses.dataclass(frozen=True)
class Plan:
  """The assignment of prompt groups to owners and how it was made.

  Attributes:
    owner_map: Owner of every group, in metadata order.
    policy_requested: The requested policy.
    policy_used: The policy that produced `owner_map`.
    fallback_chain: One "<from>-><to>: <reason>" entry per fallback taken.
    counts: Number of groups per owner.
    n_history: Groups with calibration history, when the calibrated policy
      computed its features (even if it then fell back), else None.
    n_ood: Groups outside the calibrated prompt-size range, same condition.
    calibration_sha16: The calibration's "sha16" field, if any.
  """

  owner_map: list[int]
  policy_requested: str
  policy_used: str
  fallback_chain: tuple[str, ...]
  counts: tuple[int, ...]
  n_history: int | None
  n_ood: int | None
  calibration_sha16: str | None


@dataclasses.dataclass(frozen=True)
class _Group:
  group_id: str
  history_key: str | None
  g: int
  prompt_tokens: int | None
  prompt_chars: int | None


def _h(*parts: Any) -> int:
  """Deterministic 64-bit key (sha256), independent of process and host."""
  m = hashlib.sha256()
  for part in parts:
    m.update(str(part).encode("utf-8"))
    m.update(b"\x1f")
  return int.from_bytes(m.digest()[:8], "big")


def _int_or_none(value: Any) -> int | None:
  """`value` as an int if it is a non-negative integral number, else None."""
  if value is None or isinstance(value, (bool, str, bytes)):
    return None
  try:
    f = float(value)
  except (TypeError, ValueError, OverflowError):
    return None
  if not math.isfinite(f) or f < 0 or f != int(f):
    return None
  return int(f)


def _is_number(value: Any) -> bool:
  """Whether `value` is a finite int or float (not a bool)."""
  if not isinstance(value, (int, float)) or isinstance(value, bool):
    return False
  try:
    return math.isfinite(value)
  except OverflowError:  # An int too large for a float.
    return False


def _is_numbers(value: Any) -> bool:
  """Whether `value` is a sequence (not a string) of finite numbers."""
  return (
      isinstance(value, Sequence)
      and not isinstance(value, (str, bytes))
      and all(_is_number(v) for v in value)
  )


# (key, check, what the value must be) for every calibration value the
# policies read; the scale and weight entries are checked per dimension.
_VALUE_CHECKS = (
    (
        "G",
        lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1,
        "an int >= 1",
    ),
    ("x_range", lambda v: _is_numbers(v) and len(v) == 2, "two numbers"),
    ("dbins", _is_numbers, "a list of numbers"),
    ("dhat_bin", _is_numbers, "a list of numbers"),
    ("rhat_bin", _is_numbers, "a list of numbers"),
    ("dhat_ood", _is_number, "a finite number"),
    ("rhat_ood", _is_number, "a finite number"),
    ("ood_margin", _is_number, "a finite number"),
    ("ood_batch_frac_max", _is_number, "a finite number"),
    ("nohist_frac_max", _is_number, "a finite number"),
    ("kappa_prefill", _is_number, "a finite number"),
    # A non-finite kappa is allowed and turns the history off.
    (
        "kappa",
        lambda v: v is None or isinstance(v, float) or _is_number(v),
        "a number or null",
    ),
    (
        "history",
        lambda v: v is None or isinstance(v, Mapping),
        "a mapping or null",
    ),
    (
        "tokens_per_char",
        lambda v: v is None or (_is_number(v) and v > 0),
        "> 0 or null",
    ),
    ("d_reliable", lambda v: isinstance(v, bool), "a bool"),
    ("scale", lambda v: isinstance(v, Mapping), "a mapping"),
    (
        "weight",
        lambda v: v is None or isinstance(v, Mapping),
        "a mapping or null",
    ),
)


def prompt_key(prompt: Any) -> str:
  """Stable 16-hex-digit key of a prompt: sha256 of `str(prompt)`.

  Prompts must have a deterministic `str` (true for strings, token id lists
  and chat message lists) so every process derives the same key.

  Args:
    prompt: A prompt of the global batch.

  Returns:
    The first 16 hex digits of the sha256 of its UTF-8 encoding.
  """
  data = str(prompt).encode("utf-8", errors="replace")
  return hashlib.sha256(data).hexdigest()[:16]


def calibration_sha16(calibration: Mapping[str, Any]) -> str:
  """Content hash of a calibration.

  Args:
    calibration: A calibration.

  Returns:
    The first 16 hex digits of the sha256 of its canonical JSON (sorted keys,
    no spaces), without its "sha16" field.
  """
  body = {k: v for k, v in calibration.items() if k != "sha16"}
  text = json.dumps(body, sort_keys=True, separators=(",", ":"))
  return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _history_entry(entry: Any) -> tuple[float, float, float]:
  """(n, mean decode tokens, cap rate) of a calibration history entry."""
  if (
      not isinstance(entry, Sequence)
      or isinstance(entry, (str, bytes))
      or len(entry) < 3
      or not all(_is_number(v) for v in entry[:3])
  ):
    raise PlanError(f"malformed calibration history entry {entry!r}")
  return float(entry[0]), float(entry[1]), float(entry[2])


def _check_load_dims(scale: Mapping[str, Any], weight: Mapping[str, Any]):
  """Checks the per-dimension scales and weights; one must be active."""
  active = 0
  for dim in _DIMS:
    s = scale.get(dim)
    if s is not None and not _is_number(s):
      raise PlanError(f"calibration scale of {dim!r} must be a number")
    if not s:  # Dimension off; its weight is not read.
      continue
    w = weight.get(dim, 1.0)
    if not _is_number(w):
      raise PlanError(f"calibration weight of {dim!r} must be a number")
    if w > 0:
      active += 1
  if not active:
    raise PlanError("calibration has no load dimension with scale and weight")


def _check_structure(cal: Any) -> None:
  """Checks everything `check_calibration` checks except history entries."""
  if not isinstance(cal, Mapping):
    raise PlanError("calibration must be a mapping")
  missing = [k for k in _CALIBRATION_KEYS if k not in cal]
  if missing:
    raise PlanError(f"calibration misses keys {missing}")
  for key, is_valid, what in _VALUE_CHECKS:
    if not is_valid(cal[key]):
      raise PlanError(f"calibration {key} must be {what}")
  num_bins = len(cal["dbins"]) + 1
  if len(cal["dhat_bin"]) != num_bins or len(cal["rhat_bin"]) != num_bins:
    raise PlanError("calibration bin tables are inconsistent")
  _check_load_dims(cal["scale"], cal["weight"] or {})
  sha16 = cal.get("sha16")
  if sha16 is not None and not isinstance(sha16, str):
    raise PlanError("calibration sha16 must be a string")


def check_calibration(cal: Mapping[str, Any]) -> None:
  """Checks that `cal` is a usable calibration for the calibrated policy.

  Args:
    cal: A calibration (see `per_host_routing_calibration`).

  Raises:
    PlanError: if a key the policies read is missing or malformed.
  """
  _check_structure(cal)
  for entry in (cal["history"] or {}).values():
    _history_entry(entry)


def load_calibration(path: str) -> dict[str, Any]:
  """Loads and checks a calibration JSON file.

  Args:
    path: Path of the calibration file.

  Returns:
    The calibration. Its "sha16" field, if absent, is set to the first 16 hex
    digits of the sha256 of its canonical JSON (sorted keys, no spaces).

  Raises:
    PlanError: if the calibration is unusable.
    OSError, ValueError: if the file cannot be read or parsed.
  """
  with open(path, encoding="utf-8") as f:
    cal = json.load(f)
  check_calibration(cal)
  if "sha16" not in cal:
    cal["sha16"] = calibration_sha16(cal)
  return cal


def _group(j: int, item: Any) -> _Group:
  """The fields the planner reads from metadata item `j`, validated."""
  if not isinstance(item, Mapping):
    raise PlanError(f"metadata[{j}] is not a mapping")
  group_id = item.get("group_id")
  if not isinstance(group_id, str) or not group_id:
    raise PlanError(f"metadata[{j}] has no group_id")
  try:
    group_id.encode("utf-8")
  except UnicodeEncodeError:
    raise PlanError(f"metadata[{j}] group_id is not valid UTF-8") from None
  history_key = item.get("history_key")
  if history_key is not None and not isinstance(history_key, str):
    raise PlanError(f"metadata[{j}] history_key must be a str or None")
  g = _int_or_none(item.get("G"))
  if not g:
    raise PlanError(f"metadata[{j}] has an invalid G")
  return _Group(
      group_id=group_id,
      history_key=history_key,
      g=g,
      prompt_tokens=_int_or_none(item.get("prompt_tokens")),
      prompt_chars=_int_or_none(item.get("prompt_chars")),
  )


def _clean(metadata: Sequence[Mapping[str, Any]]) -> list[_Group]:
  """Validates the metadata and keeps only the fields the planner reads."""
  if (
      isinstance(metadata, (str, bytes))
      or not isinstance(metadata, Sequence)
      or not metadata
  ):
    raise PlanError("metadata must be a non-empty sequence of mappings")
  groups = [_group(j, item) for j, item in enumerate(metadata)]
  seen = set()
  for group in groups:
    if group.group_id in seen:
      raise PlanError(f"duplicate group_id {group.group_id!r}")
    seen.add(group.group_id)
  return groups


def _quotas(num_groups: int, num_owners: int, seed: int) -> list[int]:
  """Equal per-owner group counts; the remainder rotates with the seed."""
  base, rem = divmod(num_groups, num_owners)
  start = _h("quota-rotate", seed) % num_owners
  quota = [base] * num_owners
  for t in range(rem):
    quota[(start + t) % num_owners] += 1
  return quota


def _snake(lengths: Sequence[int], num_owners: int) -> list[int]:
  """Owner map of `rl_learner.balanced_shard_indices`."""
  order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
  owner = [0] * len(lengths)
  for r, s in enumerate(range(0, len(order), num_owners)):
    owners = range(num_owners) if r % 2 == 0 else range(num_owners - 1, -1, -1)
    for o, i in zip(owners, order[s : s + num_owners]):
      owner[i] = o
  return owner


def _shrink(
    history_key: str | None, cal: Mapping[str, Any], dm: float, rm: float
) -> tuple[float, float, bool]:
  """The size prior (dm, rm) shrunk towards the group's history, if any.

  Args:
    history_key: The group's history key.
    cal: The calibration.
    dm: Prior decode tokens per completion.
    rm: Prior cap rate.

  Returns:
    (dhat, rhat, whether the group has history).
  """
  kappa = cal["kappa"]
  if history_key is None or kappa is None or not math.isfinite(float(kappa)):
    return dm, rm, False
  entry = (cal["history"] or {}).get(history_key)
  if entry is None:
    return dm, rm, False
  n, hist_mean, hist_rate = _history_entry(entry)
  if n <= 0:
    return dm, rm, False
  w = n / (n + float(kappa))
  return w * hist_mean + (1.0 - w) * dm, w * hist_rate + (1.0 - w) * rm, True


def _group_features(
    group: _Group, cal: Mapping[str, Any]
) -> tuple[int, float, float, bool, bool]:
  """(x, dhat, rhat, ood, has_history) of a group from the calibration."""
  if group.g != int(cal["G"]):
    raise PlanError(f"G={group.g} differs from calibrated G={cal['G']}")
  # Prompt tokens, else prompt chars * calibrated tokens per char.
  x = group.prompt_tokens
  tpc = cal["tokens_per_char"]  # > 0 or None, see `_check_structure`.
  if x is None and group.prompt_chars is not None and tpc is not None:
    x = int(round(group.prompt_chars * float(tpc)))
  if x is None:
    raise PlanError(f"no prompt size for {group.group_id}")
  lo, hi = cal["x_range"]
  margin = float(cal["ood_margin"])
  ood = x < lo / (1.0 + margin) or x > hi * (1.0 + margin)
  # The size prior: the bin with as many edges strictly below x, or OOD.
  b = sum(1 for e in cal["dbins"] if x > e)
  dm = float(cal["dhat_ood"] if ood else cal["dhat_bin"][b])
  rm = float(cal["rhat_ood"] if ood else cal["rhat_bin"][b])
  dm, rm, has_history = _shrink(group.history_key, cal, dm, rm)
  return x, dm, rm, ood, has_history


def _check_coverage(
    feats: list[tuple[int, float, float, bool, bool]], cal: Mapping[str, Any]
) -> None:
  """Raises `_Fallback` if too few groups have history or are in range."""
  n_ood = sum(1 for f in feats if f[3])
  n_nohist = sum(1 for f in feats if not f[4])
  if n_nohist > float(cal["nohist_frac_max"]) * len(feats):
    raise _Fallback(
        "balanced",
        f"{n_nohist}/{len(feats)} groups have no calibration history",
        feats,
    )
  if n_ood > float(cal["ood_batch_frac_max"]) * len(feats):
    raise _Fallback(
        "balanced",
        f"{n_ood}/{len(feats)} groups are out of the calibrated size range",
        feats,
    )


def _best_owner(
    v: Mapping[str, float],
    load: list[dict[str, float]],
    count: list[int],
    quota: list[int],
    rank: list[int],
    eff: Mapping[str, float],
) -> int:
  """The owner with quota left whose normalised max load grows least."""
  cands = []
  for h, q in enumerate(quota):
    if count[h] >= q:
      continue
    qh = float(q)
    s = max((load[h][d] + v[d]) / (eff[d] * qh) for d in eff)
    s2 = sum((load[h][d] + v[d]) / (eff[d] * qh) for d in eff)
    cands.append((s, s2, rank[h], h))
  if not cands:
    raise PlanError("internal: no owner has quota left")
  cands.sort()
  return cands[0][3]


def _place(
    groups: list[_Group],
    feats: list[tuple[int, float, float, bool, bool]],
    cal: Mapping[str, Any],
    quota: list[int],
    seed: int,
) -> list[int]:
  """The calibrated min-max placement of the groups."""
  g_cal = int(cal["G"])
  kappa_prefill = float(cal["kappa_prefill"])
  scale = cal["scale"]
  weight = cal["weight"] or {}
  # Per-group scale of each active dimension divided by its bottleneck
  # weight, in `_DIMS` order.
  eff = {
      d: float(scale[d]) / float(weight.get(d, 1.0))
      for d in _DIMS
      if scale.get(d) and float(weight.get(d, 1.0)) > 0
  }
  vec = []
  for x, dm, rm, _, _ in feats:
    d = g_cal * dm
    vec.append(
        {"p": g_cal * x * kappa_prefill, "d": d, "r": rm, "t": g_cal * x + d}
    )
  num_owners = len(quota)
  start = _h("start-owner", seed) % num_owners
  rank = [(h - start) % num_owners for h in range(num_owners)]
  order = sorted(
      range(len(groups)),
      key=lambda j: (
          -max(vec[j][d] / eff[d] for d in eff),
          _h("r2-tie", seed, groups[j].group_id),
      ),
  )
  load = [{d: 0.0 for d in eff} for _ in range(num_owners)]
  count = [0] * num_owners
  owner = [-1] * len(groups)
  for j in order:
    h = _best_owner(vec[j], load, count, quota, rank, eff)
    owner[j] = h
    count[h] += 1
    for d in eff:
      load[h][d] += vec[j][d]
  return owner


def _run_policy(
    policy: str,
    groups: list[_Group],
    cal: Any,
    quota: list[int],
    seed: int,
) -> tuple[list[int], list[tuple[int, float, float, bool, bool]] | None]:
  """(owner map, calibrated features or None); raises `_Fallback`."""
  num_owners = len(quota)
  if policy == "stride":
    return [j % num_owners for j in range(len(groups))], None
  if policy == "balanced":
    lengths = [g.prompt_chars for g in groups]
    if any(x is None for x in lengths):
      raise _Fallback("stride", "balanced needs prompt_chars for every group")
    return _snake(lengths, num_owners), None
  try:
    _check_structure(cal)
  except PlanError as e:
    raise _Fallback("balanced", f"calibration unusable: {e}") from None
  if not cal["d_reliable"]:
    raise _Fallback(
        "balanced", "calibrated decode predictor failed its reliability gate"
    )
  try:  # Features: a missing size or a G mismatch falls back.
    feats = [_group_features(group, cal) for group in groups]
    _check_coverage(feats, cal)
    return _place(groups, feats, cal, quota, seed), feats
  except PlanError as e:
    raise _Fallback("balanced", str(e)) from None


def _run_with_fallbacks(
    policy: str,
    groups: list[_Group],
    cal: Any,
    quota: list[int],
    seed: int,
) -> tuple[
    list[int],
    str,
    tuple[str, ...],
    list[tuple[int, float, float, bool, bool]] | None,
]:
  """Runs `policy`, then its fallbacks until one succeeds.

  Args:
    policy: The requested policy.
    groups: The groups.
    cal: The calibration, or None.
    quota: Groups per owner.
    seed: The effective seed of the batch.

  Returns:
    (owner map, policy used, fallback chain, the calibrated features if the
    calibrated policy computed them, else None).
  """
  chain, current, feats = [], policy, None
  while True:
    try:
      owner, run_feats = _run_policy(current, groups, cal, quota, seed)
    except _Fallback as fallback:
      chain.append(f"{current}->{fallback.to}: {fallback.why}")
      if fallback.features is not None:
        feats = fallback.features
      current = fallback.to
      continue
    if run_feats is not None:
      feats = run_feats
    return owner, current, tuple(chain), feats


def plan(
    metadata: Sequence[Mapping[str, Any]],
    num_owners: int,
    calibration: Mapping[str, Any] | None,
    seed: int,
    policy: str = "calibrated",
) -> Plan:
  """Assigns every prompt group of a batch to an owner.

  Args:
    metadata: One mapping per prompt group, in batch order. Keys read (all
      others are ignored): "group_id" (unique non-empty str), "history_key"
      (str or None; the group's key in the calibration history), "G" (int >=
      1, completions per group), "prompt_chars" and "prompt_tokens" (int >= 0
      or None; without tokens the calibrated policy estimates them from chars
      and the calibrated tokens per char).
    num_owners: Number of owners (processes), >= 1.
    calibration: A calibration (see `load_calibration`) or None.
    seed: Run seed, int >= 0. The effective seed of a batch is keyed by the
      seed and the sorted group ids, so an identical batch always gets the
      identical plan.
    policy: One of `POLICIES`.

  Returns:
    The plan.

  Raises:
    PlanError: on invalid metadata, owners, seed or policy. A policy that
      cannot run on valid input falls back instead (see the module docstring).
  """
  groups = _clean(metadata)
  seed_value = _int_or_none(seed)
  if seed_value is None:
    raise PlanError("seed must be a non-negative int")
  owners = _int_or_none(num_owners)
  if not owners:
    raise PlanError("num_owners must be a positive int")
  if policy not in POLICIES:
    raise PlanError(f"unknown policy {policy!r}; expected one of {POLICIES}")
  ids = sorted(g.group_id for g in groups)
  seed_value = _h("window-seed-content", seed_value, *ids) >> 1
  quota = _quotas(len(groups), owners, seed_value)
  owner, used, chain, feats = _run_with_fallbacks(
      policy, groups, calibration, quota, seed_value
  )
  counts = [owner.count(o) for o in range(owners)]
  if used == "calibrated" and counts != quota:
    raise PlanError(f"internal: counts {counts} differ from quotas {quota}")
  sha16 = calibration.get("sha16") if isinstance(calibration, Mapping) else None
  return Plan(
      owner_map=owner,
      policy_requested=policy,
      policy_used=used,
      fallback_chain=chain,
      counts=tuple(counts),
      n_history=sum(1 for f in feats if f[4]) if feats else None,
      n_ood=sum(1 for f in feats if f[3]) if feats else None,
      calibration_sha16=sha16 if isinstance(sha16, str) else None,
  )


def route_indices(
    prompts: Sequence[Any],
    process_count: int,
    num_generations: int,
    calibration: Mapping[str, Any] | None,
    seed: int,
    policy: str,
) -> tuple[list[list[int]], Plan]:
  """Partitions the rows of a global prompt batch over processes.

  Each row is one prompt group (the prompt is repeated `num_generations`
  times later, on its process). The history key of a row is
  `prompt_key(prompt)`; its group id is that key for the first occurrence of
  the prompt in the batch and "<key>#<k>" for its k-th repeat. The prompt
  size is `len(prompt)` characters (0 if it has no length), as for
  `prompt_sharding="length_balanced"`; the calibrated policy converts it to
  tokens with the calibrated tokens per char.

  Args:
    prompts: The global batch's prompts, identical on every process.
    process_count: Number of processes.
    num_generations: Completions per prompt (G).
    calibration: A calibration or None.
    seed: Run seed, int >= 0.
    policy: One of `POLICIES`.

  Returns:
    For every process its sorted row indices, and the plan.

  Raises:
    PlanError: see `plan`.
  """
  metadata = []
  occurrences = {}
  for prompt in prompts:
    key = prompt_key(prompt)
    k = occurrences.get(key, 0)
    occurrences[key] = k + 1
    try:
      chars = len(prompt)
    except TypeError:
      chars = 0
    metadata.append({
        "group_id": key if k == 0 else f"{key}#{k}",
        "history_key": key,
        "G": num_generations,
        "prompt_chars": chars,
        "prompt_tokens": None,
    })
  result = plan(metadata, process_count, calibration, seed, policy)
  shards = [[] for _ in range(len(result.counts))]
  for row, owner in enumerate(result.owner_map):
    shards[owner].append(row)
  return shards, result
