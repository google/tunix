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

"""Unit tests for `simulated_autoscaler` policies, actuator seam, and scorecard."""

from __future__ import annotations

from collections.abc import Sequence

from absl.testing import absltest
from tunix.rl.common import otel_registry
from tunix.tests.rl import simulated_autoscaler as auto_lib
from tunix.tests.rl import simulated_elastic_cluster as sim_lib


class _ScriptedActuator:
  """Minimal deterministic `ElasticClusterActuator` backed by scripted ticks."""

  def __init__(
      self, observations: Sequence[auto_lib.AutoscalerObservation]
  ) -> None:
    self._observations = list(observations)
    self._idx = 0
    self.scale_outs: list[str] = []
    self.scale_ins: list[str] = []
    self.replacements: list[str] = []
    self._next_id = 10

  def read_observation(
      self, *, tick: int, now_s: float
  ) -> auto_lib.AutoscalerObservation:
    del tick, now_s
    obs = self._observations[min(self._idx, len(self._observations) - 1)]
    self._idx += 1
    return obs

  def actuate_scale_out(self) -> str:
    wid = f"rollout_{self._next_id}"
    self._next_id += 1
    self.scale_outs.append(wid)
    return wid

  def actuate_scale_in(self, worker_id: str | None = None) -> str:
    victim = worker_id if worker_id is not None else "rollout_victim"
    self.scale_ins.append(victim)
    return victim

  def actuate_replace(self, worker_id: str) -> str:
    self.replacements.append(worker_id)
    return worker_id


def _worker(
    wid: str,
    *,
    sampling: float = 0.0,
    env: float = 0.0,
    paused: float = 0.0,
    running: float | None = 0.0,
    waiting: float | None = 0.0,
    kv: float | None = 0.2,
    decode_tokens: float | None = 100.0,
    stale: bool = False,
) -> auto_lib.WorkerObservation:
  return auto_lib.WorkerObservation(
      worker_id=wid,
      sampling=sampling,
      env=env,
      paused=paused,
      vllm_running=running,
      vllm_waiting=waiting,
      kv_usage=kv,
      decode_tokens=decode_tokens,
      is_stale_series=stale,
  )


class SimulatedAutoscalerTest(absltest.TestCase):

  def test_bounds_and_config_validation_fail_fast(self):
    with self.assertRaises(ValueError):
      auto_lib.AutoscalerBounds(min_replicas=0, max_replicas=2)
    with self.assertRaises(ValueError):
      auto_lib.AutoscalerBounds(min_replicas=3, max_replicas=2)
    with self.assertRaises(ValueError):
      auto_lib.AutoscalerBounds(min_replicas=True, max_replicas=2)  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      auto_lib.AutoscalerConfig(scale_out_kv_threshold=1.5)
    with self.assertRaises(ValueError):
      auto_lib.AutoscalerConfig(scale_out_idle_threshold_s=float("nan"))
    with self.assertRaises(ValueError):
      auto_lib.AutoscalerConfig(scale_in_stabilization_ticks=0)
    with self.assertRaises(ValueError):
      auto_lib.AutoscalerConfig(floor_guard_surge_ratio=0.0)

  def test_step0_warmup_scale_out_and_scale_in_lock(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=3),
        scale_in_stabilization_ticks=1,
    )
    # Tick 0: slow Step 0 warmup idle -> scales out from 1 -> 2.
    # Tick 1: 2 active workers on Step 0 with 0 load -> Guarded locks scale-in,
    # while Minimal shrinks prematurely during Step 0.
    obs_list = [
        auto_lib.AutoscalerObservation(
            tick=0,
            now_s=1.0,
            active_workers=1,
            training_step=0,
            trainer_warmup_idle_s=5.0,
            workers=(_worker("rollout_0", sampling=1.0, kv=0.4),),
            active_worker_ids=("rollout_0",),
        ),
        auto_lib.AutoscalerObservation(
            tick=1,
            now_s=2.0,
            active_workers=2,
            training_step=0,
            trainer_warmup_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
    ]
    g_act = _ScriptedActuator(obs_list)
    g_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.GuardedKedaPolicy(cfg), actuator=g_act, config=cfg
    )
    d0 = g_auto.step(now_s=1.0)
    d1 = g_auto.step(now_s=2.0)
    self.assertEqual(d0.action, "scale_out")
    self.assertEqual(d0.reason, "warmup_idle_scale_out")
    self.assertEqual(d1.action, "hold")
    self.assertEqual(d1.veto, "step0_scale_in_lock")

    m_act = _ScriptedActuator(obs_list)
    m_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.MinimalKedaPolicy(cfg), actuator=m_act, config=cfg
    )
    self.assertEqual(m_auto.step(now_s=1.0).action, "scale_out")
    self.assertEqual(m_auto.step(now_s=2.0).action, "scale_in")

  def test_slow_cold_boot_duplicate_boot_guard(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=4),
        scale_out_cooldown_ticks=0,
    )
    # 1 active worker under pressure; 1 joining worker boots for 3 ticks.
    obs_list = [
        auto_lib.AutoscalerObservation(
            tick=i,
            now_s=float(i),
            active_workers=1,
            registered_workers=1 if i < 2 else 0,
            pending_weight_sync_workers=0 if i < 2 else 1,
            training_step=1,
            trainer_steady_idle_s=5.0,
            workers=(
                _worker(
                    "rollout_0",
                    sampling=2.0,
                    waiting=2.0,
                    kv=0.8,
                    decode_tokens=100.0 + i * 50.0,
                ),
            ),
            active_worker_ids=("rollout_0",),
        )
        for i in range(3)
    ]
    g_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.GuardedKedaPolicy(cfg),
        actuator=_ScriptedActuator(obs_list),
        config=cfg,
    )
    for i in range(3):
      dec = g_auto.step(now_s=float(i))
      self.assertEqual(dec.action, "hold")
      self.assertEqual(dec.veto, "joining_in_progress")
      self.assertEqual(dec.target_replicas, 2)
    self.assertEqual(g_auto.scorecard().wasted_boots, 0)

    m_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.MinimalKedaPolicy(cfg),
        actuator=_ScriptedActuator(obs_list),
        config=cfg,
    )
    for i in range(3):
      self.assertEqual(m_auto.step(now_s=float(i)).action, "scale_out")
    self.assertEqual(m_auto.scorecard().wasted_boots, 3)

  def test_prometheus_stale_series_and_absent_metric_hold(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=3, max_replicas=4)
    )
    # 1 of 3 workers killed with stale Prometheus series still visible:
    # orchestrator active_workers == 2 < min_replicas=3, while observed == 3.
    stale_obs = auto_lib.AutoscalerObservation(
        tick=0,
        now_s=10.0,
        active_workers=2,
        training_step=1,
        trainer_steady_idle_s=0.0,
        workers=(
            _worker("rollout_0", sampling=1.0),
            _worker("rollout_1", sampling=1.0),
            _worker("rollout_2", sampling=1.0, stale=True),
        ),
        active_worker_ids=("rollout_0", "rollout_1"),
    )
    absent_obs = auto_lib.AutoscalerObservation(
        tick=1,
        now_s=11.0,
        active_workers=0,
        training_step=0,
        metrics_absent=True,
    )
    g_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.GuardedKedaPolicy(cfg),
        actuator=_ScriptedActuator([stale_obs, absent_obs]),
        config=cfg,
    )
    d0 = g_auto.step(now_s=10.0)
    d1 = g_auto.step(now_s=11.0)
    self.assertEqual(d0.action, "scale_out")
    self.assertEqual(d0.reason, "below_min_replicas")
    self.assertEqual(d1.action, "hold")
    self.assertEqual(d1.veto, "absent_metrics")

    # Minimal trusts stale Prometheus count (3) and misses replacement.
    m_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.MinimalKedaPolicy(cfg),
        actuator=_ScriptedActuator([stale_obs]),
        config=cfg,
    )
    self.assertEqual(m_auto.step(now_s=10.0).action, "hold")

  def test_sync_valley_window_and_n_minus_1_kv_headroom_vetoes(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=4),
        scale_in_stabilization_ticks=1,
        valley_window_ticks=3,
        scale_in_kv_headroom_threshold=0.70,
    )
    obs_list = [
        # Tick 0: busy sampling.
        auto_lib.AutoscalerObservation(
            tick=0,
            now_s=1.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=2.0, kv=0.3),
                _worker("rollout_1", sampling=2.0, kv=0.3),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
        # Tick 1: brief partial_rollout=False sync valley (0 sampling).
        auto_lib.AutoscalerObservation(
            tick=1,
            now_s=2.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.2),
                _worker("rollout_1", sampling=0.0, kv=0.2),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
        # Ticks 2-3: long-context low-slot (1 slot across 2 workers) high-KV
        # (avg=0.45 -> projected N-1=0.90 > 0.70) vetoes unsafe shrink.
        auto_lib.AutoscalerObservation(
            tick=2,
            now_s=3.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker(
                    "rollout_0", sampling=1.0, kv=0.45, decode_tokens=150.0
                ),
                _worker(
                    "rollout_1", sampling=0.0, kv=0.45, decode_tokens=150.0
                ),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
        auto_lib.AutoscalerObservation(
            tick=3,
            now_s=4.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker(
                    "rollout_0", sampling=1.0, kv=0.45, decode_tokens=200.0
                ),
                _worker(
                    "rollout_1", sampling=0.0, kv=0.45, decode_tokens=150.0
                ),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
    ]
    g_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.GuardedKedaPolicy(cfg),
        actuator=_ScriptedActuator(obs_list),
        config=cfg,
    )
    self.assertEqual(g_auto.step(now_s=1.0).action, "hold")
    d1 = g_auto.step(now_s=2.0)
    self.assertEqual(d1.veto, "sync_valley_window")
    d2 = g_auto.step(now_s=3.0)
    self.assertEqual(d2.action, "hold")
    self.assertEqual(d2.veto, "kv_headroom_n_minus_1")
    d3 = g_auto.step(now_s=4.0)
    self.assertEqual(d3.action, "hold")
    self.assertEqual(d3.veto, "kv_headroom_n_minus_1")

  def test_cold_sandbox_and_weight_sync_pause_vetoes_vs_minimal(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=4),
        scale_out_cooldown_ticks=0,
    )
    obs_list = [
        # Tick 0: Cold sandbox stall (3 env, 1 sampling, low KV, 0 waiting).
        auto_lib.AutoscalerObservation(
            tick=0,
            now_s=1.0,
            active_workers=1,
            training_step=1,
            trainer_steady_idle_s=6.0,
            workers=(
                _worker(
                    "rollout_0", sampling=1.0, env=3.0, waiting=0.0, kv=0.05
                ),
            ),
            active_worker_ids=("rollout_0",),
        ),
        # Tick 1: Weight-sync pause (paused=2, sampling=0, idle high).
        auto_lib.AutoscalerObservation(
            tick=1,
            now_s=2.0,
            active_workers=1,
            training_step=1,
            trainer_steady_idle_s=6.0,
            workers=(
                _worker(
                    "rollout_0", sampling=0.0, paused=2.0, waiting=1.0, kv=0.4
                ),
            ),
            active_worker_ids=("rollout_0",),
        ),
    ]
    g_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.GuardedKedaPolicy(cfg),
        actuator=_ScriptedActuator(obs_list),
        config=cfg,
    )
    self.assertEqual(g_auto.step(now_s=1.0).veto, "cold_sandbox_stall")
    self.assertEqual(g_auto.step(now_s=2.0).veto, "weight_sync_pause")
    self.assertEqual(g_auto.scorecard().wasted_boots, 0)

    m_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.MinimalKedaPolicy(cfg),
        actuator=_ScriptedActuator(obs_list),
        config=cfg,
    )
    self.assertEqual(m_auto.step(now_s=1.0).action, "scale_out")
    self.assertEqual(m_auto.step(now_s=2.0).action, "scale_out")
    self.assertEqual(m_auto.scorecard().wasted_boots, 2)

  def test_floor_guard_latch_and_demand_surge_and_scale_in_reset(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=4),
        scale_out_cooldown_ticks=0,
        floor_guard_min_gain_ratio=0.10,
        floor_guard_surge_ratio=0.50,
    )
    obs_list = [
        # Tick 0: Step 1 committed at N=1 (T=10.0s) under pressure -> 1 -> 2.
        auto_lib.AutoscalerObservation(
            tick=0,
            now_s=10.0,
            active_workers=1,
            training_step=1,
            last_step_duration_s=10.0,
            trainer_steady_idle_s=5.0,
            workers=(_worker("rollout_0", sampling=2.0, decode_tokens=100.0),),
            active_worker_ids=("rollout_0",),
        ),
        # Tick 1: Step 2 at N=2 (T=9.8s, gain=2% < 10%) -> latch & veto 2 -> 3.
        auto_lib.AutoscalerObservation(
            tick=1,
            now_s=20.0,
            active_workers=2,
            training_step=2,
            last_step_duration_s=9.8,
            trainer_steady_idle_s=5.0,
            workers=(
                _worker("rollout_0", sampling=1.0, decode_tokens=200.0),
                _worker("rollout_1", sampling=1.0, decode_tokens=150.0),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
        # Tick 2: Demand surges >= 50% (2 -> 4) -> latch resets, allows 2 -> 3.
        auto_lib.AutoscalerObservation(
            tick=2,
            now_s=30.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=5.0,
            workers=(
                _worker("rollout_0", sampling=2.0, decode_tokens=300.0),
                _worker("rollout_1", sampling=2.0, decode_tokens=250.0),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
    ]
    g_policy = auto_lib.GuardedKedaPolicy(cfg)
    g_auto = auto_lib.SimulatedAutoscaler(
        policy=g_policy, actuator=_ScriptedActuator(obs_list), config=cfg
    )
    self.assertEqual(g_auto.step(now_s=10.0).action, "scale_out")
    d1 = g_auto.step(now_s=20.0)
    self.assertEqual(d1.action, "hold")
    self.assertEqual(d1.veto, "floor_guard_latched")
    self.assertTrue(g_policy.floor_guard_latched)
    d2 = g_auto.step(now_s=30.0)
    self.assertEqual(d2.action, "scale_out")
    self.assertFalse(g_policy.floor_guard_latched)

    # Minimal ignores Floor Guard and wastes a boot on Tick 1.
    m_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.MinimalKedaPolicy(cfg),
        actuator=_ScriptedActuator(obs_list[:2]),
        config=cfg,
    )
    self.assertEqual(m_auto.step(now_s=10.0).action, "scale_out")
    self.assertEqual(m_auto.step(now_s=20.0).action, "scale_out")
    self.assertEqual(m_auto.scorecard().wasted_boots, 1)

  def test_hung_sampler_evict_not_scale_out_veto(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=4),
        hung_decode_stall_ticks=2,
        scale_out_cooldown_ticks=0,
    )
    obs_list = [
        auto_lib.AutoscalerObservation(
            tick=0,
            now_s=1.0,
            active_workers=1,
            training_step=1,
            trainer_steady_idle_s=1.0,
            workers=(_worker("rollout_0", sampling=1.0, decode_tokens=0.0),),
            active_worker_ids=("rollout_0",),
        ),
        auto_lib.AutoscalerObservation(
            tick=1,
            now_s=2.0,
            active_workers=1,
            training_step=1,
            trainer_steady_idle_s=6.0,
            workers=(_worker("rollout_0", sampling=1.0, decode_tokens=0.0),),
            active_worker_ids=("rollout_0",),
        ),
    ]
    g_act = _ScriptedActuator(obs_list)
    g_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.GuardedKedaPolicy(cfg), actuator=g_act, config=cfg
    )
    self.assertEqual(g_auto.step(now_s=1.0).action, "hold")
    d1 = g_auto.step(now_s=2.0)
    self.assertEqual(d1.action, "replace")
    self.assertEqual(d1.veto, "hung_sampler_replace")
    self.assertEqual(d1.victim_worker_id, "rollout_0")
    self.assertEqual(g_act.replacements, ["rollout_0"])
    self.assertEqual(g_auto.scorecard().wasted_boots, 0)

    m_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.MinimalKedaPolicy(cfg),
        actuator=_ScriptedActuator(obs_list),
        config=cfg,
    )
    m_auto.step(now_s=1.0)
    self.assertEqual(m_auto.step(now_s=2.0).action, "scale_out")
    self.assertEqual(m_auto.scorecard().wasted_boots, 1)

  def test_off_policy_stale_drop_trigger_and_shrink_veto(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=2),
        scale_in_stabilization_ticks=2,
        scale_out_cooldown_ticks=0,
    )
    obs_list = [
        # Tick 0: baseline skipped=0, steady idle masked at 0.0.
        auto_lib.AutoscalerObservation(
            tick=0,
            now_s=1.0,
            active_workers=1,
            training_step=2,
            trainer_steady_idle_s=0.0,
            workers=(_worker("rollout_0", sampling=1.0),),
            active_worker_ids=("rollout_0",),
            skipped_prompt_count=0,
        ),
        # Tick 1: stale drop (0 -> 2) with steady idle 0.0 -> scales 1 -> 2.
        auto_lib.AutoscalerObservation(
            tick=1,
            now_s=2.0,
            active_workers=1,
            training_step=2,
            trainer_steady_idle_s=0.0,
            workers=(_worker("rollout_0", sampling=1.0),),
            active_worker_ids=("rollout_0",),
            skipped_prompt_count=2,
        ),
        # Tick 2: 2 workers, idle 0.0, sampling=0 -> recent stale drop vetoes
        # shrink.
        auto_lib.AutoscalerObservation(
            tick=2,
            now_s=3.0,
            active_workers=2,
            training_step=3,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
            skipped_prompt_count=2,
        ),
    ]
    g_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.GuardedKedaPolicy(cfg),
        actuator=_ScriptedActuator(obs_list),
        config=cfg,
    )
    self.assertEqual(g_auto.step(now_s=1.0).action, "hold")
    d1 = g_auto.step(now_s=2.0)
    self.assertEqual(d1.action, "scale_out")
    self.assertEqual(d1.reason, "stale_drop_scale_out")
    d2 = g_auto.step(now_s=3.0)
    self.assertEqual(d2.action, "hold")
    self.assertEqual(d2.veto, "stale_drop_shrink_veto")

  def test_live_cap_edits_pause_resume_and_kueue_preemption(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=3),
        scale_out_cooldown_ticks=0,
    )
    obs_list = [
        # Tick 0: paused -> holds despite pressure.
        auto_lib.AutoscalerObservation(
            tick=0,
            now_s=1.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=6.0,
            workers=(
                _worker("rollout_0", sampling=1.0, decode_tokens=10.0),
                _worker("rollout_1", sampling=1.0, decode_tokens=10.0),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
        # Tick 1: resumed with live max_replicas=1 -> scales in 2 -> 1.
        auto_lib.AutoscalerObservation(
            tick=1,
            now_s=2.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=6.0,
            workers=(
                _worker("rollout_0", sampling=1.0, decode_tokens=20.0),
                _worker("rollout_1", sampling=1.0, decode_tokens=20.0),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
        # Tick 2: Kueue preempted cap=1 holds at 1 despite max_replicas=3.
        auto_lib.AutoscalerObservation(
            tick=2,
            now_s=3.0,
            active_workers=1,
            training_step=2,
            trainer_steady_idle_s=6.0,
            workers=(_worker("rollout_0", sampling=1.0, decode_tokens=30.0),),
            active_worker_ids=("rollout_0",),
        ),
        # Tick 3: Kueue quota restored -> scales out 1 -> 2.
        auto_lib.AutoscalerObservation(
            tick=3,
            now_s=4.0,
            active_workers=1,
            training_step=2,
            trainer_steady_idle_s=6.0,
            workers=(_worker("rollout_0", sampling=1.0, decode_tokens=40.0),),
            active_worker_ids=("rollout_0",),
        ),
    ]
    act = _ScriptedActuator(obs_list)
    auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.GuardedKedaPolicy(cfg), actuator=act, config=cfg
    )
    auto.pause()
    d0 = auto.step(now_s=1.0)
    self.assertEqual(d0.action, "hold")
    self.assertEqual(d0.veto, "paused_by_operator")

    auto.resume()
    auto.set_bounds(max_replicas=1)
    d1 = auto.step(now_s=2.0)
    self.assertEqual(d1.action, "scale_in")
    self.assertEqual(d1.reason, "above_max_replicas")

    auto.set_bounds(max_replicas=3)
    victim = auto.kueue_preempt("rollout_1", cap_replicas=1)
    self.assertEqual(victim, "rollout_1")
    d2 = auto.step(now_s=3.0)
    self.assertEqual(d2.action, "hold")
    self.assertEqual(d2.reason, "at_max_replicas")

    auto.kueue_restore_quota()
    d3 = auto.step(now_s=4.0)
    self.assertEqual(d3.action, "scale_out")
    sc = auto.scorecard()
    self.assertEqual(sc.ticks, 4)
    self.assertEqual(sc.scale_in_count, 1)
    self.assertEqual(sc.scale_out_count, 1)
    self.assertEqual(sc.veto_counts["paused_by_operator"], 1)

  def test_extract_observation_from_snapshot_and_step_duration_delta(self):
    snap = sim_lib.ElasticMetricSnapshot({
        otel_registry.FT_FLEET_WORKERS_SPEC.name: [
            (2.0, None, {"status": "active"}),
            (1.0, None, {"status": "registered"}),
            (0.0, None, {"status": "pending_weight_sync"}),
        ],
        otel_registry.TRAINER_IDLE_CURRENT_SPEC.name: [
            (1.5, None, {"worker_id": "trainer_0", "phase": "steady"}),
        ],
        otel_registry.ORCHESTRATOR_STEP_SPEC.name: [
            (2.0, None, {"mode": "train"}),
        ],
        otel_registry.ORCHESTRATOR_STEP_DURATION_SPEC.name: [
            (18.0, 2, {"mode": "train"}),
        ],
        otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC.name: [
            # Live rollout_0 precedes stale rollout_0 and stale rollout_2.
            (0.0, None, {"worker_id": "rollout_0", "phase": "sampling"}),
            (2.0, None, {"worker_id": "rollout_0", "phase": "sampling"}),
            (1.0, None, {"worker_id": "rollout_2", "phase": "sampling"}),
        ],
        otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC.name: [
            (0.35, None, {"worker_id": "rollout_0"}),
            (0.85, None, {"worker_id": "rollout_2"}),
        ],
    })
    obs, dur_sum, dur_count = auto_lib.extract_observation_from_snapshot(
        snap,
        tick=5,
        now_s=50.0,
        active_worker_ids=("rollout_0", "rollout_1"),
        skipped_prompt_count=3,
        prev_step_duration_sum=10.0,
        prev_step_duration_count=1,
    )
    self.assertEqual(dur_sum, 18.0)
    self.assertEqual(dur_count, 2)
    self.assertAlmostEqual(obs.last_step_duration_s or 0.0, 8.0)
    self.assertEqual(obs.active_workers, 2)
    self.assertEqual(obs.joining_workers, 1)
    self.assertEqual(obs.skipped_prompt_count, 3)
    self.assertFalse(obs.metrics_absent)
    # Live rollout_0 uses index-0 reading (0.0), ignoring stale duplicate.
    self.assertEqual(obs.total_sampling, 0.0)
    self.assertAlmostEqual(obs.avg_kv_usage or 0.0, 0.35)
    # Stale rollout_2 stays visible in raw workers for MinimalKedaPolicy.
    self.assertEqual(obs.observed_worker_count, 2)
    self.assertEqual(obs.raw_total_sampling, 1.0)

    # Absent core metrics flag `metrics_absent=True`.
    empty_obs, _, _ = auto_lib.extract_observation_from_snapshot(
        sim_lib.ElasticMetricSnapshot({}),
        tick=6,
        now_s=60.0,
        active_worker_ids=(),
    )
    self.assertTrue(empty_obs.metrics_absent)

  def test_scale_out_and_scale_in_cooldown_and_stabilization_boundaries(self):
    # Regression test for R1.1: cooldown=N holds for N full ticks between
    # actions (`scale_out_cooldown_ticks=1`, `scale_in_cooldown_ticks=2`).
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=4),
        scale_out_cooldown_ticks=1,
        scale_in_cooldown_ticks=2,
        scale_in_stabilization_ticks=2,
        valley_window_ticks=1,
    )
    obs_list = [
        # Tick 0: scale_out 1 -> 2.
        auto_lib.AutoscalerObservation(
            tick=0,
            now_s=1.0,
            active_workers=1,
            training_step=2,
            trainer_steady_idle_s=5.0,
            workers=(_worker("rollout_0", sampling=1.0, decode_tokens=10.0),),
            active_worker_ids=("rollout_0",),
        ),
        # Tick 1: held by 1-tick scale_out_cooldown.
        auto_lib.AutoscalerObservation(
            tick=1,
            now_s=2.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=5.0,
            workers=(
                _worker("rollout_0", sampling=1.0, decode_tokens=20.0),
                _worker("rollout_1", sampling=1.0, decode_tokens=20.0),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
        # Tick 2: cooldown expired -> scale_out 2 -> 3.
        auto_lib.AutoscalerObservation(
            tick=2,
            now_s=3.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=5.0,
            workers=(
                _worker("rollout_0", sampling=1.0, decode_tokens=30.0),
                _worker("rollout_1", sampling=1.0, decode_tokens=30.0),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
        # Tick 3: sustained low load tick 1 -> stabilizing.
        auto_lib.AutoscalerObservation(
            tick=3,
            now_s=4.0,
            active_workers=3,
            training_step=3,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, kv=0.1),
                _worker("rollout_2", sampling=0.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1", "rollout_2"),
        ),
        # Tick 4: sustained low load tick 2 -> scale_in 3 -> 2.
        auto_lib.AutoscalerObservation(
            tick=4,
            now_s=5.0,
            active_workers=3,
            training_step=3,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, kv=0.1),
                _worker("rollout_2", sampling=0.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1", "rollout_2"),
        ),
        # Tick 5: stabilizing tick 1 at 2 workers.
        auto_lib.AutoscalerObservation(
            tick=5,
            now_s=6.0,
            active_workers=2,
            training_step=3,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
        # Tick 6: stabilized (streak=2), but (6 - 4) <= 2 -> scale_in_cooldown.
        auto_lib.AutoscalerObservation(
            tick=6,
            now_s=7.0,
            active_workers=2,
            training_step=3,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
        # Tick 7: cooldown expired (7 - 4 = 3 > 2) -> scale_in 2 -> 1.
        auto_lib.AutoscalerObservation(
            tick=7,
            now_s=8.0,
            active_workers=2,
            training_step=3,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
    ]
    auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.GuardedKedaPolicy(cfg),
        actuator=_ScriptedActuator(obs_list),
        config=cfg,
    )
    decisions = [auto.step(now_s=float(i + 1)) for i in range(len(obs_list))]
    self.assertEqual(decisions[0].action, "scale_out")
    self.assertEqual(decisions[1].reason, "scale_out_cooldown")
    self.assertEqual(decisions[2].action, "scale_out")
    self.assertEqual(decisions[3].reason, "scale_in_stabilizing")
    self.assertEqual(decisions[4].action, "scale_in")
    self.assertEqual(decisions[4].reason, "sustained_low_load_scale_in")
    self.assertEqual(decisions[5].reason, "scale_in_stabilizing")
    self.assertEqual(decisions[6].reason, "scale_in_cooldown")
    self.assertEqual(decisions[7].action, "scale_in")

    sc = auto.scorecard()
    self.assertEqual(sc.ticks, 8)
    self.assertEqual(sc.scale_out_count, 2)
    self.assertEqual(sc.scale_in_count, 2)
    self.assertEqual(sc.wasted_boots, 0)
    self.assertEqual(sc.thrash_count, 1)  # Tick 2 scale_out -> Tick 4 scale_in
    self.assertEqual(sc.simulated_chip_steps, 17.0)
    self.assertEqual(sc.trainer_idle_ticks, 3)
    self.assertAlmostEqual(sc.trainer_idle_share, 3.0 / 8.0)

  def test_stale_drop_shrink_veto_duration_and_at_max_replicas(self):
    # Regression test for R1.2: `scale_in_stabilization_ticks=1` still vetoes
    # shrink on the full subsequent tick and at `max_replicas`.
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=2),
        scale_in_stabilization_ticks=1,
        scale_in_cooldown_ticks=0,
        valley_window_ticks=1,
    )
    obs_list = [
        # Tick 0: baseline skipped=0 at max_replicas=2.
        auto_lib.AutoscalerObservation(
            tick=0,
            now_s=1.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
            skipped_prompt_count=0,
        ),
        # Tick 1: stale drop at max_replicas -> holds with shrink veto.
        auto_lib.AutoscalerObservation(
            tick=1,
            now_s=2.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
            skipped_prompt_count=1,
        ),
        # Tick 2: 1 full tick after stale drop -> still vetoed.
        auto_lib.AutoscalerObservation(
            tick=2,
            now_s=3.0,
            active_workers=2,
            training_step=3,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
            skipped_prompt_count=1,
        ),
        # Tick 3: hold expired -> low load now scales in.
        auto_lib.AutoscalerObservation(
            tick=3,
            now_s=4.0,
            active_workers=2,
            training_step=3,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
            skipped_prompt_count=1,
        ),
    ]
    policy = auto_lib.GuardedKedaPolicy(cfg)
    d0 = policy.evaluate(obs_list[0], cfg.bounds)
    self.assertEqual(d0.action, "scale_in")
    d1 = policy.evaluate(obs_list[1], cfg.bounds)
    self.assertEqual(d1.action, "hold")
    self.assertEqual(d1.reason, "stale_drop_at_max_replicas")
    self.assertEqual(d1.veto, "stale_drop_shrink_veto")
    d2 = policy.evaluate(obs_list[2], cfg.bounds)
    self.assertEqual(d2.action, "hold")
    self.assertEqual(d2.veto, "stale_drop_shrink_veto")
    d3 = policy.evaluate(obs_list[3], cfg.bounds)
    self.assertEqual(d3.action, "scale_in")

  def test_floor_guard_resets_on_scale_in_and_kueue_preempt(self):
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=1, max_replicas=4),
        scale_out_cooldown_ticks=0,
        floor_guard_min_gain_ratio=0.10,
    )
    obs_list = [
        auto_lib.AutoscalerObservation(
            tick=0,
            now_s=1.0,
            active_workers=1,
            training_step=1,
            last_step_duration_s=10.0,
            trainer_steady_idle_s=5.0,
            workers=(_worker("rollout_0", sampling=1.0, decode_tokens=10.0),),
            active_worker_ids=("rollout_0",),
        ),
        auto_lib.AutoscalerObservation(
            tick=1,
            now_s=2.0,
            active_workers=2,
            training_step=2,
            last_step_duration_s=9.9,
            trainer_steady_idle_s=5.0,
            workers=(
                _worker("rollout_0", sampling=1.0, decode_tokens=20.0),
                _worker("rollout_1", sampling=1.0, decode_tokens=20.0),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
    ]
    policy = auto_lib.GuardedKedaPolicy(cfg)
    auto = auto_lib.SimulatedAutoscaler(
        policy=policy, actuator=_ScriptedActuator(obs_list), config=cfg
    )
    auto.step(now_s=1.0)
    self.assertEqual(auto.step(now_s=2.0).veto, "floor_guard_latched")
    self.assertTrue(policy.floor_guard_latched)
    auto.kueue_preempt("rollout_1")
    self.assertFalse(policy.floor_guard_latched)

    # Also verify direct scale_in event resets latch.
    policy.on_scale_event("scale_in")
    self.assertFalse(policy.floor_guard_latched)

  def test_autoscaler_audit_alignment_for_absent_paused_and_floor_scale_out(
      self,
  ):
    # Regression test for R1.3: absent/paused ticks do not wipe hung-worker
    # streaks, absent-metric scale-out counts as wasted, while hard-floor
    # `below_min_replicas` and `stale_drop_scale_out` are NOT wasted.
    cfg = auto_lib.AutoscalerConfig(
        bounds=auto_lib.AutoscalerBounds(min_replicas=2, max_replicas=4),
        scale_out_cooldown_ticks=0,
        hung_decode_stall_ticks=2,
    )
    obs_list = [
        # Tick 0: below min_replicas (1 < 2) while env stalled -> NOT wasted.
        auto_lib.AutoscalerObservation(
            tick=0,
            now_s=1.0,
            active_workers=1,
            training_step=1,
            trainer_steady_idle_s=5.0,
            workers=(
                _worker(
                    "rollout_0",
                    sampling=1.0,
                    env=3.0,
                    kv=0.1,
                    decode_tokens=0.0,
                ),
            ),
            active_worker_ids=("rollout_0",),
        ),
        # Tick 1: absent metrics -> audit skips wiping rollout_0 stall streak.
        auto_lib.AutoscalerObservation(
            tick=1,
            now_s=2.0,
            active_workers=0,
            training_step=1,
            metrics_absent=True,
        ),
        # Tick 2: paused -> audit skips updating while paused.
        auto_lib.AutoscalerObservation(
            tick=2,
            now_s=3.0,
            active_workers=2,
            training_step=1,
            workers=(
                _worker("rollout_0", sampling=0.0, decode_tokens=0.0),
                _worker("rollout_1", sampling=0.0, decode_tokens=0.0),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
        ),
        # Tick 3: stale-drop scale-out behind cold sandbox -> NOT wasted.
        auto_lib.AutoscalerObservation(
            tick=3,
            now_s=4.0,
            active_workers=2,
            training_step=2,
            trainer_steady_idle_s=0.0,
            workers=(
                _worker("rollout_0", sampling=0.0, env=3.0, kv=0.1),
                _worker("rollout_1", sampling=0.0, env=3.0, kv=0.1),
            ),
            active_worker_ids=("rollout_0", "rollout_1"),
            skipped_prompt_count=2,
        ),
    ]
    g_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.GuardedKedaPolicy(cfg),
        actuator=_ScriptedActuator(obs_list),
        config=cfg,
    )
    self.assertEqual(g_auto.step(now_s=1.0).reason, "below_min_replicas")
    self.assertEqual(g_auto.step(now_s=2.0).veto, "absent_metrics")
    g_auto.pause()
    self.assertEqual(g_auto.step(now_s=3.0).veto, "paused_by_operator")
    g_auto.resume()
    self.assertEqual(g_auto.step(now_s=4.0).reason, "stale_drop_scale_out")
    self.assertEqual(g_auto.scorecard().wasted_boots, 0)

    # Minimal scaling out when metrics_absent=True counts as wasted_boots.
    m_auto = auto_lib.SimulatedAutoscaler(
        policy=auto_lib.MinimalKedaPolicy(cfg),
        actuator=_ScriptedActuator([obs_list[1]]),
        config=cfg,
    )
    self.assertEqual(m_auto.step(now_s=2.0).action, "scale_out")
    self.assertEqual(m_auto.scorecard().wasted_boots, 1)

  def test_simulated_elastic_cluster_actuator_ordering_validation_and_actions(
      self,
  ):
    class _FakeInfo:

      def __init__(self, wid: str) -> None:
        self.worker_id = wid

    class _FakeRegistry:

      def __init__(self, wids: list[str]) -> None:
        self.wids = wids

      def targets(self, *, role, statuses):
        del role, statuses
        return [(_FakeInfo(w), None) for w in self.wids]

    class _FakeOrch:

      def __init__(self, wids: list[str]) -> None:
        self.registry = _FakeRegistry(wids)

    class _FakeSim:

      def __init__(self, wids: list[str]) -> None:
        self.orchestrator = _FakeOrch(wids)
        self.calls: list[tuple[str, object]] = []

      def read_metrics(self, *, now_s=None, include_stale=True):
        self.calls.append(("read_metrics", (now_s, include_stale)))
        return sim_lib.ElasticMetricSnapshot({})

      def scale_out(self) -> str:
        self.calls.append(("scale_out", None))
        return "rollout_11"

      def scale_in(self, wid: str, *, mode, grace, stale_ttl_s) -> None:
        self.calls.append(("scale_in", (wid, mode, grace, stale_ttl_s)))

      def restart_worker(self, wid: str, *, override: bool = True) -> None:
        self.calls.append(("restart_worker", (wid, override)))

    fake_sim = _FakeSim(["rollout_10", "rollout_2", "rollout_0"])
    with self.assertRaises(ValueError):
      auto_lib.SimulatedElasticClusterActuator(
          fake_sim,  # type: ignore[arg-type]
          scale_in_mode="invalid",  # type: ignore[arg-type]
      )
    with self.assertRaises(ValueError):
      auto_lib.SimulatedElasticClusterActuator(
          fake_sim,  # type: ignore[arg-type]
          scale_in_grace_s=-0.1,
      )
    with self.assertRaises(ValueError):
      auto_lib.SimulatedElasticClusterActuator(
          fake_sim,  # type: ignore[arg-type]
          stale_ttl_s=float("nan"),
      )

    act = auto_lib.SimulatedElasticClusterActuator(
        fake_sim,  # type: ignore[arg-type]
        scale_in_mode="sigterm",
        scale_in_grace_s=0.1,
        stale_ttl_s=30.0,
    )
    # Numeric ordinal sort places rollout_10 after rollout_2.
    self.assertEqual(
        act.active_rollout_worker_ids(),
        ["rollout_0", "rollout_2", "rollout_10"],
    )
    obs = act.read_observation(tick=0, now_s=12.0)
    self.assertTrue(obs.metrics_absent)
    self.assertEqual(act.actuate_scale_out(), "rollout_11")
    self.assertEqual(act.actuate_scale_in(), "rollout_10")
    self.assertEqual(act.actuate_replace("rollout_2"), "rollout_2")
    self.assertEqual(
        fake_sim.calls,
        [
            ("read_metrics", (12.0, True)),
            ("scale_out", None),
            ("scale_in", ("rollout_10", "sigterm", 0.1, 30.0)),
            ("restart_worker", ("rollout_2", True)),
        ],
    )

    empty_act = auto_lib.SimulatedElasticClusterActuator(
        _FakeSim([]),  # type: ignore[arg-type]
    )
    with self.assertRaises(RuntimeError):
      empty_act.actuate_scale_in()


if __name__ == "__main__":
  absltest.main()
