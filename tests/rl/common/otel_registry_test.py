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

import itertools

from absl.testing import absltest
from tunix.rl.common import otel_registry


class OtelRegistryTest(absltest.TestCase):

  def test_spec_defaults_and_validation(self):
    spec = otel_registry.InstrumentSpec(
        name="tunix.test.latency",
        kind="histogram",
        role="rollout",
        unit="s",
        description="Test latency.",
    )
    self.assertEqual(spec.effective_y_label, "s")
    self.assertEqual(
        spec.effective_aggregations,
        (("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),),
    )

    with self.assertRaisesRegex(ValueError, "invalid for 'counter'"):
      otel_registry.InstrumentSpec(
          name="tunix.test.bad",
          kind="counter",
          role="rollout",
          unit="1",
          description="Bad.",
          aggregations=(("ALIGN_MEAN", "REDUCE_MEAN"),),
      )

    with self.assertRaisesRegex(ValueError, "high-cardinality"):
      otel_registry.InstrumentSpec(
          name="tunix.test.card",
          kind="gauge",
          role="rollout",
          unit="1",
          description="Bad label.",
          group_by=("worker_id",),
      )

    with self.assertRaisesRegex(ValueError, "invalid category"):
      otel_registry.InstrumentSpec(
          name="tunix.test.cat",
          kind="gauge",
          role="rollout",
          unit="1",
          description="Bad category.",
          category="unknown",  # type: ignore[arg-type]
      )

  def test_register_rejects_duplicate_name(self):
    spec = otel_registry.InstrumentSpec(
        name="tunix.test.dup",
        kind="counter",
        role="rollout",
        unit="1",
        description="Count.",
    )
    self.addCleanup(otel_registry._REGISTRY.pop, spec.name, None)
    self.assertIs(otel_registry.register(spec), spec)
    with self.assertRaisesRegex(ValueError, "Duplicate"):
      otel_registry.register(spec)

  def test_specs_by_role_preserves_canonical_order(self):
    specs = (
        otel_registry.InstrumentSpec(
            name="tunix.trainer.x",
            kind="gauge",
            role="trainer",
            unit="1",
            description="Trainer.",
        ),
        otel_registry.InstrumentSpec(
            name="tunix.rollout.x",
            kind="gauge",
            role="rollout",
            unit="1",
            description="Rollout.",
        ),
        otel_registry.InstrumentSpec(
            name="tunix.cluster.x",
            kind="gauge",
            role="cluster",
            unit="{chip}",
            description="Cluster.",
        ),
    )
    grouped = otel_registry.specs_by_role(specs)
    self.assertEqual(list(grouped), ["cluster", "rollout", "trainer"])

  def test_specs_by_section_order_defaults_and_role_fallback(self):
    self.assertTrue(
        set(otel_registry.CATEGORY_TITLES).isdisjoint(otel_registry.ROLE_TITLES)
    )
    specs = (
        otel_registry.InstrumentSpec(
            name="tunix.traj_store.x",
            kind="gauge",
            role="traj_store",
            unit="1",
            description="Uncategorized role falls back to role section.",
        ),
        otel_registry.InstrumentSpec(
            name="tunix.worker.mfu",
            kind="gauge",
            role="rollout",
            unit="1",
            description="Explicit compute efficiency.",
            category="compute_efficiency",
        ),
        otel_registry.InstrumentSpec(
            name="tunix.worker.wait",
            kind="gauge",
            role="rollout",
            unit="s",
            description="Default rollout duty cycle.",
        ),
        otel_registry.InstrumentSpec(
            name="tunix.cluster.x",
            kind="gauge",
            role="cluster",
            unit="{chip}",
            description="Default cluster duty cycle.",
        ),
    )
    grouped = otel_registry.specs_by_section(specs)
    self.assertEqual(
        list(grouped),
        ["duty_cycle", "compute_efficiency", "traj_store"],
    )
    self.assertEqual(
        [s.name for s in grouped["duty_cycle"]],
        ["tunix.worker.wait", "tunix.cluster.x"],
    )
    self.assertEqual(
        [s.name for s in grouped["traj_store"]],
        ["tunix.traj_store.x"],
    )
    self.assertEqual(
        otel_registry.section_title("duty_cycle"),
        "Factor 1: Chip Duty Cycle (Wait, Pipeline & Cluster)",
    )
    self.assertEqual(
        otel_registry.section_title("traj_store"),
        "Trajectory Store",
    )

  def test_global_registry_maps_all_specs_into_three_factors_and_role_fallback(
      self,
  ):
    grouped = otel_registry.specs_by_section()
    self.assertEqual(
        list(grouped),
        ["duty_cycle", "goodput", "compute_efficiency", "traj_store"],
    )
    duty_names = {s.name for s in grouped["duty_cycle"]}
    self.assertContainsSubset(
        {"tunix.training.step", "tunix.cluster.allocated_chips"},
        duty_names,
    )
    self.assertEqual(
        {s.name for s in grouped["goodput"]},
        {
            "tunix.worker.trajectories.completed",
            "tunix.worker.turns.total",
            "tunix.worker.prompt_tokens",
            "tunix.worker.completion_tokens",
            "tunix.trainer.tokens.processed",
        },
    )
    self.assertEqual(
        {s.name for s in grouped["compute_efficiency"]},
        {
            "tunix.worker.kv_cache_usage_ratio",
            "tunix.worker.decode_tokens.total",
            "tunix.worker.prefill_tokens.total",
            "tunix.worker.vllm.requests",
            "tunix.worker.vllm.preemptions.total",
        },
    )
    self.assertEqual(
        {s.name for s in grouped["traj_store"]},
        {s.name for s in otel_registry.specs_by_role()["traj_store"]},
    )
    all_by_role = {
        s.name
        for s in itertools.chain.from_iterable(
            otel_registry.specs_by_role().values()
        )
    }
    all_by_sec = {
        s.name for s in itertools.chain.from_iterable(grouped.values())
    }
    self.assertEqual(all_by_sec, all_by_role)

  def test_dashboard_url_formats_filtered_and_unfiltered_links(self):
    self.assertEqual(
        otel_registry.dashboard_url(dashboard_id="d/1", project="p 1"),
        "https://console.cloud.google.com/monitoring/dashboards/builder/d%2F1"
        "?project=p%201",
    )
    self.assertEqual(
        otel_registry.dashboard_url(
            dashboard_id="dash-1", project="proj-1", run_id="r,a+b"
        ),
        "https://console.cloud.google.com/monitoring/dashboards/builder/dash-1"
        ";filters=type:mlabel,key:tunix_run_id,val:r%5C%2Ca%5C%2Bb"
        "?project=proj-1",
    )

  def test_rollout_requests_inflight_spec_groups_by_phase_as_stacked_area(self):
    self.assertEqual(
        otel_registry.ROLLOUT_INFLIGHT_PHASES,
        ("sampling", "env", "paused"),
    )
    spec = otel_registry.ROLLOUT_REQUESTS_INFLIGHT_SPEC
    self.assertEqual(spec.name, "tunix.worker.requests_inflight")
    self.assertEqual(spec.kind, "gauge")
    self.assertEqual(spec.group_by, ("phase",))
    self.assertEqual(spec.plot_type, "STACKED_AREA")
    self.assertEqual(
        spec.effective_aggregations,
        (("ALIGN_MEAN", "REDUCE_SUM"),),
    )

  def test_rollout_vllm_specs_contracts(self):
    self.assertEqual(
        otel_registry.VLLM_REQUEST_STATES,
        ("running", "waiting"),
    )
    req_spec = otel_registry.ROLLOUT_VLLM_REQUESTS_SPEC
    self.assertEqual(req_spec.name, "tunix.worker.vllm.requests")
    self.assertEqual(req_spec.kind, "gauge")
    self.assertEqual(req_spec.group_by, ("state",))
    self.assertEqual(req_spec.plot_type, "STACKED_AREA")
    self.assertEqual(
        req_spec.effective_aggregations, (("ALIGN_MEAN", "REDUCE_SUM"),)
    )

    kv_spec = otel_registry.ROLLOUT_KV_CACHE_USAGE_SPEC
    self.assertEqual(kv_spec.name, "tunix.worker.kv_cache_usage_ratio")
    self.assertEqual(kv_spec.kind, "gauge")
    self.assertEqual(kv_spec.unit, "1")
    self.assertEqual(
        kv_spec.effective_aggregations, (("ALIGN_MAX", "REDUCE_MAX"),)
    )

    tok_spec = otel_registry.ROLLOUT_DECODE_TOKENS_TOTAL_SPEC
    self.assertEqual(tok_spec.name, "tunix.worker.decode_tokens.total")
    self.assertEqual(tok_spec.kind, "counter")
    self.assertEqual(tok_spec.unit, "{token}")
    self.assertEqual(
        tok_spec.effective_aggregations, (("ALIGN_RATE", "REDUCE_SUM"),)
    )

    self.assertEqual(
        otel_registry.VLLM_PREFILL_TOKEN_SOURCES,
        ("computed", "cached"),
    )
    prefill_spec = otel_registry.ROLLOUT_PREFILL_TOKENS_TOTAL_SPEC
    self.assertEqual(prefill_spec.name, "tunix.worker.prefill_tokens.total")
    self.assertEqual(prefill_spec.kind, "counter")
    self.assertEqual(prefill_spec.unit, "{token}")
    self.assertEqual(prefill_spec.group_by, ("source",))
    self.assertEqual(prefill_spec.plot_type, "STACKED_AREA")
    self.assertEqual(
        prefill_spec.effective_aggregations, (("ALIGN_RATE", "REDUCE_SUM"),)
    )

    preempt_spec = otel_registry.ROLLOUT_VLLM_PREEMPTIONS_TOTAL_SPEC
    self.assertEqual(preempt_spec.name, "tunix.worker.vllm.preemptions.total")
    self.assertEqual(preempt_spec.kind, "counter")
    self.assertEqual(preempt_spec.unit, "{preemption}")
    self.assertEqual(
        preempt_spec.effective_aggregations, (("ALIGN_RATE", "REDUCE_SUM"),)
    )

  def test_fault_tolerance_specs_contracts(self):
    workers = otel_registry.FT_FLEET_WORKERS_SPEC
    self.assertEqual(workers.name, "tunix.ft.fleet.workers")
    self.assertEqual(workers.role, "fault_tolerance")
    self.assertEqual(workers.kind, "gauge")
    self.assertEqual(workers.group_by, ("status",))
    self.assertEqual(workers.plot_type, "STACKED_AREA")
    self.assertEqual(
        workers.effective_aggregations, (("ALIGN_MEAN", "REDUCE_MEAN"),)
    )

    ratio = otel_registry.FT_FLEET_ACTIVE_RATIO_SPEC
    self.assertEqual(ratio.name, "tunix.ft.fleet.active_ratio")
    self.assertEqual(ratio.role, "fault_tolerance")
    self.assertEqual(ratio.kind, "gauge")
    self.assertEqual(
        ratio.effective_aggregations, (("ALIGN_MEAN", "REDUCE_MEAN"),)
    )

    degraded = otel_registry.FT_FLEET_DEGRADED_SEC_SPEC
    self.assertEqual(degraded.name, "tunix.ft.fleet.degraded_sec")
    self.assertEqual(degraded.role, "fault_tolerance")
    self.assertEqual(degraded.kind, "gauge")
    self.assertEqual(degraded.unit, "s")
    self.assertEqual(degraded.group_by, ("reason",))
    self.assertEqual(degraded.plot_type, "LINE")
    self.assertEqual(
        degraded.effective_aggregations, (("ALIGN_MAX", "REDUCE_MAX"),)
    )

    events = otel_registry.FT_EVENTS_SPEC
    self.assertEqual(events.name, "tunix.ft.events.total")
    self.assertEqual(events.role, "fault_tolerance")
    self.assertEqual(events.kind, "counter")
    self.assertEqual(events.group_by, ("event",))
    self.assertEqual(events.plot_type, "STACKED_BAR")
    self.assertEqual(
        events.effective_aggregations, (("ALIGN_RATE", "REDUCE_SUM"),)
    )

  def test_trainer_idle_specs_group_by_phase(self):
    self.assertEqual(otel_registry.TRAINER_IDLE_PHASES, ("warmup", "steady"))
    trainer_names = {
        spec.name for spec in otel_registry.specs_by_role()["trainer"]
    }
    self.assertNotIn("tunix.trainer.starvation.duration", trainer_names)

    cur_spec = otel_registry.TRAINER_IDLE_CURRENT_SPEC
    self.assertEqual(cur_spec.name, "tunix.trainer.idle_current_sec")
    self.assertEqual(cur_spec.kind, "gauge")
    self.assertEqual(cur_spec.unit, "s")
    self.assertEqual(cur_spec.group_by, ("phase",))
    self.assertEqual(cur_spec.plot_type, "LINE")
    self.assertEqual(
        cur_spec.effective_aggregations, (("ALIGN_MAX", "REDUCE_MAX"),)
    )

    tot_spec = otel_registry.TRAINER_IDLE_TOTAL_SPEC
    self.assertEqual(tot_spec.name, "tunix.trainer.idle_total_sec")
    self.assertEqual(tot_spec.kind, "counter")
    self.assertEqual(tot_spec.unit, "s")
    self.assertEqual(tot_spec.group_by, ("phase",))
    self.assertEqual(tot_spec.plot_type, "LINE")
    self.assertEqual(
        tot_spec.effective_aggregations, (("ALIGN_RATE", "REDUCE_SUM"),)
    )

  def test_weight_sync_specs_contracts(self):
    self.assertEqual(
        otel_registry.WEIGHT_SYNC_MODES,
        ("none", "noop", "raiden", "in_memory", "fs", "nccl", "basic"),
    )
    self.assertEqual(
        otel_registry.WEIGHT_SYNC_PHASES,
        (
            "source_prepare",
            "register",
            "pre",
            "transfer",
            "h2d",
            "post",
            "release",
            "total",
        ),
    )
    self.assertEqual(otel_registry.role_title("weight_sync"), "Weight Sync")

    phase_spec = otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC
    self.assertEqual(phase_spec.name, "tunix.perf.weight_sync.phase_sec")
    self.assertEqual(phase_spec.kind, "histogram")
    self.assertEqual(phase_spec.role, "weight_sync")
    self.assertEqual(phase_spec.unit, "s")
    self.assertEqual(phase_spec.group_by, ("mode", "auto_h2d", "phase"))
    self.assertEqual(phase_spec.plot_type, "LINE")
    self.assertEqual(
        phase_spec.effective_aggregations,
        (("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),),
    )

    bytes_spec = otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC
    self.assertEqual(bytes_spec.name, "tunix.perf.weight_sync.bytes_total")
    self.assertEqual(bytes_spec.kind, "counter")
    self.assertEqual(bytes_spec.role, "weight_sync")
    self.assertEqual(bytes_spec.unit, "By")
    self.assertEqual(bytes_spec.group_by, ("mode", "auto_h2d"))
    self.assertEqual(
        bytes_spec.effective_aggregations, (("ALIGN_RATE", "REDUCE_SUM"),)
    )

    self.assertEqual(otel_registry.WEIGHT_SYNC_ROUND_MODES, ("full", "delta"))
    self.assertEqual(
        otel_registry.WEIGHT_SYNC_BREAKDOWN_STAGES,
        (
            "d2h",
            "h2h_recv_span",
            "h2d_active",
            "h2d_span",
            "h2d_work",
            "h2d_tail",
            "delta_validate",
            "delta_apply",
            "delta_h2d",
        ),
    )
    breakdown_spec = otel_registry.WEIGHT_SYNC_BREAKDOWN_SEC_SPEC
    self.assertEqual(
        breakdown_spec.name, "tunix.perf.weight_sync.breakdown_sec"
    )
    self.assertEqual(breakdown_spec.kind, "histogram")
    self.assertEqual(breakdown_spec.role, "weight_sync")
    self.assertEqual(breakdown_spec.unit, "s")
    self.assertEqual(
        breakdown_spec.group_by, ("mode", "auto_h2d", "round_mode", "subphase")
    )
    self.assertEqual(breakdown_spec.plot_type, "LINE")
    self.assertEqual(
        breakdown_spec.effective_aggregations,
        (("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),),
    )

  def test_orchestrator_specs_contracts(self):
    self.assertEqual(otel_registry.ORCHESTRATOR_MODES, ("train", "eval"))
    self.assertEqual(
        otel_registry.ORCHESTRATOR_PHASES,
        (
            "exposed_generation",
            "critique",
            "packing",
            "routed_experts_fetch",
            "reference_logps",
            "sampler_agreement",
            "policy_training",
            "checkpoint",
            "weight_sync",
        ),
    )
    self.assertEqual(
        otel_registry.ORCHESTRATOR_QUEUES,
        ("raw_partial", "raw_ready", "scored"),
    )
    specs = {
        spec.name: spec
        for spec in otel_registry.specs_by_role()["orchestrator"]
    }
    self.assertEqual(
        set(specs),
        {
            "tunix.orchestrator.phase.time_sec",
            "tunix.orchestrator.step.duration",
            "tunix.orchestrator.queue.groups",
            "tunix.training.step",
        },
    )
    self.assertEqual(specs["tunix.orchestrator.phase.time_sec"].kind, "counter")
    self.assertEqual(specs["tunix.orchestrator.phase.time_sec"].unit, "s")
    self.assertEqual(
        specs["tunix.orchestrator.phase.time_sec"].group_by, ("phase",)
    )
    self.assertEqual(specs["tunix.orchestrator.step.duration"].unit, "s")
    self.assertEqual(
        specs["tunix.orchestrator.step.duration"].effective_aggregations,
        (
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
        ),
    )
    self.assertEqual(
        specs["tunix.training.step"].effective_aggregations,
        (("ALIGN_MAX", "REDUCE_MAX"),),
    )
    self.assertEqual(
        specs["tunix.orchestrator.queue.groups"].plot_type, "STACKED_AREA"
    )

  def test_traj_store_specs_contracts(self):
    self.assertEqual(otel_registry.TRAJ_STORE_BACKENDS, ("file", "sql"))
    self.assertEqual(
        otel_registry.TRAJ_STORE_CALLER_OPS,
        ("enqueue", "flush", "read", "close"),
    )
    self.assertEqual(
        otel_registry.TRAJ_STORE_LOST_REASONS,
        ("queue_full", "write_error", "close_timeout"),
    )
    self.assertEqual(
        otel_registry.TRAJ_STORE_RECORD_TYPES,
        ("step", "metadata", "metrics"),
    )

    caller = otel_registry.TRAJ_STORE_CALLER_STALL_SEC_SPEC
    self.assertEqual(caller.name, "tunix.traj_store.caller_stall_sec")
    self.assertEqual(caller.role, "traj_store")
    self.assertEqual(caller.kind, "histogram")
    self.assertEqual(caller.unit, "s")
    self.assertEqual(caller.group_by, ("tunix_role", "backend", "op"))
    self.assertEqual(
        caller.effective_aggregations,
        (
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
        ),
    )

    write = otel_registry.TRAJ_STORE_WRITE_SEC_SPEC
    self.assertEqual(write.name, "tunix.traj_store.write_sec")
    self.assertEqual(write.role, "traj_store")
    self.assertEqual(write.kind, "histogram")
    self.assertEqual(write.unit, "s")
    self.assertEqual(write.group_by, ("backend",))
    self.assertEqual(
        write.effective_aggregations,
        (
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_50"),
            ("ALIGN_DELTA", "REDUCE_PERCENTILE_99"),
        ),
    )

    queue_depth = otel_registry.TRAJ_STORE_QUEUE_DEPTH_SPEC
    self.assertEqual(queue_depth.name, "tunix.traj_store.queue_depth")
    self.assertEqual(queue_depth.role, "traj_store")
    self.assertEqual(queue_depth.kind, "gauge")
    self.assertEqual(queue_depth.group_by, ("backend",))
    self.assertEqual(
        queue_depth.effective_aggregations, (("ALIGN_MAX", "REDUCE_MAX"),)
    )

    lost = otel_registry.TRAJ_STORE_LOST_TASKS_TOTAL_SPEC
    self.assertEqual(lost.name, "tunix.traj_store.lost_tasks_total")
    self.assertEqual(lost.role, "traj_store")
    self.assertEqual(lost.kind, "counter")
    self.assertEqual(lost.group_by, ("backend", "reason"))
    self.assertEqual(lost.plot_type, "STACKED_BAR")
    self.assertEqual(
        lost.effective_aggregations, (("ALIGN_RATE", "REDUCE_SUM"),)
    )

    tasks_written = otel_registry.TRAJ_STORE_TASKS_WRITTEN_TOTAL_SPEC
    self.assertEqual(tasks_written.name, "tunix.traj_store.tasks_written_total")
    self.assertEqual(tasks_written.role, "traj_store")
    self.assertEqual(tasks_written.kind, "counter")
    self.assertEqual(tasks_written.unit, "{task}")
    self.assertEqual(tasks_written.group_by, ("backend",))
    self.assertEqual(
        tasks_written.effective_aggregations, (("ALIGN_RATE", "REDUCE_SUM"),)
    )

    bytes_written = otel_registry.TRAJ_STORE_BYTES_WRITTEN_TOTAL_SPEC
    self.assertEqual(bytes_written.name, "tunix.traj_store.bytes_written_total")
    self.assertEqual(bytes_written.role, "traj_store")
    self.assertEqual(bytes_written.kind, "counter")
    self.assertEqual(bytes_written.unit, "By")
    self.assertEqual(bytes_written.group_by, ("backend", "record_type"))
    self.assertEqual(bytes_written.plot_type, "STACKED_AREA")
    self.assertEqual(
        bytes_written.effective_aggregations, (("ALIGN_RATE", "REDUCE_SUM"),)
    )


if __name__ == "__main__":
  absltest.main()
