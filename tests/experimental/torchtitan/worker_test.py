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

"""Multi-process worker and engine tests using CPU Gloo and real FSDP2."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
import gc
import json
import math
import os
import pickle
import types
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from etils import epath
import jax
import numpy as np
import portpicker
import safetensors.torch
import torch
import torch.distributed as dist
from torch.distributed import checkpoint as dcp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import _random as dtensor_random
from torch.distributed.tensor import DTensor
import torch.multiprocessing as mp
from torchtitan.components.optim.utils import get_flat_optim_state_dict
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.experiments.graph_trainer import simple_fsdp
from torchtitan.experiments.tpu import qwen3 as tpu_qwen3
from torchtitan.experiments.tpu import utils as tpu_utils
from torchtitan.experiments.tpu import workarounds as tpu_workarounds
from torchtitan.experiments.tpu.components import unflatten_shim
from torchtitan.experiments.tpu.distributed import spmd_utils as tpu_spmd_utils
from torchtitan.experiments.tpu.tpu_job_config import SplashAttentionKernelConfig
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.linear import CastLinear
from torchtitan.models.common.linear import Linear as TitanLinear
from torchtitan.models.common.moe import MoE
from torchtitan.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter
from tunix.experimental.torchtitan import engine as engine_lib
from tunix.experimental.torchtitan.engine import TorchTitanEngine
from tunix.experimental.torchtitan.engine import TorchTitanEngineConfig
from tunix.experimental.torchtitan import grpo_loss
from tunix.experimental.torchtitan.worker import run_follower_loop
from tunix.experimental.torchtitan.worker import slice_payload_for_rank
from tunix.experimental.torchtitan.worker import TorchTitanTrainerWorker
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.orchestrator import distributed_rl_engine
from tunix.rl.infra.orchestrator import orchestrator
from tunix.rl.infra.orchestrator import rl_engine_interface
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import remote_execution
from tunix.tests.rl import worker_registry_testing

import multiprocessing


def _ffn_gate_projection(feed_forward: torch.nn.Module) -> torch.nn.Module:
  """Returns the linear layer that computes the feed-forward gate.

  TorchTitan fuses the gate (`w1`) and up (`w3`) projections into one `w13`
  projection; older versions keep `w1`.
  """
  if hasattr(feed_forward, "w13"):
    return feed_forward.w13
  # TODO(jeremiahhsu): Remove this fallback once the TorchTitan sync that fuses
  # `w1`/`w3` into `w13` has landed.
  return feed_forward.w1


def _adam_moment_dtypes(optimizer: torch.optim.Optimizer) -> list[str]:
  dtypes: set[str] = set()
  for state in optimizer.state.values():
    for key in ("exp_avg", "exp_avg_sq"):
      val = state.get(key)
      if isinstance(val, torch.Tensor):
        dtypes.add(str(val.dtype))
  return sorted(dtypes)


def _make_payload(seed: int) -> datatypes.RLTrainerPayload:
  """Helper to construct deterministic distinct test payloads."""
  p_ids = np.array(
      [[10 + seed * 4, 11 + seed * 4, 12, 13], [14, 15, 16 + seed, 17]],
      dtype=np.int32,
  )
  p_mask = np.ones_like(p_ids)
  c_ids = np.array([[20 + seed, 21, 2], [22, 23 + seed, 2]], dtype=np.int32)
  c_mask = np.ones_like(c_ids)
  adv = np.array([1.0 + seed * 0.1, -1.0 - seed * 0.1], dtype=np.float32)
  return datatypes.RLTrainerPayload(
      prompt_ids=p_ids,
      prompt_mask=p_mask,
      completion_ids=c_ids,
      completion_mask=c_mask,
      advantages=adv,
  )


def _run_worker_process(
    rank: int,
    world_size: int,
    master_port: int,
    hf_dir: str,
    shared_result: dict[str, Any],
):
  torch.set_num_threads(1)
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(master_port)
  os.environ["RANK"] = str(rank)
  os.environ["WORLD_SIZE"] = str(world_size)

  dist.init_process_group(
      backend="gloo",
      rank=rank,
      world_size=world_size,
  )

  dp_mesh = init_device_mesh(
      "cpu",
      (world_size,),
      mesh_dim_names=("fsdp",),
  )
  raw_control_pg = dist.new_group(ranks=list(range(world_size)), backend="gloo")
  assert isinstance(raw_control_pg, dist.ProcessGroup)
  control_pg = cast(dist.ProcessGroup, raw_control_pg)
  dp_pg = dp_mesh.get_group()

  cfg = TorchTitanEngineConfig(
      model_name="qwen3",
      flavor="debugmodel",
      hf_assets_path=hf_dir,
      dtype="float32",
      mixed_precision_param="bfloat16",
      learning_rate=1e-3,
      device_type="cpu",
      load_hf_weights=True,
  )
  engine = TorchTitanEngine(
      config=cfg,
      dp_mesh=dp_mesh,
      device=torch.device("cpu"),
  )

  rank_act_dtypes: list[torch.dtype] = []
  rank_gate = _ffn_gate_projection(engine.model.layers["0"].feed_forward)
  rank_hook = rank_gate.register_forward_hook(
      lambda _mod, _inp, out: rank_act_dtypes.append(out.dtype)
  )

  if rank == 0:
    ref_engine = TorchTitanEngine(
        config=cfg,
        dp_mesh=None,
        device=torch.device("cpu"),
    )
    ref_act_dtypes: list[torch.dtype] = []
    ref_gate = _ffn_gate_projection(ref_engine.model.layers["0"].feed_forward)
    ref_hook = ref_gate.register_forward_hook(
        lambda _mod, _inp, out: ref_act_dtypes.append(out.dtype)
    )

    worker = TorchTitanTrainerWorker(
        engine=engine,
        control_pg=control_pg,
        dp_pg=dp_pg,
        worker_id="trainer_0",
    )
    stopped_events = []
    worker.set_on_stop(stopped_events.append)
    init_resp = worker.initialize()
    worker_info = worker.info()
    shared_result["init_metadata"] = init_resp.metadata
    shared_result["reinit_metadata"] = worker.initialize().metadata
    shared_result["start_metadata"] = worker.start().metadata
    shared_result["info_resources"] = worker_info.resources
    shared_result["info_instance_id"] = worker_info.instance_id
    shared_result["worker_instance_id"] = worker.instance_id

    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
    )
    loss_resp = worker.configure(
        algo_cfg,
        loss_fn="grpo",
        pad_id=0,
        eos_id=2,
    )
    shared_result["configure_metadata"] = loss_resp.metadata
    ref_engine.configure(algo_cfg, pad_id=0)

    payload1 = _make_payload(1)
    payload2 = _make_payload(2)

    req1 = datatypes.TrainRequest(request_id="req1", payload=payload1)
    req2 = datatypes.TrainRequest(request_id="req2", payload=payload2)

    # Test concurrent fwd_bwd execution under _step_lock
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
      f1 = executor.submit(worker.fwd_bwd, req1)
      f2 = executor.submit(worker.fwd_bwd, req2)
      _ = f1.result()
      _ = f2.result()

    ref_engine.fwd_bwd(payload1)
    ref_engine.fwd_bwd(payload2)

    step, metrics = worker.update()
    _, ref_metrics = ref_engine.update()
    rank_hook.remove()
    ref_hook.remove()

    shared_result["fsdp_param_dtypes"] = sorted({
        str((p.to_local() if isinstance(p, DTensor) else p).dtype)
        for p in engine.model.parameters()
    })
    shared_result["ref_param_dtypes"] = sorted(
        {str(p.dtype) for p in ref_engine.model.parameters()}
    )
    shared_result["fsdp_opt_dtypes"] = _adam_moment_dtypes(engine.optimizer)
    shared_result["ref_opt_dtypes"] = _adam_moment_dtypes(ref_engine.optimizer)
    shared_result["fsdp_act_dtypes"] = sorted({str(d) for d in rank_act_dtypes})
    shared_result["ref_act_dtypes"] = sorted({str(d) for d in ref_act_dtypes})

    # Per token logps
    test_p = np.array([[10, 11, 12, 13], [14, 15, 16, 17]], dtype=np.int32)
    test_c = np.array([[20, 21, 2], [22, 23, 2]], dtype=np.int32)
    logp_req = datatypes.LogprobsRequest(
        request_id="logp_req",
        prompt_tokens=test_p,
        completion_tokens=test_c,
        pad_id=0,
        eos_id=2,
        temperature=1.0,
    )
    logp_resp = worker.per_token_logps(logp_req)
    ref_logps = ref_engine.per_token_logps(
        test_p, test_c, pad_id=0, temperature=1.0, prompt_mask=test_p != 0
    )

    # Test non-divisible batch size (B=3 on world_size=2)
    test_p_3 = np.array(
        [[10, 11, 12, 13], [14, 15, 16, 17], [18, 19, 20, 21]],
        dtype=np.int32,
    )
    test_c_3 = np.array([[20, 21, 2], [22, 23, 2], [24, 25, 2]], dtype=np.int32)
    logp_req_3 = datatypes.LogprobsRequest(
        request_id="logp_req_3",
        prompt_tokens=test_p_3,
        completion_tokens=test_c_3,
        pad_id=0,
        eos_id=2,
        temperature=1.0,
    )
    logp_resp_3 = worker.per_token_logps(logp_req_3)
    ref_logps_3 = ref_engine.per_token_logps(
        test_p_3, test_c_3, pad_id=0, temperature=1.0, prompt_mask=test_p_3 != 0
    )

    # Weight sync
    hf_weights = worker.prepare_weight_sync()
    worker.release_weight_sync()
    ref_hf_sd = ref_engine.export_hf_state_dict(is_rank_zero=True)

    worker.stop(abort=False)

    shared_result["step"] = step
    shared_result["metrics"] = metrics
    shared_result["ref_metrics"] = ref_metrics
    shared_result["worker_logps"] = logp_resp.per_token_logps
    shared_result["ref_logps"] = ref_logps
    shared_result["worker_logps_3"] = logp_resp_3.per_token_logps
    shared_result["ref_logps_3"] = ref_logps_3
    shared_result["hf_keys"] = list(hf_weights.keys())
    shared_result["ref_hf_keys"] = list(ref_hf_sd.keys())
    shared_result["hf_dtypes"] = sorted(
        {p.dtype for p in hf_weights.values()}
    )
    shared_result["ref_hf_dtypes"] = sorted(
        {str(t.dtype) for t in ref_hf_sd.values()}
    )
    shared_result["weights_match"] = all(
        np.array_equal(
            hf_weights[k].buffer,
            (
                ref_hf_sd[k].view(torch.uint16).numpy()
                if ref_hf_sd[k].dtype == torch.bfloat16
                else ref_hf_sd[k].numpy()
            ),
        )
        for k in hf_weights
    )
    shared_result["stopped_events"] = stopped_events
  else:
    run_follower_loop(engine, control_pg, dp_pg, rank)
    rank_hook.remove()

  dist.destroy_process_group()


def _run_step_metric_accumulator_reduce_process(
    rank: int,
    world_size: int,
    master_port: int,
    shared_result: dict[str, Any],
):
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(master_port)
  os.environ["RANK"] = str(rank)
  os.environ["WORLD_SIZE"] = str(world_size)
  dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
  try:
    pg = dist.new_group(ranks=list(range(world_size)), backend="gloo")
    acc = grpo_loss.StepMetricAccumulator()
    if rank == 0:
      out = algorithm_config.PolicyLossOutput(
          loss_sum=torch.tensor(4.0),
          denominator=torch.tensor(2.0),
          metrics={"pg_clipfrac": torch.tensor(1.0)},
          token_denom=torch.tensor(5.0),
      )
      aux = grpo_loss._AuxMetricStats(
          valid_token_count=torch.tensor(4.0),
          valid_token_sums={"rollout_corr/logp_diff_mean": torch.tensor(2.0)},
          active_seq_count=torch.tensor(2.0),
          active_seq_sums={"rollout_corr/seq_kl_mean": torch.tensor(0.6)},
          max_metrics={"rollout_corr/is_weight_max": torch.tensor(2.5)},
          min_metrics={
              "rollout_corr/is_weight_min": torch.tensor(0.45),
              "empty_min": torch.tensor(float("inf")),
          },
          pearson_blocks={
              "rollout_corr/probs_pearson_corr": torch.tensor(
                  (3.0, 0.999001, 0.999002, 1.2e-11, 2.0e-11, 1.8e-11),
                  dtype=torch.float64,
              )
          },
      )
      acc.add(
          out,
          entropy_sum=torch.tensor(3.0),
          entropy_denom=torch.tensor(2.0),
          aux_stats=aux,
      )
    else:
      out = algorithm_config.PolicyLossOutput(
          loss_sum=torch.tensor(6.0),
          denominator=torch.tensor(3.0),
          metrics={"pg_clipfrac": torch.tensor(3.0)},
          token_denom=torch.tensor(3.0),
      )
      aux = grpo_loss._AuxMetricStats(
          valid_token_count=torch.tensor(6.0),
          valid_token_sums={"rollout_corr/logp_diff_mean": torch.tensor(8.0)},
          active_seq_count=torch.tensor(3.0),
          active_seq_sums={"rollout_corr/seq_kl_mean": torch.tensor(1.4)},
          max_metrics={"rollout_corr/is_weight_max": torch.tensor(1.5)},
          min_metrics={
              "rollout_corr/is_weight_min": torch.tensor(float("inf")),
              "empty_min": torch.tensor(float("inf")),
          },
          pearson_blocks={
              "rollout_corr/probs_pearson_corr": torch.tensor(
                  (5.0, 0.999004, 0.999005, -0.5e-11, 3.0e-11, 2.5e-11),
                  dtype=torch.float64,
              )
          },
      )
      acc.add(
          out,
          entropy_sum=torch.tensor(7.0),
          entropy_denom=torch.tensor(3.0),
          aux_stats=aux,
      )

    loss_sum, denom, metrics = acc.reduce(
        device=torch.device("cpu"), dp_group=cast(dist.ProcessGroup, pg)
    )
    shared_result[f"rank_{rank}"] = {
        "loss_sum": loss_sum,
        "denom": denom,
        "metrics": metrics,
    }
  finally:
    dist.destroy_process_group()


def _run_checkpoint_worker_process(
    rank: int,
    world_size: int,
    master_port: int,
    hf_dir: str,
    ckpt_dir: str,
    shared_result: dict[str, Any],
):
  torch.set_num_threads(1)
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(master_port)
  os.environ["RANK"] = str(rank)
  os.environ["WORLD_SIZE"] = str(world_size)

  dist.init_process_group(
      backend="gloo",
      rank=rank,
      world_size=world_size,
  )

  dp_mesh = init_device_mesh(
      "cpu",
      (world_size,),
      mesh_dim_names=("fsdp",),
  )
  raw_control_pg = dist.new_group(ranks=list(range(world_size)), backend="gloo")
  assert isinstance(raw_control_pg, dist.ProcessGroup)
  control_pg = cast(dist.ProcessGroup, raw_control_pg)
  dp_pg = dp_mesh.get_group()

  cfg = TorchTitanEngineConfig(
      model_name="qwen3",
      flavor="debugmodel",
      hf_assets_path=hf_dir,
      checkpoint_dir=ckpt_dir,
      save_interval_steps=2,
      dtype="float32",
      mixed_precision_param="bfloat16",
      learning_rate=1e-3,
      init_lr=1e-4,
      end_lr=1e-5,
      warmup_steps=2,
      decay_steps=6,
      device_type="cpu",
      load_hf_weights=True,
  )
  engine = TorchTitanEngine(
      config=cfg,
      dp_mesh=dp_mesh,
      device=torch.device("cpu"),
  )

  if rank == 0:
    worker = TorchTitanTrainerWorker(
        engine=engine,
        control_pg=control_pg,
        dp_pg=dp_pg,
        worker_id="trainer_0",
    )
    worker.initialize()
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
    )
    worker.configure(algo_cfg, loss_fn="grpo", pad_id=0, eos_id=2)

    payloads = [_make_payload(i) for i in range(5)]

    # Continuous Run Steps 1..5
    # Step 1
    worker.fwd_bwd(
        datatypes.TrainRequest(request_id="step1", payload=payloads[0])
    )
    worker.update()
    resp1 = worker.save_checkpoint(
        metadata={"global_step": 1, "step": 1}, step=1
    )
    shared_result["step_1_saved"] = resp1.metadata["checkpoint_saved"]

    # Step 2
    worker.fwd_bwd(
        datatypes.TrainRequest(request_id="step2", payload=payloads[1])
    )
    worker.update()
    pv2_req = datatypes.WeightSyncRequest(
        policy_version=2, request_id="ckpt_pv2"
    )
    _ = worker.prepare_weight_sync(pv2_req)
    worker.release_weight_sync(pv2_req)
    resp2 = worker.save_checkpoint(
        metadata={"global_step": 2, "step": 2}, step=2
    )
    shared_result["step_2_saved"] = resp2.metadata["checkpoint_saved"]

    # Step 3
    worker.fwd_bwd(
        datatypes.TrainRequest(request_id="step3", payload=payloads[2])
    )
    _, m3_cont = worker.update()

    # Step 4
    worker.fwd_bwd(
        datatypes.TrainRequest(request_id="step4", payload=payloads[3])
    )
    _, m4_cont = worker.update()

    # Step 5
    worker.fwd_bwd(
        datatypes.TrainRequest(request_id="step5", payload=payloads[4])
    )
    _, m5_cont = worker.update()

    weights_step5_cont = worker.prepare_weight_sync()
    worker.release_weight_sync()

    # Now Restore Checkpoint at Step 2 and Re-run Steps 3..5
    restored_meta = worker.restore_checkpoint(step=2)
    shared_result["restored_meta"] = restored_meta
    shared_result["restored_train_step"] = worker._engine.train_step
    shared_result["restored_policy_version"] = worker._engine.policy_version
    shared_result["restored_param_dtypes"] = sorted({
        str((p.to_local() if isinstance(p, DTensor) else p).dtype)
        for p in engine.model.parameters()
    })
    shared_result["restored_opt_dtypes"] = _adam_moment_dtypes(engine.optimizer)

    # Re-run Step 3
    worker.fwd_bwd(
        datatypes.TrainRequest(request_id="step3_re", payload=payloads[2])
    )
    _, m3_rest = worker.update()

    # Re-run Step 4
    worker.fwd_bwd(
        datatypes.TrainRequest(request_id="step4_re", payload=payloads[3])
    )
    _, m4_rest = worker.update()

    # Re-run Step 5
    worker.fwd_bwd(
        datatypes.TrainRequest(request_id="step5_re", payload=payloads[4])
    )
    _, m5_rest = worker.update()

    weights_step5_rest = worker.prepare_weight_sync()
    worker.release_weight_sync()

    shared_result["m3_cont"] = m3_cont
    shared_result["m3_rest"] = m3_rest
    shared_result["m4_cont"] = m4_cont
    shared_result["m4_rest"] = m4_rest
    shared_result["m5_cont"] = m5_cont
    shared_result["m5_rest"] = m5_rest

    shared_result["step5_weights_parity"] = all(
        np.allclose(
            weights_step5_cont[k].buffer,
            weights_step5_rest[k].buffer,
            atol=1e-6,
        )
        for k in weights_step5_cont
    )

    worker.stop(abort=False)
  else:
    run_follower_loop(engine, control_pg, dp_pg, rank)

  dist.destroy_process_group()


def _run_custom_loss_worker_process(
    rank: int,
    world_size: int,
    master_port: int,
    hf_dir: str,
    shared_result: dict[str, Any],
):
  torch.set_num_threads(1)
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(master_port)
  os.environ["RANK"] = str(rank)
  os.environ["WORLD_SIZE"] = str(world_size)

  dist.init_process_group(
      backend="gloo",
      rank=rank,
      world_size=world_size,
  )

  dp_mesh = init_device_mesh(
      "cpu",
      (world_size,),
      mesh_dim_names=("fsdp",),
  )
  raw_control_pg = dist.new_group(ranks=list(range(world_size)), backend="gloo")
  assert isinstance(raw_control_pg, dist.ProcessGroup)
  control_pg = cast(dist.ProcessGroup, raw_control_pg)
  dp_pg = dp_mesh.get_group()

  cfg = TorchTitanEngineConfig(
      model_name="qwen3",
      flavor="debugmodel",
      hf_assets_path=hf_dir,
      dtype="float32",
      mixed_precision_param="float32",
      learning_rate=1e-3,
      device_type="cpu",
      load_hf_weights=True,
  )
  engine = TorchTitanEngine(
      config=cfg,
      dp_mesh=dp_mesh,
      device=torch.device("cpu"),
  )

  if rank == 0:
    ref_engine = TorchTitanEngine(
        config=cfg,
        dp_mesh=None,
        device=torch.device("cpu"),
    )
    worker = TorchTitanTrainerWorker(
        engine=engine,
        control_pg=control_pg,
        dp_pg=dp_pg,
        worker_id="trainer_0",
    )
    worker_1r = TorchTitanTrainerWorker(
        engine=ref_engine,
        control_pg=None,
        dp_pg=None,
        worker_id="trainer_ref",
    )
    worker.initialize()
    worker_1r.initialize()

    def _make_weighted_policy_loss(weight: float):
      def _custom_loss(
          inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
          algo_cfg: algorithm_config.AlgorithmConfig,
      ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
        import torch as local_torch  # pylint: disable=g-import-not-at-top,reimported

        del algo_cfg
        adv = (
            inputs.advantages.unsqueeze(1)
            if inputs.advantages.ndim == 1
            else inputs.advantages
        )
        mask = inputs.completion_mask.to(local_torch.float32)
        loss_sum = -local_torch.sum(
            inputs.per_token_logps * mask * adv * weight
        )
        denom = local_torch.sum(mask).clamp(min=1.0)
        return algorithm_config.PolicyLossOutput(
            loss_sum=loss_sum,
            denominator=denom,
            metrics={
                "custom_metric": local_torch.sum(mask * weight).detach(),
            },
        )

      return _custom_loss

    custom_loss = _make_weighted_policy_loss(0.75)
    try:
      pickle.dumps(custom_loss)
      shared_result["stdlib_pickle_failed"] = False
    except (AttributeError, pickle.PicklingError):
      shared_result["stdlib_pickle_failed"] = True

    algo_cfg = algorithm_config.AlgorithmConfig(
        beta=0.0,
        use_rollout_logps=False,
    )
    resp = worker.configure(
        algo_cfg, loss_fn=custom_loss, pad_id=0, eos_id=2
    )
    worker_1r.configure(
        algo_cfg, loss_fn=custom_loss, pad_id=0, eos_id=2
    )
    shared_result["configured"] = resp.metadata["configured"]

    payload1 = _make_payload(1)
    payload2 = _make_payload(2)
    worker.fwd_bwd(datatypes.TrainRequest(request_id="c1", payload=payload1))
    worker.fwd_bwd(datatypes.TrainRequest(request_id="c2", payload=payload2))
    worker_1r.fwd_bwd(datatypes.TrainRequest(request_id="r1", payload=payload1))
    worker_1r.fwd_bwd(datatypes.TrainRequest(request_id="r2", payload=payload2))

    step, metrics = worker.update()
    ref_step, ref_metrics = worker_1r.update()
    worker.stop(abort=False)
    worker_1r.stop(abort=False)

    shared_result["step"] = step
    shared_result["ref_step"] = ref_step
    shared_result["metrics"] = metrics
    shared_result["ref_metrics"] = ref_metrics
  else:
    run_follower_loop(engine, control_pg, dp_pg, rank)

  dist.destroy_process_group()


def _run_fused_is_tombstone_worker_process(
    rank: int,
    world_size: int,
    master_port: int,
    hf_dir: str,
    shared_result: dict[str, Any],
):
  torch.set_num_threads(1)
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(master_port)
  os.environ["RANK"] = str(rank)
  os.environ["WORLD_SIZE"] = str(world_size)

  dist.init_process_group(
      backend="gloo",
      rank=rank,
      world_size=world_size,
  )

  dp_mesh = init_device_mesh(
      "cpu",
      (world_size,),
      mesh_dim_names=("fsdp",),
  )
  raw_control_pg = dist.new_group(ranks=list(range(world_size)), backend="gloo")
  assert isinstance(raw_control_pg, dist.ProcessGroup)
  control_pg = cast(dist.ProcessGroup, raw_control_pg)
  dp_pg = dp_mesh.get_group()

  cfg = TorchTitanEngineConfig(
      model_name="qwen3",
      flavor="debugmodel",
      hf_assets_path=hf_dir,
      dtype="float32",
      mixed_precision_param="float32",
      learning_rate=1e-3,
      device_type="cpu",
      load_hf_weights=True,
  )
  engine = TorchTitanEngine(
      config=cfg,
      dp_mesh=dp_mesh,
      device=torch.device("cpu"),
  )

  if rank == 0:
    ref_engine = TorchTitanEngine(
        config=cfg,
        dp_mesh=None,
        device=torch.device("cpu"),
    )
    worker = TorchTitanTrainerWorker(
        engine=engine,
        control_pg=control_pg,
        dp_pg=dp_pg,
        worker_id="trainer_0",
    )
    worker.initialize()
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
        beta=0.1,
        kl_loss_mode="kl",
        use_rollout_logps=True,
        sampler_is="token",
        sampler_is_threshold=2.0,
    )
    worker.configure(algo_cfg, loss_fn="grpo", pad_id=0, eos_id=2)
    ref_engine.configure(algo_cfg, loss_fn="grpo", pad_id=0)

    # Microbatch 1: 4 active rows across 2 ranks (rank 0: 0:2, rank 1: 2:4).
    mb1 = datatypes.RLTrainerPayload(
        prompt_ids=np.array(
            [
                [0, 10, 11, 12],
                [13, 14, 15, 16],
                [0, 0, 17, 18],
                [19, 20, 21, 22],
            ],
            dtype=np.int32,
        ),
        prompt_mask=np.array(
            [
                [0, 1, 1, 1],
                [1, 1, 1, 1],
                [0, 0, 1, 1],
                [1, 1, 1, 1],
            ],
            dtype=np.int32,
        ),
        completion_ids=np.array(
            [
                [30, 31, 32, 2],
                [33, 34, 2, 0],
                [35, 36, 37, 2],
                [38, 2, 0, 0],
            ],
            dtype=np.int32,
        ),
        completion_mask=np.array(
            [
                [1, 1, 1, 1],
                [1, 1, 1, 0],
                [1, 1, 1, 1],
                [1, 1, 0, 0],
            ],
            dtype=np.int32,
        ),
        advantages=np.array([1.2, -0.7, 0.8, -1.5], dtype=np.float32),
        old_per_token_logps=np.array(
            [
                [-4.2, -4.8, -3.5, -5.0],
                [-3.9, -4.4, -4.1, -9.0],
                [-5.5, -3.7, -4.6, -4.2],
                [-4.0, -4.9, -9.0, -9.0],
            ],
            dtype=np.float32,
        ),
        ref_per_token_logps=np.full((4, 4), -4.5, dtype=np.float32),
    )

    # Microbatch 2: rank 0 gets 2 active rows; rank 1 gets 2 tombstone rows.
    mb2 = datatypes.RLTrainerPayload(
        prompt_ids=np.array(
            [
                [0, 23, 24, 25],
                [26, 27, 28, 29],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.int32,
        ),
        prompt_mask=np.array(
            [
                [0, 1, 1, 1],
                [1, 1, 1, 1],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.int32,
        ),
        completion_ids=np.array(
            [
                [40, 41, 2, 0],
                [42, 43, 44, 2],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.int32,
        ),
        completion_mask=np.array(
            [
                [1, 1, 1, 0],
                [1, 1, 1, 1],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.int32,
        ),
        advantages=np.array([0.9, -1.1, 0.0, 0.0], dtype=np.float32),
        old_per_token_logps=np.array(
            [
                [-4.3, -4.6, -3.8, -9.0],
                [-4.1, -5.2, -4.4, -3.9],
                [-float("inf"), float("nan"), 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        ref_per_token_logps=np.full((4, 4), -4.4, dtype=np.float32),
    )

    worker.fwd_bwd(datatypes.TrainRequest(request_id="mb1", payload=mb1))
    worker.fwd_bwd(datatypes.TrainRequest(request_id="mb2", payload=mb2))
    step, metrics = worker.update()

    ref_engine.fwd_bwd(mb1)
    ref_engine.fwd_bwd(mb2)
    ref_step, ref_metrics = ref_engine.update()

    # Step 2: both ranks receive all-tombstone microbatches so weight_min hits
    # the +inf sentinel across every rank and must reduce to 0.0.
    mb_all_tomb = datatypes.RLTrainerPayload(
        prompt_ids=np.zeros((4, 4), dtype=np.int32),
        prompt_mask=np.zeros((4, 4), dtype=np.int32),
        completion_ids=np.zeros((4, 4), dtype=np.int32),
        completion_mask=np.zeros((4, 4), dtype=np.int32),
        advantages=np.zeros((4,), dtype=np.float32),
        old_per_token_logps=np.full((4, 4), -float("inf"), dtype=np.float32),
        ref_per_token_logps=np.full((4, 4), -4.4, dtype=np.float32),
    )
    worker.fwd_bwd(
        datatypes.TrainRequest(request_id="mb_all_tomb", payload=mb_all_tomb)
    )
    step2, metrics2 = worker.update()
    ref_engine.fwd_bwd(mb_all_tomb)
    ref_step2, ref_metrics2 = ref_engine.update()

    # Multi-rank per_token_logps with non-zero pad_id tombstones on both ranks.
    logps_p = np.array(
        [[10, 11, 12], [0, 0, 0], [13, 14, 15], [0, 0, 0]], dtype=np.int32
    )
    logps_c = np.array(
        [[20, 21, 7], [0, 0, 0], [22, 7, 7], [0, 0, 0]], dtype=np.int32
    )
    logps_tm = np.array(
        [
            [True, True, True, True, True, False],
            [False] * 6,
            [True, True, True, True, False, False],
            [False] * 6,
        ],
        dtype=np.bool_,
    )
    logps_resp = worker.per_token_logps(
        datatypes.LogprobsRequest(
            prompt_tokens=logps_p,
            completion_tokens=logps_c,
            token_mask=logps_tm,
            temperature=1.0,
            pad_id=7,
            eos_id=2,
        )
    )
    ref_logps = ref_engine.per_token_logps(
        prompt_tokens=logps_p[[0, 2]],
        completion_tokens=logps_c[[0, 2]],
        pad_id=7,
        temperature=1.0,
        prompt_mask=logps_tm[[0, 2], :3],
        completion_mask=logps_tm[[0, 2], 3:],
    )

    worker.stop(abort=False)
    shared_result["step"] = step
    shared_result["ref_step"] = ref_step
    shared_result["metrics"] = metrics
    shared_result["ref_metrics"] = ref_metrics
    shared_result["step2"] = step2
    shared_result["ref_step2"] = ref_step2
    shared_result["metrics2"] = metrics2
    shared_result["ref_metrics2"] = ref_metrics2
    shared_result["logps_worker"] = logps_resp.per_token_logps
    shared_result["logps_ref"] = ref_logps
  else:
    run_follower_loop(engine, control_pg, dp_pg, rank)

  dist.destroy_process_group()


def _create_qwen3_hf_dir(hf_dir: str, *, tie_word_embeddings: bool) -> None:
  """Writes a deterministic Qwen3 debugmodel safetensors + config.json."""
  model_cfg = tpu_qwen3.model_registry("debugmodel", attn_backend="sdpa")
  model_cfg.enable_weight_tying = tie_word_embeddings
  dummy_model = model_cfg.build().to(torch.float32)
  torch.manual_seed(42)
  with torch.no_grad():
    for p in dummy_model.parameters():
      p.data.normal_(0.0, 0.02)
  adapter = Qwen3StateDictAdapter(model_cfg, None)
  hf_sd = adapter.to_hf(dummy_model.state_dict())
  safetensors.torch.save_file(hf_sd, os.path.join(hf_dir, "model.safetensors"))
  with open(os.path.join(hf_dir, "config.json"), "w") as f:
    json.dump({"tie_word_embeddings": tie_word_embeddings}, f)


def _snapshot_flat_opt(optim: torch.optim.Optimizer) -> dict[str, Any]:
  snap: dict[str, Any] = {}
  for k, v in get_flat_optim_state_dict(optim).items():
    if isinstance(v, DTensor):
      snap[k] = v.full_tensor().cpu().clone()
    elif isinstance(v, torch.Tensor):
      snap[k] = v.cpu().clone()
    else:
      snap[k] = v
  return snap


def _flat_opt_equal(lhs: dict[str, Any], rhs: dict[str, Any]) -> bool:
  if set(lhs.keys()) != set(rhs.keys()):
    return False
  for k, lv in lhs.items():
    rv = rhs[k]
    if isinstance(lv, torch.Tensor):
      if not isinstance(rv, torch.Tensor) or not torch.equal(lv, rv):
        return False
    elif lv != rv:
      return False
  return True


def _run_simple_fsdp_full_ac_worker_process(
    rank: int,
    world_size: int,
    master_port: int,
    cases: list[tuple[bool, str, str]],
    shared_result: dict[str, Any],
):
  torch.set_num_threads(1)
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(master_port)
  os.environ["RANK"] = str(rank)
  os.environ["WORLD_SIZE"] = str(world_size)

  dist.init_process_group(
      backend="gloo",
      rank=rank,
      world_size=world_size,
  )

  dp_mesh = init_device_mesh(
      "cpu",
      (world_size,),
      mesh_dim_names=("fsdp",),
  )
  raw_control_pg = dist.new_group(ranks=list(range(world_size)), backend="gloo")
  assert isinstance(raw_control_pg, dist.ProcessGroup)
  control_pg = cast(dist.ProcessGroup, raw_control_pg)
  dp_pg = dp_mesh.get_group()

  algo_cfg = algorithm_config.GRPOConfig(
      loss_algo="grpo",
      loss_agg_mode="sequence-mean-token-mean",
      epsilon=0.2,
  )

  for tie_word_embeddings, hf_dir, ckpt_dir in cases:
    case_res: dict[str, Any] = {}
    cfg_ac = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=hf_dir,
        dtype="float32",
        mixed_precision_param="bfloat16",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        remat_config="decoder",
    )
    engine = TorchTitanEngine(
        config=cfg_ac,
        dp_mesh=dp_mesh,
        device=torch.device("cpu"),
    )

    assert isinstance(engine.model, Decoder)
    assert engine.model.tok_embeddings is not None
    assert engine.model.lm_head is not None
    # state_dict() triggers FusedQKVLinear._split_qkv_on_save DTensor
    # redistribution, so all ranks must invoke it together.
    sd_keys = list(engine.model.state_dict().keys())

    if rank == 0:
      case_res["has_checkpoint_wrapper"] = any(
          "_checkpoint_wrapped_module" in k
          for k, _ in engine.model.named_parameters()
      )
      case_res["opt_param_names_canonical"] = all(
          "_checkpoint_wrapped_module" not in n
          for n in engine.optimizer.param_groups[0]["param_names"]
      )
      case_res["state_dict_keys_canonical"] = all(
          "_checkpoint_wrapped_module" not in k for k in sd_keys
      )
      case_res["lm_head_cls"] = type(engine.model.lm_head).__name__
      case_res["is_tied"] = (
          engine.model.tok_embeddings._parameters["weight"]
          is engine.model.lm_head._parameters["weight"]
      )
      orig_device = engine.device
      engine.device = cast(
          torch.device, mock.Mock(spec=torch.device, type="tpu")
      )
      case_res["fused_ce_on_tpu_simple_fsdp"] = engine._should_use_fused_ce()
      engine.device = orig_device

      ref_cfg = dataclasses.replace(cfg_ac, remat_config="none")
      ref_engine = TorchTitanEngine(
          config=ref_cfg,
          dp_mesh=None,
          device=torch.device("cpu"),
      )
      worker = TorchTitanTrainerWorker(
          engine=engine,
          control_pg=control_pg,
          dp_pg=dp_pg,
          worker_id="trainer_0",
      )
      worker.initialize()
      worker.configure(algo_cfg, loss_fn="grpo", pad_id=0, eos_id=2)
      ref_engine.configure(algo_cfg, loss_fn="grpo", pad_id=0)

      payload1 = _make_payload(1)
      payload2 = _make_payload(2)
      worker.fwd_bwd(datatypes.TrainRequest(request_id="ac1", payload=payload1))
      worker.fwd_bwd(datatypes.TrainRequest(request_id="ac2", payload=payload2))
      ref_engine.fwd_bwd(payload1)
      ref_engine.fwd_bwd(payload2)

      step, metrics = worker.update()
      _, ref_metrics = ref_engine.update()
      hf_weights = worker.prepare_weight_sync()
      worker.release_weight_sync()
      ref_hf_sd = ref_engine.export_hf_state_dict(is_rank_zero=True)
      worker.stop(abort=False)
      del ref_engine, worker
      gc.collect()

      case_res["step"] = step
      case_res["metrics"] = metrics
      case_res["ref_metrics"] = ref_metrics
      case_res["hf_keys"] = sorted(hf_weights.keys())
      case_res["ref_hf_keys"] = sorted(ref_hf_sd.keys())
      case_res["weights_match"] = all(
          np.array_equal(
              hf_weights[k].buffer,
              (
                  ref_hf_sd[k].view(torch.uint16).numpy()
                  if ref_hf_sd[k].dtype == torch.bfloat16
                  else ref_hf_sd[k].numpy()
              ),
          )
          for k in hf_weights
      )
      del hf_weights, ref_hf_sd
    else:
      run_follower_loop(engine, control_pg, dp_pg, rank)

    # All ranks are synchronized again after stop(); verify DCP round-trip
    # across both remat_config='decoder' and remat_config='none' engines,
    # freeing each engine before constructing the next to stay within RAM.
    lr_sched_sd = engine.save_dcp_checkpoint(ckpt_dir, process_group=control_pg)
    dist.barrier(group=control_pg)

    expected_opt_full = _snapshot_flat_opt(engine.optimizer)
    expected_hf = engine.export_hf_state_dict(is_rank_zero=(rank == 0))

    if rank != 0:
      engine.configure(algo_cfg, loss_fn="grpo", pad_id=0)
    local_step2 = slice_payload_for_rank(_make_payload(3), rank, world_size)
    engine.fwd_bwd(local_step2)
    _, m_orig_step2 = engine.update(dp_group=dp_pg)
    del engine
    gc.collect()

    reloaded_ac = TorchTitanEngine(
        config=dataclasses.replace(cfg_ac, load_hf_weights=False),
        dp_mesh=dp_mesh,
        device=torch.device("cpu"),
    )
    reloaded_ac.load_dcp_checkpoint(
        ckpt_dir,
        train_step=1,
        policy_version=0,
        lr_scheduler_state=lr_sched_sd,
        process_group=control_pg,
    )
    ac_opt_full = _snapshot_flat_opt(reloaded_ac.optimizer)
    ac_hf = reloaded_ac.export_hf_state_dict(is_rank_zero=(rank == 0))
    if rank == 0:
      assert isinstance(reloaded_ac.model, Decoder)
      assert reloaded_ac.model.tok_embeddings is not None
      assert reloaded_ac.model.lm_head is not None
      case_res["reloaded_ac_is_tied"] = (
          reloaded_ac.model.tok_embeddings._parameters["weight"]
          is reloaded_ac.model.lm_head._parameters["weight"]
      )
      case_res["dcp_ac_opt_match"] = _flat_opt_equal(
          ac_opt_full, expected_opt_full
      )
      case_res["dcp_ac_weights_match"] = set(ac_hf.keys()) == set(
          expected_hf.keys()
      ) and all(torch.equal(ac_hf[k], expected_hf[k]) for k in expected_hf)
    del ac_opt_full, ac_hf
    reloaded_ac.configure(algo_cfg, loss_fn="grpo", pad_id=0)
    reloaded_ac.fwd_bwd(local_step2)
    _, m_ac_step2 = reloaded_ac.update(dp_group=dp_pg)
    del reloaded_ac
    gc.collect()

    reloaded_no_ac = TorchTitanEngine(
        config=dataclasses.replace(
            cfg_ac, remat_config="none", load_hf_weights=False
        ),
        dp_mesh=dp_mesh,
        device=torch.device("cpu"),
    )
    reloaded_no_ac.load_dcp_checkpoint(
        ckpt_dir,
        train_step=1,
        policy_version=0,
        lr_scheduler_state=lr_sched_sd,
        process_group=control_pg,
    )
    no_ac_opt_full = _snapshot_flat_opt(reloaded_no_ac.optimizer)
    no_ac_hf = reloaded_no_ac.export_hf_state_dict(is_rank_zero=(rank == 0))
    if rank == 0:
      case_res["dcp_no_ac_opt_match"] = _flat_opt_equal(
          no_ac_opt_full, expected_opt_full
      )
      case_res["dcp_no_ac_weights_match"] = set(no_ac_hf.keys()) == set(
          expected_hf.keys()
      ) and all(torch.equal(no_ac_hf[k], expected_hf[k]) for k in expected_hf)
    del no_ac_opt_full, no_ac_hf, expected_opt_full, expected_hf
    reloaded_no_ac.configure(algo_cfg, loss_fn="grpo", pad_id=0)
    reloaded_no_ac.fwd_bwd(local_step2)
    _, m_no_ac_step2 = reloaded_no_ac.update(dp_group=dp_pg)
    del reloaded_no_ac
    gc.collect()

    reloaded_fused = TorchTitanEngine(
        config=dataclasses.replace(
            cfg_ac, load_hf_weights=False, use_fused_ce=True
        ),
        dp_mesh=dp_mesh,
        device=torch.device("cpu"),
    )
    reloaded_fused.load_dcp_checkpoint(
        ckpt_dir,
        train_step=1,
        policy_version=0,
        lr_scheduler_state=lr_sched_sd,
        process_group=control_pg,
    )
    reloaded_fused.configure(algo_cfg, loss_fn="grpo", pad_id=0)

    def _ref_ce_fn(
        x: torch.Tensor,
        labels: torch.Tensor,
        weights: torch.Tensor,
        *,
        reduction: str,
        implementation: str,
        b_block_size: int,
        h_block_size: int,
        v_block_size: int,
        output_multiplier: float,
    ) -> torch.Tensor:
      del reduction, implementation, b_block_size, h_block_size, v_block_size
      logits = torch.matmul(x, weights).to(torch.float32) * output_multiplier
      return torch.nn.functional.cross_entropy(
          logits, labels.to(torch.int64), reduction="none"
      )

    wrapped_fused_fn = functools.partial(
        engine_lib.compute_fused_linear_logps, fused_ce_fn=_ref_ce_fn
    )
    with (
        mock.patch.object(
            reloaded_fused,
            "_should_use_fused_ce",
            autospec=True,
            return_value=True,
        ),
        mock.patch.object(
            engine_lib,
            "compute_fused_linear_logps",
            autospec=True,
            side_effect=wrapped_fused_fn,
        ) as spy_fused,
    ):
      reloaded_fused.fwd_bwd(local_step2)
    if spy_fused.call_count != 1:
      raise AssertionError(
          f"Expected 1 fused CE call, got {spy_fused.call_count}"
      )
    _, m_fused_step2 = reloaded_fused.update(dp_group=dp_pg)
    del reloaded_fused
    gc.collect()

    if rank == 0:
      case_res["m_orig_step2"] = m_orig_step2
      case_res["m_ac_step2"] = m_ac_step2
      case_res["m_no_ac_step2"] = m_no_ac_step2
      case_res["m_fused_step2"] = m_fused_step2
      shared_result[str(tie_word_embeddings)] = case_res

  dist.destroy_process_group()


class TorchTitanWorkerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = self.create_tempdir().full_path
    # Prepare HF weights
    model_cfg = tpu_qwen3.model_registry("debugmodel", attn_backend="sdpa")
    model_cfg.enable_weight_tying = False
    dummy_model = model_cfg.build().to(torch.float32)
    torch.manual_seed(42)
    with torch.no_grad():
      for p in dummy_model.parameters():
        p.data.normal_(0.0, 0.02)
    adapter = Qwen3StateDictAdapter(model_cfg, None)
    hf_sd = adapter.to_hf(dummy_model.state_dict())
    safetensors.torch.save_file(
        hf_sd, os.path.join(self.temp_dir, "model.safetensors")
    )
    with open(os.path.join(self.temp_dir, "config.json"), "w") as f:
      json.dump({"tie_word_embeddings": False}, f)

  def test_slice_payload_for_rank(self):
    p_ids = np.arange(8).reshape(4, 2)
    p_mask = np.ones((4, 2), dtype=np.int32)
    c_ids = np.arange(12).reshape(4, 3)
    c_mask = np.ones((4, 3), dtype=np.int32)
    adv = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    old_topk_token_ids = np.arange(24, dtype=np.int32).reshape(4, 3, 2)
    old_topk_logps = np.linspace(-1.0, -0.1, 24, dtype=np.float32).reshape(
        4, 3, 2
    )
    completion_attention_mask = np.arange(12).reshape(4, 3) % 2 == 0

    payload = datatypes.RLTrainerPayload(
        prompt_ids=p_ids,
        prompt_mask=p_mask,
        completion_ids=c_ids,
        completion_mask=c_mask,
        advantages=adv,
        completion_attention_mask=completion_attention_mask,
        old_topk_token_ids=old_topk_token_ids,
        old_topk_logps=old_topk_logps,
    )

    sliced_0 = slice_payload_for_rank(payload, rank=0, world_size=2)
    sliced_1 = slice_payload_for_rank(payload, rank=1, world_size=2)

    self.assertEqual(sliced_0.prompt_ids.shape, (2, 2))
    self.assertEqual(sliced_1.prompt_ids.shape, (2, 2))
    np.testing.assert_array_equal(sliced_0.advantages, [1.0, 2.0])
    np.testing.assert_array_equal(sliced_1.advantages, [3.0, 4.0])
    np.testing.assert_array_equal(
        sliced_0.completion_attention_mask, completion_attention_mask[:2]
    )
    np.testing.assert_array_equal(
        sliced_1.completion_attention_mask, completion_attention_mask[2:]
    )
    self.assertIsNotNone(sliced_0.old_topk_token_ids)
    self.assertIsNotNone(sliced_1.old_topk_token_ids)
    self.assertIsNotNone(sliced_0.old_topk_logps)
    self.assertIsNotNone(sliced_1.old_topk_logps)
    assert sliced_0.old_topk_token_ids is not None
    assert sliced_1.old_topk_token_ids is not None
    assert sliced_0.old_topk_logps is not None
    assert sliced_1.old_topk_logps is not None
    np.testing.assert_array_equal(
        sliced_0.old_topk_token_ids, old_topk_token_ids[:2]
    )
    np.testing.assert_array_equal(
        sliced_1.old_topk_token_ids, old_topk_token_ids[2:]
    )
    np.testing.assert_array_equal(sliced_0.old_topk_logps, old_topk_logps[:2])
    np.testing.assert_array_equal(sliced_1.old_topk_logps, old_topk_logps[2:])

    with self.assertRaises(ValueError):
      slice_payload_for_rank(payload, rank=0, world_size=3)

  def test_grpo_config_field_coverage(self):
    grpo_fields = {
        f.name for f in dataclasses.fields(algorithm_config.GRPOConfig)
    }
    self.assertTrue(
        grpo_loss._LOSS_FIELDS_IMPLEMENTED.isdisjoint(
            grpo_loss._FIELDS_IGNORED_BY_LOSS
        )
    )
    self.assertEqual(
        grpo_fields,
        grpo_loss._LOSS_FIELDS_IMPLEMENTED | grpo_loss._FIELDS_IGNORED_BY_LOSS,
    )

  def test_configure_validation(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )

    # Valid GRPOConfig (default loss_fn=None and explicit loss_fn="grpo")
    valid_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
    )
    engine.configure(valid_cfg, pad_id=0)
    self.assertIs(engine.algo_config, valid_cfg)
    self.assertEqual(engine.pad_id, 0)
    engine.configure(valid_cfg, loss_fn="grpo", pad_id=0)
    self.assertIs(engine.algo_config, valid_cfg)
    self.assertEqual(engine.pad_id, 0)

    # Rejection: unknown registered loss name or wrong loss_fn type or role
    with self.assertRaisesRegex(ValueError, "Unknown PyTorch policy loss"):
      engine.configure(valid_cfg, loss_fn="nonexistent_loss")
    with self.assertRaisesRegex(TypeError, "registered loss name"):
      engine.configure(valid_cfg, loss_fn=123)  # type: ignore[arg-type]
    with self.assertRaisesRegex(ValueError, "Role.ACTOR"):
      engine.configure(
          valid_cfg, loss_fn="grpo", role=datatypes.Role.CRITIC
      )

    # Rejection: unknown GRPOConfig subclass field
    @dataclasses.dataclass(kw_only=True)
    class _ExtendedGRPOConfig(algorithm_config.GRPOConfig):
      new_unhandled_knob: bool = True

    with self.assertRaisesRegex(ValueError, "new_unhandled_knob"):
      engine.configure(_ExtendedGRPOConfig(), loss_fn="grpo")

    # Rejection: invalid policy_loss_fn
    with self.assertRaisesRegex(ValueError, "policy_loss_fn='grpo'"):
      engine.configure(
          algorithm_config.GRPOConfig(
              policy_loss_fn="ppo",
              loss_algo="grpo",
              loss_agg_mode="token-mean",
          ),
          loss_fn="grpo",
      )

    # Rejection: epsilon_c
    with self.assertRaisesRegex(ValueError, "epsilon_c"):
      engine.configure(
          algorithm_config.GRPOConfig(
              loss_algo="grpo",
              loss_agg_mode="token-mean",
              epsilon_c=0.1,
          ),
          loss_fn="grpo",
      )

    # Valid: sampler_is="token" with positive threshold
    is_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        sampler_is="token",
        sampler_is_threshold=2.0,
    )
    engine.configure(is_cfg, loss_fn="grpo")

    # Rejection: invalid sampler_is or non-positive sampler_is_threshold
    bad_is_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
    )
    bad_is_cfg.sampler_is = "sequence"
    with self.assertRaisesRegex(ValueError, "sampler_is"):
      engine.configure(bad_is_cfg, loss_fn="grpo")

    bad_thresh_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        sampler_is="token",
    )
    bad_thresh_cfg.sampler_is_threshold = 0.0
    with self.assertRaisesRegex(ValueError, "sampler_is_threshold"):
      engine.configure(bad_thresh_cfg, loss_fn="grpo")

    # Rejection: sampler_rs
    with self.assertRaisesRegex(ValueError, "sampler_rs"):
      engine.configure(
          algorithm_config.GRPOConfig(
              loss_algo="grpo",
              loss_agg_mode="token-mean",
              sampler_rs="token",
              sampler_rs_min=0.5,
              sampler_rs_max=1.5,
          ),
          loss_fn="grpo",
      )

    # Rejection: score_centering
    with self.assertRaisesRegex(ValueError, "score_centering"):
      engine.configure(
          algorithm_config.GRPOConfig(
              loss_algo="grpo",
              loss_agg_mode="token-mean",
              score_centering=True,
          ),
          loss_fn="grpo",
      )

    # Rejection: seq_logprob_error_threshold
    with self.assertRaisesRegex(ValueError, "seq_logprob_error_threshold"):
      engine.configure(
          algorithm_config.GRPOConfig(
              loss_algo="grpo",
              loss_agg_mode="token-mean",
              seq_logprob_error_threshold=2.0,
          ),
          loss_fn="grpo",
      )

    # Rejection: invalid kl_loss_mode
    with self.assertRaisesRegex(ValueError, "kl_loss_mode"):
      engine.configure(
          algorithm_config.GRPOConfig(
              loss_algo="grpo",
              loss_agg_mode="token-mean",
              kl_loss_mode="unsupported_kl",
          ),
          loss_fn="grpo",
      )

  def test_compile_and_fwd_bwd_reject_unsupported_payloads(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
        use_rollout_logps=False,
    )
    engine.configure(algo_cfg, pad_id=0)
    payload = _make_payload(1)
    for field_name, bad_payload in (
        (
            "segment_ids",
            dataclasses.replace(
                payload, segment_ids=np.ones_like(payload.prompt_ids)
            ),
        ),
        (
            "sampler_is_weights",
            dataclasses.replace(
                payload,
                sampler_is_weights=np.ones(
                    (payload.completion_mask.shape[0], 1), dtype=np.float32
                ),
            ),
        ),
        (
            "routed_experts",
            dataclasses.replace(
                payload,
                routed_experts=np.zeros((2, 7, 1, 1), dtype=np.int16),
            ),
        ),
        (
            "old_topk_token_ids",
            dataclasses.replace(
                payload,
                old_topk_token_ids=np.zeros((2, 3, 4), dtype=np.int32),
            ),
        ),
        (
            "old_topk_logps",
            dataclasses.replace(
                payload,
                old_topk_logps=np.zeros((2, 3, 4), dtype=np.float32),
            ),
        ),
    ):
      with self.assertRaisesRegex(ValueError, field_name):
        engine.compile(bad_payload)
      with self.assertRaisesRegex(ValueError, field_name):
        engine.fwd_bwd(bad_payload)

    # Valid-shape sampler_is_weights and fused in-loss agreement are accepted.
    old_logps = np.full(
        payload.completion_mask.shape, -0.5, dtype=np.float32
    )
    payload_fused = dataclasses.replace(
        payload,
        old_per_token_logps=old_logps,
        sampler_agreement_applied=False,
    )
    engine.compile(payload_fused)
    engine.fwd_bwd(payload_fused)

    rollout_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
        use_rollout_logps=True,
        sampler_is="token",
    )
    engine.configure(rollout_cfg, pad_id=0)
    engine.compile(payload_fused)
    engine.fwd_bwd(payload_fused)

    payload_pre_applied = dataclasses.replace(
        payload_fused,
        sampler_is_weights=np.ones_like(
            payload.completion_mask, dtype=np.float32
        ),
        sampler_agreement_applied=True,
    )
    engine.compile(payload_pre_applied)
    engine.fwd_bwd(payload_pre_applied)
    engine.update()

  def test_configure_custom_callable_and_compile_reject_unsupported_inputs(
      self,
  ):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )

    def _custom_loss(
        inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
        algo_cfg: algorithm_config.AlgorithmConfig,
    ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
      del algo_cfg
      mask = inputs.completion_mask.to(torch.float32)
      return algorithm_config.PolicyLossOutput(
          loss_sum=-torch.sum(inputs.per_token_logps * mask),
          denominator=torch.sum(mask).clamp(min=1.0),
      )

    bad_is_algo = algorithm_config.AlgorithmConfig()
    bad_is_algo.sampler_is = "sequence"
    with self.assertRaisesRegex(ValueError, "sampler_is"):
      engine.configure(bad_is_algo, loss_fn=_custom_loss)

    with self.assertRaisesRegex(ValueError, "sampler_rs"):
      engine.configure(
          algorithm_config.AlgorithmConfig(sampler_rs_min=0.5),
          loss_fn=_custom_loss,
      )

    engine.configure(algorithm_config.AlgorithmConfig(), loss_fn=_custom_loss)
    payload = _make_payload(1)
    engine.compile(None)
    engine.compile(payload)
    payload_with_segments = dataclasses.replace(
        payload, segment_ids=np.ones_like(payload.prompt_ids)
    )
    with self.assertRaisesRegex(ValueError, "segment_ids"):
      engine.compile(payload_with_segments)

    payload_with_bad_is_weights = dataclasses.replace(
        payload,
        sampler_is_weights=np.ones(
            (payload.completion_mask.shape[0], 1), dtype=np.float32
        ),
    )
    with self.assertRaisesRegex(ValueError, "sampler_is_weights"):
      engine.compile(payload_with_bad_is_weights)

    payload_with_is_weights = dataclasses.replace(
        payload,
        sampler_is_weights=np.ones_like(
            payload.completion_mask, dtype=np.float32
        ),
    )
    engine.compile(payload_with_is_weights)

  def test_per_token_logps_and_compile_reject_packed_and_routed_experts(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
    )
    worker = TorchTitanTrainerWorker(engine=engine)
    worker.start()
    worker.configure(algo_cfg, loss_fn="grpo", pad_id=0, eos_id=2)

    payload = _make_payload(1)
    logps_base = datatypes.LogprobsRequest(
        prompt_tokens=payload.prompt_ids,
        completion_tokens=payload.completion_ids,
        temperature=1.0,
        pad_id=0,
        eos_id=2,
    )
    for field_name, bad_req in (
        (
            "segment_ids",
            dataclasses.replace(
                logps_base, segment_ids=np.ones_like(payload.prompt_ids)
            ),
        ),
        (
            "segment_positions",
            dataclasses.replace(
                logps_base, segment_positions=np.ones_like(payload.prompt_ids)
            ),
        ),
        (
            "routed_experts",
            dataclasses.replace(
                logps_base,
                routed_experts=np.zeros((2, 7, 1, 1), dtype=np.int16),
            ),
        ),
        (
            "token_mask",
            dataclasses.replace(
                logps_base, token_mask=np.ones((2, 3), dtype=np.bool_)
            ),
        ),
    ):
      with self.assertRaisesRegex(ValueError, field_name):
        worker.per_token_logps(bad_req)

    for field_name, bad_payload in (
        (
            "segment_positions",
            dataclasses.replace(
                payload, segment_positions=np.ones_like(payload.prompt_ids)
            ),
        ),
        (
            "routed_experts",
            dataclasses.replace(
                payload,
                routed_experts=np.zeros((2, 7, 1, 1), dtype=np.int16),
            ),
        ),
        (
            "old_topk_token_ids",
            dataclasses.replace(
                payload,
                old_topk_token_ids=np.zeros((2, 3, 4), dtype=np.int32),
            ),
        ),
        (
            "old_topk_logps",
            dataclasses.replace(
                payload,
                old_topk_logps=np.zeros((2, 3, 4), dtype=np.float32),
            ),
        ),
    ):
      with self.assertRaisesRegex(ValueError, field_name):
        engine.compile(bad_payload)
      with self.assertRaisesRegex(ValueError, field_name):
        worker.compile(bad_payload)
      with self.assertRaisesRegex(ValueError, field_name):
        worker.fwd_bwd(datatypes.TrainRequest(payload=bad_payload))
      self.assertFalse(worker._spmd_broken)

    worker.configure(
        dataclasses.replace(
            algo_cfg, use_rollout_logps=True, sampler_is="token"
        ),
        loss_fn="grpo",
        pad_id=0,
        eos_id=2,
    )
    payload_fused = dataclasses.replace(
        payload,
        old_per_token_logps=np.full(
            payload.completion_mask.shape, -0.5, dtype=np.float32
        ),
        sampler_agreement_applied=False,
    )
    engine.compile(payload_fused)
    worker.compile(payload_fused)
    worker.fwd_bwd(datatypes.TrainRequest(payload=payload_fused))
    _, fused_metrics = worker.update()
    self.assertIn("entropy", fused_metrics)
    self.assertIn("rollout_corr/probs_pearson_corr", fused_metrics)
    self.assertFalse(worker._spmd_broken)

  def test_multiprocess_worker_loop_and_hf_export(self):
    self.assertTrue(TorchTitanEngineConfig().load_hf_weights)
    world_size = 2
    master_port = portpicker.pick_unused_port()
    with mp.Manager() as manager:  # pyrefly: ignore[missing-attribute]
      managed_result = manager.dict()
      mp.spawn(
          _run_worker_process,
          args=(world_size, master_port, self.temp_dir, managed_result),
          nprocs=world_size,
          join=True,
      )
      shared_result = dict(managed_result)

    # Verify lifecycle flags without legacy capability negotiation keys
    self.assertTrue(shared_result["init_metadata"]["initialized"])
    self.assertTrue(shared_result["reinit_metadata"]["ready"])
    self.assertTrue(shared_result["start_metadata"]["started"])
    self.assertTrue(shared_result["configure_metadata"]["configured"])
    self.assertNotEmpty(shared_result["worker_instance_id"])
    self.assertEqual(
        shared_result["info_instance_id"],
        shared_result["worker_instance_id"],
    )
    for forbidden_key in (
        "accepts_callable_loss",
        "requires_target_state",
        "needs_aot_compile",
        "supported_losses",
        "trainer_framework",
    ):
      self.assertNotIn(forbidden_key, shared_result["init_metadata"])
      self.assertNotIn(forbidden_key, shared_result["info_resources"])

    self.assertEqual(shared_result["step"], 1)
    metrics = shared_result["metrics"]
    self.assertIn("loss", metrics)
    self.assertIn("grad_norm", metrics)
    self.assertIn("learning_rate", metrics)

    self.assertIn("entropy", metrics)

    # Parity with 1-rank reference
    ref_metrics = shared_result["ref_metrics"]
    self.assertAlmostEqual(metrics["loss"], ref_metrics["loss"], places=4)
    self.assertAlmostEqual(
        metrics["grad_norm"], ref_metrics["grad_norm"], places=4
    )
    self.assertAlmostEqual(metrics["entropy"], ref_metrics["entropy"], places=3)

    # 2-rank FSDP2 MixedPrecisionPolicy casts embeddings/RMSNorm to bf16 while
    # 1-rank torch.autocast keeps them fp32 (~1.2e-4 logp delta on bf16).
    np.testing.assert_allclose(
        shared_result["worker_logps"],
        shared_result["ref_logps"],
        rtol=1e-3,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        shared_result["worker_logps_3"],
        shared_result["ref_logps_3"],
        rtol=1e-3,
        atol=1e-3,
    )

    self.assertEqual(shared_result["fsdp_param_dtypes"], ["torch.float32"])
    self.assertEqual(shared_result["ref_param_dtypes"], ["torch.float32"])
    self.assertEqual(shared_result["fsdp_opt_dtypes"], ["torch.float32"])
    self.assertEqual(shared_result["ref_opt_dtypes"], ["torch.float32"])
    self.assertEqual(shared_result["fsdp_act_dtypes"], ["torch.bfloat16"])
    self.assertEqual(shared_result["ref_act_dtypes"], ["torch.bfloat16"])
    self.assertEqual(shared_result["hf_dtypes"], ["bf16"])
    self.assertEqual(shared_result["ref_hf_dtypes"], ["torch.bfloat16"])

    self.assertEqual(
        set(shared_result["hf_keys"]),
        set(shared_result["ref_hf_keys"]),
    )
    self.assertTrue(shared_result["weights_match"])
    self.assertEqual(shared_result["stopped_events"], [False])

  def test_sequence_bucketing_parity(self):
    cfg_unbucketed = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        seq_bucket_size=0,
    )
    cfg_bucketed = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        seq_bucket_size=16,
    )
    engine_unbucketed = TorchTitanEngine(
        config=cfg_unbucketed,
        dp_mesh=None,
        device=torch.device("cpu"),
    )
    engine_bucketed = TorchTitanEngine(
        config=cfg_bucketed,
        dp_mesh=None,
        device=torch.device("cpu"),
    )

    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
    )
    engine_unbucketed.configure(
        algo_cfg, loss_fn="grpo", pad_id=0
    )
    engine_bucketed.configure(
        algo_cfg, loss_fn="grpo", pad_id=0
    )

    prompt_ids = np.array(
        [[10, 11, 12, 13, 14], [0, 0, 15, 16, 17]], dtype=np.int32
    )
    prompt_mask = np.array([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]], dtype=np.int32)
    completion_ids = np.array(
        [[20, 21, 22, 23, 24, 25, 2], [26, 27, 28, 2, 0, 0, 0]], dtype=np.int32
    )
    completion_mask = np.array(
        [[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0]], dtype=np.int32
    )
    advantages = np.array([1.5, -0.5], dtype=np.float32)

    payload = datatypes.RLTrainerPayload(
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        completion_ids=completion_ids,
        completion_mask=completion_mask,
        advantages=advantages,
    )

    logps_unbucketed = engine_unbucketed.per_token_logps(
        prompt_ids,
        completion_ids,
        pad_id=0,
        temperature=1.0,
        prompt_mask=prompt_mask > 0,
    )
    logps_bucketed = engine_bucketed.per_token_logps(
        prompt_ids,
        completion_ids,
        pad_id=0,
        temperature=1.0,
        prompt_mask=prompt_mask > 0,
    )
    self.assertEqual(logps_unbucketed.shape, (2, 7))
    self.assertEqual(logps_bucketed.shape, (2, 7))
    np.testing.assert_allclose(logps_unbucketed, logps_bucketed, atol=1e-5)

    engine_unbucketed.fwd_bwd(payload)
    engine_bucketed.fwd_bwd(payload)

    step_u, update_u = engine_unbucketed.update()
    step_b, update_b = engine_bucketed.update()
    self.assertEqual(step_u, step_b)
    self.assertAlmostEqual(update_u["loss"], update_b["loss"], places=4)
    self.assertAlmostEqual(
        update_u["grad_norm"], update_b["grad_norm"], places=4
    )

  def test_sequence_bucketing_256_unaligned_2d_advantages(self):
    cfg_unbucketed = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        seq_bucket_size=0,
    )
    cfg_bucketed = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        seq_bucket_size=256,
    )
    engine_unbucketed = TorchTitanEngine(
        config=cfg_unbucketed,
        dp_mesh=None,
        device=torch.device("cpu"),
    )
    engine_bucketed = TorchTitanEngine(
        config=cfg_bucketed,
        dp_mesh=None,
        device=torch.device("cpu"),
    )

    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
    )
    engine_unbucketed.configure(
        algo_cfg, loss_fn="grpo", pad_id=0
    )
    engine_bucketed.configure(
        algo_cfg, loss_fn="grpo", pad_id=0
    )

    prompt_ids = np.array(
        [[10, 11, 12, 13, 14], [0, 0, 15, 16, 17]], dtype=np.int32
    )
    prompt_mask = np.array([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]], dtype=np.int32)
    completion_ids = np.full((2, 10), 21, dtype=np.int32)
    completion_ids[0, 9] = 2
    completion_ids[1, 6] = 2
    completion_ids[1, 7:] = 0
    completion_mask = np.array(
        [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]],
        dtype=np.int32,
    )
    advantages_2d = np.tile(
        np.array([[1.5], [-0.5]], dtype=np.float32), (1, 10)
    )

    payload = datatypes.RLTrainerPayload(
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        completion_ids=completion_ids,
        completion_mask=completion_mask,
        advantages=advantages_2d,
    )

    engine_unbucketed.fwd_bwd(payload)
    engine_bucketed.fwd_bwd(payload)

    step_u, update_u = engine_unbucketed.update()
    step_b, update_b = engine_bucketed.update()
    self.assertEqual(step_u, step_b)
    self.assertAlmostEqual(update_u["loss"], update_b["loss"], places=4)
    self.assertAlmostEqual(
        update_u["grad_norm"], update_b["grad_norm"], places=4
    )

  def test_multiprocess_checkpoint_save_and_restore(self):
    world_size = 2
    master_port = portpicker.pick_unused_port()
    ckpt_dir = self.create_tempdir("ckpt_dir").full_path
    with mp.Manager() as manager:  # pyrefly: ignore[missing-attribute]
      managed_result = manager.dict()
      mp.spawn(
          _run_checkpoint_worker_process,
          args=(
              world_size,
              master_port,
              self.temp_dir,
              ckpt_dir,
              managed_result,
          ),
          nprocs=world_size,
          join=True,
      )
      shared_result = dict(managed_result)

    self.assertFalse(shared_result["step_1_saved"])
    self.assertTrue(shared_result["step_2_saved"])

    step_2_meta_path = os.path.join(ckpt_dir, "step_2", "metadata.json")
    self.assertTrue(os.path.exists(step_2_meta_path))
    with open(step_2_meta_path, "r") as f:
      meta_json = json.load(f)
    self.assertEqual(meta_json["global_step"], 2)
    self.assertEqual(meta_json["step"], 2)
    self.assertEqual(meta_json["policy_version"], 2)

    self.assertEqual(shared_result["restored_train_step"], 2)
    self.assertEqual(shared_result["restored_policy_version"], 2)
    self.assertEqual(shared_result["restored_param_dtypes"], ["torch.float32"])
    self.assertEqual(shared_result["restored_opt_dtypes"], ["torch.float32"])

    # 5-step continuous vs. step-2 restored numerical parity
    m3_c, m3_r = shared_result["m3_cont"], shared_result["m3_rest"]
    m4_c, m4_r = shared_result["m4_cont"], shared_result["m4_rest"]
    m5_c, m5_r = shared_result["m5_cont"], shared_result["m5_rest"]

    self.assertAlmostEqual(m3_c["loss"], m3_r["loss"], places=5)
    self.assertAlmostEqual(
        m3_c["learning_rate"], m3_r["learning_rate"], places=5
    )

    self.assertAlmostEqual(m4_c["loss"], m4_r["loss"], places=5)
    self.assertAlmostEqual(
        m4_c["learning_rate"], m4_r["learning_rate"], places=5
    )

    self.assertAlmostEqual(m5_c["loss"], m5_r["loss"], places=5)
    self.assertAlmostEqual(
        m5_c["learning_rate"], m5_r["learning_rate"], places=5
    )

    self.assertTrue(
        shared_result["step5_weights_parity"],
        "Final step-5 exported weights must match exactly (atol=1e-6) between"
        " continuous and restored runs.",
    )

  def test_dcp_checkpoint_uses_public_accelerator_synchronize(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    ckpt_dir = self.create_tempdir("accel_sync_ckpt").full_path

    fake_tpu_mod = mock.Mock()
    fake_tpu_mod.synchronize.side_effect = RuntimeError(
        "torch.tpu.synchronize is internal to TorchTPU"
    )
    engine.device = cast(torch.device, mock.Mock(spec=torch.device, type="tpu"))

    with (
        mock.patch.object(torch.accelerator, "is_available", return_value=True),
        mock.patch.object(torch.accelerator, "synchronize") as mock_sync,
        mock.patch.object(torch, "tpu", fake_tpu_mod, create=True),
    ):
      lr_sd = engine.save_dcp_checkpoint(ckpt_dir)
      self.assertEqual(mock_sync.call_count, 1)
      engine.load_dcp_checkpoint(
          ckpt_dir,
          train_step=3,
          policy_version=3,
          lr_scheduler_state=lr_sd,
      )
      self.assertEqual(mock_sync.call_count, 2)
      fake_tpu_mod.synchronize.assert_not_called()
    self.assertEqual(engine.train_step, 3)
    self.assertEqual(engine.policy_version, 3)

  def test_checkpoint_policy_version_override_and_restore(self):
    ckpt_dir = self.create_tempdir("ckpt_pv_override").full_path
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        checkpoint_dir=ckpt_dir,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
    )
    engine.configure(algo_cfg, loss_fn="grpo", pad_id=0)
    worker = TorchTitanTrainerWorker(engine=engine)
    worker.start()

    payload = _make_payload(1)
    _ = worker.fwd_bwd(datatypes.TrainRequest(payload=payload))
    _, _ = worker.update()
    _ = worker.fwd_bwd(datatypes.TrainRequest(payload=payload))
    _, _ = worker.update()
    self.assertEqual(engine.train_step, 2)
    self.assertEqual(engine.policy_version, 0)

    resp = worker.save_checkpoint(
        metadata={"step": 2, "global_step": 1, "policy_version": 1},
        force=True,
    )
    self.assertTrue(resp.metadata["checkpoint_saved"])

    step_2_meta = json.loads(
        (epath.Path(ckpt_dir) / "step_2" / "metadata.json").read_text()
    )
    self.assertEqual(step_2_meta["policy_version"], 1)

    public_meta = worker.restore_checkpoint(step=2)
    self.assertIsNotNone(public_meta)
    self.assertEqual(public_meta["policy_version"], 1)
    self.assertEqual(engine.policy_version, 1)
    self.assertEqual(worker.heartbeat().policy_version, 1)

  def test_prepare_weight_sync_aligns_policy_version(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    worker = TorchTitanTrainerWorker(engine=engine)
    worker.start()
    self.assertEqual(engine.policy_version, 0)

    sync_req = datatypes.WeightSyncRequest(policy_version=5, request_id="r5")
    _ = worker.prepare_weight_sync(sync_req)
    self.assertEqual(engine.policy_version, 5)
    self.assertEqual(worker.heartbeat().policy_version, 5)

  def test_prepare_weight_sync_export_failure_does_not_advance_policy_version(
      self,
  ):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    worker = TorchTitanTrainerWorker(engine=engine)
    worker.start()
    self.assertEqual(engine.policy_version, 0)

    sync_req = datatypes.WeightSyncRequest(policy_version=5, request_id="r5")
    with mock.patch.object(
        engine, "export_hf_state_dict", side_effect=RuntimeError("export boom")
    ):
      with self.assertRaisesRegex(RuntimeError, "export boom"):
        worker.prepare_weight_sync(sync_req)

    self.assertEqual(engine.policy_version, 0)
    self.assertEqual(worker.heartbeat().policy_version, 0)

  def test_save_checkpoint_respects_max_to_keep_and_prunes_stale_uncommitted(
      self,
  ):
    ckpt_dir = self.create_tempdir("ckpt_max_to_keep").full_path
    base = epath.Path(ckpt_dir)
    # Pre-seed a stale uncommitted directory with a dotfile (.metadata only).
    stale = base / "step_1"
    stale.mkdir(parents=True, exist_ok=True)
    (stale / ".metadata").write_text("partial")

    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        checkpoint_dir=ckpt_dir,
        save_interval_steps=2,
        max_to_keep=2,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
    )
    engine.configure(algo_cfg, loss_fn="grpo", pad_id=0)
    worker = TorchTitanTrainerWorker(engine=engine)
    worker.start()

    for step_num in (2, 4, 6):
      resp = worker.save_checkpoint(
          metadata={"step": step_num, "policy_version": step_num // 2},
          step=step_num,
      )
      self.assertTrue(resp.metadata["checkpoint_saved"])

    remaining = sorted(d.name for d in base.iterdir() if d.is_dir())
    self.assertEqual(remaining, ["step_4", "step_6"])

  def test_export_hf_state_dict_offloads_to_cpu_before_to_hf(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="bfloat16",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    observed: list[tuple[bool, bool, str, torch.dtype]] = []
    adapter = engine.state_dict_adapter
    assert adapter is not None
    orig_to_hf = adapter.to_hf

    def _spy_to_hf(sd):
      for v in sd.values():
        observed.append((
            isinstance(v, DTensor),
            isinstance(v, torch.Tensor),
            v.device.type,
            v.dtype,
        ))
      return orig_to_hf(sd)

    with mock.patch.object(adapter, "to_hf", side_effect=_spy_to_hf):
      hf_sd = engine.export_hf_state_dict(is_rank_zero=True)

    self.assertNotEmpty(observed)
    for is_dtensor, is_plain_tensor, dev_type, dtype in observed:
      self.assertFalse(is_dtensor)
      self.assertTrue(is_plain_tensor)
      self.assertEqual(dev_type, "cpu")
      self.assertEqual(dtype, torch.bfloat16)
    self.assertNotEmpty(hf_sd)
    self.assertTrue(
        all(t.dtype == torch.bfloat16 for t in hf_sd.values())
    )
    self.assertTrue(
        all(p.dtype == torch.float32 for p in engine.model.parameters())
    )

  def test_load_hf_weights_merges_through_torchtitan_helper(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    calls: list[tuple[torch.nn.Module, dict[str, torch.Tensor]]] = []

    def _fake_merge(
        model: torch.nn.Module, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
      calls.append((model, state_dict))
      # A complete replacement: loading must use the returned dict, not the
      # one passed in.
      return {
          name: torch.full_like(param, 0.5)
          for name, param in model.named_parameters()
      }

    # `create=True`: TorchTitan versions before the `w13` sync lack the helper.
    with mock.patch.object(
        tpu_utils, "merge_into_fused_parameters", _fake_merge, create=True
    ):
      engine.load_hf_weights_from_dir(self.temp_dir)

    self.assertLen(calls, 1)
    model, state_dict = calls[0]
    self.assertIs(model, engine.model)
    self.assertIn("tok_embeddings.weight", state_dict)
    for name, param in engine.model.named_parameters():
      self.assertTrue(
          torch.equal(param, torch.full_like(param, 0.5)), msg=name
      )

  def test_fp32_master_weights_from_bf16_safetensors_and_lr_1e6_update(self):
    bf16_dir = self.create_tempdir("bf16_hf").full_path
    src_sd = safetensors.torch.load_file(
        os.path.join(self.temp_dir, "model.safetensors"), device="cpu"
    )
    bf16_sd = {k: v.to(torch.bfloat16) for k, v in src_sd.items()}
    safetensors.torch.save_file(
        bf16_sd, os.path.join(bf16_dir, "model.safetensors")
    )
    with open(os.path.join(bf16_dir, "config.json"), "w") as f:
      json.dump({"tie_word_embeddings": False}, f)

    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=bf16_dir,
        dtype="float32",
        mixed_precision_param="bfloat16",
        learning_rate=1e-6,
        warmup_steps=0,
        decay_steps=10,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    self.assertTrue(
        all(p.dtype == torch.float32 for p in engine.model.parameters())
    )

    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
    )
    engine.configure(algo_cfg, loss_fn="grpo", pad_id=0)

    observed_act_dtypes: list[torch.dtype] = []
    gate = _ffn_gate_projection(engine.model.layers["0"].feed_forward)
    hook = gate.register_forward_hook(
        lambda _mod, _inp, out: observed_act_dtypes.append(out.dtype)
    )
    before_params = {
        name: p.detach().clone()
        for name, p in engine.model.named_parameters()
    }
    try:
      engine.fwd_bwd(_make_payload(1))
      _, metrics = engine.update()
    finally:
      hook.remove()

    self.assertIn("loss", metrics)
    self.assertEqual(observed_act_dtypes, [torch.bfloat16])

    self.assertEqual(_adam_moment_dtypes(engine.optimizer), ["torch.float32"])

    total_elems = 0
    changed_elems = 0
    for name, param in engine.model.named_parameters():
      diff = (param.detach() != before_params[name])
      total_elems += diff.numel()
      changed_elems += int(diff.sum().item())
    self.assertGreater(changed_elems / total_elems, 0.9)

    exported = engine.export_hf_state_dict(is_rank_zero=True)
    self.assertNotEmpty(exported)
    self.assertTrue(all(t.dtype == torch.bfloat16 for t in exported.values()))
    self.assertTrue(
        all(p.dtype == torch.float32 for p in engine.model.parameters())
    )

  def test_stop_abort_does_not_block_on_step_lock(self):
    mock_engine = mock.MagicMock()
    mock_engine.policy_version = 0
    worker = TorchTitanTrainerWorker(engine=mock_engine)
    worker.start()

    worker._step_lock.acquire()
    try:
      with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(lambda: worker.stop(abort=True))
        resp = future.result(timeout=2.0)
    finally:
      worker._step_lock.release()

    self.assertTrue(resp.metadata["stopped"])
    self.assertTrue(resp.metadata["abort"])
    self.assertEqual(worker.state, datatypes.WorkerState.STOPPED)
    self.assertTrue(worker._spmd_broken)
    with self.assertRaisesRegex(RuntimeError, "broken or desynchronized"):
      worker.update()

  def test_spmd_broken_poisons_subsequent_calls_after_broadcast_failure(self):
    mock_engine = mock.MagicMock()
    mock_engine.policy_version = 1
    mock_engine.update.side_effect = RuntimeError("boom after broadcast")
    mock_pg = mock.MagicMock()
    worker = TorchTitanTrainerWorker(engine=mock_engine, control_pg=mock_pg)
    worker.start()

    with mock.patch.object(dist, "broadcast_object_list") as mock_bcast:
      with self.assertRaisesRegex(RuntimeError, "boom after broadcast"):
        worker.update()
      self.assertEqual(mock_bcast.call_count, 1)

      self.assertTrue(worker._spmd_broken)
      self.assertEqual(worker.state, datatypes.WorkerState.ERROR)

      mock_engine.update.side_effect = None
      for fn in (
          worker.update,
          worker.compile,
          worker.prepare_weight_sync,
      ):
        with self.assertRaisesRegex(RuntimeError, "broken or desynchronized"):
          fn()
      # Broadcast was never re-invoked after SPMD group was poisoned.
      self.assertEqual(mock_bcast.call_count, 1)

  def test_save_checkpoint_clears_stale_files_in_existing_step_dir(self):
    ckpt_dir = self.create_tempdir("ckpt_stale_overwrite").full_path
    step_dir = epath.Path(ckpt_dir) / "step_2"
    step_dir.mkdir(parents=True, exist_ok=True)
    stale_shard = step_dir / "stale_shard.distcp"
    stale_shard.write_text("stale")
    (step_dir / "metadata.json").write_text('{"step": 2}')

    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        checkpoint_dir=ckpt_dir,
        save_interval_steps=2,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
    )
    engine.configure(algo_cfg, loss_fn="grpo", pad_id=0)
    worker = TorchTitanTrainerWorker(engine=engine)
    worker.start()

    resp = worker.save_checkpoint(metadata={"step": 2}, step=2, force=True)
    self.assertTrue(resp.metadata["checkpoint_saved"])
    self.assertFalse(stale_shard.exists())
    self.assertTrue((step_dir / "metadata.json").exists())
    self.assertTrue((step_dir / ".metadata").exists())

  def test_rank0_rejects_empty_prompt_before_broadcast_without_poisoning(self):
    mock_engine = mock.MagicMock()
    mock_engine.policy_version = 1
    mock_pg = mock.MagicMock()
    mock_dp_pg = mock.MagicMock()
    worker = TorchTitanTrainerWorker(
        engine=mock_engine, control_pg=mock_pg, dp_pg=mock_dp_pg
    )
    worker.start()

    bad_payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array([[10, 11], [0, 0]], dtype=np.int32),
        prompt_mask=np.array([[1, 1], [0, 0]], dtype=np.int32),
        completion_ids=np.array([[20, 2], [21, 2]], dtype=np.int32),
        completion_mask=np.array([[1, 1], [1, 1]], dtype=np.int32),
        advantages=np.array([1.0, -1.0], dtype=np.float32),
    )
    bad_logps_req = datatypes.LogprobsRequest(
        request_id="lp_empty",
        prompt_tokens=np.array([[10, 11], [0, 0]], dtype=np.int32),
        completion_tokens=np.array([[20, 2], [21, 2]], dtype=np.int32),
        temperature=1.0,
        pad_id=0,
        eos_id=2,
    )

    with (
        mock.patch.object(dist, "get_world_size", return_value=2),
        mock.patch.object(dist, "broadcast_object_list") as mock_bcast,
    ):
      with self.assertRaisesRegex(ValueError, "prompt_len <= 0"):
        worker.fwd_bwd(datatypes.TrainRequest(payload=bad_payload))
      with self.assertRaisesRegex(ValueError, "prompt_len <= 0"):
        worker.per_token_logps(bad_logps_req)
      mock_bcast.assert_not_called()
    self.assertFalse(worker._spmd_broken)
    self.assertEqual(worker.state, datatypes.WorkerState.READY)

  def test_per_token_logps_takes_prompt_validity_from_token_mask(self):
    mock_engine = mock.MagicMock()
    mock_engine.policy_version = 1
    mock_engine.per_token_logps.return_value = np.zeros(
        (2, 2), dtype=np.float32
    )
    worker = TorchTitanTrainerWorker(
        engine=mock_engine, control_pg=mock.MagicMock(), dp_pg=mock.MagicMock()
    )
    worker.start()
    # `pad_id` is 0. Rows 0 and 2 hold a real prompt token equal to it, which
    # only `token_mask` keeps in context.
    request = datatypes.LogprobsRequest(
        prompt_tokens=np.array(
            [[0, 10, 0, 11], [12, 13, 14, 15], [0, 0, 0, 16]], dtype=np.int32
        ),
        completion_tokens=np.array([[20, 2], [21, 2], [22, 2]], dtype=np.int32),
        temperature=1.0,
        pad_id=0,
        eos_id=2,
        token_mask=np.array(
            [[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 0]],
            dtype=np.bool_,
        ),
    )

    def _gather(local_logps, gathered, **kwargs):
      del kwargs
      gathered[:] = [local_logps, local_logps]

    with (
        mock.patch.object(dist, "get_world_size", return_value=2),
        mock.patch.object(dist, "broadcast_object_list") as broadcast,
        mock.patch.object(dist, "gather_object", side_effect=_gather),
    ):
      worker.per_token_logps(request)
      # The batch of 3 is padded with a copy of row 0 and split over 2 ranks.
      command = broadcast.call_args.args[0][0]
      self.assertEqual(command[0], "per_token_logps")
      np.testing.assert_array_equal(command[2][0], [[0, 1, 1, 1], [1, 1, 1, 1]])
      np.testing.assert_array_equal(command[2][1], [[0, 0, 1, 1], [0, 1, 1, 1]])
      np.testing.assert_array_equal(
          mock_engine.per_token_logps.call_args.kwargs["prompt_mask"],
          command[2][0],
      )

      # Without `token_mask`, prompt validity is inferred from the pad ID.
      worker.per_token_logps(dataclasses.replace(request, token_mask=None))
      np.testing.assert_array_equal(
          mock_engine.per_token_logps.call_args.kwargs["prompt_mask"],
          [[0, 1, 0, 1], [1, 1, 1, 1]],
      )

  def test_release_weight_sync_none_handles_exporter_and_transitions_ready(
      self,
  ):
    mock_engine = mock.MagicMock()
    mock_engine.policy_version = 1
    mock_exporter = mock.MagicMock()
    worker = TorchTitanTrainerWorker(
        engine=mock_engine, weight_sync_exporter=mock_exporter
    )
    worker.state = datatypes.WorkerState.SYNCING

    worker.release_weight_sync(None)

    mock_exporter.release_weight_sync.assert_not_called()
    self.assertEqual(worker.state, datatypes.WorkerState.READY)

  def test_prepare_weight_sync_failure_transitions_to_error(self):
    mock_engine = mock.MagicMock()
    mock_engine.policy_version = 1
    mock_engine.export_hf_state_dict.side_effect = RuntimeError("export boom")
    worker = TorchTitanTrainerWorker(engine=mock_engine)
    worker.start()

    with self.assertRaisesRegex(RuntimeError, "export boom"):
      worker.prepare_weight_sync(
          datatypes.WeightSyncRequest(policy_version=2, request_id="r2")
      )
    self.assertEqual(worker.state, datatypes.WorkerState.ERROR)

  def test_custom_policy_loss_closure_multiprocess_fsdp_parity(self):
    world_size = 2
    master_port = portpicker.pick_unused_port()
    with mp.Manager() as manager:  # pyrefly: ignore[missing-attribute]
      managed_result = manager.dict()
      mp.spawn(
          _run_custom_loss_worker_process,
          args=(world_size, master_port, self.temp_dir, managed_result),
          nprocs=world_size,
          join=True,
      )
      shared_result = dict(managed_result)

    self.assertTrue(shared_result["stdlib_pickle_failed"])
    self.assertTrue(shared_result["configured"])
    self.assertEqual(shared_result["step"], 1)
    self.assertEqual(shared_result["ref_step"], 1)

    metrics = shared_result["metrics"]
    ref_metrics = shared_result["ref_metrics"]
    self.assertIn("custom_metric", metrics)
    self.assertAlmostEqual(metrics["loss"], ref_metrics["loss"], places=4)
    self.assertAlmostEqual(
        metrics["grad_norm"], ref_metrics["grad_norm"], places=4
    )
    self.assertAlmostEqual(
        metrics["custom_metric"], ref_metrics["custom_metric"], places=5
    )

  def test_custom_loss_dry_run_rejects_on_rank0_before_broadcast(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    mock_pg = mock.create_autospec(dist.ProcessGroup, instance=True)
    worker = TorchTitanTrainerWorker(engine=engine, control_pg=mock_pg)
    worker.start()

    algo_cfg = algorithm_config.AlgorithmConfig(
        beta=0.0, use_rollout_logps=False
    )

    def _bad_return_type(
        inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
        algo_config_arg: algorithm_config.AlgorithmConfig,
    ) -> Any:
      del inputs, algo_config_arg
      return "not_a_policy_loss_output"

    def _wrong_framework_tensor_loss(
        inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
        algo_config_arg: algorithm_config.AlgorithmConfig,
    ) -> Any:
      del inputs, algo_config_arg
      return algorithm_config.PolicyLossOutput(
          loss_sum=np.array(1.0, dtype=np.float32),
          denominator=torch.tensor(1.0),
      )

    def _detached_loss(
        inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
        algo_config_arg: algorithm_config.AlgorithmConfig,
    ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
      del algo_config_arg
      detached = (-torch.sum(inputs.per_token_logps)).detach()
      return algorithm_config.PolicyLossOutput(
          loss_sum=detached,
          denominator=torch.tensor(1.0),
      )

    def _bad_metric_loss(
        inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
        algo_config_arg: algorithm_config.AlgorithmConfig,
    ) -> Any:
      del algo_config_arg
      return algorithm_config.PolicyLossOutput(
          loss_sum=-torch.sum(inputs.per_token_logps),
          denominator=torch.tensor(1.0),
          metrics={"bad": 1.0},
      )

    with mock.patch.object(
        dist, "broadcast_object_list", autospec=True
    ) as mock_bcast:
      with self.assertRaisesRegex(TypeError, "PolicyLossOutput"):
        worker.configure(algo_cfg, loss_fn=_bad_return_type)
      with self.assertRaisesRegex(TypeError, "torch.Tensor"):
        worker.configure(algo_cfg, loss_fn=_wrong_framework_tensor_loss)
      with self.assertRaisesRegex(ValueError, "requires_grad"):
        worker.configure(algo_cfg, loss_fn=_detached_loss)
      with self.assertRaisesRegex(TypeError, "torch.Tensor"):
        worker.configure(algo_cfg, loss_fn=_bad_metric_loss)
      mock_bcast.assert_not_called()

    self.assertFalse(worker._spmd_broken)
    self.assertEqual(worker.state, datatypes.WorkerState.READY)

  def test_configure_invokes_policy_loss_plugin_validate_before_dry_run_and_broadcast(
      self,
  ):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    mock_pg = mock.create_autospec(dist.ProcessGroup, instance=True)
    worker = TorchTitanTrainerWorker(engine=engine, control_pg=mock_pg)
    worker.start()

    algo_cfg = algorithm_config.AlgorithmConfig(
        beta=0.0, use_rollout_logps=False
    )
    events: list[str] = []

    class _FailingPlugin:

      def validate(
          self, algo_config_arg: algorithm_config.AlgorithmConfig
      ) -> None:
        del algo_config_arg
        events.append("failing_validate")
        raise ValueError("unsupported torch plugin config")

      def __call__(
          self,
          inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
          algo_config_arg: algorithm_config.AlgorithmConfig,
      ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
        del algo_config_arg
        events.append("failing_call")
        return algorithm_config.PolicyLossOutput(
            loss_sum=-torch.sum(inputs.per_token_logps),
            denominator=torch.tensor(1.0),
        )

    class _ValidPlugin:

      def validate(
          self, algo_config_arg: algorithm_config.AlgorithmConfig
      ) -> None:
        del algo_config_arg
        events.append("validate")

      def __call__(
          self,
          inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
          algo_config_arg: algorithm_config.AlgorithmConfig,
      ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
        del algo_config_arg
        events.append("call")
        mask = inputs.completion_mask.to(torch.float32)
        return algorithm_config.PolicyLossOutput(
            loss_sum=-torch.sum(inputs.per_token_logps * mask),
            denominator=torch.sum(mask).clamp(min=1.0),
        )

    with mock.patch.object(
        dist, "broadcast_object_list", autospec=True
    ) as mock_bcast:
      with self.assertRaisesRegex(
          ValueError, "unsupported torch plugin config"
      ):
        worker.configure(algo_cfg, loss_fn=_FailingPlugin())
      mock_bcast.assert_not_called()
      self.assertEqual(events, ["failing_validate"])
      self.assertFalse(worker._spmd_broken)
      self.assertEqual(worker.state, datatypes.WorkerState.READY)

      events.clear()
      resp = worker.configure(algo_cfg, loss_fn=_ValidPlugin())
      self.assertTrue(resp.metadata["configured"])
      self.assertEqual(events, ["validate", "call"])
      mock_bcast.assert_called_once()

  def test_set_target_state_returns_configured(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    worker = TorchTitanTrainerWorker(engine=engine)
    worker.start()

    resp = worker.set_target_state(
        {"w": datatypes.WeightSyncParamSpec(shape=(4, 4), dtype="bfloat16")}
    )
    self.assertTrue(resp.metadata["target_state_configured"])

  def test_set_target_metadata_returns_configured(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    worker = TorchTitanTrainerWorker(engine=engine)
    worker.start()

    resp = worker.set_target_metadata(
        datatypes.WeightSyncTargetMetadata(
            state={
                "w": datatypes.WeightSyncParamSpec(
                    shape=(4, 4), dtype="bfloat16"
                )
            }
        )
    )
    self.assertTrue(resp.metadata["target_metadata_configured"])

    with self.assertRaisesRegex(
        TypeError, "Expected metadata to be a WeightSyncTargetMetadata"
    ):
      worker.set_target_metadata({"w": None})  # pyrefly: ignore[bad-argument-type]

    with self.assertRaisesRegex(
        NotImplementedError, "does not support HF-manifest weight conversion"
    ):
      worker.set_target_metadata(
          datatypes.WeightSyncTargetMetadata(
              state=None,
              hf_manifest='{"rules": []}',
              param_dtypes=(),
          )
      )

  def test_orchestrator_configure_worker_drives_torchtitan_worker(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    worker = TorchTitanTrainerWorker(engine=engine, worker_id="trainer_0")
    handle = remote_execution.InProcessActorHandle(
        remote_execution.InProcessRemoteExecutionServer(worker)
    )
    init_resp = handle.submit("initialize")
    info = worker.info()
    for forbidden_key in (
        "accepts_callable_loss",
        "requires_target_state",
        "needs_aot_compile",
    ):
      self.assertNotIn(forbidden_key, init_resp.metadata)
      self.assertNotIn(forbidden_key, info.resources)

    registry = worker_registry.WorkerRegistry()
    registry.register_handle(
        info.worker_id,
        sorted(info.roles),
        handle,
        instance_id=info.instance_id,
        resources=dict(info.resources),
    )
    worker_registry_testing.set_status(
        registry, info.worker_id, worker_registry.AdmissionStatus.ACTIVE
    )

    rl_engine = distributed_rl_engine.DistributedRLEngine(registry=registry)
    assembler = batch_assembly.PaddedBatchAssembler(
        batch_size=2,
        max_prompt_length=8,
        max_response_length=8,
        pad_id=0,
        num_generations=1,
        mini_batch_size=2,
    )
    grpo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
    )
    rl_engine.configure_worker(
        role=datatypes.Role.ACTOR,
        algo_config=grpo_cfg,
        assembler=assembler,
        pad_id=0,
        eos_id=2,
    )
    self.assertIs(engine.algo_config, grpo_cfg)

    seen_agreement: list[bool] = []

    def _custom_loss(
        inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
        algo_cfg: algorithm_config.AlgorithmConfig,
    ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
      del algo_cfg
      seen_agreement.append(inputs.sampler_agreement_applied)
      mask = inputs.completion_mask.to(torch.float32)
      loss_sum = -torch.sum(inputs.per_token_logps * mask)
      denom = torch.sum(mask).clamp(min=1.0)
      return algorithm_config.PolicyLossOutput(
          loss_sum=loss_sum,
          denominator=denom,
          metrics={"orch_custom_metric": torch.sum(mask).detach()},
      )

    custom_cfg = algorithm_config.AlgorithmConfig(
        beta=0.0, use_rollout_logps=False
    )
    rl_engine.configure_worker(
        role=datatypes.Role.ACTOR,
        algo_config=custom_cfg,
        loss_fn=_custom_loss,
        assembler=assembler,
        pad_id=0,
        eos_id=2,
    )
    self.assertIs(engine.algo_config, custom_cfg)
    base_payload = _make_payload(1)
    agreed_payload = dataclasses.replace(
        base_payload, sampler_agreement_applied=True
    )
    handle.submit("fwd_bwd", datatypes.TrainRequest(payload=agreed_payload))
    step, metrics = handle.submit("update")
    self.assertEqual(step, 1)
    self.assertIn("orch_custom_metric", metrics)
    self.assertEqual(seen_agreement, [False, True])

  def test_bring_up_workers_configures_and_deduplicates(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    worker = TorchTitanTrainerWorker(engine=engine, worker_id="trainer_0")
    handle = remote_execution.InProcessActorHandle(
        remote_execution.InProcessRemoteExecutionServer(worker)
    )
    info = worker.info()
    registry = worker_registry.WorkerRegistry()
    registry.register_handle(
        info.worker_id,
        sorted(info.roles),
        handle,
        instance_id=info.instance_id,
        resources=dict(info.resources),
    )
    orch = orchestrator.ClusterOrchestrator(
        registry=registry, weight_sync_mode="none"
    )
    self.addCleanup(orch.shutdown)

    grpo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
    )
    orch.bring_up_workers(
        dummy_data=None,
        trainer_setup=rl_engine_interface.TrainerSetup(
            algo_config=grpo_cfg,
            pad_id=0,
            eos_id=2,
            compile_dummy=_make_payload(1),
        ),
    )

    self.assertIs(engine.algo_config, grpo_cfg)
    self.assertEqual(
        worker.state, datatypes.WorkerState.READY
    )
    self.assertEqual(
        registry.status("trainer_0"), worker_registry.AdmissionStatus.ACTIVE
    )
    self.assertNotIn("configured", registry.info("trainer_0").resources)

    assembler = batch_assembly.PaddedBatchAssembler(
        batch_size=2,
        max_prompt_length=8,
        max_response_length=8,
        pad_id=0,
        num_generations=1,
        mini_batch_size=2,
    )
    assert orch.engine is not None
    with mock.patch.object(
        engine, "configure", wraps=engine.configure
    ) as spy_configure:
      orch.engine.configure_worker(
          role=datatypes.Role.ACTOR,
          algo_config=grpo_cfg,
          assembler=assembler,
          pad_id=0,
          eos_id=2,
      )
      spy_configure.assert_not_called()

  def test_checkpoint_save_and_restore_reject_multihost_local_world_size(self):
    ckpt_dir = self.create_tempdir("multihost_ckpt").full_path
    mock_engine = mock.MagicMock()
    mock_engine.policy_version = 0
    mock_engine.train_step = 1
    mock_engine.config = TorchTitanEngineConfig(
        checkpoint_dir=ckpt_dir,
        save_interval_steps=1,
    )
    mock_pg = mock.MagicMock()
    worker = TorchTitanTrainerWorker(engine=mock_engine, control_pg=mock_pg)
    worker.start()

    with (
        mock.patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "1"}, clear=False),
        mock.patch.object(dist, "get_world_size", return_value=2),
        mock.patch.object(dist, "broadcast_object_list") as mock_bcast,
    ):
      with self.assertRaisesRegex(RuntimeError, "single-host"):
        worker.save_checkpoint(step=1, force=True)
      with self.assertRaisesRegex(RuntimeError, "single-host"):
        worker.restore_checkpoint(step=1)
      mock_bcast.assert_not_called()
      mock_engine.save_dcp_checkpoint.assert_not_called()
      mock_engine.load_dcp_checkpoint.assert_not_called()

  def test_failed_tombstone_row_parity_engine_and_per_token_logps(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine_with_tomb = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    engine_clean = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
        beta=0.1,
        kl_loss_mode="kl",
        use_rollout_logps=True,
        sampler_is="token",
        sampler_is_threshold=2.0,
    )
    engine_with_tomb.configure(algo_cfg, loss_fn="grpo", pad_id=0)
    engine_clean.configure(algo_cfg, loss_fn="grpo", pad_id=0)

    payload_with_tomb = datatypes.RLTrainerPayload(
        prompt_ids=np.array(
            [[0, 10, 11, 12], [0, 0, 0, 0], [13, 14, 15, 16]], dtype=np.int32
        ),
        prompt_mask=np.array(
            [[0, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int32
        ),
        completion_ids=np.array(
            [[20, 21, 2], [0, 0, 0], [22, 2, 0]], dtype=np.int32
        ),
        completion_mask=np.array(
            [[1, 1, 1], [0, 0, 0], [1, 1, 0]], dtype=np.int32
        ),
        advantages=np.array([1.25, 0.0, -0.75], dtype=np.float32),
        old_per_token_logps=np.array(
            [
                [-4.2, -4.8, -3.7],
                [-float("inf"), float("nan"), 0.0],
                [-4.0, -4.5, -9.0],
            ],
            dtype=np.float32,
        ),
        ref_per_token_logps=np.full((3, 3), -4.4, dtype=np.float32),
    )
    keep_idx = np.array([0, 2])
    assert payload_with_tomb.old_per_token_logps is not None
    assert payload_with_tomb.ref_per_token_logps is not None
    payload_clean = datatypes.RLTrainerPayload(
        prompt_ids=payload_with_tomb.prompt_ids[keep_idx],
        prompt_mask=payload_with_tomb.prompt_mask[keep_idx],
        completion_ids=payload_with_tomb.completion_ids[keep_idx],
        completion_mask=payload_with_tomb.completion_mask[keep_idx],
        advantages=payload_with_tomb.advantages[keep_idx],
        old_per_token_logps=payload_with_tomb.old_per_token_logps[keep_idx],
        ref_per_token_logps=payload_with_tomb.ref_per_token_logps[keep_idx],
    )

    logps_tomb = engine_with_tomb.per_token_logps(
        payload_with_tomb.prompt_ids,
        payload_with_tomb.completion_ids,
        pad_id=0,
        temperature=1.0,
        prompt_mask=payload_with_tomb.prompt_mask > 0,
    )
    logps_clean = engine_clean.per_token_logps(
        payload_clean.prompt_ids,
        payload_clean.completion_ids,
        pad_id=0,
        temperature=1.0,
        prompt_mask=payload_clean.prompt_mask > 0,
    )
    np.testing.assert_allclose(logps_tomb[keep_idx], logps_clean, atol=1e-5)

    engine_with_tomb.fwd_bwd(payload_with_tomb)
    engine_clean.fwd_bwd(payload_clean)
    for (n_t, p_t), (n_c, p_c) in zip(
        engine_with_tomb.model.named_parameters(),
        engine_clean.model.named_parameters(),
    ):
      self.assertEqual(n_t, n_c)
      if p_t.grad is not None or p_c.grad is not None:
        assert p_t.grad is not None and p_c.grad is not None
        torch.testing.assert_close(p_t.grad, p_c.grad, atol=1e-5, rtol=1e-5)

    _, metrics_tomb = engine_with_tomb.update()
    _, metrics_clean = engine_clean.update()
    self.assertEqual(set(metrics_tomb.keys()), set(metrics_clean.keys()))
    for k in metrics_clean:
      self.assertAlmostEqual(
          metrics_tomb[k], metrics_clean[k], places=5, msg=f"metric={k}"
      )

  def test_worker_prebroadcast_tombstone_passes_and_active_empty_prompt_rejects(
      self,
  ):
    mock_engine = mock.MagicMock(spec=TorchTitanEngine)
    mock_engine.policy_version = 1
    mock_engine.algo_config = algorithm_config.GRPOConfig(
        loss_algo="grpo", loss_agg_mode="token-mean"
    )
    mock_pg = mock.MagicMock(spec=dist.ProcessGroup)
    mock_dp_pg = mock.MagicMock(spec=dist.ProcessGroup)
    worker = TorchTitanTrainerWorker(
        engine=mock_engine, control_pg=mock_pg, dp_pg=mock_dp_pg
    )
    worker.start()

    # Pure tombstone row: empty prompt + all-zero completion_mask/completion.
    tomb_payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array([[10, 11], [0, 0]], dtype=np.int32),
        prompt_mask=np.array([[1, 1], [0, 0]], dtype=np.int32),
        completion_ids=np.array([[20, 2], [0, 0]], dtype=np.int32),
        completion_mask=np.array([[1, 1], [0, 0]], dtype=np.int32),
        advantages=np.array([1.0, 0.0], dtype=np.float32),
    )
    tomb_logps_req = datatypes.LogprobsRequest(
        request_id="lp_tomb",
        prompt_tokens=np.array([[10, 11], [0, 0], [12, 13]], dtype=np.int32),
        completion_tokens=np.array(
            [[20, 2], [0, 0], [21, 2]], dtype=np.int32
        ),
        temperature=1.0,
        pad_id=7,
        eos_id=2,
        token_mask=np.array(
            [
                [True, True, True, False],
                [False, False, False, False],
                [True, True, True, True],
            ],
            dtype=np.bool_,
        ),
    )
    # Illegal row: empty prompt + non-zero completion.
    bad_payload = dataclasses.replace(
        tomb_payload,
        completion_mask=np.array([[1, 1], [1, 0]], dtype=np.int32),
    )
    bad_logps_req = dataclasses.replace(
        tomb_logps_req,
        prompt_tokens=tomb_logps_req.prompt_tokens[:2],
        completion_tokens=np.array([[20, 2], [21, 0]], dtype=np.int32),
        pad_id=0,
        token_mask=None,
    )

    def _gather(local_logps, gathered, **kwargs):
      del kwargs
      gathered[:] = [local_logps, local_logps]

    with (
        mock.patch.object(
            dist, "get_world_size", autospec=True, return_value=2
        ),
        mock.patch.object(
            dist, "broadcast_object_list", autospec=True
        ) as mock_bcast,
        mock.patch.object(
            dist, "gather_object", autospec=True, side_effect=_gather
        ),
    ):
      with self.assertRaisesRegex(ValueError, "prompt_len <= 0"):
        worker.fwd_bwd(datatypes.TrainRequest(payload=bad_payload))
      with self.assertRaisesRegex(ValueError, "prompt_len <= 0"):
        worker.per_token_logps(bad_logps_req)
      mock_bcast.assert_not_called()
      self.assertFalse(worker._spmd_broken)
      self.assertEqual(worker.state, datatypes.WorkerState.READY)

      # Tombstone row succeeds and odd batch (3 rows over 2 ranks) pads
      # `completion_mask` consistently across ranks.
      worker.fwd_bwd(datatypes.TrainRequest(payload=tomb_payload))
      self.assertEqual(mock_bcast.call_count, 1)
      mock_engine.per_token_logps.return_value = np.zeros(
          (2, 2), dtype=np.float32
      )
      resp = worker.per_token_logps(tomb_logps_req)
      self.assertEqual(resp.per_token_logps.shape, (3, 2))
      self.assertEqual(mock_bcast.call_count, 2)
      bcast_cmd = mock_bcast.call_args_list[1].args[0][0]
      self.assertEqual(bcast_cmd[0], "per_token_logps")
      self.assertLen(bcast_cmd, 7)
      np.testing.assert_array_equal(
          bcast_cmd[4][0], [[True, False], [False, False]]
      )
      np.testing.assert_array_equal(
          bcast_cmd[4][1], [[True, True], [True, False]]
      )
      np.testing.assert_array_equal(
          mock_engine.per_token_logps.call_args.kwargs["completion_mask"],
          bcast_cmd[4][0],
      )

      # Even-batch (2 rows over 2 ranks) tombstone with `token_mask=None`
      # exercises the `completion != pad_id` fallback and unpadded `padded_cm`.
      tomb_logps_no_mask_req = dataclasses.replace(
          bad_logps_req,
          completion_tokens=np.array([[20, 2], [0, 0]], dtype=np.int32),
      )
      mock_engine.per_token_logps.return_value = np.zeros(
          (1, 2), dtype=np.float32
      )
      resp_no_mask = worker.per_token_logps(tomb_logps_no_mask_req)
      self.assertEqual(resp_no_mask.per_token_logps.shape, (2, 2))
      self.assertEqual(mock_bcast.call_count, 3)
      bcast_cmd_no_mask = mock_bcast.call_args_list[2].args[0][0]
      self.assertEqual(bcast_cmd_no_mask[0], "per_token_logps")
      self.assertLen(bcast_cmd_no_mask, 7)
      np.testing.assert_array_equal(bcast_cmd_no_mask[4][0], [[True, True]])
      np.testing.assert_array_equal(bcast_cmd_no_mask[4][1], [[False, False]])
      np.testing.assert_array_equal(
          mock_engine.per_token_logps.call_args.kwargs["completion_mask"],
          bcast_cmd_no_mask[4][0],
      )

  def test_zero_width_tombstone_bucketing_and_engine_validation(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        seq_bucket_size=16,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )

    def _custom_loss_with_entropy(
        inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
        algo_cfg: algorithm_config.AlgorithmConfig,
    ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
      del algo_cfg
      mask = inputs.completion_mask.to(torch.float32)
      return algorithm_config.PolicyLossOutput(
          loss_sum=-torch.sum(inputs.per_token_logps * mask),
          denominator=torch.sum(mask).clamp(min=1.0),
          metrics={"entropy": torch.sum(mask * 3.0).detach()},
      )

    with self.assertRaisesRegex(ValueError, "seq_logprob_error_threshold"):
      engine.configure(
          algorithm_config.AlgorithmConfig(seq_logprob_error_threshold=2.0),
          loss_fn=_custom_loss_with_entropy,
      )
    for bad_thresh in (float("nan"), float("inf")):
      bad_algo = algorithm_config.AlgorithmConfig(sampler_is="token")
      bad_algo.sampler_is_threshold = bad_thresh
      with self.assertRaisesRegex(ValueError, "sampler_is_threshold"):
        engine.configure(bad_algo, loss_fn=_custom_loss_with_entropy)

    engine.configure(
        algorithm_config.AlgorithmConfig(),
        loss_fn=_custom_loss_with_entropy,
        pad_id=0,
    )
    tomb_zero_prompt = datatypes.RLTrainerPayload(
        prompt_ids=np.zeros((2, 0), dtype=np.int32),
        prompt_mask=np.zeros((2, 0), dtype=np.int32),
        completion_ids=np.zeros((2, 4), dtype=np.int32),
        completion_mask=np.zeros((2, 4), dtype=np.int32),
        advantages=np.zeros((2,), dtype=np.float32),
    )
    with self.assertRaisesRegex(ValueError, "old_per_token_logps shape"):
      engine.compile(
          dataclasses.replace(
              tomb_zero_prompt,
              old_per_token_logps=np.zeros((2, 1), dtype=np.float32),
          )
      )
    with self.assertRaisesRegex(ValueError, "ref_per_token_logps shape"):
      engine.fwd_bwd(
          dataclasses.replace(
              tomb_zero_prompt,
              ref_per_token_logps=np.zeros((2, 1), dtype=np.float32),
          )
      )

    logps = engine.per_token_logps(
        tomb_zero_prompt.prompt_ids,
        tomb_zero_prompt.completion_ids,
        pad_id=0,
        temperature=1.0,
        prompt_mask=tomb_zero_prompt.prompt_mask > 0,
    )
    self.assertEqual(logps.shape, (2, 4))
    engine.fwd_bwd(tomb_zero_prompt)
    _, metrics = engine.update()
    self.assertTrue(all(math.isfinite(v) for v in metrics.values()))
    self.assertEqual(metrics["entropy"], 0.0)

    # Active non-zero completion verifies custom "entropy" overrides default.
    active_payload = _make_payload(1)
    engine.fwd_bwd(active_payload)
    _, active_metrics = engine.update()
    # _make_payload has 6 valid tokens; custom entropy = sum(mask * 3) / 6.
    self.assertAlmostEqual(active_metrics["entropy"], 3.0, places=5)

  def test_sequence_bucketing_parity_with_sampler_is_weights_and_entropy(self):
    cfg_unbucketed = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        seq_bucket_size=0,
    )
    cfg_bucketed = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        seq_bucket_size=16,
    )
    engine_u = TorchTitanEngine(
        config=cfg_unbucketed, dp_mesh=None, device=torch.device("cpu")
    )
    engine_b = TorchTitanEngine(
        config=cfg_bucketed, dp_mesh=None, device=torch.device("cpu")
    )
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
        beta=0.1,
        kl_loss_mode="kl",
        use_rollout_logps=True,
        sampler_is="token",
        sampler_is_threshold=2.0,
    )
    engine_u.configure(algo_cfg, loss_fn="grpo", pad_id=0)
    engine_b.configure(algo_cfg, loss_fn="grpo", pad_id=0)

    payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array(
            [[10, 11, 12, 13, 14], [0, 0, 15, 16, 17]], dtype=np.int32
        ),
        prompt_mask=np.array(
            [[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]], dtype=np.int32
        ),
        completion_ids=np.array(
            [[20, 21, 22, 23, 24, 25, 2], [26, 27, 28, 2, 0, 0, 0]],
            dtype=np.int32,
        ),
        completion_mask=np.array(
            [[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0]], dtype=np.int32
        ),
        advantages=np.array([1.5, -0.5], dtype=np.float32),
        old_per_token_logps=np.full((2, 7), -4.2, dtype=np.float32),
        ref_per_token_logps=np.full((2, 7), -4.5, dtype=np.float32),
        sampler_is_weights=np.array(
            [
                [1.5, 2.0, 0.4, 1.0, 1.2, 0.8, 1.1],
                [2.0, 0.6, 1.3, 0.9, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        sampler_agreement_applied=True,
    )

    engine_u.fwd_bwd(payload)
    engine_b.fwd_bwd(payload)
    _, metrics_u = engine_u.update()
    _, metrics_b = engine_b.update()
    for k in (
        "loss",
        "grad_norm",
        "entropy",
        "rollout_corr/is_weight_mean",
        "rollout_corr/is_weight_min",
    ):
      self.assertAlmostEqual(
          metrics_u[k], metrics_b[k], places=4, msg=f"metric={k}"
      )
    self.assertAlmostEqual(
        metrics_u["rollout_corr/is_weight_mean"], 12.8 / 11.0, places=5
    )
    self.assertAlmostEqual(
        metrics_u["rollout_corr/is_weight_min"], 0.4, places=5
    )

  def test_multiprocess_fused_sampler_is_with_tombstone_microbatch_parity(self):
    world_size = 2
    master_port = portpicker.pick_unused_port()
    with mp.Manager() as manager:  # pyrefly: ignore[missing-attribute]
      managed_result = manager.dict()
      mp.spawn(
          _run_fused_is_tombstone_worker_process,
          args=(world_size, master_port, self.temp_dir, managed_result),
          nprocs=world_size,
          join=True,
      )
      shared_result = dict(managed_result)

    self.assertEqual(shared_result["step"], 1)
    self.assertEqual(shared_result["ref_step"], 1)
    metrics = shared_result["metrics"]
    ref_metrics = shared_result["ref_metrics"]

    expected_keys = (
        "loss",
        "grad_norm",
        "entropy",
        "pg_clipfrac",
        "ppo_kl",
        "kl",
        "rollout_corr/logp_diff_mean",
        "rollout_corr/logp_diff_max",
        "rollout_corr/mult_prob_error_mean",
        "rollout_corr/mult_prob_error_max",
        "rollout_corr/prob_diff_mean",
        "rollout_corr/prob_diff_max",
        "rollout_corr/probs_pearson_corr",
        "rollout_corr/seq_kl_mean",
        "rollout_corr/seq_geo_ratio_mean",
        "rollout_corr/seq_geo_ratio_max",
        "rollout_corr/is_weight_mean",
        "rollout_corr/is_weight_max",
        "rollout_corr/is_weight_min",
        "rollout_corr/is_clipped_frac",
    )
    for k in expected_keys:
      self.assertIn(k, metrics)
      self.assertAlmostEqual(
          metrics[k], ref_metrics[k], places=4, msg=f"metric={k}"
      )
    # 2-rank (batch=2) vs 1-rank (batch=4) float32 GEMM rounding (~1 ULP at
    # logp ~= -7.6) bounds Pearson parity to ~1e-6; match grpo_loss_test's bar.
    self.assertAlmostEqual(
        metrics["rollout_corr/probs_pearson_corr"],
        ref_metrics["rollout_corr/probs_pearson_corr"],
        places=5,
    )
    self.assertFalse(any(k.startswith("_denom/") for k in metrics))

    self.assertEqual(shared_result["step2"], 2)
    self.assertEqual(shared_result["ref_step2"], 2)
    metrics2 = shared_result["metrics2"]
    ref_metrics2 = shared_result["ref_metrics2"]
    self.assertEqual(metrics2["rollout_corr/is_weight_min"], 0.0)
    self.assertEqual(ref_metrics2["rollout_corr/is_weight_min"], 0.0)
    self.assertTrue(all(math.isfinite(v) for v in metrics2.values()))
    logps_worker = shared_result["logps_worker"]
    self.assertEqual(logps_worker.shape, (4, 3))
    self.assertTrue(np.all(np.isfinite(logps_worker)))
    np.testing.assert_allclose(
        logps_worker[[0, 2]], shared_result["logps_ref"], atol=1e-5
    )

  def test_custom_policy_loss_scalar_metrics_and_non_scalar_rejection(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    algo_cfg = algorithm_config.AlgorithmConfig(
        beta=0.0, use_rollout_logps=False
    )

    def _non_scalar_metric_loss(
        inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
        algo_cfg_arg: algorithm_config.AlgorithmConfig,
    ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
      del algo_cfg_arg
      return algorithm_config.PolicyLossOutput(
          loss_sum=-torch.sum(inputs.per_token_logps),
          denominator=torch.tensor(1.0),
          metrics={
              "rollout_corr/probs_pearson_corr": torch.zeros(
                  (6,), dtype=torch.float32
              ),
          },
      )

    with self.assertRaisesRegex(ValueError, "0D scalar"):
      engine.configure(algo_cfg, loss_fn=_non_scalar_metric_loss)

    for bad_field in ("loss_sum", "denominator", "token_denom"):
      with self.subTest(bad_field=bad_field):

        def _non_scalar_field_loss(
            inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
            algo_cfg_arg: algorithm_config.AlgorithmConfig,
            field_name: str = bad_field,
        ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
          del algo_cfg_arg
          base_loss = -torch.sum(inputs.per_token_logps)
          loss_sum = (
              base_loss.unsqueeze(0) if field_name == "loss_sum" else base_loss
          )
          denom = (
              torch.ones((1,))
              if field_name == "denominator"
              else torch.tensor(1.0)
          )
          tok_d = torch.ones((1,)) if field_name == "token_denom" else None
          return algorithm_config.PolicyLossOutput(
              loss_sum=loss_sum, denominator=denom, token_denom=tok_d
          )

        with self.assertRaisesRegex(ValueError, "0D scalar"):
          engine.configure(algo_cfg, loss_fn=_non_scalar_field_loss)

    def _custom_scalar_metrics_loss(
        inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
        algo_cfg_arg: algorithm_config.AlgorithmConfig,
    ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
      del algo_cfg_arg
      mask = inputs.completion_mask.to(torch.float32)
      token_denom = torch.sum(mask)
      return algorithm_config.PolicyLossOutput(
          loss_sum=-torch.sum(inputs.per_token_logps * mask),
          denominator=token_denom.clamp(min=1.0),
          metrics={
              "rollout_corr/logp_diff_mean": (token_denom * 0.5).detach(),
              "rollout_corr/probs_pearson_corr": (
                  (token_denom * 0.25).detach()
              ),
              "rollout_corr/is_weight_max": (token_denom * 2.0).detach(),
          },
          token_denom=token_denom,
      )

    engine.configure(algo_cfg, loss_fn=_custom_scalar_metrics_loss, pad_id=0)
    engine.fwd_bwd(_make_payload(1))
    _, metrics = engine.update()
    self.assertAlmostEqual(metrics["rollout_corr/logp_diff_mean"], 0.5)
    self.assertAlmostEqual(metrics["rollout_corr/probs_pearson_corr"], 0.25)
    self.assertAlmostEqual(metrics["rollout_corr/is_weight_max"], 2.0)

  def test_worker_per_token_logps_tombstone_with_nonzero_pad_id(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        seq_bucket_size=16,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    self.assertEqual(engine._bucket_lengths(0, 3), (13, 32))
    worker = TorchTitanTrainerWorker(
        engine=engine, control_pg=None, dp_pg=None
    )
    worker.start()

    prompt_tokens = np.array([[10, 11, 12], [0, 0, 0]], dtype=np.int32)
    completion_tokens = np.array([[20, 21, 7], [0, 0, 0]], dtype=np.int32)
    token_mask = np.array(
        [[True, True, True, True, True, False], [False] * 6],
        dtype=np.bool_,
    )
    batched_req = datatypes.LogprobsRequest(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        token_mask=token_mask,
        temperature=1.0,
        pad_id=7,
        eos_id=2,
    )
    resp = worker.per_token_logps(batched_req)
    self.assertEqual(resp.per_token_logps.shape, (2, 3))
    self.assertTrue(np.all(np.isfinite(resp.per_token_logps)))

    # Empty prompt with active completion token in `token_mask` must fail even
    # when row 1 `completion_tokens` all equal `pad_id` (7).
    bad_token_mask = token_mask.copy()
    bad_token_mask[1, 3] = True
    bad_completion_tokens = completion_tokens.copy()
    bad_completion_tokens[1] = 7
    with self.assertRaisesRegex(ValueError, "prompt_len <= 0"):
      worker.per_token_logps(
          dataclasses.replace(
              batched_req,
              completion_tokens=bad_completion_tokens,
              token_mask=bad_token_mask,
          )
      )

    # Follower rank receives `slices_cm[rank]` through `run_follower_loop`.
    follower_cmds = iter([
        [
            "per_token_logps",
            [prompt_tokens[:1], prompt_tokens[1:]],
            [token_mask[:1, :3], token_mask[1:, :3]],
            [completion_tokens[:1], completion_tokens[1:]],
            [token_mask[:1, 3:], token_mask[1:, 3:]],
            7,
            1.0,
        ],
        ["stop"],
    ])
    gathered_rank1: list[np.ndarray] = []

    def _follower_bcast(msg, **_kwargs):
      msg[0] = next(follower_cmds)

    def _follower_gather(local_logps, *_args, **_kwargs):
      gathered_rank1.append(local_logps)

    with (
        mock.patch.object(
            dist,
            "broadcast_object_list",
            autospec=True,
            side_effect=_follower_bcast,
        ),
        mock.patch.object(
            dist,
            "gather_object",
            autospec=True,
            side_effect=_follower_gather,
        ),
    ):
      mock_pg = mock.MagicMock(spec=dist.ProcessGroup)
      run_follower_loop(engine, mock_pg, mock_pg, 1)
    self.assertLen(gathered_rank1, 1)
    self.assertEqual(gathered_rank1[0].shape, (1, 3))
    self.assertTrue(np.all(np.isfinite(gathered_rank1[0])))
    np.testing.assert_allclose(
        gathered_rank1[0], resp.per_token_logps[1:], atol=1e-5
    )

    single_req = datatypes.LogprobsRequest(
        prompt_tokens=prompt_tokens[:1],
        completion_tokens=completion_tokens[:1],
        token_mask=token_mask[:1],
        temperature=1.0,
        pad_id=7,
        eos_id=2,
    )
    single_resp = worker.per_token_logps(single_req)
    np.testing.assert_allclose(
        resp.per_token_logps[:1], single_resp.per_token_logps, atol=1e-5
    )

    with self.assertRaisesRegex(ValueError, "completion_mask shape"):
      engine.per_token_logps(
          prompt_tokens=prompt_tokens,
          completion_tokens=completion_tokens,
          pad_id=7,
          temperature=1.0,
          prompt_mask=token_mask[:, :3],
          completion_mask=np.ones((2, 1), dtype=np.bool_),
      )

  def test_custom_policy_loss_drgrpo_and_token_mean_entropy(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )

    # Amplify output logits so unequal-length completion tokens have distinct
    # entropies (setUp initializes RMSNorm and lm_head weights with std=0.02).
    with torch.no_grad():
      for name, param in engine.model.named_parameters():
        if name.endswith("norm.weight"):
          param.fill_(1.0)
        elif name.endswith("lm_head.weight"):
          param.mul_(10.0)

    def _custom_loss(
        inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
        algo_cfg: algorithm_config.AlgorithmConfig,
    ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
      del algo_cfg
      mask = inputs.completion_mask.to(torch.float32)
      return algorithm_config.PolicyLossOutput(
          loss_sum=-torch.sum(inputs.per_token_logps * mask),
          denominator=torch.sum(mask).clamp(min=1.0),
      )

    # Unequal-length completions distinguish token-mean from
    # sequence-mean-token-mean entropy.
    unequal_payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array([[10, 11, 12], [13, 14, 15]], dtype=np.int32),
        prompt_mask=np.ones((2, 3), dtype=np.int32),
        completion_ids=np.array(
            [[20, 21, 22, 23], [24, 0, 0, 0]], dtype=np.int32
        ),
        completion_mask=np.array(
            [[1, 1, 1, 1], [1, 0, 0, 0]], dtype=np.int32
        ),
        advantages=np.array([1.0, -1.0], dtype=np.float32),
    )

    def _expected_entropies() -> tuple[float, float]:
      with torch.no_grad():
        _, token_ent = engine._compute_completion_logps(
            prompt_ids=unequal_payload.prompt_ids,
            prompt_mask=unequal_payload.prompt_mask,
            completion_ids=unequal_payload.completion_ids,
            pad_id=0,
            temperature=1.0,
            total_length=None,
            completion_mask=unequal_payload.completion_mask,
            compute_entropy=True,
        )
      assert token_ent is not None
      mask_t = torch.tensor(
          unequal_payload.completion_mask, dtype=torch.float32
      )
      expected_tok = float(
          (torch.sum(token_ent * mask_t) / torch.sum(mask_t)).item()
      )
      seq_means = torch.sum(token_ent * mask_t, dim=-1) / torch.sum(
          mask_t, dim=-1
      )
      expected_seq = float(torch.mean(seq_means).item())
      return expected_tok, expected_seq

    expected_tok_mean, expected_seq_mean = _expected_entropies()
    self.assertGreater(abs(expected_tok_mean - expected_seq_mean), 1e-4)

    dr_cfg = algorithm_config.DrGRPOConfig()
    engine.configure(dr_cfg, loss_fn=_custom_loss, pad_id=0)
    engine.fwd_bwd(unequal_payload)
    _, dr_metrics = engine.update()
    self.assertAlmostEqual(dr_metrics["entropy"], expected_seq_mean, places=5)

    expected_tok_mean_2, expected_seq_mean_2 = _expected_entropies()
    self.assertGreater(abs(expected_tok_mean_2 - expected_seq_mean_2), 1e-4)

    tok_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo", loss_agg_mode="token-mean"
    )
    engine.configure(tok_cfg, loss_fn="grpo", pad_id=0)
    engine.fwd_bwd(unequal_payload)
    _, tok_metrics = engine.update()
    self.assertAlmostEqual(
        tok_metrics["entropy"], expected_tok_mean_2, places=5
    )

  def test_multiprocess_step_metric_accumulator_reduce_parity(self):
    world_size = 2
    master_port = portpicker.pick_unused_port()
    with mp.Manager() as manager:  # pyrefly: ignore[missing-attribute]
      managed_result = manager.dict()
      mp.spawn(
          _run_step_metric_accumulator_reduce_process,
          args=(world_size, master_port, managed_result),
          nprocs=world_size,
          join=True,
      )
      res0 = dict(managed_result["rank_0"])
      res1 = dict(managed_result["rank_1"])

    for res in (res0, res1):
      self.assertAlmostEqual(res["loss_sum"], 10.0)
      self.assertAlmostEqual(res["denom"], 5.0)
      m = res["metrics"]
      self.assertAlmostEqual(m["pg_clipfrac"], 4.0 / 8.0)
      self.assertAlmostEqual(m["rollout_corr/logp_diff_mean"], 10.0 / 10.0)
      self.assertAlmostEqual(m["rollout_corr/seq_kl_mean"], 2.0 / 5.0)
      self.assertAlmostEqual(m["rollout_corr/is_weight_max"], 2.5)
      self.assertAlmostEqual(m["rollout_corr/is_weight_min"], 0.45)
      self.assertEqual(m["empty_min"], 0.0)
      self.assertAlmostEqual(m["entropy"], 10.0 / 5.0)
      expected_pearson = grpo_loss._finalize_pearson_from_block(
          grpo_loss._merge_pearson_blocks(
              np.array(
                  [
                      (3.0, 0.999001, 0.999002, 1.2e-11, 2.0e-11, 1.8e-11),
                      (5.0, 0.999004, 0.999005, -0.5e-11, 3.0e-11, 2.5e-11),
                  ],
                  dtype=np.float64,
              )
          )
      )
      self.assertAlmostEqual(
          m["rollout_corr/probs_pearson_corr"], expected_pearson, places=10
      )

  def test_should_use_fused_ce_and_compute_completion_logps_parity(self):
    cfg_fused = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        use_fused_ce=True,
    )
    cfg_no_fused = dataclasses.replace(cfg_fused, use_fused_ce=False)
    engine_full = TorchTitanEngine(
        config=cfg_no_fused, dp_mesh=None, device=torch.device("cpu")
    )
    engine_fused = TorchTitanEngine(
        config=cfg_fused, dp_mesh=None, device=torch.device("cpu")
    )

    # 1. Verify _should_use_fused_ce gating across CPU, flag, and sharding.
    self.assertFalse(engine_full._should_use_fused_ce())
    self.assertFalse(engine_fused._should_use_fused_ce())

    tpu_dev = cast(torch.device, mock.Mock(spec=torch.device, type="tpu"))
    orig_device = engine_fused.device
    orig_sharded = engine_fused._is_sharded
    orig_lm_head = cast(Decoder, engine_fused.model).lm_head
    try:
      engine_full.device = tpu_dev
      self.assertFalse(engine_full._should_use_fused_ce())

      engine_fused.device = tpu_dev
      engine_fused._is_sharded = False
      self.assertTrue(engine_fused._should_use_fused_ce())

      # Eager FSDP2 sharded Linear leaves lm_head.weight as sharded DTensor.
      engine_fused._is_sharded = True
      self.assertFalse(engine_fused._should_use_fused_ce())

      class _FakeSimpleFSDPLinear(TitanLinear):
        pass

      cast(Decoder, engine_fused.model).lm_head = _FakeSimpleFSDPLinear(
          TitanLinear.Config(in_features=4, out_features=8, bias=False)
      )
      self.assertTrue(engine_fused._should_use_fused_ce())

      engine_fused._is_sharded = False
      cast(Decoder, engine_fused.model).lm_head = TitanLinear.Config(
          in_features=4, out_features=8, bias=True
      ).build()
      self.assertFalse(engine_fused._should_use_fused_ce())

      # Non-TitanLinear heads (plain torch.nn.Linear) are rejected.
      cast(Decoder, engine_fused.model).lm_head = cast(
          Any, torch.nn.Linear(4, 8, bias=False)
      )
      self.assertFalse(engine_fused._should_use_fused_ce())

      class _CustomForwardLinear(TitanLinear):

        def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
          return super().forward(input_tensor) + 0.0

      cast(Decoder, engine_fused.model).lm_head = _CustomForwardLinear(
          TitanLinear.Config(in_features=4, out_features=8, bias=False)
      )
      self.assertFalse(engine_fused._should_use_fused_ce())

      # Stacked TorchTitan Linear (num_linears > 1) and custom-forward
      # subclasses (e.g. CastLinear) must stay off the 2D fused-CE path.
      cast(Decoder, engine_fused.model).lm_head = TitanLinear.Config(
          in_features=4, out_features=8, num_linears=2, bias=False
      ).build()
      self.assertFalse(engine_fused._should_use_fused_ce())

      cast(Decoder, engine_fused.model).lm_head = CastLinear.Config(
          in_features=4, out_features=8, bias=False
      ).build()
      self.assertFalse(engine_fused._should_use_fused_ce())
    finally:
      engine_full.device = orig_device
      engine_fused.device = orig_device
      engine_fused._is_sharded = orig_sharded
      cast(Decoder, engine_fused.model).lm_head = orig_lm_head

    # 2. Verify _skip_lm_head is restored even when model forward raises.
    assert isinstance(engine_fused.model, Decoder)
    with (
        mock.patch.object(
            engine_fused,
            "_should_use_fused_ce",
            autospec=True,
            return_value=True,
        ),
        mock.patch.object(
            engine_fused.model,
            "forward",
            autospec=True,
            side_effect=RuntimeError("forward boom"),
        ),
    ):
      with self.assertRaisesRegex(RuntimeError, "forward boom"):
        engine_fused._compute_completion_logps(
            prompt_ids=np.array([[10, 11]], dtype=np.int32),
            prompt_mask=np.array([[1, 1]], dtype=np.int32),
            completion_ids=np.array([[20, 2]], dtype=np.int32),
            pad_id=0,
            temperature=1.0,
            total_length=None,
        )
    self.assertFalse(engine_fused.model._skip_lm_head)

    # 3. Verify _compute_completion_logps and fwd_bwd parity with fused CE.
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
    )
    algo_cfg.temperature = 0.7
    engine_full.configure(algo_cfg, loss_fn="grpo", pad_id=0)
    engine_fused.configure(algo_cfg, loss_fn="grpo", pad_id=0)

    def _ref_ce_fn(
        x: torch.Tensor,
        labels: torch.Tensor,
        weights: torch.Tensor,
        *,
        reduction: str,
        implementation: str,
        b_block_size: int,
        h_block_size: int,
        v_block_size: int,
        output_multiplier: float,
    ) -> torch.Tensor:
      del reduction, implementation, b_block_size, h_block_size, v_block_size
      logits = torch.matmul(x, weights).to(torch.float32) * output_multiplier
      return torch.nn.functional.cross_entropy(
          logits, labels.to(torch.int64), reduction="none"
      )

    orig_fused_fn = engine_lib.compute_fused_linear_logps
    wrapped_fused_fn = functools.partial(orig_fused_fn, fused_ce_fn=_ref_ce_fn)
    payload = _make_payload(1)

    with (
        mock.patch.object(
            engine_fused,
            "_should_use_fused_ce",
            autospec=True,
            return_value=True,
        ),
        mock.patch.object(
            engine_lib,
            "compute_fused_linear_logps",
            autospec=True,
            side_effect=wrapped_fused_fn,
        ) as spy_fused,
    ):
      logps_full, ent_full = engine_full._compute_completion_logps(
          prompt_ids=payload.prompt_ids,
          prompt_mask=payload.prompt_mask,
          completion_ids=payload.completion_ids,
          pad_id=0,
          temperature=0.7,
          total_length=None,
          completion_mask=payload.completion_mask,
          compute_entropy=True,
      )
      logps_fused, ent_fused = engine_fused._compute_completion_logps(
          prompt_ids=payload.prompt_ids,
          prompt_mask=payload.prompt_mask,
          completion_ids=payload.completion_ids,
          pad_id=0,
          temperature=0.7,
          total_length=None,
          completion_mask=payload.completion_mask,
          compute_entropy=True,
      )
      self.assertIsNotNone(ent_full)
      self.assertIsNone(ent_fused)
      torch.testing.assert_close(logps_fused, logps_full, atol=1e-5, rtol=1e-5)
      self.assertEqual(spy_fused.call_count, 1)

      engine_full.fwd_bwd(payload)
      engine_fused.fwd_bwd(payload)
      self.assertEqual(spy_fused.call_count, 2)

    for (n_a, p_a), (n_b, p_b) in zip(
        engine_full.model.named_parameters(),
        engine_fused.model.named_parameters(),
    ):
      self.assertEqual(n_a, n_b)
      if p_a.grad is not None or p_b.grad is not None:
        assert p_a.grad is not None and p_b.grad is not None
        torch.testing.assert_close(p_b.grad, p_a.grad, atol=1e-4, rtol=1e-4)

    _, metrics_full = engine_full.update()
    _, metrics_fused = engine_fused.update()
    self.assertIn("entropy", metrics_full)
    self.assertNotIn("entropy", metrics_fused)
    self.assertAlmostEqual(
        metrics_fused["loss"], metrics_full["loss"], places=5
    )
    self.assertAlmostEqual(
        metrics_fused["grad_norm"], metrics_full["grad_norm"], places=5
    )

  def test_fused_ce_mixed_precision_bfloat16_cast_and_fp32_grads(self):
    cfg_fused = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="bfloat16",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        use_fused_ce=True,
    )
    cfg_no_fused = dataclasses.replace(cfg_fused, use_fused_ce=False)
    engine_full = TorchTitanEngine(
        config=cfg_no_fused, dp_mesh=None, device=torch.device("cpu")
    )
    engine_fused = TorchTitanEngine(
        config=cfg_fused, dp_mesh=None, device=torch.device("cpu")
    )
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
    )
    algo_cfg.temperature = 0.7
    engine_full.configure(algo_cfg, loss_fn="grpo", pad_id=0)
    engine_fused.configure(algo_cfg, loss_fn="grpo", pad_id=0)

    captured_dtypes: list[tuple[torch.dtype, torch.dtype]] = []

    def _ref_ce_fn(
        x: torch.Tensor,
        labels: torch.Tensor,
        weights: torch.Tensor,
        *,
        reduction: str,
        implementation: str,
        b_block_size: int,
        h_block_size: int,
        v_block_size: int,
        output_multiplier: float,
    ) -> torch.Tensor:
      del reduction, implementation, b_block_size, h_block_size, v_block_size
      captured_dtypes.append((x.dtype, weights.dtype))
      logits = torch.matmul(x, weights).to(torch.float32) * output_multiplier
      return torch.nn.functional.cross_entropy(
          logits, labels.to(torch.int64), reduction="none"
      )

    wrapped_fused_fn = functools.partial(
        engine_lib.compute_fused_linear_logps, fused_ce_fn=_ref_ce_fn
    )
    payload = _make_payload(1)

    with (
        mock.patch.object(
            engine_fused,
            "_should_use_fused_ce",
            autospec=True,
            return_value=True,
        ),
        mock.patch.object(
            engine_lib,
            "compute_fused_linear_logps",
            autospec=True,
            side_effect=wrapped_fused_fn,
        ),
    ):
      logps_full, _ = engine_full._compute_completion_logps(
          prompt_ids=payload.prompt_ids,
          prompt_mask=payload.prompt_mask,
          completion_ids=payload.completion_ids,
          pad_id=0,
          temperature=0.7,
          total_length=None,
          completion_mask=payload.completion_mask,
          compute_entropy=False,
      )
      logps_fused, _ = engine_fused._compute_completion_logps(
          prompt_ids=payload.prompt_ids,
          prompt_mask=payload.prompt_mask,
          completion_ids=payload.completion_ids,
          pad_id=0,
          temperature=0.7,
          total_length=None,
          completion_mask=payload.completion_mask,
          compute_entropy=False,
      )
      self.assertEqual(captured_dtypes, [(torch.bfloat16, torch.bfloat16)])
      torch.testing.assert_close(logps_fused, logps_full, atol=1e-4, rtol=1e-4)

      engine_full.fwd_bwd(payload)
      engine_fused.fwd_bwd(payload)
      self.assertEqual(
          captured_dtypes,
          [(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.bfloat16)],
      )

    assert isinstance(engine_full.model, Decoder)
    assert isinstance(engine_fused.model, Decoder)
    assert engine_full.model.lm_head is not None
    assert engine_fused.model.lm_head is not None
    self.assertEqual(engine_fused.model.lm_head.weight.dtype, torch.float32)
    self.assertIsNotNone(engine_fused.model.lm_head.weight.grad)
    assert engine_fused.model.lm_head.weight.grad is not None
    assert engine_full.model.lm_head.weight.grad is not None
    self.assertEqual(
        engine_fused.model.lm_head.weight.grad.dtype, torch.float32
    )
    self.assertTrue(
        torch.isfinite(engine_fused.model.lm_head.weight.grad).all()
    )
    torch.testing.assert_close(
        engine_fused.model.lm_head.weight.grad,
        engine_full.model.lm_head.weight.grad,
        atol=1e-3,
        rtol=1e-3,
    )

    _, metrics_full = engine_full.update()
    _, metrics_fused = engine_fused.update()
    self.assertAlmostEqual(
        metrics_fused["loss"], metrics_full["loss"], places=4
    )
    self.assertAlmostEqual(
        metrics_fused["grad_norm"], metrics_full["grad_norm"], places=4
    )

  def test_tpu_pallas_mesh_ctx_cpu_noop_and_tpu_caching(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )

    # CPU path: no-op, leaves multithreading and abstract mesh untouched.
    prev_mt = torch.autograd.is_multithreading_enabled()
    prev_mesh = jax.sharding.get_abstract_mesh()
    with engine._tpu_pallas_mesh_ctx():
      self.assertEqual(torch.autograd.is_multithreading_enabled(), prev_mt)
      self.assertEqual(jax.sharding.get_abstract_mesh(), prev_mesh)
    self.assertIsNone(engine._tpu_pallas_abstract_mesh)

    # Simulated TPU uninitialized dist: builds from get_device_properties and
    # overrides conflicting ambient AbstractMesh.
    engine.device = cast(torch.device, mock.Mock(spec=torch.device, type="tpu"))
    fake_tpu_mod = types.SimpleNamespace(
        get_device_properties=mock.Mock(
            return_value=types.SimpleNamespace(name="TPU v6e")
        ),
        pallas=types.SimpleNamespace(get_pallas_mesh=mock.Mock()),
    )
    conflicting_mesh = jax.sharding.AbstractMesh((2,), ("dp",))

    with (
        mock.patch.object(
            dist, "is_initialized", autospec=True, return_value=False
        ),
        mock.patch.object(torch, "tpu", fake_tpu_mod, create=True),
        jax.sharding.use_abstract_mesh(conflicting_mesh),
    ):
      with engine._tpu_pallas_mesh_ctx():
        self.assertFalse(torch.autograd.is_multithreading_enabled())
        cur_mesh = jax.sharding.get_abstract_mesh()
        self.assertEqual(cur_mesh.shape_tuple, (("x", 1),))
        self.assertEqual(cur_mesh.abstract_device.device_kind, "TPU v6 lite")
        self.assertEqual(cur_mesh.abstract_device.num_cores, 1)

      self.assertEqual(torch.autograd.is_multithreading_enabled(), prev_mt)
      self.assertEqual(jax.sharding.get_abstract_mesh(), conflicting_mesh)

      # Second entry uses cached AbstractMesh without re-querying torch.tpu.
      with engine._tpu_pallas_mesh_ctx():
        self.assertIsNotNone(engine._tpu_pallas_abstract_mesh)
      self.assertEqual(fake_tpu_mod.get_device_properties.call_count, 1)

      # Exception inside context still restores multithreading and mesh.
      mt_inside: bool | None = None
      with self.assertRaisesRegex(RuntimeError, "inner error"):
        with engine._tpu_pallas_mesh_ctx():
          mt_inside = torch.autograd.is_multithreading_enabled()
          raise RuntimeError("inner error")
      self.assertFalse(mt_inside)
      self.assertEqual(torch.autograd.is_multithreading_enabled(), prev_mt)
      self.assertEqual(jax.sharding.get_abstract_mesh(), conflicting_mesh)

    # Simulated TPU initialized dist: uses the same canonical
    # torch.tpu.get_device_properties().name path (never get_pallas_mesh).
    engine._tpu_pallas_abstract_mesh = None
    fake_dist_tpu = types.SimpleNamespace(
        get_device_properties=mock.Mock(
            return_value=types.SimpleNamespace(name="TPU v5p")
        ),
        pallas=types.SimpleNamespace(get_pallas_mesh=mock.Mock()),
    )
    with (
        mock.patch.object(
            dist, "is_initialized", autospec=True, return_value=True
        ),
        mock.patch.object(torch, "tpu", fake_dist_tpu, create=True),
    ):
      with engine._tpu_pallas_mesh_ctx():
        cur_mesh = jax.sharding.get_abstract_mesh()
        self.assertEqual(cur_mesh.shape_tuple, (("x", 1),))
        self.assertEqual(cur_mesh.abstract_device.device_kind, "TPU v5")
        self.assertEqual(cur_mesh.abstract_device.num_cores, 2)
      fake_dist_tpu.get_device_properties.assert_called_once_with()
      fake_dist_tpu.pallas.get_pallas_mesh.assert_not_called()

    for prop_name, exp_kind, exp_cores in (
        ("TPU v8i", "TPU8i", 1),
        ("TPU v8t", "TPU8t", 1),
    ):
      engine._tpu_pallas_abstract_mesh = None
      fake_v8_tpu = types.SimpleNamespace(
          get_device_properties=mock.Mock(
              return_value=types.SimpleNamespace(name=prop_name)
          ),
      )
      with mock.patch.object(torch, "tpu", fake_v8_tpu, create=True):
        with engine._tpu_pallas_mesh_ctx():
          cur_mesh = jax.sharding.get_abstract_mesh()
          self.assertEqual(cur_mesh.abstract_device.device_kind, exp_kind)
          self.assertEqual(cur_mesh.abstract_device.num_cores, exp_cores)

    # Unknown TPU device property raises ValueError.
    engine._tpu_pallas_abstract_mesh = None
    fake_bad_tpu = types.SimpleNamespace(
        get_device_properties=mock.Mock(
            return_value=types.SimpleNamespace(name="TPU unknown")
        ),
    )
    with (
        mock.patch.object(
            dist, "is_initialized", autospec=True, return_value=False
        ),
        mock.patch.object(torch, "tpu", fake_bad_tpu, create=True),
    ):
      with self.assertRaisesRegex(ValueError, "Unsupported TPU device"):
        with engine._tpu_pallas_mesh_ctx():
          pass

  def test_export_hf_state_dict_lockstep_chunking(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="bfloat16",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    expected_sd = engine.export_hf_state_dict(is_rank_zero=True)
    num_tensors = len(engine.model.state_dict())
    expected_chunks = math.ceil(num_tensors / 8)
    self.assertGreater(expected_chunks, 1)

    engine.device = cast(torch.device, mock.Mock(spec=torch.device, type="tpu"))
    with (
        mock.patch.object(
            torch.accelerator, "is_available", autospec=True, return_value=True
        ),
        mock.patch.object(
            torch.accelerator, "synchronize", autospec=True
        ) as mock_sync,
    ):
      rank0_sd = engine.export_hf_state_dict(is_rank_zero=True)
      self.assertEqual(mock_sync.call_count, expected_chunks)
      self.assertEqual(set(rank0_sd.keys()), set(expected_sd.keys()))
      for k in expected_sd:
        torch.testing.assert_close(rank0_sd[k], expected_sd[k])

      mock_sync.reset_mock()
      follower_sd = engine.export_hf_state_dict(is_rank_zero=False)
      self.assertEqual(mock_sync.call_count, expected_chunks)
      self.assertEqual(follower_sd, {})

  def test_save_dcp_checkpoint_disables_sync_files(self):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    ckpt_dir = self.create_tempdir("dcp_sync_files_false").full_path

    with mock.patch.object(
        dcp, "save", autospec=True, wraps=dcp.save
    ) as spy_save:
      engine.save_dcp_checkpoint(ckpt_dir)
      spy_save.assert_called_once()
      writer = spy_save.call_args.kwargs["storage_writer"]
      self.assertIsInstance(writer, dcp.FileSystemWriter)
      self.assertFalse(writer.sync_files)

  def test_sharded_tpu_init_seeds_dtensor_rng_without_public_config_field(self):
    self.assertNotIn(
        "rng_seed",
        {f.name for f in dataclasses.fields(TorchTitanEngineConfig)},
    )
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=False,
    )
    mock_mesh = mock.Mock(spec=DeviceMesh)
    mock_mesh.size.return_value = 2

    events: list[Any] = []

    def _record_seed(seed: int, mesh: DeviceMesh) -> None:
      events.append(("manual_seed", seed, mesh))

    def _cpu_to_empty(model_self: Decoder, *, device: Any) -> torch.nn.Module:
      del device
      return torch.nn.Module.to_empty(model_self, device="cpu")

    def _record_init_states(model_self: Decoder, *, buffer_device: Any) -> None:
      del model_self, buffer_device
      events.append("init_states")

    tpu_dev = cast(torch.device, mock.Mock(spec=torch.device, type="tpu"))
    with (
        mock.patch.object(
            TorchTitanEngine,
            "_apply_model_transforms",
            autospec=True,
            side_effect=lambda _self, model, **_kwargs: model,
        ),
        mock.patch.object(
            Decoder, "to_empty", autospec=True, side_effect=_cpu_to_empty
        ),
        mock.patch.object(
            Decoder,
            "init_states",
            autospec=True,
            side_effect=_record_init_states,
        ),
        mock.patch.object(
            dtensor_random,
            "manual_seed",
            autospec=True,
            side_effect=_record_seed,
        ),
    ):
      _ = TorchTitanEngine(config=cfg, device=tpu_dev, dp_mesh=mock_mesh)
      self.assertEqual(events, [("manual_seed", 42, mock_mesh), "init_states"])

      events.clear()
      _ = TorchTitanEngine(
          config=cfg, device=torch.device("cpu"), dp_mesh=mock_mesh
      )
      self.assertEqual(events, ["init_states"])

  def test_compute_fused_linear_logps_parity_and_padding(self):
    def _run_case(temperature: float, comp_width: int) -> None:
      batch_size, hidden_dim, vocab_size = 2, 12, 19
      b_block_size = 16
      num_tokens = batch_size * comp_width  # 10 (padded) or 16 (divisible)
      expected_padded_tokens = (
          (num_tokens + b_block_size - 1) // b_block_size
      ) * b_block_size

      hidden_data = torch.randn(
          batch_size, comp_width, hidden_dim, dtype=torch.bfloat16
      )
      weight_data = torch.randn(vocab_size, hidden_dim, dtype=torch.float32)
      target_ids = torch.randint(
          0, vocab_size, (batch_size, comp_width), dtype=torch.int64
      )
      loss_weights = torch.arange(
          1, num_tokens + 1, dtype=torch.float32
      ).reshape(batch_size, comp_width)

      captured: dict[str, Any] = {}

      def _ref_fused_ce_fn(
          x: torch.Tensor,
          labels: torch.Tensor,
          weights: torch.Tensor,
          *,
          reduction: str,
          implementation: str,
          b_block_size: int,
          h_block_size: int,
          v_block_size: int,
          output_multiplier: float,
      ) -> torch.Tensor:
        x.retain_grad()
        captured["x"] = x
        captured["x_shape"] = tuple(x.shape)
        captured["labels_dtype"] = labels.dtype
        captured["weights_shape"] = tuple(weights.shape)
        captured["reduction"] = reduction
        captured["implementation"] = implementation
        captured["block_sizes"] = (b_block_size, h_block_size, v_block_size)
        captured["output_multiplier"] = output_multiplier
        logits = torch.matmul(x, weights).to(torch.float32) * output_multiplier
        return torch.nn.functional.cross_entropy(
            logits, labels.to(torch.int64), reduction="none"
        )

      hidden_fused = hidden_data.clone().detach().requires_grad_(True)
      weight_fused = weight_data.clone().detach().requires_grad_(True)
      fused_logps = engine_lib.compute_fused_linear_logps(
          hidden_fused,
          target_ids,
          weight_fused,
          temperature=temperature,
          b_block_size=b_block_size,
          h_block_size=8,
          v_block_size=16,
          fused_ce_fn=_ref_fused_ce_fn,
      )
      self.assertEqual(fused_logps.dtype, torch.float32)
      self.assertEqual(fused_logps.shape, (batch_size, comp_width))
      self.assertEqual(
          captured["x_shape"], (expected_padded_tokens, hidden_dim)
      )
      self.assertEqual(captured["labels_dtype"], torch.int32)
      self.assertEqual(captured["weights_shape"], (hidden_dim, vocab_size))
      self.assertEqual(captured["reduction"], "none")
      self.assertEqual(captured["implementation"], "mosaic_tpu")
      self.assertEqual(captured["block_sizes"], (16, 8, 16))
      self.assertAlmostEqual(
          captured["output_multiplier"], 1.0 / temperature, places=6
      )

      (fused_logps * loss_weights).sum().backward()
      assert hidden_fused.grad is not None
      assert weight_fused.grad is not None
      assert captured["x"].grad is not None
      if expected_padded_tokens > num_tokens:
        torch.testing.assert_close(
            captured["x"].grad[num_tokens:],
            torch.zeros_like(captured["x"].grad[num_tokens:]),
            atol=0.0,
            rtol=0.0,
        )

      hidden_ref = hidden_data.clone().detach().requires_grad_(True)
      weight_ref = weight_data.clone().detach().requires_grad_(True)
      ref_logits = torch.matmul(
          hidden_ref, weight_ref.to(dtype=hidden_ref.dtype).transpose(0, 1)
      )
      ref_logps = grpo_loss.compute_selective_log_softmax(
          ref_logits, target_ids, temperature=temperature
      )
      (ref_logps * loss_weights).sum().backward()
      assert hidden_ref.grad is not None
      assert weight_ref.grad is not None

      torch.testing.assert_close(fused_logps, ref_logps, atol=1e-5, rtol=1e-5)
      torch.testing.assert_close(
          hidden_fused.grad, hidden_ref.grad, atol=1e-3, rtol=1e-2
      )
      torch.testing.assert_close(
          weight_fused.grad, weight_ref.grad, atol=1e-4, rtol=1e-4
      )

    for testcase_name, temperature, comp_width in (
        ("padded_temp_1_0", 1.0, 5),
        ("padded_temp_0_7", 0.7, 5),
        ("divisible_temp_0_7", 0.7, 8),
    ):
      with self.subTest(testcase_name=testcase_name):
        _run_case(temperature, comp_width)

  def test_compute_fused_linear_logps_empty_and_validation(self):
    def _never_called(*args: Any, **kwargs: Any) -> torch.Tensor:
      del args, kwargs
      raise AssertionError("fused_ce_fn must not be called for empty batch.")

    for shape in ((2, 0, 8), (0, 4, 8)):
      empty_hidden = torch.zeros(
          shape, dtype=torch.bfloat16, requires_grad=True
      )
      empty_targets = torch.zeros(shape[:2], dtype=torch.int32)
      weight = torch.randn((16, 8), dtype=torch.float32, requires_grad=True)
      out_empty = engine_lib.compute_fused_linear_logps(
          empty_hidden, empty_targets, weight, fused_ce_fn=_never_called
      )
      self.assertEqual(out_empty.shape, shape[:2])
      self.assertEqual(out_empty.dtype, torch.float32)
      out_empty.sum().backward()
      assert empty_hidden.grad is not None
      assert weight.grad is not None
      self.assertTrue(torch.isfinite(empty_hidden.grad).all())
      self.assertTrue(torch.isfinite(weight.grad).all())
      torch.testing.assert_close(
          empty_hidden.grad, torch.zeros_like(empty_hidden)
      )
      torch.testing.assert_close(weight.grad, torch.zeros_like(weight))

    weight = torch.randn((16, 8), dtype=torch.float32)

    valid_hidden = torch.randn((2, 3, 8), dtype=torch.bfloat16)
    valid_targets = torch.zeros((2, 3), dtype=torch.int32)
    for bad_temp in (0.0, -1.0, float("nan"), float("inf")):
      with self.assertRaisesRegex(ValueError, "temperature"):
        engine_lib.compute_fused_linear_logps(
            valid_hidden, valid_targets, weight, temperature=bad_temp
        )
    for b_bs, h_bs, v_bs in ((0, 8, 16), (8, -4, 16), (8, 8, 0)):
      with self.assertRaisesRegex(ValueError, "Block sizes"):
        engine_lib.compute_fused_linear_logps(
            valid_hidden,
            valid_targets,
            weight,
            b_block_size=b_bs,
            h_block_size=h_bs,
            v_block_size=v_bs,
        )
    with self.assertRaisesRegex(ValueError, "3D"):
      engine_lib.compute_fused_linear_logps(
          torch.randn((6, 8)), valid_targets, weight
      )
    with self.assertRaisesRegex(ValueError, "target_ids shape"):
      engine_lib.compute_fused_linear_logps(
          valid_hidden, torch.zeros((2, 4), dtype=torch.int32), weight
      )
    with self.assertRaisesRegex(ValueError, "lm_head_weight"):
      engine_lib.compute_fused_linear_logps(
          valid_hidden, valid_targets, torch.randn((16, 7))
      )
    with self.assertRaisesRegex(ValueError, "lm_head_weight"):
      engine_lib.compute_fused_linear_logps(
          valid_hidden, valid_targets, torch.randn((16,))
      )

  def test_fwd_bwd_and_per_token_logps_tpu_pallas_ctx_and_fused_ce_bucketing(
      self,
  ):
    cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        mixed_precision_param="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
        seq_bucket_size=16,
        use_fused_ce=True,
    )
    engine = TorchTitanEngine(
        config=cfg, dp_mesh=None, device=torch.device("cpu")
    )
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
    )
    algo_cfg.temperature = 0.7
    engine.configure(algo_cfg, loss_fn="grpo", pad_id=0)

    payload = _make_payload(1)
    orig_c_width = payload.completion_ids.shape[1]
    ref_logps = engine.per_token_logps(
        prompt_tokens=payload.prompt_ids,
        completion_tokens=payload.completion_ids,
        pad_id=0,
        temperature=0.7,
        prompt_mask=payload.prompt_mask > 0,
        completion_mask=payload.completion_mask > 0,
    )

    fwd_obs: list[tuple[str, int, bool]] = []
    bwd_obs: list[tuple[str, int, bool]] = []
    assert isinstance(engine.model, Decoder)
    layer0 = engine.model.layers["0"]

    def _on_fwd(
        unused_mod: torch.nn.Module, unused_inp: Any, unused_out: Any
    ) -> None:
      mesh = jax.sharding.get_abstract_mesh()
      fwd_obs.append((
          mesh.abstract_device.device_kind,
          mesh.abstract_device.num_cores,
          torch.autograd.is_multithreading_enabled(),
      ))

    def _on_bwd(
        unused_mod: torch.nn.Module, unused_gi: Any, unused_go: Any
    ) -> None:
      mesh = jax.sharding.get_abstract_mesh()
      bwd_obs.append((
          mesh.abstract_device.device_kind,
          mesh.abstract_device.num_cores,
          torch.autograd.is_multithreading_enabled(),
      ))

    h_fwd = layer0.register_forward_hook(_on_fwd)
    h_bwd = layer0.register_full_backward_hook(_on_bwd)
    self.addCleanup(h_fwd.remove)
    self.addCleanup(h_bwd.remove)

    def _ref_ce_fn(
        x: torch.Tensor,
        labels: torch.Tensor,
        weights: torch.Tensor,
        *,
        reduction: str,
        implementation: str,
        b_block_size: int,
        h_block_size: int,
        v_block_size: int,
        output_multiplier: float,
    ) -> torch.Tensor:
      del reduction, implementation, b_block_size, h_block_size, v_block_size
      logits = torch.matmul(x, weights).to(torch.float32) * output_multiplier
      return torch.nn.functional.cross_entropy(
          logits, labels.to(torch.int64), reduction="none"
      )

    wrapped_fused_fn = functools.partial(
        engine_lib.compute_fused_linear_logps, fused_ce_fn=_ref_ce_fn
    )
    fake_tpu = cast(torch.device, mock.Mock(spec=torch.device, type="tpu"))
    orig_to = torch.Tensor.to

    def _redirect_to(
        tensor_self: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
      if args and args[0] is fake_tpu:
        args = (torch.device("cpu"), *args[1:])
      if kwargs.get("device") is fake_tpu:
        kwargs = {**kwargs, "device": torch.device("cpu")}
      return orig_to(tensor_self, *args, **kwargs)

    fake_tpu_mod = types.SimpleNamespace(
        get_device_properties=mock.Mock(
            return_value=types.SimpleNamespace(name="TPU v6e")
        ),
    )
    engine.device = fake_tpu
    with (
        mock.patch.object(torch, "tpu", fake_tpu_mod, create=True),
        mock.patch.object(torch.Tensor, "to", _redirect_to),
        mock.patch.object(
            engine, "_should_use_fused_ce", autospec=True, return_value=True
        ),
        mock.patch.object(
            engine_lib,
            "compute_fused_linear_logps",
            autospec=True,
            side_effect=wrapped_fused_fn,
        ),
    ):
      engine.fwd_bwd(payload)
      self.assertEqual(fwd_obs, [("TPU v6 lite", 1, False)])
      self.assertEqual(bwd_obs, [("TPU v6 lite", 1, False)])

      fwd_obs.clear()
      fused_logps = engine.per_token_logps(
          prompt_tokens=payload.prompt_ids,
          completion_tokens=payload.completion_ids,
          pad_id=0,
          temperature=0.7,
          prompt_mask=payload.prompt_mask > 0,
          completion_mask=payload.completion_mask > 0,
      )
      self.assertEqual(fwd_obs, [("TPU v6 lite", 1, False)])
      self.assertEqual(fused_logps.shape, (2, orig_c_width))
      np.testing.assert_allclose(fused_logps, ref_logps, atol=1e-4, rtol=1e-4)

  def test_multiprocess_simple_fsdp_full_ac_weight_tying_and_dcp_parity(self):
    cases: list[tuple[bool, str, str]] = []
    for tie_word_embeddings in (True, False):
      hf_dir = self.create_tempdir(f"hf_tied_{tie_word_embeddings}").full_path
      ckpt_dir = self.create_tempdir(
          f"ckpt_tied_{tie_word_embeddings}"
      ).full_path
      _create_qwen3_hf_dir(hf_dir, tie_word_embeddings=tie_word_embeddings)
      cases.append((tie_word_embeddings, hf_dir, ckpt_dir))

    world_size = 2
    master_port = portpicker.pick_unused_port()
    with mp.Manager() as manager:  # pyrefly: ignore[missing-attribute]
      managed_result = manager.dict()
      mp.spawn(
          _run_simple_fsdp_full_ac_worker_process,
          args=(
              world_size,
              master_port,
              cases,
              managed_result,
          ),
          nprocs=world_size,
          join=True,
      )
      all_results = dict(managed_result)

    for tie_word_embeddings in (True, False):
      with self.subTest(tie_word_embeddings=tie_word_embeddings):
        res = all_results[str(tie_word_embeddings)]
        self.assertTrue(res["has_checkpoint_wrapper"])
        self.assertTrue(res["opt_param_names_canonical"])
        self.assertTrue(res["state_dict_keys_canonical"])
        self.assertIn("SimpleFSDP", res["lm_head_cls"])
        self.assertTrue(res["fused_ce_on_tpu_simple_fsdp"])
        self.assertEqual(res["is_tied"], tie_word_embeddings)
        self.assertEqual(res["reloaded_ac_is_tied"], tie_word_embeddings)

        self.assertEqual(res["step"], 1)
        self.assertAlmostEqual(
            res["metrics"]["loss"], res["ref_metrics"]["loss"], places=4
        )
        self.assertAlmostEqual(
            res["metrics"]["grad_norm"],
            res["ref_metrics"]["grad_norm"],
            places=3,
        )
        self.assertAlmostEqual(
            res["metrics"]["entropy"], res["ref_metrics"]["entropy"], places=4
        )
        self.assertEqual(res["hf_keys"], res["ref_hf_keys"])
        self.assertTrue(res["weights_match"])

        self.assertTrue(res["dcp_ac_opt_match"])
        self.assertTrue(res["dcp_no_ac_opt_match"])
        self.assertTrue(res["dcp_ac_weights_match"])
        self.assertTrue(res["dcp_no_ac_weights_match"])

        for key in ("loss", "grad_norm", "entropy"):
          self.assertAlmostEqual(
              res["m_ac_step2"][key], res["m_orig_step2"][key], places=6
          )
          self.assertAlmostEqual(
              res["m_no_ac_step2"][key], res["m_orig_step2"][key], places=6
          )
        for key in ("loss", "grad_norm"):
          self.assertAlmostEqual(
              res["m_fused_step2"][key], res["m_orig_step2"][key], places=3
          )
        self.assertNotIn("entropy", res["m_fused_step2"])

  def test_splash_attention_and_layer_compile_validation_and_bucketing(self):
    base_cfg = TorchTitanEngineConfig(
        model_name="qwen3",
        flavor="debugmodel",
        hf_assets_path=self.temp_dir,
        dtype="float32",
        learning_rate=1e-3,
        device_type="cpu",
        load_hf_weights=True,
    )
    with self.assertRaisesRegex(ValueError, "use_flash_attention=True"):
      TorchTitanEngine(
          config=dataclasses.replace(base_cfg, use_flash_attention=True),
          device=torch.device("cpu"),
      )
    with self.assertRaisesRegex(ValueError, "enable_layer_compile=True"):
      TorchTitanEngine(
          config=dataclasses.replace(base_cfg, enable_layer_compile=True),
          device=torch.device("cpu"),
      )
    with self.assertRaisesRegex(ValueError, "remat_config"):
      TorchTitanEngine(
          config=dataclasses.replace(base_cfg, remat_config="block"),
          device=torch.device("cpu"),
      )

    engine_upper_decoder = TorchTitanEngine(
        config=dataclasses.replace(
            base_cfg, remat_config="DECODER", load_hf_weights=False
        ),
        device=torch.device("cpu"),
    )
    assert isinstance(engine_upper_decoder.model, Decoder)
    self.assertTrue(
        all(
            hasattr(layer, "_checkpoint_wrapped_module")
            for layer in engine_upper_decoder.model.layers.values()
        )
    )
    for remat_none in ("NONE", ""):
      with self.subTest(remat_config=remat_none):
        engine_upper_none = TorchTitanEngine(
            config=dataclasses.replace(
                base_cfg, remat_config=remat_none, load_hf_weights=False
            ),
            device=torch.device("cpu"),
        )
        assert isinstance(engine_upper_none.model, Decoder)
        self.assertFalse(
            any(
                hasattr(layer, "_checkpoint_wrapped_module")
                for layer in engine_upper_none.model.layers.values()
            )
        )

    with self.assertRaisesRegex(TypeError, "requires a Decoder model"):
      TorchTitanEngine(
          config=dataclasses.replace(
              base_cfg, remat_config="decoder", load_hf_weights=False
          ),
          model=torch.nn.Linear(4, 4),
          device=torch.device("cpu"),
      )

    tpu_dev = cast(torch.device, mock.Mock(spec=torch.device, type="tpu"))
    with mock.patch.object(
        tpu_workarounds, "use_tokamax_splash_attention_patch", autospec=True
    ) as mock_splash_patch:
      with self.assertRaisesRegex(TypeError, "requires a Decoder model"):
        TorchTitanEngine(
            config=dataclasses.replace(
                base_cfg,
                remat_config="decoder",
                use_flash_attention=True,
                load_hf_weights=False,
            ),
            model=torch.nn.Linear(4, 4),
            device=tpu_dev,
        )
      mock_splash_patch.assert_not_called()

    with self.assertRaisesRegex(TypeError, "requires a Decoder model"):
      TorchTitanEngine(
          config=dataclasses.replace(
              base_cfg, enable_layer_compile=True, load_hf_weights=False
          ),
          model=torch.nn.Linear(4, 4),
          device=tpu_dev,
      )
    with self.assertRaisesRegex(
        ValueError,
        r"Effective max_context_length \(4224\) exceeds"
        r" model_config\.max_context_length \(4096\)",
    ):
      TorchTitanEngine(
          config=dataclasses.replace(
              base_cfg,
              load_hf_weights=False,
              max_context_length=4096,
              use_flash_attention=True,
              flash_attention_block_size=384,
          ),
          device=tpu_dev,
      )

    for bad_block_size in (
        0,
        -128,
        100,
        True,
        cast(Any, 128.0),
        cast(Any, None),
    ):
      with self.subTest(flash_attention_block_size=bad_block_size):
        with self.assertRaisesRegex(ValueError, "flash_attention_block_size"):
          TorchTitanEngine(
              config=dataclasses.replace(
                  base_cfg,
                  use_flash_attention=True,
                  flash_attention_block_size=bad_block_size,
              ),
              device=tpu_dev,
          )

    custom_cfg = tpu_qwen3.model_registry("debugmodel", attn_backend="sdpa")
    custom_model = custom_cfg.build().to(torch.float32)
    with mock.patch.object(
        tpu_workarounds, "use_tokamax_splash_attention_patch", autospec=True
    ):
      engine_splash = TorchTitanEngine(
          config=TorchTitanEngineConfig(
              model_name="qwen3",
              flavor="0.6B",
              dtype="float32",
              learning_rate=1e-3,
              device_type="cpu",
              load_hf_weights=False,
              max_context_length=4352,
              seq_bucket_size=256,
              use_flash_attention=True,
              flash_attention_block_size=1024,
          ),
          model=custom_model,
          device=tpu_dev,
      )
      assert isinstance(engine_splash.model_config, Decoder.Config)
      self.assertEqual(
          engine_splash.model_config.layers[
              0
          ].attention.rope.max_context_length,
          5120,
      )
      # 200 -> 256, 4000 -> 4096 (c_pad=96, NOT inflated), total 4352 -> 5120.
      self.assertEqual(engine_splash._bucket_lengths(200, 4000), (96, 5120))

      engine_unbucketed_splash = TorchTitanEngine(
          config=TorchTitanEngineConfig(
              model_name="qwen3",
              flavor="0.6B",
              dtype="float32",
              learning_rate=1e-3,
              device_type="cpu",
              load_hf_weights=False,
              max_context_length=4352,
              seq_bucket_size=0,
              use_flash_attention=True,
              flash_attention_block_size=1024,
          ),
          model=custom_cfg.build().to(torch.float32),
          device=tpu_dev,
      )
      self.assertEqual(
          engine_unbucketed_splash._bucket_lengths(10, 20), (0, 1024)
      )

  def test_simulated_tpu_transform_order_splash_compile_ac_simple_fsdp(self):
    custom_cfg = tpu_qwen3.model_registry("debugmodel", attn_backend="sdpa")
    debug_model = custom_cfg.build().to(torch.float32)
    num_layers = len(debug_model.layers)
    tpu_dev = cast(torch.device, mock.Mock(spec=torch.device, type="tpu"))
    mock_mesh = mock.Mock(spec=DeviceMesh)
    mock_mesh.size.return_value = 2

    events: list[tuple[str, Any]] = []
    orig_full_ac_apply = FullAC.apply
    orig_capture_scalar = torch._dynamo.config.capture_scalar_outputs
    orig_skip_bwd = (
        torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint
    )

    def _record_splash(model: torch.nn.Module, sa_config: Any) -> None:
      events.append(("splash", (model, sa_config)))

    def _record_recompile_limits(n_layers: int) -> None:
      events.append(("raise_dynamo_limits", n_layers))

    def _record_spmd_safe(mod: torch.nn.Module) -> torch.nn.Module:
      events.append(("apply_spmd_safe", mod))
      return mod

    def _record_full_ac(ac_self: FullAC, model: torch.nn.Module) -> None:
      events.append(("full_ac", model))
      orig_full_ac_apply(ac_self, model)

    def _record_compile(
        mod: torch.nn.Module, *args: Any, **kwargs: Any
    ) -> None:
      del args
      events.append(("layer_compile", (mod, kwargs)))

    def _record_simple_fsdp(
        model: torch.nn.Module,
        mesh: DeviceMesh,
        *,
        mode: str = "replicate",
        mp_policy: Any = None,
    ) -> torch.nn.Module:
      events.append(("simple_fsdp", (model, mesh, mode, mp_policy)))
      assert isinstance(model, Decoder) and model.lm_head is not None
      orig_cls = type(model.lm_head)
      wrapped_cls = type(f"SimpleFSDP{orig_cls.__name__}_mock", (orig_cls,), {})
      model.lm_head.__class__ = wrapped_cls
      return model

    def _record_install_tpu(model: torch.nn.Module) -> None:
      events.append(("install_tpu_replicate_computation", model))

    try:
      torch._dynamo.config.capture_scalar_outputs = False  # pylint: disable=protected-access
      torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = (  # pylint: disable=protected-access
          False  # pyrefly: ignore[bad-assignment]
      )
      with (
          mock.patch.object(
              tpu_workarounds,
              "use_tokamax_splash_attention_patch",
              autospec=True,
              side_effect=_record_splash,
          ),
          mock.patch.object(
              tpu_workarounds,
              "raise_dynamo_recompile_limits_for_num_layers",
              autospec=True,
              side_effect=_record_recompile_limits,
          ),
          mock.patch.object(
              tpu_spmd_utils,
              "apply_spmd_safe",
              autospec=True,
              side_effect=_record_spmd_safe,
          ),
          mock.patch.object(
              FullAC,
              "apply",
              autospec=True,
              side_effect=_record_full_ac,
          ),
          mock.patch.object(
              torch.nn.Module,
              "compile",
              autospec=True,
              side_effect=_record_compile,
          ),
          mock.patch.object(
              engine_lib,
              "simple_fsdp_data_parallel",
              autospec=True,
              side_effect=_record_simple_fsdp,
          ),
          mock.patch.object(
              engine_lib,
              "install_tpu_replicate_computation",
              autospec=True,
              side_effect=_record_install_tpu,
          ),
      ):
        engine = TorchTitanEngine(
            config=TorchTitanEngineConfig(
                model_name="qwen3",
                flavor="debugmodel",
                dtype="float32",
                mixed_precision_param="bfloat16",
                learning_rate=1e-3,
                device_type="cpu",
                load_hf_weights=False,
                remat_config="decoder",
                use_flash_attention=True,
                flash_attention_block_size=1024,
                enable_layer_compile=True,
            ),
            model=debug_model,
            device=tpu_dev,
            dp_mesh=mock_mesh,
        )
        debug_events = list(events)

        moe_stub = MoE.__new__(MoE)
        torch.nn.Module.__init__(moe_stub)
        moe_model = custom_cfg.build().to(torch.float32)
        self.assertGreaterEqual(len(moe_model.layers), 2)
        moe_layer = moe_model.layers["0"]
        moe_layer.add_module("test_moe", moe_stub)
        non_moe_layers = [
            layer for name, layer in moe_model.layers.items() if name != "0"
        ]
        events.clear()
        _ = TorchTitanEngine(
            config=TorchTitanEngineConfig(
                model_name="qwen3",
                flavor="debugmodel",
                dtype="float32",
                mixed_precision_param="bfloat16",
                learning_rate=1e-3,
                device_type="cpu",
                load_hf_weights=False,
                remat_config="decoder",
                use_flash_attention=True,
                flash_attention_block_size=1024,
                enable_layer_compile=True,
            ),
            model=moe_model,
            device=tpu_dev,
            dp_mesh=mock_mesh,
        )
        moe_events = list(events)

      self.assertTrue(torch._dynamo.config.capture_scalar_outputs)
      self.assertTrue(
          torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint
      )
      self.assertTrue(engine._should_use_fused_ce())

      event_names = [name for name, _ in debug_events]
      expected_names = (
          ["splash", "raise_dynamo_limits"]
          + ["apply_spmd_safe"] * num_layers
          + ["full_ac"]
          + ["layer_compile"] * num_layers
          + ["simple_fsdp", "install_tpu_replicate_computation"]
      )
      self.assertEqual(event_names, expected_names)

      _, (patched_model, sa_config) = debug_events[0]
      self.assertIs(patched_model, debug_model)
      self.assertEqual(
          sa_config,
          SplashAttentionKernelConfig(
              use_tokamax_splash_attention_kernel=True,
              sa_use_document_aware_block_skipping=False,
              sa_block_q=1024,
              sa_block_kv=1024,
              sa_block_dkv=1024,
              sa_block_kv_compute=1024,
              sa_block_q_dkv=1024,
              sa_block_kv_dkv=1024,
              sa_block_kv_dkv_compute=1024,
              sa_block_q_dq=1024,
              sa_block_kv_dq=1024,
          ),
      )

      self.assertEqual(debug_events[1][1], num_layers)
      compile_events = [
          payload for name, payload in debug_events if name == "layer_compile"
      ]
      for compiled_layer, compile_kwargs in compile_events:
        self.assertEqual(compile_kwargs, {"backend": "tpu", "fullgraph": True})
        self.assertTrue(hasattr(compiled_layer, "_checkpoint_wrapped_module"))

      fsdp_payload = next(
          payload for name, payload in debug_events if name == "simple_fsdp"
      )
      self.assertEqual(
          fsdp_payload,
          (
              debug_model,
              mock_mesh,
              "fully_shard",
              simple_fsdp.MixedPrecisionPolicy(
                  param_dtype=torch.bfloat16, reduce_dtype=torch.float32
              ),
          ),
      )

      spmd_safe_mods = [
          payload for name, payload in moe_events if name == "apply_spmd_safe"
      ]
      self.assertEqual(spmd_safe_mods, non_moe_layers)
      self.assertNotIn(moe_layer, spmd_safe_mods)
    finally:
      torch._dynamo.config.capture_scalar_outputs = orig_capture_scalar
      torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = (
          orig_skip_bwd
      )

  def test_full_ac_multisequence_backward_parity(self):
    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
    )
    payload = _make_payload(1)
    self.assertGreaterEqual(payload.prompt_ids.shape[0], 2)

    def _make_seq_len_hook(seq_lens: list[int | None]):
      def _record_seq_len(unused_mod, unused_inp):
        seq_lens.append(unflatten_shim.get_unflatten_seq_len())

      return _record_seq_len

    for seq_bucket_size, expected_eff_total in ((0, 7), (16, 32)):
      with self.subTest(seq_bucket_size=seq_bucket_size):
        base_cfg = TorchTitanEngineConfig(
            model_name="qwen3",
            flavor="debugmodel",
            hf_assets_path=self.temp_dir,
            dtype="float32",
            mixed_precision_param="float32",
            learning_rate=1e-3,
            device_type="cpu",
            load_hf_weights=True,
            seq_bucket_size=seq_bucket_size,
        )
        engine_ac = TorchTitanEngine(
            config=dataclasses.replace(base_cfg, remat_config="decoder"),
            dp_mesh=None,
            device=torch.device("cpu"),
        )
        engine_ref = TorchTitanEngine(
            config=dataclasses.replace(base_cfg, remat_config="none"),
            dp_mesh=None,
            device=torch.device("cpu"),
        )
        engine_ac.configure(algo_cfg, loss_fn="grpo", pad_id=0)
        engine_ref.configure(algo_cfg, loss_fn="grpo", pad_id=0)

        observed_seq_lens: list[int | None] = []
        assert isinstance(engine_ac.model, Decoder)
        wrapped_layer = engine_ac.model.layers["0"]._checkpoint_wrapped_module
        assert isinstance(wrapped_layer, torch.nn.Module)
        hook_handle = wrapped_layer.register_forward_pre_hook(
            _make_seq_len_hook(observed_seq_lens)
        )
        try:
          engine_ac.fwd_bwd(payload)
        finally:
          hook_handle.remove()

        self.assertEqual(
            observed_seq_lens, [expected_eff_total, expected_eff_total]
        )
        self.assertIsNone(unflatten_shim.get_unflatten_seq_len())

        engine_ref.fwd_bwd(payload)
        self.assertIsNone(unflatten_shim.get_unflatten_seq_len())

        ac_grads = {
            name.replace("._checkpoint_wrapped_module", ""): param.grad
            for name, param in engine_ac.model.named_parameters()
        }
        ref_grads = {
            name: param.grad
            for name, param in engine_ref.model.named_parameters()
        }
        self.assertEqual(set(ac_grads.keys()), set(ref_grads.keys()))
        for name, ref_grad in ref_grads.items():
          ac_grad = ac_grads[name]
          if ac_grad is None or ref_grad is None:
            self.assertIsNone(ac_grad, msg=name)
            self.assertIsNone(ref_grad, msg=name)
          else:
            torch.testing.assert_close(
                ac_grad, ref_grad, atol=1e-5, rtol=1e-5, msg=name
            )

        _, m_ac = engine_ac.update()
        _, m_ref = engine_ref.update()
        for key in ("loss", "grad_norm", "entropy"):
          self.assertAlmostEqual(m_ac[key], m_ref[key], places=5, msg=key)


if __name__ == "__main__":
  absltest.main()
