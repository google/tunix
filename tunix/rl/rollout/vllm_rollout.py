# Copyright 2025 Google LLC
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

"""vLLM rollout worker with Tunix sampler."""

from typing import Any, Dict, Optional, Tuple

from flax import nnx
import jax
import jaxtyping
from tunix.generate import mappings
from tunix.generate import vllm_sampler
from tunix.rl.rollout import base_rollout
from tunix.utils import mesh as mesh_lib


class VllmRollout(base_rollout.BaseRollout):
  """vLLM rollout worker."""

  def __init__(
      self,
      model: Any,
      tokenizer: Any,
      cache_config_or_size: base_rollout.CacheConfig | int,
      mesh: jax.sharding.Mesh,
      rollout_config: base_rollout.RolloutConfig,
      *,
      device_order: mesh_lib.DeviceOrder | None = None,
      pre_reshard_barrier: bool = True,
      load_initial_weights: bool = True,
  ):
    """Initializes the vLLM rollout.

    Args:
      model: The model whose weights the engine starts from.
      tokenizer: The tokenizer.
      cache_config_or_size: The engine's `max_model_len`.
      mesh: The devices of the engine. Under host-local rollout, `RLCluster`
        passes this process's own, already ordered devices.
      rollout_config: The rollout config; its parallelism sizes are those of
        this engine.
      device_order: How the devices of `mesh` were ordered
        (`HostLocalRolloutConfig.device_order`), a hint for the sampler; None if
        they were not reordered.
      pre_reshard_barrier: Whether the first multi-controller weight publish
        (trainer -> host-local engine) synchronizes all processes first.
      load_initial_weights: Whether to load `model`'s weights into the engine
        here. Under host-local rollout, `RLCluster` loads them afterwards,
        outside the rollout mesh context.
    """
    mapping_config = mappings.MappingConfig.build(
        mapping_obj=rollout_config.rollout_mapping_config,
        model=model,
        backend="vllm_jax",
    )
    self._sampler = vllm_sampler.VllmSampler(
        tokenizer=tokenizer,
        config=vllm_sampler.VllmConfig(
            server_mode=rollout_config.rollout_vllm_server_mode,
            server_mode_submission_threshold=(
                rollout_config.rollout_vllm_server_mode_submission_threshold
            ),
            server_mode_submission_timeout_s=(
                rollout_config.rollout_vllm_server_mode_submission_timeout_s
            ),
            mapping_config=mapping_config,
            return_logprobs=rollout_config.return_logprobs,
            num_logprobs=rollout_config.num_logprobs,
            return_routed_experts=rollout_config.return_routed_experts,
            eos_tokens=rollout_config.eos_tokens,
            init_with_random_weights=rollout_config.rollout_vllm_init_with_random_weights,
            tpu_backend_type=rollout_config.rollout_vllm_tpu_backend_type,
            additional_config=rollout_config.rollout_vllm_additional_config,
            enable_dp_attention=rollout_config.rollout_vllm_enable_dp_attention,
            # TODO(yatlas): Remove default hbm_utilization once colocated hbm
            # fixes are landed.
            hbm_utilization=(
                rollout_config.rollout_vllm_hbm_utilization
                if rollout_config.rollout_vllm_hbm_utilization is not None
                else 0.2
            ),
            lora_config=rollout_config.rollout_vllm_lora_config,
            mesh=mesh,
            tensor_parallel_size=rollout_config.tensor_parallel_size,
            data_parallel_size=rollout_config.data_parallel_size,
            expert_parallel_size=rollout_config.expert_parallel_size,
            device_order=device_order,
            pre_reshard_barrier=pre_reshard_barrier,
            delete_dst_buffers=rollout_config.rollout_vllm_delete_dst_buffers,
            reshard_chunk_size=rollout_config.rollout_vllm_reshard_chunk_size,
            free_kv_cache_during_weight_sync=(
                rollout_config.rollout_vllm_free_kv_cache_during_weight_sync
            ),
            overlap_postprocessing=(
                rollout_config.rollout_vllm_overlap_postprocessing
            ),
            engine_kwargs={
                "model": rollout_config.rollout_vllm_model_version,
                "max_model_len": cache_config_or_size,
                "async_scheduling": (
                    rollout_config.rollout_vllm_async_scheduling
                ),
                "max_num_batched_tokens": (
                    rollout_config.rollout_vllm_max_num_batched_tokens
                ),
                "max_num_seqs": rollout_config.rollout_vllm_max_num_seqs,
                "hf_config_path": rollout_config.rollout_vllm_hf_config_path,
                "max_logprobs": rollout_config.num_logprobs,
                "logprobs_mode": rollout_config.rollout_vllm_logprobs_mode,
                **rollout_config.rollout_vllm_kwargs,
            },
            sampling_kwargs=rollout_config.rollout_vllm_sampling_kwargs,
        ),
    )
    if load_initial_weights:
      state = nnx.state(model)
      self._sampler.load_checkpoint(state)

  @property
  def mesh(self) -> jax.sharding.Mesh:
    return self._sampler.mesh

  @property
  def supports_generate_timeout(self) -> bool:
    """Whether `generate()` enforces a `timeout` kwarg (server mode only)."""
    return self._sampler.is_server_mode

  def generate(
      self,
      prompts: list[str] | None,
      rollout_config: base_rollout.RolloutConfig,
      *,
      prompt_token_ids=None,
      timeout: float | None = None,
      **kwargs,
  ) -> base_rollout.RolloutOutput:
    """Generates samples from the model."""
    if prompt_token_ids is not None:
      kwargs["prompt_token_ids"] = prompt_token_ids
    output = self._sampler(
        input_strings=prompts,
        max_generation_steps=rollout_config.max_tokens_to_generate,
        max_prompt_length=rollout_config.max_prompt_length,
        temperature=rollout_config.temperature,
        top_p=rollout_config.top_p,
        top_k=rollout_config.top_k,
        seed=rollout_config.seed,  # pyrefly: ignore[bad-argument-type]
        echo=False,
        pad_output=True,
        return_logprobs=rollout_config.return_logprobs,
        num_logprobs=rollout_config.num_logprobs,
        timeout=timeout,
        **kwargs,
    )
    # The legacy last-output accessor is not a per-request identity source.
    self.output = output

    return base_rollout.RolloutOutput(
        text=output.text,
        logits=None,
        tokens=output.tokens,  # pyrefly: ignore[bad-argument-type]
        left_padded_prompt_tokens=output.padded_prompt_tokens,
        logprobs=output.logprobs,  # pyrefly: ignore[bad-argument-type]
        topk_token_ids=output.topk_token_ids,
        topk_logprobs=output.topk_logprobs,
        routed_experts=output.routed_experts,
        prompt_lengths=output.prompt_lengths,
    )

  def get_per_token_logps(
      self,
      prompt_tokens: jax.Array,
      completion_tokens: jax.Array,
  ) -> jax.Array:
    """Returns per-token log probabilities from the rollout policy."""
    if self.output.logprobs is None:
      return jax.numpy.empty((0,))
    return jax.numpy.array(self.output.logprobs)

  def update_params(
      self,
      params: jaxtyping.PyTree,
      filter_types: Optional[Tuple[Any, ...]] = None,
  ) -> None:
    self._sampler.update_params(params, filter_types)

  def release_for_training(
      self,
      free_weights: bool = True,
      src_state: jaxtyping.PyTree | None = None,
  ) -> None:
    self._sampler.release_for_training(
        free_weights=free_weights, src_state=src_state
    )

  def restore_after_training(self) -> None:
    self._sampler.restore_after_training()

  def pad_id(self) -> int:
    return self._sampler.tokenizer.pad_id()

  def eos_id(self) -> int:
    return self._sampler.tokenizer.eos_id()

  def model(self) -> nnx.Module:
    return self._sampler.transformer
