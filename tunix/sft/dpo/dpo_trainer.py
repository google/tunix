# Copyright 2025 Google LLC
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

"""DPO trainer."""

from __future__ import annotations

import dataclasses
from typing import Any
import warnings

import flax
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

# TODO(abheesht): We should move TokenizerAdapter outside `generate`.
from tunix.generate import tokenizer_adapter
from tunix.rl.common import train_common as common
from tunix.sft import peft_trainer
from tunix.sft import utils as sft_utils
from typing_extensions import override

RawImageType = (
    str | np.ndarray | list[str | np.ndarray | list[str | np.ndarray] | None]
)


@flax.struct.dataclass(frozen=True)
class DataInput:
  """Training data input for DPO.

  This can be used when inputs are raw strings. Tokenization, padding and
  preprocessing is taken care of by `DPOTrainer`.

  Attributes:
    prompts: A list of prompts.
    images: List of images (or list of list of images, if the model supports
      multiple images).
    chosen_responses: A list of chosen responses.
    rejected_responses: A list of rejected responses.
  """

  prompts: list[str]
  chosen_responses: list[str]
  rejected_responses: list[str]
  images: RawImageType | None = None


@flax.struct.dataclass(frozen=True)
class TrainingInput:
  """Tokenized training input for DPO.

  This can be used when inputs are already tokenized, padded and preprocessed.

  Attributes:
    prompt_ids: Prompt IDs. Should be left-padded.
    prompt_mask: Prompt mask. Should be left-padded.
    images: Optional images.
    chosen_ids: Chosen response IDs. Should be right-padded.
    chosen_mask: Chosen response mask. Should be right-padded.
    rejected_ids: Rejected response IDs. Should be right-padded.
    rejected_mask: Rejected response mask. Should be right-padded.
  """

  # Prompt IDs should be left padded.
  prompt_ids: jax.Array | np.ndarray
  prompt_mask: jax.Array | np.ndarray
  # Chosen IDs should be right padded.
  chosen_ids: jax.Array | np.ndarray
  chosen_mask: jax.Array | np.ndarray
  # Rejected IDs should be right padded.
  rejected_ids: jax.Array | np.ndarray
  rejected_mask: jax.Array | np.ndarray
  # Optional images.
  images: np.ndarray | jax.Array | None = None


@flax.struct.dataclass(frozen=True)
class TrainExample:
  input_ids: jax.Array  # Concatenated [prompt_ids, completion_ids]
  positions: jax.Array
  attention_mask: jax.Array
  ref_chosen_logps: jax.Array | None
  ref_rejected_logps: jax.Array | None
  completion_mask: jax.Array
  logits_to_keep: int = flax.struct.field(pytree_node=False)
  images: jax.Array | None = None
  full_mask: jax.Array | None = None


@dataclasses.dataclass(slots=True, kw_only=True)
class DPOTrainingConfig(peft_trainer.TrainingConfig):
  """DPO/ORPO Training Config.

  Attributes:
    algorithm: "dpo" or "orpo".
    beta: 𝛽 for KL penalty (DPO only).
    lambda_orpo: Weight for preference loss (ORPO only).
    label_smoothing: Label smoothing factor.
    enable_prompt_loss_orpo: Whether to compute NLL/SFT loss over the full sequence
      (prompt + completion) instead of response/completion only. Supported only
      with ORPO (silently ignored for DPO). (ORPO paper Eq. 2 defines SFT loss
      over prompt + completion, matching the official implementation by the
      authors in xfactlab/orpo and Hugging Face TRL which default to computing
      SFT loss over prompt + completion).
    average_log_prob_orpo: Whether to use length-averaged log probabilities for SFT
      and Odds Ratio losses. Supported only with ORPO (silently ignored for DPO).
      (ORPO paper Eq. 3 uses length-averaged log probabilities, matching HF TRL
      implementation).
  """

  algorithm: str = "dpo"  # "dpo" or "orpo"
  beta: float = (
      0.1  # 𝛽 for KL penalty (DPO only) https://arxiv.org/pdf/2305.18290
  )
  lambda_orpo: float = 0.1  # Weight for preference loss (ORPO only)
  label_smoothing: float = 0.0
  enable_prompt_loss_orpo: bool = True
  average_log_prob_orpo: bool = True

  # Should be specified only if your input has strings instead of tokenized IDs.
  max_prompt_length: int | None = None
  max_response_length: int | None = None


def _sft_target_mask(full_mask: jax.Array | None) -> jax.Array:
  """Returns the [B, L - 1] mask of tokens the ORPO SFT loss scores.

  A token is scored only when the token before it is real. Prompts are left
  padded, so their first token would otherwise be predicted from a pad.

  Args:
    full_mask: [B, L] mask over prompt + completion, 1 for real tokens.

  Raises:
    ValueError: If `full_mask` is None.
  """
  if full_mask is None:
    raise ValueError(
        "full_mask must be provided when enable_prompt_loss_orpo is True."
    )
  return full_mask[:, 1:] * full_mask[:, :-1]


@nnx.jit(static_argnums=(4, 7))
def compute_logps(
    model,
    input_ids,
    positions,
    attention_mask,
    logits_to_keep,
    completion_mask,
    images=None,
    enable_prompt_loss_orpo: bool = False,
    full_mask: jax.Array | None = None,
):
  """Computes the log probabilities for chosen and rejected tokens."""
  if enable_prompt_loss_orpo:
    token_logps = common.get_per_token_logps(
        model,
        input_tokens=input_ids,
        positions=positions,
        attn_mask=attention_mask,
        logits_to_keep=input_ids.shape[1] - 1,
        images=images,
    )
    # Extract log probs for completion only
    completion_len = completion_mask.shape[-1]
    completion_logps = token_logps[:, -completion_len:]
    completion_logps = (completion_logps * completion_mask).sum(axis=-1)

    # Extract log probs for prompt + completion (excluding first token)
    full_sequence_mask = _sft_target_mask(full_mask)
    full_logps = (token_logps * full_sequence_mask).sum(axis=-1)

    batch_size = token_logps.shape[0]
    chosen_logps = completion_logps[: batch_size // 2]
    rejected_logps = completion_logps[batch_size // 2 :]
    # logp for the prompt + completion.
    prompt_chosen_logps = full_logps[: batch_size // 2]
    return chosen_logps, rejected_logps, prompt_chosen_logps
  else:
    token_logps = common.get_per_token_logps(
        model,
        input_tokens=input_ids,
        positions=positions,
        attn_mask=attention_mask,
        logits_to_keep=logits_to_keep,
        images=images,
    )
    token_logps = (token_logps * completion_mask).sum(axis=-1)

    batch_size = token_logps.shape[0]
    chosen_logps = token_logps[: batch_size // 2]
    rejected_logps = token_logps[batch_size // 2 :]
    return chosen_logps, rejected_logps, None


class DPOTrainer(peft_trainer.PeftTrainer):
  """Direct Preference Optimization (DPO) and ORPO trainer.

  DPO is a preference tuning method for aligning large language models with
  human or AI preferences. It is a more efficient, performant alternative
  to RLHF.

  DPO is simpler because it eliminates the need for text generation in the
  training loop. Moreover, DPO bypasses the reward modeling step entirely, i.e.,
  we do not need to train a separate reward model. It uses a dataset of
  preferences (pairs of "chosen" and "rejected responses) to directly optimize
  the policy model by using a classification-style loss.

  ORPO (Odds Ratio Preference Optimization) is a memory-efficient variant that
  combines supervised fine-tuning with preference alignment without requiring
  a separate reference model, making it approximately 50% more memory-efficient.

  References:
  - DPO: https://arxiv.org/abs/2305.18290
  - ORPO: https://arxiv.org/abs/2403.07691
  """

  def __init__(
      self,
      model: nnx.Module,
      ref_model: nnx.Module | None,
      optimizer: optax.GradientTransformation,
      training_config: DPOTrainingConfig,
      tokenizer: Any | None = None,
      image_processor: Any | None = None,
  ):
    """Initializes the DPO/ORPO trainer.

    Args:
      model: The policy model to be trained.
      ref_model: The reference/anchor model which is kept fixed/frozen during
        training (DPO only). It is used to prevent the policy model from
        drifting too far from its original capabilities. For ORPO, this should
        be None. If `ref_model` is None for DPO, we don't use it in the loss
        term.
      optimizer: The optimizer used for training the policy model.
      training_config: A `DPOTrainingConfig` object containing DPO/ORPO-specific
        hyperparameters like `beta`, `lambda_orpo`, and `label_smoothing`.
      tokenizer: An optional tokenizer. If provided, the trainer can accept
        string inputs and tokenize them internally.
      image_processor: An optional image processor. If provided, the trainer can
        accept raw images and process (resize, normalize, etc.) them internally.
    """
    self.model = model
    self.ref_model = ref_model
    self.dpo_config = training_config
    self.algorithm = training_config.algorithm
    super().__init__(model, optimizer, training_config)

    self.tokenizer = (
        None
        if tokenizer is None
        else tokenizer_adapter.TokenizerAdapter(tokenizer)
    )
    self.image_processor = image_processor

    self.with_loss_fn(dpo_loss_fn, has_aux=True)

    if self.algorithm == "orpo":
      self.with_gen_model_input_fn(
          lambda x: {
              "train_example": x,
              "algorithm": "orpo",  # pyrefly: ignore[bad-assignment]
              "lambda_orpo": self.dpo_config.lambda_orpo,
              "label_smoothing": self.dpo_config.label_smoothing,
              "enable_prompt_loss_orpo": (
                  self.dpo_config.enable_prompt_loss_orpo
              ),
              "average_log_prob_orpo": self.dpo_config.average_log_prob_orpo,
          }
      )
      self.gen_model_input_fn = lambda x: {
          "train_example": x,
          "algorithm": "orpo",
          "lambda_orpo": self.dpo_config.lambda_orpo,
          "label_smoothing": self.dpo_config.label_smoothing,
          "enable_prompt_loss_orpo": self.dpo_config.enable_prompt_loss_orpo,
          "average_log_prob_orpo": self.dpo_config.average_log_prob_orpo,
      }
    else:
      self.with_gen_model_input_fn(
          lambda x: {
              "train_example": x,
              "algorithm": "dpo",  # pyrefly: ignore[bad-assignment]
              "beta": self.dpo_config.beta,
              "label_smoothing": self.dpo_config.label_smoothing,
              "enable_prompt_loss_orpo": False,
              "average_log_prob_orpo": False,
          }
      )
      self.gen_model_input_fn = lambda x: {
          "train_example": x,
          "algorithm": "dpo",
          "beta": self.dpo_config.beta,
          "label_smoothing": self.dpo_config.label_smoothing,
          "enable_prompt_loss_orpo": False,
          "average_log_prob_orpo": False,
      }

    self._has_aux = True

    # If reference model is not provided, we don't use it in the loss term.
    self._ref_model_exists = ref_model is not None

    self._aux_metrics_to_log = {
        "rewards/chosen": np.mean,
        "rewards/rejected": np.mean,
        "rewards/margin": np.mean,
        "rewards/accuracy": np.mean,
        "log_probs/chosen": np.mean,
        "log_probs/rejected": np.mean,
    }

    if self.algorithm == "orpo":
      self._aux_metrics_to_log["odds_ratio"] = np.mean

  @override
  def _prepare_inputs(
      self,
      training_input: dict[str, Any] | DataInput | TrainingInput,
  ) -> Any:
    if isinstance(training_input, dict):
      training_input = _preprocess_dict(training_input)

    # If the inputs are list of strings, let's tokenise them and pad them.
    if isinstance(training_input, DataInput):
      if self.tokenizer is None:
        raise ValueError(
            "Tokenizer must be provided if training input is not tokenized."
        )

      max_prompt_length = self.dpo_config.max_prompt_length
      max_response_length = self.dpo_config.max_response_length
      if (
          self.dpo_config.max_prompt_length is None
          or self.dpo_config.max_response_length is None
      ):
        raise ValueError(
            "max_prompt_length and max_response_length must be provided if "
            "training input is not tokenized. Received: "
            f"max_prompt_length={max_prompt_length}, "
            f"max_response_length={max_response_length}."
        )

      training_input = process_dpo_record(
          record={
              "prompts": training_input.prompts,
              "images": training_input.images,  # pyrefly: ignore[bad-assignment]
              "chosen_responses": training_input.chosen_responses,
              "rejected_responses": training_input.rejected_responses,
          },
          tokenizer=self.tokenizer,
          max_prompt_length=self.dpo_config.max_prompt_length,
          max_response_length=self.dpo_config.max_response_length,
          image_processor=self.image_processor,
      )

    # Concatenate chosen and rejected IDs so we can do a forward pass together.
    prompt_ids = jnp.concatenate(
        [training_input.prompt_ids, training_input.prompt_ids], axis=0
    )
    prompt_mask = jnp.concatenate(
        [training_input.prompt_mask, training_input.prompt_mask], axis=0
    )
    completion_ids = jnp.concatenate(
        [training_input.chosen_ids, training_input.rejected_ids], axis=0
    )
    completion_mask = jnp.concatenate(
        [training_input.chosen_mask, training_input.rejected_mask], axis=0
    )
    input_ids = jnp.concat([prompt_ids, completion_ids], axis=1)

    # Compute positions, attention mask, etc., to be fed to the model.
    mask = jnp.concat([prompt_mask, completion_mask], axis=1)

    # Duplicate images as well (for multimodal inputs only).
    images = training_input.images
    if images is not None:
      images = jnp.concatenate([images, images], axis=0)

    if hasattr(self.model, "get_attention_mask"):
      attention_mask = self.model.get_attention_mask(
          input_ids, inputs_mask=mask
      )
    else:
      attention_mask = common.make_causal_attn_mask(mask)

    logits_to_keep = completion_ids.shape[1]
    positions = common.build_positions_from_mask(mask)

    # Compute the log probabilities for the chosen and rejected tokens.
    ref_chosen_logps = None
    ref_rejected_logps = None
    if self._ref_model_exists:
      ref_chosen_logps, ref_rejected_logps, _ = compute_logps(
          self.ref_model,
          input_ids,
          positions,
          attention_mask,
          logits_to_keep,
          completion_mask,
          images=images,
      )
    return TrainExample(
        input_ids=input_ids,
        positions=positions,
        attention_mask=attention_mask,
        ref_chosen_logps=ref_chosen_logps,
        ref_rejected_logps=ref_rejected_logps,
        completion_mask=completion_mask,
        logits_to_keep=logits_to_keep,
        images=images,
        full_mask=mask,
    )

  @override
  def _post_process_train_step(self, aux: Any) -> None:
    assert self._buffered_train_metrics is not None
    for metric_name, op in self._aux_metrics_to_log.items():
      if metric_name not in self._buffered_train_metrics.additional_metrics:
        self._buffered_train_metrics.additional_metrics[metric_name] = (
            [aux[metric_name]],
            op,
        )
      else:
        self._buffered_train_metrics.additional_metrics[metric_name][0].append(
            aux[metric_name]
        )

  @override
  def _post_process_eval_step(self, aux: Any) -> None:
    assert self._buffered_eval_metrics is not None
    for metric_name, op in self._aux_metrics_to_log.items():
      if metric_name not in self._buffered_eval_metrics.additional_metrics:
        self._buffered_eval_metrics.additional_metrics[metric_name] = (
            [aux[metric_name]],
            op,
        )
      else:
        self._buffered_eval_metrics.additional_metrics[metric_name][0].append(
            aux[metric_name]
        )


def dpo_loss_fn(
    model: nnx.Module,
    train_example: TrainExample,
    algorithm: str = "dpo",
    beta: float = 0.1,
    lambda_orpo: float = 0.1,
    label_smoothing: float = 0.0,
    enable_prompt_loss_orpo: bool = False,
    average_log_prob_orpo: bool = False,
) -> sft_utils.LossOutput:
  """DPO/ORPO loss function.

  Args:
    model: The model to compute loss for.
    train_example: Training example containing input_ids, masks, etc.
    algorithm: "dpo" or "orpo".
    beta: Weight for KL penalty (DPO only).
    lambda_orpo: Weight for preference loss (ORPO only).
    label_smoothing: Label smoothing factor.
    enable_prompt_loss_orpo: Whether to compute NLL loss over prompt + completion.
    average_log_prob_orpo: Whether to use length-averaged log probabilities.

  Returns:
    A tuple of (loss, auxiliary_metrics_dict).
  """
  # prompt_chosen_logps is logp for the prompt + completion (when enable_prompt_loss_orpo=True)
  chosen_logps, rejected_logps, prompt_chosen_logps = compute_logps(
      model,
      train_example.input_ids,
      train_example.positions,
      train_example.attention_mask,
      train_example.logits_to_keep,
      train_example.completion_mask,
      images=train_example.images,
      enable_prompt_loss_orpo=enable_prompt_loss_orpo,
      full_mask=train_example.full_mask,
  )

  if algorithm == "orpo":
    # ORPO loss = L_SFT + λ * L_OR
    # Paper: https://arxiv.org/abs/2403.07691

    batch_size = train_example.completion_mask.shape[0] // 2

    if average_log_prob_orpo:
      chosen_mask = train_example.completion_mask[:batch_size]
      chosen_lengths = jnp.maximum(chosen_mask.sum(axis=-1), 1.0)

      rejected_mask = train_example.completion_mask[batch_size:]
      rejected_lengths = jnp.maximum(rejected_mask.sum(axis=-1), 1.0)

      chosen_logps = chosen_logps / chosen_lengths
      rejected_logps = rejected_logps / rejected_lengths

    # L_SFT = -(1/|y_w|) * Σ log P (Paper Equation 2)
    # SFT log probs (can include prompt)
    if enable_prompt_loss_orpo:
      if average_log_prob_orpo:
        chosen_full_mask = _sft_target_mask(
            train_example.full_mask[:batch_size]
            if train_example.full_mask is not None
            else None
        )
        chosen_sft_lengths = jnp.maximum(chosen_full_mask.sum(axis=-1), 1.0)
        sft_loss = -prompt_chosen_logps / chosen_sft_lengths
      else:
        sft_loss = -prompt_chosen_logps
    else:
      sft_loss = -chosen_logps
    # Clip to prevent log1p(-exp(0)) -> log1p(-1) -> log(0) -> -inf/NaN
    # when average log probabilities are extremely close to 0.0.
    eps = 1e-7
    chosen_logps = jnp.minimum(chosen_logps, -eps)
    rejected_logps = jnp.minimum(rejected_logps, -eps)

    # L_OR: Odds ratio preference loss
    # Following HuggingFace TRL implementation exactly (Eqs. 4 and 7 from paper)
    # Using length-averaged log probabilities.
    log_odds = (chosen_logps - rejected_logps) - (
        jnp.log1p(-jnp.exp(chosen_logps)) - jnp.log1p(-jnp.exp(rejected_logps))
    )

    # Apply label smoothing to odds ratio loss
    or_loss = -(
        jax.nn.log_sigmoid(log_odds) * (1 - label_smoothing)
        + jax.nn.log_sigmoid(-log_odds) * label_smoothing
    )

    # Combined ORPO loss: L_ORPO = L_SFT + λ * L_OR
    total_loss = sft_loss + lambda_orpo * or_loss

    # Compute rewards for logging (matching HuggingFace TRL implementation)
    chosen_rewards = lambda_orpo * chosen_logps
    rejected_rewards = lambda_orpo * rejected_logps

    # Compute odds ratio for logging
    odds_ratio = jnp.exp(log_odds)

    denominator = jnp.array(batch_size, dtype=jnp.float32)
    aux = {
        "rewards/chosen": sft_utils.WeightedMetric(
            chosen_rewards.sum(), denominator, min_denom=1.0
        ),
        "rewards/rejected": sft_utils.WeightedMetric(
            rejected_rewards.sum(), denominator, min_denom=1.0
        ),
        "rewards/margin": sft_utils.WeightedMetric(
            (chosen_rewards - rejected_rewards).sum(),
            denominator,
            min_denom=1.0,
        ),
        "rewards/accuracy": sft_utils.WeightedMetric(
            (chosen_rewards > rejected_rewards).sum(),
            denominator,
            min_denom=1.0,
        ),
        "log_probs/chosen": sft_utils.WeightedMetric(
            chosen_logps.sum(), denominator, min_denom=1.0
        ),
        "log_probs/rejected": sft_utils.WeightedMetric(
            rejected_logps.sum(), denominator, min_denom=1.0
        ),
        "odds_ratio": sft_utils.WeightedMetric(
            odds_ratio.sum(), denominator, min_denom=1.0
        ),
        "sft_loss": sft_utils.WeightedMetric(
            sft_loss.sum(), denominator, min_denom=1.0
        ),
        "or_loss": sft_utils.WeightedMetric(
            or_loss.sum(), denominator, min_denom=1.0
        ),
    }

    return sft_utils.LossOutput(
        primary_loss=sft_utils.WeightedMetric(
            total_loss.sum(), denominator, min_denom=1.0
        ),
        aux_metrics=aux,
    )
  else:
    # DPO loss
    chosen_log_ratio = chosen_logps
    if train_example.ref_chosen_logps is not None:
      chosen_log_ratio = chosen_log_ratio - train_example.ref_chosen_logps
    rejected_log_ratio = rejected_logps
    if train_example.ref_rejected_logps is not None:
      rejected_log_ratio = rejected_log_ratio - train_example.ref_rejected_logps
    delta = chosen_log_ratio - rejected_log_ratio
    losses = -(
        jax.nn.log_sigmoid(beta * delta) * (1 - label_smoothing)
        + jax.nn.log_sigmoid(-beta * delta) * label_smoothing
    )

    # Compute rewards.
    chosen_rewards = beta * chosen_log_ratio
    rejected_rewards = beta * rejected_log_ratio

    batch_size = train_example.completion_mask.shape[0] // 2
    denominator = jnp.array(batch_size, dtype=jnp.float32)
    aux = {
        "rewards/chosen": sft_utils.WeightedMetric(
            chosen_rewards.sum(), denominator, min_denom=1.0
        ),
        "rewards/rejected": sft_utils.WeightedMetric(
            rejected_rewards.sum(), denominator, min_denom=1.0
        ),
        "rewards/margin": sft_utils.WeightedMetric(
            (chosen_rewards - rejected_rewards).sum(),
            denominator,
            min_denom=1.0,
        ),
        "rewards/accuracy": sft_utils.WeightedMetric(
            (chosen_rewards > rejected_rewards).sum(),
            denominator,
            min_denom=1.0,
        ),
        "log_probs/chosen": sft_utils.WeightedMetric(
            chosen_logps.sum(), denominator, min_denom=1.0
        ),
        "log_probs/rejected": sft_utils.WeightedMetric(
            rejected_logps.sum(), denominator, min_denom=1.0
        ),
    }

    return sft_utils.LossOutput(
        primary_loss=sft_utils.WeightedMetric(
            losses.sum(), denominator, min_denom=1.0
        ),
        aux_metrics=aux,
    )


def _generate_ids_and_masks(
    input_strings: list[str],
    tokenizer: Any,
    max_length: int,
    left_pad: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Generates ids and masks for a list of strings."""
  tokens = [_tokenize(x, tokenizer) for x in input_strings]
  all_input_ids = jnp.array([
      common.pad_to_length(
          x[:max_length],
          target_length=max_length,
          pad_value=tokenizer.pad_id(),
          left=left_pad,
          axis=-1,
      )
      for x in tokens
  ])
  # generate masks
  all_input_mask = (all_input_ids != tokenizer.pad_id()).astype("int32")
  return all_input_ids, all_input_mask


def _tokenize(input_string: str, tokenizer: Any) -> jax.Array:
  """Tokenizes the input string."""
  input_ids = tokenizer.encode(input_string)
  bos_tok = [tokenizer.bos_id()] if tokenizer.bos_id() else []
  input_ids = jnp.array(
      tokenizer.dedup_bos_ids(bos_tok + input_ids), dtype=jnp.int32
  )
  return input_ids


def _preprocess_dict(
    training_input: dict[str, Any],
) -> DataInput | TrainingInput:
  """Wraps input dict with either DataInput or TrainingInput."""

  data_input_fields = [field.name for field in dataclasses.fields(DataInput)]
  tokenized_input_fields = [
      field.name for field in dataclasses.fields(TrainingInput)
  ]

  # If the dict contains tokenized fields, we should wrap it with TrainingInput.
  if all(
      field in training_input
      for field in tokenized_input_fields
      if field != "images"
  ):
    return TrainingInput(**{  # pyrefly: ignore[bad-argument-type]
        field: training_input.get(field, None)
        for field in tokenized_input_fields
    })
  elif all(
      field in training_input
      for field in data_input_fields
      if field != "images"
  ):
    return DataInput(**{  # pyrefly: ignore[bad-argument-type]
        field: training_input.get(field, None) for field in data_input_fields
    })
  else:
    raise ValueError(
        "Training input must contain either tokenized fields "
        f"({tokenized_input_fields}) or raw string fields "
        f"({data_input_fields}). Received: {training_input.keys()}."
    )


def process_dpo_record(
    record: dict[str, str | list[str] | RawImageType],
    tokenizer: Any,
    max_prompt_length: int,
    max_response_length: int,
    *,
    image_processor: Any = None,
) -> TrainingInput:
  """Processes and tokenizes a single record for DPO training.

  This function takes a dictionary containing a prompt, a chosen response,
  and a rejected response. It tokenizes each text field and creates the
  corresponding attention masks.

  Note: We use a dictionary here, to make it easier to use on any Grain dataset
  with `.map`.

  Args:
      record: A dictionary, containing "prompts", "images", "chosen_responses",
        "rejected_responses" as keys. For text fields, the values can be a
        single string, or a list of strings. For `"images"`, the fields can be a
        path (str), a NumPy array, list of paths, list of arrays, list of lists
        of paths/arrays, or just None.
      tokenizer: The tokenizer or processor to use for converting text into
        token IDs.
      max_prompt_length: The maximum length for the tokenized prompts. Any
        sequence longer than this will be truncated.
      max_response_length: The maximum length for the tokenized responses. Any
        sequence longer than this will be truncated.

  Returns:
      A `TrainingInput` object.
  """

  prompts = record["prompts"]
  images = record.get("images", None)
  chosen_responses = record["chosen_responses"]
  rejected_responses = record["rejected_responses"]

  unbatched = isinstance(prompts, (str, dict))

  if unbatched:
    prompts = [prompts]
  if isinstance(chosen_responses, str):
    chosen_responses = [chosen_responses]
  if isinstance(rejected_responses, str):
    rejected_responses = [rejected_responses]

  # Only prompt is left padded, others are right padded.
  prompt_ids, prompt_mask = _generate_ids_and_masks(
      prompts,  # pyrefly: ignore[bad-argument-type]
      tokenizer,
      max_prompt_length,
      left_pad=True,
  )
  chosen_ids, chosen_mask = _generate_ids_and_masks(
      chosen_responses, tokenizer, max_response_length, left_pad=False  # pyrefly: ignore[bad-argument-type]
  )
  rejected_ids, rejected_mask = _generate_ids_and_masks(
      rejected_responses, tokenizer, max_response_length, left_pad=False  # pyrefly: ignore[bad-argument-type]
  )
  if images is not None:
    if image_processor is None:
      warnings.warn(
          "`image_processor` was not provided. Images are expected to be "
          "preprocessed (resized, normalized, etc.)."
      )
    else:
      images = jnp.array(image_processor(images))

  if unbatched:
    prompt_ids = jnp.squeeze(prompt_ids, axis=0)
    chosen_ids = jnp.squeeze(chosen_ids, axis=0)
    rejected_ids = jnp.squeeze(rejected_ids, axis=0)
    prompt_mask = jnp.squeeze(prompt_mask, axis=0)
    chosen_mask = jnp.squeeze(chosen_mask, axis=0)
    rejected_mask = jnp.squeeze(rejected_mask, axis=0)
    if images is not None:
      images = jnp.squeeze(images, axis=0)  # pyrefly: ignore[bad-argument-type]

  return TrainingInput(
      prompt_ids=prompt_ids,
      prompt_mask=prompt_mask,
      chosen_ids=chosen_ids,
      chosen_mask=chosen_mask,
      rejected_ids=rejected_ids,
      rejected_mask=rejected_mask,
      images=images,  # pyrefly: ignore[bad-argument-type]
  )


DpoTrainingConfig = DPOTrainingConfig
DpoTrainer = DPOTrainer

# ORPO aliases
ORPOTrainingConfig = DPOTrainingConfig
ORPOTrainer = DPOTrainer
OrpoTrainingConfig = DPOTrainingConfig
OrpoTrainer = DPOTrainer
