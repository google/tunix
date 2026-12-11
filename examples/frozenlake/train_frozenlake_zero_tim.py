"""Agentic FrozenLake GRPO recipe for the Zero-TIM three-party check.

Supports both dense (`--model_preset qwen3_0p6b`, pure TP) and MoE
(`--model_preset qwen3_30b_a3b`, TP attention + full-mesh EP experts over
`(fsdp, tp)`) models using the continuous batching engine
(``rollout_engine='vanilla_v2'``) in Zero-TIM mode and the Zero-TIM model
``Qwen3Canon`` (batch-invariant, fixed-reduction-order kernels on both the
sampler and the learner). The run measures whether three log-probabilities of
the same sampled token are the same bits:

  A  the sampler's logprob (the engine's ``return_logprobs``),
  B  the learner's re-score of the token with the anchor weights
     (``trainer_per_token_logps``), and
  C  the training step's logprob (the forward of the fwd+bwd program).

``sampler_trainer/logp_diff_max`` and ``sampler_trainer/exact_frac`` compare A
with B; ``train_vs_old/logp_diff_max`` and ``train_vs_old/exact_frac`` compare
B with C (B is ``old_per_token_logps`` because ``sampler_is`` is on, and the
mini batch is smaller than the batch so B is materialized). The first mini
batch of every global step runs C with the anchor weights, so its ``train_vs_old``
diff is the Zero-TIM axis; the later mini batches run C with updated weights.

``--model stock`` runs the stock ``Qwen3`` on the same engine as the control
(non-zero diffs expected). Derived from ``train_frozenlake_qwen3.py``; the
hyperparameters default to a short smoke run.
"""

import argparse
import json
import logging
import math
import os
import sys
import time

from absl import logging as absl_logging
from flax import nnx
import grain
import jax
from jax import numpy as jnp
import numpy as np
import optax

# ====== Logging Configuration ======
absl_logging.use_python_logging()
logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)
logging.getLogger().setLevel(logging.INFO)
logging.getLogger("absl").setLevel(logging.INFO)
absl_logging.set_verbosity(absl_logging.INFO)
absl_logging.set_stderrthreshold("info")
print("Logging configured at INFO level.")

import datasets as datasets_lib
import fsspec
import pandas as pd
import transformers
from tunix.cli.utils import data as data_lib
from tunix.experimental.zero_tim_kernel.bench.qwen3 import qwen3_model_canon as qwen3_canon
from tunix.experimental.zero_tim_kernel.moe import dispatch as moe_dispatch
from tunix.models import safetensors_loader
from tunix.models.qwen3 import model as model_lib
from tunix.models.qwen3 import params as params_lib
from tunix.oss import utils as oss_utils
from examples.frozenlake.agent import FrozenLakeAgent
from examples.frozenlake.env import FrozenLakeEnv
from tunix.perf import metrics as perf_metrics
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl.agentic.agentic_grpo_learner import GRPOConfig, GRPOLearner
from tunix.rl.agentic.parser.chat_template_parser import parser
from tunix.rl.rollout import base_rollout
from tunix.sft import metrics_logger
from tunix.sft import utils as sft_utils

try:
  from google.cloud import storage  # noqa: F401  (ensures gcsfs deps load on GCS)
except Exception:  # pylint: disable=broad-exception-caught
  pass

if "proxy" in os.getenv("JAX_PLATFORMS", ""):
  if os.getenv("ROLLOUT_ENGINE", "vanilla_v2") == "vllm":
    # Import `tpu_inference` before any JAX operations so its Pathways init
    # runs `pathwaysutils.initialize()` and eagerly resolves vLLM's TPU platform.
    import tpu_inference  # pylint: disable=g-import-not-at-top,unused-import

    print("tpu_inference Pathways initialization succeeded.")
  else:
    import pathwaysutils  # pylint: disable=g-import-not-at-top

    pathwaysutils.initialize()
    print("pathwaysutils.initialize() succeeded.")

print("jax devices: ", jax.devices())


def _str2bool(value: str) -> bool:
  if isinstance(value, bool):
    return value
  if value.lower() in ("1", "true", "yes", "y", "on"):
    return True
  if value.lower() in ("0", "false", "no", "n", "off"):
    return False
  raise argparse.ArgumentTypeError(f"Expected a boolean, got {value!r}.")


arg_parser = argparse.ArgumentParser(
    description=(
        "FrozenLake GRPO on Qwen3 (dense or MoE): Zero-TIM three-party"
        " logprob check."
    )
)
arg_parser.add_argument(
    "--model_preset",
    type=str,
    default="qwen3_0p6b",
    choices=["qwen3_0p6b", "qwen3_30b_a3b"],
    help="Model architecture preset ('qwen3_0p6b' dense or 'qwen3_30b_a3b' MoE).",
)
arg_parser.add_argument(
    "--moe_recv_capacity_factor",
    type=float,
    default=4.0,
    help=(
        "Expert-parallel receive capacity headroom factor for MoE dispatch"
        " (<= 0 uses worst-case capacity)."
    ),
)
arg_parser.add_argument(
    "--model",
    type=str,
    default="zero_tim",
    choices=["zero_tim", "stock"],
    help="'zero_tim' (Qwen3Canon + Zero-TIM engine) or 'stock' (the control).",
)
arg_parser.add_argument(
    "--num_chips",
    type=int,
    default=4,
    help="Devices of the shared mesh.",
)
arg_parser.add_argument(
    "--fsdp",
    type=int,
    default=1,
    help=(
        "Size of the 'fsdp' mesh axis; the 'tp' axis is num_chips / fsdp. The"
        " engine runs one data parallel group per fsdp coordinate."
    ),
)
# Effective on-policy batch is `batch_size * num_generations` per global step.
# `mini_batch_size < batch_size` keeps the learner's re-score (B) a separate
# program from the training step (C), see the module docstring.
arg_parser.add_argument("--batch_size", type=int, default=4)
arg_parser.add_argument("--mini_batch_size", type=int, default=2)
arg_parser.add_argument("--train_micro_batch_size", type=int, default=2)
arg_parser.add_argument("--compute_logps_micro_batch_size", type=int, default=2)
arg_parser.add_argument("--learning_rate", type=float, default=1e-6)
arg_parser.add_argument("--b1", type=float, default=0.9)
arg_parser.add_argument("--b2", type=float, default=0.95)
arg_parser.add_argument("--weight_decay", type=float, default=0.0)
arg_parser.add_argument("--num_batches", type=int, default=3)
arg_parser.add_argument("--num_epochs", type=int, default=1)
arg_parser.add_argument("--num_generations", type=int, default=4)
arg_parser.add_argument("--beta", type=float, default=0.0)
arg_parser.add_argument("--epsilon", type=float, default=0.003)
arg_parser.add_argument("--epsilon_high", type=float, default=0.005)
arg_parser.add_argument(
    "--loss_algo",
    type=str,
    default="gspo-token",
    help="'grpo' (per-token PPO) or 'gspo-token' (sequence-mean IS).",
)
arg_parser.add_argument("--max_prompt_length", type=int, default=1024)
arg_parser.add_argument("--max_response_length", type=int, default=256)
# Temperature 0.7 (the recipe's value): Zero-TIM must hold at the variance the
# recipe actually samples with. The division by the temperature is the same
# traced f32 division on the sampler and the learner.
arg_parser.add_argument("--temperature", type=float, default=0.7)
# No top_p / top_k filter at rollout time: the learner re-scores over the full
# vocabulary, so a filtered sampler distribution would bias the comparison.
arg_parser.add_argument("--top_p", type=float, default=1.0)
arg_parser.add_argument(
    "--top_k", type=int, default=0, help="0 disables top-k (engine: None)."
)
arg_parser.add_argument("--max_concurrency", type=int, default=16)
arg_parser.add_argument("--shuffle_data", type=bool, default=True)
arg_parser.add_argument("--seed", type=int, default=42)
arg_parser.add_argument(
    "--loss_agg_mode", type=str, default="sequence-mean-token-mean"
)
arg_parser.add_argument("--kl_loss_mode", type=str, default="low_var_kl")
arg_parser.add_argument(
    "--advantage_estimator",
    type=str,
    default="rloo",
    help="'grpo' (z-score) or 'rloo' (leave-one-out baseline).",
)
arg_parser.add_argument(
    "--sampler_is",
    type=str,
    default="token",
    choices=["token", "none"],
    help=(
        "Per-token truncated importance sampling mode ('token' or 'none' to"
        " disable and use rollout_logprobs directly as old_per_token_logps)."
    ),
)
arg_parser.add_argument(
    "--remat",
    type=_str2bool,
    default=False,
    help="Gradient checkpointing on the decoder blocks.",
)
# ----- Continuous batching engine (`vanilla_v2`) -----
# Server mode runs the engine on a background loop, so the concurrent agentic
# turns share continuous batches (mixed prefill + decode rows): the setting
# the Zero-TIM call-site controls exist for. Off, every turn runs alone under
# a lock (batch of one sequence).
arg_parser.add_argument("--server_mode", type=_str2bool, default=True)
arg_parser.add_argument("--max_num_seqs", type=int, default=32)
# A multiple of the Zero-TIM 256-token bucket. Every distinct token-buffer
# size compiles its own engine step, so a small budget keeps the number of
# programs (and compile time) down for the smoke run.
arg_parser.add_argument("--max_num_batched_tokens", type=int, default=1024)
arg_parser.add_argument("--chunked_prefill_length", type=int, default=512)
arg_parser.add_argument("--rollout_hbm_utilization", type=float, default=0.2)
arg_parser.add_argument("--kv_cache_page_size", type=int, default=128)
# Off for the first runs: every turn prefills its whole prompt, so the
# comparison does not depend on page sharing between requests.
arg_parser.add_argument(
    "--enable_prefix_caching", type=_str2bool, default=False
)
args, _ = arg_parser.parse_known_args()

MODEL_KIND = args.model
ZERO_TIM = MODEL_KIND == "zero_tim"
TRAIN_FRACTION = 1.0
SEED = args.seed

# ====== Sharding ======
# Single shared mesh across actor / reference / rollout. Pure tensor-parallel
# by default (fsdp=1): the Zero-TIM kernels shard over 'tp' only and keep the
# residual stream replicated, so an 'fsdp' axis adds data-parallel engine
# groups and trainer data sharding without changing the kernels' programs.
if args.num_chips % args.fsdp:
  raise ValueError("--num_chips must be a multiple of --fsdp.")
SHARED_MESH_SHAPE = (args.fsdp, args.num_chips // args.fsdp)
SHARED_MESH_AXIS_NAMES = ("fsdp", "tp")

# ====== Rollout ======
ROLLOUT_ENGINE = os.getenv("ROLLOUT_ENGINE", "vanilla_v2")

# ====== GRPO ======
MAX_PROMPT_LENGTH = args.max_prompt_length
MAX_RESPONSE_LENGTH = args.max_response_length
TEMPERATURE = args.temperature
TOP_P = args.top_p
# For vLLM, pass `0` explicitly so `SamplingParams` overrides Qwen3's
# `generation_config.json` (`top_k=20`). For `vanilla_v2`, pass `None`.
TOP_K = (
    args.top_k
    if ROLLOUT_ENGINE == "vllm"
    else (None if args.top_k <= 0 else args.top_k)
)
NUM_GENERATIONS = args.num_generations

NUM_ITERATIONS = 1
BETA = args.beta
EPSILON = args.epsilon
EPSILON_HIGH = args.epsilon_high

# ====== Training ======
ENABLE_REMAT = args.remat
# Stock control only: splash attention on the trainer forward path.
ENABLE_FLASH_ATTENTION = not ZERO_TIM
BATCH_SIZE = args.batch_size
MINI_BATCH_SIZE = args.mini_batch_size
NUM_BATCHES = args.num_batches
NUM_TEST_BATCHES = 1
EVAL_EVERY_N_STEPS = 10**9  # no held-out eval in the smoke run
NUM_EPOCHS = args.num_epochs
MAX_STEPS = int(NUM_BATCHES * NUM_ITERATIONS * TRAIN_FRACTION * NUM_EPOCHS)

MAX_CONCURRENCY = args.max_concurrency
OFF_POLICY_STEPS = 0
MODEL_DTYPE = jnp.bfloat16

LEARNING_RATE = args.learning_rate
B1 = args.b1
B2 = args.b2
WEIGHT_DECAY = args.weight_decay
WARMUP_STEPS = 0
MAX_GRAD_NORM = 100.0

# ====== Checkpoint saving ======
SAVE_INTERVAL_STEPS = 10**9  # effectively disabled
MAX_TO_KEEP = 1

# ====== Paths & Model Preset ======
_MODEL_PRESETS = {
    "qwen3_0p6b": (
        "Qwen/Qwen3-0.6B",
        "/tmp/models/Qwen3-0.6B",
        model_lib.ModelConfig.qwen3_0p6b,
    ),
    "qwen3_30b_a3b": (
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "/tmp/models/Qwen3-30B-A3B-Instruct-2507",
        model_lib.ModelConfig.qwen3_30b_a3b,
    ),
}
MODEL_VERSION, _DEFAULT_MODEL_DIR, _CONFIG_FACTORY = _MODEL_PRESETS[
    args.model_preset
]
IS_MOE = args.model_preset == "qwen3_30b_a3b"
MODEL_DOWNLOAD_DIR = os.getenv("FROZENLAKE_MODEL_DIR", _DEFAULT_MODEL_DIR)
TOKENIZER_DIR = os.getenv("FROZENLAKE_TOKENIZER_DIR", "")
DATA_DIR = os.getenv("FROZENLAKE_DATA_DIR", "/tmp/data/frozenlake")
OUTPUT_DIR = os.getenv(
    "FROZENLAKE_OUTPUT_DIR",
    f"/tmp/tunix-frozenlake-zero-tim/{args.model_preset}_{MODEL_KIND}",
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

if IS_MOE and ZERO_TIM:
  moe_dispatch.RECV_CAPACITY_FACTOR = (
      None
      if args.moe_recv_capacity_factor <= 0
      else args.moe_recv_capacity_factor
  )
  absl_logging.info(
      "MoE Zero-TIM: RECV_CAPACITY_FACTOR=%s",
      moe_dispatch.RECV_CAPACITY_FACTOR,
  )

CKPT_DIR = None
TB_LOG_DIR = os.path.join(OUTPUT_DIR, "tb")
METRICS_JSONL = os.path.join(OUTPUT_DIR, "metrics.jsonl")

if ROLLOUT_ENGINE not in ("vanilla_v2", "vllm"):
  raise ValueError(
      "This recipe supports ROLLOUT_ENGINE='vanilla_v2' or 'vllm';"
      f" got {ROLLOUT_ENGINE!r}."
  )
if ROLLOUT_ENGINE == "vanilla_v2" and ZERO_TIM and args.max_num_batched_tokens % 256:
  raise ValueError("--max_num_batched_tokens must be a multiple of 256.")
if ROLLOUT_ENGINE == "vllm" and ZERO_TIM:
  os.environ.setdefault("ZERO_TIM", "1")
  os.environ.setdefault("MODEL_IMPL_TYPE", "flax_nnx")
  from tpu_inference import envs as tpu_inference_envs

  if not getattr(tpu_inference_envs, "ZERO_TIM", False):
    raise RuntimeError(
        "ROLLOUT_ENGINE=vllm with --model zero_tim requires tpu-inference with"
        " ZERO_TIM=1 enabled (tpu_inference.envs.ZERO_TIM must be True)."
    )
  absl_logging.info(
      "vLLM-TPU Zero-TIM active: ZERO_TIM=%s MODEL_IMPL_TYPE=%s XLA_FLAGS=%r",
      tpu_inference_envs.ZERO_TIM,
      tpu_inference_envs.MODEL_IMPL_TYPE,
      os.environ.get("XLA_FLAGS", ""),
  )


# ====== Build the single shared mesh ======
if jax.device_count() < math.prod(SHARED_MESH_SHAPE):
  raise ValueError(
      f"Expected at least {math.prod(SHARED_MESH_SHAPE)} devices for mesh "
      f"{SHARED_MESH_SHAPE}, got {jax.device_count()}."
  )

shared_device_list = jax._src.mesh_utils.create_device_mesh(  # pylint: disable=protected-access
    SHARED_MESH_SHAPE, jax.devices()[: math.prod(SHARED_MESH_SHAPE)]
)
shared_mesh = jax.sharding.Mesh(
    shared_device_list,
    axis_names=SHARED_MESH_AXIS_NAMES,
    axis_types=(jax.sharding.AxisType.Auto,) * len(SHARED_MESH_SHAPE),
)
print(f"shared_mesh.devices.shape={shared_mesh.devices.shape}")


# ====== Metrics sink ======
# Every scalar the trainer logs (`jax.monitoring.record_scalar`) also goes to
# a JSONL file, and the Zero-TIM agreement metrics to the console.
_ZERO_TIM_METRIC_KEYS = (
    "sampler_trainer/",
    "train_vs_old/",
    "is_ratio/",
    "perf/",
)
_metrics_file = open(METRICS_JSONL, "a")  # pylint: disable=consider-using-with


def _record_scalar(name: str, value, **kwargs) -> None:
  if name.startswith("/"):  # JAX's own telemetry (`/jax/...`).
    return
  try:
    scalar = float(np.asarray(value).reshape(()))
  except Exception:  # pylint: disable=broad-exception-caught
    return
  step = kwargs.get("step")
  _metrics_file.write(
      json.dumps({"name": name, "value": scalar, "step": step, "t": time.time()})
      + "\n"
  )
  _metrics_file.flush()
  if any(key in name for key in _ZERO_TIM_METRIC_KEYS):
    absl_logging.info("[zero-tim-metric] step=%s %s=%.9g", step, name, scalar)


jax.monitoring.register_scalar_listener(_record_scalar)

# ====== Data ======
Dataset = datasets_lib.Dataset
AutoTokenizer = transformers.AutoTokenizer

TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train.parquet")
TEST_DATA_PATH = os.path.join(DATA_DIR, "test.parquet")


def create_datasets(
    train_ds_path: str = TRAIN_DATA_PATH,
    test_ds_path: str = TEST_DATA_PATH,
):
  with fsspec.open(train_ds_path, "rb") as train_f, fsspec.open(
      test_ds_path, "rb"
  ) as test_f:
    train_df = pd.read_parquet(train_f)
    test_df = pd.read_parquet(test_f)

  train_ds = Dataset.from_pandas(train_df)
  test_ds = Dataset.from_pandas(test_df)
  if args.shuffle_data:
    train_ds = train_ds.shuffle(SEED)
    test_ds = test_ds.shuffle(SEED)

  def process_item(item):
    item["prompts"] = ""
    return item

  train_ds = grain.MapDataset.source(train_ds).map(process_item)
  test_ds = grain.MapDataset.source(test_ds).map(process_item)
  return train_ds, test_ds


_tokenizer_src = (
    TOKENIZER_DIR
    if TOKENIZER_DIR
    else (
        MODEL_DOWNLOAD_DIR
        if (
            not MODEL_DOWNLOAD_DIR.startswith("gs://")
            and os.path.isfile(
                os.path.join(MODEL_DOWNLOAD_DIR, "tokenizer_config.json")
            )
        )
        else MODEL_VERSION
    )
)
tokenizer = AutoTokenizer.from_pretrained(_tokenizer_src)
# Disable Qwen3 thinking mode: the agent prompt already asks for step-by-step
# reasoning, and thinking exhausts the response budget before an action.
chat_parser = parser.QwenChatTemplateParser(tokenizer, enable_thinking=False)

train_dataset, test_dataset = create_datasets()
train_dataset, val_dataset = data_lib.post_init_dataset(
    train_dataset,
    tokenizer,
    batch_size=BATCH_SIZE,
    num_batches=NUM_BATCHES,
    max_prompt_length=MAX_PROMPT_LENGTH,
    fraction=TRAIN_FRACTION,
    num_epochs=NUM_EPOCHS,
)
test_dataset, _ = data_lib.post_init_dataset(
    test_dataset,
    tokenizer,
    batch_size=BATCH_SIZE,
    num_batches=NUM_TEST_BATCHES,
    max_prompt_length=MAX_PROMPT_LENGTH,
)

show_hbm_usage = sft_utils.show_hbm_usage
show_hbm_usage("Done with loading datasets")

# ====== Download + load model ======
if not MODEL_DOWNLOAD_DIR.startswith("gs://") and (
    not os.path.isdir(MODEL_DOWNLOAD_DIR)
    or not any(
        f.endswith(".safetensors") for f in os.listdir(MODEL_DOWNLOAD_DIR)
    )
):
  os.makedirs(MODEL_DOWNLOAD_DIR, exist_ok=True)
  oss_utils.hf_pipeline(MODEL_VERSION, MODEL_DOWNLOAD_DIR)

config = _CONFIG_FACTORY()
_hf_config_path = os.path.join(MODEL_DOWNLOAD_DIR, "config.json")
try:
  with fsspec.open(_hf_config_path, "r") as _cfg_f:
    _hf_cfg = json.load(_cfg_f)
  if "rope_theta" in _hf_cfg:
    config.rope_theta = int(_hf_cfg["rope_theta"])
    absl_logging.info(
        "Loaded rope_theta=%d from %s", config.rope_theta, _hf_config_path
    )
except FileNotFoundError:
  pass
if ENABLE_REMAT:
  config.remat_config = model_lib.RematConfig.DECODER
if ENABLE_FLASH_ATTENTION:
  config.use_flash_attention = True
  config.flash_attention_block_size = 256
config.dtype = jnp.bfloat16
if ZERO_TIM:
  if IS_MOE:
    config.shd_config = qwen3_canon.get_tp_ep_sharding_config(
        tp_axis="tp",
        ep_axes=("fsdp", "tp"),
        data_axis="fsdp",
    )
  else:
    # The bench's pure-TP sharding: TP-sharded weights and head / feature
    # activations, replicated residual stream (what the kernels' shard_maps
    # expect).
    config.shd_config = qwen3_canon.get_tp_sharding_config()


def _cast_model_params_on_device(
    model: nnx.Module, target_dtype: jnp.dtype
) -> nnx.Module:
  """Casts all nnx.Param arrays on device while preserving sharding."""
  graph_def, params, rest = nnx.split(model, nnx.Param, ...)
  out_shardings = jax.tree.map(lambda x: x.sharding, params)
  casted = jax.jit(
      lambda s: jax.tree.map(
          lambda x: x.astype(target_dtype) if x.dtype != target_dtype else x,
          s,
      ),
      out_shardings=out_shardings,
  )(params)
  jax.block_until_ready(casted)
  return nnx.merge(graph_def, casted, rest)


def load_model(dtype: jnp.dtype) -> nnx.Module:
  """Loads the HF safetensors into the recipe's model class on the mesh."""
  # For large MoE checkpoints stored in bf16, load native checkpoint dtype onto
  # TPU HBM and upcast to fp32 on device (IEEE-754 bf16->fp32 zero-extension is
  # bit-identical and halves host RAM and Pathways transfer bandwidth).
  load_dtype = None if (IS_MOE and dtype == jnp.float32) else dtype
  if not ZERO_TIM:
    model = params_lib.create_model_from_safe_tensors(
        MODEL_DOWNLOAD_DIR, config, shared_mesh, dtype=load_dtype
    )
  else:
    # `Qwen3Canon` derives its kernel tile contract from the active physical
    # mesh, so it must be built under `with jax.set_mesh(shared_mesh):`.
    with jax.set_mesh(shared_mesh):
      model = safetensors_loader.load_and_create_model(
          file_dir=MODEL_DOWNLOAD_DIR,
          model_class=qwen3_canon.Qwen3Canon,
          config=config,
          manifest=params_lib.build_from_hf_manifest(config),
          mesh=shared_mesh,
          dtype=load_dtype,
          model_class_kwargs=dict(
              canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
              # The learner's padded [B, T] batches run the sampler's ragged
              # program (same kernels, same call-site controls).
              ragged_learner_bridge=True,
          ),
      )
  if load_dtype is None and dtype is not None:
    with jax.set_mesh(shared_mesh):
      model = _cast_model_params_on_device(model, dtype)
  return model


# Actor storage is fp32: at LR=1e-6 bf16 storage would round every Adam update
# to zero. Forward compute is bf16 via `config.dtype`; the sampler shares the
# actor's parameters, so both sides cast the same fp32 weights to bf16.
qwen_actor = load_model(jnp.float32)
show_hbm_usage("after loading qwen_actor")
if ZERO_TIM:
  absl_logging.info(
      "Qwen3Canon contract: %s (tp=%d); canon_config=%s;"
      " ATTENTION_FWD=%s HARD_ROUNDING=%s",
      qwen_actor.contract.name,
      qwen_actor.contract.tp_size,
      qwen_actor.canon_config,
      qwen3_canon.canon_attention.ATTENTION_FWD,
      getattr(qwen3_canon, "HARD_ROUNDING", "unconditional"),
  )

# The reference is only read when the KL term is on.
qwen_ref = load_model(MODEL_DTYPE) if BETA != 0.0 else None
show_hbm_usage("after loading qwen_ref")
if (
    os.getenv("FROZENLAKE_DELETE_MODEL_DIR_AFTER_LOAD", "0") == "1"
    and not MODEL_DOWNLOAD_DIR.startswith("gs://")
    and os.path.isdir(MODEL_DOWNLOAD_DIR)
):
  for _fn in os.listdir(MODEL_DOWNLOAD_DIR):
    if _fn.endswith(".safetensors"):
      os.remove(os.path.join(MODEL_DOWNLOAD_DIR, _fn))
  absl_logging.info(
      "Removed local safetensors shards from %s after model load.",
      MODEL_DOWNLOAD_DIR,
  )

# ====== Checkpoint + metrics + optimizer ======
checkpointing_options = None

wandb_config = vars(args)
wandb_config.update({
    "WARMUP_STEPS": WARMUP_STEPS,
    "num_steps": MAX_STEPS,
    "rollout_engine": ROLLOUT_ENGINE,
    "model_id": MODEL_VERSION,
    "mesh_shape": SHARED_MESH_SHAPE,
})
metrics_logging_options = metrics_logger.MetricsLoggerOptions(
    log_dir=TB_LOG_DIR,
    project_name="tunix-frozenlake-zero-tim",
    flush_every_n_steps=1,
    backend_kwargs={"wandb": {"config": wandb_config}},
)

optimizer = optax.adamw(
    learning_rate=LEARNING_RATE,
    b1=B1,
    b2=B2,
    weight_decay=WEIGHT_DECAY,
)
if MAX_GRAD_NORM is not None:
  optimizer = optax.chain(
      optax.clip_by_global_norm(max_norm=MAX_GRAD_NORM),
      optimizer,
  )

# ====== Rollout + RL cluster ======
print("Shared mesh:", shared_mesh)

if ROLLOUT_ENGINE == "vllm":
  vllm_model_src = (
      MODEL_DOWNLOAD_DIR
      if (
          not MODEL_DOWNLOAD_DIR.startswith("gs://")
          and os.path.isfile(os.path.join(MODEL_DOWNLOAD_DIR, "config.json"))
      )
      else MODEL_VERSION
  )
  rollout_mapping_config = None
  if IS_MOE and ZERO_TIM:
    from tunix.experimental.zero_tim_kernel.integrations.tpu_inference import (
        qwen3_moe_zero_tim,
    )

    rollout_mapping_config = qwen3_moe_zero_tim.build_tunix_vllm_jax_mapping(
        shared_mesh
    )
  rollout_engine_config = base_rollout.RolloutConfig(
      max_prompt_length=MAX_PROMPT_LENGTH,
      kv_cache_size=MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 256,
      temperature=TEMPERATURE,
      top_p=TOP_P,
      top_k=TOP_K,
      return_logprobs=True,
      max_tokens_to_generate=MAX_RESPONSE_LENGTH,
      rollout_mapping_config=rollout_mapping_config,
      rollout_vllm_model_version=vllm_model_src,
      rollout_vllm_hbm_utilization=args.rollout_hbm_utilization,
      rollout_vllm_tpu_backend_type="jax",
      rollout_vllm_server_mode=args.server_mode,
      rollout_vllm_async_scheduling=False,
      rollout_vllm_init_with_random_weights=True,
      tensor_parallel_size=SHARED_MESH_SHAPE[1],
      data_parallel_size=SHARED_MESH_SHAPE[0],
      rollout_vllm_max_num_seqs=args.max_num_seqs,
      rollout_vllm_max_num_batched_tokens=args.max_num_batched_tokens,
      rollout_vllm_logprobs_mode="processed_logprobs",
      rollout_vllm_kwargs={
          "kv_cache_metrics": True,
          "disable_log_stats": False,
          "enable_prefix_caching": args.enable_prefix_caching,
          "dtype": "bfloat16",
      },
  )
else:
  rollout_engine_config = base_rollout.RolloutConfig(
      max_prompt_length=MAX_PROMPT_LENGTH,
      kv_cache_size=MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 256,
      temperature=TEMPERATURE,
      top_p=TOP_P,
      top_k=TOP_K,
      return_logprobs=True,
      max_tokens_to_generate=MAX_RESPONSE_LENGTH,
      # Continuous batching engine (`vanilla_v2`).
      rollout_vanilla_v2_server_mode=args.server_mode,
      rollout_vanilla_v2_hbm_utilization=args.rollout_hbm_utilization,
      rollout_vanilla_v2_kv_cache_page_size=args.kv_cache_page_size,
      rollout_vanilla_v2_enable_prefix_caching=args.enable_prefix_caching,
      rollout_vanilla_v2_max_num_seqs=args.max_num_seqs,
      rollout_vanilla_v2_max_num_batched_tokens=args.max_num_batched_tokens,
      rollout_vanilla_v2_chunked_prefill_length=args.chunked_prefill_length,
      rollout_vanilla_v2_num_scheduler_steps=1,
      # Zero-TIM engine mode: 256-token row bucket, the model's canonical
      # `token_logprobs` for the sampled tokens (the Qwen3Canon paged path pins
      # the attention kernel's call-site controls itself).
      rollout_vanilla_v2_zero_tim=ZERO_TIM,
  )

cluster_config = rl_engine_lib.ClusterConfig(
    role_to_mesh={
        rl_engine_lib.Role.ACTOR: shared_mesh,
        rl_engine_lib.Role.REFERENCE: shared_mesh,
        rl_engine_lib.Role.ROLLOUT: shared_mesh,
    },
    rollout_engine=ROLLOUT_ENGINE,
    offload_to_cpu=False,
    training_config=rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optimizer,
        eval_every_n_steps=EVAL_EVERY_N_STEPS,
        max_steps=MAX_STEPS,
        mini_batch_size=MINI_BATCH_SIZE,
        train_micro_batch_size=args.train_micro_batch_size,
        compute_logps_micro_batch_size=args.compute_logps_micro_batch_size,
        metrics_logging_options=metrics_logging_options,
        checkpoint_root_directory=CKPT_DIR,
        checkpointing_options=checkpointing_options,
    ),
    rollout_config=rollout_engine_config,
)

grpo_config = GRPOConfig(
    num_generations=NUM_GENERATIONS,
    num_iterations=NUM_ITERATIONS,
    max_response_length=MAX_RESPONSE_LENGTH,
    beta=BETA,
    epsilon=EPSILON,
    epsilon_high=EPSILON_HIGH,
    system_prompt="",
    max_concurrency=MAX_CONCURRENCY,
    off_policy_steps=OFF_POLICY_STEPS,
    loss_agg_mode=args.loss_agg_mode,
    kl_loss_mode=args.kl_loss_mode,
    loss_algo=args.loss_algo,
    # Per-token truncated importance sampling: the trainer's start-of-step
    # re-score (B) becomes `old_per_token_logps`, so the training step's
    # ratio is C vs B and `train_vs_old/*` measures it directly. Pass
    # `--sampler_is none` to disable and use rollout_logprobs directly.
    sampler_is=None if args.sampler_is == "none" else args.sampler_is,
    sampler_is_threshold=2.0,
    advantage_estimator=args.advantage_estimator,
)

def _export_perf_v2_metrics(timelines):
  """Aggregates the latest step's perf_v2 timeline spans into scalar metrics."""
  spans_by_name = {}
  # Skip `_queue` timelines and pick one representative device timeline to avoid
  # 4x counting across TP devices, plus all `host-*` timelines.
  seen_device_timeline = False
  for tl_id, tl in timelines.items():
    if tl_id.endswith("_queue") or not tl.committed_steps:
      continue
    if not tl_id.startswith("host-"):
      if seen_device_timeline:
        continue
      seen_device_timeline = True
    for sp in tl.committed_steps[-1].values():
      if not sp.ended:
        continue
      spans_by_name.setdefault(sp.name, []).append(sp)

  out = {}
  for name, spans in spans_by_name.items():
    durations = [float(sp.duration) for sp in spans]
    wall = max(sp.end for sp in spans) - min(sp.begin for sp in spans)
    key = name.replace(" ", "_")
    out[f"perf/wall/{key}_s"] = (float(wall), np.mean)
    out[f"perf/sum/{key}_s"] = (float(sum(durations)), np.mean)
    out[f"perf/mean/{key}_s"] = (float(np.mean(durations)), np.mean)
  return out


perf_config = perf_metrics.PerfMetricsConfig()
perf_config.custom_export_fn_v2 = _export_perf_v2_metrics

rl_engine = rl_engine_lib.RLEngine(
    actor=qwen_actor,
    reference=qwen_ref,
    tokenizer=tokenizer,
    cluster_config=cluster_config,
    perf_config=perf_config,
)
show_hbm_usage("after RLEngine creation")


_metric_call_idx = 0


def metric_fn(prompts, completions, rewards, advantages, **kwargs):
  del prompts, completions, advantages, kwargs
  global _metric_call_idx
  _metric_call_idx += 1
  solve_all = (rewards > 0.1).all()
  solve_none = (rewards == 0).all()
  solve_partial = (~solve_all) and (~solve_none)
  solve_ratio = (rewards > 0.1).mean()
  reward_mean = float(rewards.mean())
  reward_max = float(rewards.max())
  absl_logging.info(
      "[rollout-metric] call=%d n=%d solve_ratio=%.3f reward_mean=%.3f"
      " reward_max=%.3f solve_all=%d solve_none=%d",
      _metric_call_idx,
      len(rewards),
      float(solve_ratio),
      reward_mean,
      reward_max,
      int(solve_all),
      int(solve_none),
  )
  return {
      "rewards/solve_all": (1 if solve_all else 0, np.mean),
      "rewards/solve_none": (1 if solve_none else 0, np.mean),
      "rewards/solve_partial": (1 if solve_partial else 0, np.mean),
      "rewards/solve_ratio": (solve_ratio, np.mean),
  }


grpo_trainer = GRPOLearner(
    rl_engine=rl_engine,
    agent_class=FrozenLakeAgent,
    agent_kwargs={"use_multistep_prompt": True},
    env_class=FrozenLakeEnv,
    env_kwargs={"max_steps": 8},
    algo_config=grpo_config,
    chat_parser=chat_parser,
    metric_fns=[metric_fn],
)
show_hbm_usage("after GRPOLearner creation")

absl_logging.info(
    "[zero-tim] model=%s steps=%d batch=%d mini_batch=%d gens=%d T=%.2f"
    " metrics -> %s",
    MODEL_KIND,
    MAX_STEPS,
    BATCH_SIZE,
    MINI_BATCH_SIZE,
    NUM_GENERATIONS,
    TEMPERATURE,
    METRICS_JSONL,
)
grpo_trainer.train(train_dataset, eval_dataset=None)
_metrics_file.close()
absl_logging.info("[zero-tim] done; metrics in %s", METRICS_JSONL)
