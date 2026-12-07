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
"""Standalone TPU Worker & Retrieval HTTP servers for lock-free R2Orch serving."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any
import urllib.request

import jax

from examples.swarm_r2orch import paper_fp32_director
from examples.swarm_r2orch import paper_retrieval
from examples.swarm_r2orch import paper_serving


def init_sorted_tpu_devices() -> list[Any]:
  if "proxy" in os.environ.get("JAX_PLATFORMS", ""):
    import pathwaysutils  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    pathwaysutils.initialize()
  devs = list(jax.devices())
  if devs and hasattr(devs[0], "coords"):
    return sorted(
        devs,
        key=lambda d: (
            tuple(reversed(tuple(d.coords))),
            getattr(d, "core_on_chip", 0),
        ),
    )
  return devs


def format_external_worker_toml(
    urls: list[str], data_root: Path, output_ceiling: int
) -> tuple[str, str]:
  blocks: list[str] = []
  names: list[str] = []
  for idx, url in enumerate(urls):
    sname = f"shard{idx}"
    names.append(sname)
    clean_url = url.rstrip("/")
    if not clean_url.endswith("/v1"):
      clean_url += "/v1"
    blocks.append(
        "\n".join([
            f"[runtimes.{sname}]",
            f'base_url = "{clean_url}"',
            'api_key = "EMPTY"',
            'served_model = "r2orch-base"',
            f'model_path = "{data_root}/models/Qwen3.5-9B"',
            'request_profile = "qwen"',
            "temperature = 0.3",
            "enable_thinking = false",
            f"max_tokens = {int(output_ceiling)}",
            "max_concurrency = 128",
            "timeout_s = 1800.0",
            "managed_locally = false",
            "frozen = true",
            "self_hosted = true",
        ])
    )
  members_toml = ", ".join(f'"{name}"' for name in names)
  routing_extra = (
      "[runtime_routing]\n"
      "pool_retry_attempts = 2\n"
      "pool_retry_backoff_s = 1.0\n"
      f'endpoint_pools = {{ "qwen" = [{members_toml}] }}'
  )
  return "\n\n".join(blocks) + "\n\n", routing_extra


def wait_external_services(
    worker_urls: list[str], retrieval_url: str, timeout_s: float
) -> None:
  health_urls = [u.rstrip("/").removesuffix("/v1") + "/health" for u in worker_urls]
  if retrieval_url:
    health_urls.append(retrieval_url.rstrip("/").removesuffix("/retrieve") + "/health")
  deadline = time.monotonic() + max(10.0, float(timeout_s))
  pending = set(health_urls)
  while pending:
    for url in list(pending):
      try:
        with urllib.request.urlopen(url, timeout=5) as resp:
          if resp.status == 200:
            pending.remove(url)
            print(
                f"[ext-ready] {url} ({len(health_urls)-len(pending)}/{len(health_urls)})",
                flush=True,
            )
      except Exception:  # pylint: disable=broad-exception-caught
        pass
    if not pending:
      return
    if time.monotonic() >= deadline:
      raise TimeoutError(f"External services not ready: {sorted(pending)}")
    time.sleep(5.0)


def serve_retrieval_forever(
    *,
    data_root: Path,
    host: str = "0.0.0.0",
    port: int = 18610,
    unlink_staged_safetensors: bool = False,
) -> int:
  devs = init_sorted_tpu_devices()
  server, retriever = paper_retrieval.start_tpu_retrieval_server(
      Path(data_root) / "wiki18",
      Path(data_root) / "models" / "e5-base-v2",
      host=host,
      port=port,
      tpu_devices=devs,
  )
  if unlink_staged_safetensors:
    retriever.release_vectors_file(unlink=True)
  print(
      f"[ret-srv] Wiki-18 ({retriever.total} passages) serving on "
      f"{host}:{port} across {len(devs)} TPUs",
      flush=True,
  )
  try:
    while True:
      time.sleep(60.0)
  finally:
    server.shutdown()
  return 0


def serve_worker_forever(
    *,
    data_root: Path,
    upstream_root: Path,
    host: str = "0.0.0.0",
    port: int = 18600,
    unlink_staged_safetensors: bool = False,
) -> int:
  from transformers import AutoTokenizer  # pylint: disable=g-import-not-at-top

  devs = init_sorted_tpu_devices()
  model_path = Path(data_root) / "models" / "Qwen3.5-9B"
  hf_tok = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
  eos_ids = paper_serving.qwen3p5_eos_ids(hf_tok)
  sampler = paper_fp32_director.BatchingFp32DirectorSampler(
      None,
      hf_tok,
      devs,
      eos_ids,
      model_path=model_path,
      cache_size=37376,
      return_logprobs=False,
      name="fp32-worker-shard",
  )
  if unlink_staged_safetensors:
    for sf in model_path.glob("*.safetensors"):
      sf.unlink(missing_ok=True)
  jinja_p = Path(upstream_root) / "configs" / "templates" / "director_append_only.jinja"
  jinja_txt = jinja_p.read_text(encoding="utf-8") if jinja_p.is_file() else ""
  gw_state = paper_serving.R2OrchTpuGatewayState(
      hf_tokenizer=hf_tok,
      director_jinja=jinja_txt,
      hub=None,
      worker_sampler=sampler,
      director_sampler=sampler,
      max_model_len=32768,
  )
  warm_msgs = [{"role": "user", "content": "Reply with OK."}]
  for temp in (0.3, 0.0):
    gw_state.handle_chat_completion({
        "model": "r2orch-base",
        "messages": warm_msgs,
        "temperature": temp,
        "max_tokens": 8,
    })
  server = paper_serving.start_tpu_openai_gateway(gw_state, host=host, port=port)
  print(
      f"[worker-srv] FP32 Qwen3.5-9B serving on {host}:{port} "
      f"across {len(devs)} TPUs (dp={sampler.dp_size}, tp={sampler.tp_size})",
      flush=True,
  )
  try:
    while True:
      time.sleep(60.0)
  finally:
    server.shutdown()
  return 0
