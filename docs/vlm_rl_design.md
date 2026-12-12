# Tunix VLM RL 设计

## 目标和范围

在 Tunix 的 `dist_rl` 中原生训练能看图回答、裁图后继续推理、定位长视频事件和理解音频的多模态模型，在 JAX/TPU 上完整对齐 Miles 全部 6 个多模态 recipe（支持 **Qwen3-VL**、**Qwen3.5（含 GDN 混合注意力与 MoE/R3）**、**Gemma 3** 与 **Gemma 4**，支持 HF safetensors 和 GCS Orbax checkpoint）。运行方法见 [VLM RL recipes](../tunix/dist_rl/examples/vlm_rl/README.md)。

| 任务 | Tunix 原生 TPU 路径 | 对齐的 Miles Recipe |
| --- | --- | --- |
| GEO3K 单轮 RL | `geo3k-qwen3-vl`（Qwen3-VL-2B/4B/8B/30B-A3B，3D mRoPE + DeepStack + `inprocess_vllm` + Raiden + 序列打包 + held-out greedy eval）与 `geo3k`（Gemma 3） | `examples/geo3k_vlm/run_geo3k_vlm.sh` |
| GEO3K VLM SFT | `geo3k-sft`（`sft_train.py` CLI，支持 Qwen3-VL / Qwen3.5 / Gemma 3，仅对 assistant token 计算交叉熵，冻结视觉塔，cosine decay + 10% warmup + Orbax checkpoint） | `examples/geo3k_vlm/run_geo3k_vlm_sft.sh` |
| GEO3K 多轮 RL | `geo3k-multi-qwen3-vl` / `geo3k-multi-qwen3.5` / `geo3k-multi`（最多 3 轮 `calc_score` + `crop_image`，统一预对齐 `smart_resize` 与多轮 placeholder 折叠） | `examples/geo3k_vlm/multi_turn/` |
| Qwen3.5 多模态 RL | `geo3k-qwen3.5` / `geo3k-multi-qwen3.5`（18 GDN + 6 GQA 混合注意力，3D mRoPE `(11,11,10)`，`segment_alignment_boundary=64`，可选 MoE R3 `forced_routed_experts`） | `miles_plugins/models/qwen3_5/` |
| TimeLens 视频 RL | `timelens-qwen3.5` / `timelens`（`fps=2.0` 最多 448 帧、动态像素预算、`av`/`cv2` 解码、逐帧时间戳 3D mRoPE、`drgrpo` + token-level TIS `threshold=2.0`、训练/评估截断区分） | `examples/timelens_video/run_timelens_qwen3_5.py` |
| AVQA 音频 RL | `avqa`（Gemma 4 E2B-IT / E4B-IT 原生音频输入、`prepare_avqa.py` 16 kHz mono WAV 与 clip-disjoint 分层 holdout、`filter_zero_variance_groups=true`、thinking 过滤 + GPQA 评分） | `docs/examples/avqa-audio.md` |

## 从采样到更新

1. **视觉与多模态编码**：`tunix/models/qwen3_vl/` 提供与 HuggingFace 精确对齐的 `Qwen3VisionTower`（按帧分批自注意力 `O(F·L_f²)`、双线性 `pos_embed`、2D 空间 RoPE、PatchMerger 与 DeepStack `[5,11,17]`/`[8,16,24]`）、`compute_mrope_positions`（支持图像、多帧视频及 `segment_ids` 打包重置）与 SHA-256 内容寻址 `VisionFeatureCache`；Gemma 3/4 使用原生 SigLIP / USM 音频编码器与 `Gemma3VisionTokenizer`。
2. **Rollout 采样与 vLLM-TPU**：`inprocess_vllm` 与 `vllm` 原生支持多模态 `multi_modal_data`（image/video/audio），自动开启 `language_model_only=False`、`disable_chunked_mm_input=True`、`max_num_batched_tokens=max(16384, max_model_len)` 并对多轮 token-mode prompt 自动折叠 placeholder run；`VanillaSampler` 同时支持 Gemma 3/4 固定桶解码与 Qwen3-VL/3.5 的 3D mRoPE prefill + `max_pos + 1 + k` 解码。
3. **打包与静态形状**：`PaddedBatchAssembler` 和 `SequencePackedBatchAssembler` 均原生携带 `images`、`visual_embeds`、`deepstack_embeds` 与 `mrope_positions`（含 FFD `max_visual_tokens_per_row` 约束、GDN `segment_alignment_boundary=64` 以及 dummy payload 静态 pytree），拒绝截断视觉上下文的轨迹；`rl_program` 支持 `filter_zero_variance_groups` 动态过滤零方差组与 `rollout_config.eval_temperature` 独立评估温度。
4. **冻结多模态塔与 Raiden 权重同步**：训练侧通过 `_multimodal_language_param` 仅优化 LLM 参数，冻结 `vision_encoder`、`audio_encoder`、`visual` 与投影层；`MappingConfig.from_model` 为多模态 Qwen3-VL / Qwen3.5 自动选择 `vllm_jax_multimodal`（映射至 `vllm_model.language_model.*` 并融合 `qkv_proj`/`gate_up_proj`），`weight_utils.filter_bindable` 跳过冻结的 `vllm_model.visual.*` / `vision_encoder.*` 子树，使 Raiden 仅高速同步可训练 LLM 权重。

## 验收

CPU 验收覆盖全部 146 项多模态单元测试（Gemma 3/4、Qwen3-VL、Qwen3.5 dense/MoE/R3、3D mRoPE、packed/padded logprobs、`vllm_jax_multimodal` 映射、SFT 冻结参数、零方差过滤、AVQA 数据准备与 TimeLens 评测）及全部 10 个 recipe dry-run。TPU v5p 验收覆盖真实 HF 权重（`Qwen/Qwen3-VL-2B-Instruct`、`Qwen/Qwen3.5-2B`）与 PyTorch 的逐层数值对齐、多帧视频与序列打包对齐、真实 GEO3K `sft_train.py` 训练与 Orbax checkpoint、以及 `launcher.sh` 端到端 `inprocess_vllm` + Raiden（`VERIFY_WEIGHTS=true`）+ held-out eval 分布式 RL 训练。
