# Tunix VLM RL 设计

## 目标和范围

在 Tunix 的 `dist_rl` 中训练能看图回答、裁图后继续推理、定位视频事件和理解音频的多模态模型。原生 recipe 使用 JAX/TPU 上的 Gemma 3（图像/视频）与 Gemma 4（音频+图像），支持 HF safetensors 和 GCS Orbax checkpoint。需要逐项复现 Miles 的 Qwen3-VL / Qwen3.5 CUDA 路径时，使用同一目录下固定版本的 Miles 入口。运行方法见 [VLM RL recipes](../tunix/dist_rl/examples/vlm_rl/README.md)。

| 任务 | Tunix 原生路径 | 原版 Miles 路径 |
| --- | --- | --- |
| GEO3K 单轮 | Gemma 3 看图解题，数学奖励，GRPO + 定期 held-out eval | Qwen3-VL，Megatron 或 FSDP，有测试集评估 |
| GEO3K 多轮 | Gemma 3 接收评分反馈或新裁图，最多三轮，含 EOS/多轮模板与裁图对齐 | Qwen3-VL 或 Qwen3.5 token-space，按固定提交的 `calc_score` 交互 |
| TimeLens | Gemma 3 读取可配置 `video_fps` 的带时间戳视频帧，训练/评估模式区分截断处理 | Qwen3.5 原生视频处理，包含 Charades 评估 |
| AVQA 音频 | Gemma 4 E2B-IT 原生音频输入 + 过滤 `<think>`/`<|channel>thought` 的 GPQA 评分 | Qwen3-Omni / Audio RL + GPQA 评估 |
| VLM SFT | `vlm_rl/sft.py` 仅对 assistant token 计算交叉熵，冻结视觉编码器与投影层 | `run_geo3k_vlm_sft.sh` |

## 从采样到更新

1. Worker 从任务记录（支持本地路径、data URI、`gs://`、`MediaRef` 内容寻址缓存）读取图像、视频或音频，生成 Gemma 3/4 所需张量和占位符。`Gemma3VisionTokenizer` 同时兼容 HF 单 token 与 SentencePiece 切分模式。
2. Native sampler 使用固定 `cache_size` 解码缓冲、512-token prompt 分桶和 `max_images` 分桶，避免多轮变长触发 XLA 重编译，并保留 EOS 终止动作参与 RL 梯度；`VllmSampler` 同步透传 `multi_modal_data`（image/audio）。多轮裁图在对话末尾添加新图，`_align_episode_images` 保证占位符数量与图像数量严格一致。
3. Trajectory 和 trainer payload 携带同一份像素或音频。同时支持 Padded batch 与 `SequencePackedBatchAssembler` 变长打包（带 segment 隔离的多模态 attention mask），拒绝会截断图像上下文的轨迹。Actor、reference 和 rollout 使用同一图像 attention 规则。
4. 优化器更新语言参数，vision encoder、audio encoder 与 multimodal projector 冻结（并保留 float32 权重精度）。支持定期 held-out evaluation（`eval_every_n_steps` + `Mode.EVAL`）、Raiden 权重同步与 Orbax checkpoint。

## 验收

CPU 检查覆盖图像/音频标记和裁图、多轮对话模板与 EOS、reward（含 train/eval 截断差异与 thinking 过滤）、packed/padded batch、SFT 冻结参数、held-out eval 路由、`MediaRefStore` 与 PNG 压缩、以及全部 4 个原生 recipe dry-run。TPU 验收在真实权重（GCS `gemma3-4b-it` / `gemma4-e2b-it`）和真实 GEO3K 数据上验证 rollout/trainer 及 packed/unpacked logprobs 一致性、多轮 2 图裁图、SFT 梯度、以及 3-pod 分布式多轮 RL 训练 + Raiden 权重同步 + Orbax checkpoint + held-out eval。
