# Tunix VLM RL 设计

## 目标和范围

在 Tunix 的 `dist_rl` 中训练能看图回答、裁图后继续推理和定位视频事件的模型。原生 recipe 使用 JAX/TPU 上的 Gemma 3。需要逐项复现 Miles 的模型、数据、后端和超参时，使用同一目录下固定版本的 Miles 入口。运行方法见 [VLM RL recipes](../tunix/dist_rl/examples/vlm_rl/README.md)。

| 任务 | Tunix 原生路径 | 原版 Miles 路径 |
| --- | --- | --- |
| GEO3K 单轮 | Gemma 3 看图解题，数学奖励，GRPO | Qwen3-VL，Megatron 或 FSDP，有测试集评估 |
| GEO3K 多轮 | Gemma 3 接收评分反馈或新裁图，最多三轮 | Qwen3-VL 或 Qwen3.5 token-space，按固定提交的 `calc_score` 交互 |
| TimeLens | Gemma 3 读取带时间戳的四个视频帧，tIoU 奖励 | Qwen3.5 原生视频处理，包含 Charades 评估 |

## 从采样到更新

1. Worker 从任务记录读取图像或本地视频，生成 Gemma 3 的像素张量和对应的图像占位符。Tokenizer 将 HF 的图像标记映射到原生 Gemma 3 的保留 ID。
2. Native sampler 直接使用这份张量进行 prefill。多轮裁图在对话末尾添加一张新图，旧图顺序和已生成 token 保持不变。只有模型生成的 action token 有 RL loss，工具观察仍参与后续 attention。
3. Trajectory 和 trainer payload 携带同一份像素。Padded assembler 固定 `[B, N, H, W, 3]` 形状，拒绝会截断图像上下文的轨迹。Actor、reference 和 rollout 使用 Gemma 3 的同一图像 attention 规则。
4. 优化器更新语言参数，vision encoder 和 projector 冻结。每步使用现有权重同步和 checkpoint 流程。TimeLens 训练奖励由 collector 的截断标记与预测区间共同决定。

首版运行在 native JAX sampler、padded batch 和零 staleness 下。图像和视频帧的处理结果属于 rollout 输入，与同轨迹的 token 一起传递。固定 image bucket 也用于 dummy batch 和 actor 预编译。

## 验收

CPU 检查覆盖图像标记和裁图、reward、trajectory 对齐、padded batch、模型打分及冻结参数。Recipe dry-run 检查三个原生配置和固定上游的脚本入口。加速器验收需要真实权重和数据，先比较同权重时 rollout 与 trainer 的响应 logprobs，再训练至少两轮验证 Raiden、奖励和 checkpoint。完整实验分别报告 GEO3K 准确率与 Charades tIoU，模型和后端不同的结果分别记录。
