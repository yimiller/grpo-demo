# GRPO 训练记录：ModelScope + ms-swift

用 ms-swift 4.6.2 的 GRPO，在 ModelScope Notebook 免费 GPU 上对 Qwen2.5-0.5B-Instruct 做一次 GSM8K 小规模 LoRA 强化学习，跑通完整链路。

## 输入配置

- **模型**：`Qwen/Qwen2.5-0.5B-Instruct` + LoRA（rank 8，alpha 32，`all-linear`）
  - 可训练参数 **4.40M** / 总参数 **498.43M**，约 **0.88%**
- **数据集**：`swift/gsm8k`，取 500 条，`split_dataset_ratio 0.2` → **400 训练 / 100 评估**
  - 列映射：`{"question": "query", "answer": "response"}`，`solution` 供 accuracy 奖励使用
- **GRPO 超参**：
  - `torch_dtype float16`（`fp16 true`）
  - `per_device_train_batch_size 2`、`gradient_accumulation_steps 8`
  - `max_steps 50`、`num_generations 2`
  - `max_length 1024`、`max_completion_length 256`
  - `learning_rate 1e-5`、`beta 0.04`
  - 奖励：`accuracy` + `format`
  - 未启用 vLLM
  - `save_steps 25`、`eval_steps 50`

## 环境

- ModelScope Notebook 免费 GPU：NVIDIA **A10 24GB**，8 vCPU / 32GB
- `torch 2.13.0+cu130`，`ms-swift 4.6.2`
- 单次会话上限 **≤ 4 小时**
- 云电脑仅做编排与代码准备，实际训练在 Notebook 完成
- GRPO 训练全程**不消耗魔粒**（魔粒只用于 API-Inference 与 AIGC 训练）

## 运行命令

`run_grpo_train.sh` 的核心 `swift rlhf` 命令（不含任何密钥）：

```bash
swift rlhf \
  --rlhf_type grpo \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --tuner_type lora \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --dataset 'swift/gsm8k:main#500' \
  --split_dataset_ratio 0.2 \
  --columns '{"question": "query", "answer": "response"}' \
  --system "You are a math reasoning assistant. Think step by step inside <think> and </think>, then put only the final numeric answer inside <answer> and </answer>. Stop right after </answer> with no extra text." \
  --torch_dtype float16 \
  --fp16 true \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --max_steps 50 \
  --num_generations 2 \
  --max_completion_length 256 \
  --max_length 1024 \
  --learning_rate 1e-5 \
  --beta 0.04 \
  --reward_funcs accuracy format \
  --per_device_eval_batch_size 4 \
  --num_generations_eval 1 \
  --eval_strategy steps \
  --eval_steps 50 \
  --save_strategy steps \
  --save_steps 25 \
  --save_total_limit 2 \
  --logging_steps 1 \
  --logging_dir output/grpo-train/tensorboard \
  --report_to tensorboard \
  --output_dir output/grpo-train \
  --no_add_version \
  --seed 42
```

Notebook 使用方式见 grpo_demo.ipynb。

## 输出

| 指标 | 值 |
| --- | --- |
| `train_runtime` | 1042 s（约 17m22s） |
| 末步 train reward | 0.25 |
| eval（100 条）reward | 0.2 |
| eval accuracy | 0.2 |
| `train_loss` | 2.74e-4 |
| `eval_loss` | 1.07e-4 |
| checkpoint | `checkpoint-50`（LoRA adapter） |

## 观察

- **Format 奖励全程为 0**：模型始终未遵循 `<think>...</think>` + `<answer>...</answer>` 的严格格式，50 个 step 中没有任何 completion 满足该正则。
- 训练 reward 从 0 涨至 0.25，**涨分全部来自 MathAccuracy**；由于缺少 `<answer>` 标签，accuracy 走的是整段文本解析的回退路径，数值波动较大。
- 0.5B 小模型 + 400 条数据 + 50 步仅作**小规模机制演示**，不代表该方法的性能上限。

## 文件说明

- `reward_curve.png`：reward / loss 训练曲线（1520×1200）
- `logging.jsonl`：逐 step 指标（50 个 train step + eval + train_runtime，共 53 行）
- `grpo_demo.ipynb`：完整 Notebook 流程（环境检查、依赖安装、smoke、后台训练、日志与曲线）
