# GRPO Debug Plan

本文档记录任务一当前可以独立推进的工作，以及必须等待组员交付后才能进行的正式实验。

## 当前可以独立推进

### 1. 服务器环境验证

在服务器上运行：

```bash
git checkout A
pip install -r requirements.txt

python scripts/check_trl_grpo_usage.py
python scripts/smoke_test_trl_grpo.py --config configs/grpo_trl.yaml --max_train_samples 8
python scripts/check_reward_boundaries.py
```

需要确认：

- CUDA / PyTorch 可用
- Qwen2.5-1.5B-Instruct 能下载或从缓存加载
- TRL / Transformers / PEFT 版本兼容
- `GRPOTrainer` 能初始化
- reward batch 能正常返回
- verifier 边界样本不被错误打高分

### 2. 极小样本真实训练

先跑：

```bash
MAX_TRAIN_SAMPLES=8 RUN_NAME=smoke bash scripts/run_grpo_trl.sh
```

如果通过，再跑：

```bash
MAX_TRAIN_SAMPLES=32 RUN_NAME=debug32 bash scripts/run_grpo_trl.sh
```

这个阶段只验证训练链路，不作为正式实验结果。重点检查：

- 模型是否真实发生 update
- checkpoint 或 LoRA adapter 是否保存
- `results/grpo/training_metrics.jsonl` 是否有记录
- reward 是否出现 NaN / Inf
- completion 是否全部为空
- 显存是否稳定

### 3. 训练日志审计

训练后运行：

```bash
python scripts/analyze_grpo_logs.py \
  --metrics results/grpo/training_metrics.jsonl \
  --output results/grpo/log_audit.json
```

报告中应关注：

- `loss`
- `reward` 或 `rewards`
- `completion_length`
- `learning_rate`
- `epoch` / `step`
- KL 或 beta 相关记录，如果当前 TRL 版本输出这些字段

如果缺少部分字段，不一定代表训练失败，但需要在实验记录里说明当前 TRL 日志实际暴露了哪些字段。

## 正式实验前必须等待

### 任务 2：正式数据 split

正式训练前需要任务 2 交付：

```text
data/processed/train_24game.jsonl
data/processed/valid_24game.jsonl
data/processed/test_id_24game.jsonl
data/processed/test_ood_24game.jsonl
data/processed/test_hard100_24game.jsonl
data/processed/test_unsolvable_24game.jsonl
data/processed/data_statistics.md
```

每条样本建议至少包含：

```text
id, numbers, prompt, solvable, source, split
```

任务 2 还需要说明 train/valid/test 是否去重、OOD 是否去除训练集重叠、hard100 如何定义、unsolvable 是否单独成集。

### 任务 3：最终 verifier / reward

正式训练前需要任务 3 确认：

- verifier 单元测试结果
- `verify_24game_output` 的返回字段
- `compute_reward` 的返回字段
- reward 是否区分 basic / shaped
- `debug_reward_breakdown` 是否可用
- 边界样本是否通过

必须覆盖：

- 重复数字
- 两位数
- 非法字符
- 除零
- 缺 `<answer>` tag
- 只输出 `24`

### 任务 4 / 5：正式对比和聚合

任务 4 需要提供 baseline 结果路径和生成参数：

```text
zero_shot.jsonl
cot.jsonl
tot_style.jsonl
best_of_n.jsonl
```

任务 5 需要提供统一聚合字段和 metrics：

```text
ID Acc
OOD Acc
Hard-100 Acc
Valid Rate
Format Acc
Unsolvable False Positive
Pass@1 / Pass@4 / Pass@8
```

## 暂时不要做

- 不要直接全量训练很多轮
- 不要用未确认的数据 split 做正式结论
- 不要用未单测的 reward 做最终 checkpoint
- 不要为了追求 reward 提升随意放宽 verifier
- 不要只看训练 reward，不看真实 success rate
- 不要把 smoke test 结果写成正式实验结果

## 可同步给组员的消息

```text
任务一的 GRPO 工程链路已经在分支 A 上搭好，本地 check 和 smoke test 都通过，确认真实使用了 TRL GRPOTrainer。接下来我可以先在服务器上做 CUDA/Qwen/LoRA 环境验证和小样本训练，不需要等大家全部完成。

但正式 GRPO 训练需要等两个东西稳定后再跑：
1. 任务二的数据 split：train/valid/ID/OOD/hard/unsolvable，要求字段统一且无数据泄露；
2. 任务三的 verifier/reward：需要通过重复数字、两位数、非法字符、除零、缺 answer tag、只输出 24 等边界测试。

我会先用现有 train.jsonl 和当前 reward 跑 max_train_samples=8/32 的小规模 debug，不作为正式结果。正式 Basic GRPO 和 Reward Shaping GRPO 等数据和 reward 冻结后再跑，避免浪费服务器额度。
```
