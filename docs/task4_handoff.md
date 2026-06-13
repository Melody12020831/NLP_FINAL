# 任务四交接指南：Baseline 与 Test-Time Compute

本文档面向任务四同学，说明当前任务一已经交付的模型、评估工具、推荐对照组和结果口径。结论先行：当前主 checkpoint 建议使用 **v4**，CB 系列作为消融实验，不作为最终主结果。

## 当前推荐主结果

### 主 GRPO checkpoint

服务器路径：

```text
/data/zxl/NLP_Final/checkpoints/grpo_24game_sft_warmup_v4
```

训练路线：

```text
Qwen2.5-1.5B-Instruct
+ oracle SFT warmup
+ shaped / strict component reward
+ TRL GRPOTrainer
```

任务一训练入口仍然是 Hugging Face TRL：

```text
src/grpo/train_trl_grpo.py
```

该入口调用：

```python
from trl import GRPOConfig, GRPOTrainer

trainer = GRPOTrainer(...)
trainer.train()
```

本项目没有手写 GRPO policy update、advantage、KL penalty 或 rollout buffer。

## 已完成的 v4 Best-of-N 参考结果

正式评估口径：同一道题一次性采样最大 N 个候选，然后用前缀候选计算 pass@1 / pass@4 / pass@8 / pass@16 / pass@32。这样不同 N 之间可比，不会因为每个 N 重新采样导致曲线抖动。

| split | pass@1 | pass@4 | pass@8 | pass@16 | pass@32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| test_id | 2.00% | 7.33% | 14.67% | 24.67% | 36.67% |
| test_hard100 | 1.00% | 3.50% | 9.50% | 16.00% | 24.00% |
| test_ood | 4.00% | 12.00% | 20.67% | 27.33% | 37.33% |

任务四报告中建议把 v4 作为训练后模型主线，并与原始 Qwen、SFT-only checkpoint、few-shot CoT、ToT-style、Best-of-N 做统一对比。

## CB 系列消融结论

我们尝试了 branch-level / counterfactual branch training，目的是给模型更密的中间构造信号。

### v8：pure CB-GRPO

结果明显低于 v4：

| split | pass@32 |
| --- | ---: |
| test_id | 24.67% |
| test_hard100 | 7.00% |
| test_ood | 23.33% |

主要原因：训练分布是 branch-state prompt，而正式评估是完整 24 点 prompt，前后分布不一致。

### v9：80% full prompt + 20% CB mixed GRPO

服务器输出目录：

```text
/data/zxl/NLP_Final/outputs/eval/mixed_cb_v9_bestof_curve/
```

结果：

| split | pass@1 | pass@4 | pass@8 | pass@16 | pass@32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| test_id | 6.67% | 11.33% | 18.00% | 26.00% | 34.67% |
| test_hard100 | 2.00% | 5.00% | 8.50% | 15.00% | 19.50% |
| test_ood | 6.00% | 10.00% | 19.33% | 30.00% | 38.00% |

结论：v9 比 v8 好，说明混合 full prompt 可以缓解分布破坏；但 v9 没有全面超过 v4，尤其 hard100 下降。因此任务四应使用 v4 作为主 GRPO checkpoint，v8/v9 可写作负结果或 ablation。

## 服务器环境

常用登录：

```bash
ssh -J jump@10.130.139.13:11301 -p 11304 root@localhost
```

进入项目：

```bash
cd /data/zxl/NLP_Final
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /data/zxl/conda_envs/nlp-final
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/data/zxl/NLP_Final
export TMPDIR=/data/zxl/tmp
export TOKENIZERS_PARALLELISM=false
```

基础模型路径：

```text
/data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct
```

## 推荐评估数据

统一使用任务二处理后的数据：

```text
data/processed/test_id_24game.jsonl
data/processed/test_hard100_24game.jsonl
data/processed/test_ood_24game.jsonl
data/processed/test_unsolvable_24game.jsonl
```

任务四所有模型和推理策略必须使用同一套 split，避免因为数据不同导致结果不可比。

## Best-of-N 正式管线

脚本：

```text
scripts/eval_best_of_n.py
```

功能：

- 对每道题采样最大 N 个候选。
- 使用 verifier 自动判断每个候选是否正确。
- 用同一候选池计算 pass@1 / pass@4 / pass@8 / pass@16 / pass@32。
- 保存候选、每个 N 的逐条结果、metrics JSON 和 curve CSV。

### 评估 v4 GRPO checkpoint

```bash
python scripts/eval_best_of_n.py \
  --model /data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct \
  --adapter checkpoints/grpo_24game_sft_warmup_v4 \
  --input data/processed/test_id_24game.jsonl \
  --output-dir outputs/eval/v4_bestof_curve \
  --method v4_grpo_bestof_curve \
  --split test_id \
  --n 1 4 8 16 32 \
  --temperature 0.7 \
  --top-p 0.9 \
  --max-new-tokens 256 \
  --seed 65
```

把 `--input` 和 `--split` 分别替换为 `test_hard100`、`test_ood` 即可跑其他 split。

### 评估原始 Qwen

不传 `--adapter`：

```bash
python scripts/eval_best_of_n.py \
  --model /data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct \
  --input data/processed/test_id_24game.jsonl \
  --output-dir outputs/eval/qwen_base_bestof_curve \
  --method qwen_base_bestof_curve \
  --split test_id \
  --n 1 4 8 16 32 \
  --temperature 0.7 \
  --top-p 0.9 \
  --max-new-tokens 256 \
  --seed 65
```

### 输出文件

每个 split 会生成：

```text
{split}_n32_candidates.jsonl
{split}_pass1.jsonl
{split}_pass4.jsonl
{split}_pass8.jsonl
{split}_pass16.jsonl
{split}_pass32.jsonl
{split}_pass1_metrics.json
{split}_pass4_metrics.json
{split}_pass8_metrics.json
{split}_pass16_metrics.json
{split}_pass32_metrics.json
{split}_curve.csv
{split}_summary.json
```

任务五聚合时优先读 `*_metrics.json` 或 `*_curve.csv`。

## Failure Report

脚本：

```text
scripts/analyze_best_of_n_failures.py
```

用途：分析 N=32 仍失败的题，统计错误类型、常见错误值、失败数字组合、是否含两位数/重复数/除法尝试等。

示例：

```bash
python scripts/analyze_best_of_n_failures.py \
  --input outputs/eval/v4_bestof_curve/test_hard100_pass32.jsonl \
  --output report/v4_hard100_pass32_failure_report.md \
  --failed-jsonl outputs/eval/v4_bestof_curve/test_hard100_pass32_failed.jsonl \
  --top-k 30
```

从当前实验看，N=32 仍失败的主因通常不是格式，而是 `arithmetic_error`：模型能生成合法表达式，但表达式值不是 24。这说明主要瓶颈是 arithmetic construction capability。

## 任务四建议实验矩阵

至少完成以下方法：

| 方法 | 模型 | 是否训练 | 是否 Best-of-N |
| --- | --- | --- | --- |
| Zero-shot | 原始 Qwen | 否 | N=1 |
| Few-shot CoT | 原始 Qwen | 否 | N=1，可选 N=4/8 |
| ToT-style prompt | 原始 Qwen | 否 | N=1，可选 N=4/8 |
| Best-of-N | 原始 Qwen | 否 | N=1/4/8/16/32 |
| SFT-only | SFT checkpoint | 是 | N=1/4/8/16/32 |
| GRPO v4 | v4 checkpoint | 是 | N=1/4/8/16/32 |

建议优先把 **原始 Qwen vs SFT-only vs GRPO v4** 的 Best-of-N 曲线做扎实。few-shot 和 ToT 可以作为 test-time compute / prompting 对照。

## Prompt 与 verifier 注意事项

统一答案格式：

```text
<think>
...
</think>
<answer>
expression only
</answer>
```

`<answer>` 中只能写表达式，不要写 `= 24`，不要写解释文字。verifier 会检查：

- 是否有且只有一个 answer block
- 是否只使用合法字符
- 是否每个数字恰好使用一次
- 表达式是否可执行
- 表达式值是否等于 24

不要人工判断答案，所有方法都必须走 verifier。

## 报告建议写法

任务一可以支撑任务四报告中的训练部分：

- 我们使用 TRL `GRPOTrainer`，未手写 GRPO。
- reward 从 basic 逐步拆成 format / extraction / legal char / number usage / executable / exact 24 / strict answer penalty。
- SFT warmup + shaped GRPO 的 v4 是当前最稳定 checkpoint。
- CB training 是一次负结果：更密的 branch reward 没有直接转化为完整表达式求解能力，说明训练分布和最终评估 prompt 的一致性很重要。

任务四可以重点强调：

- Best-of-N 显著提升 pass rate，说明模型候选空间里存在正确答案，但单次采样命中率低。
- Hard split 的主要失败类型仍是 arithmetic error，后续提升应关注表达式构造能力，而不只是格式。
- verifier-guided selection 是自动评估与 test-time compute 的关键组件。

