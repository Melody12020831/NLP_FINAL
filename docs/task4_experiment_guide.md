# 任务四实验指导：Baseline 与 Test-Time Compute

本文档用于指导任务四同学把 `task4-phase1` 从“脚本框架”推进到“可验收实验交付”。当前 `task4-phase1` 已经有 zero-shot / few-shot / ToT-style 的入口脚本雏形，但还缺正式模型结果、Best-of-N 曲线、GRPO checkpoint 统一评估和报告。

## 目标

任务四最终需要回答：

1. 原始 Qwen2.5-1.5B-Instruct 在 24 点任务上表现如何？
2. Few-shot CoT、ToT-style prompt 是否优于 zero-shot？
3. Best-of-N / test-time compute 是否显著提升 pass rate？
4. SFT checkpoint 和 GRPO checkpoint 是否优于原始模型？
5. 失败样本主要错在哪里？

所有答案必须由 verifier 自动判断，不允许人工挑答案。

## 当前分支状态

远程分支：

```bash
git fetch origin
git checkout task4-phase1
git pull origin task4-phase1
```

当前已有：

```text
src/baseline/common.py
src/baseline/run_zero_shot.py
src/baseline/run_few_shot.py
src/baseline/run_tot_style.py
```

当前缺口：

- 没有正式模型输出 JSONL。
- 没有 `report/task4_baseline.md`。
- 没有原始 Qwen / SFT / GRPO v4 的统一 Best-of-N 曲线。
- 现有 baseline runner 只保存单个 best completion，不保存完整候选池，因此不能替代正式 Best-of-N 评估。
- `QwenGenerator` 暂时不支持 PEFT adapter，所以不能直接评估 GRPO checkpoint。

因此建议：**prompt baseline 可以继续用 `src/baseline/run_*.py`，Best-of-N 和 checkpoint 对比统一使用 `scripts/eval_best_of_n.py`。**

## 服务器准备

登录服务器：

```bash
ssh -J jump@10.130.139.13:11301 -p 11304 root@localhost
```

进入环境：

```bash
cd /data/zxl/NLP_Final
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /data/zxl/conda_envs/nlp-final
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/data/zxl/NLP_Final
export TMPDIR=/data/zxl/tmp
export TOKENIZERS_PARALLELISM=false
```

拉取代码：

```bash
git fetch origin
git checkout task4-phase1
git pull origin task4-phase1
```

如果服务器目录不是 Git 仓库，就在本地把代码 push 到远端后，重新 clone 或手动同步代码。不要覆盖 `checkpoints/`、`data/processed/`、`outputs/` 里的实验文件。

## 路径约定

基础模型：

```text
/data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct
```

主 GRPO checkpoint：

```text
checkpoints/grpo_24game_sft_warmup_v4
```

如果需要 SFT-only 对照，优先寻找以下目录之一：

```text
checkpoints/sft_oracle_v4
checkpoints/sft_oracle_24game
checkpoints/sft_warmup_v4
```

如果服务器上没有 SFT-only checkpoint，可以先跳过 SFT-only，但报告中必须说明“未找到可用 SFT-only checkpoint”。不要用 GRPO checkpoint 伪装 SFT。

统一测试集：

```text
data/processed/test_id_24game.jsonl
data/processed/test_hard100_24game.jsonl
data/processed/test_ood_24game.jsonl
data/processed/test_unsolvable_24game.jsonl
```

## 第 0 步：快速自检

先跑：

```bash
python scripts/check_reward_boundaries.py
python -m pytest -q
python -m py_compile \
  src/baseline/common.py \
  src/baseline/run_zero_shot.py \
  src/baseline/run_few_shot.py \
  src/baseline/run_tot_style.py \
  scripts/eval_best_of_n.py \
  scripts/analyze_best_of_n_failures.py
```

然后用 2 条样本 smoke test baseline 脚本：

```bash
mkdir -p outputs/task4_smoke
python src/baseline/run_zero_shot.py \
  --input data/processed/test_id_24game.jsonl \
  --output outputs/task4_smoke/zero_shot_smoke.jsonl \
  --max-samples 2

python src/baseline/run_few_shot.py \
  --input data/processed/test_id_24game.jsonl \
  --output outputs/task4_smoke/few_shot_smoke.jsonl \
  --max-samples 2

python src/baseline/run_tot_style.py \
  --input data/processed/test_id_24game.jsonl \
  --output outputs/task4_smoke/tot_style_smoke.jsonl \
  --max-samples 2
```

这里不加 `--use-model` 时是 fallback completion，只能验证脚本能跑，不能作为实验结果。

## 第 1 步：跑原始 Qwen 的 Best-of-N 曲线

这是任务四最重要的 baseline。用正式 Best-of-N 管线：

```bash
mkdir -p outputs/eval/qwen_base_bestof_curve

for split in test_id test_hard100 test_ood; do
  python scripts/eval_best_of_n.py \
    --model /data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct \
    --input data/processed/${split}_24game.jsonl \
    --output-dir outputs/eval/qwen_base_bestof_curve \
    --method qwen_base_bestof_curve \
    --split ${split} \
    --n 1 4 8 16 32 \
    --temperature 0.7 \
    --top-p 0.9 \
    --max-new-tokens 256 \
    --seed 65
done
```

注意：`test_hard100` 的实际文件名是：

```text
data/processed/test_hard100_24game.jsonl
```

如果 shell 循环路径不对，就手动分别跑三条命令。

产物：

```text
outputs/eval/qwen_base_bestof_curve/test_id_curve.csv
outputs/eval/qwen_base_bestof_curve/test_hard100_curve.csv
outputs/eval/qwen_base_bestof_curve/test_ood_curve.csv
```

以及每个 N 的：

```text
*_pass1_metrics.json
*_pass4_metrics.json
*_pass8_metrics.json
*_pass16_metrics.json
*_pass32_metrics.json
```

## 第 2 步：跑 GRPO v4 的 Best-of-N 曲线

```bash
mkdir -p outputs/eval/v4_grpo_bestof_curve

python scripts/eval_best_of_n.py \
  --model /data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct \
  --adapter checkpoints/grpo_24game_sft_warmup_v4 \
  --input data/processed/test_id_24game.jsonl \
  --output-dir outputs/eval/v4_grpo_bestof_curve \
  --method v4_grpo_bestof_curve \
  --split test_id \
  --n 1 4 8 16 32 \
  --temperature 0.7 \
  --top-p 0.9 \
  --max-new-tokens 256 \
  --seed 65

python scripts/eval_best_of_n.py \
  --model /data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct \
  --adapter checkpoints/grpo_24game_sft_warmup_v4 \
  --input data/processed/test_hard100_24game.jsonl \
  --output-dir outputs/eval/v4_grpo_bestof_curve \
  --method v4_grpo_bestof_curve \
  --split test_hard100 \
  --n 1 4 8 16 32 \
  --temperature 0.7 \
  --top-p 0.9 \
  --max-new-tokens 256 \
  --seed 65

python scripts/eval_best_of_n.py \
  --model /data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct \
  --adapter checkpoints/grpo_24game_sft_warmup_v4 \
  --input data/processed/test_ood_24game.jsonl \
  --output-dir outputs/eval/v4_grpo_bestof_curve \
  --method v4_grpo_bestof_curve \
  --split test_ood \
  --n 1 4 8 16 32 \
  --temperature 0.7 \
  --top-p 0.9 \
  --max-new-tokens 256 \
  --seed 65
```

参考结果应该接近：

| split | pass@1 | pass@4 | pass@8 | pass@16 | pass@32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| test_id | 2.00% | 7.33% | 14.67% | 24.67% | 36.67% |
| test_hard100 | 1.00% | 3.50% | 9.50% | 16.00% | 24.00% |
| test_ood | 4.00% | 12.00% | 20.67% | 27.33% | 37.33% |

如果结果差很多，先检查：

- 是否使用了同一个 checkpoint。
- 是否使用了同一套数据。
- 是否使用了同一组 generation 参数。
- 是否误删了 adapter。
- 是否每个 N 都重新采样，而不是同一候选池前缀。

## 第 3 步：跑 SFT-only 的 Best-of-N 曲线

如果找到 SFT-only adapter，例如：

```text
checkpoints/sft_oracle_v4
```

则运行：

```bash
mkdir -p outputs/eval/sft_only_bestof_curve

python scripts/eval_best_of_n.py \
  --model /data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct \
  --adapter checkpoints/sft_oracle_v4 \
  --input data/processed/test_id_24game.jsonl \
  --output-dir outputs/eval/sft_only_bestof_curve \
  --method sft_only_bestof_curve \
  --split test_id \
  --n 1 4 8 16 32 \
  --temperature 0.7 \
  --top-p 0.9 \
  --max-new-tokens 256 \
  --seed 65
```

再对 `test_hard100` 和 `test_ood` 重复。没有 SFT-only checkpoint 时跳过，并在报告中说明。

## 第 4 步：跑 zero-shot / few-shot / ToT-style prompt baseline

这一步使用 `task4-phase1` 已经写好的脚本，但必须加 `--use-model`。

### Zero-shot

```bash
mkdir -p outputs/baselines

python src/baseline/run_zero_shot.py \
  --input data/processed/test_id_24game.jsonl \
  --output outputs/baselines/zero_shot_test_id.jsonl \
  --method zero_shot \
  --split test_id \
  --use-model \
  --model-path /data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct \
  --temperature 0.7 \
  --top-p 0.9 \
  --max-new-tokens 256 \
  --seed 65
```

### Few-shot CoT

```bash
python src/baseline/run_few_shot.py \
  --input data/processed/test_id_24game.jsonl \
  --output outputs/baselines/few_shot_test_id.jsonl \
  --method few_shot_cot \
  --split test_id \
  --use-model \
  --model-path /data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct \
  --temperature 0.7 \
  --top-p 0.9 \
  --max-new-tokens 256 \
  --seed 65
```

### ToT-style prompt

```bash
python src/baseline/run_tot_style.py \
  --input data/processed/test_id_24game.jsonl \
  --output outputs/baselines/tot_style_test_id.jsonl \
  --method tot_style_prompt \
  --split test_id \
  --use-model \
  --model-path /data/zxl/models/Qwen/Qwen2.5-1.5B-Instruct \
  --temperature 0.7 \
  --top-p 0.9 \
  --max-new-tokens 512 \
  --seed 65
```

建议先在 `test_id` 上跑完三种 baseline。如果时间够，再跑 `test_hard100` 和 `test_ood`。

重要：这三个脚本目前只支持 base Qwen，不支持 GRPO adapter。GRPO checkpoint 的评估请用 `scripts/eval_best_of_n.py`。

## 第 5 步：生成 failure report

对 v4 GRPO 的 N=32 失败样本生成报告：

```bash
mkdir -p report outputs/failures

python scripts/analyze_best_of_n_failures.py \
  --input outputs/eval/v4_grpo_bestof_curve/test_hard100_pass32.jsonl \
  --output report/task4_v4_hard100_pass32_failure_report.md \
  --failed-jsonl outputs/failures/v4_hard100_pass32_failed.jsonl \
  --top-k 30
```

可选：对 base Qwen 也生成一份：

```bash
python scripts/analyze_best_of_n_failures.py \
  --input outputs/eval/qwen_base_bestof_curve/test_hard100_pass32.jsonl \
  --output report/task4_qwen_base_hard100_pass32_failure_report.md \
  --failed-jsonl outputs/failures/qwen_base_hard100_pass32_failed.jsonl \
  --top-k 30
```

报告中重点看：

- `arithmetic_error`
- `number_mismatch`
- `illegal_chars`
- `missing_answer`
- 常见错误值
- hard split 是否更容易失败

## 第 6 步：整理统一结果表

最终至少整理这个表：

| method | model/checkpoint | split | pass@1 | pass@4 | pass@8 | pass@16 | pass@32 | valid_expr_rate | format_rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen_base_bestof | base Qwen | test_id | | | | | | | |
| qwen_base_bestof | base Qwen | test_hard100 | | | | | | | |
| qwen_base_bestof | base Qwen | test_ood | | | | | | | |
| grpo_v4_bestof | GRPO v4 | test_id | | | | | | | |
| grpo_v4_bestof | GRPO v4 | test_hard100 | | | | | | | |
| grpo_v4_bestof | GRPO v4 | test_ood | | | | | | | |
| zero_shot | base Qwen | test_id | | | | | | | |
| few_shot_cot | base Qwen | test_id | | | | | | | |
| tot_style_prompt | base Qwen | test_id | | | | | | | |

Best-of-N 指标从：

```text
outputs/eval/*/*_pass{N}_metrics.json
```

读取。

Prompt baseline 的 N=1 指标可以从 JSONL 直接统计：

```bash
python - <<'PY'
import json
from pathlib import Path

for path in sorted(Path("outputs/baselines").glob("*.jsonl")):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    total = len(rows)
    acc = sum(bool(r.get("is_correct")) for r in rows) / total if total else 0.0
    valid = sum(bool(r.get("valid_expr")) for r in rows) / total if total else 0.0
    print(path, "total=", total, "acc=", round(acc, 4), "valid=", round(valid, 4))
PY
```

## 第 7 步：撰写报告

报告路径：

```text
report/task4_baseline.md
```

建议结构：

```markdown
# Task 4: Baseline and Test-Time Compute

## Experimental Setup

- Model
- Checkpoints
- Dataset splits
- Generation parameters
- Verifier

## Methods

- Zero-shot
- Few-shot CoT
- ToT-style prompt
- Best-of-N
- GRPO checkpoint evaluation

## Main Results

表格：不同方法在 test_id / hard100 / OOD 上的 pass@N。

## Best-of-N Analysis

说明 N 从 1 到 32 的提升曲线，比较 base Qwen 和 GRPO v4。

## Failure Analysis

引用 failure report，说明主要失败类型。

## Conclusion

总结 test-time compute 是否有效，GRPO 是否提升，以及仍然存在的 arithmetic construction bottleneck。
```

## 验收清单

提交前请逐项确认：

- [ ] `python -m pytest -q` 通过。
- [ ] `python -m py_compile ...` 通过。
- [ ] `zero_shot` 真实模型结果已保存，不是 fallback。
- [ ] `few_shot_cot` 真实模型结果已保存，不是 fallback。
- [ ] `tot_style_prompt` 真实模型结果已保存，不是 fallback。
- [ ] 原始 Qwen 的 pass@1/4/8/16/32 已完成。
- [ ] GRPO v4 的 pass@1/4/8/16/32 已完成。
- [ ] 所有方法使用同一套 test split。
- [ ] 所有答案由 verifier 自动判定。
- [ ] 结果 JSONL 和 metrics JSON 保存完整。
- [ ] `report/task4_baseline.md` 已完成。
- [ ] 报告中记录 generation 参数。
- [ ] 如果跳过 SFT-only，报告中说明原因。

## 不要做的事

- 不要用 fallback completion 当正式结果。
- 不要人工挑选正确答案。
- 不要每个 N 重新采样后直接比较 pass@N。
- 不要混用不同 test split。
- 不要把 v8/v9 CB 当作主结果；主 GRPO checkpoint 是 v4。
- 不要只报告 accuracy，不保存 JSONL 和 generation config。

