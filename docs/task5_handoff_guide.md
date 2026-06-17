# 任务五交接指南：评估聚合、可视化与报告总编

> 撰写人：赵知鱼（任务四）
> 目标读者：任朱明（任务五 — 评估聚合、可视化、错误分析、报告/PPT/视频总编）
> 状态：任务一/二/三/四均已完成，所有结果文件就绪

---

## 一、任务五角色定位

你不只是"排版 + 剪视频"。根据实验指导手册，任务五是**实验结果负责人 + 报告展示总编**，需要：

1. 聚合任务一（GRPO 训练）和任务四（Baseline / Best-of-N）的所有实验结果
2. 统一对比不同方法的性能
3. 生成主结果表、准确率柱状图、pass@N 曲线、错误类型分布图
4. 撰写错误分析
5. 整合每个人的报告小节为最终报告
6. 制作 PPT（9 页）和 10 分钟展示视频

所有 GPU 工作已完成，后续全部在本地 CPU 上操作。

---

## 二、各组交付物总览

### 任务一（周小灵：GRPO 训练）
| 产物 | 路径 |
|------|------|
| 训练入口 | `src/grpo/train_trl_grpo.py` |
| GRPO 配置 | `configs/grpo_trl.yaml` |
| Reward 函数 | `src/grpo/reward_funcs.py` |
| 训练日志 | `results/grpo/`、`results/sft/` |
| v4 checkpoint | `checkpoints/grpo_24game_sft_warmup_v4/`（LoRA adapter） |
| v8/v9 消融 | `outputs/eval/cb_grpo_v8_bestof_curve/`、`mixed_cb_v9_bestof_curve/` |
| SFT 对比 | `outputs/eval/sft_warmup_v4*/`、`outputs/eval/targeted_sft_v7_bestof_curve/` |
| 早期实验 | `outputs/eval/curriculum_v3/`、`v2_hard_heavy/`、`multi_sft_warmup_v6/` |

### 任务二（高诗奇：数据与 Prompt）
| 产物 | 路径 |
|------|------|
| 测试数据 | `data/processed2/test_id_24game.jsonl`（150 条） |
| 困难数据 | `data/processed2/test_hard100_24game.jsonl`（200 条） |
| OOD 数据 | `data/processed2/test_ood_24game.jsonl`（150 条） |
| 不可解数据 | `data/processed2/test_unsolvable_24game.jsonl`（200 条） |
| 数据统计 | `data/processed2/data_statistics.md` |
| Prompt 模板 | `src/prompts/r1_prompt.py` |

### 任务三（李雅茜：Verifier / Reward）
| 产物 | 路径 |
|------|------|
| 验证器 | `src/verifier/check_24.py`、`parser.py`、`reward.py` |
| Reward 函数 | `src/grpo/reward_funcs.py` |
| 单元测试 | `tests/test_verifier.py` |
| 任务三报告 | `report/task3_verifier_reward.md` |

### 任务四（赵知鱼：Baseline / Test-Time Compute）
| 产物 | 路径 |
|------|------|
| Baseline 脚本 | `src/baseline/run_zero_shot.py`、`run_few_shot.py`、`run_tot_style.py` |
| 聚合脚本 | `scripts/aggregate_task4_results.py` |
| 主报告（中文） | `report/task4_baseline.md` |
| 失败分析 ×2 | `report/task4_v4_hard100_pass32_failure_report.md`、`task4_qwen_base_hard100_pass32_failure_report.md` |
| 验收清单 | `docs/任务四_验收清单.md` |
| Base Qwen Best-of-N | `outputs/eval/qwen_base_bestof_curve/`（40 文件，3 splits × N=1/4/8/16/32） |
| V4 GRPO Best-of-N | `outputs/eval/v4_grpo_bestof_curve/`（40 文件，3 splits × N=1/4/8/16/32） |
| Prompt Baselines | `outputs/baselines/`（9 JSONL：3 methods × 3 splits） |

---

## 三、任务四结果详解（直接用于任务五的主结果）

### 3.1 统一的 Best-of-N 曲线（最重要）

**文件**：`outputs/eval/qwen_base_bestof_curve/*_curve.csv` 和 `outputs/eval/v4_grpo_bestof_curve/*_curve.csv`

每个 CSV 格式：
```csv
split,method,n,pass_at_n,valid_expr_rate,format_rate,mean_reward
test_id,qwen_base_bestof_curve,1,0.0333,0.28,0.7467,0.3153
...
```

**主结果汇总**（来源：`report/task4_baseline.md`）：

| 方法 | split | pass@1 | pass@4 | pass@8 | pass@16 | pass@32 |
|------|-------|--------|--------|--------|---------|---------|
| Base Qwen | test_id | 3.33% | 6.67% | 10.00% | 15.33% | **26.00%** |
| Base Qwen | test_hard100 | 0.50% | 1.50% | 3.50% | 6.50% | **14.00%** |
| Base Qwen | test_ood | 0.67% | 0.67% | 6.00% | 11.33% | **24.00%** |
| GRPO v4 | test_id | 4.00% | 10.00% | 14.67% | 24.67% | **34.00%** |
| GRPO v4 | test_hard100 | 2.50% | 5.50% | 11.50% | 16.50% | **26.50%** |
| GRPO v4 | test_ood | 3.33% | 6.67% | 13.33% | 24.00% | **34.00%** |

### 3.2 Prompt Baseline（N=1 对比）

**文件**：`outputs/baselines/{method}_{split}.jsonl`

以标准 result JSONL 格式存储，每条包含 `is_correct`, `valid_expr`, `error_type` 等字段。使用 `scripts/aggregate_task4_results.py` 统计。

| 方法 | test_id | test_hard100 | test_ood |
|------|---------|-------------|----------|
| zero_shot | 2.00% | 1.00% | 0.67% |
| few_shot_cot | 2.67% | 1.00% | 0.67% |
| tot_style_prompt | 2.00% | 1.00% | 0.00% |

### 3.3 每个 split 的完整文件结构

以 `outputs/eval/qwen_base_bestof_curve/` 为例（v4 目录结构相同）：

```
qwen_base_bestof_curve/
├── test_id_curve.csv              ← pass@N 曲线（最关键）
├── test_id_summary.json           ← 汇总
├── test_id_n32_candidates.jsonl   ← N=32 全部候选
├── test_id_pass{1,4,8,16,32}.jsonl       ← 每个 N 筛选后的结果
├── test_id_pass{1,4,8,16,32}_metrics.json ← 每个 N 的统计指标
├── test_hard100_* (同上 13 文件)
├── test_ood_* (同上 13 文件)
```

**聚合时优先读 `*_metrics.json` 和 `*_curve.csv`**（交接指南建议）。

---

## 四、任务一已有结果（用于对比与消融）

任务一同学在 `outputs/eval/` 下留下了多个目录，有些是完整 Best-of-N 曲线，有些是单点评估：

### 完整 Best-of-N 曲线（可与任务四直接对比）

| 目录 | 内容 | 用途 |
|------|------|------|
| `sft_warmup_v4_bestof_curve/` | SFT 预热 v4 的 Best-of-N 曲线 | SFT-only vs GRPO 对比 |
| `targeted_sft_v7_bestof_curve/` | 定向 SFT v7 的 Best-of-N 曲线 | 消融实验 |
| `cb_grpo_v8_bestof_curve/` | CB-GRPO v8 的 Best-of-N 曲线 | 负结果参考 |
| `mixed_cb_v9_bestof_curve/` | 混合 CB-GRPO v9 的 Best-of-N 曲线 | 负结果参考 |

### 单点评估（pass@1/4/8）

| 目录 | 内容 |
|------|------|
| `sft_warmup_v4/` | SFT v4 pass@1/4/8 |
| `sft_oracle_multi_v5/` | 多任务 SFT v5 pass@1/4/8 |
| `multi_sft_warmup_v6/` | 多 SFT v6 pass@1/4/8 |
| `curriculum_v3/` | 课程学习 v3 pass@1/4/8 |
| `v2_hard_heavy/` | v2 困难侧重 pass@1/4/8 |
| `sft_warmup_v4_bestof_16_32/` | SFT v4 pass@16/32 |

> **建议**：主结果表优先放 Base Qwen vs GRPO v4 的完整 Best-of-N（任务四出品），其他作为消融实验附录。

---

## 五、如何使用聚合脚本

### 快速查看所有 Best-of-N 和 Baseline 结果

```bash
cd /home/zzy/NLP/NLP_Final
export PYTHONPATH=/home/zzy/NLP/NLP_Final
python scripts/aggregate_task4_results.py outputs/
```

输出：Markdown 格式的 Best-of-N 表和 Prompt Baseline 表。

### 统计任意 JSONL（标准 result 格式）

```bash
python - <<'PY'
import json
from pathlib import Path
from collections import Counter

for path in sorted(Path("outputs/baselines").glob("*.jsonl")):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    total = len(rows)
    correct = sum(r.get("is_correct") for r in rows)
    valid = sum(r.get("valid_expr") for r in rows)
    errors = Counter(r.get("error_type") for r in rows)
    print(f"{path.name}: {correct}/{total} ({correct/total*100:.1f}%), "
          f"valid_expr={valid/total*100:.1f}%, top_errors={errors.most_common(3)}")
PY
```

---

## 六、需要生成的图表

按照实验指导手册 §八-任务五，至少需要：

### 1. pass_at_n_curve.png（最重要）
- **数据源**：各目录下的 `*_curve.csv`
- **内容**：横轴 N（1/4/8/16/32），纵轴 pass@N，两条线（Base Qwen + GRPO v4），三张子图（test_id / test_hard100 / test_ood）
- **核心发现**：Best-of-N 显著提升，GRPO v4 始终优于 Base Qwen，hard100 差距最大

### 2. accuracy_bar.png
- **数据源**：各方法 pass@1 和 pass@32
- **内容**：分组柱状图，对比 zero_shot / few_shot / ToT / Base Best-of-N / V4 Best-of-N
- **核心发现**：Prompt 工程几乎无效，Best-of-N 大幅提升，GRPO 训练在此基础上再加成

### 3. error_type_distribution.png
- **数据源**：pass@1 和 pass@32 的 JSONL 文件（error_type 字段）
- **内容**：堆叠柱状图或饼图，对比 Base Qwen vs V4 的错误类型分布（format/illegal_chars/number_mismatch/arithmetic_error）
- **核心发现**：N=1 时格式错误主导，N=32 时算术错误独占

### 4. reward_curve.png（如有训练日志）
- **数据源**：`results/grpo/` 或 `results/sft/` 中的训练日志
- **来自任务一同学**

---

## 七、报告整合路线图

### 最终报告建议章节

| 章节 | 负责人 | 已有初稿 |
|------|--------|----------|
| 1. Introduction / Task Definition | 任务一 + 任务五 | — |
| 2. Dataset and Preprocessing | 任务二（高诗奇） | `data/processed2/data_statistics.md` |
| 3. Verifier and Reward Design | 任务三（李雅茜） | `report/task3_verifier_reward.md` |
| 4. Baselines and Test-Time Compute | 任务四（赵知鱼） | `report/task4_baseline.md` ✅ |
| 5. GRPO Training Method | 任务一（周小灵） | — |
| 6. Experiments and Results | 任务五（任朱明）主写 | 本文档 §三 + 各 `*_curve.csv` |
| 7. Error Analysis | 任务五主写 | `report/task4_*_failure_report.md` + 各 pass@1 JSONL |
| 8. Conclusion | 任务一 | — |
| 附录. Member Contributions | 任务五汇总 | — |

### 主结果表（建议格式）

| 方法 | 模型 | split | pass@1 | pass@4 | pass@8 | pass@16 | pass@32 | valid_expr@32 |
|------|------|-------|--------|--------|--------|---------|---------|--------------|
| Best-of-N | Base Qwen | test_id | 3.33% | 6.67% | 10.00% | 15.33% | 26.00% | 100.0% |
| Best-of-N | Base Qwen | test_hard100 | 0.50% | 1.50% | 3.50% | 6.50% | 14.00% | 99.5% |
| Best-of-N | Base Qwen | test_ood | 0.67% | 0.67% | 6.00% | 11.33% | 24.00% | 100.0% |
| Best-of-N | GRPO v4 | test_id | 4.00% | 10.00% | 14.67% | 24.67% | **34.00%** | 100.0% |
| Best-of-N | GRPO v4 | test_hard100 | 2.50% | 5.50% | 11.50% | 16.50% | **26.50%** | 100.0% |
| Best-of-N | GRPO v4 | test_ood | 3.33% | 6.67% | 13.33% | 24.00% | **34.00%** | 100.0% |
| Zero-shot | Base Qwen | test_id | 2.00% | — | — | — | — | — |
| Few-shot CoT | Base Qwen | test_id | 2.67% | — | — | — | — | — |
| ToT-style | Base Qwen | test_id | 2.00% | — | — | — | — | — |

---

## 八、PPT 建议（9 页，10 分钟视频）

实验指导手册 §十 已给出模板：

| 页码 | 标题 | 建议讲者 | 数据来源 |
|------|------|----------|----------|
| 1 | 项目标题与成员分工 | 任务五 | — |
| 2 | 任务背景：24 点与 RLVR | 任务一 | `说明/NLP大作业.md` |
| 3 | 数据集与 Prompt 构造 | 任务二 | `data/processed2/data_statistics.md` |
| 4 | Verifier 与 Reward Design | 任务三 | `report/task3_verifier_reward.md` |
| 5 | Baseline 与 Test-Time Compute | 任务四 | `report/task4_baseline.md`（主结果表 + Best-of-N 曲线） |
| 6 | GRPO Training Pipeline | 任务一 | 训练配置 |
| 7 | Training Stability & Ablation | 任务一 | 消融结果 |
| 8 | Main Results & Error Analysis | 任务五 | pass@N 图 + 错误分布图 |
| 9 | Conclusion & Contribution | 任务一 + 任务五 | — |

建议时间分配（共 10 分钟）：

| 时间 | 讲者 | 内容 |
|------|------|------|
| 0:00–1:00 | 任务一 | 任务背景、总体方法 |
| 1:00–2:00 | 任务二 | 数据集与 prompt |
| 2:00–3:20 | 任务三 | verifier 与 reward |
| 3:20–4:40 | 任务四 | baseline 与 best-of-N |
| 4:40–6:40 | 任务一 | GRPO 训练与稳定性 |
| 6:40–8:20 | 任务五 | 实验结果与错误分析 |
| 8:20–9:30 | 任务一 | 总结与局限 |
| 9:30–10:00 | 任务五 | 成员贡献与提交说明 |

---

## 九、注意事项

### 数据读取
- **优先读 `*_metrics.json`**：包含 pass_at_n、valid_expr_rate、format_rate、mean_reward、error_counts、total、success 字段
- **用 `*_curve.csv` 画图**：每行是 (split, method, n, pass_at_n, valid_expr_rate, format_rate, mean_reward)
- **Task 4 的 baseline JSONL 已含 `error_type` 字段**，直接 `Counter` 统计即可

### 报告写作要点（来自任务四已完成的实验分析）

在报告中重点强调三条核心结论（与交接指南一致）：

1. **Best-of-N 显著提升 pass rate**：候选空间存在正确答案，单次命中率低，扩大采样+验证器筛选大幅提升。Base Qwen test_id 从 3.33% → 26.00%（7.8×）。
2. **hard split 主要失败为 arithmetic error**：N=32 时 V4 失败 100% 为 arithmetic_error。瓶颈是表达式构造能力，不是格式。
3. **verifier-guided selection 是 test-time compute 关键组件**：自动评估+自动筛选，格式错误在 N≥4 时归零。

### 不要做的事
- 不要人工挑选正确答案（全部由 verifier 自动判定）
- 不要混用不同 test split（统一用 `data/processed2/`）
- 不要把 v8/v9 CB 当作主结果（主 GRPO checkpoint 是 v4）
- 不要只报告 accuracy 不报告 valid_expr_rate 和 error distribution
- 任务四的 pass@N 使用统一候选池前缀评估，不同 N 可直接比较

### 成员贡献百分比建议

按照实验指导手册建议：
- 任务一：22%（GRPO 训练与消融）
- 任务二：19.5%（数据与 Prompt）
- 任务三：20%（Verifier / Reward）
- 任务四：19.5%（Baseline / Test-Time Compute）
- 任务五：19%（评估聚合 / 可视化 / 总编）

---

## 十、速查：所有结果文件路径

```
outputs/eval/
├── qwen_base_bestof_curve/          ← 任务四 B1：原始 Qwen Best-of-N（主结果）
├── v4_grpo_bestof_curve/            ← 任务四 B2：GRPO v4 Best-of-N（主结果）
├── sft_warmup_v4_bestof_curve/      ← 任务一：SFT-only 曲线（对比用）
├── targeted_sft_v7_bestof_curve/    ← 任务一：SFT v7 消融
├── cb_grpo_v8_bestof_curve/         ← 任务一：CB-GRPO v8 消融（负结果）
├── mixed_cb_v9_bestof_curve/        ← 任务一：混合 CB v9 消融（负结果）
└── ... (其他早中期实验目录)

outputs/baselines/                    ← 任务四 B4：Prompt baselines（N=1）
report/
├── task4_baseline.md                  ← 任务四主报告
├── task4_v4_hard100_pass32_failure_report.md
├── task4_qwen_base_hard100_pass32_failure_report.md
└── task3_verifier_reward.md           ← 任务三报告

说明/
├── 实验指导手册.md
├── NLP大作业.md
├── 任务四交接指南.md
└── 任务四_验收清单.md
```
