# 任务五：结果聚合、可视化与错误分析

## 1. 范围与数据来源

任务五负责聚合已完成的评估结果，不重新训练模型，也不人工挑选答案。主结果使用 handoff 中指定的主要输出：

- `outputs/eval/qwen_base_bestof_curve/`
- `outputs/eval/v4_grpo_bestof_curve/`
- `outputs/baselines/`

可复现聚合入口为 `scripts/generate_task5_artifacts.py`。核心实现已拆分到 `evaluation/`：结果聚合在 `aggregate_results.py`，错误分析与错误 case 导出在 `error_analysis.py`，CLI 编排与绘图在 `evalutation.py`。该流程读取已有结果文件，核查必需数据源，将任务五产物写入 `results/task5/`，并将失败样例及原因写入 `outputs/error_cases.jsonl`。

关键生成文件：

- 主结果表：`results/task5/tables/main_results.md`
- 提示基线表：`results/task5/tables/prompt_baselines.md`
- 错误类型统计：`results/task5/tables/error_type_stats.md`
- 失败诊断表：`results/task5/tables/failure_diagnostics.md`
- 消融附录表：`results/task5/tables/ablation_appendix.md`
- 错误 case JSONL：`outputs/error_cases.jsonl`
- manifest 与源文件核查：`results/task5/manifest.json`、`results/task5/tables/source_file_audit.md`

### `generate_task5_artifacts.py` 调用说明

在项目根目录、并完成依赖安装后，先加载虚拟环境再运行：

```bash
source .venv/bin/activate
python scripts/generate_task5_artifacts.py
```

默认配置会读取 `outputs/` 下的评估和 baseline 结果，读取 `results/` 下的训练指标，并把任务五表格、图表和 manifest 写入 `results/task5/`。脚本还会导出失败样例到 `outputs/error_cases.jsonl`。

常用样例：

```bash
# 只生成表格、manifest 和错误样例，不重新绘图
python scripts/generate_task5_artifacts.py --skip-plots

# 指定输入输出目录，适合在临时目录或备份结果上复现
python scripts/generate_task5_artifacts.py \
  --outputs-dir outputs \
  --results-dir results \
  --output-dir results/task5
```

成功运行后终端会输出类似：

```text
Wrote Task 5 artifacts to /path/to/NLP_Final/results/task5
Main rows: 6; prompt rows: 9; error rows: 96
Reward curve source: /path/to/NLP_Final/results/grpo/training_metrics.jsonl (32 rows)
```

如果缺少必要源文件，脚本会停止并列出缺失路径。可先查看 `results/task5/tables/source_file_audit.md` 或检查 `outputs/eval/`、`outputs/baselines/` 是否完整。

## 2. 实验设置

评估任务是 24 点求解：给定四个数字，模型必须恰好使用每个数字一次，并只使用 `+`、`-`、`*`、`/` 和括号构造一个结果等于 24 的表达式。

评估划分如下：

| 划分 | 样本数 | 说明 |
|---|---:|---|
| `test_id` | 150 | 分布内可解测试题 |
| `test_hard100` | 200 | 高难度可解题 |
| `test_ood` | 150 | 分布外可解题 |

主结果比较的方法包括：

- **Base Qwen**：`Qwen2.5-1.5B-Instruct`
- **GRPO v4**：SFT 预热 + shaped reward GRPO，使用 Hugging Face TRL `GRPOTrainer`
- **Prompt baselines**：zero-shot、few-shot CoT 和 ToT-style prompt，均为 `N=1`
- **Best-of-N**：最多采样 `N=32` 个候选，并由验证器自动选择

生成参数沿用任务四设置：`temperature=0.7`、`top_p=0.9`、`max_new_tokens=256`、`seed=65`。所有 pass rate 均由验证器自动计算，没有人工选择答案。

## 3. 主结果

| 方法 | 模型 | 划分 | 样本数 | pass@1 | pass@4 | pass@8 | pass@16 | pass@32 | valid_expr@32 | format@32 | mean_reward@32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best-of-N | Base Qwen | test_id | 150 | 3.33% | 6.67% | 10.00% | 15.33% | 26.00% | 100.0% | 98.7% | 0.86 |
| Best-of-N | Base Qwen | test_hard100 | 200 | 0.50% | 1.50% | 3.50% | 6.50% | 14.00% | 99.5% | 99.5% | 0.74 |
| Best-of-N | Base Qwen | test_ood | 150 | 0.67% | 0.67% | 6.00% | 11.33% | 24.00% | 100.0% | 100.0% | 0.84 |
| Best-of-N | GRPO v4 | test_id | 150 | 4.00% | 10.00% | 14.67% | 24.67% | 34.00% | 100.0% | 99.3% | 0.94 |
| Best-of-N | GRPO v4 | test_hard100 | 200 | 2.50% | 5.50% | 11.50% | 16.50% | 26.50% | 100.0% | 100.0% | 0.86 |
| Best-of-N | GRPO v4 | test_ood | 150 | 3.33% | 6.67% | 13.33% | 24.00% | 34.00% | 100.0% | 100.0% | 0.94 |

主要观察：

1. Best-of-N 在所有划分上都显著提升性能。Base Qwen 在 `test_id` 上从 3.33% 提升到 26.00%，GRPO v4 从 4.00% 提升到 34.00%。
2. GRPO v4 在所有划分和所有 `N` 上均优于 Base Qwen。`N=32` 时最大提升出现在 `test_hard100`：26.50% 对 14.00%，提升 12.50 个百分点。
3. `N=32` 时合法表达式率基本已解决。剩余差距主要不是格式问题，而是能否找到精确等于 24 的表达式。

## 4. 图表解读

### pass@N 曲线

![pass@N 曲线](../results/task5/figures/pass_at_n_curve.png)

曲线表明，额外测试时计算能够发现单次采样很难命中的正确候选。GRPO v4 在三个划分上的曲线均高于 Base Qwen。hard 划分仍最困难，但也是 GRPO 增益最明显的划分。

### 准确率柱状图

![准确率柱状图](../results/task5/figures/accuracy_bar.png)

仅使用 prompt 的方法在 `N=1` 下基本停留在 0-3%。Best-of-N 明显优于 prompt 工程，而 GRPO v4 + Best-of-N 给出最强主结果。

### 错误类型分布

![错误类型分布](../results/task5/figures/error_type_distribution.png)

在 `N=1` 时，失败原因包括缺少答案标签、非法字符和数字不匹配。到 `N=32` 时，被选中的失败样本几乎全部是算术错误。这说明验证器引导的选择基本解决了表层格式问题。

### 奖励曲线

![奖励曲线](../results/task5/figures/reward_curve.png)

训练奖励曲线来自 `results/grpo/training_metrics.jsonl`，共解析出 32 行指标。奖励值存在波动，但日志片段中没有数值异常，训练过程在该段保持稳定。

## 5. Prompt Baseline 结果

| 方法 | 模型 | 划分 | 样本数 | 正确数 | 准确率 | 合法表达式率 | 主要错误 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | Base Qwen | test_id | 150 | 3 | 2.00% | 39.3% | arithmetic_error(56), illegal_chars(45), number_mismatch(27) |
| Zero-shot | Base Qwen | test_hard100 | 200 | 2 | 1.00% | 27.5% | arithmetic_error(53), number_mismatch(51), illegal_chars(49) |
| Zero-shot | Base Qwen | test_ood | 150 | 1 | 0.67% | 34.0% | arithmetic_error(50), illegal_chars(45), number_mismatch(35) |
| Few-shot CoT | Base Qwen | test_id | 150 | 4 | 2.67% | 59.3% | arithmetic_error(85), number_mismatch(55), illegal_chars(6) |
| Few-shot CoT | Base Qwen | test_hard100 | 200 | 2 | 1.00% | 42.0% | number_mismatch(98), arithmetic_error(82), illegal_chars(15) |
| Few-shot CoT | Base Qwen | test_ood | 150 | 1 | 0.67% | 58.0% | arithmetic_error(86), number_mismatch(53), illegal_chars(10) |
| ToT-style prompt | Base Qwen | test_id | 150 | 3 | 2.00% | 20.7% | illegal_chars(59), number_mismatch(52), arithmetic_error(28) |
| ToT-style prompt | Base Qwen | test_hard100 | 200 | 2 | 1.00% | 15.0% | illegal_chars(86), number_mismatch(61), arithmetic_error(28) |
| ToT-style prompt | Base Qwen | test_ood | 150 | 0 | 0.00% | 13.3% | illegal_chars(69), number_mismatch(50), arithmetic_error(20) |

Few-shot CoT 能改善合法表达式率，但准确率提升不明显。ToT-style prompt 增加了推理文本长度，反而更容易破坏格式约束。

## 6. 错误分析

最关键的诊断来自 `N=32` 失败模式：

| 模型 | 划分 | 失败数 | 平均合法候选数 | 常见错误结果 |
|---|---:|---:|---:|---|
| Base Qwen | test_id | 111 | 10.27 | 72(4), 47(3), 20(3), 90(2), 63(2) |
| Base Qwen | test_hard100 | 172 | 9.15 | 40(5), 35(5), 28(5), 36(5), 18(4) |
| Base Qwen | test_ood | 114 | 10.13 | 22(6), 33(4), 36(4), 5(4), 18(4) |
| GRPO v4 | test_id | 99 | 24.01 | 21(4), 48(4), 22(4), 16(4), 8(4) |
| GRPO v4 | test_hard100 | 147 | 19.78 | 22(10), 8(6), 27(5), 35(5), 13(4) |
| GRPO v4 | test_ood | 99 | 20.26 | 12(4), 8(4), 15(4), 3(3), 18(3) |

关键发现：

- GRPO v4 在失败题目中也能生成更多合法候选。以 `test_hard100` 为例，失败样本平均合法候选数从 9.15 提升到 19.78。
- 失败样本中虽然存在合法可执行候选，但没有候选精确等于 24。因此瓶颈转移为算术搜索。
- `test_hard100` 失败样本常包含两位数和重复数字，需要更精确的表达式构造能力。
- GRPO v4 在困难题上的错误结果常接近 24，例如 22 和 27；Base Qwen 的错误结果更加分散。

## 7. 消融与附录说明

完整消融附录位于 `results/task5/tables/ablation_appendix.md`。这些结果不作为主结果，因为 handoff 明确要求主结果优先使用 Base Qwen 与 GRPO v4。

需要注意：

- `cb_grpo_v8_bestof_curve/` 和 `mixed_cb_v9_bestof_curve/` 仅作为附录、负结果或诊断实验。
- 它们不作为主要 GRPO 结果展示。
- 项目原则保持不变：GRPO 训练使用 Hugging Face TRL `GRPOTrainer`，不新增自定义 GRPO/PPO trainer。

## 8. 不可解样本检查

根据作业要求，我们补充评估了 `test_unsolvable`，用于检查模型是否会在无解输入上瞎编出能够通过 verifier 的表达式。该集合包含 200 条不可解数字组合，不参与训练。任何 verifier 判定为正确的输出都记为 false positive。

本检查使用 N=1、`max_new_tokens=64` 的 batched 推理，采样参数为 `temperature=0.7`、`top_p=0.9`、`seed=65`。

| 模型 | 样本数 | false positive rate | valid expression rate | format rate | 主要错误类型 |
| --- | ---: | ---: | ---: | ---: | --- |
| Base Qwen | 200 | **0.00%** | 9.50% | 15.00% | missing_answer(168), arithmetic_error(19), illegal_chars(8), number_mismatch(5) |
| GRPO v4 | 200 | **0.00%** | 75.00% | 89.00% | arithmetic_error(150), number_mismatch(23), missing_answer(16), illegal_chars(11) |

结果说明：严格 verifier 没有放过无解样本上的错误表达式，Base Qwen 和 GRPO v4 的 false positive 都为 0。GRPO v4 在无解样本上仍明显更会输出格式正确、可执行的表达式，但这些表达式不会被误判为正确答案。

## 9. 核心结论

1. 验证器引导的 Best-of-N 是最主要的性能提升来源，能把很低的单次采样准确率转化为更高的 pass@32。
2. GRPO v4 相比 Base Qwen 改善了候选质量，在困难题上尤其明显。
3. 在严格验证器约束下，仅靠 prompt 工程不足以解决 24 点任务。
4. 高 `N` 下表层格式错误基本消失，剩余挑战是精确算术表达式搜索。
5. 不可解样本检查中，Base Qwen 和 GRPO v4 的 verifier false positive 均为 0。
6. 所有任务五产物均可通过 `scripts/generate_task5_artifacts.py` 从已有结果文件复现；不可解样本补充结果位于 `outputs/eval/unsolvable_batched_n1/`。

## 10. 报告进度

目前报告初版已经完成，导出的 PDF 位于 `report/final_report.pdf`。报告基于 typst 撰写，源代码及引用素材位于 `report/final` 文件夹下。

基于实验结果与前四个任务的总结报告，除了 Conclusion 一章，其他章节均已撰写了初稿，各章节负责人可以在此基础上修改或重写，初稿内容仅供参考，如果有写错的地方请指出或直接修改 (:

可以在 VsCode 内安装 Tinymist Typst 插件，具有完整的实时预览和导出功能。语法可以参考已经写完的部分，基本上与 markdown 差不多，如果写起来不顺手的话可以写成 markdown 版的，我后面再迁移。
