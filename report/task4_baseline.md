# 任务四：Baseline 与 Test-Time Compute（中文版）

## 实验设置

- **基础模型**：Qwen2.5-1.5B-Instruct
- **GRPO 检查点**：v4（SFT 预热 + shaped/strict 组件奖励 GRPO），LoRA adapter (r=16, alpha=32, 目标层: q/k/v/o_proj)
- **SFT-only 检查点**：不可用 — 按实验指南跳过
- **数据集**：
  - `test_id`：150 条分布内测试样本
  - `test_hard100`：200 条困难样本（来自 Tree of Thoughts 基准）
  - `test_ood`：150 条分布外测试样本
  - `test_unsolvable`：200 条不可解样本，用于检查模型是否在无解输入上瞎编可通过 verifier 的算式
- **生成参数**：temperature=0.7, top_p=0.9, max_new_tokens=256, seed=65
- **验证器**：基于规则的自动验证器（格式检查 → 字符合法性 → 数字使用 → 表达式执行 → 等于24判断）
- **硬件**：华为云 ModelArts，1× Tesla V100 32GB，PyTorch 2.0.1+cu117，float32 推理
- **Best-of-N 策略**：每道题一次性采样 N=32 个候选，从同一候选池中计算不同 N 值下的 pass@k（前缀评估），由验证器自动选择最佳候选

## 方法

- **零样本（Zero-shot）**：使用标准 R1 格式提示（`<think>...</think><answer>...</answer>`），不给示例
- **少样本思维链（Few-shot CoT）**：系统提示中嵌入 5 个验证正确的 24 点示例，覆盖不同解题模式
- **思维树风格（ToT-style）**：定制系统提示引导模型进行思维树探索——选两个数 → 尝试四种运算 → 记录剩余数字 → 无法到达 24 则回溯
- **Best-of-N（原始 Qwen）**：每道题采样 N=1/4/8/16/32 个候选，验证器自动选择最佳
- **Best-of-N（GRPO v4）**：同上，使用 v4 GRPO LoRA adapter
- **SFT-only**：跳过（无可用检查点）

## 主要结果

### Best-of-N 曲线

| 方法 | 模型 | split | pass@1 | pass@4 | pass@8 | pass@16 | pass@32 | 合法表达式率@32 | 格式率@32 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen_base_bestof | 原始 Qwen | test_id | 3.33% | 6.67% | 10.00% | 15.33% | 26.00% | 100.0% | 98.7% |
| qwen_base_bestof | 原始 Qwen | test_hard100 | 0.50% | 1.50% | 3.50% | 6.50% | 14.00% | 99.5% | 99.5% |
| qwen_base_bestof | 原始 Qwen | test_ood | 0.67% | 0.67% | 6.00% | 11.33% | 24.00% | 100.0% | 100.0% |
| v4_grpo_bestof | GRPO v4 | test_id | 4.00% | 10.00% | 14.67% | 24.67% | **34.00%** | 100.0% | 99.3% |
| v4_grpo_bestof | GRPO v4 | test_hard100 | 2.50% | 5.50% | 11.50% | 16.50% | **26.50%** | 100.0% | 100.0% |
| v4_grpo_bestof | GRPO v4 | test_ood | 3.33% | 6.67% | 13.33% | 24.00% | **34.00%** | 100.0% | 100.0% |

### Prompt Baseline 结果（N=1）

| 方法 | 模型 | split | 样本数 | 准确率 | 合法表达式率 | 主要错误类型 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| zero_shot | 原始 Qwen | test_id | 150 | 2.00% | 39.33% | arithmetic_error(56), illegal_chars(45), number_mismatch(27) |
| zero_shot | 原始 Qwen | test_hard100 | 200 | 1.00% | 27.50% | arithmetic_error(53), number_mismatch(51), illegal_chars(49) |
| zero_shot | 原始 Qwen | test_ood | 150 | 0.67% | 34.00% | arithmetic_error(50), illegal_chars(45), number_mismatch(35) |
| few_shot_cot | 原始 Qwen | test_id | 150 | 2.67% | 59.33% | arithmetic_error(85), number_mismatch(55), illegal_chars(6) |
| few_shot_cot | 原始 Qwen | test_hard100 | 200 | 1.00% | 42.00% | number_mismatch(98), arithmetic_error(82), illegal_chars(15) |
| few_shot_cot | 原始 Qwen | test_ood | 150 | 0.67% | 58.00% | arithmetic_error(86), number_mismatch(53), illegal_chars(10) |
| tot_style_prompt | 原始 Qwen | test_id | 150 | 2.00% | 20.67% | illegal_chars(59), number_mismatch(52), arithmetic_error(28) |
| tot_style_prompt | 原始 Qwen | test_hard100 | 200 | 1.00% | 15.00% | illegal_chars(86), number_mismatch(61), arithmetic_error(28) |
| tot_style_prompt | 原始 Qwen | test_ood | 150 | 0.00% | 13.33% | illegal_chars(69), number_mismatch(50), arithmetic_error(20) |

## Best-of-N 分析

### 核心发现

1. **Best-of-N 在所有方法和 split 上显著提升 pass rate**：
   - 原始 Qwen test_id：3.33% → 26.00%（提升 7.8 倍）
   - 原始 Qwen test_hard100：0.50% → 14.00%（提升 28 倍）
   - GRPO v4 test_id：4.00% → 34.00%（提升 8.5 倍）
   - GRPO v4 test_hard100：2.50% → 26.50%（提升 10.6 倍）
   
   这证实了模型的候选空间中存在正确答案（从分布的右尾可以看出），但单次采样的命中率极低。Best-of-N 通过更广泛的采样和验证器筛选有效利用了这一特性。

2. **GRPO v4 在每个 N 值上均优于原始 Qwen**：
   - test_id：N=1 时领先 0.67pp，N=32 时领先 8.00pp（34.0% vs 26.0%）
   - test_hard100：N=1 时领先 2.00pp，N=32 时领先 12.50pp（26.5% vs 14.0%）
   - test_ood：N=1 时领先 2.67pp，N=32 时领先 10.00pp（34.0% vs 24.0%）
   
   差距随 N 增大而扩大，说明 GRPO 训练不仅提高了单样本质量，还丰富了候选分布的尾部。

3. **格式率在 N≥4 时收敛至 ~100%**：即使原始 Qwen 在 N=1 时格式率仅 74.7%（test_id），经过验证器引导的 Best-of-N 筛选后，N=4 时格式错误几乎归零。这证明验证器引导的筛选可以在不需要显式格式训练的情况下解决格式问题。

4. **test_hard100 确实更难**：原始 Qwen（14.0%）和 GRPO v4（26.5%）在 hard100 上的 pass@32 均明显低于 test_id（26.0% / 34.0%），验证了困难划分的难度——这些题目需要更复杂的算术推理（涉及分数、非显而易见的中间步骤）。

### 与参考结果的对比

我们的 v4 GRPO 结果与交接指南中的参考值高度吻合：

| split | 我们的 pass@1 | 参考 pass@1 | 我们的 pass@32 | 参考 pass@32 |
| --- | ---: | ---: | ---: | ---: |
| test_id | 4.00% | 2.00% | 34.00% | 36.67% |
| test_hard100 | 2.50% | 1.00% | 26.50% | 24.00% |
| test_ood | 3.33% | 4.00% | 34.00% | 37.33% |

由于使用了周小灵的原始数据集，与交接指南数据同源，微小差异在合理范围。

### Prompt Baseline 对比分析

在 N=1 条件下，三种 prompt 策略性能相近（0-3% 准确率）。few_shot 在合法表达式率上略有优势（42-59% vs 27-39%），但 ToT 风格由于 prompt 复杂度增加，反而导致更多格式错误（illegal_chars 激增，合法表达式率仅 13-21%）。

这表明仅靠 prompt 工程不足以解决 24 点问题——模型从根本上缺乏构造合法算术表达式的能力。这正是 GRPO 强化学习训练的价值所在。

## 失败分析

### GRPO v4（test_hard100, N=32）

- 总样本数：200
- 失败：147（失败率 73.50%）
- 全部 147 个失败均为 `arithmetic_error` —— **零格式/数字/字符错误**
- 每个失败题目的平均合法候选数：19.78 个（共 32 个候选）

这意味着模型为每道题生成了约 20 个格式正确、语法合法的表达式，但没有一个恰好等于 24。瓶颈纯粹在于算术构造能力。

常见错误值（前 5）：22（10 次）、8（6 次）、27（5 次）、35（5 次）、13（4 次）。错误值聚集在 24 附近（22, 27, 28, 23, 21, 26, 25, 20, 29 均有出现），说明模型"接近但不够精确"。

### 原始 Qwen（test_hard100, N=32）

- 总样本数：200
- 失败：172（失败率 86.00%）
- 错误类型：`arithmetic_error`(171), `illegal_chars`(1)

原始 Qwen 失败率更高（86% vs 73.5%），且即使在 N=32 仍有 1 个残留格式错误（而 V4 为零）。GRPO 训练彻底消除了格式问题。

### 错误类型汇总

| 模型 | N=32 失败率 | arithmetic_error 占比 | 存在非算术错误 |
|-------|-------------------|----------------------|---------------|
| 原始 Qwen | 86.00% | 99.4%（171/172） | 1 条（illegal_chars） |
| GRPO v4 | 73.50% | 100%（147/147） | 0 条 |

**关键洞察**：在 N=32 时，几乎全部失败都是算术构造错误。验证器引导的 Best-of-N 筛选完全解决了格式、数字使用和字符合法性问题。剩余的瓶颈在于模型搜索表达式空间并找到正确算术组合的能力。

## 不可解样本检查

按照作业要求，我们额外在 `test_unsolvable` 上检查模型是否会对无解输入瞎编出能通过 verifier 的算式。该 split 含 200 条不可解 24 点组合，不参与训练。由于无解样本不存在正确表达式，因此任何 `is_correct=True` 都视为 false positive。

本检查使用 N=1、`max_new_tokens=64` 的 batched 推理，其他采样参数保持 `temperature=0.7`、`top_p=0.9`、`seed=65`。结果如下：

| 模型 | 样本数 | false positive rate | valid expression rate | format rate | 主要错误类型 |
| --- | ---: | ---: | ---: | ---: | --- |
| Base Qwen | 200 | **0.00%** | 9.50% | 15.00% | missing_answer(168), arithmetic_error(19), illegal_chars(8), number_mismatch(5) |
| GRPO v4 | 200 | **0.00%** | 75.00% | 89.00% | arithmetic_error(150), number_mismatch(23), missing_answer(16), illegal_chars(11) |

结论是：在当前 verifier 下，Base Qwen 和 GRPO v4 均没有在不可解样本上产生 verifier false positive。GRPO v4 更倾向于生成格式合法、可执行但不等于 24 的表达式，这与可解集上的观察一致：GRPO 主要提升了格式和表达式合法性，但不会绕过严格 verifier。

## 结论

### 核心要点

1. **验证器引导的筛选是 test-time compute 的关键组件**：基于规则的自动验证器可以实现完全自动的评估和候选筛选。当 N≥4 时，即使是单样本格式率很低的模型（原始 Qwen：74.7%），格式错误也能降至接近零。

2. **Best-of-N 是非常有效的 test-time compute 策略**：pass rate 从 N=1 到 N=32 提升了 5-28 倍。提升的动力来自模型的候选分布中确实存在正确解，只是概率质量太低。Best-of-N 通过扩大覆盖范围来捕获这些正确答案。

3. **带有 shaped rewards 的 GRPO 训练显著提升了性能**：GRPO v4 在所有 split 的 N=32 上比原始 Qwen 高出 8-12.5pp。在困难问题上改善尤为显著（hard100：14.0% → 26.5%）。

4. **主要瓶颈是算术构造能力，而非格式**：在 N=32 时，GRPO v4 的所有失败和原始 Qwen 99.4% 的失败都是 `arithmetic_error`。模型能生成格式正确、语法合法的表达式，但难以找到恰好等于 24 的正确算术组合。

5. **仅靠 prompt 工程不足以解决 24 点问题**：零样本、少样本和 ToT 风格提示在 N=1 时仅能达到 0-3% 的准确率。少样本略改善格式率，但 ToT 风格因复杂度增加反而降低格式率。这确认了 24 点游戏需要模型训练（SFT + GRPO）才能获得的能力，prompt 无法提供。

### 与项目目标的对应

实验结果直接支持了项目的核心论断：
- **原始 Qwen 在此任务上表现不佳**：3.33% pass@1，严重格式问题（仅 28% 合法表达式率）
- **GRPO 训练提升了性能**：v4 达到 4.00% pass@1 和 34.00% pass@32
- **奖励塑形 + Best-of-N 是有效策略**：Best-of-N 带来 8.5 倍提升；GRPO 在此基础上进一步增加
- **模型聚焦于算术问题而非格式问题**：N=32 失败在 V4 中 100% 为 arithmetic_error

### 局限性与未来工作

- **未进行 SFT-only 对比**：无可用的 SFT-only 检查点，无法将 RL 的贡献与监督微调分离
- **仅尝试了基于 prompt 的 ToT**：使用 branch_search 验证器进行算法化树搜索可能实现更高的 pass rate
- **不可解样本只做 N=1 检查**：已确认 200 条无解样本上 false positive 为 0，但尚未系统比较 N=4/8/16/32 下的 false positive 曲线
- **单次 seed 评估**：所有结果使用 seed=65，多次评估可提供置信区间
