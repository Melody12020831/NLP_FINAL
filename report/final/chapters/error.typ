#import "../amznotes-typst.typ":*
#import "@preview/tablem:0.3.0": tablem, three-line-table

= Error Analysis

上一章的主实验已经说明，verifier-guided Best-of-N 能显著提高 24 点任务的通过率，GRPO v4 也在所有测试数据集上优于 Base Qwen。然而，`pass@32` 仍然远未达到饱和：GRPO v4 在 `test_id` 和 `test_ood` 上仍有 66.00% 的样本失败，在 `test_hard100` 上失败率达到 73.50%。因此，本章进一步分析失败样本，讨论模型的能力瓶颈。

本章使用的错误类型来自前文介绍的验证器，定义见 @tab:error-types。每个模型输出都会经过答案提取、格式检查、合法字符检查、数字使用检查和安全执行，最终由验证器给出 `error_type` 或判定通过。错误分析基于已有评估结果的聚合。主要数据来源包括聚合脚本输出 `results/task5/tables/error_type_stats.md`、`results/task5/tables/failure_diagnostics.md` 以及 hard split 的失败样例报告。

== Error Type Shift

根据统计结果，我们发现错误类型分布随采样预算 N 和后训练方法的不同而发生显著变化。

- 单次采样时，Base Qwen 的失败原因比较分散，既包含缺少 answer 标签、非法字符和数字使用错误，也包含表达式合法但结果不等于 24 的算术错误。以 `test_id` 为例，Base Qwen 在 `N=1` 下失败 145 题，其中 `illegal_chars` 有 53 题，`missing_answer` 有 31 题，`number_mismatch` 有 24 题，`arithmetic_error` 有 37 题。这说明*原始模型在零训练状态下尚未稳定掌握任务输出协议和 24 点规则*。

- GRPO v4 改变了这种错误结构。在 `test_id` 的 `N=1` 结果中，GRPO v4 没有出现 `missing_answer`，`illegal_chars` 降到 8 题，`number_mismatch` 降到 6 题，但 `arithmetic_error` 增加到 112 题，占失败样本的 77.78%。这表明*训练后的模型更常生成格式完整、字符合法、数字使用正确的表达式，剩余错误更集中地落在算术构造层面*。

- 当采样预算增加到 `N=32`，verifier 的筛选作用更加明显。@tab:error-shift-summary 汇总了主模型在 `N=1` 和 `N=32` 下的代表性错误变化。对于 GRPO v4，三个测试数据集上的 `N=32` 失败样本全部为 `arithmetic_error`；对于 Base Qwen，`test_id` 和 `test_ood` 的 `N=32` 失败样本也全部为 `arithmetic_error`，只有 `test_hard100` 上还残留 1 个 `number_mismatch`。这说明*在较大的候选池中，格式、字符和数字使用错误基本能被验证器筛掉，真正限制最终成功率的是候选集合中是否出现过精确等于 24 的表达式*。

#{
  show table.cell: set text(size: 9pt)
  [
    #figure(
      three-line-table[
        | 模型 | 数据集 | N | 失败数 | 主要错误类型 | 解释 |
        |---|:---|---:|---:|:---|:---|
        | Base Qwen | `test_id` | 1 | 145 | `illegal_chars` 36.55%，`arithmetic_error` 25.52%，`missing_answer` 21.38% | 原始模型输出协议和游戏规则都不稳定 |
        | Base Qwen | `test_id` | 32 | 111 | `arithmetic_error` 100.00% | 候选筛选后剩余为算术失败 |
        | GRPO v4 | `test_id` | 1 | 144 | `arithmetic_error` 77.78%，`multiple_answers` 12.50% | 训练后错误集中到算术层 |
        | GRPO v4 | `test_id` | 32 | 99 | `arithmetic_error` 100.00% | 表层错误基本消失 |
        | GRPO v4 | `test_hard100` | 32 | 147 | `arithmetic_error` 100.00% | 困难题仍主要受精确搜索限制 |
        | GRPO v4 | `test_ood` | 32 | 99 | `arithmetic_error` 100.00% | 分布外失败也集中在算术层 |
      ],
      caption: "错误类型分布随采样预算 N 的变化"
    ) <tab:error-shift-summary>
  ]
}

#figure(
  image("../../../results/task5/figures/error_type_distribution.png", width: 100%),
  caption: "N=1 与 N=32 下的错误类型分布"
) <fig:error-type-distribution>

@fig:error-type-distribution 更直观地展示了这一迁移过程。低 N 设置下，错误分布能够反映模型是否遵守输出协议；高 N 设置下，错误分布几乎只剩算术错误。也就是说，本项目中的 verifier-guided Best-of-N 不只是在多个候选中寻找正确答案，也在自动过滤大量不符合任务约束的输出。

== Candidate Quality

只看最终错误类型仍然不够，因为同样是 `arithmetic_error`，不同模型的失败质量可能差异很大。下面我们进行更细粒度的分析：@tab:failure-diagnostics 给出了 `N=32` 失败样本中的候选诊断，这里的“平均合法候选数”表示每个失败题的 32 个候选中，有多少个候选已经通过格式、合法字符、数字使用和可执行性检查。

#figure(
  three-line-table[
    | 模型 | 数据集 | 失败数 | 平均合法候选数 | 平均正确候选数 |
    |---|:---|---:|---:|---:|
    | Base Qwen | `test_id` | 111 | 10.27 | 0.00 |
    | Base Qwen | `test_hard100` | 172 | 9.15 | 0.00 |
    | Base Qwen | `test_ood` | 114 | 10.13 | 0.00 |
    | GRPO v4 | `test_id` | 99 | 24.01 | 0.00 |
    | GRPO v4 | `test_hard100` | 147 | 19.78 | 0.00 |
    | GRPO v4 | `test_ood` | 99 | 20.26 | 0.00 |
  ],
  caption: "N=32 失败样本中的候选质量诊断"
) <tab:failure-diagnostics>

这个结果解释了 GRPO v4 的主要收益。即使在失败题目中，GRPO v4 也能产生更多合法候选：`test_id` 上从 Base Qwen 的 10.27 个提升到 24.01 个，`test_hard100` 上从 9.15 个提升到 19.78 个，`test_ood` 上从 10.13 个提升到 20.26 个。换言之，GRPO v4 已经显著改善了候选表达式的合规性和可执行性。

然而，所有失败样本的平均正确候选数仍为 0.00。只要 32 个候选中没有任何一个表达式精确等于 24，verifier 就只能选出奖励最高的合法错误表达式。这也解释了为什么 `valid_expr@32` 和 `format@32` 接近 100% 时，`pass@32` 仍然有限：模型已经较稳定地产生“看起来像答案”的表达式，但这些表达式还无法命中目标值。

== Structural Difficulty in Hard Split

`test_hard100` 是最能暴露剩余瓶颈的数据集。它的样本通常包含更多两位数和重复数字，需要模型在较大的组合空间中进行更精确的表达式搜索。@tab:hard-structure 汇总了 `N=32` 失败样本中的结构特征。

#figure(
  three-line-table[
    | 模型 | 数据集 | 失败数 | 两位数输入 | 重复数字输入 | 有除法尝试 |
    |---|:---|---:|---:|---:|---:|
    | Base Qwen | `test_hard100` | 172 | 169 | 160 | 172 |
    | GRPO v4 | `test_hard100` | 147 | 144 | 136 | 147 |
  ],
  caption: "hard split 失败样本的结构特征"
) <tab:hard-structure>

可以看到，两类结构在失败样本中非常常见。两位数输入会扩大中间值范围，使模型更容易生成远离 24 的结果；重复数字则要求模型在表达式中精确保留数字的多重集合，例如两个 13 必须都被使用一次。由于 `N=32` 下几乎没有 `number_mismatch`，当前困难更多体现为：模型已经使用了正确数字，却仍然无法找到合适的运算顺序。

除法尝试也出现在几乎所有 hard 失败样本中。这说明模型知道许多困难题需要通过除法构造非整数中间值或抵消大数，但它并没有稳定掌握这些组合路径。除法在 24 点中往往是关键操作，同时也会显著增加搜索难度；模型频繁尝试除法，却仍然无法命中 24，说明它具备一定启发式倾向，但缺少可靠的全局搜索机制。

== Wrong Value Patterns

失败样本的计算结果还能进一步说明模型的算术搜索状态。@tab:wrong-values 给出了 `test_hard100` 上最常见的错误结果。Base Qwen 的错误结果更分散，包含 40、35、36 以及更远离 24 的值；GRPO v4 的错误结果中，22 和 27 出现频率较高，部分结果更接近目标值。

#figure(
  three-line-table[
    | 模型 | 数据集 | 常见错误结果 |
    |---|:---|:---|
    | Base Qwen | `test_hard100` | 40(5$times$), 35(5$times$), 28(5$times$), 36(5$times$), 18(4$times$) |
    | GRPO v4 | `test_hard100` | 22(10$times$), 8(6$times$), 27(5$times$), 35(5$times$), 13(4$times$) |
  ],
  caption: "hard split 中常见的错误计算结果"
) <tab:wrong-values>

这个现象需要谨慎解释。错误值接近 24 并不等价于模型已经学会了误差修正，也不能保证继续增加采样就一定成功。它更合理地说明，GRPO v4 有时会把表达式带到更接近目标的区域，但最后一步精确调整仍然失败。对于 24 点任务，22 或 27 与 24 的差距虽小，却可能需要完全不同的括号结构或除法路径才能修正。

下面两个 hard split 案例展示了这种情况。它们的选中答案都满足字符、格式和数字使用要求，但计算结果不等于 24。


#{
  show table.cell: set text(size: 10pt)
  [
    #figure(
      three-line-table[
        | 样本 | 模型 | 数字 | 选中表达式 | 结果 | 错误类型 |
        |---|:---|:---|:---|---:|:---|
        | `enum_hard_0000` | Base Qwen | `[1, 7, 13, 13]` | `(13 + 13 - 7) * 1` | 19 | `arithmetic_error` |
        | `enum_hard_0000` | GRPO v4 | `[1, 7, 13, 13]` | `1 * (7 + (13 - 13))` | 7 | `arithmetic_error` |
        | `enum_hard_0001` | Base Qwen | `[2, 3, 5, 12]` | `(12 * 2) - (5 - 3)` | 22 | `arithmetic_error` |
        | `enum_hard_0001` | GRPO v4 | `[2, 3, 5, 12]` | `(2 * (12 - 3)) - 5` | 13 | `arithmetic_error` |
      ],
      caption: "hard split 中的典型失败案例"
    ) <tab:error-cases>
  ]
}

这些案例说明，高 N 设置下的失败通常已经过了格式和执行层面的检查。表达式能够被解析、能够执行，也使用了给定数字，但组合路径没有到达目标值。对于这类错误，继续加强 answer 标签、合法字符或数字使用奖励的边际收益有限，更直接的改进方向应当面向搜索过程本身。

== Implications

错误分析给出了与主实验一致的解释。Shaped reward 和 GRPO v4 能有效提升模型对输出格式、合法字符、数字使用和可执行表达式的掌握程度，因此训练后模型在失败样本中也能生成更多合法候选。Best-of-N 进一步利用 verifier 从候选池中筛选较优输出，使大量表层错误不会进入最终答案。

剩余瓶颈集中在精确算术搜索。只要候选池中没有真正等于 24 的表达式，verifier 无法凭空产生正确答案，只能返回奖励最高的错误表达式。因此，后续改进继续加强格式类奖励的收益有限，更值得关注的是候选生成过程：例如引入与 full prompt 分布一致的搜索监督、改进 verifier-guided decoding、利用 oracle 解构造更系统的中间步骤数据，或者为接近 24 但未命中的表达式设计更细粒度的搜索反馈。

综合来看，当前系统已经把 24 点任务中的许多表层约束转化为可学习信号，也证明了可验证任务中测试时计算的价值。尚未解决的是更核心的组合搜索能力：模型需要在合法表达式空间中更稳定地找到精确解，而不仅是生成大量形式正确的候选。
