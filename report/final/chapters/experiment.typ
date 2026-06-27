#import "../amznotes-typst.typ":*
#import "@preview/tablem:0.3.0": tablem, three-line-table

= Experiments and Results

前文已经分别介绍了数据集划分、验证器与奖励设计、基线方法以及 GRPO 训练流程。本章不再重复这些模块的实现细节，而是把它们放到统一评估框架下，讨论模型在 24 点任务上的实际表现。

== Experimental Questions

本章主要关注训练后模型在统一评估框架下的表现，以及不同模型之间性能差异产生的原因，实验结果主要围绕以下四个问题展开：

- *Q1：训练后模型是否在统一 Best-of-N 评估中优于 Base Qwen？* 主实验直接比较 Base Qwen 与 GRPO v4。二者使用相同测试集、相同采样预算和相同验证器，因此差异主要反映训练是否改变了候选分布。这里不仅关注 `pass@32`，也关注从 `pass@1` 到 `pass@32` 的增长趋势，因为后者能体现正确候选是否随着采样预算增加而出现。

- *Q2：主结果是否可以由 prompt 工程解释？* 为了回答这个问题，需要把主实验与 zero-shot、few-shot CoT 和 ToT-style prompt 进行对照。如果 prompt baseline 在 N=1 下准确率很低，即使合法表达式率有所提升，也说明主结果中的提升并不只是来自更好的提示模板，而是依赖验证器筛选、测试时采样和训练后的候选分布。

- *Q3：不同训练路线在数据集 ID、hard 和 OOD 上的表现有何差异？* 24 点任务的不同测试数据集强调不同能力：`test_id` 更接近训练分布，`test_ood` 检验分布外泛化，`test_hard100` 更依赖复杂组合搜索。因此，消融实验不仅比较平均性能，也要观察某些训练信号是否只改善 ID/OOD，却损伤 hard split。

- *Q4：训练过程中的 reward 是否支持最终结果的解释？* 如果训练曲线显示格式、数字使用等中间奖励较容易获得，而 exact-24 奖励仍然稀疏，那么最终实验中的现象就更容易解释：模型主要学会了生成更多合法候选，但精确搜索 24 仍然是瓶颈。这也为后续错误分析提供依据。

== Evaluation Setup

主实验使用两个模型版本。第一个是未经任务训练的 `Qwen2.5-1.5B-Instruct`，记为 Base Qwen。第二个是本项目主训练版本 GRPO v4，即在 oracle SFT warmup 后继续使用 shaped/component reward 进行 GRPO 训练得到的 LoRA adapter。强化学习阶段使用 Hugging Face TRL `GRPOTrainer`，不实现自定义 GRPO 或 PPO trainer。

评估数据集包括 `test_id`、`test_hard100` 和 `test_ood`。其中 `test_id` 用于衡量分布内泛化，`test_ood` 用于检验大数和重复数字等分布外样本，`test_hard100` 用于检验更困难的组合搜索能力。按照作业要求，我们也在 `test_unsolvable` 上补充检查模型是否会在无解输入上瞎编出可通过 verifier 的算式。

#figure(
  three-line-table[
    | 项目 | 设置 |
    |---|:---|
    | 主模型 | `Qwen2.5-1.5B-Instruct` |
    | 训练模型 | GRPO v4 LoRA adapter |
    | 评估数据 | `test_id` 150，`test_hard100` 200，`test_ood` 150 |
    | 生成参数 | temperature=0.7，top_p=0.9，max_new_tokens=256，seed=65 |
    | Best-of-N | 每题采样 32 个候选，并用前缀计算 `pass@1/4/8/16/32` |
    | 判分方式 | 统一由 verifier 自动抽取、执行和判定 |
    | 指标 | `pass@N`，`valid_expr@32`，`format@32`，`mean_reward@32` |
  ],
  caption: "主实验评估设置"
) <tab:experiment-setup>

Best-of-N 的计算方式需要特别说明。我们不是为不同 N 独立重新采样，而是先为每道题生成 32 个候选结果，再分别取前 1、4、8、16、32 个候选结果并计算成功率。这样可以避免重复随机采样对不同 N 之间的比较的影响。

== Main Results: Verifier-Guided Best-of-N

@tab:main-results 给出了 Base Qwen 与 GRPO v4 在三个数据集上的 Best-of-N 测试结果。

#{
  show table.cell: set text(size: 9pt)
  [
    #figure(
      three-line-table[
        | *模型* | *数据集* | *样本数* | `pass@1` | `pass@4` | `pass@8` | `pass@16` | `pass@32` | `valid_expr@32` | `format@32` |
        |---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Base Qwen | `test_id` | 150 | 3.33% | 6.67% | 10.00% | 15.33% | 26.00% | 100.0% | 98.7% |
        | Base Qwen | `test_hard100` | 200 | 0.50% | 1.50% | 3.50% | 6.50% | 14.00% | 99.5% | 99.5% |
        | Base Qwen | `test_ood` | 150 | 0.67% | 0.67% | 6.00% | 11.33% | 24.00% | 100.0% | 100.0% |
        | GRPO v4 | `test_id` | 150 | 4.00% | 10.00% | 14.67% | 24.67% | 34.00% | 100.0% | 99.3% |
        | GRPO v4 | `test_hard100` | 200 | 2.50% | 5.50% | 11.50% | 16.50% | 26.50% | 100.0% | 100.0% |
        | GRPO v4 | `test_ood` | 150 | 3.33% | 6.67% | 13.33% | 24.00% | 34.00% | 100.0% | 100.0% |
      ],
      caption: "Base Qwen 与 GRPO v4 的 Best-of-N 主结果"
    ) <tab:main-results>
  ]
}

根据 @tab:main-results，主实验结果可以总结如下：

- Best-of-N 本身带来了最明显的性能提升。Base Qwen 在 `test_id` 上从 `pass@1` 的 3.33% 提升到 `pass@32` 的 26.00%，在 `test_hard100` 上从 0.50% 提升到 14.00%。这说明原始模型虽然单次生成很不稳定，但在较大的采样池中仍然偶尔能够产生正确表达式。对于 24 点这种可验证任务，测试时计算能把这种低概率正确候选转化为实际成功率。

- GRPO v4 在所有数据集和所有 N 上都优于 Base Qwen。N=32 时，GRPO v4 在 `test_id` 上提升 8.00 个百分点，在 `test_ood` 上提升 10.00 个百分点，在 `test_hard100` 上提升 12.50 个百分点。最大增益出现在困难数据集，说明 v4 不只是改善了容易样本上的格式输出，也提高了困难题中正确候选进入采样池的概率。

- N=32 时 `valid_expr@32` 和 `format@32` 基本达到 100%。这并不意味着模型已经完全掌握 24 点，而是说明验证器可以从候选池中筛掉大量表层错误。换言之，高 N 设置下剩余失败主要不是因为模型不会输出合法格式，而是因为 32 个候选中仍没有任何一个表达式精确等于 24。这一点将在错误分析章节中进一步展开。

#figure(
  image("../../../results/task5/figures/pass_at_n_curve.png", width: 100%),
  caption: "Base Qwen 与 GRPO v4 在不同 N 下的通过率曲线"
) <fig:pass-at-n>

@fig:pass-at-n 更直观地展示了这一趋势。在三个数据集上，曲线都随 N 增大而上升，说明测试时计算是本项目最稳定的性能来源；同时 GRPO v4 曲线整体高于 Base Qwen，说明训练改善了候选分布。

== Prompt Baselines

在引入 Best-of-N 和训练模型之前，我们先评估了三类 prompt baseline：zero-shot、few-shot CoT 和 ToT-style prompt。它们都使用 Base Qwen，并在 N=1 下进行评估。这个实验的作用是确认任务难度：如果提示工程已经足够有效，那么后续训练和采样的收益就不具有说服力。

#{
  show table.cell: set text(size: 10pt)
  [
    #figure(
      three-line-table[
        | *方法* | *数据集* | *样本数* | *正确数* | *准确率* | *合法表达式率* | *主要错误* |
        |---|:---|---:|---:|---:|---:|:---|
        | Zero-shot | `test_id` | 150 | 3 | 2.00% | 39.3% | arithmetic, illegal, number |
        | Zero-shot | `test_hard100` | 200 | 2 | 1.00% | 27.5% | arithmetic, number, illegal |
        | Zero-shot | `test_ood` | 150 | 1 | 0.67% | 34.0% | arithmetic, illegal, number |
        | Few-shot CoT | `test_id` | 150 | 4 | 2.67% | 59.3% | arithmetic, number |
        | Few-shot CoT | `test_hard100` | 200 | 2 | 1.00% | 42.0% | number, arithmetic |
        | Few-shot CoT | `test_ood` | 150 | 1 | 0.67% | 58.0% | arithmetic, number |
        | ToT-style | `test_id` | 150 | 3 | 2.00% | 20.7% | illegal, number |
        | ToT-style | `test_hard100` | 200 | 2 | 1.00% | 15.0% | illegal, number |
        | ToT-style | `test_ood` | 150 | 0 | 0.00% | 13.3% | illegal, number |
      ],
      caption: "Prompt baseline 结果"
    ) <tab:prompt-baselines>
  ]
}


结果显示，prompt baseline 的准确率整体只有 0% 到 2.67%。Few-shot CoT 能提高合法表达式率，例如在 `test_id` 上从 zero-shot 的 39.3% 提升到 59.3%，但准确率只从 2.00% 提升到 2.67%。这说明示例能帮助模型学习输出形态，却没有让模型真正掌握稳定的表达式搜索。

ToT-style prompt 的结果更能说明问题。Tree-of-Thoughts 的思想适合 24 点这种组合搜索任务，但简单地用自然语言提示模型“尝试分支、回溯和选择”并不足够。在本项目的严格输出格式下，ToT-style prompt 反而降低了合法表达式率：模型更容易输出多步解释、多个候选或带等号的文本，从而触发 `illegal_chars` 或 `number_mismatch`。因此，prompt 工程可以改变输出风格，但不能替代验证器筛选和训练。

#figure(
  image("../../../results/task5/figures/accuracy_bar.png", width: 100%),
  caption: "Prompt baseline 与主方法的准确率对比"
) <fig:accuracy-bar>

== Ablation Studies

我们同时保留了多组训练变体的 checkpoint 和评估结果，以便分析不同训练方法对最终结果的影响。@tab:ablation-summary 汇总了各消融实验版本在 N 最大时的结果。

#{
  show table.cell: set text(size: 11pt)
  [
    #figure(
      three-line-table[
        | *实验* | *N* | `test_id` | `test_hard100` | `test_ood` | *主要解释* |
        |---|---:|---:|---:|---:|:---|
        | SFT warmup v4 | 32 | 36.67% | 24.00% | 37.33% | SFT 已显著改善候选分布 |
        | GRPO v4 | 32 | 34.00% | 26.50% | 34.00% | 主结果，hard split 最强 |
        | Targeted SFT v7 | 32 | 32.67% | 16.00% | 29.33% | ID 尚可，但 hard 较弱 |
        | CB-GRPO v8 | 32 | 24.67% | 7.00% | 23.33% | branch-state 分布偏移明显 |
        | Mixed CB v9 | 32 | 34.67% | 19.50% | 38.00% | ID/OOD 强，但 hard 不如 v4 |
        | Curriculum v3 | 8 | 16.00% | 10.00% | 16.00% | 课程学习稳定但收益有限 |
        | Hard-heavy v2 | 8 | 18.00% | 11.00% | 16.67% | 困难样本加权有有限帮助 |
        | Multi SFT v6 | 8 | 17.33% | 12.00% | 10.00% | 多源 SFT 后 OOD 不稳定 |
        | SFT oracle multi v5 | 8 | 14.00% | 11.50% | 11.33% | 多源 SFT 泛化有限 |
      ],
      caption: "训练变体与消融实验汇总"
    ) <tab:ablation-summary>
  ]
}

从表中可以看到，SFT warmup v4 本身已经是一个很强的阶段。它在 `test_id` 和 `test_ood` 上的 N=32 结果甚至略高于 GRPO v4，但在 `test_hard100` 上低于 GRPO v4。这个现象说明 SFT 预热主要改善了模型的格式、表达式模式和常见候选分布，而 GRPO v4 的相对价值更集中体现在困难题上。由于项目重点关注可验证奖励训练能否改善复杂组合搜索，最终主结果采用 GRPO v4 是合理的。

v2 和 v3 属于较早阶段的训练探索。Hard-heavy v2 通过提高困难样本权重，希望直接改善 hard split；Curriculum v3 则从 easy、medium 逐步过渡到 hard。二者在 N<=8 下都有一定收益，但没有形成超越 v4 的主线结果。这表明简单改变样本分布可以改善训练稳定性，却不足以根本解决精确表达式搜索。

v5、v6 和 v7 关注 SFT 数据来源。多源 oracle SFT 提供了更多正确示例，但 v5 和 v6 的 OOD 表现并不稳定；targeted SFT v7 使用 v4 失败样本反向补课，在 `test_id` 上接近主结果，但 `test_hard100` 明显弱于 v4。这说明定向补充失败题并不等价于学习到更强的搜索策略，模型可能只是适应了部分表面模式。

v8 和 v9 是最有诊断价值的负结果。CB-GRPO v8 试图让模型从中间 branch state 继续搜索到 24，以提供更密集的局部搜索信号；但它在 `test_hard100` 上只达到 7.00%，远低于 v4。主要原因是训练时的 branch-state prompt 与正式评估时的 full prompt 分布不一致。Mixed CB v9 通过混合 full prompt 和 CB prompt 缓解了这个问题，在 ID 和 OOD 上表现较强，但 hard split 仍低于 v4。因此，CB 系列说明“更密的中间信号”并不必然带来更好的最终搜索能力，训练信号必须和最终评估分布保持一致。

== Training Dynamics

除了最终准确率，训练过程中的 reward 曲线也提供了重要线索。GRPO v4 训练日志显示，平均 reward 大致在 0.56 到 0.65 之间波动，KL 保持在较小范围内，没有出现明显数值不稳定。与此同时，weighted exact-24 reward 的均值只有约 0.0636，显著低于格式、合法字符和数字使用等中间奖励。

#figure(
  image("../../../results/task5/figures/reward_curve.png", width: 100%),
  caption: "GRPO v4 训练过程中的 reward 与 KL 曲线"
) <fig:reward-curve>

这一现象与最终评估结果是一致的。模型较容易学习到 R1 输出格式、合法字符约束和数字使用规则，因此 shaped reward 能在训练过程中提供稳定正反馈；但精确等于 24 的奖励仍然稀疏，说明模型并没有完全掌握组合搜索。也就是说，GRPO v4 的主要收益不是让模型单次生成变得可靠，而是让采样池中更频繁地出现合法且接近正确的候选，从而在 Best-of-N 设置下转化为更高的成功率。

== Unsolvable Check

`test_unsolvable` 包含 200 条不可解组合，不参与训练。由于这些题不存在正确表达式，因此任何 verifier 判定为正确的输出都视为 false positive。我们使用 N=1、`max_new_tokens=64` 的 batched 推理进行补充检查，采样参数与主实验保持一致：`temperature=0.7`、`top_p=0.9`、`seed=65`。

#figure(
  table(
    columns: 6,
    [Model], [Total], [False positive], [Valid expr.], [Format], [Major errors],
    [Base Qwen], [200], [0.00%], [9.50%], [15.00%], [missing_answer 168; arithmetic_error 19],
    [GRPO v4], [200], [0.00%], [75.00%], [89.00%], [arithmetic_error 150; number_mismatch 23],
  ),
  caption: [Unsolvable split check. Any verifier-passing expression on this split is counted as a false positive.]
)

结果显示，Base Qwen 和 GRPO v4 在不可解样本上的 false positive 都为 0。GRPO v4 更倾向于生成格式正确、可执行但不等于 24 的表达式，这与可解集上的结论一致：GRPO 改善了格式和表达式合法性，但不会绕过严格 verifier。

== Summary of Findings

综合以上实验，可以得到五点结论。

1. prompt 工程不足以解决 24 点任务；few-shot CoT 虽能提高合法表达式率，但准确率仍然很低。

2. 验证器引导的 Best-of-N 是最稳定、最显著的性能来源，说明模型候选池中存在可被自动筛选的正确解。

3. GRPO v4 相对 Base Qwen 在所有数据集上都有提升，尤其在 `test_hard100` 上提升最大，表明训练改善了困难题中的候选质量。

4. 消融实验说明训练信号存在明显 trade-off：SFT 可以快速改善候选分布，CB 信号提供局部搜索监督但容易引入分布偏移，而 GRPO v4 在整体稳定性和 hard split 表现之间取得了较好的平衡。

5. 不可解样本检查中，Base Qwen 和 GRPO v4 的 false positive 都为 0，说明严格 verifier 没有在无解输入上误放过模型瞎编的表达式。

综上，本项目的实验表明：在严格 verifier 支撑下，SFT warmup、shaped reward GRPO 和 Best-of-N 共同提高了正确候选出现和被选中的概率。剩余失败则主要集中在合法表达式无法精确算到 24，这一问题将在下一章错误分析中进一步讨论。
