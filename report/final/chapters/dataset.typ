#import "../amznotes-typst.typ":*
#import "@preview/tablem:0.3.0": tablem, three-line-table

= Dataset and Preprocessing

本章介绍实验所使用的数据构造方式、数据划分和 prompt 预处理流程。前文已经定义了 24 点任务的输入、输出格式和正确性条件；本章关注这些任务约束如何落到可复现的数据集上。训练、验证器奖励、baseline、Best-of-N 和错误分析都基于同一套题目格式和划分规则，因此数据构造需要同时满足可验证、可复现和避免泄漏三个要求。

== Dataset Construction

本项目的数据主要来自对 `combinations_with_replacement(1..13, 4)` 的枚举。枚举过程会对每个排序数字组合判断是否存在可达 24 的表达式，并据此区分可解与不可解样本。最终枚举得到 1362 个可解组合和 458 个不可解组合。可解样本用于训练、验证和主评估；不可解样本作为保留集保存，用于后续扩展对拒答或不可解识别能力的分析。

训练集只包含可解题目。为了增加输入顺序的多样性，训练样本会在保持数字多重集合不变的前提下打乱数字顺序。评估集则以排序后的数字组合作为 canonical key，每个 key 只保留一条记录。这样可以减少同一组合的排列形式在不同 split 中重复出现，保证后续比较更接近对组合泛化能力的评估。

== Data Splits

@tab:data-splits 汇总了最终实验使用的数据划分。`test_id` 用于衡量分布内泛化，`test_ood` 偏向包含大数和重复数字的分布外样本，`test_hard100` 根据内部难度分数选取更困难的组合。训练、验证和三个可解测试集之间的 sorted keys 互不重叠。

#{
  show table.cell: set text(size: 9pt)
  [
    #figure(
      three-line-table[
        | *Split* | *Source* | *Solvable* | *Count* | *Usage* |
        |---|:---|:---:|---:|:---|
        | `toy` | enumerated + order augmented | Yes | 20 | smoke test |
        | `train` | enumerated + order augmented | Yes | 5000 | SFT / GRPO training |
        | `valid` | enumerated | Yes | 150 | validation |
        | `test_id` | enumerated | Yes | 150 | in-distribution evaluation |
        | `test_ood` | large / duplicate OOD enumeration | Yes | 150 | out-of-distribution evaluation |
        | `test_hard100` | highest difficulty score | Yes | 200 | hard reasoning evaluation |
        | `test_unsolvable` | enumerated unsolvable | No | 200 | held-out unsolvable set |
      ],
      caption: "数据集划分与用途"
    ) <tab:data-splits>
  ]
}

这种划分方式服务于后续实验中的三个比较维度。`test_id` 反映模型在常规可解组合上的表现；`test_ood` 检查模型面对大数、重复数字和训练分布外组合时的稳定性；`test_hard100` 更强调精确算术搜索能力。由于 `test_hard100` 中的样本更常包含两位数、重复数字或较少解路径，它也成为分析 GRPO v4 是否改善困难题候选质量的关键数据集。

`test_unsolvable` 不参与 GRPO 训练，也不作为可解题 pass-at-N 主结果表中的核心评估集。保留这一 split 的原因是完整覆盖 24 点任务空间：真实系统不仅需要找到可解题的表达式，也可能需要识别无解输入。考虑到作业要求明确提出需要检查不可解输入上的瞎编行为，最终实验章节补充报告了 `test_unsolvable` 的 false positive rate。

== Prompt Format and Preprocessing

每条样本会被转换为统一的 chat-style prompt，同时保留 plain prompt 以便不同脚本复用。样本字段包括 `id`、`numbers`、`target`、`prompt`、`plain_prompt`、`solvable`、`source` 和 `split`。其中 `numbers` 保存当前输入顺序，`target` 固定为 24，`solvable` 标记该组合是否存在解。

prompt 预处理沿用 Overview 中定义的 R1 输出协议。数据层只负责把输入数字、目标值和任务说明组织成稳定的模型输入；最终答案抽取和正确性判断由验证器完成。这样可以保证 prompt baseline、GRPO 训练和 Best-of-N 评估共享相同的输入字段和输出约束，避免实验差异来自数据格式不一致。

== Chapter Summary

本章构造了互不重叠的训练、验证、分布内、分布外、困难和不可解数据划分，并将样本整理为训练和评估脚本共享的 prompt 字段。后续章节将在这套数据基础上定义验证器与奖励函数，再比较 prompt baseline、Base Qwen Best-of-N 和 GRPO v4 的表现。
