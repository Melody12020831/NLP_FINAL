#import "../amznotes-typst.typ":*
#import "@preview/tablem:0.3.0": tablem, three-line-table

= GRPO Training Method

前文已经介绍了验证器、奖励函数和测试时计算方法。Best-of-N 可以在推理阶段扩大候选集合，并利用验证器从候选中选择正确表达式；GRPO 训练则进一步尝试改变模型本身的候选生成分布，使合法且正确的表达式更频繁地出现在采样结果中。

本章介绍项目中的 GRPO 训练设计。重点包括训练框架的实现边界、reward 如何接入训练、主训练版本 v4 的两阶段流程，以及后续多个训练变体背后的实验假设。具体准确率、消融结果和错误统计将在后续实验章节统一呈现。

== Training Objective

24 点任务适合使用 RLVR（Reinforcement Learning with Verifiable Rewards）的原因在于答案可以自动验证。给定四个数字后，验证器能够判断模型输出是否满足格式要求、是否只使用允许字符、是否恰好使用输入数字、表达式是否可执行以及结果是否等于 24。因此，训练过程不需要人工偏好标注，也不需要额外训练奖励模型。

在本项目中，GRPO 的训练目标可以概括为提高候选质量。模型仍然按照 R1 风格输出 `<think>...</think><answer>...</answer>`，最终答案由验证器抽取和判定。训练奖励来自前文定义的规则验证器，其中精确等于 24 是最终目标，格式、答案抽取、字符合法性、数字使用和可执行性提供中间反馈。

GRPO 的关键机制是组内相对比较。对同一道 24 点题目，训练时从当前 policy 采样一组 completion，并分别计算 verifier reward。组内 reward 较高的 completion 会得到正向优势，reward 较低的 completion 会被抑制。若同一题生成 $G$ 个 completion，奖励记为 $r_i$，则组内优势可以写作：

$
  A_i = frac(r_i - mu_G, sigma_G + epsilon)
$

$
  mu_G = frac(1, G) sum_(j=1)^G r_j
$

其中 $mu_G$ 和 $sigma_G$ 分别表示同组 reward 的均值和标准差，$epsilon$ 用于避免分母为零。训练过程通过这种组内归一化估计 advantage，无需额外的 critic 或 value model。这一点使 GRPO 比 PPO 更适合课程项目中的小规模可验证任务，因为主要工程负担可以集中在 verifier 和 reward 设计上。

这种设计与上一章的 Best-of-N 形成互补关系。Best-of-N 依赖候选池中已经存在正确答案，GRPO 则希望通过参数更新提高正确候选进入候选池的概率。后续主实验会在相同采样预算和相同验证器下比较 Base Qwen 与 GRPO v4，从而观察训练是否真正改变了候选分布。

== Training Framework

项目遵循任务约束，GRPO 算法部分使用 Hugging Face TRL 的 `GRPOTrainer`。仓库没有实现自定义 GRPO 或 PPO trainer，也没有手写 advantage 计算、KL penalty、rollout buffer 或 optimizer step。项目内部实现的部分集中在 24 点任务本身，包括数据预处理、R1 prompt 构造、验证器、规则奖励函数、baseline、Best-of-N 评估和可视化。

#figure(
  three-line-table[
    | 模块 | 实现来源 | 说明 |
    |---|:---|:---|
    | GRPO 优化算法 | TRL `GRPOTrainer` | 负责策略更新、KL 控制和训练循环 |
    | 模型配置 | `GRPOConfig` | 接收学习率、采样数、batch size 等训练参数 |
    | 数据规范化 | `src/grpo/train_trl_grpo.py` | 将 JSONL 样本统一为 `id`、`numbers`、`target`、`prompt` 等字段 |
    | Prompt 构造 | `src/prompts/r1_prompt.py` | 为训练样本生成统一 R1 风格输入 |
    | Reward 函数 | `src/grpo/reward_funcs.py` | 将验证器结果转换为 TRL 可调用的 reward functions |
    | LoRA adapter | PEFT / TRL | 保存 SFT 和 GRPO 阶段产生的 adapter |
  ],
  caption: "GRPO 训练框架中的实现分工"
) <tab:grpo-framework>

训练入口位于 `src/grpo/train_trl_grpo.py`。脚本读取 YAML 配置后加载训练集和验证集，构造 reward functions 与 `GRPOConfig`，随后初始化 `GRPOTrainer` 并调用 `trainer.train()`。训练结束后，模型或 adapter 会保存到配置中的 `output_dir`，训练日志写入 `results/grpo/training_metrics.jsonl`。

== Reward Functions for Training

前文已经给出了 shaped reward 的完整定义。本节关注 reward 在训练版本中的使用方式。仓库中保留了多种 `reward_version`，它们对应不同阶段的训练需求。

这一设计借鉴了 DeepSeek-R1 中 rule-based reward 的思路，即用格式奖励约束推理与答案标签，用准确性奖励判断最终答案。本项目将准确性奖励进一步细化为 24 点任务特有的可验证条件：字符合法、数字使用正确、表达式可执行和结果精确等于 24。这样可以避免训练神经奖励模型，同时降低模型通过输出裸 `24` 或解释性文本获得高分的风险。

#figure(
  three-line-table[
    | `reward_version` | 作用 | 主要使用场景 |
    |---|:---|:---|
    | `basic` | 只包含格式、数字使用、可执行性和 exact-24 等核心信号 | 早期 smoke test 和完整链路验证 |
    | `shaped` | 使用完整 shaped reward，包括抽取、合法字符、数字使用、可执行性、exact-24 和长度惩罚 | 早期 shaped GRPO 与 hard-heavy v2 |
    | `component_strict` | 将多个奖励组件拆分给 `GRPOTrainer`，并加入更严格的 answer 约束 | curriculum v3、主版本 v4、v6、v7 |
    | `branch_search_shaped` | 在普通奖励之外加入 branch-state 可达性相关信号 | CB-GRPO v8 和 Mixed CB v9 |
  ],
  caption: "GRPO 训练中的 reward version"
) <tab:reward-versions>

主训练版本 v4 使用 `component_strict`。这种设置让训练日志可以分别记录不同奖励组件，例如 exact-24、数字使用和格式指标，便于后续分析模型究竟学到了哪些约束。由于 24 点的精确解奖励较稀疏，组件化奖励能够在模型尚未找到正确表达式时提供部分反馈，减少训练初期完全没有正奖励的情况。

reward function 还需要适配 TRL 传入 completion 的不同结构。训练代码中的 `_completion_text()` 会将字符串、字典或 chat-style `list[dict]` 统一转换为 assistant 文本，再调用同一套 verifier 计算奖励。这个适配保证了训练、baseline 和 Best-of-N 评估共享一致的答案抽取和错误判定逻辑。

== Main Recipe: SFT Warmup + GRPO v4

最终主结果采用的训练路线是 v4。它包含两个阶段：先使用 oracle 解进行 SFT warmup，再从 SFT adapter 出发进行 GRPO 训练。这一路线的设计动机是先让模型学会稳定的输出协议和常见表达式模式，再使用 verifier reward 对候选分布进行强化。

SFT warmup 使用 oracle solver 生成的正确表达式作为监督数据。该阶段训练 `Qwen2.5-1.5B-Instruct` 的 LoRA adapter，输出到 `checkpoints/sft_oracle_24game_v4`。

#figure(
  three-line-table[
    | 项目 | 设置 |
    |---|:---|
    | 基础模型 | `Qwen2.5-1.5B-Instruct` |
    | 训练数据 | `data/processed/train_sft_oracle_24game.jsonl` |
    | 输出目录 | `checkpoints/sft_oracle_24game_v4` |
    | 训练轮数 | 2 epochs |
    | 学习率 | `2.0e-5` |
    | LoRA | r=16，alpha=32，dropout=0.05 |
    | 目标层 | `q_proj`，`k_proj`，`v_proj`，`o_proj` |
    | 最大长度 | 768 |
    | seed | 54 |
  ],
  caption: "v4 的 SFT warmup 配置"
) <tab:sft-v4-config>

GRPO 阶段从 SFT adapter 继续训练，训练数据使用课程数据中的 balanced stage。该阶段加载已有 adapter 并使其可训练。reward 使用 `component_strict`，每个 prompt 采样 4 个 completion，由 TRL `GRPOTrainer` 进行组内相对优化。

#figure(
  three-line-table[
    | 项目 | 设置 |
    |---|:---|
    | 起点 adapter | `checkpoints/sft_oracle_24game_v4` |
    | 训练数据 | `data/processed/train_curriculum_stage2_balanced_24game.jsonl` |
    | 验证数据 | `data/processed/valid_24game.jsonl` |
    | 输出目录 | `checkpoints/grpo_24game_sft_warmup_v4` |
    | reward | `component_strict` |
    | `num_generations` | 4 |
    | `learning_rate` | `1.0e-6` |
    | `beta` | 0.03 |
    | `temperature` | 0.9 |
    | `top_p` | 0.95 |
    | batch 设置 | per-device batch size 4，gradient accumulation 4 |
    | 最大步数 | 800 |
    | 最大生成长度 | 192 |
    | seed | 55 |
  ],
  caption: "v4 的 GRPO 训练配置"
) <tab:grpo-v4-config>

v4 被选为后续主实验中的训练后模型。它的优势来自 SFT warmup、组件化 reward 和统一 verifier 共同形成的训练流程。SFT 阶段提供较好的初始候选分布，GRPO 阶段继续利用规则奖励调整候选质量。后续实验章会把 v4 与 Base Qwen、SFT-only checkpoint 和其他训练变体放在同一 Best-of-N 框架下比较。

== Training Variants

除 v4 外，仓库还保留了多组训练变体。这些版本围绕不同训练假设展开，形成了一组用于诊断的消融实验。它们帮助我们判断数据分布、SFT 数据来源、失败样本补课和 branch-state 信号分别会带来什么影响。

#{
  show table.cell: set text(size: 9pt)
  [
    #figure(
      three-line-table[
        | 版本 | 训练思路 | 实验目的 |
        |---|:---|:---|
        | v2 Hard-heavy | 从早期 shaped GRPO checkpoint 继续训练，并提高困难样本权重 | 检验 hard split 是否能通过困难样本加权直接提升 |
        | v3 Curriculum | 构造 easy、medium、hard 三阶段课程数据 | 检验从易到难的训练顺序是否能提高稳定性 |
        | v4 SFT + GRPO | oracle SFT warmup 后接 `component_strict` GRPO | 作为主训练路线，平衡格式稳定性和困难题候选质量 |
        | v5 Multi-oracle SFT | 使用多源 oracle 解进行 SFT | 检验更丰富的正确示例是否改善泛化 |
        | v6 Multi SFT + GRPO | 从 v5 SFT checkpoint 继续做 GRPO | 检验多源 SFT warmup 后的强化学习收益 |
        | v7 Targeted SFT | 使用 v4 失败样本构造 targeted SFT，再接 GRPO | 检验失败题补课是否能改善 hard split |
        | v8 CB-GRPO | 从中间 branch state 继续求解，并使用 branch-search reward | 检验局部搜索状态监督是否能转化为完整题求解能力 |
        | v9 Mixed CB | 混合 full prompt 与 CB prompt 进行保守训练 | 缓解 v8 中 branch-state prompt 与正式评估 prompt 的分布差异 |
      ],
      caption: "GRPO 相关训练变体及实验假设"
    ) <tab:grpo-variants>
  ]
}

这些训练变体的结果将在消融实验中统一比较。这里需要特别说明 CB 系列的定位。v8 和 v9 尝试提供更密集的中间搜索信号，但训练 prompt 与最终评估 prompt 的一致性会直接影响效果。因此，CB 系列更适合作为分析训练分布偏移的诊断实验，主路线仍然采用 v4。

== Training Signals and Logs

训练过程记录了 reward、reward standard deviation、exact-24 reward、number usage reward 和 KL 等指标。这些日志用于判断训练是否数值稳定，也用于解释最终评估现象。实际日志中还保存了 loss、gradient norm、completion length、entropy、clip ratio 以及各 reward component 的均值和标准差，便于检查生成长度、策略更新幅度和奖励来源是否异常。

v4 训练日志显示，整体 reward 在较小范围内波动，KL 保持在较低水平，没有出现明显数值异常。与此同时，exact-24 reward 明显低于格式和数字使用等中间奖励。这一信号与任务难度相符：模型较容易学习输出协议和数字使用约束，但精确构造等于 24 的表达式仍然稀疏。后续实验章会结合 reward 曲线和 Best-of-N 结果进一步分析这一点。

== Chapter Summary

本章说明了 GRPO 训练如何把前文的 verifier 和 shaped reward 转化为模型参数更新信号。项目使用 TRL `GRPOTrainer` 完成优化过程，仓库内部实现任务数据、prompt、验证器和规则奖励。最终主路线 v4 采用 oracle SFT warmup 后接 `component_strict` GRPO，并作为后续主实验中的训练后模型。

围绕 v4，项目还设计了 hard-heavy、curriculum、多源 SFT、targeted SFT 和 CB 系列变体。这些版本共同服务于一个问题：不同训练信号能否让正确表达式更稳定地进入候选池。下一章将在统一评估设置下报告 Base Qwen、prompt baseline、GRPO v4 和各训练变体的实际结果。
