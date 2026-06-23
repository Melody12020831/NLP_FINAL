#import "../amznotes-typst.typ":*
#import "@preview/tablem:0.3.0": tablem, three-line-table

= Verifier and Reward Design

== Verifier Implementation

为了准确评估模型输出是否正确，并提供细粒度的反馈以指导 RL 训练，我们需要设计一个自动化的验证器，对模型生成的表达式进行严格验证。

验证器的输入为原始模型输出和四个数字，输出包含抽取到的表达式、格式标志、合法字符标志、数字使用标志、可执行性、计算值、正确性和错误类型。@tab:error-types 展示了我们定义的错误类型及其含义。

#figure(
  three-line-table[
    | 错误类型 | 含义 |
    |---|:---|
    | `missing_answer` | 缺少 answer 标签 |
    | `multiple_answers` | 出现多个 answer 标签 |
    | `illegal_chars` | 包含非法字符、函数或不允许操作符 |
    | `number_mismatch` | 数字遗漏、重复或额外使用 |
    | `division_by_zero` | 表达式执行时除零 |
    | `execution_error` | AST 解析或执行失败 |
    | `arithmetic_error` | 表达式合法但不等于 24 |
  ],
  caption: "错误类型定义"
) <tab:error-types>

验证器对模型输出的验证流程如下：

1. 从唯一的 `<answer>...</answer>` 标签中抽取表达式。

2. 检查是否满足 `<think>...</think><answer>...</answer>` 的 R1 格式。

3. 检查表达式是否只包含数字、四则运算符、括号和空格。

4. 使用 `Counter` 检查表达式中的整数 token 是否恰好等于输入多重集合。

5. 使用 Python AST 白名单安全执行表达式，禁止 `eval()`。

6. 使用 `Fraction` 做精确有理数计算，最终判断是否等于 24。

只有在所有验证步骤都通过的情况下，模型输出才被认为是正确的。

== Reward Design

当前 Reward 设计的最终目标是让模型输出正确的表达式。最简单的策略是采用二值奖励，在输出结果通过验证器时给予奖励 1，否则不给予奖励。然而，由于 24 点游戏的解空间非常大，正确解的稀疏性会导致 RL 训练在初期几乎无法获得任何奖励，进而导致训练困难。此外，模型输出无法通过检验也可能有多种原因，例如格式错误、非法字符、数字使用不当等，并且这些情况可能占比不小。为了让模型在训练过程中获得更多的反馈，我们设计了一个更细粒度的奖励函数，采用 shaped reward，将稀疏的精确正确奖励拆成多个中间反馈，具体的奖励组件设计如 @tab:reward-components 所示。

#figure(
  three-line-table[
    | 奖励组件 | 权重 | 触发条件 | 作用 |
    |---|:---|:---|:---|
    | `format_reward` | 0.1 | 符合 `<think>...<answer>` 格式 | 鼓励 R1 格式输出 |
    | `extract_reward` | 0.1 | 成功提取唯一 answer 标签 | 鼓励唯一 answer 标签 |
    | `legal_char_reward` | 0.1 | 只包含合法字符 | 抑制非法操作符和解释性文本 |
    | `number_usage_reward` | 0.2 | 恰好使用给定的 4 个数字 | 遵守游戏规则 |
    | `executable_reward` | 0.1 | 表达式可安全执行 | 鼓励语法可执行表达式 |
    | `exact_24_reward` | 1.0 | 结果等于 24 | 奖励最终正确解 |
    | `length_penalty` | \-0.2 | 输出超过 1200 字符 | 抑制过长输出 |
  ],
  caption: "奖励组件设计"
) <tab:reward-components>

采用这套奖励设计，获得全部奖励（1.6 pt/case）是有难度的：`exact_24_reward` 依赖完整验证结果，因此裸输出 `24`、使用额外数字或给出多个 `<answer>` 都不能获得该奖励，只有当模型输出符合规定格式，输出表达式合法并且表达式计算结果恰为 24 时，才能获得全部奖励。

然而，这套奖励设计也能让模型在训练初期输出符合格式、合法的表达式时获得部分奖励，从而在没有正确解的情况下也能获得正反馈，逐步引导模型向正确解靠近。

== Testing

在 `tests` 目录下，我们设计了 25 个单元测试用于测试验证器的鲁棒性和完备性，覆盖了重复数字、两位数、除零、非法操作符、多答案和 reward hacking 等边界情况。当前验证器在所有测试中均能通过，因此我们认为其能够支撑后期强化学习训练和数据分析的需求。
