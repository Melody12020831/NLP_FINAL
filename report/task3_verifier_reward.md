# 任务 3：Verifier 与 Reward Function

负责人：李雅茜

---

## 1. 任务概述

任务 3 负责实现 24 点游戏的自动判分系统，是整个 RLVR 系统的核心组件。本模块为模型训练、baseline 评估和错误分析提供统一的答案验证和奖励计算接口。

**核心职责：**

- 从模型输出中提取答案
- 验证表达式的合法性和正确性
- 计算细粒度的 reward 信号用于 GRPO 训练
- 提供统一的判分接口给所有下游模块

---

## 2. Verifier 检查流程

Verifier 采用多阶段检查流程，每个阶段独立验证一个方面，确保最终判断的准确性和可解释性。

### 2.1 完整检查流程

```
模型输出
    ↓
[1] 答案提取 (extract_answer)
    ↓
[2] 格式检查 (has_r1_format)
    ↓
[3] 合法字符检查 (has_legal_characters)
    ↓
[4] 数字使用检查 (has_correct_number_usage)
    ↓
[5] 安全计算 (evaluate_expression)
    ↓
[6] 结果判断 (is_correct)
    ↓
返回验证结果
```

### 2.2 各阶段详细说明

#### 阶段 1：答案提取

**实现：** `parser.py::extract_answer()`

从模型输出中提取 `<answer>...</answer>` 标签内的内容。

**处理逻辑：**

- 使用正则表达式 `<answer>\s*(.*?)\s*</answer>` (不区分大小写)
- 如果没有 answer 标签 → `error_type = "missing_answer"`
- 如果有多个 answer 标签 → `error_type = "multiple_answers"`，记录第一个但标记为错误
- 只有唯一的 answer 标签才继续后续检查

#### 阶段 2：格式检查

**实现：** `parser.py::has_r1_format()`

检查是否符合 DeepSeek-R1 风格的 `<think>...<answer>` 格式。

**要求：**

- 必须包含唯一的 `<think>...</think>`
- 必须包含唯一的 `<answer>...</answer>`
- think 在前，answer 在后
- 不允许有多余内容

**重要性：** 格式规范性是 RLVR 训练的基础，确保模型学会结构化输出。

#### 阶段 3：合法字符检查

**实现：** `check_24.py::has_legal_characters()`

检查表达式是否只包含允许的字符和操作符。

**允许的字符：**

- 数字 `0-9`
- 基本运算符 `+ - * /`
- 括号 `( )`
- 空格

**禁止的内容：**

- `**` (幂运算)
- `//` (整除)
- `%` (取模)
- `=` (等号)
- `sqrt`, `pow` 等函数
- 变量名
- 中文解释
- LaTeX 表达式

**实现细节：**

```python
ALLOWED_EXPRESSION_RE = re.compile(r"^[0-9+\-*/()\s]+")
DISALLOWED_OPERATOR_RE = re.compile(r"(\*\*|//|%)")
```

#### 阶段 4：数字使用检查

**实现：** `check_24.py::has_correct_number_usage()`

检查表达式中的数字是否恰好使用了输入的 4 个数字，每个数字恰好使用一次。

**关键设计：使用 Counter 而非 set**

```python
from collections import Counter

def has_correct_number_usage(expression: str, numbers: list[int]) -> bool:
    extracted = extract_integer_tokens(expression)
    return Counter(extracted) == Counter(numbers)
```

**为什么不能用 set：**

- `set([1, 1, 2, 12])` 会变成 `{1, 2, 12}`，丢失重复信息
- `Counter([1, 1, 2, 12])` 会保留 `{1: 2, 2: 1, 12: 1}`，精确匹配

**两位数处理：**

- 正则 `\d+` 提取完整的整数 token
- `"(12 + 10) - 2"` 提取为 `[12, 10, 2]`，而不是 `[1, 2, 1, 0, 2]`

#### 阶段 5：安全计算

**实现：** `check_24.py::evaluate_expression()`

使用 Python AST (抽象语法树) 安全地计算表达式的值。

**为什么不用 eval()：**

- `eval()` 存在安全风险，可以执行任意代码
- AST 只允许白名单内的节点类型

**允许的 AST 节点：**

```python
ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
ALLOWED_UNARY = (ast.UAdd, ast.USub)
```

**精确计算：使用 Fraction**

```python
from fractions import Fraction

def _eval_node(node):
    if isinstance(node, ast.Constant):
        return Fraction(int(node.value), 1)
    # 所有运算使用 Fraction 进行
```

**优势：**

- 避免浮点误差：`8 / 3 * 3` 在浮点数下可能不等于 8
- 精确判断：最终比较时使用 `abs(float(value) - 24) < 1e-6`

**除零处理：**

```python
if right == 0:
    raise ExpressionError("division by zero")
```

#### 阶段 6：结果判断

**实现：** `reward.py::verify_24game_output()`

判断表达式计算结果是否在误差范围内等于 24。

```python
if math.isclose(float_value, float(target), rel_tol=0.0, abs_tol=1e-6):
    result["is_correct"] = True
    result["error_type"] = None
else:
    result["error_type"] = "arithmetic_error"
```

### 2.3 错误类型分类

`verify_24game_output()` 返回的 `error_type` 字段用于错误分析：

| error_type | 含义 | 触发条件 |
|------------|------|---------|
| `None` | 正确答案 | 所有检查通过且结果等于 24 |
| `missing_answer` | 缺少答案标签 | 输出中没有 `<answer>` 标签 |
| `multiple_answers` | 多个答案标签 | 输出中有多个 `<answer>` 标签 |
| `illegal_chars` | 非法字符 | 包含不允许的字符或操作符 |
| `number_mismatch` | 数字使用错误 | 数字重复/遗漏/额外使用 |
| `division_by_zero` | 除零错误 | 表达式执行时发生除零 |
| `execution_error` | 执行错误 | AST 解析失败或其他运行时错误 |
| `arithmetic_error` | 算术错误 | 表达式合法但结果不等于 24 |

---

## 3. Reward 组件设计

### 3.1 为什么需要 Reward Shaping

**纯 Exact Reward 的问题：**

如果只使用二值奖励（正确 = 1.0，错误 = 0.0），会导致：

1. **稀疏奖励**：模型很难在训练早期得到任何正反馈
2. **学习困难**：梯度信号弱，训练不稳定
3. **收敛缓慢**：模型无法区分"完全错误"和"接近正确"

**Reward Shaping 的作用：**

通过将最终目标分解为多个中间步骤，为每个步骤提供奖励，引导模型逐步学习：

```
格式正确 → 成功提取 → 字符合法 → 数字使用正确 → 可执行 → 结果等于 24
```

### 3.2 Reward 组件设计

`compute_reward()` 返回的 reward 包含以下组件：

| 组件 | 权重 | 触发条件 | 作用 |
|------|------|---------|------|
| `format_reward` | 0.1 | 符合 `<think>...<answer>` 格式 | 鼓励结构化输出 |
| `extract_reward` | 0.1 | 成功提取唯一 answer 标签 | 鼓励正确使用标签 |
| `legal_char_reward` | 0.1 | 只包含合法字符 | 避免使用非法操作符 |
| `number_usage_reward` | 0.2 | 恰好使用给定的 4 个数字 | 遵守游戏规则（权重最高） |
| `executable_reward` | 0.1 | 表达式可安全执行 | 避免语法错误 |
| `exact_24_reward` | 1.0 | 结果等于 24 | 最终目标（权重最高） |
| `length_penalty` | 0.0 ~ -0.2 | 输出超过 1200 字符 | 避免过长输出 |

**总奖励计算：**

```python
total_reward = (
    format_reward +
    extract_reward +
    legal_char_reward +
    number_usage_reward +
    executable_reward +
    exact_24_reward +
    length_penalty
)
```

**正确答案的 total_reward：** `0.1 + 0.1 + 0.1 + 0.2 + 0.1 + 1.0 + 0.0 = 1.6`

### 3.3 Reward 设计原则

1. **递进性**：前一个 reward 是后一个的前提

- 必须先有 format 才能 extract
- 必须先 extract 才能检查 legal_char
- 必须所有中间步骤都通过，`exact_24_reward` 才为 1.0

2. **权重平衡**：

- 中间步骤的 reward (0.1-0.2) 远小于最终 reward (1.0)
- 避免模型只学格式不学正确性

3. **长度控制**：

- `length_penalty` 防止模型生成过长的 `<think>` 部分
- 只在超过 1200 字符后启用，最多 -0.2

---

## 4. 边界情况处理

### 4.1 重复数字

**问题：** 输入 `[1, 1, 2, 12]`，如何验证数字使用？

**错误方法（使用 set）：**

```python
set([1, 1, 2, 12]) == set([1, 2, 12, 1])  # True，错误地认为相等
```

**正确方法（使用 Counter）：**

```python
Counter([1, 1, 2, 12]) == Counter([1, 2, 12, 1])  # False
Counter([1, 1, 2, 12]) == Counter([12, 1, 1, 2])  # True
```

**测试用例：**

```python
# 正确：使用了两个 1
verify_24game_output([1, 1, 2, 12], "<think>...</think><answer>12 * (2 + 1 - 1)</answer>")
# 结果：is_correct = True

# 错误：只使用了一个 1
verify_24game_output([1, 1, 2, 12], "<think>...</think><answer>12 * (2 + 1)</answer>")
# 结果：is_correct = False, error_type = "number_mismatch"
```

### 4.2 两位数解析

**问题：** 输入 `[10, 10, 2, 2]`，如何避免将 10 解析为 1 和 0？

**实现：** 使用 `\d+` 而不是 `\d`

```python
INTEGER_RE = re.compile(r"\d+")
extract_integer_tokens("(10 + 10) + 2 + 2")  # 返回 [10, 10, 2, 2]
```

**测试用例：**

```python
verify_24game_output([10, 10, 2, 2], "<think>...</think><answer>(10 + 10) + 2 + 2</answer>")
# 结果：is_correct = True
```

### 4.3 多个 Answer 标签

**问题：** 模型输出多次尝试，包含多个 `<answer>`

**处理：**

```python
output = "<think>...</think><answer>1+2+3+4</answer><answer>6/(1-3/4)</answer>"
result = verify_24game_output([1,3,4,6], output)
# 结果：
# - answer = "1+2+3+4" (记录第一个)
# - is_correct = False
# - error_type = "multiple_answers"
```

**原因：** 避免模型通过"多次尝试"绕过单次正确性要求

### 4.4 除零

**问题：** 表达式在执行时除零

**处理：**

```python
verify_24game_output([1,2,2,4], "<think>...</think><answer>1 + 4 / (2 - 2)</answer>")
# 结果：
# - is_correct = False
# - error_type = "division_by_zero"
```

**实现细节：**

```python
if right == 0:
    raise ExpressionError("division by zero")
```

### 4.5 非法操作符

**问题：** 使用不允许的操作符

**测试用例：**

```python
# 幂运算
verify_24game_output([1,2,3,4], "<answer>2 ** 3 + 4 + 1</answer>")
# 结果：error_type = "illegal_chars"

# 函数调用
verify_24game_output([1,2,3,4], "<answer>sqrt(16) + 1 + 2 + 3</answer>")
# 结果：error_type = "illegal_chars"

# 等号
verify_24game_output([1,2,3,4], "<answer>1 + 2 + 3 + 4 = 10</answer>")
# 结果：error_type = "illegal_chars"
```

### 4.6 合法但结果不为 24

**问题：** 表达式完全合法，但计算结果不是 24

**处理：**

```python
verify_24game_output([1,2,3,4], "<think>...</think><answer>1 + 2 + 3 + 4</answer>")
# 结果：
# - legal_chars = True
# - correct_number_usage = True
# - executable = True
# - value = 10.0
# - is_correct = False
# - error_type = "arithmetic_error"
```

**重要性：** 区分"合法但错误"和"非法"，用于错误分析

---

## 5. 单元测试

### 5.1 测试覆盖

项目包含 **25 个单元测试**，全部通过：

```bash
$ python -m unittest tests.test_verifier -v

Ran 25 tests in 0.004s

OK
```

### 5.2 测试分类

**Parser 测试（3 个）：**

- `test_extract_answer_requires_answer_tag` - 必须有 answer 标签
- `test_multiple_answer_blocks_are_visible` - 检测多个 answer
- `test_tag_count_is_case_insensitive` - 标签不区分大小写

**Expression 测试（4 个）：**

- `test_check_24_solution_accepts_correct_fraction_expression` - 接受分数表达式
- `test_check_24_solution_rejects_bare_24_reward_hack` - 拒绝 bare "24"
- `test_extract_integer_tokens_keeps_two_digit_numbers` - 两位数解析
- `test_number_usage_uses_counter_for_duplicate_numbers` - Counter 检查

**Verifier 测试（13 个）：**

- `test_json_case_file` - JSON 测试用例文件
- `test_correct_expression_full_fields` - 正确表达式的完整字段
- `test_missing_answer_tag` - 缺少 answer 标签
- `test_duplicate_number_usage` - 数字重复使用
- `test_missing_number_usage` - 数字遗漏
- `test_extra_number_usage` - 额外数字
- `test_duplicate_number_boundary_can_be_correct` - 重复数字边界
- `test_two_digit_numbers_can_be_correct` - 两位数正确使用
- `test_division_by_zero` - 除零错误
- `test_illegal_characters` - 非法字符
- `test_disallowed_power_operator` - 禁止幂运算
- `test_legal_expression_that_is_not_24` - 合法但不等于 24
- `test_multiple_answers_are_rejected` - 拒绝多个 answer

**Reward 测试（5 个）：**

- `test_compute_reward_correct_expression_total` - 正确表达式的总 reward
- `test_exact_reward_depends_on_number_usage` - exact reward 依赖数字使用
- `test_missing_answer_gets_no_extraction_or_exact_reward` - 缺少 answer 无 reward
- `test_score_completion_keeps_legacy_fields` - 旧接口兼容性
- `test_grpo_reward_functions` - GRPO reward functions

### 5.3 测试用例文件

`tests/test_reward_cases.json` 包含 7 个典型测试用例：

1. `correct_expression` - 正确答案
2. `missing_answer` - 缺少 answer 标签
3. `number_mismatch` - 数字使用错误
4. `two_digit_numbers` - 两位数
5. `division_by_zero` - 除零
6. `illegal_chars` - 非法字符
7. `arithmetic_error` - 算术错误

---

## 6. Reward Hacking 风险和防护

### 6.1 Bare "24" 攻击

**风险：** 模型学会直接输出 "24" 而不计算

**输入：** `[1, 2, 3, 4]`  

**模型输出：** `<think>...</think><answer>24</answer>`

**防护：**

```python
verify_24game_output([1,2,3,4], "<answer>24</answer>")
# 结果：
# - value = 24.0 (计算正确)
# - correct_number_usage = False (没有使用给定的 4 个数字)
# - is_correct = False
# - error_type = "number_mismatch"
```

**关键设计：** `exact_24_reward` 依赖于 `correct_number_usage`

```python
exact_24_reward = 1.0 if verification["is_correct"] else 0.0
# is_correct 只有在所有前置条件（包括 correct_number_usage）都满足时才为 True
```

### 6.2 过长输出

**风险：** 模型生成超长的 `<think>` 部分来获取更多计算资源

**防护：** Length Penalty

```python
def _length_penalty(model_output: str, max_chars: int = 1200) -> float:
    overflow = max(0, len(model_output) - max_chars)
    if overflow == 0:
        return 0.0
    return -min(0.2, 0.2 * overflow / max_chars)
```

**效果：**

- 1200 字符以内：无惩罚
- 超过 1200 字符：线性惩罚，最多 -0.2

### 6.3 多次尝试

**风险：** 模型在一次输出中尝试多个答案

**防护：** 拒绝多个 `<answer>` 标签

```python
if len(answer_blocks) > 1:
    result["error_type"] = "multiple_answers"
    result["is_correct"] = False
```

**原因：** 保持单次生成的一致性，避免"撞大运"策略

### 6.4 依赖关系保护

**设计原则：** Reward 组件之间有严格的依赖关系

```python
# exact_24_reward 只有在 is_correct=True 时才为 1.0
# is_correct=True 要求：
#   1. has_format = True
#   2. answer 存在且唯一
#   3. legal_chars = True
#   4. correct_number_usage = True
#   5. executable = True
#   6. value ≈ 24
```

**效果：** 模型无法通过绕过中间步骤来直接获得高 reward

---

## 7. 实现文件说明

### 7.1 核心文件

| 文件 | 功能 |
|------|------|
| `src/verifier/parser.py` | 答案提取和格式检查 |
| `src/verifier/check_24.py` | 表达式验证和安全计算 |
| `src/verifier/reward.py` | Verifier 和 Reward 主接口 |
| `src/grpo/reward_funcs.py` | GRPO 训练用 reward functions |
| `tests/test_verifier.py` | 完整单元测试 |

### 7.2 接口导出

`src/verifier/__init__.py` 导出以下接口：

```python
from src.verifier.reward import (
    verify_24game_output,  # 主 verifier 接口
    compute_reward,        # 主 reward 接口
    score_completion,      # 兼容旧版接口
)
```

### 7.3 GRPO 集成

`src/grpo/reward_funcs.py` 提供以下 reward functions 供 TRL `GRPOTrainer` 使用：

```python
from src.grpo.reward_funcs import (
    shaped_reward_func,      # Shaped reward (推荐)
    answer_reward_func,      # 二值 exact reward
    format_reward_func,      # 格式 reward
    tag_count_reward_func,   # 标签计数 reward
    exact_24_reward_func,    # Exact 24 分项 reward
)
```

**调用示例：**

```python
from trl import GRPOTrainer

trainer = GRPOTrainer(
    model=model,
    reward_funcs=[shaped_reward_func],  # 使用 shaped reward
    train_dataset=train_dataset,
    ...
)
```

---

## 8. 与其他任务的接口

### 8.1 为任务 1 (GRPO 训练) 提供

- `src/grpo/reward_funcs.py` 中的 reward functions
- 支持 `completions` 列表和 `numbers` 列表的批量计算

### 8.2 为任务 4 (Baseline) 提供

- `score_completion()` 兼容接口
- 返回 `success`, `valid_expr`, `error_type` 等旧字段

### 8.3 为任务 5 (评估) 提供

- `error_type` 分类用于错误分析
- `verify_24game_output()` 统一判分标准

---

## 9. 设计亮点总结

1. **安全性**：使用 AST 而非 `eval()`，完全避免代码注入风险
2. **正确性**：使用 `Counter` 精确匹配数字，使用 `Fraction` 精确计算
3. **可解释性**：8 种 `error_type` 分类，支持细粒度错误分析
4. **鲁棒性**：处理两位数、重复数字、多 answer、除零等边界情况
5. **可训练性**：Reward shaping 将稀疏奖励分解为 7 个中间步骤
6. **防 hacking**：拦截 bare "24"、多 answer、过长输出等策略
7. **兼容性**：保留旧接口，支持现有 baseline 和 eval 代码

---

## 10. 本人贡献

作为任务 3 负责人，本人独立完成：

1. **需求分析**：理解 RLVR 系统对 verifier 和 reward 的要求
2. **架构设计**：设计多阶段检查流程和 reward 组件
3. **核心实现**：编写 parser、check_24、reward 三个核心模块
4. **GRPO 集成**：实现适配 TRL `GRPOTrainer` 的 reward functions
5. **测试覆盖**：编写 25 个单元测试，覆盖所有边界情况
6. **文档编写**：编写接口文档和本报告

**代码质量：**

- 所有单元测试通过
- 代码注释清晰
- 类型标注完整
- 无已知 bug

---

## 11. 参考资料

1. **DeepSeek-R1** (arXiv:2501.12948) - RLVR 范式和 `<think>/<answer>` 格式
2. **Logic-RL** (arXiv:2502.14768) - Rule-based reward 和格式奖励设计
3. **TinyZero** (https://github.com/Jiayi-Pan/TinyZero) - Countdown 类任务的 verifier 参考
4. **实验指导手册** - 项目需求和接口规范