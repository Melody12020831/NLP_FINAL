# Task 3 Verifier and Reward Interfaces

本文档说明任务 3 按《实验指导手册.md》实现的 Verifier / Reward 接口，以及手册没有完全写明但本仓库需要兼容的调用方式。

## 1. 标准 verifier 接口

调用位置：

```python
from src.verifier.reward import verify_24game_output

result = verify_24game_output(
    numbers=[1, 3, 4, 6],
    model_output="<think>...</think><answer>6 / (1 - 3 / 4)</answer>",
)
```

返回字段：

```python
{
    "has_format": True,
    "answer": "6 / (1 - 3 / 4)",
    "legal_chars": True,
    "correct_number_usage": True,
    "executable": True,
    "value": 24.0,
    "is_correct": True,
    "error_type": None,
}
```

实现约定：

- `answer` 只从唯一的 `<answer>...</answer>` 中提取。
- 没有 `<answer>` 时，`answer=None`，`error_type="missing_answer"`。
- 出现多个 `<answer>` 时，`answer` 记录第一个 answer，但 `is_correct=False`，`error_type="multiple_answers"`。
- `has_format=True` 要求完整且唯一的 `<think>...</think><answer>...</answer>` R1 风格格式。
- `is_correct=True` 要求 answer tag 存在且唯一、字符合法、数字使用完全正确、表达式可执行、结果在 `1e-6` 误差内等于 24。

## 2. error_type 枚举

当前实现使用以下错误类型，任务 5 可以直接按这些值做错误分析：

| error_type | 含义 |
| --- | --- |
| `missing_answer` | 没有 `<answer>...</answer>` |
| `multiple_answers` | 出现多个 `<answer>...</answer>` |
| `illegal_chars` | answer 中包含非法字符、函数、变量、`=`, `**`, `//`, `%` 等 |
| `number_mismatch` | 没有恰好使用输入的 4 个数字 |
| `division_by_zero` | 表达式执行时发生除零 |
| `execution_error` | AST 解析或安全执行失败 |
| `arithmetic_error` | 表达式合法且数字正确，但结果不是 24 |
| `None` | 正确答案 |

## 3. 标准 reward 接口

调用位置：

```python
from src.verifier.reward import compute_reward

reward = compute_reward(
    numbers=[1, 3, 4, 6],
    model_output="<think>...</think><answer>6 / (1 - 3 / 4)</answer>",
)
```

返回字段：

```python
{
    "total_reward": 1.6,
    "format_reward": 0.1,
    "extract_reward": 0.1,
    "legal_char_reward": 0.1,
    "number_usage_reward": 0.2,
    "executable_reward": 0.1,
    "exact_24_reward": 1.0,
    "length_penalty": 0.0,
}
```

奖励规则：

- `exact_24_reward` 只有在 `is_correct=True` 时才为 `1.0`。
- `<answer>24</answer>` 不会通过数字使用检查，因此不会得到 exact reward。
- 默认 `max_output_chars=1200`，超过后加入最多 `-0.2` 的 `length_penalty`。
- 分项 reward 是已经乘过权重的贡献值，不是 0/1 原始布尔值。

## 4. Baseline / Eval 兼容接口

当前 baseline 和 eval 代码仍调用旧入口：

```python
from src.verifier.reward import score_completion

scored = score_completion(completion, numbers=[1, 3, 4, 6], target=24)
```

该函数保留旧字段，并增加新 verifier 字段：

```python
{
    "answer": "...",
    "success": True,
    "is_correct": True,
    "valid_expr": True,
    "error_type": None,
    "value": 24.0,
    "answer_reward": 1.0,
    "format_reward": 1.0,
    "tag_count_reward": 1.0,
    "total_reward": 1.6,
    "reward_format": 0.1,
    "reward_extract": 0.1,
    "reward_legal_char": 0.1,
    "reward_number_usage": 0.2,
    "reward_executable": 0.1,
    "reward_exact_24": 1.0,
    "reward_length_penalty": 0.0,
}
```

注意：

- `format_reward` 在 `score_completion()` 中保留为旧版 0/1 字段。
- 真实 shaped reward 的格式分项叫 `reward_format`。
- `valid_expr=True` 表示字符合法、数字使用正确、表达式可执行，但不保证结果等于 24。

## 5. GRPO reward functions

TRL `GRPOTrainer` 需要 reward function 返回 `list[float]`。当前实现提供：

```python
from src.grpo.reward_funcs import (
    answer_reward_func,
    exact_24_reward_func,
    executable_reward_func,
    extract_reward_func,
    format_reward_func,
    legal_char_reward_func,
    number_usage_reward_func,
    shaped_reward_func,
    tag_count_reward_func,
)
```

常用调用：

```python
rewards = shaped_reward_func(
    completions=["<think>...</think><answer>6 / (1 - 3 / 4)</answer>"],
    numbers=[[1, 3, 4, 6]],
)
```

说明：

- `answer_reward_func()` 保持旧版二值 exact reward，正确为 `1.0`，否则 `0.0`。
- `shaped_reward_func()` 返回 `compute_reward()["total_reward"]`。
- `exact_24_reward_func()` 返回已经加权后的 exact 分项，目前正确为 `1.0`，否则 `0.0`。
- `format_reward_func()` 和 `tag_count_reward_func()` 是不依赖 `numbers` 的格式奖励，供现有训练配置继续使用。

## 6. 测试命令

```bash
python -m unittest discover -s tests
```

测试文件：

- `tests/test_verifier.py`
- `tests/test_reward_cases.json`
