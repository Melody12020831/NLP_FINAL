# NLP_Final

本仓库是 NLP 课程大作业“基于强化学习的 24 点游戏求解”的代码框架。项目围绕 Qwen 推理、答案校验与 reward、CoT / Best-of-N baseline、基于 TRL 的 GRPO 训练，以及评估可视化组织代码。

主训练路径使用 Hugging Face TRL 的 `GRPOTrainer`。本项目只实现与 24 点任务相关的数据处理、R1 prompt、答案抽取、规则 reward、baseline 推理和评估工具，不从零手写 GRPO / PPO / RLHF 训练框架。

本项目可以参考 `huggingface/open-r1` 的工程组织和 recipe，例如 reward function 组织方式、R1 风格输出格式、GRPO 脚本结构和轻量评估思路。但不要复制整个 `open-r1` 仓库，也不要迁移与本项目无关的大规模数据生成、复杂评测框架或分布式服务配置。

## 仓库访问

GitHub 仓库地址：<https://github.com/TillyEndless/NLP_Final>

该仓库是私有仓库。组员需要提供自己的 GitHub 账号邮箱，收到邀请后才能访问。

## Git 协作流程

不要直接在 `main` 分支开发。

1. 初次编辑时，先将 `main` 分支拉到本地，形成本地仓库。
2. 在 `main` 的基础上，每个人切换到自己新建的独立分支。
3. 之后所有提交都在自己的分支完成，避免影响其他人分支。
4. 所有人的分支会按阶段重新整合到 `main` 分支，整合时会通知大家重新拉取。
5. 不要直接在 `main` 分支开发。

初次配置：

```bash
git clone https://github.com/TillyEndless/NLP_Final.git
cd NLP_Final
git checkout main
git pull origin main
git checkout -b your_name_task_branch
```

后续提交：

```bash
git add .
git commit -m "init project structure"
git push origin your_name_task_branch
```

## 环境配置

推荐使用 Python 3.10+。

Conda 环境配置：

```bash
conda create -n nlp-final python=3.11 -y
conda activate nlp-final
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果需要在 CUDA GPU 上运行 GRPO 训练，请先根据服务器 CUDA 版本安装匹配的 PyTorch 版本，再安装或验证其余依赖。只运行 CPU 侧的数据处理、verifier、baseline 占位流程和评估时，直接安装 `requirements.txt` 即可。

Virtualenv 环境配置：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

CPU 侧的数据、verifier、baseline 占位流程和评估流水线不需要真实 Qwen 权重即可运行。真实 Qwen 推理使用 `transformers`；GRPO 训练使用 `trl.GRPOTrainer`。

## 仓库目录

```text
NLP_Final/
├── README.md
├── requirements.txt
├── configs/
│   ├── default.yaml
│   ├── qwen.yaml
│   ├── grpo_trl.yaml
│   └── eval.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── examples/
├── docs/
├── src/
│   ├── data/
│   ├── prompts/
│   ├── verifier/
│   ├── models/
│   ├── baseline/
│   ├── grpo/
│   ├── eval/
│   └── utils/
├── scripts/
├── results/
├── checkpoints/
├── assets/
└── .gitignore
```

`results/` 中的生成结果和 `checkpoints/` 中的模型 checkpoint 默认被 Git 忽略。

## 代码结构说明

| 路径 | 作用 |
| --- | --- |
| `configs/` | 保存默认路径、Qwen 推理、TRL GRPO 训练和评估相关 YAML 配置。 |
| `data/raw/` | 存放可选的外部原始数据，例如 Game24 CSV。大文件不应提交到 Git。 |
| `data/processed/` | 存放生成后的 JSONL 训练集、测试集和 OOD 数据，供 baseline、评估和 GRPO 脚本读取。 |
| `data/examples/` | 存放小规模示例或数据格式说明。 |
| `docs/` | 存放项目说明、实现审计和实验记录等文档。 |
| `src/data/` | 24 点数据生成、Game24/ToT 数据转换、Countdown 风格 OOD 数据准备，以及 dataset 工具函数。 |
| `src/prompts/` | R1 风格 prompt 模板和 baseline prompt 构造函数。 |
| `src/verifier/` | 答案抽取、安全算式解析、数字使用检查和基于规则的 reward 计算。 |
| `src/models/` | 轻量生成接口和基于 `transformers` 的 Qwen 推理封装。 |
| `src/baseline/` | CoT baseline、Best-of-N 选择和可选 ToT 风格搜索占位。 |
| `src/grpo/` | TRL GRPO 训练入口、项目自定义 reward functions 和 callbacks。该模块必须调用 Hugging Face `trl.GRPOTrainer`，不能自行实现 GRPO。 |
| `src/eval/` | 预测结果打分、指标聚合和 success rate 可视化。 |
| `src/utils/` | JSONL/YAML I/O、日志和随机种子等通用工具。 |
| `scripts/` | 常用运行脚本，以及 TRL 使用审计和 smoke test 脚本。 |
| `results/` | 存放 baseline 输出、评估指标和图表。该目录默认被 Git 忽略。 |
| `checkpoints/` | 存放训练得到的模型 checkpoint。该目录默认被 Git 忽略。 |
| `assets/` | 存放课程项目相关论文 PDF 和参考材料。 |

## 任务模块

| 编号 | 模块 | GPU 需求 | 说明 |
| --- | --- | --- | --- |
| 任务 1 | GRPO 训练 | 最高 | 使用 TRL `GRPOTrainer` 训练 Qwen2.5-1.5B-Instruct，并保存 checkpoint。 |
| 任务 2 | 数据处理 | 很低 | 构造 24 点训练集、测试集和 OOD 数据。 |
| 任务 3 | Verifier / Reward | 很低 | 本地 CPU 侧答案检查和规则 reward 计算，不训练奖励模型。 |
| 任务 4 | Baseline / Best-of-N | 较高 | 批量调用 Qwen 推理，运行 CoT 和 Best-of-N baseline。 |
| 任务 5 | 评估聚合 / 可视化 | 很低 | 统计 success rate，绘制 reward / accuracy 曲线或柱状图。 |

其中 GRPO 训练模块最消耗 GPU 资源，服务器资源分配时应优先保障负责 GRPO 的同学。

## 常用运行命令

在项目根目录运行：

```bash
bash scripts/run_prepare_data.sh
bash scripts/run_baseline_cot.sh
bash scripts/run_best_of_n.sh
bash scripts/run_eval.sh
bash scripts/run_grpo_trl.sh
```

`run_prepare_data.sh` 会生成标准化 JSONL 数据，默认写入 `data/processed/train.jsonl` 和 `data/processed/test.jsonl`。

`run_baseline_cot.sh` 和 `run_best_of_n.sh` 默认运行占位 baseline，并将输出保存到 `results/baseline/`。当本地或服务器已经准备好 Qwen 权重后，可以在对应 Python 模块中加入 `--use-model` 参数运行真实推理。

`run_eval.sh` 会聚合 accuracy / success rate，并将图表保存到 `results/figures/success_rate.png`。

`run_grpo_trl.sh` 会读取 `configs/grpo_trl.yaml`，并启动 `src.grpo.train_trl_grpo`。训练入口的核心逻辑如下：

```python
from trl import GRPOConfig, GRPOTrainer

trainer = GRPOTrainer(
    model=model_name_or_path,
    reward_funcs=[format_reward_func, tag_count_reward_func, answer_reward_func],
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
)
trainer.train()
```

GRPO 训练入口支持以下命令行覆盖：

```bash
python -m src.grpo.train_trl_grpo \
  --config configs/grpo_trl.yaml \
  --train_file data/processed/train.jsonl \
  --eval_file data/processed/test.jsonl \
  --output_dir checkpoints/grpo_24game \
  --max_train_samples 8 \
  --run_name smoke
```

训练脚本会将数据规范化为至少包含 `id`、`numbers`、`target`、`prompt` 的 Hugging Face Dataset。如果原始数据使用 `plain_prompt`、`input`、`nums` 等字段，脚本会做兼容转换；如果没有 prompt，则使用 `src/prompts/r1_prompt.py` 自动构造 R1 风格 prompt。

训练相关输出默认保存到：

| 路径 | 内容 |
| --- | --- |
| `checkpoints/grpo_24game/` | 训练得到的模型 checkpoint 或 LoRA adapter。 |
| `results/grpo/run_config.json` | 本次训练解析后的配置副本。 |
| `results/grpo/training_metrics.jsonl` | 训练过程中的 log history。 |
| `results/grpo/training_metrics.json` | 汇总后的训练 metrics。 |
| `results/grpo/grpo_results.jsonl` | 可选 checkpoint 评估逐条结果。 |
| `results/grpo/grpo_metrics.json` | 可选 checkpoint 评估指标。 |

## 验证 TRL GRPOTrainer 使用情况

运行：

```bash
python scripts/check_trl_grpo_usage.py
python scripts/smoke_test_trl_grpo.py
python scripts/check_reward_boundaries.py
```

项目应报告能够成功导入并调用 Hugging Face TRL 的 `GRPOTrainer`。自检脚本还会检查仓库中是否存在可疑的自定义 GRPO trainer 或手写 policy update / advantage / KL / rollout buffer 等逻辑。

小样本 GRPO debug 训练后，可以运行：

```bash
python scripts/analyze_grpo_logs.py \
  --metrics results/grpo/training_metrics.jsonl \
  --output results/grpo/log_audit.json
```

`docs/grpo_debug_plan.md` 记录了服务器环境验证、小样本试跑、日志检查，以及正式实验前需要等待任务 2/3/4/5 交付的内容。

任务四同学请优先阅读：

```text
docs/task4_handoff.md
docs/task4_experiment_guide.md
```

其中记录了当前推荐主 checkpoint、Best-of-N 正式评估脚本、v4/v8/v9 结果对比、failure report 用法，以及 baseline / ToT / test-time compute 的具体实验步骤。

## 数据格式示例

处理后的样本格式：

```json
{
  "id": "sample_0001",
  "numbers": [1, 3, 4, 6],
  "target": 24,
  "prompt": [
    {"role": "system", "content": "You are a careful 24 game solver..."},
    {"role": "user", "content": "Use the numbers 1, 3, 4, 6 exactly once..."}
  ],
  "plain_prompt": "Use the numbers 1, 3, 4, 6 exactly once to make 24..."
}
```

Baseline 结果格式：

```json
{
  "id": "sample_0001",
  "numbers": [1, 3, 4, 6],
  "completion": "<think>\n...\n</think>\n<answer>\n6 / (1 - 3 / 4)\n</answer>",
  "answer": "6 / (1 - 3 / 4)",
  "answer_reward": 1.0,
  "format_reward": 1.0,
  "success": true
}
```

## 两周计划

第 1-3 天：完成基础框架、数据格式、verifier 和可运行流水线。

第 4-8 天：完成主要实验，包括 Qwen 推理、baseline、Best-of-N 和第一轮 GRPO 训练。

第 9-11 天：进行改进实验、消融实验、reward 变体和超参数对比。

第 12-14 天：整理实验结果、绘图、撰写报告和准备展示。
