# NLP_Final

NLP course final project scaffold for a 24 game reasoning task. The project is organized around Qwen inference, verifier/reward scoring, CoT and Best-of-N baselines, TRL-based GRPO training, and evaluation visualization.

The main training path is Hugging Face TRL's `GRPOTrainer`. We only implement project-specific data processing, R1 prompts, answer extraction, rule-based rewards, baseline inference, and evaluation utilities.

This repository may borrow engineering ideas from `huggingface/open-r1`, especially reward functions, R1-style prompt formatting, GRPO script organization, and lightweight evaluation design. It should not copy the whole `open-r1` repository or migrate unrelated large-scale data generation, complex benchmark harnesses, or distributed service configuration.

## Repository Access

GitHub repository: <https://github.com/TillyEndless/NLP_Final>

The repository is private. Team members need to provide their GitHub account email and be invited before they can access it.

## Git Workflow

Do not develop directly on `main`.

1. For first-time editing, pull the `main` branch locally to create your local repository.
2. From `main`, switch to a new independent branch for your own work.
3. Make all later commits on your own branch to avoid affecting other team members.
4. Everyone's branches will be merged back into `main` by stage. When that happens, the team will be notified to pull the latest `main`.
5. Never develop directly on `main`.

Initial setup:

```bash
git clone https://github.com/TillyEndless/NLP_Final.git
cd NLP_Final
git checkout main
git pull origin main
git checkout -b your_name_task_branch
```

Later commits:

```bash
git add .
git commit -m "init project structure"
git push origin your_name_task_branch
```

## Environment

Python 3.10+ is recommended.

Conda setup:

```bash
conda create -n nlp-final python=3.11 -y
conda activate nlp-final
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you plan to run GRPO training on a CUDA GPU, install the PyTorch build that matches the server CUDA version before installing or validating the rest of the dependencies. For CPU-only preprocessing and evaluation, the default `requirements.txt` installation is enough.

Virtualenv setup:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The CPU-side data, verifier, baseline placeholder, and evaluation pipeline run without real Qwen weights. Real Qwen inference uses `transformers`; GRPO training uses `trl.GRPOTrainer`.

## Directory Structure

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
└── .gitignore
```

Generated outputs in `results/` and model checkpoints in `checkpoints/` are ignored by Git.

## Code Structure

| Path | Purpose |
| --- | --- |
| `configs/` | YAML configs for default paths, Qwen inference, TRL GRPO training, and evaluation. |
| `data/raw/` | Optional external raw data, such as Game24 CSV files. Large raw files should not be committed. |
| `data/processed/` | Generated JSONL train/test/OOD splits consumed by baseline, eval, and GRPO scripts. |
| `data/examples/` | Small examples or notes for data format demonstrations. |
| `src/data/` | 24 Game data generation, Game24/ToT conversion, Countdown-style OOD preparation, and dataset helpers. |
| `src/prompts/` | R1-style prompt templates and baseline prompt builders. |
| `src/verifier/` | Answer extraction, safe arithmetic expression parsing, number-use checking, and rule-based reward scoring. |
| `src/models/` | Lightweight model generation interfaces and Qwen `transformers` inference wrapper. |
| `src/baseline/` | CoT baseline, Best-of-N selection, and optional ToT-style search placeholder. |
| `src/grpo/` | TRL GRPO training entry, project reward functions, and callbacks. This module must call Hugging Face `trl.GRPOTrainer` rather than implementing GRPO itself. |
| `src/eval/` | Prediction scoring, metric aggregation, and success-rate visualization. |
| `src/utils/` | Shared JSONL/YAML I/O, logging, and random seed helpers. |
| `scripts/` | Shell entrypoints plus TRL usage audit and smoke-test scripts. |
| `docs/` | Project notes and implementation audit documents. |
| `results/` | Generated baseline outputs, evaluation metrics, and figures. Ignored by Git. |
| `checkpoints/` | Saved training checkpoints. Ignored by Git. |
| `assets/` | Paper PDFs and reference materials for the course project. |

## Task Modules

| ID | Module | GPU Need | Description |
| --- | --- | --- | --- |
| Task 1 | GRPO training | Highest | Multi-round training, hyperparameter tuning, checkpoint saving |
| Task 2 | Data processing | Very low | Local CPU preprocessing |
| Task 3 | Verifier / Reward | Very low | Local CPU answer checking and reward scoring |
| Task 4 | Baseline / Best-of-N | High | Batch Qwen inference |
| Task 5 | Evaluation aggregation / visualization | Very low | Local CPU metrics and figures |

The GRPO module is expected to consume the most GPU resources and should be prioritized for the GRPO owner on server resources.

## Runnable Commands

From the project root:

```bash
bash scripts/run_prepare_data.sh
bash scripts/run_baseline_cot.sh
bash scripts/run_best_of_n.sh
bash scripts/run_eval.sh
bash scripts/run_grpo_trl.sh
```

`run_prepare_data.sh` creates normalized prompt-only JSONL splits in `data/processed/train.jsonl` and `data/processed/test.jsonl`.

`run_baseline_cot.sh` and `run_best_of_n.sh` run placeholder baselines by default and save JSONL outputs to `results/baseline/`. Add `--use-model` to the underlying Python modules when Qwen weights are available.

`run_eval.sh` computes accuracy, aggregates method metrics, and saves a bar chart to `results/figures/success_rate.png`.

`run_grpo_trl.sh` loads `configs/grpo_trl.yaml` and launches `src.grpo.train_trl_grpo`, whose training entry calls:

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

## Verify TRL GRPOTrainer usage

Run:

```bash
python scripts/check_trl_grpo_usage.py
python scripts/smoke_test_trl_grpo.py
```

The project should report that it imports and calls Hugging Face TRL `GRPOTrainer`.

## Sample Format

Processed samples use this schema:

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

Baseline results use this schema:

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

## Two-Week Plan

Day 1-3: basic framework and runnable pipeline.

Day 4-8: main experiments, including Qwen inference, baselines, and first GRPO runs.

Day 9-11: improvements, ablations, reward variants, and hyperparameter comparison.

Day 12-14: report writing, visualization, and presentation preparation.
