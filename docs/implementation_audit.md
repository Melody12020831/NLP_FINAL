# Implementation Audit

## GRPO implementation source

This project uses Hugging Face TRL `GRPOTrainer` as the main GRPO implementation.

Evidence:

- `src/grpo/train_trl_grpo.py` imports `GRPOTrainer` and `GRPOConfig` from `trl`
- `src/grpo/train_trl_grpo.py` constructs `GRPOTrainer(...)`
- `src/grpo/train_trl_grpo.py` passes project reward functions through `reward_funcs`
- `src/grpo/train_trl_grpo.py` calls `trainer.train()`
- `src/grpo/train_trl_grpo.py` saves the trained model or adapter to the configured `output_dir`

## What we implement ourselves

- 24 Game dataset preprocessing and field normalization
- R1-style prompt construction
- answer extraction
- safe expression verifier
- rule-based reward functions
- CoT baseline
- Best-of-N baseline
- evaluation and visualization

## What we do not implement ourselves

- GRPO policy optimization
- advantage computation
- KL penalty implementation
- low-level rollout buffer
- optimizer step logic inside GRPO

## Relation to open-r1

open-r1 is treated as a recipe/reference project for R1-style GRPO training.  
We do not copy the whole open-r1 repository.  
The actual GRPO trainer used in this project is Hugging Face TRL `GRPOTrainer`.

## Self-check commands

```bash
python scripts/check_trl_grpo_usage.py
python scripts/smoke_test_trl_grpo.py --config configs/grpo_trl.yaml --max_train_samples 8
```
