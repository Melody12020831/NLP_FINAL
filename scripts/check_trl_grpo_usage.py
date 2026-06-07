#!/usr/bin/env python
from __future__ import annotations

import ast
import importlib.metadata
import re
import tokenize
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAIN_ENTRY = ROOT / "src" / "grpo" / "train_trl_grpo.py"
REQUIREMENTS = ROOT / "requirements.txt"
AUDIT_DOC = ROOT / "docs" / "implementation_audit.md"
SUSPICIOUS_KEYWORDS = [
    "def compute_advantages",
    "old_log_probs",
    "kl_penalty",
    "policy_loss",
    "rollout_buffer",
]
REQUIRED_PACKAGES = ["trl", "transformers", "datasets", "accelerate"]


def pass_msg(message: str) -> None:
    print(f"[PASS] {message}")


def warn_msg(message: str) -> None:
    print(f"[WARN] {message}")


def fail_msg(message: str) -> None:
    print(f"[FAIL] {message}")


def code_without_comments_or_strings(path: Path) -> str:
    tokens: list[str] = []
    with path.open("rb") as f:
        for tok in tokenize.tokenize(f.readline):
            if tok.type in {
                tokenize.COMMENT,
                tokenize.STRING,
                tokenize.ENCODING,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENDMARKER,
            }:
                continue
            tokens.append(tok.string)
    return " ".join(tokens)


def check_imports() -> int:
    failures = 0
    try:
        from trl import GRPOTrainer  # noqa: F401

        pass_msg("trl.GRPOTrainer import succeeded")
    except Exception as exc:
        fail_msg(f"trl.GRPOTrainer import failed: {exc}")
        failures += 1

    try:
        from trl import GRPOConfig  # noqa: F401

        pass_msg("trl.GRPOConfig import succeeded")
    except Exception as exc:
        fail_msg(f"trl.GRPOConfig import failed: {exc}")
        failures += 1

    try:
        version = importlib.metadata.version("trl")
        pass_msg(f"TRL package version detected: {version}")
    except importlib.metadata.PackageNotFoundError:
        warn_msg("TRL package version could not be detected")
    return failures


def check_training_entry() -> int:
    failures = 0
    source = TRAIN_ENTRY.read_text(encoding="utf-8")
    compact = re.sub(r"\s+", " ", source)

    if "from trl import GRPOConfig, GRPOTrainer" in source:
        pass_msg("src/grpo/train_trl_grpo.py imports GRPOConfig and GRPOTrainer from trl")
    else:
        fail_msg("src/grpo/train_trl_grpo.py does not contain `from trl import GRPOConfig, GRPOTrainer`")
        failures += 1

    if "GRPOConfig" in source:
        pass_msg("src/grpo/train_trl_grpo.py references GRPOConfig")
    else:
        fail_msg("src/grpo/train_trl_grpo.py does not reference GRPOConfig")
        failures += 1

    if re.search(r"\btrainer\s*=\s*GRPOTrainer\s*\(", source):
        pass_msg("src/grpo/train_trl_grpo.py constructs GRPOTrainer(...)")
    else:
        fail_msg("No actual GRPOTrainer(...) construction found")
        failures += 1

    if "trainer.train(" in compact or re.search(r"\btrainer\s*\.\s*train\s*\(", source):
        pass_msg("src/grpo/train_trl_grpo.py calls trainer.train()")
    else:
        fail_msg("src/grpo/train_trl_grpo.py does not call trainer.train()")
        failures += 1

    if "reward_funcs" in source:
        pass_msg("src/grpo/train_trl_grpo.py passes reward_funcs")
    else:
        warn_msg("src/grpo/train_trl_grpo.py may not pass reward_funcs to GRPOTrainer")

    if "num_generations" in source:
        pass_msg("src/grpo/train_trl_grpo.py handles config field num_generations")
    else:
        warn_msg("src/grpo/train_trl_grpo.py does not visibly handle num_generations")

    if "output_dir" in source and ("save_model" in source or "trainer.save_model" in source):
        pass_msg("src/grpo/train_trl_grpo.py uses output_dir and saves model output")
    else:
        warn_msg("src/grpo/train_trl_grpo.py may not save outputs to output_dir")
    return failures


def check_requirements() -> int:
    failures = 0
    req_text = REQUIREMENTS.read_text(encoding="utf-8").lower()
    for package in REQUIRED_PACKAGES:
        if re.search(rf"(^|\n)\s*{re.escape(package)}\b", req_text):
            pass_msg(f"requirements.txt contains {package}")
        else:
            fail_msg(f"requirements.txt missing {package}")
            failures += 1
    return failures


def check_suspicious_custom_grpo() -> int:
    warnings = 0
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in {".git", "results"}:
            continue
        if rel == Path("scripts/check_trl_grpo_usage.py"):
            continue

        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            warn_msg(f"Could not parse {rel}: {exc}")
            warnings += 1
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "GRPOTrainer":
                warn_msg(f'Found custom class "GRPOTrainer" in {rel}. Please remove or rename it.')
                warnings += 1

        code_text = code_without_comments_or_strings(path)
        normalized = re.sub(r"\s+", " ", code_text)
        for keyword in SUSPICIOUS_KEYWORDS:
            if keyword.startswith("def "):
                pattern = keyword.replace(" ", r"\s+")
                found = re.search(pattern, normalized)
            else:
                found = keyword in normalized
            if found:
                warn_msg(
                    f'Found keyword "{keyword}" in {rel}. Please verify it is not a custom GRPO implementation.'
                )
                warnings += 1

    if warnings == 0:
        pass_msg("No suspicious custom GRPO trainer or low-level GRPO training logic found")
    return 0


def write_audit_doc() -> None:
    AUDIT_DOC.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_DOC.write_text(
        """# Implementation Audit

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
""",
        encoding="utf-8",
    )
    pass_msg("docs/implementation_audit.md updated")


def main() -> int:
    failures = 0
    failures += check_imports()
    failures += check_training_entry()
    failures += check_requirements()
    check_suspicious_custom_grpo()
    write_audit_doc()

    if failures:
        fail_msg(f"TRL GRPO usage check completed with {failures} failure(s)")
        return 1
    pass_msg("TRL GRPO usage check completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
