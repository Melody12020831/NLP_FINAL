import json, operator, itertools
from pathlib import Path
from collections import Counter
from itertools import permutations

def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

def get_keys(rows):
    return {tuple(sorted(r["numbers"])) for r in rows}

OPS = [operator.add, operator.sub, operator.mul, operator.truediv]

def can_reach_24(nums):
    if len(nums) == 1:
        return abs(nums[0] - 24) < 1e-6
    for i, j in permutations(range(len(nums)), 2):
        rest = [nums[k] for k in range(len(nums)) if k != i and k != j]
        for op in OPS:
            try:
                val = op(nums[i], nums[j])
            except ZeroDivisionError:
                continue
            if can_reach_24(rest + [val]):
                return True
    return False

# 1. toy样本字段
toy = load_jsonl("data/processed/toy_24game.jsonl")
print("=== toy[0] ===")
print(json.dumps(toy[0], indent=2, ensure_ascii=False))

# 2. 各split数量
print("\n=== split counts ===")
for name in ["train","valid","test_id","test_ood","test_hard100","test_unsolvable"]:
    rows = load_jsonl(f"data/processed/{name}_24game.jsonl")
    print(f"{name:20s}: {len(rows):4d}  solvable={Counter(r['solvable'] for r in rows)}")

# 3. 重复检查
train = load_jsonl("data/processed/train_24game.jsonl")
valid = load_jsonl("data/processed/valid_24game.jsonl")
test_id = load_jsonl("data/processed/test_id_24game.jsonl")
print(f"\ntrain∩valid:   {len(get_keys(train) & get_keys(valid))}")
print(f"train∩test_id: {len(get_keys(train) & get_keys(test_id))}")
print(f"valid∩test_id: {len(get_keys(valid) & get_keys(test_id))}")

# 4. unsolvable验证
unsol = load_jsonl("data/processed/test_unsolvable_24game.jsonl")
fp = [r for r in unsol if can_reach_24([float(x) for x in r["numbers"]])]
print(f"\nunsolvable误判数: {len(fp)}")
