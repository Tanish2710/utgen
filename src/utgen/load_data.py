"""Turn public datasets into one common "problem" format:
  {"id", "source", "entry", "spec", "solution", "gold_tests", "buggy" (optional)}

python -m utgen.load_data kodcode   --out data/raw/kodcode_problems.jsonl   [--limit 60000]
python -m utgen.load_data humanevalfix --out data/raw/humanevalfix_problems.jsonl
python -m utgen.load_data kodcode --from_jsonl data/raw/kodcode_sample.jsonl --out ...   (offline / testing)
"""
import argparse, json, re


def kodcode_rows(a):
    if a.from_jsonl:
        yield from (json.loads(l) for l in open(a.from_jsonl))
    else:
        from datasets import load_dataset   # pip install datasets
        yield from load_dataset("KodCode/KodCode-V1", split="train", streaming=True)


def from_kodcode(row, max_bench_sim=0.85):
    if (row.get("benchmark_similarity") or 0) > max_bench_sim:
        return None                       # too close to a public benchmark problem: avoid contamination
    info = row.get("test_info") or []
    if len(info) != 1 or "from solution import" not in row["test"]:
        return None                       # v1: exactly one function under test
    return {"id": row["question_id"], "source": f"kodcode/{row['subset']}", "entry": info[0]["function_name"],
            "spec": row["question"], "solution": row["solution"], "gold_tests": row["test"]}


def humaneval_rows(a):
    if a.from_jsonl:
        yield from (json.loads(l) for l in open(a.from_jsonl))
    else:
        from datasets import load_dataset
        yield from load_dataset("bigcode/humanevalpack", "python", split="test")


def from_humanevalpack(row):
    """HumanEvalFix: a function, a REAL human-inserted bug, and the original tests (a `check` function)."""
    check = re.sub(r"\n\s*check\(\w+\)\s*$", "\n", row["test"].rstrip())   # drop the trailing call
    tests = (f"from solution import *\n{row.get('import') or ''}\n{check}\n\n\n"
             f"def test_check():\n    check({row['entry_point']})\n")
    return {"id": row["task_id"], "source": "humanevalfix", "entry": row["entry_point"],
            "spec": row["docstring"], "solution": row["prompt"] + row["canonical_solution"],
            "buggy": row["prompt"] + row["buggy_solution"], "gold_tests": tests, "bug_type": row.get("bug_type")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["kodcode", "humanevalfix"]); ap.add_argument("--out", required=True)
    ap.add_argument("--from_jsonl"); ap.add_argument("--limit", type=int, default=10**9)
    ap.add_argument("--max_bench_sim", type=float, default=0.85)
    a = ap.parse_args()
    rows, conv = (kodcode_rows(a), from_kodcode) if a.which == "kodcode" else (humaneval_rows(a), from_humanevalpack)
    n = 0
    with open(a.out, "w") as f:
        for row in rows:
            p = conv(row, a.max_bench_sim) if a.which == "kodcode" else conv(row)
            if p:
                f.write(json.dumps(p) + "\n"); n += 1
            if n >= a.limit:
                break
    print(f"wrote {n} problems to {a.out}")
