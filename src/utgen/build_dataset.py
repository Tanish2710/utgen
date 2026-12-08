"""Phase B: problems -> verified training / evaluation examples.

For each problem:
  1. the gold tests must pass on the reference solution, with high line coverage;
  2. mutants are generated, and the ones the gold tests kill are kept ("killable": provably not equivalent);
  3. two kinds of examples are written:
       clean: the prompt shows the correct code       -> target = gold tests (all pass)
       buggy: the prompt shows a killable mutant       -> target = the SAME gold tests (they fail on it)
     Buggy examples teach the model to trust the specification instead of copying the code's behaviour.

python -m utgen.build_dataset --problems data/raw/kodcode_problems.jsonl --out data --workers 14
python -m utgen.build_dataset --problems data/raw/humanevalfix_problems.jsonl --out data --eval_only humanevalfix
"""
import argparse, ast, json, random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .mutate import generate_mutants
from .prompt import to_messages
from .sandbox import run_suite


def process(args):
    p, seed, min_cov, max_mut, min_killable = args
    if len(p["solution"]) > 4000 or len(p["gold_tests"]) > 6000:
        return None, "too long"
    try:
        muts = generate_mutants(p["solution"], max_n=max_mut, seed=seed)
    except SyntaxError:
        return None, "unparseable"
    res = run_suite(p["solution"], p["gold_tests"], [m for m, _ in muts], buggy=p.get("buggy"))
    if not res["ok_ref"]:
        return None, "gold tests fail on reference"
    if res["coverage"] < min_cov:
        return None, "low coverage"
    killable = [(m, d) for (m, d), k in zip(muts, res["killed"]) if k]
    if len(killable) < min_killable:
        return None, "too few killable mutants"
    if p.get("buggy") and not res["buggy_caught"]:
        return None, "gold tests miss the real bug"
    return {**p, "gold_coverage": res["coverage"], "gold_ms": len(killable) / max(1, len(muts)),
            "killable": killable[:20]}, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True); ap.add_argument("--out", default="data")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--buggy_frac", type=float, default=0.4)
    ap.add_argument("--min_cov", type=float, default=0.8); ap.add_argument("--max_mutants", type=int, default=30)
    ap.add_argument("--min_killable", type=int, default=3)
    ap.add_argument("--min_gold_ms", type=float, default=0.0,
                    help="quality filter: keep problems whose gold suite kills at least this share of ALL mutants")
    ap.add_argument("--rich_train", action="store_true", help="also store scoring fields in train.jsonl (for RL)")
    ap.add_argument("--eval_only", help="write everything to one eval file with this name (e.g. humanevalfix)")
    a = ap.parse_args()
    probs = [json.loads(l) for l in open(a.problems)]
    jobs = [(p, a.seed * 1_000_003 + i, a.min_cov, a.max_mutants, a.min_killable) for i, p in enumerate(probs)]
    kept, why = [], Counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for p, reason in ex.map(process, jobs, chunksize=4):
            why[reason] += 1
            if p and p["gold_ms"] < a.min_gold_ms:
                p, reason = None, "weak gold tests"
                why["ok"] -= 1; why[reason] += 1
            if p:
                kept.append(p)
    print(f"{len(probs)} problems -> {len(kept)} kept | {dict(why)}")

    out = Path(a.out); (out / "final").mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    if a.eval_only:                                   # e.g. HumanEvalFix: shown code = the real human bug
        with open(out / "final" / f"{a.eval_only}.jsonl", "w") as f:
            for p in kept:
                f.write(json.dumps({**p, "shown_code": p.get("buggy") or p["solution"],
                                    "is_buggy": bool(p.get("buggy"))}) + "\n")
        return

    ids = sorted(p["id"] for p in kept)               # split by PROBLEM, never by example
    rng.shuffle(ids)
    n = len(ids)
    split_of = {pid: ("test" if i < max(1, n // 20) else "val" if i < max(2, n // 10) else "train")
                for i, pid in enumerate(ids)}
    files = {s: open(out / "final" / f"{s}.jsonl", "w") for s in ("train", "val", "test")}
    counts = Counter()
    for p in kept:
        s = split_of[p["id"]]
        buggy = rng.random() < a.buggy_frac
        # mutants come out of ast.unparse (comments dropped, quotes normalised). Show correct code in the SAME
        # format, or the model learns the shortcut "reformatted code = buggy" instead of reading the logic.
        shown = rng.choice(p["killable"])[0] if buggy else ast.unparse(ast.parse(p["solution"]))
        row = {"id": p["id"], "source": p["source"], "is_buggy": buggy,
               "messages": to_messages(p["spec"], shown, p["gold_tests"])}
        if s != "train" or a.rich_train:               # eval rows carry what the scorer needs
            row.update({"spec": p["spec"], "solution": p["solution"], "shown_code": shown,
                        "gold_tests": p["gold_tests"], "killable": p["killable"]})
        files[s].write(json.dumps(row) + "\n"); counts[(s, buggy)] += 1
    print("examples (split, buggy):", dict(counts))


if __name__ == "__main__":
    main()
