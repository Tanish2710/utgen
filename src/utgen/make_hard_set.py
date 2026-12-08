"""Phase E, step 1: keep only the training prompts where the SFT model's results VARY.

GRPO learns from differences between answers to the same prompt. If all k samples score the same
(all perfect or all broken), that prompt teaches nothing, so it is dropped.

Needs eval-style rows (with solution / killable / shown_code), so first run:
  python -m utgen.build_dataset ... --rich_train   (writes those fields into train.jsonl too)
python -m utgen.make_hard_set --data data/final/train.jsonl --url http://localhost:8080/v1 --n 1500 --k 4
"""
import argparse, json, random, statistics
from concurrent.futures import ThreadPoolExecutor

from .evaluate import ask
from .prompt import to_messages
from .reward import reward

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--url", required=True)
ap.add_argument("--model", default="utgen"); ap.add_argument("--n", type=int, default=1500)
ap.add_argument("--k", type=int, default=4); ap.add_argument("--min_std", type=float, default=0.05)
ap.add_argument("--out", default="data/final/hard.jsonl"); ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.data)]
random.Random(0).shuffle(rows)
rows = rows[: a.n]


def job(row):
    msgs = to_messages(row["spec"], row["shown_code"])
    kill = [m for m, _ in row["killable"]]
    rs = [reward(ask(a.url, a.model, msgs, temperature=0.9), row["solution"], kill, row["shown_code"],
                 row["is_buggy"]) for _ in range(a.k)]
    return row, msgs, rs


with ThreadPoolExecutor(a.workers) as ex:
    results = list(ex.map(job, rows))
kept = 0
with open(a.out, "w") as f:
    for row, msgs, rs in results:
        if statistics.pstdev(rs) >= a.min_std:
            kept += 1
            f.write(json.dumps({"prompt": msgs, "solution": row["solution"], "killable": [m for m, _ in row["killable"]],
                                "shown_code": row["shown_code"], "is_buggy": row["is_buggy"]}) + "\n")
mean_r = statistics.mean(r for _, _, rs in results for r in rs)
print(f"mean reward of SFT model: {mean_r:.3f} | kept {kept}/{len(results)} prompts with varied results")
