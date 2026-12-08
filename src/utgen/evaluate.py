"""Phase C: score any model's test suites. The model is reached through an OpenAI-style endpoint
(llama-server on Kaggle or on the laptop), so one script scores every model.

python -m utgen.evaluate --data data/final/test.jsonl --url http://localhost:8080/v1 --name base-2b
python -m utgen.evaluate --data data/final/humanevalfix.jsonl --url ... --name base-2b-hef
python -m utgen.evaluate --data data/final/test.jsonl --mock gold      # sanity check: ~100% everywhere
python -m utgen.evaluate --data data/final/test.jsonl --mock trivial   # sanity check: valid, low mutation score

Per example (tests are always run against the CORRECT reference solution):
  valid        all tests pass on the correct code (no false alarms) and at least one test exists
  coverage     line coverage of the correct code (0 if invalid)
  mutation     share of known-killable mutants the suite kills (0 if invalid)
  bug_caught   only when the prompt showed buggy code: valid AND at least one test fails on that buggy code
"""
import argparse, csv, json, re, time, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .prompt import parse_reply, to_messages
from .sandbox import mutation_score, run_suite


def ask(url, model, messages, max_tokens=2048, temperature=0.0):
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens,
                       "temperature": temperature}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", body, {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001 - retry on any network hiccup
            if attempt == 2:
                return f"<<error: {e}>>"
            time.sleep(2)


def score(row, reply):
    tests = parse_reply(reply)
    out = {"format_ok": tests is not None, "valid": False, "coverage": 0.0, "mutation": 0.0,
           "bug_caught": None, "n_tests": 0}
    if row.get("is_buggy"):
        out["bug_caught"] = False
    if tests is None:
        return out
    res = run_suite(row["solution"], tests, [m for m, _ in row["killable"]],
                    buggy=row["shown_code"] if row.get("is_buggy") else None)
    out.update(valid=res["ok_ref"], n_tests=res["n_tests"], error=res.get("error"),
               failures=res.get("failures", [])[:3])
    if res["ok_ref"]:
        out.update(coverage=res["coverage"], mutation=mutation_score(res))
        if row.get("is_buggy"):
            out["bug_caught"] = bool(res["buggy_caught"])
    return out


def mock_reply(row, kind):
    if kind == "gold":
        return f"```python\n{row['gold_tests']}\n```"
    entry = re.search(r"def (\w+)\(", row["solution"]).group(1)
    return f"```python\nfrom solution import {entry}\n\ndef test_exists():\n    assert callable({entry})\n```"


def summarize(name, results):
    def mean(key, rs):
        vals = [float(r[key]) for r in rs if r[key] is not None]
        return round(100 * sum(vals) / len(vals), 1) if vals else None
    s = {"name": name, "n": len(results), "valid": mean("valid", results), "coverage": mean("coverage", results),
         "mutation": mean("mutation", results), "bug_caught": mean("bug_caught", results),
         "format_ok": mean("format_ok", results),
         "avg_tests": round(sum(r["n_tests"] for r in results) / max(1, len(results)), 1)}
    by_src = defaultdict(list)
    for r in results:
        by_src[r["source"]].append(r)
    s["mutation_by_source"] = {k: mean("mutation", v) for k, v in sorted(by_src.items())}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--url"); ap.add_argument("--model", default="utgen")
    ap.add_argument("--name", default="run"); ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--mock", choices=["gold", "trivial"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data)][: a.limit]

    def run(row):
        reply = mock_reply(row, a.mock) if a.mock else \
            ask(a.url, a.model, to_messages(row["spec"], row["shown_code"]))
        return {**score(row, reply), "id": row["id"], "source": row["source"], "reply": reply}

    t = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(run, rows))
    out = Path(a.out); out.mkdir(exist_ok=True)
    with open(out / f"{a.name}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    s = summarize(a.name, results); s["seconds"] = round(time.time() - t, 1)
    print(json.dumps(s, indent=2))
    cols = ["name", "n", "valid", "coverage", "mutation", "bug_caught", "avg_tests"]
    new = not (out / "summary.csv").exists()
    with open(out / "summary.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(cols)
        w.writerow([s[c] for c in cols])


if __name__ == "__main__":
    main()
