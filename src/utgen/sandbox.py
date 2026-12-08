"""Run a test suite against code (plus mutants) in a separate, resource-limited Python process.

Used by: the dataset builder (Phase B), the evaluator (Phase C), the RL reward (Phase E) and the app (Phase G).
Untrusted code: run this inside WSL2 / Linux / a container / Kaggle, never on a machine you can't wipe.
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

RUNNER = str(Path(__file__).with_name("runner.py"))


def run_suite(solution: str, tests: str, mutants=(), buggy: str | None = None,
              test_timeout=2.0, total_timeout=None) -> dict:
    job = {"solution": solution, "tests": tests, "mutants": list(mutants), "buggy": buggy,
           "test_timeout": test_timeout}
    total_timeout = total_timeout or 30 + 3 * len(job["mutants"])
    with tempfile.TemporaryDirectory(prefix="utgen_") as wd:
        try:
            p = subprocess.run([sys.executable, "-I", RUNNER], input=json.dumps(job), capture_output=True,
                               text=True, timeout=total_timeout, cwd=wd,
                               env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"})
            return json.loads(p.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            err = "total timeout"
        except (json.JSONDecodeError, IndexError):
            err = f"runner crashed: {p.stderr[-300:]}"
    return {"ok_ref": False, "n_tests": 0, "failures": [], "coverage": 0.0,
            "killed": [False] * len(job["mutants"]), "buggy_caught": False if buggy else None, "error": err}


def mutation_score(result: dict) -> float:
    k = result.get("killed") or []
    return sum(k) / len(k) if k else 0.0
