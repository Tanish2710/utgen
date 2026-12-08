"""The RL reward for one generated test suite (Phase E). Also used to find "hard" prompts.

  no ```python block                         -> -1.0
  any test fails on the CORRECT code         -> -0.5   (false alarms are the worst thing a test tool can do)
  otherwise  0.2 * line coverage + 0.8 * mutation score
             + 0.5 if the prompt showed buggy code and the suite catches it
             - 0.01 per test beyond 20             (no padding the suite with near-duplicates)
"""
from .prompt import parse_reply
from .sandbox import mutation_score, run_suite


def reward(reply: str, solution: str, killable_sources, shown_code: str, is_buggy: bool) -> float:
    tests = parse_reply(reply)
    if tests is None:
        return -1.0
    res = run_suite(solution, tests, killable_sources, buggy=shown_code if is_buggy else None)
    if not res["ok_ref"]:
        return -0.5
    r = 0.2 * res["coverage"] + 0.8 * mutation_score(res)
    if is_buggy and res["buggy_caught"]:
        r += 0.5
    return r - 0.01 * max(0, res["n_tests"] - 20)
