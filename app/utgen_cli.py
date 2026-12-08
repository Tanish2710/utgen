"""utgen: write pytest tests for one function in your project, run them, and grade them with mutation testing.

Start the model once:   llama-server -m models/utgen-2b-q4_k_m.gguf -ngl 99 -c 8192 --port 8080
Then:                   python app/utgen_cli.py mymodule.py my_function [--spec "what it should do"] [--write]
"""
import argparse, ast, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from utgen.evaluate import ask                       # noqa: E402
from utgen.mutate import generate_mutants            # noqa: E402
from utgen.prompt import parse_reply, to_messages    # noqa: E402
from utgen.sandbox import mutation_score, run_suite  # noqa: E402

RED, GREEN, YELLOW, BOLD, END = "\033[31m", "\033[32m", "\033[33m", "\033[1m", "\033[0m"

ap = argparse.ArgumentParser()
ap.add_argument("file"); ap.add_argument("function"); ap.add_argument("--spec", default="")
ap.add_argument("--url", default="http://localhost:8080/v1"); ap.add_argument("--write", action="store_true")
ap.add_argument("--tries", type=int, default=3)
a = ap.parse_args()

src = Path(a.file).read_text()
fn = next((n for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
           and n.name == a.function), None)
if fn is None:
    sys.exit(f"No function named {a.function} in {a.file}")
first = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
fn_src = "\n".join(src.splitlines()[first - 1: fn.end_lineno])
spec = a.spec or ast.get_docstring(fn) or ""

# mutants only inside this function (the rest of the file is context, not under test)
mutants = [(m, d) for m, d in generate_mutants(src, max_n=200)
           if first <= int(re.search(r"line (\d+)", d).group(1)) <= fn.end_lineno][:30]

tests, res = None, None
for attempt in range(a.tries):
    reply = ask(a.url, "utgen", to_messages(spec, fn_src), temperature=0.0 if attempt == 0 else 0.7)
    tests = parse_reply(reply)
    if tests is None:
        continue
    res = run_suite(src, tests, [m for m, _ in mutants])
    if res["n_tests"] and not res.get("error"):
        break
if tests is None or res is None:
    sys.exit("The model did not produce a test file. Is llama-server running?")

module = Path(a.file).stem
tests_out = tests.replace("from solution import", f"from {module} import")
print(f"{BOLD}Generated {res['n_tests']} tests for {a.function}(){END}\n")
if res.get("error"):
    print(f"{RED}The test file did not load: {res['error']}{END}")
elif res["failures"]:
    print(f"{YELLOW}{len(res['failures'])} test(s) FAIL on your current code.{END} Either your function has a bug "
          f"or the test's expectation is wrong. Check each one:")
    for f in res["failures"]:
        print(f"  - {f['test']}: {f['error']}")
else:
    ms = mutation_score(res)
    print(f"{GREEN}All tests pass on your current code.{END}")
    print(f"Line coverage of the file: {100 * res['coverage']:.0f}%   "
          f"Mutation score: {100 * ms:.0f}% ({sum(res['killed'])}/{len(mutants)} injected bugs caught)")
    missed = [d for (m, d), k in zip(mutants, res["killed"]) if not k]
    if missed:
        print(f"\n{BOLD}These changes to your code would NOT be caught by the tests:{END}")
        for d in missed[:8]:
            print(f"  - {d}")
        print("Add tests for those, or they may be harmless (equivalent) changes.")
if a.write:
    out = Path(a.file).parent / f"test_{a.function}.py"
    out.write_text(tests_out)
    print(f"\nSaved {out}")
else:
    print(f"\n{BOLD}--- test file ---{END}\n{tests_out}")
