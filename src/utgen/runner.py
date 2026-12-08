"""The test harness. Runs INSIDE a throwaway subprocess (see sandbox.py), never in your main process.

Reads one JSON job from stdin:
  {"solution": str, "tests": str, "mutants": [str, ...], "buggy": str | null, "test_timeout": float}
Writes one JSON result to stdout:
  {"ok_ref": bool, "n_tests": int, "failures": [...], "coverage": float, "killed": [bool, ...],
   "buggy_caught": bool | null, "error": str | null}

Much faster than calling pytest once per mutant: the test file is loaded once per program version, and
each test function is called directly. Supports plain `def test_*()` functions, `class Test*` methods,
`pytest.raises`, `pytest.approx` and `@pytest.mark.parametrize`. Fixtures are not supported (the prompt
tells the model not to use them).
"""
import ast, io, json, random, resource, signal, sys, time, types
from contextlib import redirect_stderr, redirect_stdout


class TestTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise TestTimeout()


def load_module(src: str, name="solution"):
    mod = types.ModuleType(name)
    mod.__file__ = f"{name}.py"
    sys.modules[name] = mod
    exec(compile(src, f"{name}.py", "exec"), mod.__dict__)
    return mod


def collect_tests(test_src: str):
    """Exec the test file (it does `from solution import f`, binding to the CURRENT solution module)
    and return a list of (name, zero-arg callable)."""
    ns = {"__name__": "test_solution"}
    exec(compile(test_src, "test_solution.py", "exec"), ns)
    tests = []

    def expand(name, fn):
        marks = [m for m in getattr(fn, "pytestmark", []) if getattr(m, "name", "") == "parametrize"]
        if not marks:
            return [(name, fn)]
        out = [(name, fn, {})]
        for m in marks:                                   # stacked parametrize = cartesian product
            argnames, values = m.args[0], m.args[1]
            names = [a.strip() for a in argnames.split(",")] if isinstance(argnames, str) else list(argnames)
            new = []
            for (n, f, kw) in out:
                for i, v in enumerate(values):
                    v = getattr(v, "values", v)           # pytest.param(...) objects
                    vals = (v,) if len(names) == 1 else tuple(v)
                    new.append((f"{n}[{i}]", f, {**kw, **dict(zip(names, vals))}))
            out = new
        return [(n, (lambda f=f, kw=kw: f(**kw))) for (n, f, kw) in out]

    for name, obj in list(ns.items()):
        if name.startswith("test") and callable(obj) and not isinstance(obj, type):
            tests += expand(name, obj)
        elif name.startswith("Test") and isinstance(obj, type):
            for attr in dir(obj):
                if attr.startswith("test"):
                    inst = obj()
                    tests += expand(f"{name}.{attr}", getattr(inst, attr))
    return tests


def run_tests(tests, timeout, stop_on_fail=False):
    failures = []
    for name, fn in tests:
        random.seed(0)
        signal.setitimer(signal.ITIMER_REAL, timeout)
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                fn()
        except TestTimeout:
            failures.append({"test": name, "error": "timeout"})
        except BaseException as e:  # noqa: BLE001 - any exception means the test failed
            failures.append({"test": name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if failures and stop_on_fail:
            break
    return failures


def executable_lines(src: str):
    """Line numbers of statements inside functions (docstrings excluded) = what coverage counts."""
    lines = set()
    for fn in ast.walk(ast.parse(src)):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(fn):
                if isinstance(node, ast.stmt) and node is not fn:
                    if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) \
                            and isinstance(node.value.value, str):
                        continue
                    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        lines.add(node.lineno)
    return lines


def version_fails(src, test_src, timeout):
    """True if the test suite fails on this version of the code (= the version is 'killed')."""
    try:
        load_module(src)
        tests = collect_tests(test_src)
    except BaseException:  # noqa: BLE001 - a version that can't even load is killed
        return True
    return bool(run_tests(tests, timeout, stop_on_fail=True))


def main():
    job = json.loads(sys.stdin.read())
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, _alarm)
    sys.setrecursionlimit(3000)
    timeout = job.get("test_timeout", 2.0)
    res = {"ok_ref": False, "n_tests": 0, "failures": [], "coverage": 0.0, "killed": [],
           "buggy_caught": None, "error": None}
    try:
        load_module(job["solution"])
        tests = collect_tests(job["tests"])
    except BaseException as e:  # noqa: BLE001
        res["error"] = f"load: {type(e).__name__}: {str(e)[:300]}"
        print(json.dumps(res)); return
    res["n_tests"] = len(tests)

    # 1) reference run with line tracing -> validity + coverage
    hit = set()

    def tracer(frame, event, arg):
        if frame.f_code.co_filename == "solution.py":
            if event == "line":
                hit.add(frame.f_lineno)
            return tracer
        return None
    sys.settrace(tracer)
    t0 = time.perf_counter()
    fails = run_tests(tests, timeout)
    ref_time = time.perf_counter() - t0
    sys.settrace(None)
    # mutants that loop forever are common (`i += 1` -> `i -= 1`): give each version a budget
    # proportional to how long the correct code took, instead of the full timeout per test
    mut_timeout = min(timeout, max(0.25, 20 * ref_time / max(1, len(tests))))
    res["failures"] = fails
    res["ok_ref"] = bool(tests) and not fails
    lines = executable_lines(job["solution"])
    res["coverage"] = len(hit & lines) / len(lines) if lines else 1.0

    # 2) mutants and the optional buggy version: only meaningful if the suite is valid on the reference
    if res["ok_ref"]:
        res["killed"] = [version_fails(m, job["tests"], mut_timeout) for m in job.get("mutants", [])]
        if job.get("buggy"):
            res["buggy_caught"] = version_fails(job["buggy"], job["tests"], mut_timeout)
    else:
        res["killed"] = [False] * len(job.get("mutants", []))
        res["buggy_caught"] = False if job.get("buggy") else None
    print(json.dumps(res))


if __name__ == "__main__":
    main()
