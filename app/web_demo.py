"""Browser demo (Gradio). Same local model server as the CLI.   python app/web_demo.py -> http://127.0.0.1:7860"""
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from utgen.evaluate import ask                       # noqa: E402
from utgen.mutate import generate_mutants            # noqa: E402
from utgen.prompt import parse_reply, to_messages    # noqa: E402
from utgen.sandbox import mutation_score, run_suite  # noqa: E402

URL = "http://localhost:8080/v1"


def run(code, spec):
    tests = parse_reply(ask(URL, "utgen", to_messages(spec, code)))
    if tests is None:
        return "The model did not return a test file.", ""
    muts = generate_mutants(code, max_n=30)
    res = run_suite(code, tests, [m for m, _ in muts])
    if res.get("error"):
        return f"**Test file did not load:** `{res['error']}`", tests
    if res["failures"]:
        lines = "\n".join(f"- `{f['test']}`: {f['error']}" for f in res["failures"])
        return (f"**{len(res['failures'])} of {res['n_tests']} tests fail on this code.** "
                f"Either the code has a bug or a test is wrong:\n\n{lines}"), tests
    missed = [d for (m, d), k in zip(muts, res["killed"]) if not k]
    report = (f"**All {res['n_tests']} tests pass.** Line coverage {100 * res['coverage']:.0f}% · "
              f"mutation score {100 * mutation_score(res):.0f}% "
              f"({sum(res['killed'])}/{len(muts)} injected bugs caught)")
    if missed:
        report += "\n\n**Not caught yet:**\n" + "\n".join(f"- {d}" for d in missed[:8])
    return report, tests


with gr.Blocks(title="utgen: offline unit-test generator") as demo:
    gr.Markdown("# utgen\nPaste a Python function. A 2B model on this laptop writes pytest tests, runs them, "
                "and grades them by injecting bugs into your code.")
    code = gr.Code(language="python", label="Your function", lines=18)
    spec = gr.Textbox(label="What should it do? (optional; the docstring is used otherwise)", lines=2)
    btn = gr.Button("Generate tests", variant="primary")
    report = gr.Markdown()
    tests = gr.Code(language="python", label="Generated tests (pytest)")
    btn.click(run, [code, spec], [report, tests])

demo.launch()
