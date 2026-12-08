"""The ONE place the prompt format lives. Training, evaluation, RL and the app all import it."""
import re

SYSTEM = (
    "You are utgen, a careful Python test engineer. Write a pytest test file for the function shown. "
    "Rules: import it with `from solution import <name>`; write plain `def test_...()` functions "
    "(`@pytest.mark.parametrize` and `pytest.raises` are fine; no fixtures, files, network or randomness); "
    "cover normal cases, edge cases (empty, zero, negative, single element, duplicates, large values) and "
    "invalid inputs if the specification defines them. Base every expected value on the SPECIFICATION: "
    "the implementation may contain bugs. Reply with one ```python block only."
)


def user_msg(spec: str, code: str) -> str:
    spec = spec.strip()[:2500] or "(No separate specification: use the function's name and docstring.)"
    return f"Specification:\n{spec}\n\nImplementation (module `solution`):\n```python\n{code.rstrip()}\n```"


def to_messages(spec, code, tests=None):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(spec, code)}]
    if tests is not None:
        msgs.append({"role": "assistant", "content": f"```python\n{tests.rstrip()}\n```"})
    return msgs


def parse_reply(text: str):
    """Return the test file from a model reply, or None if there is no ```python block."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else None
