"""Phase A metric: what share of generated functions are valid Python?

Generates N samples from a prompt, keeps the first complete top-level block of each
(up to the next line that starts at column 0), and checks it with ast.parse.
python phaseA_scratch/parse_rate.py --data runs/gpt46m --ckpt runs/gpt46m/ckpt.pt --n 200
"""
import argparse, ast, re
import torch
from tokenizers import Tokenizer
from model import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--prompt", default="def "); ap.add_argument("--n", type=int, default=200)
ap.add_argument("--tokens", type=int, default=256); ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--device", default=None, help="force cpu / xpu / cuda")
ap.add_argument("--temperature", type=float, default=0.8)
a = ap.parse_args()

device = a.device or ("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
tok = Tokenizer.from_file(f"{a.data}/tokenizer.json")
ck = torch.load(a.ckpt, map_location="cpu")      # load on CPU: skips copying optimizer state to the GPU
model = GPT(GPTConfig(**ck["cfg"])).to(device).eval()
model.load_state_dict(ck["model"])
step = ck["step"]
del ck
torch.manual_seed(0)


def first_block(text):
    """Cut at the first later line that starts at column 0 (a new top-level statement)."""
    m = re.search(r"\n(?=\S)", text[len(a.prompt):])
    return text if m is None else text[: len(a.prompt) + m.start()]


ok = total = 0
prompt_ids = tok.encode(a.prompt).ids
while total < a.n:
    b = min(a.batch, a.n - total)
    idx = torch.tensor([prompt_ids] * b, device=device)
    with torch.no_grad():
        out = model.generate(idx, a.tokens, temperature=a.temperature)
    if device == "xpu":
        torch.xpu.empty_cache()                       # hand cached GPU memory back to the system
    print(f"  {total + b}/{a.n} generated", flush=True)
    for row in out.tolist():
        code = first_block(tok.decode(row))
        try:
            ast.parse(code); ok += 1
        except SyntaxError:
            pass
        total += 1
print(f"{ok}/{total} = {100 * ok / total:.1f}% of generated blocks parse as valid Python "
      f"(step {step}, prompt {a.prompt!r})")
