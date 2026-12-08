"""Phase A, step 3: generate C code from your trained tiny GPT.

python phaseA_scratch/sample.py --data data/scratch --ckpt runs/tiny/ckpt.pt --prompt "int main(void) {"
"""
import argparse
import torch
from tokenizers import Tokenizer
from model import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--prompt", default="#include <stdio.h>\n\nint main(void) {\n")
ap.add_argument("--tokens", type=int, default=300); ap.add_argument("--temperature", type=float, default=0.8)
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu"
tok = Tokenizer.from_file(f"{args.data}/tokenizer.json")
ck = torch.load(args.ckpt, map_location=device)
model = GPT(GPTConfig(**ck["cfg"])).to(device).eval()
model.load_state_dict(ck["model"])
idx = torch.tensor([tok.encode(args.prompt).ids], device=device)
out = model.generate(idx, args.tokens, temperature=args.temperature)
print(tok.decode(out[0].tolist()))
