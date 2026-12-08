"""Phase A, step 2: pretrain the tiny GPT. Runs on CPU, Intel XPU, or NVIDIA CUDA (Kaggle T4).

Laptop (single device):   python phaseA_scratch/train.py --data data/scratch --out runs/tiny
Kaggle (2 x T4):          torchrun --nproc_per_node=2 phaseA_scratch/train.py --data ... --out ...
Resume after a cutoff:    add --resume  (it continues from out/ckpt.pt)
"""
import argparse, csv, math, os, time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n_layer", type=int, default=8); ap.add_argument("--n_head", type=int, default=8)
ap.add_argument("--n_embd", type=int, default=512); ap.add_argument("--block_size", type=int, default=512)
ap.add_argument("--batch_size", type=int, default=16, help="sequences per device per micro-step")
ap.add_argument("--grad_accum", type=int, default=4)
ap.add_argument("--max_steps", type=int, default=20000)
ap.add_argument("--lr", type=float, default=6e-4); ap.add_argument("--min_lr", type=float, default=6e-5)
ap.add_argument("--warmup", type=int, default=500); ap.add_argument("--weight_decay", type=float, default=0.1)
ap.add_argument("--eval_every", type=int, default=500); ap.add_argument("--eval_iters", type=int, default=50)
ap.add_argument("--max_hours", type=float, default=11.0, help="stop + save before Kaggle's 12h limit")
ap.add_argument("--resume", action="store_true"); ap.add_argument("--compile", action="store_true")
args = ap.parse_args()

# ---------- device / distributed setup ----------
ddp = int(os.environ.get("RANK", -1)) != -1
if ddp:
    dist.init_process_group("nccl")
    rank, local_rank, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    device = f"cuda:{local_rank}"; torch.cuda.set_device(device)
else:
    rank, world = 0, 1
    device = "cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu"
master = rank == 0
dev_type = device.split(":")[0]
torch.manual_seed(1337 + rank)

# T4 has no bf16 -> fp16 + GradScaler. Intel XPU and CPU -> bf16.
if dev_type == "cuda" and not torch.cuda.is_bf16_supported():
    amp_dtype = torch.float16
else:
    amp_dtype = torch.bfloat16
ctx = torch.autocast(device_type=dev_type, dtype=amp_dtype)
scaler = torch.amp.GradScaler(dev_type, enabled=(amp_dtype == torch.float16))

# ---------- data ----------
data_dir = Path(args.data)
def get_batch(split):
    arr = np.memmap(data_dir / f"{split}.bin", dtype=np.uint16, mode="r")  # re-open: avoids memory leak
    ix = torch.randint(len(arr) - args.block_size - 1, (args.batch_size,))
    x = torch.stack([torch.from_numpy(arr[i:i + args.block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(arr[i + 1:i + 1 + args.block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)

from tokenizers import Tokenizer
vocab = Tokenizer.from_file(str(data_dir / "tokenizer.json")).get_vocab_size()

# ---------- model / optimizer ----------
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
cfg = GPTConfig(vocab_size=vocab, block_size=args.block_size, n_layer=args.n_layer,
                n_head=args.n_head, n_embd=args.n_embd)
model = GPT(cfg).to(device)
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                         {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
step = 0
if args.resume and (out / "ckpt.pt").exists():
    ck = torch.load(out / "ckpt.pt", map_location=device)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    if master: print(f"resumed from step {step}")
if args.compile:
    model = torch.compile(model)
raw = model
if ddp:
    model = DDP(model, device_ids=[local_rank]); raw = model.module

if master:
    n = raw.num_params()
    tok_per_step = args.batch_size * args.block_size * args.grad_accum * world
    print(f"device={device} x{world} | dtype={amp_dtype} | params={n/1e6:.1f}M | tokens/step={tok_per_step:,}")

def lr_at(it):  # linear warmup, then cosine decay to min_lr
    if it < args.warmup:
        return args.lr * (it + 1) / args.warmup
    r = min(1.0, (it - args.warmup) / max(1, args.max_steps - args.warmup))
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (args.lr - args.min_lr)

@torch.no_grad()
def evaluate():
    model.eval(); res = {}
    for split in ("train", "val"):
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(split)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        res[split] = losses.mean().item()
    model.train(); return res

def save():
    torch.save({"model": raw.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg.__dict__}, out / "ckpt.pt")

log = open(out / "log.csv", "a", newline=""); writer = csv.writer(log)
t_start, t0 = time.time(), time.time()
x, y = get_batch("train")
while step < args.max_steps:
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    if step % args.eval_every == 0 and master:
        r = evaluate()
        print(f"step {step}: train {r['train']:.3f} | val {r['val']:.3f}")
        writer.writerow([step, r["train"], r["val"], lr_at(step)]); log.flush()
        save()
    for micro in range(args.grad_accum):
        if ddp:
            model.require_backward_grad_sync = micro == args.grad_accum - 1
        with ctx:
            _, loss = model(x, y)
            loss = loss / args.grad_accum
        x, y = get_batch("train")  # prefetch next batch
        scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    step += 1
    if step % 50 == 0 and master:
        dt = time.time() - t0; t0 = time.time()
        tps = 50 * args.batch_size * args.block_size * args.grad_accum * world / dt
        print(f"  step {step} | loss {loss.item() * args.grad_accum:.3f} | {tps:,.0f} tok/s")
    if (time.time() - t_start) / 3600 > args.max_hours:
        if master: print("time limit reached, saving"); save()
        break

if master:
    save(); r = evaluate(); print(f"final: val loss {r['val']:.3f}")
if ddp:
    dist.destroy_process_group()
