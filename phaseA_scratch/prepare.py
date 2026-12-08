"""Phase A, step 1: build a code corpus, train a BPE tokenizer, write token .bin files.

Usage:
    python phaseA_scratch/prepare.py --src data/raw/py_repos --out data/scratch --vocab 16384 --ext .py
"""
import argparse, hashlib, os, random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"


def collect_files(src: Path, exts, min_bytes=200, max_bytes=200_000):
    seen, files = set(), []
    for p in src.rglob("*"):
        if p.suffix not in exts or not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # skip binary / non-UTF-8 files
        if not (min_bytes <= len(text) <= max_bytes):
            continue
        h = hashlib.md5(text.encode()).hexdigest()
        if h in seen:  # exact-duplicate removal
            continue
        seen.add(h)
        files.append(text)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with cloned repos")
    ap.add_argument("--ext", nargs="+", default=[".py"], help="file extensions to keep, e.g. .py or .c .h")
    ap.add_argument("--out", default="data/scratch")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--val_frac", type=float, default=0.01)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    files = collect_files(Path(args.src), set(args.ext))
    random.seed(0); random.shuffle(files)
    n_val = max(1, int(len(files) * args.val_frac))
    splits = {"val": files[:n_val], "train": files[n_val:]}  # split by FILE, never by line
    print(f"{len(files)} unique files | {sum(map(len, files))/1e6:.1f} MB of text")

    # 1) train a byte-level BPE tokenizer on the training split only
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=args.vocab, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(splits["train"], trainer=trainer)
    tok.save(str(out / "tokenizer.json"))
    eot_id = tok.token_to_id(EOT)

    # 2) encode each split into one long uint16 array, files separated by <|endoftext|>
    # 3) encode in chunks and append to disk, so hundreds of millions of tokens never sit in RAM at once
    for name, docs in splits.items():
        n_tok = 0
        with open(out / f"{name}.bin", "wb") as f:
            for i in range(0, len(docs), 2000):
                ids = []
                for enc in tok.encode_batch(docs[i:i + 2000]):
                    ids.extend(enc.ids); ids.append(eot_id)
                np.array(ids, dtype=np.uint16).tofile(f)
                n_tok += len(ids)
        print(f"{name}: {n_tok/1e6:.2f}M tokens")


if __name__ == "__main__":
    main()
