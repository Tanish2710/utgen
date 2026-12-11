# utgen: an offline unit-test generator

A small LLM that reads a Python function plus a short spec, writes a pytest file, runs it, and grades it
with mutation testing (it injects small bugs and checks which ones the tests catch). Runs offline on a laptop.

## Project log
| Date | Milestone | Result | Problem solved / lesson |
|---|---|---|---|
| Dec 7, 2026 | Scoped the project | Pivoted from a C compiler-error tutor to a unit-test generator | Chose a task with an automatic, objective score (mutation testing) |
| Dec 8, 2026 | Test harness, mutation engine, Fedora + Intel GPU setup | Sandboxed pytest runner with coverage and mutant kills | Infinite-loop mutants stalled runs → adaptive per-mutant timeouts |
| Dec 8, 2026 | Phase A: 16.9M GPT on laptop iGPU | val loss 2.585 at ~16k tok/s | Tokenizing 1 GB of code ran out of RAM → chunked encoding |
| Dec 9, 2026 | Phase A: 46M GPT on 2×T4 (DDP) | val loss 1.661, 24% valid Python | Sampling was killed for memory → score only the last position, smaller batches |
| Dec 9, 2026 | Phase B: verified dataset | 35,419 problems, 0 split leakage | Clean vs mutated code had different formatting (a shortcut the model could learn) → normalized both |
| Dec 10, 2026 | Spent time on Deep Learning | Learnt what Deep Learning was | Enhanced my understanding of a LLM |
| Dec 11, 2026 | Was Busy on Making a Gaming Arcade Management system as a python project (Part of Coursework) | NA | NA |

## Layout
- `phaseA_scratch/`  GPT from scratch: prepare.py (--ext .py), model.py, train.py, sample.py
- `src/utgen/`       runner (fast test harness), sandbox, mutate (mutation engine), prompt, load_data,
                     build_dataset, evaluate, reward (RL reward), make_hard_set
- `train/`           finetune_sft.py (Unsloth LoRA on a Kaggle T4), grpo.py (RL with mutation-score reward)
- `app/`             utgen_cli.py (terminal tool), web_demo.py (Gradio)
- `data/raw/`        small samples: 400 KodCode-V1 rows (CC BY-NC 4.0) and all 164 HumanEvalPack Python rows (MIT)

## Smoke test (CPU only, a few minutes)
```bash
pip install pytest numpy tokenizers   # + torch for phaseA
cd src
python -m utgen.load_data kodcode --from_jsonl ../data/raw/kodcode_sample.jsonl --out ../data/raw/kodcode_problems.jsonl
python -m utgen.load_data humanevalfix --from_jsonl ../data/raw/humanevalpack_python.jsonl --out ../data/raw/humanevalfix_problems.jsonl
python -m utgen.build_dataset --problems ../data/raw/kodcode_problems.jsonl --out ../data --min_gold_ms 0.5 --rich_train
python -m utgen.build_dataset --problems ../data/raw/humanevalfix_problems.jsonl --out ../data --eval_only humanevalfix --min_killable 0 --min_cov 0.5
python -m utgen.evaluate --data ../data/final/humanevalfix.jsonl --mock gold     # expect 100% everywhere
python -m utgen.evaluate --data ../data/final/humanevalfix.jsonl --mock trivial  # expect 0% mutation score
```

Tested during development: phaseA_scratch/*, all of src/utgen/* (with mock models and real dataset samples),
app/utgen_cli.py against a mock server, and the GRPO reward. train/*.py need a GPU and were only syntax-checked:
do the 200-example dry run first. Model-written tests are untrusted code: for bulk runs use the Podman sandbox (see Containerfile and guide step B.4).

## Results so far

### Phase A: GPT trained from scratch on Python code

![Loss curves](report/phaseA/loss_curves.png)

x-axis is optimizer steps; the Kaggle run uses about 8× more tokens per step.

| Model | Parameters | Training tokens | Hardware | Speed (tok/s) | Final val loss | Valid Python (parse rate) |
|---|---|---|---|---|---|---|
| Laptop debug model | 16.9M | ~25M | Intel Core Ultra 7 iGPU (XPU, bf16) | ~16,400 | 2.585 | n/a (tokenizer was later replaced) |
| Kaggle model | ~46M | ~330M | 2 x NVIDIA T4 (fp16, DDP) | 78,072 | 1.661 | 24.0% |

Samples: [laptop model](report/phaseA/sample_tiny17m.txt), [Kaggle model](report/phaseA/sample_gpt46m.txt).
Training logs: [laptop](report/phaseA/log_tiny17m.csv), [Kaggle](report/phaseA/log_gpt46m.csv).

### Phase B: verified dataset

| | Count |
|---|---|
| KodCode problems processed | 40,000 |
| Kept after verification | 35,419 (88.5%) |
| Rejected: too few killable mutants / gold tests fail / weak tests / low coverage | 3,709 / 595 / 224 / 53 |
| Train / val / test examples | 31,878 / 1,771 / 1,770 |
| Share of examples showing buggy code | 40.4% |
| HumanEvalFix real-bug test set | 163 of 164 problems |

Sanity check on HumanEvalFix: gold tests score 100% mutation score and 100% bug detection; a trivial "function exists" test scores 0%.

- Leakage check: 0 problems shared between the train/val/test splits.
- Length (Qwen tokenizer): median 764 tokens, 99th percentile 1483; 0.0% of training examples are over 4,096 tokens and are dropped during training.

## License
Code: MIT. Data samples keep their own licences (KodCode: CC BY-NC 4.0, HumanEvalPack: MIT).
