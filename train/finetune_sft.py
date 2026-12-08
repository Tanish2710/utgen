"""Phase D: LoRA supervised fine-tuning of the test generator on Kaggle (one T4) with Unsloth.
Run as notebook cells or `python train/finetune_sft.py --hf_user <you> --run sft-2b-r16`.

Kaggle setup cell (Internet ON, GPU T4 x2, HF token stored in Kaggle Secrets as HF_TOKEN):
    !pip install -q unsloth
    from kaggle_secrets import UserSecretsClient; import os
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="unsloth/Qwen3.5-2B")       # fallback: unsloth/Qwen2.5-Coder-1.5B-Instruct
ap.add_argument("--data", default="/kaggle/input/utgen-data")  # your uploaded Kaggle Dataset
ap.add_argument("--run", default="sft-2b-r16")
ap.add_argument("--hf_user", required=True)
ap.add_argument("--rank", type=int, default=16); ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--max_len", type=int, default=4096)
ap.add_argument("--limit", type=int, default=None, help="train on first N examples (ablations, dry runs)")
ap.add_argument("--resume", action="store_true")
a = ap.parse_args()

from unsloth import FastLanguageModel                     # import unsloth BEFORE transformers/trl
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=a.base, max_seq_length=a.max_len,
    load_in_4bit=False,          # Unsloth advises against 4-bit (QLoRA) training for Qwen3.5
    dtype=None,                  # auto: fp16 on T4 (no bf16 hardware), bf16 on newer GPUs
)
model = FastLanguageModel.get_peft_model(
    model, r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=3407, max_seq_length=a.max_len,
)


def to_text(batch):
    return {"text": [tokenizer.apply_chat_template(m, tokenize=False) for m in batch["messages"]]}


ds = load_dataset("json", data_files={"train": f"{a.data}/train.jsonl", "val": f"{a.data}/val.jsonl"})
if a.limit:
    ds["train"] = ds["train"].shuffle(seed=0).select(range(min(a.limit, len(ds["train"]))))
ds = ds.map(to_text, batched=True, remove_columns=ds["train"].column_names)   # keeps only "text"
# drop examples that would be truncated: a cut-off test file teaches the model to stop mid-file
ds = ds.filter(lambda x: len(tokenizer(x["text"]).input_ids) <= a.max_len)
print(ds)

out_dir = f"/kaggle/working/{a.run}"
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer, train_dataset=ds["train"], eval_dataset=ds["val"].select(range(min(300, len(ds["val"])))),
    args=SFTConfig(
        dataset_text_field="text", max_seq_length=a.max_len, packing=False,
        per_device_train_batch_size=2, gradient_accumulation_steps=8,   # 16 sequences per optimizer step
        num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        weight_decay=0.01, optim="adamw_8bit", seed=3407,
        logging_steps=10, eval_strategy="steps", eval_steps=200,
        save_strategy="steps", save_steps=200, save_total_limit=2, output_dir=out_dir,
        push_to_hub=True, hub_model_id=f"{a.hf_user}/utgen-{a.run}", hub_strategy="checkpoint",
        hub_private_repo=True, report_to="none", dataset_num_proc=2,
    ),
)
# Loss only on the assistant's answer, not on the prompt (Qwen chat-template markers).
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                  response_part="<|im_start|>assistant\n")

# ALWAYS eyeball one example: the masked part (-100) must be exactly the prompt.
ex = trainer.train_dataset[0]
print(tokenizer.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100])[:400])

trainer.train(resume_from_checkpoint=a.resume or None)

# Save: small LoRA adapter (for experiments) + GGUF for the laptop (for the app)
model.save_pretrained(f"{out_dir}/lora"); tokenizer.save_pretrained(f"{out_dir}/lora")
model.push_to_hub(f"{a.hf_user}/utgen-{a.run}-lora", private=True)
tokenizer.push_to_hub(f"{a.hf_user}/utgen-{a.run}-lora", private=True)
model.push_to_hub_merged(f"{a.hf_user}/utgen-{a.run}-merged", tokenizer, save_method="merged_16bit",
                         private=True)   # full 16-bit weights: the starting point for GRPO in Phase E
for q in ("q4_k_m", "q8_0"):
    model.push_to_hub_gguf(f"{a.hf_user}/utgen-{a.run}-gguf", tokenizer, quantization_method=q, private=True)
print("done")
