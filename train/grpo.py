"""Phase E: reinforcement learning (GRPO) with mutation testing as the reward.

For each prompt the model writes several test suites; each suite is RUN against the correct code and
its mutants (src/utgen/reward.py), and the model is pushed toward the suites that scored above the
group average. Starts from the merged SFT model that finetune_sft.py pushed to the Hub.

python train/grpo.py --sft <you>/utgen-sft-2b-r16-merged --prompts /kaggle/working/hard.jsonl --hf_user <you>
"""
import argparse, sys

sys.path.insert(0, "/kaggle/working/utgen/src")   # where you cloned your repo on Kaggle
ap = argparse.ArgumentParser()
ap.add_argument("--sft", required=True, help="merged 16-bit SFT model repo"); ap.add_argument("--prompts", required=True)
ap.add_argument("--hf_user", required=True); ap.add_argument("--steps", type=int, default=300)
a = ap.parse_args()

from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

from utgen.reward import reward

model, tokenizer = FastLanguageModel.from_pretrained(model_name=a.sft, max_seq_length=4096,
                                                     load_in_4bit=False, fast_inference=False)
model = FastLanguageModel.get_peft_model(      # a fresh LoRA on top of the merged SFT model
    model, r=16, lora_alpha=16, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=3407)

# hard.jsonl rows: {"prompt": [system, user], "solution", "killable": [src, ...], "shown_code", "is_buggy"}
ds = load_dataset("json", data_files=a.prompts)["train"]


def reward_fn(prompts, completions, solution, killable, shown_code, is_buggy, **kw):
    out = []
    for comp, sol, kill, shown, bug in zip(completions, solution, killable, shown_code, is_buggy):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        out.append(reward(text, sol, kill, shown, bug))
    return out


trainer = GRPOTrainer(
    model=model, processing_class=tokenizer, reward_funcs=[reward_fn], train_dataset=ds,
    args=GRPOConfig(
        output_dir="/kaggle/working/grpo", max_steps=a.steps, learning_rate=5e-6,
        per_device_train_batch_size=4, gradient_accumulation_steps=2,
        num_generations=4, max_prompt_length=2048, max_completion_length=1536, temperature=0.9,
        beta=0.0, logging_steps=5, save_steps=50, save_total_limit=2,
        push_to_hub=True, hub_model_id=f"{a.hf_user}/utgen-grpo", hub_strategy="checkpoint",
        hub_private_repo=True, report_to="none",
    ),
)
trainer.train()
model.push_to_hub_gguf(f"{a.hf_user}/utgen-grpo-gguf", tokenizer, quantization_method="q4_k_m", private=True)
