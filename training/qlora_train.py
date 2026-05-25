import json
import yaml
import torch
from pathlib import Path

from datasets import load_dataset

from transformers import TrainingArguments

from trl import SFTTrainer

from unsloth import FastLanguageModel

# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = (
    ROOT_DIR
    / "training"
    / "configs"
    / "qwen2_5_7b.yaml"
)

# ============================================================
# LOAD CONFIG
# ============================================================

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("Loading model...")
print("=" * 60)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=config["model"]["name"],
    max_seq_length=config["model"]["max_seq_length"],
    dtype=config["model"]["dtype"],
    load_in_4bit=config["model"]["load_in_4bit"],
)

# ============================================================
# APPLY LORA
# ============================================================

print("=" * 60)
print("Applying LoRA adapters...")
print("=" * 60)

model = FastLanguageModel.get_peft_model(
    model,
    r=config["lora"]["r"],
    target_modules=config["lora"]["target_modules"],
    lora_alpha=config["lora"]["alpha"],
    lora_dropout=config["lora"]["dropout"],
    bias=config["lora"]["bias"],
    use_gradient_checkpointing="unsloth",
    random_state=config["training"]["seed"],
)

# ============================================================
# DATASET LOADER
# ============================================================

def load_jsonl_dataset(path):

    data = []

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            record = json.loads(line)

            messages = record["messages"]

            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            data.append({
                "text": text
            })

    return data

# ============================================================
# LOAD DATASETS
# ============================================================

print("=" * 60)
print("Loading datasets...")
print("=" * 60)

train_data = load_jsonl_dataset(
    config["dataset"]["train_path"]
)

val_data = load_jsonl_dataset(
    config["dataset"]["val_path"]
)

dataset = {
    "train": train_data,
    "validation": val_data,
}

dataset = load_dataset(
    "json",
    data_files=dataset,
)

print(dataset)

# ============================================================
# TRAINING ARGUMENTS
# ============================================================

training_args = TrainingArguments(
    output_dir=config["training"]["output_dir"],

    num_train_epochs=config["training"]["num_train_epochs"],

    per_device_train_batch_size=config["training"]["per_device_train_batch_size"],

    per_device_eval_batch_size=config["training"]["per_device_eval_batch_size"],

    gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],

    learning_rate=config["training"]["learning_rate"],

    warmup_ratio=config["training"]["warmup_ratio"],

    logging_steps=config["training"]["logging_steps"],

    eval_steps=config["training"]["eval_steps"],

    save_steps=config["training"]["save_steps"],

    evaluation_strategy=config["training"]["evaluation_strategy"],

    save_strategy=config["training"]["save_strategy"],

    save_total_limit=config["training"]["save_total_limit"],

    load_best_model_at_end=config["training"]["load_best_model_at_end"],

    optim=config["training"]["optim"],

    lr_scheduler_type=config["training"]["lr_scheduler_type"],

    weight_decay=config["training"]["weight_decay"],

    max_grad_norm=config["training"]["max_grad_norm"],

    bf16=config["training"]["bf16"],

    fp16=config["training"]["fp16"],

    report_to=config["training"]["report_to"],

    seed=config["training"]["seed"],
)

# ============================================================
# TRAINER
# ============================================================

print("=" * 60)
print("Initializing trainer...")
print("=" * 60)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,

    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],

    dataset_text_field="text",

    max_seq_length=config["model"]["max_seq_length"],

    packing=False,

    args=training_args,
)

# ============================================================
# TRAIN
# ============================================================

print("=" * 60)
print("Starting training...")
print("=" * 60)

trainer.train()

# ============================================================
# SAVE ADAPTER
# ============================================================

FINAL_ADAPTER_DIR = (
    ROOT_DIR
    / "training"
    / "adapters"
    / "qwen2_5_7b_aethercv"
)

print("=" * 60)
print("Saving adapter...")
print("=" * 60)

trainer.model.save_pretrained(
    FINAL_ADAPTER_DIR
)

tokenizer.save_pretrained(
    FINAL_ADAPTER_DIR
)

print("=" * 60)
print("Training complete.")
print(f"Adapter saved to: {FINAL_ADAPTER_DIR}")
print("=" * 60)