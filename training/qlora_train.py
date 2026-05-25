# ============================================================
# IMPORTANT:
# UNSLOTH MUST BE IMPORTED FIRST
# ============================================================

from unsloth import FastLanguageModel

# ============================================================
# STANDARD IMPORTS
# ============================================================

import gc
import json
import random
import yaml
import torch
import numpy as np

from pathlib import Path

from datasets import Dataset

from transformers import TrainingArguments

from trl import SFTTrainer

# ============================================================
# GLOBAL REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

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

OUTPUT_DIR = (
    ROOT_DIR
    / "training"
    / "outputs"
    / "checkpoints"
)

FINAL_ADAPTER_DIR = (
    ROOT_DIR
    / "training"
    / "adapters"
    / "qwen2_5_7b_aethercv"
)

# ============================================================
# LOAD CONFIG
# ============================================================

print("=" * 60)
print("Loading config...")
print("=" * 60)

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
    dtype=None,
    load_in_4bit=True,
)

# ============================================================
# TOKENIZER FIXES
# ============================================================

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "left"

# ============================================================
# APPLY LORA
# ============================================================

print("=" * 60)
print("Applying LoRA adapters...")
print("=" * 60)

model = FastLanguageModel.get_peft_model(
    model,

    r=16,

    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],

    lora_alpha=32,

    lora_dropout=0,

    bias="none",

    use_gradient_checkpointing="unsloth",

    random_state=SEED,
)

# ============================================================
# TRAINING MODE
# ============================================================

FastLanguageModel.for_training(model)

model.train()

# ============================================================
# DATASET LOADER
# ============================================================

def load_jsonl_dataset(path):

    data = []

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with open(path, "r", encoding="utf-8") as f:

        for idx, line in enumerate(f):

            line = line.strip()

            if not line:
                continue

            try:

                record = json.loads(line)

                if "messages" not in record:
                    continue

                messages = record["messages"]

                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )

                if len(text.strip()) < 10:
                    continue

                data.append({
                    "text": text
                })

            except Exception as e:

                print(f"[WARNING] Skipping malformed row {idx}: {e}")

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

if len(train_data) == 0:
    raise ValueError("Training dataset is empty.")

if len(val_data) == 0:
    raise ValueError("Validation dataset is empty.")

# ============================================================
# HF DATASETS
# ============================================================

train_dataset = Dataset.from_list(train_data)

val_dataset = Dataset.from_list(val_data)

print("=" * 60)
print("Dataset Summary")
print("=" * 60)

print(f"Train samples      : {len(train_dataset)}")
print(f"Validation samples : {len(val_dataset)}")

print("=" * 60)

# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        padding=False,
    )

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True,
)

val_dataset = val_dataset.map(
    tokenize_function,
    batched=True,
)

# ============================================================
# CUDA INFO
# ============================================================

print("=" * 60)
print("CUDA INFO")
print("=" * 60)

print(f"CUDA Available : {torch.cuda.is_available()}")

if torch.cuda.is_available():

    print(f"GPU Name       : {torch.cuda.get_device_name(0)}")

    total_mem = (
        torch.cuda.get_device_properties(0).total_memory
        / (1024 ** 3)
    )

    print(f"GPU Memory     : {total_mem:.2f} GB")

print("=" * 60)

# ============================================================
# TRAINING ARGUMENTS
# ============================================================

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),

    num_train_epochs=3,

    per_device_train_batch_size=1,

    gradient_accumulation_steps=8,

    learning_rate=2e-4,

    warmup_steps=5,

    logging_steps=1,

    eval_strategy="steps",

    eval_steps=100,

    save_steps=100,

    save_total_limit=2,

    optim="paged_adamw_8bit",

    lr_scheduler_type="cosine",

    weight_decay=0.01,

    max_grad_norm=1.0,

    bf16=torch.cuda.is_bf16_supported(),

    fp16=not torch.cuda.is_bf16_supported(),

    report_to="none",

    seed=SEED,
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

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    args=training_args,
)

# ============================================================
# RESUME CHECKPOINT
# ============================================================

resume_checkpoint = None

checkpoints = sorted(
    OUTPUT_DIR.glob("checkpoint-*"),
    key=lambda x: int(x.name.split("-")[-1])
) if OUTPUT_DIR.exists() else []

if checkpoints:
    resume_checkpoint = str(checkpoints[-1])

    print("=" * 60)
    print(f"Resuming from checkpoint: {resume_checkpoint}")
    print("=" * 60)

# ============================================================
# TRAIN
# ============================================================

print("=" * 60)
print("Starting FULL training...")
print("=" * 60)

trainer.train(
    resume_from_checkpoint=resume_checkpoint
)

# ============================================================
# SAVE FINAL ADAPTER
# ============================================================

FINAL_ADAPTER_DIR.mkdir(
    parents=True,
    exist_ok=True,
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

# ============================================================
# CLEANUP
# ============================================================

gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ============================================================
# COMPLETE
# ============================================================

print("=" * 60)
print("Training complete.")
print(f"Adapter saved to: {FINAL_ADAPTER_DIR}")
print("=" * 60)