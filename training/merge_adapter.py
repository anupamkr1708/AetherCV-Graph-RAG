import yaml
from pathlib import Path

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

MERGED_DIR = (
    ROOT_DIR
    / "training"
    / "outputs"
    / "merged"
    / "qwen2_5_7b_aethercv_merged"
)

ADAPTER_PATH = (
    ROOT_DIR
    / "training"
    / "adapters"
    / "qwen2_5_7b_aethercv"
)

# ============================================================
# CONFIG
# ============================================================

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

BASE_MODEL = config["model"]["name"]

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("Loading base model + adapter...")
print("=" * 60)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=str(ADAPTER_PATH),
    max_seq_length=4096,
    load_in_4bit=False,
)

# ============================================================
# MERGE
# ============================================================

print("=" * 60)
print("Merging LoRA into base model...")
print("=" * 60)

MERGED_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

model.save_pretrained_merged(
    save_directory=str(MERGED_DIR),
    tokenizer=tokenizer,
    save_method="merged_16bit",
)

print("=" * 60)
print("Merge complete.")
print(f"Saved to: {MERGED_DIR}")
print("=" * 60)