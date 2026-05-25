import yaml
import torch
from pathlib import Path

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

from peft import PeftModel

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

BASE_MODEL = config["model"]["name"]

ADAPTER_PATH = (
    ROOT_DIR
    / "training"
    / "adapters"
    / "qwen2_5_7b_aethercv"
)

MERGED_OUTPUT_DIR = (
    ROOT_DIR
    / "training"
    / "outputs"
    / "merged"
    / "qwen2_5_7b_aethercv_merged"
)

# ============================================================
# LOAD TOKENIZER
# ============================================================

print("=" * 60)
print("Loading tokenizer...")
print("=" * 60)

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    trust_remote_code=True,
)

# ============================================================
# LOAD BASE MODEL
# ============================================================

print("=" * 60)
print("Loading base model...")
print("=" * 60)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)

# ============================================================
# LOAD ADAPTER
# ============================================================

print("=" * 60)
print("Loading LoRA adapter...")
print("=" * 60)

model = PeftModel.from_pretrained(
    model,
    ADAPTER_PATH,
)

# ============================================================
# MERGE
# ============================================================

print("=" * 60)
print("Merging adapter into base model...")
print("=" * 60)

merged_model = model.merge_and_unload()

# ============================================================
# SAVE
# ============================================================

MERGED_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

print("=" * 60)
print("Saving merged model...")
print("=" * 60)

merged_model.save_pretrained(
    MERGED_OUTPUT_DIR,
    safe_serialization=True,
)

tokenizer.save_pretrained(
    MERGED_OUTPUT_DIR
)

print("=" * 60)
print("Merge complete.")
print(f"Saved to: {MERGED_OUTPUT_DIR}")
print("=" * 60)