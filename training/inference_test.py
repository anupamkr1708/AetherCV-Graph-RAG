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

# ============================================================
# MODEL PATHS
# ============================================================

BASE_MODEL = config["model"]["name"]

ADAPTER_PATH = (
    ROOT_DIR
    / "training"
    / "adapters"
    / "qwen2_5_7b_aethercv"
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

model.eval()

# ============================================================
# SAMPLE TEST QUERY
# ============================================================

SYSTEM_PROMPT = """
You are AetherCV, a grounded computer vision research assistant.
Use only the retrieved context to answer.
"""

USER_PROMPT = """
Question:
Compare deformable convolution with standard convolution in vision transformers.

Retrieved Context:
Deformable convolution dynamically adapts sampling positions,
allowing better spatial modeling compared to fixed-grid convolution.
Several recent papers integrate deformable attention into ViTs
to improve geometric flexibility and dense prediction performance.

Instructions:
Answer using only the retrieved context.
"""

messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT,
    },
    {
        "role": "user",
        "content": USER_PROMPT,
    },
]

# ============================================================
# GENERATE
# ============================================================

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(
    prompt,
    return_tensors="pt",
    truncation=True,
    max_length=4096,
).to(model.device)

print("=" * 60)
print("Generating response...")
print("=" * 60)

with torch.no_grad():

    outputs = model.generate(
        **inputs,

        max_new_tokens=256,

        temperature=0.2,
        top_p=0.9,

        repetition_penalty=1.05,

        do_sample=True,
    )

decoded = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True,
)

print("\n")
print("=" * 60)
print("MODEL OUTPUT")
print("=" * 60)

print(decoded)

print("\n")
print("=" * 60)
print("Inference complete.")
print("=" * 60)