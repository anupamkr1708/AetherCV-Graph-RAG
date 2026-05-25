import json
import yaml
import torch
from pathlib import Path
from tqdm import tqdm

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

BENCHMARK_PATH = (
    ROOT_DIR
    / "datasets"
    / "final"
    / "final_benchmark.jsonl"
)

OUTPUT_PATH = (
    ROOT_DIR
    / "training"
    / "outputs"
    / "evaluations"
    / "benchmark_predictions.json"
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
# GENERATION
# ============================================================

def generate_response(messages):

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

    return decoded

# ============================================================
# LOAD BENCHMARK
# ============================================================

benchmark = []

with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:

    for line in f:

        line = line.strip()

        if not line:
            continue

        benchmark.append(
            json.loads(line)
        )

print(f"Loaded benchmark samples: {len(benchmark)}")

# ============================================================
# RUN EVALUATION
# ============================================================

predictions = []

for sample in tqdm(benchmark):

    messages = sample["messages"]

    prediction = generate_response(messages)

    predictions.append({
        "messages": messages,
        "prediction": prediction,
    })

# ============================================================
# SAVE RESULTS
# ============================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

    json.dump(
        predictions,
        f,
        indent=2,
        ensure_ascii=False,
    )

print("=" * 60)
print("Benchmark evaluation complete.")
print(f"Saved to: {OUTPUT_PATH}")
print("=" * 60)