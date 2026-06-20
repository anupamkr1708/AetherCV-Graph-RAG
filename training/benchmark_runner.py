import gc
import json
import yaml
import torch
import textwrap

from pathlib import Path
from tqdm import tqdm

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

BENCHMARK_PATH = (
    ROOT_DIR
    / "datasets"
    / "final"
    / "final_benchmark.jsonl"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "training"
    / "outputs"
    / "evaluations"
)

PREDICTIONS_PATH = (
    OUTPUT_DIR
    / "benchmark_predictions.json"
)

REPORT_PATH = (
    OUTPUT_DIR
    / "benchmark_report.json"
)

# ============================================================
# LOAD CONFIG
# ============================================================

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# ============================================================
# MODEL CONFIG
# ============================================================

BASE_MODEL = config["model"]["name"]

ADAPTER_PATH = (
    ROOT_DIR
    / "training"
    / "adapters"
    / "qwen2_5_7b_aethercv"
)

MAX_SEQ_LENGTH = 4096

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("Loading model...")
print("=" * 60)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,

    max_seq_length=MAX_SEQ_LENGTH,

    dtype=None,

    load_in_4bit=True,

    trust_remote_code=True,
)

# ============================================================
# LOAD ADAPTER
# ============================================================

print("=" * 60)
print("Loading LoRA adapter...")
print("=" * 60)

model.load_adapter(str(ADAPTER_PATH))

FastLanguageModel.for_inference(model)

model.eval()

# ============================================================
# BUILD CHAT FORMAT
# ============================================================

SYSTEM_PROMPT = """
You are AetherCV, a grounded computer vision research assistant.

Rules:
- Use only retrieved context
- Do not hallucinate
- If context is insufficient, say so
- Be concise and technical
"""

def build_messages(instruction, context):

    user_prompt = f"""
Question:
{instruction}

Retrieved Context:
{context}

Instructions:
Answer only using the retrieved context.
"""

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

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
        max_length=MAX_SEQ_LENGTH,
    )

    inputs = {
        k: v.to(model.device)
        for k, v in inputs.items()
    }

    with torch.no_grad():

        outputs = model.generate(
            **inputs,

            max_new_tokens=192,

            temperature=0.2,

            top_p=0.9,

            repetition_penalty=1.05,

            do_sample=True,

            use_cache=True,
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()

    return response

# ============================================================
# SIMPLE METRICS
# ============================================================

def evaluate_prediction(prediction, expected):

    pred_lower = prediction.lower()

    metrics = {
        "possible_hallucination": False,
        "contains_repetition": False,
        "response_length": len(prediction.split()),
        "grounded_overlap_score": 0.0,
    }

    # --------------------------------------------------------

    pred_words = set(pred_lower.split())

    expected_words = set(expected.lower().split())

    overlap = pred_words.intersection(expected_words)

    if len(expected_words) > 0:

        metrics["grounded_overlap_score"] = round(
            len(overlap) / len(expected_words),
            4,
        )

    # --------------------------------------------------------

    repeated_phrases = [
        "the system",
        "according to the retrieved",
    ]

    repetition_count = 0

    for phrase in repeated_phrases:
        repetition_count += pred_lower.count(phrase)

    if repetition_count > 5:
        metrics["contains_repetition"] = True

    # --------------------------------------------------------

    if len(prediction.split()) > 180:
        metrics["possible_hallucination"] = True

    return metrics

# ============================================================
# LOAD BENCHMARK DATA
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

print("=" * 60)
print(f"Loaded benchmark samples: {len(benchmark)}")
print("=" * 60)

# ============================================================
# RUN BENCHMARK
# ============================================================

predictions = []

summary = {
    "total_samples": 0,
    "possible_hallucinations": 0,
    "repetition_failures": 0,
    "average_grounded_overlap": 0.0,
}

overlap_scores = []

for idx, sample in enumerate(
    tqdm(benchmark),
    start=1,
):

    instruction = sample["instruction"]

    context = sample["context"]

    expected_response = sample["response"]

    task_type = sample.get(
        "task_type",
        "unknown",
    )

    messages = build_messages(
        instruction,
        context,
    )

    prediction = generate_response(messages)

    metrics = evaluate_prediction(
        prediction,
        expected_response,
    )

    overlap_scores.append(
        metrics["grounded_overlap_score"]
    )

    predictions.append({
        "sample_id": idx,
        "task_type": task_type,
        "instruction": instruction,
        "prediction": prediction,
        "expected_response": expected_response,
        "metrics": metrics,
    })

    summary["total_samples"] += 1

    if metrics["possible_hallucination"]:
        summary["possible_hallucinations"] += 1

    if metrics["contains_repetition"]:
        summary["repetition_failures"] += 1

    print("\n")
    print("=" * 60)
    print(f"SAMPLE {idx}")
    print("=" * 60)

    print("\nQUESTION:\n")
    print(textwrap.fill(instruction, width=100))

    print("\nMODEL OUTPUT:\n")
    print(textwrap.fill(prediction, width=100))

# ============================================================
# FINAL METRICS
# ============================================================

if overlap_scores:

    summary["average_grounded_overlap"] = round(
        sum(overlap_scores)
        / len(overlap_scores),
        4,
    )

summary["hallucination_rate"] = round(
    summary["possible_hallucinations"]
    / summary["total_samples"],
    4,
)

summary["repetition_failure_rate"] = round(
    summary["repetition_failures"]
    / summary["total_samples"],
    4,
)

# ============================================================
# SAVE OUTPUTS
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

with open(
    PREDICTIONS_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        predictions,
        f,
        indent=2,
        ensure_ascii=False,
    )

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False,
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

print("\n")
print("=" * 60)
print("BENCHMARK COMPLETE")
print("=" * 60)

print(json.dumps(summary, indent=2))

print("\nPredictions saved to:")
print(PREDICTIONS_PATH)

print("\nReport saved to:")
print(REPORT_PATH)

print("=" * 60)