import json
from pathlib import Path
from typing import Dict, Any
from tqdm import tqdm

# ============================================================
# PATH CONFIG
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT_DIR / "datasets" / "final"

OUTPUT_DIR = ROOT_DIR / "training" / "formatted"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT_PATH = (
    ROOT_DIR
    / "training"
    / "prompts"
    / "system_prompt.txt"
)

# ============================================================
# FILES
# ============================================================

DATASET_FILES = {
    "train": "final_train.jsonl",
    "val": "final_val.jsonl",
    "test": "final_test.jsonl",
}

OUTPUT_FILES = {
    "train": "train_chat.jsonl",
    "val": "val_chat.jsonl",
    "test": "test_chat.jsonl",
}

# ============================================================
# LOAD SYSTEM PROMPT
# ============================================================

with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read().strip()

# ============================================================
# HELPERS
# ============================================================

def clean_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\r", " ")
    text = text.replace("\t", " ")
    text = text.strip()

    while "  " in text:
        text = text.replace("  ", " ")

    return text


def build_user_prompt(
    instruction: str,
    context: str,
) -> str:

    instruction = clean_text(instruction)
    context = context.replace("[INTRODUCTION]", "\n[INTRODUCTION]\n")
    context = context.replace("[METHOD]", "\n[METHOD]\n")
    context = context.replace("[RESULTS]", "\n[RESULTS]\n")
    context = clean_text(context)

    return f"""Question:
{instruction}

Retrieved Context:
{context}

Instructions:
Answer ONLY using the retrieved context.
If evidence is insufficient, explicitly acknowledge uncertainty.
"""


def convert_record(
    record: Dict[str, Any]
) -> Dict[str, Any]:

    instruction = record.get("instruction", "")
    context = record.get("context", "")
    response = record.get("response", "")

    user_prompt = build_user_prompt(
        instruction=instruction,
        context=context,
    )

    chat_record = {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
            {
                "role": "assistant",
                "content": clean_text(response),
            },
        ]
    }

    return chat_record


# ============================================================
# PROCESS DATASET
# ============================================================

def process_split(split_name: str):

    input_file = DATASET_DIR / DATASET_FILES[split_name]
    output_file = OUTPUT_DIR / OUTPUT_FILES[split_name]

    print(f"\nProcessing: {split_name}")
    print(f"Input : {input_file}")
    print(f"Output: {output_file}")

    total = 0

    with open(input_file, "r", encoding="utf-8") as fin, \
         open(output_file, "w", encoding="utf-8") as fout:

        for line in tqdm(fin):

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

                chat_record = convert_record(record)

                fout.write(
                    json.dumps(
                        chat_record,
                        ensure_ascii=False
                    ) + "\n"
                )

                total += 1

            except Exception as e:
                print(f"Skipping malformed row: {e}")

    print(f"Finished {split_name}: {total} samples")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("AetherCV Dataset Formatter")
    print("=" * 60)

    for split in DATASET_FILES.keys():
        process_split(split)

    print("\nDone.")
    print(f"Formatted files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()