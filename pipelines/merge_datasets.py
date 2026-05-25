from __future__ import annotations

import json
import random
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

# ============================================================
# CONFIG
# ============================================================

SEED = 42
random.seed(SEED)

# Offline deterministic dataset builder output
OFFLINE_DIR = Path("datasets/generated/arxiv_sft_v3")

# AIS reasoning dataset output
AIS_FILE = Path("datasets/generated/ais_reasoning_v1.jsonl")

# Final merged dataset
FINAL_DIR = Path("datasets/final")

FINAL_TRAIN = FINAL_DIR / "final_train.jsonl"
FINAL_VAL = FINAL_DIR / "final_val.jsonl"
FINAL_TEST = FINAL_DIR / "final_test.jsonl"
FINAL_BENCHMARK = FINAL_DIR / "final_benchmark.jsonl"

MERGE_REPORT = FINAL_DIR / "merge_report.json"

# ============================================================
# SAFETY THRESHOLDS
# ============================================================

MAX_AIS_RATIO = 0.22

MIN_RESPONSE_CHARS = 100
MAX_RESPONSE_CHARS = 2000

DEDUP_THRESHOLD = 0.92

# ============================================================
# HELPERS
# ============================================================

def read_jsonl(path: Path):
    rows = []

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except Exception:
                continue

    return rows


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stable_hash(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8", errors="ignore")
    ).hexdigest()


def normalize_text(text: str) -> str:
    return " ".join(
        text.lower().strip().split()
    )


def token_set(text: str):
    return set(
        normalize_text(text).split()
    )


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0

    inter = len(a & b)
    union = len(a | b)

    return inter / union if union else 0.0


# ============================================================
# VALIDATION
# ============================================================

def valid_sample(sample) -> bool:

    instruction = sample.get("instruction", "").strip()
    context = sample.get("context", "").strip()
    response = sample.get("response", "").strip()

    if not instruction:
        return False

    if not context:
        return False

    if not response:
        return False

    if len(response) < MIN_RESPONSE_CHARS:
        return False

    if len(response) > MAX_RESPONSE_CHARS:
        return False

    return True


# ============================================================
# SCHEMA NORMALIZATION
# ============================================================

def normalize_offline(row):

    meta = row.get("metadata", {})

    return {
        "instruction": row["instruction"].strip(),
        "context": row["context"].strip(),
        "response": row["response"].strip(),

        "task_type": meta.get("task_type", "unknown"),

        "source_type": "offline",

        "metadata": {
            **meta,
            "source_type": "offline",
        }
    }


def normalize_ais(row):

    meta = row.get("metadata", {})

    return {
        "instruction": row["instruction"].strip(),
        "context": row["context"].strip(),
        "response": row["response"].strip(),

        "task_type": row.get(
            "task_type",
            meta.get("task_type", "ais_reasoning")
        ),

        "source_type": "ais",

        "metadata": {
            **meta,
            "source_type": "ais",
            "reasoning_sample": True,
        }
    }


# ============================================================
# DEDUP
# ============================================================

def fingerprint(sample):

    key = (
        normalize_text(sample["instruction"])[:400]
        + "||"
        + normalize_text(sample["response"])[:1200]
    )

    return stable_hash(key)


def deduplicate(samples):

    exact_seen = set()

    unique = []

    for sample in samples:

        fp = fingerprint(sample)

        if fp in exact_seen:
            continue

        exact_seen.add(fp)

        unique.append(sample)

    # --------------------------------------------------------
    # NEAR DUP
    # --------------------------------------------------------

    final_rows = []

    response_tokens = []

    for sample in unique:

        tokens = token_set(
            sample["response"][:1600]
        )

        duplicate = False

        for prev_tokens in response_tokens[-200:]:

            sim = jaccard(tokens, prev_tokens)

            if sim >= DEDUP_THRESHOLD:
                duplicate = True
                break

        if duplicate:
            continue

        final_rows.append(sample)
        response_tokens.append(tokens)

    return final_rows


# ============================================================
# AIS BALANCING
# ============================================================

def balance_ais(
    offline_rows,
    ais_rows,
):

    max_ais_allowed = int(
        len(offline_rows) * MAX_AIS_RATIO
    )

    if len(ais_rows) > max_ais_allowed:

        random.shuffle(ais_rows)

        ais_rows = ais_rows[:max_ais_allowed]

    return ais_rows


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(" AETHERCV FINAL DATASET MERGE")
    print("=" * 70)

    # ========================================================
    # LOAD OFFLINE
    # ========================================================

    train_rows = read_jsonl(
        OFFLINE_DIR / "train.jsonl"
    )

    val_rows = read_jsonl(
        OFFLINE_DIR / "val.jsonl"
    )

    test_rows = read_jsonl(
        OFFLINE_DIR / "test.jsonl"
    )

    benchmark_rows = read_jsonl(
        OFFLINE_DIR / "benchmark.jsonl"
    )

    ais_rows = read_jsonl(AIS_FILE)

    print(f"[LOAD] offline_train = {len(train_rows)}")
    print(f"[LOAD] offline_val   = {len(val_rows)}")
    print(f"[LOAD] offline_test  = {len(test_rows)}")
    print(f"[LOAD] benchmark     = {len(benchmark_rows)}")
    print(f"[LOAD] ais_rows      = {len(ais_rows)}")

    # ========================================================
    # NORMALIZE
    # ========================================================

    train_rows = [
        normalize_offline(x)
        for x in train_rows
    ]

    val_rows = [
        normalize_offline(x)
        for x in val_rows
    ]

    test_rows = [
        normalize_offline(x)
        for x in test_rows
    ]

    benchmark_rows = [
        normalize_offline(x)
        for x in benchmark_rows
    ]

    ais_rows = [
        normalize_ais(x)
        for x in ais_rows
    ]

    # ========================================================
    # VALIDATE
    # ========================================================

    train_rows = [
        x for x in train_rows
        if valid_sample(x)
    ]

    val_rows = [
        x for x in val_rows
        if valid_sample(x)
    ]

    test_rows = [
        x for x in test_rows
        if valid_sample(x)
    ]

    benchmark_rows = [
        x for x in benchmark_rows
        if valid_sample(x)
    ]

    ais_rows = [
        x for x in ais_rows
        if valid_sample(x)
    ]

    print(f"[VALID] ais_valid = {len(ais_rows)}")

    # ========================================================
    # DEDUP
    # ========================================================

    train_rows = deduplicate(train_rows)

    ais_rows = deduplicate(ais_rows)

    print(f"[DEDUP] train = {len(train_rows)}")
    print(f"[DEDUP] ais   = {len(ais_rows)}")

    # ========================================================
    # BALANCE AIS
    # ========================================================

    ais_rows = balance_ais(
        train_rows,
        ais_rows,
    )

    print(f"[BALANCE] final_ais = {len(ais_rows)}")

    # ========================================================
    # FINAL TRAIN
    # ========================================================

    final_train = train_rows + ais_rows

    random.shuffle(final_train)

    # ========================================================
    # SAVE
    # ========================================================

    write_jsonl(FINAL_TRAIN, final_train)

    write_jsonl(FINAL_VAL, val_rows)

    write_jsonl(FINAL_TEST, test_rows)

    write_jsonl(FINAL_BENCHMARK, benchmark_rows)

    # ========================================================
    # REPORT
    # ========================================================

    source_dist = Counter(
        x["source_type"]
        for x in final_train
    )

    task_dist = Counter(
        x["task_type"]
        for x in final_train
    )

    difficulty_dist = Counter(
        x.get("metadata", {}).get(
            "difficulty",
            "unknown"
        )
        for x in final_train
    )

    report = {
        "train_size": len(final_train),
        "val_size": len(val_rows),
        "test_size": len(test_rows),
        "benchmark_size": len(benchmark_rows),

        "source_distribution": dict(source_dist),

        "task_distribution": dict(task_dist),

        "difficulty_distribution": dict(difficulty_dist),

        "ais_ratio": round(
            source_dist["ais"]
            / max(1, len(final_train)),
            4,
        ),
    }

    with open(
        MERGE_REPORT,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=2)

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 70)
    print(" FINAL DATASET REPORT")
    print("=" * 70)

    print(f"Train:      {len(final_train)}")
    print(f"Validation: {len(val_rows)}")
    print(f"Test:       {len(test_rows)}")
    print(f"Benchmark:  {len(benchmark_rows)}")

    print("\nSource distribution:")
    for k, v in source_dist.items():
        print(f"  {k:<12} {v}")

    print("\nTask distribution:")
    for k, v in task_dist.items():
        print(f"  {k:<28} {v}")

    print("\nDifficulty distribution:")
    for k, v in difficulty_dist.items():
        print(f"  {k:<12} {v}")

    print(f"\nAIS ratio: {report['ais_ratio']:.2%}")

    print("\nSaved:")
    print(f"  {FINAL_TRAIN}")
    print(f"  {FINAL_VAL}")
    print(f"  {FINAL_TEST}")
    print(f"  {FINAL_BENCHMARK}")

    print("\nDONE.")


if __name__ == "__main__":
    main()