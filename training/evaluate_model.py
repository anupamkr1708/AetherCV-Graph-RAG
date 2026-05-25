import json
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

PREDICTIONS_PATH = (
    ROOT_DIR
    / "training"
    / "outputs"
    / "evaluations"
    / "benchmark_predictions.json"
)

# ============================================================
# LOAD PREDICTIONS
# ============================================================

with open(PREDICTIONS_PATH, "r", encoding="utf-8") as f:
    predictions = json.load(f)

# ============================================================
# SIMPLE METRICS
# ============================================================

total = len(predictions)

avg_length = 0

for sample in predictions:

    text = sample["prediction"]

    avg_length += len(text.split())

avg_length /= max(total, 1)

# ============================================================
# REPORT
# ============================================================

print("=" * 60)
print("Evaluation Report")
print("=" * 60)

print(f"Total predictions : {total}")
print(f"Average length    : {avg_length:.2f} words")

print("=" * 60)