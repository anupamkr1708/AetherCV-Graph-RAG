import json
import time
import traceback
from pathlib import Path

import mlflow
import numpy as np

from ai.ais import answer_pipeline
from ai.retrieval_system import get_registry


# ─────────────────────────
# CONFIG
# ─────────────────────────

EVAL_FILE = Path("eval_dataset.jsonl")

EXPERIMENT_NAME = "rag_fast_metrics_eval_v3"

TRACKING_URI = "http://127.0.0.1:5000"

DEBUG_SAMPLE_LIMIT = 50


# ─────────────────────────
# DATA
# ─────────────────────────

def load_eval_dataset():

    if not EVAL_FILE.exists():
        raise FileNotFoundError(
            f"Missing file: {EVAL_FILE}"
        )

    with open(
        EVAL_FILE,
        "r",
        encoding="utf-8",
    ) as f:

        rows = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    if not rows:
        raise ValueError(
            "Empty dataset."
        )

    return rows


# ─────────────────────────
# MAIN
# ─────────────────────────

def main():

    registry = get_registry()

    print(
        "\n🔥 Warming retrieval models..."
    )

    registry.warmup()

    dataset = (
        load_eval_dataset()
    )[:DEBUG_SAMPLE_LIMIT]

    print(
        f"\nLoaded {len(dataset)} samples."
    )

    mlflow.set_tracking_uri(
        TRACKING_URI
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    run_name = (
        f"debug_{len(dataset)}_samples"
    )

    with mlflow.start_run(
        run_name=run_name
    ):

        total_start = (
            time.perf_counter()
        )

        success = 0
        failures = 0
        skipped = 0

        latencies = []

        mlflow.log_param(
            "dataset_size",
            len(dataset),
        )

        mlflow.log_param(
            "dataset_format",
            "jsonl",
        )

        for i, sample in enumerate(
            dataset
        ):

            query = (
                sample.get(
                    "question",
                    "",
                ).strip()
            )

            if not query:

                skipped += 1
                continue

            print(
                f"\n[{i+1}/{len(dataset)}] {query}"
            )

            try:

                result = answer_pipeline(
                    query
                )

                latencies.append(
                    float(
                        getattr(
                            result,
                            "latency",
                            0.0,
                        )
                    )
                )

                success += 1

            except Exception as e:

                failures += 1

                print(
                    f"FAILED: {e}"
                )

                traceback.print_exc()

        total_sec = (
            time.perf_counter()
            - total_start
        )

        # -------------------
        # benchmark metrics
        # -------------------

        mlflow.log_metric(
            "success_count",
            success,
        )

        mlflow.log_metric(
            "failure_count",
            failures,
        )

        mlflow.log_metric(
            "skipped_count",
            skipped,
        )

        mlflow.log_metric(
            "eval_time_sec",
            total_sec,
        )

        # -------------------
        # latency percentiles
        # -------------------

        if latencies:

            arr = np.array(
                latencies
            )

            mlflow.log_metric(
                "p50_latency_sec",
                float(
                    np.percentile(
                        arr,
                        50,
                    )
                ),
            )

            mlflow.log_metric(
                "p95_latency_sec",
                float(
                    np.percentile(
                        arr,
                        95,
                    )
                ),
            )

            mlflow.log_metric(
                "p99_latency_sec",
                float(
                    np.percentile(
                        arr,
                        99,
                    )
                ),
            )

            mlflow.log_metric(
                "max_latency_sec",
                float(
                    np.max(arr)
                ),
            )

        print(
            f"\nDone. "
            f"Success={success} | "
            f"Failures={failures} | "
            f"Skipped={skipped}"
        )


if __name__ == "__main__":
    main()