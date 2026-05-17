#!/usr/bin/env python3
"""
Semantic Cache Integration Test
Production validation for AIS L1 + L2 cache.

Tests:

1. Exact repeat → L1 hit
2. Semantic paraphrase → L2 hit
3. Long query mismatch → semantic reject
4. OOD query → reject
5. Follow-up → cache skip
6. Acronym queries
7. Method queries
8. Comparison queries
9. Entity mismatch rejection
"""

import time
from pprint import pprint

from ai.ais import answer_pipeline
import cache


TEST_CASES = [

    # =====================================================
    # SEMANTIC CACHE
    # =====================================================
    {
        "name": "semantic_short",
        "queries": [
            "What is CLIP?",
            "Explain CLIP",
        ],
        "expected": "L2",
    },

    {
        "name": "semantic_medium",
        "queries": [
            "What is DINO in computer vision?",
            "Explain DINO model",
        ],
        "expected": "L2",
    },

    {
        "name": "semantic_method",
        "queries": [
            "How does BLIP work?",
            "Explain BLIP architecture",
        ],
        "expected": "L2",
    },

    {
        "name": "semantic_comparison",
        "queries": [
            "Compare CLIP and BLIP",
            "What are differences between CLIP and BLIP?",
        ],
        "expected": "L2",
    },

    # =====================================================
    # EXACT CACHE
    # =====================================================
    {
        "name": "exact_short",
        "queries": [
            "What is CLIP?",
            "What is CLIP?",
        ],
        "expected": "L1",
    },

    {
        "name": "exact_long",
        "queries": [
            "Explain Vision Transformers in computer vision.",
            "Explain Vision Transformers in computer vision.",
        ],
        "expected": "L1",
    },


    # =====================================================
    # TOKEN RATIO REJECTION
    # =====================================================
    {
        "name": "long_reject",
        "queries": [
            "What is CLIP?",
            "Explain CLIP architecture in detail including encoder training objective loss function pretraining datasets and downstream transfer learning performance",
        ],
        "expected": "MISS",
    },

    # =====================================================
    # OOD
    # =====================================================
    {
        "name": "ood_reject",
        "queries": [
            "What is CLIP?",
            "How to cook pasta?",
        ],
        "expected": "MISS",
    },

    # =====================================================
    # ENTITY MISMATCH
    # =====================================================
    {
        "name": "entity_reject",
        "queries": [
            "What is CLIP?",
            "Explain PHANTOM-VL model",
        ],
        "expected": "MISS",
    },

]


def run_query(query):

    t0 = time.perf_counter()

    output = answer_pipeline(query)

    latency = (
        time.perf_counter()
        - t0
    )

    return {

        "query": query,
        "latency": round(latency, 3),
        "confidence": round(
            output.confidence,
            4,
        ),
        "grounded": output.is_grounded,
        "cache_hit": output.cache_hit,

    }


def run_test(test):

    print("\n" + "=" * 80)
    print(
        f"TEST: {test['name']} "
        f"expected={test['expected']}"
    )
    print("=" * 80)

    results = []

    for q in test["queries"]:

        result = run_query(q)

        results.append(
            result
        )

        pprint(result)

    return results


def main():

    print("\n")
    print("=" * 80)
    print("SEMANTIC CACHE VALIDATION")
    print("=" * 80)

    all_results = {}

    for test in TEST_CASES:

        all_results[
            test["name"]
        ] = run_test(
            test
        )

    print("\n")
    print("=" * 80)
    print("SEMANTIC CACHE METRICS")
    print("=" * 80)

    total = (
        cache.sem_hits
        +
        cache.sem_misses
    )

    hit_rate = (
        cache.sem_hits / total
        if total > 0
        else 0.0
    )

    print(
        f"sem_hits    : {cache.sem_hits}"
    )

    print(
        f"sem_misses  : {cache.sem_misses}"
    )

    print(
        f"hit_rate    : {hit_rate:.3f}"
    )

    print("=" * 80)


if __name__ == "__main__":
    main()