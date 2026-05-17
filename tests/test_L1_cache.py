# L1 cache test script

import time
import threading
import statistics
import numpy as np

from ai.cache import (
    get_cache,
    set_cache,
    delete_cache,
    invalidate_prefix,
)

PREFIX = "bench"


TEST_QUERIES = [

    # exact repeats
    "What is CLIP?",
    "What is CLIP?",

    # paraphrases
    "Explain CLIP",
    "Describe CLIP",

    # long queries
    "Explain CLIP architecture in detail",

    # years
    "What are CLIP results in 2024?",

    # acronyms
    "ViT",
    "DINO",

    # OOD
    "How to cook pasta?",

    # edge
    "",
    "     ",
]


GOOD_PAYLOAD = {

    "answer": "cached answer",

    "confidence": 0.91,

    "contexts": ["ctx1"],

    "papers": ["paper1"],

    "sections": ["method"],

    "is_grounded": True,
}


BAD_PAYLOAD = {

    "answer": "",

    "confidence": 0.0,

    "contexts": [],

    "is_grounded": False,
}


def bench_exact():

    print("\n=== EXACT CACHE ===")

    latencies = []

    for q in TEST_QUERIES:

        t0 = time.perf_counter()

        result = get_cache(
            PREFIX,
            q,
        )

        if result is None:

            set_cache(
                PREFIX,
                q,
                GOOD_PAYLOAD,
            )

        ms = (
            time.perf_counter() - t0
        ) * 1000

        latencies.append(ms)

        print(
            q,
            round(ms, 2),
            "ms"
        )

    print(
        "\nmean:",
        round(
            statistics.mean(
                latencies
            ),
            2
        ),
        "ms"
    )


def bench_ttl():

    print("\n=== TTL ===")

    q = "ttl_test"

    set_cache(
        PREFIX,
        q,
        GOOD_PAYLOAD,
        ttl=2,
    )

    print(
        "immediate:",
        get_cache(
            PREFIX,
            q
        ) is not None
    )

    time.sleep(3)

    print(
        "after ttl:",
        get_cache(
            PREFIX,
            q
        ) is not None
    )


def bench_invalid():

    print("\n=== INVALID PAYLOAD ===")

    q = "bad"

    set_cache(
        PREFIX,
        q,
        BAD_PAYLOAD,
    )

    x = get_cache(
        PREFIX,
        q,
    )

    print(
        "invalid payload:",
        x
    )


def bench_concurrency():

    print("\n=== CONCURRENCY ===")

    latencies = []

    def worker(i):

        q = f"query_{i%5}"

        t0 = time.perf_counter()

        x = get_cache(
            PREFIX,
            q,
        )

        if x is None:

            set_cache(
                PREFIX,
                q,
                GOOD_PAYLOAD,
            )

        ms = (
            time.perf_counter()
            - t0
        ) * 1000

        latencies.append(ms)

    threads = []

    for i in range(50):

        t = threading.Thread(
            target=worker,
            args=(i,)
        )

        threads.append(t)

        t.start()

    for t in threads:

        t.join()

    print(
        "p95:",
        round(
            np.percentile(
                latencies,
                95
            ),
            2
        ),
        "ms"
    )


def bench_invalidation():

    print("\n=== INVALIDATION ===")

    set_cache(
        PREFIX,
        "abc",
        GOOD_PAYLOAD,
    )

    delete_cache(
        PREFIX,
        "abc",
    )

    print(
        get_cache(
            PREFIX,
            "abc"
        )
    )


def bench_bulk_delete():

    print("\n=== BULK DELETE ===")

    for i in range(20):

        set_cache(
            PREFIX,
            f"bulk{i}",
            GOOD_PAYLOAD,
        )

    deleted = invalidate_prefix(
        PREFIX
    )

    print(
        "deleted:",
        deleted
    )


if __name__ == "__main__":

    bench_exact()

    bench_ttl()

    bench_invalid()

    bench_concurrency()

    bench_invalidation()

    bench_bulk_delete()