import numpy as np
import time

from ai.cache import (
    get_cache,
    set_cache,
    get_semantic_cache,
    set_semantic_cache,
    invalidate_prefix,
)


# ==========================================================
# Deterministic semantic groups
# ==========================================================

GROUPS = {
    "clip": np.random.RandomState(1).randn(768).astype(np.float32),
    "vit": np.random.RandomState(2).randn(768).astype(np.float32),
    "blip": np.random.RandomState(3).randn(768).astype(np.float32),
    "ood": np.random.RandomState(4).randn(768).astype(np.float32),
}

for k in GROUPS:
    GROUPS[k] /= np.linalg.norm(GROUPS[k])


def fake_embed(query: str):

    q = query.lower()

    if "clip" in q:
        base = GROUPS["clip"]

    elif "vit" in q:
        base = GROUPS["vit"]

    elif "blip" in q:
        base = GROUPS["blip"]

    else:
        base = GROUPS["ood"]

    noise = (
        np.random.RandomState(
            abs(hash(query)) % 100000
        )
        .randn(768)
        .astype(np.float32)
        * 0.01
    )

    emb = base + noise
    emb /= np.linalg.norm(emb)

    return emb


# ==========================================================
# Reset
# ==========================================================

invalidate_prefix("answer")
invalidate_prefix("sem")


# ==========================================================
# Seed semantic anchors
# ==========================================================

SEEDS = [

    "What is CLIP?",
    "What is Vision Transformer?",
    "What is BLIP?",
]

for q in SEEDS:

    payload = {
        "answer": f"cached: {q}"
    }

    emb = fake_embed(q)

    set_cache(
        "answer",
        q,
        payload,
    )

    set_semantic_cache(
        "answer",
        q,
        emb,
        payload,
    )


# ==========================================================
# Stress tests
# ==========================================================

TESTS = [

    # Exact
    ("What is CLIP?", True, False),

    # Short semantic
    ("Explain CLIP", False, True),

    ("Describe CLIP", False, True),

    # Medium semantic
    ("Explain the CLIP model", False, True),

    ("Can you explain CLIP architecture", False, True),

    # Long boundary
    (
        "Explain CLIP architecture in computer vision",
        False,
        True,
    ),

    # Very long → reject
    (
        "Explain CLIP architecture in detail including "
        "encoder decoder training objectives loss functions "
        "datasets downstream transfer learning and benchmarks",
        False,
        False,
    ),

    # Cross entity reject
    ("Explain BLIP", False, True),

    ("Explain Vision Transformer", False, True),

    # Comparison
    (
        "Compare CLIP and BLIP",
        False,
        True,
    ),

    # OOD
    (
        "How to cook pasta?",
        False,
        False,
    ),

    (
        "Best restaurants near me",
        False,
        False,
    ),

    # False positive protection
    (
        "Explain cardiac MRI segmentation",
        False,
        False,
    ),
]


# ==========================================================
# Run
# ==========================================================

print("\n=== SEMANTIC CACHE STRESS TEST ===\n")

hits = 0
misses = 0

for query, exp_l1, exp_l2 in TESTS:

    t0 = time.perf_counter()

    l1 = get_cache(
        "answer",
        query,
    )

    l2 = None

    if l1 is None:

        emb = fake_embed(query)

        l2 = get_semantic_cache(
            "answer",
            query,
            emb,
        )

    ms = (
        time.perf_counter()
        - t0
    ) * 1000

    got_l1 = l1 is not None
    got_l2 = l2 is not None

    if got_l1 or got_l2:
        hits += 1
    else:
        misses += 1

    print(
        f"{query[:70]:70s} "
        f"L1={got_l1} "
        f"L2={got_l2} "
        f"{ms:.2f}ms"
    )

    assert got_l1 == exp_l1
    assert got_l2 == exp_l2


print("\n===================================")
print(f"Hits   : {hits}")
print(f"Misses : {misses}")
print("ALL TESTS PASSED.")