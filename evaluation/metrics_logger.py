from typing import Any, List

import mlflow


# ─────────────────────────
# SAFE CAST
# ─────────────────────────

def _safe_float(v, default=0.0):
    try:
        if v is None:
            return default
        return float(v)
    except Exception:
        return default


def _safe_int(v, default=0):
    try:
        if v is None:
            return default
        return int(v)
    except Exception:
        return default


# ─────────────────────────
# ROUTE MAP
# ─────────────────────────

def _route_to_id(
    route: str,
) -> int:

    route = str(
        route
    ).lower()

    mapping = {

        "definition_lookup": 0,
        "methodology_deep_dive": 1,
        "cross_paper_comparison": 2,
        "application_focus": 3,
        "broad_retrieval": 4,

    }

    return mapping.get(
        route,
        -1,
    )


# ─────────────────────────
# DIVERSITY
# ─────────────────────────

def _context_diversity(
    contexts: List[Any],
) -> float:

    if not contexts:
        return 0.0

    papers = set()

    for c in contexts:

        paper = getattr(
            c,
            "paper_id",
            None,
        )

        if paper:
            papers.add(
                paper
            )

    if not papers:
        return 0.0

    return (
        len(papers)
        /
        max(
            len(contexts),
            1,
        )
    )


# ─────────────────────────
# LOGGER
# ─────────────────────────

def log_metrics(
    output,
    verification,
    query: str,
    contexts,
    timings,
):

    answer = getattr(
        output,
        "answer",
        "",
    ) or ""

    # -------------------
    # operational
    # -------------------

    confidence = _safe_float(
        getattr(
            verification,
            "confidence",
            0.0,
        )
    )

    grounded = _safe_int(
        getattr(
            output,
            "is_grounded",
            False,
        )
    )

    cache_hit = _safe_int(
        getattr(
            output,
            "cache_hit",
            False,
        )
    )

    graph_used = _safe_int(
        getattr(
            output,
            "graph_used",
            False,
        )
    )

    route_type = _route_to_id(
        getattr(
            output,
            "route_type",
            "unknown",
        )
    )

    retrieval_hit = int(
        len(
            contexts
        ) > 0
    )

    # -------------------
    # quality
    # -------------------

    hallucination_ratio = _safe_float(
        getattr(
            verification,
            "hallucination_ratio",
            0.0,
        )
    )

    semantic_support = _safe_float(
        getattr(
            verification,
            "semantic_support",
            0.0,
        )
    )

    fallback_rate = int(
        not getattr(
            output,
            "is_grounded",
            False,
        )
    )

    # -------------------
    # retrieval
    # -------------------

    top_scores = sorted(
        [
            _safe_float(
                getattr(
                    c,
                    "score",
                    0.0,
                )
            )
            for c in contexts
        ],
        reverse=True,
    )

    top1_score = (
        top_scores[0]
        if top_scores
        else 0.0
    )

    top3_avg_score = (
        sum(
            top_scores[:3]
        )
        /
        max(
            len(
                top_scores[:3]
            ),
            1,
        )
    )

    # -------------------
    # latency
    # -------------------

    total_latency = _safe_float(
        timings.get(
            "total",
            0.0,
        )
    )

    retrieval_latency = _safe_float(
        timings.get(
            "retrieval",
            0.0,
        )
    )

    synthesis_latency = _safe_float(
        timings.get(
            "generation",
            0.0,
        )
    )

    # -------------------
    # context
    # -------------------

    diversity = (
        _context_diversity(
            contexts
        )
    )

    # -------------------
    # MLflow
    # -------------------

    mlflow.log_metric(
        "ais_confidence",
        confidence,
    )

    mlflow.log_metric(
        "grounded_rate",
        grounded,
    )

    mlflow.log_metric(
        "cache_hit",
        cache_hit,
    )

    mlflow.log_metric(
        "graph_used",
        graph_used,
    )

    mlflow.log_metric(
        "retrieval_hit",
        retrieval_hit,
    )

    mlflow.log_metric(
        "route_type",
        route_type,
    )

    mlflow.log_metric(
        "answer_length",
        len(answer),
    )

    mlflow.log_metric(
        "context_count",
        len(contexts),
    )

    mlflow.log_metric(
        "context_diversity",
        diversity,
    )

    mlflow.log_metric(
        "total_latency_sec",
        total_latency,
    )

    mlflow.log_metric(
        "retrieval_latency_sec",
        retrieval_latency,
    )

    mlflow.log_metric(
        "synthesis_latency_sec",
        synthesis_latency,
    )

    mlflow.log_metric(
        "semantic_support",
        semantic_support,
    )

    mlflow.log_metric(
        "hallucination_ratio",
        hallucination_ratio,
    )

    mlflow.log_metric(
        "fallback_rate",
        fallback_rate,
    )

    mlflow.log_metric(
        "top1_score",
        top1_score,
    )

    mlflow.log_metric(
        "top3_avg_score",
        top3_avg_score,
    )

# -------------------
# semantic cache
# -------------------

    try:

        from ai.cache import (
            sem_hits,
            sem_misses,
        )

        total_sem = (
            sem_hits
            +
            sem_misses
        )

        sem_hit_rate = (
            sem_hits / total_sem
            if total_sem > 0
            else 0.0
        )

        semantic_latency = _safe_float(
            timings.get(
                "semantic",
                0.0,
            )
        )

        mlflow.log_metric(
            "sem_hits",
            sem_hits,
        )

        mlflow.log_metric(
            "sem_misses",
            sem_misses,
        )

        mlflow.log_metric(
           "sem_hit_rate",
            sem_hit_rate,
        )

        mlflow.log_metric(
            "semantic_latency_sec",
            semantic_latency,
        )

    except Exception:
        pass