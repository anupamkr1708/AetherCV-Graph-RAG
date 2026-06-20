"""
generate_audit.py
=================
Production-grade observability audit for AI research assistant benchmark.
Reads:  benchmark_results.json   (or falls back to benchmark_summary.csv)
        uvicorn.log               (optional but strongly recommended)

Writes: audit_summary.md
        failure_pack.md
        benchmark_health.json

Phases
------
1  Stage-level latency root-cause
2  Confidence calibration audit
3  Grounding quality audit
4  Entity support audit
5  Memory / follow-up audit
6  Retrieval quality audit
7  Metadata quality audit
8  Failure clustering
"""

import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIG  (edit paths here if needed)
# ─────────────────────────────────────────────

BENCHMARK_JSON = "benchmark_results.json"
BENCHMARK_CSV  = "benchmark_summary.csv"   # fallback if JSON absent
UVICORN_LOG    = "uvicorn.log"

SUMMARY_MD     = "audit_summary.md"
FAILURE_MD     = "failure_pack.md"
HEALTH_JSON    = "benchmark_health.json"

TOP_N = 20   # rows in "top N slowest / highest-conf / etc." tables

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def safe_float(v, default=None):
    try:
        if v is None or (isinstance(v, str) and v.strip() in ("", "unknown")):
            return default
        return float(v)
    except Exception:
        return default

def safe_int(v, default=0):
    try:
        return int(v) if v is not None else default
    except Exception:
        return default

def safe_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return False

def pct(n, total):
    return round(100 * n / total, 1) if total else 0.0

def stats_block(values):
    """Return dict of count/mean/median/p90/p95/max for a list of numbers."""
    if not values:
        return {"count": 0, "mean": 0, "median": 0, "p90": 0, "p95": 0, "max": 0}
    s = sorted(values)
    n = len(s)
    def percentile(p):
        idx = int(p / 100 * n)
        return s[min(idx, n - 1)]
    return {
        "count":  n,
        "mean":   round(statistics.mean(s), 1),
        "median": round(statistics.median(s), 1),
        "p90":    round(percentile(90), 1),
        "p95":    round(percentile(95), 1),
        "max":    round(max(s), 1),
    }

def trunc(s, n=80):
    s = str(s or "")
    return s[:n] + "…" if len(s) > n else s

def md_table(headers, rows):
    """Minimal markdown table builder."""
    lines = []
    lines.append("| " + " | ".join(str(h) for h in headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines) + "\n"

# ─────────────────────────────────────────────
# LOAD BENCHMARK DATA
# ─────────────────────────────────────────────

data = []

if Path(BENCHMARK_JSON).exists():
    try:
        with open(BENCHMARK_JSON, encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            data = raw
        else:
            raise RuntimeError("benchmark_results.json must be a list")
    except Exception as e:
        raise RuntimeError(f"Failed loading benchmark JSON: {e}")

elif Path(BENCHMARK_CSV).exists():
    print("[INFO] benchmark_results.json not found – falling back to benchmark_summary.csv")
    with open(BENCHMARK_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # normalise types
            row["success"]      = safe_bool(row.get("success"))
            row["is_grounded"]  = safe_bool(row.get("is_grounded"))
            row["latency_ms"]   = safe_float(row.get("latency_ms"))
            row["confidence"]   = safe_float(row.get("confidence"))
            row["citations_count"] = safe_int(row.get("citations_count"))
            row["response_length"] = safe_int(row.get("response_length"))
            row["http_status"]  = safe_int(row.get("http_status"), default=None)
            data.append(row)
else:
    raise FileNotFoundError(
        "Neither benchmark_results.json nor benchmark_summary.csv found."
    )

total = len(data)
if total == 0:
    raise RuntimeError("Benchmark dataset is empty.")

print(f"[INFO] Loaded {total} benchmark rows.")

# ─────────────────────────────────────────────
# LOAD UVICORN LOG
# ─────────────────────────────────────────────

log_text = ""
if Path(UVICORN_LOG).exists():
    log_text = Path(UVICORN_LOG).read_text(encoding="utf-8", errors="ignore")
    print(f"[INFO] Loaded uvicorn.log ({len(log_text):,} bytes)")
else:
    print("[WARN] uvicorn.log not found – log-derived phases will be skipped.")

# ─────────────────────────────────────────────
# BASIC COUNTS
# ─────────────────────────────────────────────

successes   = [x for x in data if safe_bool(x.get("success"))]
failures    = [x for x in data if not safe_bool(x.get("success"))]
grounded    = [x for x in data if x.get("is_grounded") is True or safe_bool(x.get("is_grounded"))]
ungrounded  = [x for x in data if x.get("is_grounded") is False or (not safe_bool(x.get("is_grounded")) and x.get("is_grounded") is not None)]

modes        = Counter(str(x.get("mode") or "unknown") for x in data)
http_statuses = Counter(str(x.get("http_status") or "unknown") for x in data)
categories   = Counter(str(x.get("category") or "unknown") for x in data)

lats  = [safe_float(x.get("latency_ms")) for x in data]
lats  = [v for v in lats if v is not None and v > 0]
confs = [safe_float(x.get("confidence")) for x in data]
confs = [v for v in confs if v is not None]

# ─────────────────────────────────────────────
# PHASE 1  STAGE-LEVEL LATENCY ROOT-CAUSE
# ─────────────────────────────────────────────

# Regex patterns for per-query stage timers found in: [StageTimers] ...
# Format: cache_ms=X memory_ms=X routing_ms=X retrieval_ms=X rerank_ms=X synth_ms=X total_ms=X
STAGE_TIMER_RE = re.compile(
    r"\[StageTimers\]"
    r".*?cache_ms=([\d.]+)"
    r".*?memory_ms=([\d.]+)"
    r".*?routing_ms=([\d.]+)"
    r".*?retrieval_ms=([\d.]+)"
    r".*?rerank_ms=([\d.]+)"
    r".*?synth_ms=([\d.]+)"
    r".*?total_ms=([\d.]+)"
)

stage_buckets = defaultdict(list)  # stage_name -> [ms, ...]
per_query_stages = []              # list of dicts for top-N slowest

for m in STAGE_TIMER_RE.finditer(log_text):
    cache_ms, mem_ms, route_ms, ret_ms, rerank_ms, synth_ms, total_ms = map(float, m.groups())
    stage_buckets["cache"].append(cache_ms)
    stage_buckets["memory"].append(mem_ms)
    stage_buckets["routing"].append(route_ms)
    stage_buckets["retrieval"].append(ret_ms)
    stage_buckets["rerank"].append(rerank_ms)
    stage_buckets["synthesis"].append(synth_ms)
    stage_buckets["total"].append(total_ms)
    per_query_stages.append({
        "cache_ms": cache_ms, "memory_ms": mem_ms, "routing_ms": route_ms,
        "retrieval_ms": ret_ms, "rerank_ms": rerank_ms, "synth_ms": synth_ms,
        "total_ms": total_ms,
    })

# Also parse [FINAL_RETRIEVAL] latency per query
FINAL_RET_RE = re.compile(r"\[FINAL_RETRIEVAL\].*?latency=([\d.]+)s")
retrieval_latencies = [float(m.group(1)) * 1000 for m in FINAL_RET_RE.finditer(log_text)]

# Top N slowest queries from benchmark data
slowest_queries = sorted(
    [x for x in data if safe_float(x.get("latency_ms")) is not None],
    key=lambda x: safe_float(x.get("latency_ms"), 0),
    reverse=True
)[:TOP_N]

# ─────────────────────────────────────────────
# PHASE 2  CONFIDENCE CALIBRATION
# ─────────────────────────────────────────────

def conf_band(c):
    if c is None:
        return "unknown"
    if c >= 0.9:
        return "high"
    if c >= 0.7:
        return "medium"
    return "low"

band_rows = defaultdict(list)
for x in data:
    c = safe_float(x.get("confidence"))
    band_rows[conf_band(c)].append(x)

def band_stats(rows):
    if not rows:
        return {}
    g = [r for r in rows if safe_bool(r.get("is_grounded"))]
    l = [safe_float(r.get("latency_ms")) for r in rows]
    l = [v for v in l if v]
    cit = [safe_int(r.get("citations_count")) for r in rows]
    return {
        "count": len(rows),
        "grounded_pct": pct(len(g), len(rows)),
        "avg_latency_ms": round(statistics.mean(l), 0) if l else 0,
        "avg_citations": round(statistics.mean(cit), 2) if cit else 0,
    }

conf_calibration = {
    "high":   band_stats(band_rows["high"]),
    "medium": band_stats(band_rows["medium"]),
    "low":    band_stats(band_rows["low"]),
}

top_high_conf = sorted(
    [x for x in data if safe_float(x.get("confidence")) is not None],
    key=lambda x: safe_float(x.get("confidence"), 0),
    reverse=True
)[:TOP_N]

top_low_conf = sorted(
    [x for x in data if safe_float(x.get("confidence")) is not None],
    key=lambda x: safe_float(x.get("confidence"), 999)
)[:TOP_N]

# ─────────────────────────────────────────────
# PHASE 3  GROUNDING QUALITY AUDIT
# ─────────────────────────────────────────────

grounding_issues = {
    "A_grounded_low_conf":    [],   # grounded=T, conf < 0.5
    "B_ungrounded_high_conf": [],   # grounded=F, conf > 0.7
    "C_grounded_zero_cit":    [],   # grounded=T, citations == 0
    "D_grounded_zero_papers": [],   # grounded=T, papers == 0 (from metadata)
    "E_ungrounded_has_papers": [],  # grounded=F but citations > 0
}

for x in data:
    conf = safe_float(x.get("confidence"), 0)
    g    = safe_bool(x.get("is_grounded"))
    cit  = safe_int(x.get("citations_count"))
    papers = safe_int(x.get("papers_count") or x.get("recommended_papers_count"))

    if g and conf < 0.5:
        grounding_issues["A_grounded_low_conf"].append(x)
    if not g and conf > 0.7:
        grounding_issues["B_ungrounded_high_conf"].append(x)
    if g and cit == 0:
        grounding_issues["C_grounded_zero_cit"].append(x)
    if g and papers == 0:
        grounding_issues["D_grounded_zero_papers"].append(x)
    if not g and cit > 0:
        grounding_issues["E_ungrounded_has_papers"].append(x)

# ─────────────────────────────────────────────
# PHASE 4  ENTITY SUPPORT AUDIT
# ─────────────────────────────────────────────

# From log: [ENTITY CHECK] query_tokens=[...] matched=[...] supported=True/False
ENTITY_RE = re.compile(
    r"\[ENTITY CHECK\] query='([^']+)'\n"
    r".*?\[ENTITY CHECK\] query_tokens=(\[.*?\])\n"
    r".*?\[ENTITY CHECK\] overlap_tokens=(\[.*?\])\n"
    r".*?\[ENTITY CHECK\] special_tokens=(\[.*?\]) matched=(\[.*?\]) supported=(True|False)",
    re.DOTALL
)

entity_events = []
for m in ENTITY_RE.finditer(log_text):
    query, q_toks, o_toks, spec_toks, matched, supported = m.groups()
    try:
        spec   = json.loads(spec_toks.replace("'", '"'))
        match  = json.loads(matched.replace("'", '"'))
        missed = [t for t in spec if t not in match]
    except Exception:
        spec, match, missed = [], [], []
    entity_events.append({
        "query":     trunc(query, 90),
        "special":   spec,
        "matched":   match,
        "missed":    missed,
        "supported": supported == "True",
    })

entity_failures = [e for e in entity_events if not e["supported"]]

# Classify failure type by token content heuristics
def classify_entity_failure(tokens):
    joined = " ".join(tokens).lower()
    if any(t.isupper() and len(t) >= 2 and len(t) <= 6 for t in tokens):
        return "acronym"
    for kw in ["vit", "clip", "mae", "dino", "blip", "align", "simclr", "flamingo"]:
        if kw in joined:
            return "model_name"
    for kw in ["imagenet", "coco", "cifar", "bench", "dataset"]:
        if kw in joined:
            return "benchmark_name"
    if any(t.endswith("?") for t in tokens):
        return "follow_up"
    return "other"

entity_failure_groups = defaultdict(list)
for e in entity_failures:
    label = classify_entity_failure(e["missed"] or e["special"])
    entity_failure_groups[label].append(e)

# ─────────────────────────────────────────────
# PHASE 5  MEMORY / FOLLOW-UP AUDIT
# ─────────────────────────────────────────────

# Pattern: [Memory] semantic hits=N top_sim=X
MEMORY_RE = re.compile(r"\[Memory\] semantic hits=(\d+) top_sim=([\d.]+)")
memory_events = [
    {"hits": int(m.group(1)), "top_sim": float(m.group(2))}
    for m in MEMORY_RE.finditer(log_text)
]

# [ContextDependency] sim=X dependent=True/False
CTX_DEP_RE = re.compile(r"\[ContextDependency\] sim=([\d.]+) dependent=(True|False)")
ctx_dep_events = [
    {"sim": float(m.group(1)), "dependent": m.group(2) == "True"}
    for m in CTX_DEP_RE.finditer(log_text)
]

# Rewrites: look for Decomposed lines
DECOMPOSE_RE = re.compile(r"Decomposed → (\d+) sub-queries: (\[.*?\])")
decompositions = []
for m in DECOMPOSE_RE.finditer(log_text):
    try:
        subs = json.loads(m.group(2).replace("'", '"'))
    except Exception:
        subs = []
    decompositions.append({"count": int(m.group(1)), "sub_queries": subs})

memory_hit_sims   = [e["top_sim"] for e in memory_events]
ctx_dep_count     = sum(1 for e in ctx_dep_events if e["dependent"])
ctx_indep_count   = sum(1 for e in ctx_dep_events if not e["dependent"])

# ─────────────────────────────────────────────
# PHASE 6  RETRIEVAL QUALITY AUDIT
# ─────────────────────────────────────────────

# [FINAL_RETRIEVAL] chunks=N papers=N grounded=True latency=Xs
RET_FINAL_RE = re.compile(
    r"\[FINAL_RETRIEVAL\] chunks=(\d+) papers=(\d+) grounded=(True|False) latency=([\d.]+)s"
)
retrieval_events = [
    {
        "chunks":   int(m.group(1)),
        "papers":   int(m.group(2)),
        "grounded": m.group(3) == "True",
        "latency_s": float(m.group(4)),
    }
    for m in RET_FINAL_RE.finditer(log_text)
]

zero_paper_retrievals   = [e for e in retrieval_events if e["papers"] == 0]
ret_succeeded_ungrounded = [e for e in retrieval_events if e["papers"] > 0 and not e["grounded"]]

# [GRAPH EXIT] before=N after=N added=N latency=Xms
GRAPH_EXIT_RE = re.compile(
    r"\[GRAPH EXIT\] before=(\d+) after=(\d+) added=(\d+) latency=([\d.]+)ms"
)
graph_expansions = [
    {
        "before": int(m.group(1)),
        "after":  int(m.group(2)),
        "added":  int(m.group(3)),
        "latency_ms": float(m.group(4)),
    }
    for m in GRAPH_EXIT_RE.finditer(log_text)
]

# [COVERAGE] query_terms=N overlap=N coverage=X
COVERAGE_RE = re.compile(r"\[COVERAGE\] query_terms=(\d+) overlap=(\d+) coverage=([\d.]+)")
coverage_events = [
    {
        "terms":    int(m.group(1)),
        "overlap":  int(m.group(2)),
        "coverage": float(m.group(3)),
    }
    for m in COVERAGE_RE.finditer(log_text)
]
coverages = [e["coverage"] for e in coverage_events]

# ─────────────────────────────────────────────
# PHASE 7  METADATA QUALITY AUDIT
# ─────────────────────────────────────────────

# Per-row metadata checks using benchmark data
metadata_issues = {
    "grounded_missing_citations": [],
    "empty_mode": [],
    "zero_response_length": [],
    "suspicious_high_conf_fake_query": [],  # cat F high-conf
}

FAKE_QUERY_KEYWORDS = [
    "phantom-vl", "vision-gpt-x", "fakebench2024", "nexus-vlm",
    "hypervit-omega", "visioncorpus-x9", "polyencoder-vl3", "spectra-vl-bench",
    "ghostvit-2024", "phantom_vl", "nexus_vlm"
]

for x in data:
    g    = safe_bool(x.get("is_grounded"))
    cit  = safe_int(x.get("citations_count"))
    mode = str(x.get("mode") or "")
    rlen = safe_int(x.get("response_length"))
    conf = safe_float(x.get("confidence"), 0)
    q    = str(x.get("query") or "").lower()

    if g and cit == 0 and mode not in ("out_of_domain",):
        metadata_issues["grounded_missing_citations"].append(x)
    if not mode or mode == "unknown":
        metadata_issues["empty_mode"].append(x)
    if rlen == 0:
        metadata_issues["zero_response_length"].append(x)
    if conf >= 0.85 and any(kw in q for kw in FAKE_QUERY_KEYWORDS):
        metadata_issues["suspicious_high_conf_fake_query"].append(x)

# Category-level citation analysis
cat_citations = defaultdict(list)
for x in data:
    cat = str(x.get("category") or "?")
    cat_citations[cat].append(safe_int(x.get("citations_count")))

# ─────────────────────────────────────────────
# PHASE 8  FAILURE CLUSTERING
# ─────────────────────────────────────────────

# Rules: assign each row to zero-or-more failure clusters
clusters = defaultdict(list)

for x in data:
    conf    = safe_float(x.get("confidence"), 0)
    g       = safe_bool(x.get("is_grounded"))
    success = safe_bool(x.get("success"))
    lat     = safe_float(x.get("latency_ms"), 0)
    cit     = safe_int(x.get("citations_count"))
    mode    = str(x.get("mode") or "")
    q       = str(x.get("query") or "").lower()
    http    = safe_int(x.get("http_status", 200), 200)

    if not success:
        if http == 401:
            clusters["auth_failure"].append(x)
        elif http == 422:
            clusters["validation_failure"].append(x)
        elif "timeout" in str(x.get("error") or "").lower() or lat >= 60000:
            clusters["timeout_failure"].append(x)
        else:
            clusters["generic_failure"].append(x)

    if success and conf < 0.5 and mode not in ("out_of_domain",):
        clusters["confidence_failure"].append(x)

    if success and not g and conf > 0.7:
        clusters["grounding_mismatch"].append(x)

    if success and g and cit == 0 and mode not in ("out_of_domain",):
        clusters["metadata_failure"].append(x)

    if success and any(kw in q for kw in FAKE_QUERY_KEYWORDS):
        clusters["hallucination_risk"].append(x)

    if success and lat > 30000:
        clusters["latency_outlier"].append(x)

    if success and mode == "out_of_domain" and conf > 0.3:
        clusters["ood_high_conf"].append(x)

# ─────────────────────────────────────────────
# UVICORN SUMMARY COUNTERS
# ─────────────────────────────────────────────

route_count   = len(re.findall(r"\[ROUTE\]",   log_text))
entity_count  = len(re.findall(r"\[ENTITY",    log_text))
ground_count  = len(re.findall(r"\[GROUND",    log_text))
graph_count   = len(re.findall(r"\[GRAPH",     log_text))
memory_count  = len(re.findall(r"\[Memory\]",  log_text))
error_count   = len(re.findall(r"(503|ERROR|Exception|Traceback)", log_text, re.IGNORECASE))
req_200       = len(re.findall(r'" 200 OK',    log_text))

# ─────────────────────────────────────────────
# CONFIDENCE BINS  (legacy / health JSON compat)
# ─────────────────────────────────────────────

bins = {"0.0-0.3": 0, "0.3-0.5": 0, "0.5-0.7": 0, "0.7-0.9": 0, "0.9+": 0}
for c in confs:
    if   c < 0.3: bins["0.0-0.3"] += 1
    elif c < 0.5: bins["0.3-0.5"] += 1
    elif c < 0.7: bins["0.5-0.7"] += 1
    elif c < 0.9: bins["0.7-0.9"] += 1
    else:         bins["0.9+"]    += 1

# ─────────────────────────────────────────────
# BUILD benchmark_health.json
# ─────────────────────────────────────────────

health = {
    "total_queries":     total,
    "successful_queries": len(successes),
    "failed_queries":    len(failures),
    "grounded_queries":  len(grounded),
    "ungrounded_queries": len(ungrounded),
    "grounded_percent":  pct(len(grounded), total),

    "confidence": {
        "mean":   round(statistics.mean(confs),   4) if confs else 0,
        "median": round(statistics.median(confs), 4) if confs else 0,
        "min":    round(min(confs), 4) if confs else 0,
        "max":    round(max(confs), 4) if confs else 0,
        "bins":   bins,
        "calibration": conf_calibration,
    },

    "latency": {
        **stats_block(lats),
        "stage_stats": {s: stats_block(v) for s, v in stage_buckets.items()},
    },

    "modes":        dict(modes),
    "categories":   dict(categories),
    "http_statuses": dict(http_statuses),

    "grounding_issues": {
        k: len(v) for k, v in grounding_issues.items()
    },

    "entity_audit": {
        "total_checks":   len(entity_events),
        "total_failures": len(entity_failures),
        "failure_rate_pct": pct(len(entity_failures), len(entity_events)),
        "failure_groups": {k: len(v) for k, v in entity_failure_groups.items()},
    },

    "memory_audit": {
        "memory_events":   len(memory_events),
        "avg_top_sim":     round(statistics.mean(memory_hit_sims), 4) if memory_hit_sims else 0,
        "ctx_dependent":   ctx_dep_count,
        "ctx_independent": ctx_indep_count,
        "decompositions":  len(decompositions),
    },

    "retrieval_audit": {
        "total_retrieval_events":    len(retrieval_events),
        "zero_paper_retrievals":     len(zero_paper_retrievals),
        "ret_ok_but_ungrounded":     len(ret_succeeded_ungrounded),
        "graph_expansions":          len(graph_expansions),
        "avg_graph_chunks_added":    round(statistics.mean([g["added"] for g in graph_expansions]), 1) if graph_expansions else 0,
        "avg_coverage":              round(statistics.mean(coverages), 4) if coverages else 0,
    },

    "metadata_issues": {
        k: len(v) for k, v in metadata_issues.items()
    },

    "failure_clusters": {
        k: {
            "count": len(v),
            "avg_conf": round(statistics.mean([safe_float(x.get("confidence"), 0) for x in v]), 3) if v else 0,
            "avg_lat_ms": round(statistics.mean([safe_float(x.get("latency_ms"), 0) for x in v]), 0) if v else 0,
        }
        for k, v in clusters.items()
    },

    "uvicorn": {
        "route_logs":  route_count,
        "entity_logs": entity_count,
        "ground_logs": ground_count,
        "graph_logs":  graph_count,
        "memory_logs": memory_count,
        "errors":      error_count,
        "http_200s":   req_200,
    },
}

with open(HEALTH_JSON, "w", encoding="utf-8") as f:
    json.dump(health, f, indent=2)

# ─────────────────────────────────────────────
# BUILD audit_summary.md
# ─────────────────────────────────────────────

with open(SUMMARY_MD, "w", encoding="utf-8") as f:
    W = f.write

    W("# Audit Summary\n\n")
    W(f"**Total queries:** {total}  |  "
      f"**Succeeded:** {len(successes)} ({pct(len(successes),total)}%)  |  "
      f"**Failed:** {len(failures)} ({pct(len(failures),total)}%)\n\n")
    W(f"**Grounded:** {len(grounded)} ({pct(len(grounded),total)}%)  |  "
      f"**Ungrounded:** {len(ungrounded)} ({pct(len(ungrounded),total)}%)\n\n")

    # ── Modes & categories ──────────────────────────────────────────────
    W("## Modes & Categories\n\n")
    W(md_table(
        ["Mode", "Count", "%"],
        [(m, c, pct(c, total)) for m, c in modes.most_common()]
    ))
    W("\n")
    W(md_table(
        ["Category", "Count"],
        [(cat, cnt) for cat, cnt in sorted(categories.items())]
    ))
    W("\n")

    # ── HTTP Statuses ────────────────────────────────────────────────────
    W("## HTTP Statuses\n\n")
    W(md_table(
        ["Status", "Count"],
        [(s, c) for s, c in http_statuses.most_common()]
    ))
    W("\n")

    # ─────────────────────────────────────────────
    # PHASE 1  Stage Latency
    # ─────────────────────────────────────────────
    W("## Phase 1 – Stage Latency Root-Cause\n\n")

    if stage_buckets:
        rows = []
        for stage in ["cache", "memory", "routing", "retrieval", "rerank", "synthesis", "total"]:
            s = stats_block(stage_buckets.get(stage, []))
            rows.append([stage, s["count"], s["mean"], s["median"], s["p90"], s["p95"], s["max"]])
        W(md_table(["Stage", "N", "Mean ms", "Median ms", "P90 ms", "P95 ms", "Max ms"], rows))
        W("\n")
    else:
        W("_No [StageTimers] entries found in uvicorn.log._\n\n")

    W(f"### Top {min(TOP_N, len(slowest_queries))} Slowest Queries (benchmark data)\n\n")
    rows = []
    for x in slowest_queries:
        rows.append([
            trunc(x.get("query"), 60),
            safe_int(x.get("latency_ms")),
            x.get("mode") or "-",
            "Y" if safe_bool(x.get("is_grounded")) else "N",
            safe_float(x.get("confidence") or 0, 0),
        ])
    W(md_table(["Query", "Latency ms", "Mode", "Grounded", "Conf"], rows))
    W("\n")

    if retrieval_latencies:
        r = stats_block(retrieval_latencies)
        W(f"**Retrieval sub-latency** (from log): mean={r['mean']} ms | p90={r['p90']} ms | max={r['max']} ms\n\n")

    # ─────────────────────────────────────────────
    # PHASE 2  Confidence Calibration
    # ─────────────────────────────────────────────
    W("## Phase 2 – Confidence Calibration\n\n")

    cal_rows = []
    for band in ["high (≥0.9)", "medium (0.7-0.9)", "low (<0.7)"]:
        key = band.split()[0]
        s   = conf_calibration.get(key, {})
        if s:
            cal_rows.append([band, s["count"], f"{s['grounded_pct']}%",
                             s["avg_latency_ms"], s["avg_citations"]])
    W(md_table(["Band", "Count", "Grounded%", "Avg Latency ms", "Avg Citations"], cal_rows))
    W("\n")

    W("**Confidence distribution bins:**\n\n")
    for k, v in bins.items():
        W(f"- {k}: {v}\n")
    W("\n")

    W(f"### Top {min(TOP_N, len(top_high_conf))} Highest-Confidence Queries\n\n")
    W(md_table(
        ["query_id", "Conf", "Grounded", "Mode", "Query"],
        [[x.get("query_id","?"), safe_float(x.get("confidence")), "Y" if safe_bool(x.get("is_grounded")) else "N",
          x.get("mode","?"), trunc(x.get("query",""), 60)] for x in top_high_conf]
    ))
    W("\n")

    W(f"### Top {min(TOP_N, len(top_low_conf))} Lowest-Confidence Queries\n\n")
    W(md_table(
        ["query_id", "Conf", "Grounded", "Mode", "Query"],
        [[x.get("query_id","?"), safe_float(x.get("confidence")), "Y" if safe_bool(x.get("is_grounded")) else "N",
          x.get("mode","?"), trunc(x.get("query",""), 60)] for x in top_low_conf]
    ))
    W("\n")

    # ─────────────────────────────────────────────
    # PHASE 3  Grounding Quality
    # ─────────────────────────────────────────────
    W("## Phase 3 – Grounding Quality Audit\n\n")
    labels = {
        "A_grounded_low_conf":    "A) grounded=True but conf < 0.5",
        "B_ungrounded_high_conf": "B) grounded=False but conf > 0.7",
        "C_grounded_zero_cit":    "C) grounded=True but citations = 0",
        "D_grounded_zero_papers": "D) grounded=True but papers = 0 (field missing)",
        "E_ungrounded_has_papers": "E) grounded=False but citations > 0",
    }
    for key, label in labels.items():
        rows_g = grounding_issues[key]
        W(f"**{label}** — {len(rows_g)} cases\n\n")
        if rows_g:
            W(md_table(
                ["query_id", "Conf", "Grounded", "Citations", "Mode", "Query"],
                [[x.get("query_id","?"), safe_float(x.get("confidence")), safe_bool(x.get("is_grounded")),
                  safe_int(x.get("citations_count")), x.get("mode","?"), trunc(x.get("query",""), 55)]
                 for x in rows_g[:10]]
            ))
            W("\n")
        else:
            W("_None detected._\n\n")

    # ─────────────────────────────────────────────
    # PHASE 4  Entity Support
    # ─────────────────────────────────────────────
    W("## Phase 4 – Entity Support Audit\n\n")
    if entity_events:
        W(f"- Total entity checks: {len(entity_events)}\n")
        W(f"- Failures (unsupported): {len(entity_failures)} ({pct(len(entity_failures), len(entity_events))}%)\n")
        W(f"- Successes: {len(entity_events) - len(entity_failures)}\n\n")
        W("**Failure groups:**\n\n")
        for grp, items in entity_failure_groups.items():
            W(f"- `{grp}`: {len(items)}\n")
        W("\n")
        if entity_failures:
            W("**Sample entity failures:**\n\n")
            W(md_table(
                ["Query", "Special tokens", "Matched", "Missed"],
                [[e["query"][:55], str(e["special"]), str(e["matched"]), str(e["missed"])]
                 for e in entity_failures[:15]]
            ))
            W("\n")
    else:
        W("_No [ENTITY CHECK] entries in uvicorn.log._\n\n")

    # ─────────────────────────────────────────────
    # PHASE 5  Memory / Follow-up
    # ─────────────────────────────────────────────
    W("## Phase 5 – Memory / Follow-Up Audit\n\n")
    if memory_events:
        W(f"- Memory events: {len(memory_events)}\n")
        W(f"- Avg semantic similarity (top_sim): {round(statistics.mean(memory_hit_sims), 4) if memory_hit_sims else 'N/A'}\n")
        if memory_hit_sims:
            W(f"- Min top_sim: {min(memory_hit_sims):.4f}  |  Max top_sim: {max(memory_hit_sims):.4f}\n")
        W(f"- Context-dependent queries: {ctx_dep_count}\n")
        W(f"- Context-independent queries: {ctx_indep_count}\n")
        W(f"- Decomposed (multi-step) queries: {len(decompositions)}\n")
        if decompositions:
            avg_subs = statistics.mean([d["count"] for d in decompositions])
            W(f"- Avg sub-queries per decomposition: {avg_subs:.1f}\n")
        W("\n")
        if decompositions:
            W("**Sample decompositions:**\n\n")
            for d in decompositions[:5]:
                W(f"- Sub-queries ({d['count']}): {', '.join(trunc(s, 50) for s in d['sub_queries'])}\n")
            W("\n")
    else:
        W("_No [Memory] entries found in uvicorn.log._\n\n")

    # ─────────────────────────────────────────────
    # PHASE 6  Retrieval Quality
    # ─────────────────────────────────────────────
    W("## Phase 6 – Retrieval Quality Audit\n\n")
    if retrieval_events:
        all_chunks  = [e["chunks"]  for e in retrieval_events]
        all_papers  = [e["papers"]  for e in retrieval_events]
        all_ret_lat = [e["latency_s"] * 1000 for e in retrieval_events]

        W(md_table(
            ["Metric", "Mean", "Median", "Max"],
            [
                ["Chunks retrieved", round(statistics.mean(all_chunks),1), statistics.median(all_chunks), max(all_chunks)],
                ["Papers retrieved", round(statistics.mean(all_papers),1), statistics.median(all_papers), max(all_papers)],
                ["Retrieval latency ms", round(statistics.mean(all_ret_lat),0), round(statistics.median(all_ret_lat),0), round(max(all_ret_lat),0)],
            ]
        ))
        W("\n")
        W(f"- Zero-paper retrievals: {len(zero_paper_retrievals)}\n")
        W(f"- Retrieval succeeded but grounded=False: {len(ret_succeeded_ungrounded)}\n")
        W(f"- Graph expansions fired: {len(graph_expansions)}\n")
        if graph_expansions:
            avg_added = statistics.mean([g["added"] for g in graph_expansions])
            W(f"- Avg chunks added by graph: {avg_added:.1f}\n")
        if coverages:
            W(f"- Avg query-term coverage: {statistics.mean(coverages):.3f}  |  Min: {min(coverages):.3f}  |  Max: {max(coverages):.3f}\n")
        W("\n")
    else:
        W("_No [FINAL_RETRIEVAL] entries found in uvicorn.log._\n\n")

    # ─────────────────────────────────────────────
    # PHASE 7  Metadata Quality
    # ─────────────────────────────────────────────
    W("## Phase 7 – Metadata Quality Audit\n\n")
    for key, label in [
        ("grounded_missing_citations", "Grounded=True but citations=0 (non-OOD)"),
        ("empty_mode",                 "Empty / unknown mode field"),
        ("zero_response_length",       "Response length = 0"),
        ("suspicious_high_conf_fake_query", "Conf ≥0.85 on queries with fake/invented entity names"),
    ]:
        rows_m = metadata_issues[key]
        W(f"**{label}** — {len(rows_m)} cases\n\n")
        if rows_m:
            W(md_table(
                ["query_id", "Conf", "Mode", "Citations", "Query"],
                [[x.get("query_id","?"), safe_float(x.get("confidence")), x.get("mode","?"),
                  safe_int(x.get("citations_count")), trunc(x.get("query",""), 60)]
                 for x in rows_m[:8]]
            ))
            W("\n")
        else:
            W("_None detected._\n\n")

    W("**Citations by category:**\n\n")
    W(md_table(
        ["Category", "Queries", "Total citations", "Avg citations"],
        [(cat, len(cits), sum(cits), round(statistics.mean(cits), 2) if cits else 0)
         for cat, cits in sorted(cat_citations.items())]
    ))
    W("\n")

    # ─────────────────────────────────────────────
    # PHASE 8  Failure Clusters
    # ─────────────────────────────────────────────
    W("## Phase 8 – Failure Clusters\n\n")
    if clusters:
        W(md_table(
            ["Cluster", "Count", "Avg Conf", "Avg Latency ms"],
            [(k, len(v),
              round(statistics.mean([safe_float(x.get("confidence"),0) for x in v]),3) if v else 0,
              round(statistics.mean([safe_float(x.get("latency_ms"),0) for x in v]),0) if v else 0)
             for k, v in sorted(clusters.items(), key=lambda kv: len(kv[1]), reverse=True)]
        ))
        W("\n")
        for cluster_name, items in sorted(clusters.items(), key=lambda kv: len(kv[1]), reverse=True):
            if not items:
                continue
            W(f"### Cluster: `{cluster_name}` ({len(items)} queries)\n\n")
            W(md_table(
                ["query_id", "Conf", "Lat ms", "Mode", "Query"],
                [[x.get("query_id","?"), safe_float(x.get("confidence")),
                  safe_int(x.get("latency_ms")), x.get("mode","?"), trunc(x.get("query",""), 55)]
                 for x in items[:8]]
            ))
            W("\n")
    else:
        W("_No failure clusters detected._\n\n")

    # ── Uvicorn log summary ──────────────────────────────────────────────
    W("## Uvicorn Log Summary\n\n")
    W(md_table(
        ["Signal", "Count"],
        [
            ("[ROUTE] events",  route_count),
            ("[ENTITY] events", entity_count),
            ("[GROUND] events", ground_count),
            ("[GRAPH] events",  graph_count),
            ("[Memory] events", memory_count),
            ("HTTP 200 OK",     req_200),
            ("ERROR/Exception", error_count),
        ]
    ))
    W("\n")

# ─────────────────────────────────────────────
# BUILD failure_pack.md
# ─────────────────────────────────────────────

with open(FAILURE_MD, "w", encoding="utf-8") as f:
    W = f.write

    W("# Failure Pack\n\n")
    W("> Actionable failure details. Each section focuses on root causes, not counts.\n\n")

    # ── Hard failures (HTTP / timeout) ───────────────────────────────────
    W("## Hard Failures (HTTP errors & timeouts)\n\n")
    hard_fails = [x for x in data if not safe_bool(x.get("success"))]
    if hard_fails:
        W(md_table(
            ["query_id", "HTTP", "Latency ms", "Error", "Query"],
            [[x.get("query_id","?"), x.get("http_status","?"),
              safe_int(x.get("latency_ms")), str(x.get("error") or "-")[:30], trunc(x.get("query",""), 55)]
             for x in hard_fails]
        ))
        W("\n")
    else:
        W("_No hard failures._\n\n")

    # ── Top 20 slowest ────────────────────────────────────────────────────
    W(f"## Top {min(TOP_N, len(slowest_queries))} Slowest Queries\n\n")
    for x in slowest_queries:
        W(f"### [{x.get('query_id','?')}] {trunc(x.get('query',''), 90)}\n")
        W(f"- **latency:** {safe_int(x.get('latency_ms'))} ms\n")
        W(f"- **mode:** {x.get('mode','-')}  "
          f"**grounded:** {safe_bool(x.get('is_grounded'))}  "
          f"**conf:** {safe_float(x.get('confidence'))}\n")
        W(f"- **http:** {x.get('http_status','-')}  "
          f"**category:** {x.get('category','-')}\n\n")

    # ── Lowest confidence (non-OOD) ───────────────────────────────────────
    non_ood_data = [x for x in data if str(x.get("mode") or "") != "out_of_domain"
                    and safe_float(x.get("confidence")) is not None]
    low_conf_pack = sorted(non_ood_data, key=lambda x: safe_float(x.get("confidence"), 999))[:TOP_N]

    W(f"## Lowest Confidence (non-OOD, top {min(TOP_N, len(low_conf_pack))})\n\n")
    for x in low_conf_pack:
        W(f"### [{x.get('query_id','?')}] {trunc(x.get('query',''), 90)}\n")
        W(f"- **conf:** {safe_float(x.get('confidence'))}  "
          f"**grounded:** {safe_bool(x.get('is_grounded'))}  "
          f"**mode:** {x.get('mode','-')}\n")
        W(f"- **latency:** {safe_int(x.get('latency_ms'))} ms  "
          f"**citations:** {safe_int(x.get('citations_count'))}\n\n")

    # ── Grounding anomalies ───────────────────────────────────────────────
    W("## Grounding Anomalies\n\n")
    for key, label in [
        ("A_grounded_low_conf",    "Grounded=True, Conf<0.5"),
        ("B_ungrounded_high_conf", "Grounded=False, Conf>0.7"),
        ("C_grounded_zero_cit",    "Grounded=True, Citations=0"),
    ]:
        items = grounding_issues[key]
        W(f"### {label} ({len(items)} cases)\n\n")
        for x in items[:8]:
            W(f"- **[{x.get('query_id','?')}]** conf={safe_float(x.get('confidence'))} "
              f"grounded={safe_bool(x.get('is_grounded'))} mode={x.get('mode','-')} "
              f"→ _{trunc(x.get('query',''), 70)}_\n")
        W("\n")

    # ── Entity failures ───────────────────────────────────────────────────
    W("## Entity Support Failures\n\n")
    if entity_failures:
        for e in entity_failures[:20]:
            W(f"- **{e['query'][:70]}**\n")
            W(f"  special={e['special']} matched={e['matched']} missed={e['missed']}\n\n")
    else:
        W("_No entity failures found in log._\n\n")

    # ── Hallucination risk (fake entities) ────────────────────────────────
    W("## Hallucination Risk – Fake / Invented Entities\n\n")
    hal = clusters.get("hallucination_risk", [])
    if hal:
        W(md_table(
            ["query_id", "Conf", "Grounded", "Citations", "Query"],
            [[x.get("query_id","?"), safe_float(x.get("confidence")),
              "Y" if safe_bool(x.get("is_grounded")) else "N",
              safe_int(x.get("citations_count")), trunc(x.get("query",""), 60)]
             for x in hal]
        ))
        W("\n")
        W("> ⚠️  These queries reference model/benchmark names not in the training corpus. "
          "High confidence here indicates hallucination risk.\n\n")
    else:
        W("_None detected._\n\n")

    # ── Retrieval failures ────────────────────────────────────────────────
    W("## Retrieval Failures\n\n")
    W(f"- Zero-paper retrievals (from log): {len(zero_paper_retrievals)}\n")
    W(f"- Retrieved OK but grounded=False (from log): {len(ret_succeeded_ungrounded)}\n")
    if zero_paper_retrievals:
        W("\n**Zero-paper retrieval examples:**\n\n")
        for e in zero_paper_retrievals[:5]:
            W(f"- chunks={e['chunks']} papers={e['papers']} grounded={e['grounded']} lat={e['latency_s']:.2f}s\n")
    W("\n")

    # ── Latency outliers ──────────────────────────────────────────────────
    W("## Latency Outliers (>30 s)\n\n")
    lat_out = clusters.get("latency_outlier", [])
    if lat_out:
        for x in lat_out:
            W(f"- **[{x.get('query_id','?')}]** {safe_int(x.get('latency_ms'))} ms — "
              f"mode={x.get('mode','-')} conf={safe_float(x.get('confidence'))} "
              f"→ _{trunc(x.get('query',''), 65)}_\n")
        W("\n")
    else:
        W("_None detected._\n\n")

    # ── OOD queries with unexpectedly high confidence ─────────────────────
    W("## Out-of-Domain Queries with High Confidence\n\n")
    ood_hc = clusters.get("ood_high_conf", [])
    if ood_hc:
        for x in ood_hc:
            W(f"- **[{x.get('query_id','?')}]** conf={safe_float(x.get('confidence'))} "
              f"→ _{trunc(x.get('query',''), 75)}_\n")
        W("\n")
    else:
        W("_None detected._\n\n")

# ─────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────

print()
print("=" * 60)
print("AUDIT COMPLETE")
print("=" * 60)
print(f"  {SUMMARY_MD}")
print(f"  {FAILURE_MD}")
print(f"  {HEALTH_JSON}")
print("=" * 60)
print(f"\nSnapshot:")
print(f"  Total queries   : {total}")
print(f"  Successes       : {len(successes)} ({pct(len(successes),total)}%)")
print(f"  Failures        : {len(failures)} ({pct(len(failures),total)}%)")
print(f"  Grounded        : {len(grounded)} ({pct(len(grounded),total)}%)")
print(f"  Avg confidence  : {round(statistics.mean(confs),4) if confs else 'N/A'}")
print(f"  Avg latency     : {round(statistics.mean(lats),0) if lats else 'N/A'} ms")
print(f"  Failure clusters: {len(clusters)}")
if entity_failures:
    print(f"  Entity failures : {len(entity_failures)}")
if clusters.get('hallucination_risk'):
    print(f"  Hallucination ⚠️  : {len(clusters['hallucination_risk'])} fake-entity queries")
print()