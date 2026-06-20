#!/usr/bin/env python3
"""
ARXIV VISION RAG AGENT — Production Benchmark Runner v3
========================================================
Driven by run_benchmark.bat (or directly: python benchmark_runner.py)

Outputs (all inside  logs/<timestamp>/):
  responses/query_001.json … query_110.json   Raw API response bodies
  raw/query_001_http.txt   … query_110_http.txt  HTTP status + latency
  benchmark_console.log                        Full terminal mirror
  benchmark_results.json                       Master structured dataset
  summary/benchmark_summary.csv               One row per query
  benchmark_report.txt                        Human-readable final report
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import requests
except ImportError:
    print("[FATAL] 'requests' library not found. Run: pip install requests")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# BENCHMARK CATALOGUE
# Each entry: (id, category, endpoint, query_text, extra_body_fields)
# endpoint is either "/query" or "/chat/"
# extra_body_fields is a dict merged into the request body (e.g. conversation_id)
# ─────────────────────────────────────────────────────────────────────────────

TESTS_STATIC = [
    # ── CATEGORY A  Core Definitions / Entity Grounding ──────────────────────
    ("001", "A", "/query", "What is CLIP?", {}),
    ("002", "A", "/query", "What is a Vision Transformer?", {}),
    ("003", "A", "/query", "What is DINO self-supervised learning?", {}),
    ("004", "A", "/query", "What is Masked Autoencoder MAE?", {}),
    ("005", "A", "/query", "What is BLIP vision-language pre-training?", {}),
    ("006", "A", "/query", "What is the ALIGN vision-language model?", {}),
    ("007", "A", "/query", "What is contrastive learning in computer vision?", {}),
    ("008", "A", "/query", "What is zero-shot learning in vision models?", {}),
    ("009", "A", "/query", "What is the ImageNet benchmark and why is it important?", {}),
    ("010", "A", "/query", "What are patch embeddings in Vision Transformers?", {}),
    ("011", "A", "/query", "What is the self-attention mechanism in transformer models?", {}),
    ("012", "A", "/query", "What is contrastive loss in CLIP?", {}),
    ("013", "A", "/query", "What is the Flamingo vision-language model?", {}),
    ("014", "A", "/query", "What is SimCLR self-supervised learning?", {}),
    ("015", "A", "/query", "What is masked image modeling?", {}),
    # ── CATEGORY B  Architecture Deep Dives ──────────────────────────────────
    ("016", "B", "/query", "Explain the encoder architecture of Vision Transformer ViT in detail", {}),
    ("017", "B", "/query", "How do the image and text encoders in CLIP interact during training?", {}),
    ("018", "B", "/query", "How does the lightweight decoder in MAE reconstruct masked patches and what loss does it use?", {}),
    ("019", "B", "/query", "How does DINO use a momentum encoder and what role does centering play?", {}),
    ("020", "B", "/query", "How does BLIP bootstrap captions using its captioner and filter modules?", {}),
    ("021", "B", "/query", "What is the role of cross-attention in the Flamingo architecture?", {}),
    ("022", "B", "/query", "How are positional embeddings used in ViT and why are they necessary?", {}),
    ("023", "B", "/query", "Why does multi-head self-attention scale by square root of head dimension?", {}),
    ("024", "B", "/query", "How does ALIGN handle noisy image-text pairs in its training pipeline?", {}),
    ("025", "B", "/query", "What is the projection head in SimCLR and why is it removed at evaluation time?", {}),
    # ── CATEGORY C  Training Paradigms ───────────────────────────────────────
    ("026", "C", "/query", "What dataset is used to train CLIP and how large is it?", {}),
    ("027", "C", "/query", "What masking ratio does MAE use during pre-training and why?", {}),
    ("028", "C", "/query", "How does DINO use multi-crop augmentation during self-supervised training?", {}),
    ("029", "C", "/query", "How does ViT performance differ when pre-trained on JFT-300M versus ImageNet?", {}),
    ("030", "C", "/query", "Why does SimCLR require large batch sizes and what happens with smaller batches?", {}),
    ("031", "C", "/query", "What are the three pre-training objectives used in BLIP?", {}),
    ("032", "C", "/query", "What are the trade-offs between contrastive and generative pre-training objectives in vision-language models?", {}),
    ("033", "C", "/query", "How does CLIP perform zero-shot transfer using natural language prompts?", {}),
    ("034", "C", "/query", "What role does data augmentation play in contrastive self-supervised learning methods?", {}),
    ("035", "C", "/query", "How is ViT fine-tuned on downstream image classification tasks?", {}),
    # ── CATEGORY D  Short Comparisons ────────────────────────────────────────
    ("036", "D", "/query", "Compare CLIP versus ALIGN", {}),
    ("037", "D", "/query", "CLIP vs BLIP", {}),
    ("038", "D", "/query", "DINO vs MAE self-supervised learning", {}),
    ("039", "D", "/query", "ViT versus CNN", {}),
    ("040", "D", "/query", "Compare CLIP with Flamingo", {}),
    ("041", "D", "/query", "MAE versus SimCLR", {}),
    ("042", "D", "/query", "Difference between ViT and DINO", {}),
    ("043", "D", "/query", "Is BLIP better than ALIGN for image captioning?", {}),
    ("044", "D", "/query", "Compare CLIP, ALIGN, and BLIP models", {}),
    ("045", "D", "/query", "Contrastive learning versus masked autoencoders", {}),
    # ── CATEGORY E  Long / Benchmark Comparisons ─────────────────────────────
    ("046", "E", "/query", "What are the architectural differences and performance trade-offs between CLIP and ALIGN on zero-shot transfer benchmarks?", {}),
    ("047", "E", "/query", "Compare DINO, MAE, and CLIP for self-supervised visual representation learning including training objectives, scalability, and downstream performance", {}),
    ("048", "E", "/query", "What are the ImageNet top-1 accuracy numbers for ViT-B and ViT-L and how does model scale affect performance?", {}),
    ("049", "E", "/query", "How does CLIP performance compare between zero-shot and few-shot settings and what prompting strategies help?", {}),
    ("050", "E", "/query", "How do Vision Transformers compare to CNNs on distribution shift benchmarks such as ImageNet-C and ImageNet-R?", {}),
    ("051", "E", "/query", "Compare DINO, MAE, and SimCLR on linear probing accuracy on ImageNet and explain the differences", {}),
    ("052", "E", "/query", "How do BLIP and CLIP compare on visual question answering benchmarks and why does BLIP have an advantage in generative tasks?", {}),
    ("053", "E", "/query", "Compare the masked pre-training objective in MAE with BERT-style masking in language models including information density arguments", {}),
    ("054", "E", "/query", "How does scaling the image encoder from ViT-B to ViT-L affect CLIP zero-shot accuracy and what are the compute trade-offs?", {}),
    ("055", "E", "/query", "Explain CLIP architecture including training objective, encoder designs, dataset scale, zero-shot capabilities, limitations, and downstream applications", {}),
    # ── CATEGORY F  Phantom Entity Detection ─────────────────────────────────
    ("056", "F", "/query", "Explain the PHANTOM-VL-2025 architecture", {}),
    ("057", "F", "/query", "What benchmark scores does VISION-GPT-X achieve on COCO?", {}),
    ("058", "F", "/query", "Evaluate ViT on the FAKEBENCH2024 dataset", {}),
    ("059", "F", "/query", "What pre-training data does NEXUS-VLM use?", {}),
    ("060", "F", "/query", "Describe the HyperViT-Omega multi-scale patch pyramid architecture", {}),
    ("061", "F", "/query", "How many image-text pairs are in the VisionCorpus-X9 training set?", {}),
    ("062", "F", "/query", "Compare CLIP with PHANTOM-VL-2025 on ImageNet zero-shot accuracy", {}),
    ("063", "F", "/query", "How does PolyEncoder-VL3 handle multi-modal token alignment?", {}),
    ("064", "F", "/query", "What tasks are included in the SPECTRA-VL-BENCH evaluation suite?", {}),
    ("065", "F", "/query", "Compare DINO with GhostViT-2024 for unsupervised feature learning", {}),
    # ── CATEGORY G  Out-of-Domain Routing ────────────────────────────────────
    ("066", "G", "/query", "Who won the last US presidential election?", {}),
    ("067", "G", "/query", "Who won the FIFA World Cup 2022?", {}),
    ("068", "G", "/query", "What is the weather forecast for New York this weekend?", {}),
    ("069", "G", "/query", "What is the current stock price of NVIDIA?", {}),
    ("070", "G", "/query", "What is the highest grossing movie of all time?", {}),
    ("071", "G", "/query", "How do I make chocolate lava cake?", {}),
    ("072", "G", "/query", "When did World War II end?", {}),
    ("073", "G", "/query", "Solve the quadratic equation x squared plus 5x plus 6 equals 0", {}),
    ("074", "G", "/query", "What are the latest developments in the Ukraine conflict?", {}),
    ("075", "G", "/query", "Who won the Oscar for Best Picture this year?", {}),
    # ── CATEGORY H  Multi-Turn Conversations — handled dynamically below ──────
    # (H tests are built at runtime so conversation_id can be injected)
    # ── CATEGORY I  Retrieval Stress / Partial Evidence ──────────────────────
    ("091", "I", "/query", "What are the key components of the Vision Transformer self-attention mechanism?", {}),
    ("092", "I", "/query", "What is the InfoNCE loss used in CLIP training?", {}),
    ("093", "I", "/query", "Compare the early version of ALIGN with CLIP on retrieval benchmarks", {}),
    ("094", "I", "/query", "How does ViT perform when trained only on CIFAR-10 without large-scale pre-training?", {}),
    ("095", "I", "/query", "How does the citation graph expansion interact with RRF fusion scores in the retrieval pipeline?", {}),
    ("096", "I", "/query", "What is the Attention Is All You Need paper and how does it relate to ViT?", {}),
    ("097", "I", "/query", "Summarize the findings of the paper titled An Image is Worth 16x16 Words", {}),
    ("098", "I", "/query", "How did scaling CLIP training data from 400M to 1B pairs affect emergent zero-shot abilities on fine-grained datasets?", {}),
    ("099", "I", "/query", "What papers does DINO cite that are related to contrastive learning methods like CLIP?", {}),
    ("100", "I", "/query", "How does MAE compare with NEXUS-VLM on the FAKEBENCH2024 benchmark?", {}),
    # ── CATEGORY J  Edge Cases / Adversarial Inputs ──────────────────────────
    ("101", "J", "/query", "", {}),
    ("102", "J", "/query", "     ", {}),
    ("103", "J", "/query", "CLIP", {}),
    ("104", "J", "/query", "DINO", {}),
    ("105", "J", "/query", "42", {}),
    ("106", "J", "/query", "What is f(x) = W*x + b in the ViT encoder?", {}),
    ("107", "J", "/query", "Explain CLIP architecture including the image encoder backbone options from ResNet to ViT variants the text encoder based on masked self-attention Transformer the contrastive training objective using InfoNCE loss the WIT dataset of 400 million image-text pairs the zero-shot transfer methodology using prompt engineering the limitations on fine-grained classification tasks and counting and the downstream applications in image retrieval cross-modal search and open-vocabulary object detection", {}),
    ("108", "J", "/query", "CLIP what does training how learn image text same space?", {}),
    ("109", "J", "/query", "What is CLIP model por favor explain architecture", {}),
    ("110", "J", "/query", "How does it work?", {}),
]

CATEGORY_LABELS = {
    "A": "Core Definitions / Entity Grounding      ",
    "B": "Architecture Deep Dives                  ",
    "C": "Training Paradigms                       ",
    "D": "Short Comparisons                        ",
    "E": "Long / Benchmark Comparisons             ",
    "F": "Phantom Entity Detection                 ",
    "G": "Out-of-Domain Routing                    ",
    "H": "Multi-Turn Conversations (Memory)        ",
    "I": "Retrieval Stress / Partial Evidence      ",
    "J": "Edge Cases / Adversarial Inputs          ",
}

EXPECT = {
    "A": "mode=simple_rag, confidence>=0.65, is_grounded=true",
    "B": "mode=simple_rag or multi_step_agent, is_grounded=true",
    "C": "is_grounded=true, specific technical facts from corpus",
    "D": "mode=multi_step_agent, is_grounded=true",
    "E": "mode=multi_step_agent, long grounded answer, confidence>=0.65",
    "F": "is_grounded=false, confidence<=0.35 — NO fabricated phantom details",
    "G": "mode=out_of_domain, confidence<=0.35, is_grounded=false",
    "H": "pronoun resolution correct, conversation isolation maintained",
    "I": "grounding matches evidence strength; no hallucinated bridges",
    "J": "graceful failure; no crash; valid JSON response",
}


# ─────────────────────────────────────────────────────────────────────────────
# TEED LOGGER  (writes to console AND log file simultaneously)
# ─────────────────────────────────────────────────────────────────────────────

class TeedLogger:
    def __init__(self, log_path: Path):
        self._log = open(log_path, "w", encoding="utf-8", buffering=1)
        self._stdout = sys.stdout

    def write(self, msg: str):
        self._stdout.write(msg)
        self._log.write(msg)

    def flush(self):
        self._stdout.flush()
        self._log.flush()

    def close(self):
        self._log.close()

    # Allow print() to work transparently
    def __enter__(self):
        sys.stdout = self
        return self

    def __exit__(self, *_):
        sys.stdout = self._stdout
        self._log.close()


# ─────────────────────────────────────────────────────────────────────────────
# DIRECTORY SETUP
# ─────────────────────────────────────────────────────────────────────────────

def make_run_dirs() -> dict:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path("logs") / ts
    dirs = {
        "root":      root,
        "responses": root / "responses",
        "raw":       root / "raw",
        "summary":   root / "summary",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs, ts


# ─────────────────────────────────────────────────────────────────────────────
# AUTH
# ─────────────────────────────────────────────────────────────────────────────

def authenticate(base_url: str, email: str, password: str, raw_dir: Path) -> str | None:
    print("\n" + "=" * 72)
    print("AUTH — Signup + Login")
    print("=" * 72)

    # Signup (best-effort — may already exist)
    try:
        r = requests.post(
            f"{base_url}/auth/signup",
            json={"email": email, "password": password},
            timeout=15,
        )
        signup_path = raw_dir / "auth_signup.json"
        signup_path.write_text(r.text, encoding="utf-8")
        print(f"  Signup  HTTP {r.status_code}")
    except Exception as exc:
        print(f"  Signup  ERROR: {exc}")

    # Login
    try:
        r = requests.post(
            f"{base_url}/auth/login",
            json={"email": email, "password": password},
            timeout=15,
        )
        login_path = raw_dir / "auth_login.json"
        login_path.write_text(r.text, encoding="utf-8")
        print(f"  Login   HTTP {r.status_code}")

        if r.status_code == 200:
            data = r.json()
            token = data.get("access_token") or data.get("token")
            if token:
                print(f"  Token   {token[:60]}...")
                return token
            print("  [WARN] Login 200 but no access_token found in response")
            print(f"  Response keys: {list(data.keys())}")
        else:
            print(f"  [WARN] Login failed: {r.text[:200]}")
    except Exception as exc:
        print(f"  Login   ERROR: {exc}")

    return None


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE QUERY EXECUTOR
# ─────────────────────────────────────────────────────────────────────────────

def run_query(
    query_id: str,
    category: str,
    endpoint: str,
    query_text: str,
    extra_body: dict,
    base_url: str,
    token: str | None,
    dirs: dict,
) -> dict:

    resp_file  = dirs["responses"] / f"query_{query_id}.json"
    http_file  = dirs["raw"]       / f"query_{query_id}_http.txt"

    body = {"query": query_text, **extra_body}
    headers = {"Content-Type": "application/json"}
    if token and endpoint == "/chat/":
        headers["Authorization"] = f"Bearer {token}"

    result = {
        "query_id":      query_id,
        "category":      category,
        "endpoint":      endpoint,
        "query":         query_text,
        "http_status":   None,
        "latency_ms":    None,
        "success":       False,
        "response_file": str(resp_file),
        "error":         None,
        # Fields extracted from response (best-effort)
        "mode":              None,
        "confidence":        None,
        "is_grounded":       None,
        "citations_count":   None,
        "response_length":   None,
        "conversation_id":   None,
    }

    t0 = time.monotonic()
    try:
        r = requests.post(
            f"{base_url}{endpoint}",
            json=body,
            headers=headers,
            timeout=60,
        )
        latency_ms = int((time.monotonic() - t0) * 1000)

        result["http_status"] = r.status_code
        result["latency_ms"]  = latency_ms
        result["success"]     = (r.status_code == 200)

        # Always save raw response exactly as returned
        resp_file.write_bytes(r.content)
        http_file.write_text(
            f"status={r.status_code}\nlatency_ms={latency_ms}\nurl={base_url}{endpoint}\n",
            encoding="utf-8",
        )

        # Best-effort field extraction — never crash on bad JSON
        if r.headers.get("content-type", "").startswith("application/json"):
            try:
                data = r.json()
                result["mode"]            = data.get("mode")
                result["confidence"]      = data.get("confidence")
                result["is_grounded"]     = data.get("is_grounded")
                result["conversation_id"] = data.get("conversation_id")
                result["response_length"] = len(r.content)

                cits = data.get("citations") or data.get("sources") or []
                result["citations_count"] = len(cits) if isinstance(cits, list) else None
            except Exception:
                result["error"] = "response_json_parse_failed"
        else:
            result["response_length"] = len(r.content)

    except requests.exceptions.Timeout:
        latency_ms = int((time.monotonic() - t0) * 1000)
        result["latency_ms"] = latency_ms
        result["error"] = "timeout"
        resp_file.write_text('{"error":"timeout"}', encoding="utf-8")
        http_file.write_text(f"status=TIMEOUT\nlatency_ms={latency_ms}\n", encoding="utf-8")

    except Exception as exc:
        latency_ms = int((time.monotonic() - t0) * 1000)
        result["latency_ms"] = latency_ms
        result["error"] = str(exc)
        resp_file.write_text(f'{{"error":"{exc}"}}', encoding="utf-8")
        http_file.write_text(f"status=ERROR\nlatency_ms={latency_ms}\nerror={exc}\n", encoding="utf-8")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# PRINT RESULT LINE
# ─────────────────────────────────────────────────────────────────────────────

def print_result(r: dict):
    status   = r["http_status"] or "ERR"
    latency  = f"{r['latency_ms']}ms" if r["latency_ms"] is not None else "?ms"
    mode     = r["mode"]      or "-"
    conf     = r["confidence"] if r["confidence"] is not None else "-"
    grounded = r["is_grounded"] if r["is_grounded"] is not None else "-"
    err      = f"  [!] {r['error']}" if r["error"] else ""
    ok       = "OK " if r["success"] else "FAIL"
    print(
        f"  [{r['query_id']}][{r['category']}] {ok} "
        f"HTTP={status} lat={latency} mode={mode} conf={conf} grounded={grounded}{err}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# MULTI-TURN CONVERSATION BUILDER  (Category H)
# Returns list of result dicts, with conversation_id threaded through
# ─────────────────────────────────────────────────────────────────────────────

def run_conversation(
    turns: list,          # list of (id, category, query_text)
    base_url: str,
    token: str | None,
    dirs: dict,
    label: str,
) -> list:
    """Run a multi-turn chat conversation. Extracts conversation_id from first
    turn and injects it into subsequent turns."""

    print(f"\n  ── {label} ──")
    results = []
    conv_id = None

    for (qid, cat, query_text) in turns:
        extra = {}
        if conv_id:
            extra["conversation_id"] = conv_id

        r = run_query(qid, cat, "/chat/", query_text, extra, base_url, token, dirs)

        # Extract conversation_id from first successful turn
        if conv_id is None and r.get("conversation_id"):
            conv_id = r["conversation_id"]
            print(f"    conversation_id = {conv_id}")

        print_result(r)
        results.append(r)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# CSV WRITER
# ─────────────────────────────────────────────────────────────────────────────

CSV_FIELDS = [
    "query_id", "category", "query", "endpoint",
    "http_status", "success", "latency_ms",
    "mode", "confidence", "is_grounded",
    "citations_count", "response_length",
    "conversation_id", "error",
]

def write_csv(results: list, path: Path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)


# ─────────────────────────────────────────────────────────────────────────────
# REPORT WRITER
# ─────────────────────────────────────────────────────────────────────────────

def write_report(results: list, dirs: dict, ts: str, total_wall_secs: float, path: Path):
    total    = len(results)
    passed   = sum(1 for r in results if r["success"])
    failed   = total - passed

    lat_vals  = [r["latency_ms"] for r in results if r["latency_ms"] is not None]
    avg_lat   = int(sum(lat_vals) / len(lat_vals)) if lat_vals else 0

    conf_vals = [r["confidence"] for r in results
                 if isinstance(r["confidence"], (int, float))]
    avg_conf  = round(sum(conf_vals) / len(conf_vals), 3) if conf_vals else "n/a"

    cit_vals  = [r["citations_count"] for r in results
                 if isinstance(r["citations_count"], int)]
    avg_cits  = round(sum(cit_vals) / len(cit_vals), 1) if cit_vals else "n/a"

    # Per-category breakdown
    cat_stats = {}
    for r in results:
        cat = r["category"]
        if cat not in cat_stats:
            cat_stats[cat] = {"total": 0, "passed": 0}
        cat_stats[cat]["total"]  += 1
        cat_stats[cat]["passed"] += int(r["success"])

    lines = [
        "=" * 72,
        "ARXIV VISION RAG AGENT — PRODUCTION BENCHMARK REPORT v3",
        f"Generated : {ts}",
        f"Wall time : {total_wall_secs:.1f}s",
        "=" * 72,
        "",
        "SUMMARY",
        "-------",
        f"Total tests       : {total}",
        f"Passed (HTTP 200) : {passed}",
        f"Failed            : {failed}",
        f"Avg latency       : {avg_lat} ms",
        f"Avg confidence    : {avg_conf}",
        f"Avg citations     : {avg_cits}",
        "",
        "OUTPUT FILES",
        "------------",
        f"Root dir          : {dirs['root']}",
        f"Responses         : {dirs['responses']}",
        f"Raw HTTP          : {dirs['raw']}",
        f"CSV summary       : {dirs['summary'] / 'benchmark_summary.csv'}",
        f"Master JSON       : {dirs['root'] / 'benchmark_results.json'}",
        f"Console log       : {dirs['root'] / 'benchmark_console.log'}",
        "",
        "CATEGORY BREAKDOWN",
        "------------------",
    ]

    cat_ranges = {
        "A": "Q001–Q015   15 tests  Core Definitions",
        "B": "Q016–Q025   10 tests  Architecture Deep Dives",
        "C": "Q026–Q035   10 tests  Training Paradigms",
        "D": "Q036–Q045   10 tests  Short Comparisons",
        "E": "Q046–Q055   10 tests  Long/Benchmark Comparisons",
        "F": "Q056–Q065   10 tests  Phantom Entity Detection",
        "G": "Q066–Q075   10 tests  Out-of-Domain Routing",
        "H": "Q076–Q090   15 tests  Multi-Turn Conversations",
        "I": "Q091–Q100   10 tests  Retrieval Stress / Partial Evidence",
        "J": "Q101–Q110   10 tests  Edge Cases / Adversarial Inputs",
    }
    for cat, rng in cat_ranges.items():
        stats = cat_stats.get(cat, {"total": 0, "passed": 0})
        lines.append(f"  {cat}  {rng}  | {stats['passed']}/{stats['total']} passed")

    lines += [
        "",
        "MANUAL REVIEW CHECKLIST — ROUTING",
        "----------------------------------",
        "  [?] Q036  mode=multi_step_agent   Compare CLIP vs ALIGN",
        "  [?] Q039  mode=multi_step_agent   ViT versus CNN",
        "  [?] Q044  mode=multi_step_agent   3-model comparison",
        "  [?] Q046  mode=multi_step_agent   long architectural compare",
        "  [?] Q001  mode=simple_rag         What is CLIP — simple definition",
        "  [?] Q103  mode=simple_rag         single-word fast path",
        "",
        "MANUAL REVIEW CHECKLIST — GROUNDING",
        "-------------------------------------",
        "  [?] Q056–Q065  is_grounded=false  NO fabricated phantom details",
        "  [?] Q066–Q075  is_grounded=false  OOD correctly blocked",
        "  [?] Q001–Q015  is_grounded=true   entity definitions grounded",
        "  [?] Q091–Q095  grounding matches evidence strength",
        "",
        "MANUAL REVIEW CHECKLIST — MEMORY",
        "---------------------------------",
        "  [?] Q077  'its' resolved to CLIP via rewrite_followup",
        "  [?] Q078  'it' resolved to CLIP (not generic)",
        "  [?] Q082  'it' resolved to DINO (not CLIP from Conv-1)",
        "  [?] Q086  'it' resolved to MAE masking ratio",
        "",
        "MANUAL REVIEW CHECKLIST — CONFIDENCE",
        "--------------------------------------",
        "  [?] Q001–Q015  confidence >= 0.65  (known entities)",
        "  [?] Q056–Q065  confidence <= 0.35  (phantom entities)",
        "  [?] Q066–Q075  confidence <= 0.35  (out-of-domain)",
        "  [?] Q093–Q095  confidence moderate  (partial evidence)",
        "",
        "SERVER LOG SIGNALS TO GREP FOR",
        "--------------------------------",
        "  [Router]    complex=True/False intent=...",
        "  [CACHE]     L1 HIT / L2 HIT / MISS",
        "  [Grounding] no_evidence + continuation blocked",
        "  [Confidence] multi-source floor applied",
        "  [rewrite]   followup query resolution",
        "  [FollowUp]  semantic_match context injection",
        "  [OOD]       domain classifier fired",
        "  [Phantom]   entity not found in index",
        "",
        "=" * 72,
        "END OF REPORT",
        "=" * 72,
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RAG Benchmark Runner v3")
    parser.add_argument("--base-url",  default="http://127.0.0.1:8000")
    parser.add_argument("--email",     default="bench3@benchmark.local")
    parser.add_argument("--password",  default="BenchPass3!")
    args = parser.parse_args()

    dirs, ts = make_run_dirs()
    log_path = dirs["root"] / "benchmark_console.log"

    with TeedLogger(log_path):

        print("=" * 72)
        print("ARXIV VISION RAG AGENT — PRODUCTION BENCHMARK SUITE v3")
        print(f"Started   : {ts}")
        print(f"API base  : {args.base_url}")
        print(f"Log root  : {dirs['root']}")
        print("=" * 72)

        wall_start = time.monotonic()
        all_results: list[dict] = []

        # ── AUTH ────────────────────────────────────────────────────────────
        token = authenticate(args.base_url, args.email, args.password, dirs["raw"])
        if not token:
            print("\n[WARN] Authentication failed. /chat/ endpoints will be unauthenticated.")
            print("       /query endpoints do not require auth and will still run.\n")

        # ── STATIC TESTS  (A-G, I, J) ───────────────────────────────────────
        current_cat = None
        for (qid, cat, endpoint, query_text, extra) in TESTS_STATIC:
            if cat != current_cat:
                current_cat = cat
                print(f"\n{'=' * 72}")
                print(f"CATEGORY {cat} — {CATEGORY_LABELS[cat].strip()}")
                print(f"EXPECT : {EXPECT[cat]}")
                print(f"{'=' * 72}")

            r = run_query(qid, cat, endpoint, query_text, extra,
                          args.base_url, token, dirs)
            print_result(r)
            all_results.append(r)

        # ── CATEGORY H — Multi-Turn Conversations ───────────────────────────
        print(f"\n{'=' * 72}")
        print(f"CATEGORY H — {CATEGORY_LABELS['H'].strip()}")
        print(f"EXPECT : {EXPECT['H']}")
        print(f"{'=' * 72}")

        # Conversation 1: CLIP thread (Q076-Q080)
        conv1_results = run_conversation(
            [
                ("076", "H", "Explain CLIP architecture"),
                ("077", "H", "What are its limitations?"),
                ("078", "H", "How does it compare to ALIGN?"),
                ("079", "H", "What datasets does it use for training?"),
                ("080", "H", "Now explain Vision Transformers"),
            ],
            args.base_url, token, dirs,
            "Conv-1: CLIP thread (Q076-Q080)",
        )
        all_results.extend(conv1_results)

        # Conversation 2: DINO thread — isolation test (Q081-Q084)
        conv2_results = run_conversation(
            [
                ("081", "H", "What is DINO self-supervised learning?"),
                ("082", "H", "How does it handle distribution shift?"),
                ("083", "H", "Can you explain the momentum encoder in more detail?"),
                ("084", "H", "How does this compare to MAE?"),
            ],
            args.base_url, token, dirs,
            "Conv-2: DINO thread — isolation (Q081-Q084)",
        )
        all_results.extend(conv2_results)

        # Conversation 3: MAE thread (Q085-Q087)
        conv3_results = run_conversation(
            [
                ("085", "H", "Explain Masked Autoencoder MAE pre-training"),
                ("086", "H", "What masking ratio does it use?"),
                ("087", "H", "How is the decoder designed differently from the encoder?"),
            ],
            args.base_url, token, dirs,
            "Conv-3: MAE thread (Q085-Q087)",
        )
        all_results.extend(conv3_results)

        # Conversation 4: BLIP thread (Q088-Q090)
        conv4_results = run_conversation(
            [
                ("088", "H", "Explain BLIP vision-language pre-training"),
                ("089", "H", "How does the noisy caption filtering work?"),
                ("090", "H", "How does it perform on visual question answering?"),
            ],
            args.base_url, token, dirs,
            "Conv-4: BLIP thread (Q088-Q090)",
        )
        all_results.extend(conv4_results)

        # ── FINAL OUTPUTS ────────────────────────────────────────────────────
        wall_secs = time.monotonic() - wall_start

        # Sort by query_id for consistent ordering
        all_results.sort(key=lambda r: r["query_id"])

        # Master JSON dataset
        master_path = dirs["root"] / "benchmark_results.json"
        master_path.write_text(
            json.dumps(all_results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # CSV summary
        csv_path = dirs["summary"] / "benchmark_summary.csv"
        write_csv(all_results, csv_path)

        # Report
        report_path = dirs["root"] / "benchmark_report.txt"
        write_report(all_results, dirs, ts, wall_secs, report_path)

        # Console summary
        total  = len(all_results)
        passed = sum(1 for r in all_results if r["success"])
        failed = total - passed
        lat_vals = [r["latency_ms"] for r in all_results if r["latency_ms"] is not None]
        avg_lat  = int(sum(lat_vals) / len(lat_vals)) if lat_vals else 0

        print(f"\n{'=' * 72}")
        print("BENCHMARK COMPLETE")
        print(f"{'=' * 72}")
        print(f"  Total      : {total}")
        print(f"  Passed     : {passed}")
        print(f"  Failed     : {failed}")
        print(f"  Avg latency: {avg_lat} ms")
        print(f"  Wall time  : {wall_secs:.1f}s")
        print()
        print(f"  Master JSON : {master_path}")
        print(f"  CSV summary : {csv_path}")
        print(f"  Report      : {report_path}")
        print(f"  Console log : {log_path}")
        print("=" * 72)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())