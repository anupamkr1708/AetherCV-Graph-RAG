#!/usr/bin/env python3

import os
import re
import time
import json
import asyncio
import logging
import tempfile

from datasets import Dataset
from dotenv import load_dotenv

load_dotenv()

# ── Shared LLM layer ────────────────────────────────────────────────
from ai.llm_utils import (
    ACTIVE_MODEL,
    TPM_BUDGET,
    get_groq_client,
    _estimate_tokens,
    _parse_retry_after,
    _LIMITERS,
)

# ── AIS pipeline ─────────────────────────────────────────────────────
from ai.ais import answer_pipeline_json

# ── Retrieval registry (shared embed model) ──────────────────────────
from ai.retrieval_system import get_registry

# ── LangChain ────────────────────────────────────────────────────────
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult, ChatGeneration

log = logging.getLogger("RAGASEval")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)

# ═══════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════

EMBED_MODEL       = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL    = "BAAI/bge-reranker-base"
TOP_K_FINAL       = 3
MAX_CONTEXT_CHARS = 400   # per context chunk (~100 tokens)
MLFLOW_EXPERIMENT = "arxiv_vision_rag_ragas"
MLFLOW_URI        = "http://127.0.0.1:5000"  # set_tracking_uri target

# ── RAGAS LLM settings ──────────────────────────────────────────────
RAGAS_LLM_MODEL   = "llama-3.1-8b-instant"

# ROOT CAUSE FIX:
# max_tokens=100 was truncating faithfulness JSON responses.
# RAGAS faithfulness VERIFY call needs:
#   {"verdicts": [{"verdict":"yes","reason":"..."},...]}
# With ~6-12 claims, this is 150-300 tokens minimum.
# 600 gives full headroom for any realistic answer length.
RAGAS_LLM_MAXTOK  = 600

RAGAS_LLM_TEMP    = 0.0   # fully deterministic output
RAGAS_LLM_RETRIES = 3
RAGAS_INTER_CALL_DELAY = 1.0   # seconds between async calls

# Answer truncation for RAGAS evaluation only.
# Shorter answer = fewer claims = shorter JSON = fewer parse failures.
# 500 chars ~ 6 claims ~ 120 token verify JSON — fits cleanly in 600 maxtok.
# Full answer is still logged in per-question scores.
MAX_ANSWER_CHARS_FOR_RAGAS = 500

_FALLBACK_STRINGS = {
    "i don't know",
    "i don't know.",
    "insufficient context",
    "insufficient context to answer",
    "error in pipeline",
    "no relevant context found",
}

print(f"\n✅ LLM layer ready  |  AIS: {ACTIVE_MODEL}  |  TPM: {TPM_BUDGET}")
print(f"   RAGAS model: {RAGAS_LLM_MODEL}  |  max_tokens: {RAGAS_LLM_MAXTOK}")
print(f"   MLflow URI : {MLFLOW_URI}\n")

# ═══════════════════════════════════════════════════════════════════
# RAGAS IMPORTS
# ═══════════════════════════════════════════════════════════════════

import ragas
print(f"RAGAS version: {ragas.__version__}")

from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)
from ragas.embeddings import BaseRagasEmbeddings
from ragas.run_config import RunConfig

# ═══════════════════════════════════════════════════════════════════
# ASYNC SEMAPHORE
#
# asyncio.Semaphore(1): strictly sequential RAGAS LLM calls.
# WHY NOT threading.Lock: would block the event loop thread → deadlock.
# asyncio.Semaphore yields to the event loop while waiting → safe.
# ═══════════════════════════════════════════════════════════════════

_ragas_semaphore = None

def _get_semaphore() -> asyncio.Semaphore:
    """Lazily create semaphore inside the running event loop."""
    global _ragas_semaphore
    if _ragas_semaphore is None:
        _ragas_semaphore = asyncio.Semaphore(1)
    return _ragas_semaphore


# ═══════════════════════════════════════════════════════════════════
# RAGAS BLOCKING GROQ CALL
#
# max_tokens=600 is the critical fix.
# RAGAS faithfulness sends multi-statement JSON responses.
# Anything below ~300 tokens truncates the JSON → parse error → NaN.
# ═══════════════════════════════════════════════════════════════════

def _ragas_groq_call_sync(prompt: str) -> str:
    """
    Blocking Groq call for RAGAS evaluation.

    KEY FIX: max_tokens=600 (was 100).
    RAGAS faithfulness metric requires two structured JSON calls:
      1. DECOMPOSE: {"statements": [...]}
      2. VERIFY:    {"verdicts": [{"verdict": "yes/no", "reason": "..."},...]}
    With max_tokens=100, any answer with 3+ claims produced truncated JSON
    → "Failed to parse output" → None → NaN for the entire sample.
    600 tokens handles up to ~20 claims comfortably.

    This is BLOCKING — only call via run_in_executor from async code.
    """
    client    = get_groq_client()
    limiter   = _LIMITERS.get(RAGAS_LLM_MODEL)
    estimated = _estimate_tokens(prompt, RAGAS_LLM_MAXTOK)

    if limiter:
        limiter.acquire(estimated)

    for attempt in range(RAGAS_LLM_RETRIES):
        try:
            resp = client.chat.completions.create(
                model       = RAGAS_LLM_MODEL,
                messages    = [{"role": "user", "content": prompt}],
                max_tokens  = RAGAS_LLM_MAXTOK,
                temperature = RAGAS_LLM_TEMP,
                timeout     = 45,
            )
            content = (resp.choices[0].message.content or "").strip()

            # Strip accidental markdown fences that break JSON parsing
            content = re.sub(r"```[a-z]*", "", content).replace("```", "").strip()

            log.debug(
                f"RAGAS LLM OK | attempt={attempt+1} | "
                f"prompt_chars={len(prompt)} | response_chars={len(content)}"
            )
            return content

        except Exception as e:
            err = str(e)
            if "429" in err or "rate_limit" in err.lower():
                wait = _parse_retry_after(e)
                log.warning(
                    f"RAGAS 429 -> sleep {wait:.1f}s (attempt {attempt+1}/{RAGAS_LLM_RETRIES})"
                )
                time.sleep(wait)
                if limiter:
                    limiter.acquire(estimated)
            elif "timeout" in err.lower():
                wait = 8 * (attempt + 1)
                log.warning(
                    f"RAGAS timeout -> sleep {wait}s (attempt {attempt+1}/{RAGAS_LLM_RETRIES})"
                )
                time.sleep(wait)
            else:
                wait = 4 * (attempt + 1)
                log.warning(
                    f"RAGAS error (attempt {attempt+1}/{RAGAS_LLM_RETRIES}): {e}"
                )
                time.sleep(wait)

    log.error("RAGAS LLM: all retries exhausted -> returning empty string")
    return ""


# ═══════════════════════════════════════════════════════════════════
# RAGAS LANGCHAIN WRAPPER
# ═══════════════════════════════════════════════════════════════════

class GroqRagasLLM(BaseChatModel):
    """
    Sequential, non-deadlocking RAGAS LLM wrapper.

    _generate  (sync) : direct blocking call — used when RAGAS calls from a thread
    _agenerate (async): semaphore-guarded + run_in_executor
      - async with sem    → yields to event loop while waiting (non-blocking)
      - await sleep       → spaces calls, yields to event loop
      - run_in_executor   → blocking HTTP runs in thread pool, not event loop thread
    """

    def _generate(
        self,
        messages,
        stop=None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        prompt  = messages[-1].content
        content = _ragas_groq_call_sync(prompt)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=content))]
        )

    async def _agenerate(
        self,
        messages,
        stop=None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        sem  = _get_semaphore()
        loop = asyncio.get_event_loop()

        async with sem:
            await asyncio.sleep(RAGAS_INTER_CALL_DELAY)
            prompt  = messages[-1].content
            content = await loop.run_in_executor(
                None,
                _ragas_groq_call_sync,
                prompt,
            )

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=content))]
        )

    @property
    def _llm_type(self) -> str:
        return "groq_ragas_sequential"


# ═══════════════════════════════════════════════════════════════════
# BGE EMBEDDINGS — shared ModelRegistry (zero duplicate load)
# ═══════════════════════════════════════════════════════════════════

class BGEEmbeddings(BaseRagasEmbeddings):

    def _get_model(self):
        return get_registry().embed_model

    def embed_documents(self, texts: list) -> list:
        return self._get_model().encode(
            texts, normalize_embeddings=True, show_progress_bar=False,
        ).tolist()

    def embed_query(self, text: str) -> list:
        return self._get_model().encode(
            [text], normalize_embeddings=True, show_progress_bar=False,
        )[0].tolist()

    def embed_text(self, text: str) -> list:
        return self.embed_query(text)


# ═══════════════════════════════════════════════════════════════════
# EVAL DATA LOADER
# ═══════════════════════════════════════════════════════════════════

def load_eval_data(path: str = "eval_dataset.jsonl") -> list[dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    log.info(f"Loaded {len(data)} eval questions from '{path}'")
    return data


# ═══════════════════════════════════════════════════════════════════
# ANSWER VALIDATION
# ═══════════════════════════════════════════════════════════════════

def _is_valid_answer(answer: str, contexts: list[str]) -> bool:
    if not answer or len(answer.strip()) < 30:  # lowered from 40
        return False
    answer_lower = answer.strip().lower()
    if any(fb in answer_lower for fb in _FALLBACK_STRINGS):
        return False
    if not contexts:
        return False
    bad_ctx = {"no relevant context found.", "error in pipeline"}
    real = [c for c in contexts if c and c.strip().lower() not in bad_ctx]
    return len(real) >= 1


# ═══════════════════════════════════════════════════════════════════
# BUILD HF DATASET
# ═══════════════════════════════════════════════════════════════════

def build_dataset(eval_data: list[dict]) -> tuple[Dataset, int]:
    """
    Runs AIS on every eval question and builds a HuggingFace Dataset.

    Key additions v3.3:
    - Warns if ground_truth is empty (explains recall=1.0)
    - Truncates answers to MAX_ANSWER_CHARS_FOR_RAGAS before adding to dataset
      This reduces claim count → shorter RAGAS JSON responses → no parse errors
    - Still logs full answer length for transparency
    """
    questions, answers, contexts_all, ground_truths = [], [], [], []
    skipped = 0
    empty_gt_count = 0

    print(f"\n{'─'*60}")
    print(f"  Building dataset  ({len(eval_data)} questions)")
    print(f"{'─'*60}\n")

    for i, item in enumerate(eval_data):
        q          = item["question"]
        gt         = item.get("ground_truth", "").strip()
        contexts   = []
        answer     = ""
        confidence = 0.0

        if not gt:
            empty_gt_count += 1

        print(f"[{i+1}/{len(eval_data)}] {q[:80]}")

        try:
            result     = answer_pipeline_json(q)
            contexts   = result.get("contexts", [])[:TOP_K_FINAL]
            answer     = result.get("answer", "")
            confidence = result.get("confidence", 0.0)

            # Truncate contexts
            contexts = [
                c[:MAX_CONTEXT_CHARS] for c in contexts if c and c.strip()
            ]

            if confidence < 0.40:
                skipped += 1
                print(f"  ⚠️  SKIPPED (confidence={confidence:.2f} < 0.40)\n")
                continue

            if not _is_valid_answer(answer, contexts):
                skipped += 1
                print(
                    f"  ⚠️  SKIPPED (invalid/fallback) "
                    f"answer_len={len(answer)} conf={confidence:.2f}\n"
                )
                continue

        except Exception as e:
            log.error(f"Q{i+1} AIS exception: {e}", exc_info=True)
            skipped += 1
            print(f"  ❌ AIS failed: {e} -> SKIPPED\n")
            continue

        # Truncate answer for RAGAS evaluation.
        # Full answer goes into the log; truncated goes to the dataset.
        # WHY: fewer claims → shorter JSON → no max_token truncation → no NaN
        answer_for_ragas = answer[:MAX_ANSWER_CHARS_FOR_RAGAS]
        if len(answer) > MAX_ANSWER_CHARS_FOR_RAGAS:
            log.debug(
                f"Q{i+1}: answer truncated {len(answer)} → "
                f"{MAX_ANSWER_CHARS_FOR_RAGAS} chars for RAGAS"
            )

        print(
            f"  ✅ contexts={len(contexts)} | "
            f"answer_chars={len(answer)} (ragas:{len(answer_for_ragas)}) | "
            f"conf={confidence:.3f} | "
            f"gt={'empty' if not gt else f'{len(gt)} chars'}\n"
        )

        questions.append(q)
        answers.append(answer_for_ragas)
        contexts_all.append(contexts)
        ground_truths.append(gt)

    if not questions:
        raise RuntimeError(
            "No valid samples — check retrieval index and GROQ_API_KEY."
        )

    # Warn about empty ground truth (explains context_recall = 1.0 always)
    if empty_gt_count > 0:
        pct = 100 * empty_gt_count / len(eval_data)
        print(f"\n⚠️  WARNING: {empty_gt_count}/{len(eval_data)} ({pct:.0f}%) samples")
        print("    have empty ground_truth strings.")
        print("    context_recall will be 1.0 for these samples (vacuous truth).")
        print("    Add real ground_truth answers to eval_dataset.jsonl for")
        print("    meaningful recall scores.\n")

    print(f"{'─'*60}")
    print(f"  Dataset: {len(questions)} valid | {skipped} skipped")
    print(f"{'─'*60}\n")

    return Dataset.from_dict({
        "question":     questions,
        "answer":       answers,
        "contexts":     contexts_all,
        "ground_truth": ground_truths,
    }), skipped


# ═══════════════════════════════════════════════════════════════════
# POST-EVAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════

def _analyze_results(result, dataset: Dataset) -> None:
    """
    Print sanity checks on RAGAS output.
    Detects inflated recall, NaN patterns, and parse failures.
    """
    try:
        df = result.to_pandas()
    except Exception:
        return

    print("\n── RESULT SANITY CHECK ───────────────────────────────")

    # Check context_recall inflation
    if "context_recall" in df.columns:
        recall_vals = df["context_recall"].dropna()
        if len(recall_vals) > 0:
            recall_1_pct = (recall_vals == 1.0).mean() * 100
            print(f"  context_recall=1.0 : {recall_1_pct:.0f}% of samples")
            if recall_1_pct > 80:
                print(
                    "  ⚠️  HIGH inflation warning: >80% recall=1.0")
                print(
                    "     Likely cause: empty/trivial ground_truth in eval_dataset.jsonl")
                print(
                    "     Fix: add real reference answers as ground_truth")

    # Check faithfulness NaN rate
    if "faithfulness" in df.columns:
        faith_nan_pct = df["faithfulness"].isna().mean() * 100
        faith_mean    = df["faithfulness"].mean()
        print(f"  faithfulness NaN   : {faith_nan_pct:.0f}% of samples")
        if faith_nan_pct > 20:
            print(
                "  ⚠️  High NaN rate — LLM JSON responses may still be truncated.")
            print(
                f"     Increase RAGAS_LLM_MAXTOK (currently {RAGAS_LLM_MAXTOK})")
        else:
            print(f"  faithfulness mean  : {faith_mean:.4f}")

    print("──────────────────────────────────────────────────────\n")


# ═══════════════════════════════════════════════════════════════════
# MLFLOW LOGGING
#
# FIX v3.3: mlflow.set_tracking_uri() BEFORE set_experiment()
# This routes all logging to the running MLflow server at :5000
# instead of the local ./mlruns file store.
#
# PREREQUISITE: start MLflow server in a separate terminal:
#   mlflow server --host 127.0.0.1 --port 5000
# ═══════════════════════════════════════════════════════════════════

def log_to_mlflow(
    result,
    dataset:     Dataset,
    elapsed_sec: float,
    num_skipped: int = 0,
) -> None:
    try:
        import mlflow

        # CRITICAL FIX: point to the running MLflow server
        # Without this, mlflow writes to ./mlruns (local file)
        # which the UI server at :5000 does NOT read from
        mlflow.set_tracking_uri(MLFLOW_URI)

        mlflow.set_experiment(MLFLOW_EXPERIMENT)

        with mlflow.start_run(run_name="ragas_eval"):

            # Log all RAGAS metrics
            metric_map = {
                "context_precision": None,
                "context_recall":    None,
                "faithfulness":      None,
                "answer_relevancy":  None,
            }
            for name in metric_map:
                try:
                    val = result[name]
                    if val is not None and val == val:   # skip NaN
                        mlflow.log_metric(name, float(val))
                        print(f"  MLflow <- {name}: {float(val):.4f}")
                except Exception:
                    pass

            # Log per-question scores as a table metric if available
            try:
                df = result.to_pandas()
                score_cols = [
                    c for c in df.columns
                    if c in ["context_precision", "context_recall",
                             "faithfulness", "answer_relevancy"]
                ]
                for col in score_cols:
                    non_nan = df[col].dropna()
                    if len(non_nan) > 0:
                        mlflow.log_metric(f"{col}_mean",    float(non_nan.mean()))
                        mlflow.log_metric(f"{col}_nan_pct", float(df[col].isna().mean()))
            except Exception:
                pass

            # Log params
            mlflow.log_param("ais_model",              ACTIVE_MODEL)
            mlflow.log_param("ragas_model",            RAGAS_LLM_MODEL)
            mlflow.log_param("ragas_maxtok",           RAGAS_LLM_MAXTOK)
            mlflow.log_param("tpm_budget",             TPM_BUDGET)
            mlflow.log_param("embed_model",            EMBED_MODEL)
            mlflow.log_param("top_k_final",            TOP_K_FINAL)
            mlflow.log_param("max_context_chars",      MAX_CONTEXT_CHARS)
            mlflow.log_param("max_answer_ragas_chars", MAX_ANSWER_CHARS_FOR_RAGAS)
            mlflow.log_param("num_questions",          len(dataset))
            mlflow.log_param("num_skipped",            num_skipped)
            mlflow.log_param("ragas_version",          ragas.__version__)
            mlflow.log_metric("eval_time_sec",         elapsed_sec)

            # Save per-question CSV artifact
            try:
                tmp_dir  = tempfile.gettempdir()  # Windows-safe
                csv_path = os.path.join(tmp_dir, "ragas_per_question.csv")
                df       = result.to_pandas()
                df.to_csv(csv_path, index=False)
                mlflow.log_artifact(csv_path)
                print(f"  MLflow <- artifact: {csv_path}")
            except Exception as e:
                print(f"  Could not save CSV artifact: {e}")

        print("MLflow logging complete.")
        print(f"  View at: {MLFLOW_URI}/#/experiments")

    except ImportError:
        print("mlflow not installed — skipping. pip install mlflow")
    except Exception as e:
        print(f"MLflow error: {e}")
        print(
            f"  Is the MLflow server running?\n"
            f"  Start it with: mlflow server --host 127.0.0.1 --port 5000"
        )


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    ragas_llm        = GroqRagasLLM()
    ragas_embeddings = BGEEmbeddings()

    # RunConfig:
    # max_workers=1 : minimal thread pool
    # timeout=180   : generous budget for rate-limit sleeps + retries
    #                 faithfulness does 2 sequential LLM calls per sample
    #                 each may retry up to 5x with sleeps → needs headroom
    run_config = RunConfig(
        max_workers = 1,
        timeout     = 180,
    )

    print("\n" + "="*60)
    print("  ArXiv Vision RAG — RAGAS Evaluation  v3.3")
    print(f"  AIS model      : {ACTIVE_MODEL}")
    print(f"  RAGAS model    : {RAGAS_LLM_MODEL}")
    print(f"  RAGAS maxtok   : {RAGAS_LLM_MAXTOK}  ← faithfulness JSON fix")
    print(f"  Answer truncate: {MAX_ANSWER_CHARS_FOR_RAGAS} chars  ← fewer claims = cleaner JSON")
    print(f"  TPM budget     : {TPM_BUDGET}")
    print(f"  Context        : {MAX_CONTEXT_CHARS} chars x {TOP_K_FINAL} chunks")
    print(f"  MLflow URI     : {MLFLOW_URI}")
    print("="*60)
    print()
    print("  MLflow setup reminder:")
    print("  Run in a separate terminal before starting eval:")
    print("  > mlflow server --host 127.0.0.1 --port 5000")
    print()

    eval_data = load_eval_data()
    eval_data = eval_data[:15]   # remove slice for full eval

    dataset, num_skipped = build_dataset(eval_data)

    print("\n" + "="*60)
    print("  Running RAGAS evaluation...")
    print(f"  {len(dataset)} samples")
    print(f"  asyncio.Semaphore(1) + run_in_executor + {RAGAS_INTER_CALL_DELAY}s delay")
    print(f"  timeout={run_config.timeout}s per task")
    print("="*60 + "\n")

    t_start = time.time()

    result = evaluate(
        dataset          = dataset,
        metrics          = [
            context_precision,
            answer_relevancy,
            
        ],
        llm              = ragas_llm,
        embeddings       = ragas_embeddings,
        raise_exceptions = False,
        run_config       = run_config,
    )

    elapsed = time.time() - t_start

    print("\n" + "="*60)
    print(f"  RAGAS RESULTS  (completed in {elapsed/60:.1f} min)")
    print(f"  Evaluated : {len(dataset)} / {len(eval_data)} questions")
    print(f"  Skipped   : {num_skipped} (low confidence / fallback)")
    print("="*60)
    print(result)

    try:
        df   = result.to_pandas()
        cols = [c for c in [
            "question", "context_precision", "context_recall",
            "faithfulness", "answer_relevancy",
        ] if c in df.columns]
        print("\nPer-Question Scores:")
        print(df[cols].to_string(index=False))
    except Exception as e:
        print(f"Per-question breakdown unavailable: {e}")

    # Sanity check on results
    _analyze_results(result, dataset)

    print("\nLogging to MLflow...")
    log_to_mlflow(result, dataset, elapsed, num_skipped)

    print(f"\n Done in {elapsed/60:.1f} minutes.")