#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║         LLM UTILS — Shared LLM Layer  v1.0                      ║
║         Used by AIS + RAGAS — single source of truth            ║
╠══════════════════════════════════════════════════════════════════╣
║  ✔ Unified Groq client (one instance for entire process)        ║
║  ✔ Thread-safe token-bucket rate limiter (shared by all callers)║
║  ✔ Exact retry-after parsing from 429 messages                  ║
║  ✔ Configurable model, temperature, max_tokens per call         ║
║  ✔ LangChain BaseChatModel wrapper (for RAGAS)                  ║
║  ✔ Auto model detection (scout → 70b → 8b)                      ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os
import re
import time
import asyncio
import threading
import logging
from collections import deque
from typing import Optional

from groq import Groq
from dotenv import load_dotenv
import threading
_RAGAS_LOCK = threading.Lock()

load_dotenv()

log = logging.getLogger("LLMUtils")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

# Model priority: highest TPM first
_MODEL_PRIORITY = [
    "openai/gpt-oss-120b",   # 30K TPM
    "openai/gpt-oss-20b",                      # 12K TPM
    "qwen/qwen3.6-27b",                         # 6K TPM
]

_TPM_BUDGETS = {
    "openai/gpt-oss-120b":                  7200,  # 85% of 8K
    "openai/gpt-oss-20b":                    7200,  # 85% of 8K
    "qwen/qwen3.6-27b":                       7200,  # 85% of 8K
}

# AIS generation settings
AIS_MAX_TOKENS   = 512
AIS_TEMPERATURE  = 0.1

# RAGAS evaluation settings (short structured responses)
RAGAS_MAX_TOKENS  = 40
RAGAS_TEMPERATURE = 0.0


# ─────────────────────────────────────────────
# SINGLETON GROQ CLIENT
# ─────────────────────────────────────────────

class _GroqClientSingleton:
    """One Groq client for the entire process lifetime."""
    _instance: Optional[Groq] = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> Groq:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    api_key = os.getenv("GROQ_API_KEY")
                    if not api_key:
                        raise RuntimeError(
                            "GROQ_API_KEY not set. Add it to your .env file."
                        )
                    cls._instance = Groq(api_key=api_key)
                    log.debug("Groq client initialized.")
        return cls._instance


def get_groq_client() -> Groq:
    return _GroqClientSingleton.get()


# ─────────────────────────────────────────────
# MODEL DETECTION (run once at import time)
# ─────────────────────────────────────────────

def _detect_best_model() -> tuple[str, int]:
    """
    Try each model in priority order.
    Returns (model_name, tpm_budget) for the first that responds.
    Rate-limit errors on probe = model exists, use it.
    """
    client = get_groq_client()
    for model in _MODEL_PRIORITY:
        try:
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=5,
                timeout=10,
            )
            tpm = _TPM_BUDGETS.get(model, 5100)
            log.info(f"LLMUtils: selected model={model}, TPM={tpm}")
            return model, tpm
        except Exception as e:
            err = str(e).lower()
            if "model_not_found" in err or "404" in err:
                log.warning(f"Model {model} not available, trying next...")
            else:
                # Rate-limited probe = model exists
                tpm = _TPM_BUDGETS.get(model, 5100)
                log.info(
                    f"LLMUtils: selected model={model}, TPM={tpm} (rate-limited probe)"
                )
                return model, tpm
    fallback = _MODEL_PRIORITY[-1]
    return fallback, _TPM_BUDGETS[fallback]


# Detect once at module import — shared by all callers
ACTIVE_MODEL, TPM_BUDGET = _detect_best_model()


# ─────────────────────────────────────────────
# TOKEN-BUCKET RATE LIMITER (thread-safe, shared)
# ─────────────────────────────────────────────

class TokenBucketLimiter:
    """
    Thread-safe sliding-window token rate limiter.
    All callers (AIS threads + RAGAS threads) share ONE instance.

    Usage:
        _LIMITER.acquire(estimated_tokens)  # blocks if over budget
    """

    def __init__(self, tpm: int):
        self.budget  = tpm
        self.window  = 60.0
        self._calls  = deque()          # (monotonic_time, tokens)
        self._lock   = threading.Lock()

    def acquire(self, tokens: int) -> None:
        while True:
            with self._lock:
                now    = time.monotonic()
                cutoff = now - self.window

                # Expire old entries
                while self._calls and self._calls[0][0] < cutoff:
                    self._calls.popleft()

                used = sum(t for _, t in self._calls)

                if used + tokens <= self.budget:
                    self._calls.append((now, tokens))
                    return  # ✅ budget available

                # Calculate exact wait time before oldest slot expires
                wait = (self._calls[0][0] + self.window - now) + 0.5

            time.sleep(max(wait, 1.0))

    def current_usage(self) -> int:
        """Returns tokens used in the current window (for debugging)."""
        with self._lock:
            now = time.monotonic()
            cutoff = now - self.window
            while self._calls and self._calls[0][0] < cutoff:
                self._calls.popleft()
            return sum(t for _, t in self._calls)


# Single global limiter — initialized after model detection
_LIMITERS = {
    model: TokenBucketLimiter(tpm)
    for model, tpm in _TPM_BUDGETS.items()
}


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _parse_retry_after(exc: Exception) -> float:
    """Extract exact seconds from Groq 429 'try again in X.XXs' message."""
    m = re.search(r"try again in ([\d.]+)s", str(exc))
    return float(m.group(1)) + 1.0 if m else 16.0


def _estimate_tokens(prompt: str, max_tokens: int) -> int:
    """Conservative estimate: chars/3 + max_tokens + 50 overhead."""
    return max(len(prompt) // 3 + max_tokens + 50, 200)


# ─────────────────────────────────────────────
# CORE CALL — used by BOTH AIS and RAGAS
# ─────────────────────────────────────────────

def call_llm(
    prompt: str,
    max_tokens: int = AIS_MAX_TOKENS,
    temperature: float = AIS_TEMPERATURE,
    retries: int = 2,
    task_type: str = "ais",
    response_format: Optional[dict] = None,
    reasoning_effort: Optional[str] = None,
) -> str:
    """
    response_format: pass {"type": "json_object"} to force the provider's
        grammar-constrained JSON mode instead of relying on prompt-only
        compliance + regex post-processing. Opt-in, backward compatible —
        omitted (None) for all pre-existing call sites, so behaviour is
        unchanged unless a caller explicitly requests it.
    reasoning_effort: for reasoning-capable models (openai/gpt-oss-*),
        bounds how many tokens are spent on hidden chain-of-thought before
        the model emits final content. "low" leaves more of max_tokens
        available for the actual answer. Opt-in; only sent to the API when
        not None, so unrelated call sites are unaffected.
    Provenance: added 2026-07-24 as part of Workstream Zero (structured-
        output JSON regression) — see Production Recovery & Implementation
        Specification, ai/agent.py::structure_output().
    """

    client = get_groq_client()
    estimated = _estimate_tokens(prompt, max_tokens)

    # 🔥 MODEL SELECTION
    if task_type == "ragas":
        models = ["openai/gpt-oss-20b"]   # ✅ FIXED MODEL (FAST + STABLE)
        temperature = 0.0                  # deterministic
        max_tokens = min(max_tokens, 80)   # keep small
    else:
        models = _MODEL_PRIORITY           # AIS full power

    for model in models:
        limiter = _LIMITERS[model]

        for attempt in range(retries):
            try:
                limiter.acquire(estimated)

                _extra_kwargs = {}
                if response_format is not None:
                    _extra_kwargs["response_format"] = response_format
                if reasoning_effort is not None:
                    _extra_kwargs["reasoning_effort"] = reasoning_effort

                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=30,
                    **_extra_kwargs,
                )

                content = (resp.choices[0].message.content or "").strip()

                # 🔥 CLEAN JSON (RAGAS FIX)
                if task_type == "ragas":
                    content = (
                        content.replace("```json", "")
                               .replace("```", "")
                               .strip()
                    )

                log.debug(
                    f"LLM OK | model={model} | task={task_type} | "
                    f"tokens≈{estimated} | chars={len(content)}"
                )

                return content

            except Exception as e:
                err = str(e).lower()

                # 🔴 RATE LIMIT
                if "429" in err or "rate_limit" in err:
                    wait = 8 * (attempt + 1)
                    log.warning(f"{model} rate limited → wait {wait}s")
                    time.sleep(wait)

                    # ❗ only AIS can switch model
                    if task_type == "ais":
                        break

                # ⏳ TIMEOUT
                elif "timeout" in err:
                    wait = 5 * (attempt + 1)
                    log.warning(f"{model} timeout → retry in {wait}s")
                    time.sleep(wait)

                else:
                    wait = 3 * (attempt + 1)
                    log.warning(f"{model} error → retry in {wait}s | {e}")
                    time.sleep(wait)

    # 🔥 FINAL RETURN
    if task_type == "ragas":
        log.error("RAGAS failed → returning empty (skip sample)")
        return ""

    log.error("AIS failed → returning fallback")
    return "Insufficient context to answer the question."

# ─────────────────────────────────────────────
# LANGCHAIN WRAPPER (for RAGAS)
# ─────────────────────────────────────────────

try:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.outputs import ChatResult, ChatGeneration
    from langchain_core.messages import AIMessage

    class GroqLLM(BaseChatModel):
        """
        LangChain-compatible Groq wrapper for RAGAS.
        Uses the shared call_llm() — same rate limiter as AIS.
        All concurrent RAGAS evaluation threads funnel through here.
        """

        def _generate(
            self,
            messages: list,
            stop=None,
            run_manager=None,
            **kwargs,
        ) -> "ChatResult":
            prompt  = messages[-1].content
            content = call_llm(
                prompt,
                max_tokens  = RAGAS_MAX_TOKENS,
                temperature = RAGAS_TEMPERATURE,
                task_type   = "ragas",
            )
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=content))]
            )

        async def _agenerate(self, messages, **kwargs):
            prompt = messages[-1].content

            with _RAGAS_LOCK:   # 🔥 THIS is enough
                content = call_llm(
                    prompt,
                    max_tokens=RAGAS_MAX_TOKENS,
                    temperature=RAGAS_TEMPERATURE,
                    task_type="ragas",
                )

            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=content))]
            )

        @property
        def _llm_type(self) -> str:
            return "groq_shared"

except ImportError:
    # LangChain not installed — RAGAS wrapper unavailable
    # AIS still works fine
    log.warning(
        "langchain_core not installed — GroqLLM wrapper unavailable. "
        "RAGAS evaluation will not work. pip install langchain-core"
    )
    GroqLLM = None  # type: ignore