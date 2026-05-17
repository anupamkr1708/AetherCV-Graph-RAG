#!/usr/bin/env python3
"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SEMANTIC CHUNKING PIPELINE  v5
 For: Research-Paper RAG System 
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PIPELINE STAGES (v5):
─────────────────────────────────────────────────────────────────────────────
  Stage 1 │ clean_text()          Light cleaning  (title strip, citations,
           │                       emails, whitespace) — UNCHANGED from v3
  Stage 2 │ fix_ocr_noise()       Char-break OCR repair — UNCHANGED from v3
  Stage 3 │ clean_deep()          Deep garbage removal (NEW & expanded in v5)
  Stage 4 │ filter_sentences()    Sentence-level pre-filter BEFORE chunking
           │                       (NEW in v5 — removes corrupted sentences
           │                        before they contaminate a whole chunk)
  Stage 5 │ semantic_chunk()      Core chunker — COMPLETELY UNCHANGED
  Stage 6 │ is_noise() / filter   Chunk-level quality gate — enhanced in v5
─────────────────────────────────────────────────────────────────────────────

"""

import json
import re
import math
import time
import hashlib
import logging
import multiprocessing as mp
from pathlib import Path
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterator, List, Dict, Any, Optional

from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# CONFIGURATION  (tune only these values)
# ─────────────────────────────────────────────
@dataclass
class ChunkConfig:
    # ── Token targets (word-count proxy) ──────────────────────────────────
    target_min: int = 60        # hard floor  – chunks below are discarded
    target_max: int = 150       # soft ceiling – triggers new chunk
    hard_cap:   int = 180       # ABSOLUTE ceiling – long sentences are split here
    overlap_sentences: int = 2  # how many sentences bleed into next chunk

    # ── Section-aware ceilings ─────────────────────────────────────────────
    important_ceiling: int = 130

    # ── Which sections are "important" (boosted at retrieval) ─────────────
    important_sections: frozenset = field(default_factory=lambda: frozenset({
        "abstract", "introduction", "conclusion",
        # "summary", "overview", "contributions",
    }))

    # ── I/O — hardcoded, no argparse ──────────────────────────────────────
    input_file:  str = "knowledge_base.jsonl"
    output_file: str = "knowledge_base_final_v6.jsonl"

    # ── Performance ───────────────────────────────────────────────────────
    num_workers: int = max(1, mp.cpu_count() - 1)
    batch_size:  int = 512


CFG = ChunkConfig()


# ─────────────────────────────────────────────
# COMPILED REGEX  (pre-compile once at import)
# ─────────────────────────────────────────────

SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z\"\(\[])')

_ABBREV_SET = frozenset({
    "fig", "figs", "eq", "eqs", "et al", "e.g", "i.e", "vs", "approx",
    "cf", "ibid", "no", "vol", "vols", "pp", "ref", "refs",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr",
    "inc", "ltd", "corp", "dept", "univ", "sec", "est", "avg", "max", "min",
    "tab", "tabs", "sec", "secs", "app", "suppl",
})

# ── Noise detectors ───────────────────────────────────────────────────────
NUM_HEAVY_RE   = re.compile(r"^[\d\s\.\,\-\+\=\(\)\[\]\/\*\%\|\:]{40,}$")
REPEAT_RE      = re.compile(r"(.{15,}?)\1{2,}")
METRIC_ROW_RE  = re.compile(r"[\d\.]+\s*[↑↓]\s*[\d\.]+\s*[↑↓]")
DENSE_PCT_RE   = re.compile(r"(\d+\.?\d*\s*%.*){3,}")

# ── Text cleaning patterns ─────────────────────────────────────────────────
CITATION_TAG_RE  = re.compile(r"<CIT_\d+>")
NUMERIC_CIT_RE   = re.compile(r"\[\d+(?:,\s*\d+)*\]|\(\d{1,3}(?:,\s*\d{1,3})*\)")
EMAIL_RE         = re.compile(r"\S+@\S+\.\S+")
AFFIL_LINE_RE    = re.compile(
    r"(University|Institute|Department|School of|Faculty|College|Lab\b|Laboratory)"
    r"[^\n\.]{0,120}",
    re.IGNORECASE,
)
AUTHOR_NUM_RE    = re.compile(r"\b[A-Z][a-z]{1,15}\s+[A-Z][a-z]{1,15}\d+\b")
BULLET_HEADER_RE = re.compile(r"^\s*[•\-\*\d]+[\.\)]\s+", re.MULTILINE)

# ── Title noise: funding bodies / affiliation suffixes appended by GROBID ──
_TITLE_NOISE_RE = re.compile(
    r"\s*\b(National|Foundation|Funded|Supported|Grant|Award|"
    r"University|Institute|Laboratory|School|College|Department|"
    r"Faculty|Center|Centre|Research Group|Sponsor|"
    r"TCL|Program for|Fundamental Research|Key R&D|NSFC|NSF|"
    r"Science and Technology|Innovation Fund|Natural Science)\b.*$",
    re.IGNORECASE,
)

# ── OCR patterns ───────────────────────────────────────────────────────────
_CAMEL_MERGE_RE  = re.compile(r"(?<=[a-z]{3})([A-Z][a-z]{2,})")
_SHORT_WORD_RE   = re.compile(r"(?<!\w)[a-z]{1,2}(?!\w)")
_CHAR_BREAK_RE   = re.compile(r"\b([a-zA-Z])( [a-zA-Z]){3,}\b")

# ── v5: Font-split artifact map ────────────────────────────────────────────
# PDF renders single tokens across two font glyphs, producing e.g. "Ne RF",
# "Vi T", "Li DAR". All 24 entries confirmed from corpus-frequency analysis.
# Key = compiled pattern, Value = replacement string.
# Entries are ordered longest-match first to avoid partial replacements.
# SAFETY: every pattern uses word-boundary anchors; none will fire on prose.
_FONT_SPLIT_REPAIRS: List[tuple] = []  # populated below after imports

def _build_font_split_repairs() -> List[tuple]:
    """
    Build the font-split repair table once at module load.
    Returns list of (compiled_re, replacement_str) tuples ordered so that
    longer multi-token patterns (ResNeXt) come before shorter ones (NeRF)
    to prevent partial over-matching.
    """
    raw = [
        # pattern (as string)              replacement
        (r"\bRes\s+Ne\s+Xt\b",             "ResNeXt"),
        (r"\bLLa\s+VA\b",                  "LLaVA"),
        (r"\bNe\s+RF\b",                   "NeRF"),
        (r"\bVi\s+T\b",                    "ViT"),
        (r"\bLo\s+RA\b",                   "LoRA"),
        (r"\bLi\s+DAR\b",                  "LiDAR"),
        (r"\bRe\s+LU\b",                   "ReLU"),
        (r"\bGe\s+LU\b",                   "GeLU"),
        (r"\bLo\s+FTR\b",                  "LoFTR"),
        (r"\bDi\s+T\b",                    "DiT"),
        (r"\bMo\s+M\b",                    "MoM"),
        (r"\bMo\s+F\b",                    "MoF"),
        (r"\bGe\s+M\b",                    "GeM"),
        (r"\bCo\s+F\b",                    "CoF"),
        (r"\bLa\s+VA\b",                   "LaVA"),
        (r"\bDe\s+TR\b",                   "DeTR"),
        (r"\bBi\s+GRU\b",                  "BiGRU"),
        (r"\bLi\s+T\b",                    "LiT"),
        (r"\bNet\s+VLAD\b",                "NetVLAD"),
        (r"\bSim\s+OTA\b",                 "SimOTA"),
        (r"\bRep\s+VGG\b",                 "RepVGG"),
        (r"\bUni\s+PT\b",                  "UniPT"),
        (r"\bMe\s+MOT\b",                  "MeMOT"),
        (r"\bHi\s+REST\b",                 "HiREST"),
        (r"\bNeur\s+IPS\b",                "NeurIPS"),
        (r"\bar\s+[Xx]iv\b",               "arXiv"),
    ]
    return [(re.compile(pat), repl) for pat, repl in raw]


# Initialize at module load — runs once, zero cost at call time
_FONT_SPLIT_REPAIRS = _build_font_split_repairs()


# ── v5: Deep-clean patterns ────────────────────────────────────────────────

# Pattern A: Spaced inline hash / latexit blobs.
# Requires ≥5 whitespace-separated tokens (lowered from 7) so that tail-fragments
# left after a larger blob removal are also caught.
# Threshold in the callback is ADAPTIVE: short runs (< 12 tokens) need ≥1 weird token;
# long runs need ≥2 — this avoids false-positive on numeric sequences like "0 10 20 30".
_SPACED_HASH_RE = re.compile(
    r'(?:[A-Za-z0-9+/=]{1,10}\s){5,}[A-Za-z0-9+/=]{1,10}'
)

# Pattern B: Dense hash blobs — single 15+ char tokens mixing upper, lower, digit.
# E.g. "MCro51n5815X7QWn", "Uekav6M0B58V5dz4Wr", "SJu/Rp3/o2Zdhbaei"
# Guard: skip URLs (http/https), skip known compound patterns (arXiv IDs, version strings).
_DENSE_HASH_RE = re.compile(r'(?<!\w)(?!https?://)([A-Za-z0-9+/]{15,})(?!\w)')

# Pattern C: PDF line-break hyphens — "sig- nificance", "commu- nity"
# Require BOTH sides to be ≥3 lowercase chars to avoid joining short function-word
# prefixes like "at- results" (at=2 chars) into "atresults".
_PDF_HYPHEN_RE = re.compile(r'([a-z]{3,})-\s+([a-z]{3,})')

# Pattern D: Double-letter OCR errors (confirmed corpus patterns)
_DOUBLE_O_OPT_RE   = re.compile(r'\boo(ptimizat\w*)\b', re.IGNORECASE)
_DOUBLE_S_SCENE_RE = re.compile(r'\bss(cenes?)\b', re.IGNORECASE)

# Pattern E: Parenthetical figure / table references
_PAREN_FIG_RE = re.compile(
    r'\(\s*(?:see\s+)?(?:Fig\.?|Figure|Table|Tab\.?|Eq\.?|Equation)\s*[\d\w\.\(\)]+\s*\)',
    re.IGNORECASE,
)

# Pattern F: Latexit-sha headers (residual from PDF extraction)
_LATEXIT_SHA_RE = re.compile(
    r'<\s*latexit(?:sha)?\s*(?:\d\s*_\s*base\s*\d\s*\d\s*=\s*"?)?'
    r'[A-Za-z0-9+/= \t]{0,300}?(?:"|>)',
    re.IGNORECASE,
)

# Pattern G: tXxxLl permutation-matrix label leaks ("tPluLl", "tAluLl", "tWluLl")
# These are LaTeX macro names that leaked through PDF extraction.
_PERM_LABEL_RE = re.compile(r'\bt[A-Z][a-z]{2,5}Ll["\']?\d*\b')

# Pattern H: arXiv fragment IDs embedded mid-sentence
# e.g. "ar Xiv:2307.16449v4 [cs.CV] 9 Mar 2024"
_ARXIV_FRAG_RE = re.compile(
    r'\bar\s*[Xx]iv\s*:\s*\d{4}\.\d+\w*\s*(?:\[[^\]]{1,20}\])?\s*'
    r'(?:\d{1,2}\s+\w{3,9}\s+\d{4})?',
    re.IGNORECASE,
)

# Pattern I: Orphaned header fragments
# "*Corresponding Author", "*Equal Contribution", "1Our project page is at..."
_HEADER_FRAG_RE = re.compile(
    r'\*\s*(?:Corresponding\s+Author|Equal\s+Contribution)[^.]{0,120}\.?'
    r'|\d+\s*(?:Our\s+project\s+page|Code\s+available\s+at|Project\s+page)[^.]{0,120}\.?',
    re.IGNORECASE,
)

# Pattern J: Control character sequences (null bytes, form feeds etc.)
_CTRL_CHAR_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]+')

# Pattern K: Inline bare reference entries — "[12] J. Smith et al., CVPR 2023."
# Applied at block level in clean_deep BEFORE sentence splitting to avoid
# the abbreviation-period problem (sentence splitter would split "[12] J." on the dot).
# Guard: "Figure [12]" and "Eq. [3]" are NOT matched (non-digit before bracket).
_BARE_REF_INLINE_RE = re.compile(
    r'[\[\(]\d{1,3}[\]\)]\s+[A-Z][^\[\]]{5,80}(?:19|20)\d{2}[^\[\]]{0,20}\.(?=\s|$)',
)

# ── v5: Sentence-level filter patterns ────────────────────────────────────

# Bare reference entry: "[12] J. Smith et al., CVPR 2023."
# Handles both:
#   • Initial form:  "[12] J. Smith" (capital letter + period)
#   • Full name:     "[1] Author Name, venue 2022."
# Requires a space after the bracket+number (not "Figure 12." which has no space before Figure)
_BARE_REF_RE = re.compile(
    r'^\s*[\[\(]?\d{1,3}[\]\)]?\s+[A-Z](?:\.|[a-z]{1,20})[\.,\s]',
)

# Known safe ML model/method tokens — excluded from weird-token detection
# so that repaired names like "ResNeXt" don't trigger false garbage detection.
_KNOWN_SAFE_TOKENS = frozenset({
    'resnet', 'resnext', 'vgg', 'clip', 'bert', 'gpt', 'llama', 'vit', 'nerf',
    'loftr', 'lora', 'gelu', 'relu', 'lidar', 'llava', 'dit', 'mof', 'gem',
    'cof', 'mom', 'lava', 'detr', 'bigru', 'lit', 'netvlad', 'simota',
    'repvgg', 'unipt', 'memot', 'hirest', 'neurips', 'arxiv',
})


def _count_case_transitions(token: str) -> int:
    """Count upper↔lower case transitions in a token's alpha chars."""
    alpha = re.sub(r'[^a-zA-Z]', '', token)
    if len(alpha) < 2:
        return 0
    return sum(1 for i in range(1, len(alpha))
               if alpha[i].isupper() != alpha[i - 1].isupper())


def _is_hash_run_weird_token(t: str) -> bool:
    """
    Returns True if token looks like part of a latexit/base64 spaced run.
    Characteristics of hash-run tokens:
    • Contain base64 symbols (+, /, =)
    • Are ≥4 chars with ≥3 case transitions (e.g. "grNeSB", "SsNiL", "ZXjbIqF")
      but NOT known-safe ML model names (RepVGG, ResNeXt etc.)
    """
    if len(t) < 4:
        return False
    if t.lower() in _KNOWN_SAFE_TOKENS:
        return False
    if re.search(r'[+/=]', t):
        return True
    alpha = re.sub(r'[^a-zA-Z]', '', t)
    if len(alpha) < 4:
        return False
    return _count_case_transitions(t) >= 3


def _gibberish_token_ratio(text: str) -> float:
    """
    Fraction of space-separated tokens that look like random garbage.
    Uses case-transition counting and base64 symbol detection.
    A token is 'gibberish' if it has ≥6 chars AND either:
      • Mixes upper+lower+digit (3-way mix)
      • Contains base64 chars (+/=) with digits
    Returns 0.0–1.0. Values > 0.35 indicate corrupted text.
    """
    tokens = text.split()
    if not tokens:
        return 0.0
    gibberish = 0
    for tok in tokens:
        t = tok.strip(".,;:!?\"'()")
        if len(t) < 6:
            continue
        if t.lower() in _KNOWN_SAFE_TOKENS:
            continue
        if t.lower().startswith(('http', 'www', 'ftp')):
            continue
        if re.fullmatch(r'v?\d+\.\d[\w.]*', t):   # version numbers v1.2.3
            continue
        has_upper  = bool(re.search(r'[A-Z]', t))
        has_lower  = bool(re.search(r'[a-z]', t))
        has_digit  = bool(re.search(r'[0-9]', t))
        has_symbol = bool(re.search(r'[+/=]', t))
        digit_ratio = sum(c.isdigit() for c in t) / len(t)
        if (has_upper and has_lower and has_digit and digit_ratio > 0.12) or \
           (has_symbol and has_digit and has_upper):
            gibberish += 1
    return gibberish / len(tokens)

def is_strong_garbage(text: str) -> bool:
    tokens = text.split()
    if len(tokens) < 8:
        return False

    weird = 0

    for t in tokens:
        if len(t) < 6:
            continue

        alpha = sum(c.isalpha() for c in t)
        digit = sum(c.isdigit() for c in t)

        # 🔥 STRICT CONDITION (very safe)
        if (
            alpha / len(t) < 0.5 and
            digit / len(t) > 0.2
        ):
            weird += 1

    return (weird / len(tokens)) > 0.35

# ── Section normalisation map ──────────────────────────────────────────────
_SECTION_MAP: Dict[str, str] = {
    "1.introduction": "introduction",
    "1. introduction": "introduction",
    "2.related work": "related work",
    "2. related work": "related work",
    "related works": "related work",
    "conclusions": "conclusion",
    "concluding remarks": "conclusion",
    "discussion and conclusion": "conclusion",
    "discussion and conclusions": "conclusion",
    "conclusions and future work": "conclusion",
    "conclusion and future work": "conclusion",
    "abstract": "abstract",
    "contributions": "introduction",
    "our contributions": "introduction",
    "overview": "overview",
    "summary": "summary",
    "experimental results": "results",
    "experimental evaluation": "results",
    "quantitative results": "results",
    "qualitative results": "results",
    "quantitative analysis": "results",
    "qualitative analysis": "results",
    "experimental setup": "results",
    "ablation studies": "ablation study",
    "ablation": "ablation study",
}

# ─────────────────────────────────────────────────────────────────────────────
# 1.  TITLE CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def clean_title(title: str) -> str:
    """
    Strip funding/affiliation noise from paper titles produced by GROBID.

    GROBID commonly appends grant acknowledgements to the title, e.g.:
      "Trans Flow: Transformer as Flow Learner National Science Foundation"
    We strip everything from the first funding keyword onwards.

    Also fix missing-space merges like "SynthesisforIndoor" → "Synthesis for Indoor"
    which appear in GROBID output for some papers.
    """
    if not title:
        return ""

    # Strip funding / affiliation suffix
    title = _TITLE_NOISE_RE.sub("", title)

    # Fix CamelCase merges (e.g. "TextSynthesisfor" → "Text Synthesis for")
    title = _CAMEL_MERGE_RE.sub(r" \1", title)

    # Collapse whitespace
    title = re.sub(r"\s+", " ", title).strip()

    # Hard cap
    return title[:120]


# ─────────────────────────────────────────────────────────────────────────────
# 2.  OCR NOISE REPAIR  (v5: adds font-split artifact repair)
# ─────────────────────────────────────────────────────────────────────────────

def fix_ocr_noise(text: str) -> str:
    """
    Repair OCR artefacts observed in this corpus.

    v5 additions:
    • Font-split artifact repair — PDF renders single tokens in two font runs,
      producing "Ne RF", "Vi T", "Li DAR", "Re LU", "LLa VA" etc.
      A lookup table of 26 confirmed ML-paper artifacts repairs these FIRST
      (before camelCase repair runs) to avoid partial-token mismatches.

    Existing repairs (unchanged from v3):
    • Char-break OCR:  "f e a t u r e"  →  "feature"
    • CamelCase-merged words: "SynthesisforIndoor" → "Synthesis for Indoor"

    NOT repaired (too risky without a dictionary):
    • Dropped first letters: "ethod" "ptimization" — left as-is.
    """
    # ── Font-split artifact repair (v5 NEW) ─────────────────────────────────
    # Must run BEFORE camelCase repair so e.g. "ViT" stays intact after join.
    for pat, repl in _FONT_SPLIT_REPAIRS:
        text = pat.sub(repl, text)

    # ── Char-break OCR: "f e a t u r e" → "feature" ─────────────────────────
    def _rejoin_char_break(m: re.Match) -> str:
        return m.group(0).replace(" ", "")
    text = _CHAR_BREAK_RE.sub(_rejoin_char_break, text)

    # ── CamelCase-merged body words ──────────────────────────────────────────
    text = _CAMEL_MERGE_RE.sub(r" \1", text)

    return text


# ─────────────────────────────────────────────────────────────────────────────
# 3.  TEXT PRE-PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str, paper_title: str = "") -> str:
    """
    Normalise raw chunk text. Called before any chunking.

    Steps (in order):
    1. Strip the paper title if GROBID injected it at the start of the chunk.
    2. Remove emails, affiliation lines, author-number patterns.
    3. Remove <CIT_X> GROBID tags AND numeric citations [12], (12).
    4. Clean up whitespace / dangling punctuation.
    5. Flatten to single paragraph.

    NOTE: citations list in metadata is NOT touched here.
    """
    # ── 1. Strip GROBID-injected title at start of chunk ──────────────────
    # GROBID prepends "Paper Title\n\n" to the first chunk of every section.
    # We strip it here so it doesn't pollute embeddings.
    # We use the actual paper_title from metadata for precision.
    if paper_title:
        clean_pt = re.escape(paper_title.strip()[:80])
        text = re.sub(r"^" + clean_pt + r"[^\n]*\n+", "", text, flags=re.IGNORECASE)

    # Fallback: strip any ALL-CAPS-start line followed by double newline
    # that looks like a title header (GROBID artefact for papers we don't have title for)
    text = re.sub(r"^[A-Z][^\n]{10,100}\n\n", "", text)

    # ── 2. Remove noise: emails, affiliations, author-number patterns ──────
    text = EMAIL_RE.sub("", text)
    text = AFFIL_LINE_RE.sub("", text)
    text = AUTHOR_NUM_RE.sub("", text)

    # ── 3. Remove citation markers ─────────────────────────────────────────
    text = CITATION_TAG_RE.sub("", text)    # <CIT_5>
    text = NUMERIC_CIT_RE.sub("", text)     # [12], [1,2], (3)

    # ── 4. Whitespace normalisation ────────────────────────────────────────
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)

    # Clean dangling punctuation left after citation removal
    text = re.sub(r"\s+([,\.])", r"\1", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\[\s*\]", "", text)
    text = re.sub(r"\s{2,}", " ", text)

    # ── 5. Flatten to single line ──────────────────────────────────────────
    text = re.sub(r"\n+", " ", text)
    text = text.strip()

    return text


# ─────────────────────────────────────────────────────────────────────────────
# 3b.  DEEP GARBAGE CLEANING  (v5 — comprehensive expansion of v4)
# ─────────────────────────────────────────────────────────────────────────────

def clean_deep(text: str) -> str:
    """
    Remove residual garbage that survives clean_text() and fix_ocr_noise().
    All patterns verified against corpus frequency analysis.

    Pass order is important — later passes clean up whitespace left by earlier ones.

    PRESERVED (intentionally not removed):
    • Math arrows (→ ←) in comparison prose: "0.44 → 0.42"
    • Greek letters (π θ λ) — variable names in equations
    • Inline figure/table prose: "shown in Figure 6", "as in Table 2"
    • Version strings: "v1.2", "R2D2", "GPT-4"
    • Metric arrows in prose context (↑ ↓ only when part of result tables
      are already caught by is_noise)
    """

    # ── J. Control characters (null bytes, form-feed, etc.) ──────────────────
    # Must run first — these corrupt subsequent regex matching.
    text = _CTRL_CHAR_RE.sub(" ", text)

    # ── F. Latexit-sha headers ─────────────────────────────────────────────
    text = _LATEXIT_SHA_RE.sub("", text)

    # ── A. Spaced inline hash / latexit blobs ─────────────────────────────
    # Uses case-transition counting to distinguish hash tokens ("grNeSB",
    # "SsNiL") from normal ML model names ("ResNeXt", "LoFTR").
    # Adaptive threshold: short runs (< 12 tokens) need ≥1 weird token to strip;
    # long runs need ≥2. This catches tail fragments left after a larger blob
    # was removed, while still ignoring pure numeric runs like "0 10 20 30 40 50".
    def _strip_hash_run(m: re.Match) -> str:
        tokens = m.group(0).split()
        weird = sum(1 for t in tokens if _is_hash_run_weird_token(t))
        threshold = 1 if len(tokens) < 12 else 2
        return "" if weird >= threshold else m.group(0)

    text = _SPACED_HASH_RE.sub(_strip_hash_run, text)

    # ── B. Dense hash blobs (15+ char mixed-alnum single tokens) ─────────
    # A token is a hash blob if it: (a) is ≥15 chars, (b) mixes upper+lower+digit,
    # (c) is NOT a URL and NOT a known safe pattern.
    def _is_hash_blob(token: str) -> bool:
        t = token
        if len(t) < 15:
            return False
        if t.lower().startswith(('http', 'www', 'ftp')):
            return False
        if t.isalpha():
            return False
        if re.fullmatch(r'[\d]{4}\.\d+\w{0,5}', t):
            return False
        if re.search(r'^v?\d+\.\d+', t):
            return False
        has_upper = bool(re.search(r'[A-Z]', t))
        has_lower = bool(re.search(r'[a-z]', t))
        has_digit = bool(re.search(r'[0-9]', t))
        digit_ratio = sum(c.isdigit() for c in t) / len(t)
        return has_upper and has_lower and has_digit and digit_ratio > 0.12

    def _strip_hash_blob(m: re.Match) -> str:
        return "" if _is_hash_blob(m.group(1)) else m.group(0)

    text = _DENSE_HASH_RE.sub(_strip_hash_blob, text)

    # ── G. tXxxLl permutation-matrix label leaks ─────────────────────────
    text = _PERM_LABEL_RE.sub("", text)

    # ── H. arXiv fragment IDs ─────────────────────────────────────────────
    text = _ARXIV_FRAG_RE.sub("", text)

    # ── I. Orphaned header fragments ──────────────────────────────────────
    text = _HEADER_FRAG_RE.sub("", text)

    # ── K. Inline bare reference entries ──────────────────────────────────
    # "[12] J. Smith et al., CVPR 2023." embedded in body text.
    # Must run at block level (before sentence splitting) because the sentence
    # splitter would incorrectly split "[12] J." on the abbreviation period.
    text = _BARE_REF_INLINE_RE.sub("", text)

    # ── C. PDF line-break hyphens ─────────────────────────────────────────
    # "sig- nificance" → "significance". Space after hyphen discriminates
    # from intentional hyphens ("state-of-the-art").
    text = _PDF_HYPHEN_RE.sub(r'\1\2', text)

    # ── D. Double-letter OCR errors ───────────────────────────────────────
    text = _DOUBLE_O_OPT_RE.sub(r'o\1', text)
    text = _DOUBLE_S_SCENE_RE.sub(r's\1', text)

    # ── E. Parenthetical figure / table references ────────────────────────
    text = _PAREN_FIG_RE.sub("", text)

    # ── Final whitespace tidy ─────────────────────────────────────────────
    # 1. Dangling hyphen before double-space (left by header/hash removal):
    #    "at-  results" → "at results"  (hyphen dropped, single space kept)
    text = re.sub(r'(\b\w+)-(\s{2,})', r'\1 ', text)
    # 2. Terminal word-hyphen (orphan prefix at end of string):
    #    "... commu-" → "..."  (the prefix "commu" was the start of a hash-split word)
    text = re.sub(r'\s+\b[a-z]{2,10}-\s*$', ' ', text)
    text = re.sub(r'\(\s*\)', '', text)
    text = re.sub(r'\[\s*\]', '', text)
    text = re.sub(r'\s{2,}', ' ', text)
    text = re.sub(r'\s+([,\.])', r'\1', text)
    text = text.strip()

    return text


# ─────────────────────────────────────────────────────────────────────────────
# 3c.  SENTENCE-LEVEL PRE-FILTER  (v5 NEW — runs BEFORE semantic_chunk)
# ─────────────────────────────────────────────────────────────────────────────

def filter_sentences(text: str) -> str:
    """
    Remove individual corrupted sentences BEFORE chunking.

    This is the critical "intercept before damage" step:
    a single garbage sentence inside clean prose would pollute the whole
    chunk it lands in. We split, filter per sentence, then rejoin.

    Filter criteria (conservative — only drop sentences that are clearly bad):

    1. Alpha ratio < 0.35 AND text is not a recognised equation/formula block.
       Equation guard: sentence contains ≥2 Greek letters, or known equation
       keywords (e.g. "where", "∑", "∫", "∂"), or is very short (<40 chars).

    2. Gibberish token ratio > 0.40: more than 40% of tokens look like
       random mixed-alnum garbage (hash blob density).

    3. Bare reference entry pattern: "[12] J. Smith et al." — these slip
       through citation removal when they appear mid-paragraph.

    4. Orphaned header fragments: "*Corresponding Author..." lines.

    5. Control-char heavy: >10% of chars are non-printable after ctrl cleanup.

    PRESERVED:
    • Equations with λ, θ, π etc. (short, low alpha, but scientifically valid)
    • Hyperparameter lines: "We set λ=1.0, β=0.1" (short but meaningful)
    • Metric/result sentences that survived is_noise (already filtered upstream)
    """
    # Split on sentence boundaries (same logic as split_sentences, but lighter)
    # We use a simple period-space-Capital split to avoid re-importing the full
    # sentence tokeniser here.
    raw_sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z\"\(])', text)

    kept: List[str] = []
    for sent in raw_sentences:
        sent_stripped = sent.strip()
        if not sent_stripped:
            continue

        n_chars = len(sent_stripped)

        # ── Guard 1: very short sentences pass unconditionally ──────────────
        # Short fragments are low risk; dropping them can break context.
        if n_chars < 35:
            kept.append(sent_stripped)
            continue

        # ── Guard 2: equation / formula heuristic ─────────────────────────
        # If sentence looks like a formula, never drop it on alpha ratio alone.
        greek = len(re.findall(r'[αβγδεζηθικλμνξπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΠΡΣΤΥΦΧΨΩ∑∫∂]', sent_stripped))
        is_formula_like = (
            greek >= 2
            or bool(re.search(r'\b(where|such that|subject to|argmin|argmax|minimize|maximize)\b', sent_stripped, re.I))
            or bool(re.search(r'[∑∫∂∇∈∉⊂⊃∪∩≤≥≠≈∝]', sent_stripped))
        )

        # ── Filter 1: low alpha ratio (not formula) ───────────────────────
        alpha_ratio = sum(c.isalpha() for c in sent_stripped) / n_chars
        if alpha_ratio < 0.35 and not is_formula_like:
            continue

        # ── Filter 2: gibberish token density ─────────────────────────────
        if _gibberish_token_ratio(sent_stripped) > 0.40:
            continue

        if is_strong_garbage(sent_stripped):
            continue

        # ── Filter 3: bare reference entry ────────────────────────────────
        if _BARE_REF_RE.match(sent_stripped):
            # Extra check: bare refs have low alpha and end with year-like pattern
            if alpha_ratio < 0.55 or re.search(r'\b(19|20)\d{2}\b', sent_stripped):
                continue

        # ── Filter 4: orphaned header fragment ────────────────────────────
        if _HEADER_FRAG_RE.search(sent_stripped):
            continue

        kept.append(sent_stripped)

    return " ".join(kept)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  SECTION NORMALISATION
# ─────────────────────────────────────────────────────────────────────────────

def normalise_section(section: str) -> str:
    """
    Production-grade section normalization
    (Improved robustness without breaking existing logic)
    """

    if not section:
        return "other"

    #  Clean basic noise
    s = section.strip().lower()

    #  REMOVE SPECIAL CHARS (CRITICAL FIX)
    s = re.sub(r'[^a-z\s]', '', s)

    #  REMOVE EXTRA SPACES
    s = re.sub(r'\s+', ' ', s).strip()

    #  Reject garbage
    if len(s) < 3:
        return "other"

    if not s.isascii():
        return "other"

    # Exact / known alias lookup
    if s in _SECTION_MAP:
        return _SECTION_MAP[s]

    # Keyword rules
    if "abstract" in s:
        return "abstract"
    if "introduction" in s:
        return "introduction"
    if "conclusion" in s:
        return "conclusion"
    if "related" in s:
        return "related work"
    if "method" in s or "approach" in s or "methodology" in s or "proposed" in s:
        return "method"
    if "result" in s or "experiment" in s or "evaluation" in s or "benchmark" in s:
        return "results"
    if "ablation" in s:
        return "ablation study"
    if "implement" in s:
        return "implementation details"
    if "discussion" in s:
        return "discussion"
    if "limitation" in s:
        return "limitations"
    if "future" in s:
        return "future work"
    if "appendix" in s or "supplement" in s:
        return "supplementary"
    if "overview" in s or "preliminar" in s or "background" in s:
        return "overview"

    #  Strip numbering like "3.1"
    s_stripped = re.sub(r"^[\d]+(?:\.[\d]+)*\.", "", s).strip()
    if s_stripped and s_stripped != s:
        return normalise_section(s_stripped)

    #  Reject long garbage phrases
    if len(s.split()) > 5:
        return "other"

    #  FINAL SAFETY FILTER
    if len(s) < 4:
        return "other"

    return s


VALID_SECTIONS = {
    "abstract", "introduction", "related work",
    "method", "results", "discussion",
    "conclusion", "limitations", "future work",
    "implementation details", "ablation study",
    "overview", "supplementary", "other"
}

def enforce_section_whitelist(section: str) -> str:
    if section in VALID_SECTIONS:
        return section
    return "other"

# ─────────────────────────────────────────────────────────────────────────────
# 5.  NOISE / QUALITY FILTERING
# ─────────────────────────────────────────────────────────────────────────────

def is_noise(text: str) -> bool:
    """
    Returns True if the chunk is unsuitable for embedding.

    Design: cheapest checks first for throughput.
    Conservative: only drop content that is genuinely un-retrievable.

    v5 additions:
    • Control-character density check (catches null-byte-corrupted records)
    • Gibberish token ratio check (catches hash-blob-heavy chunks that
      survive alpha-ratio check because they mix real words with garbage)
    """
    # ── Word count ────────────────────────────────────────────────────────
    n = text.count(" ") + 1
    if n < 15:
        return True

    text_len = len(text)
    if text_len == 0:
        return True

    # ── v5: Control-character density ─────────────────────────────────────
    # A chunk with >5% non-printable chars is corrupted PDF binary data.
    ctrl_count = sum(1 for c in text if ord(c) < 32 and c not in ('\t', '\n', '\r'))
    if ctrl_count / text_len > 0.05:
        return True

    # ── Alpha ratio check (sample first 200 chars) ────────────────────────
    alpha = sum(1 for ch in text[:200] if ch.isalpha())
    if alpha / min(text_len, 200) < 0.40:
        return True

    # ── Structural table noise ────────────────────────────────────────────
    if text.count("|") > 5:
        return True

    # ── Metric/result table rows ("18.37 ↑ 1.96 ↓") ──────────────────────
    if METRIC_ROW_RE.search(text):
        return True

    # ── Dense percentage values (result tables) ───────────────────────────
    if DENSE_PCT_RE.search(text):
        return True

    # ── High digit density (>25% digits = likely a table row) ─────────────
    digit_count = sum(c.isdigit() for c in text)
    if digit_count / max(text_len, 1) > 0.25:
        return True

    # ── Equation-heavy ────────────────────────────────────────────────────
    if "[EQ]" in text:
        return True
    if text.count("\\") > 3 or text.count("_{") > 3:
        return True

    # ── Mostly numeric / symbolic ─────────────────────────────────────────
    if NUM_HEAVY_RE.match(text):
        return True

    # ── v5: Gibberish token ratio ──────────────────────────────────────────
    # Check only on shorter chunks (expensive on long text).
    # Threshold 0.35: more than 1 in 3 tokens is hash-like garbage.
    if n < 100 and _gibberish_token_ratio(text) > 0.35:
        return True

    # ── Highly repetitive (run only on shorter texts — expensive regex) ───
    if n < 80 and REPEAT_RE.search(text):
        return True

    return False


# ─────────────────────────────────────────────────────────────────────────────
# 6.  SENTENCE TOKENISER  (UNCHANGED from v2)
# ─────────────────────────────────────────────────────────────────────────────

def split_sentences(text: str) -> List[str]:
    raw = SENT_SPLIT_RE.split(text)

    merged: List[str] = []
    buf = ""
    for seg in raw:
        if buf:
            buf_words = buf.rstrip().rstrip(".!?").split()
            if buf_words:
                last_word = buf_words[-1].lower().rstrip(".")
                if last_word in _ABBREV_SET:
                    buf = buf + " " + seg
                    continue
        if buf:
            merged.append(buf)
        buf = seg
    if buf:
        merged.append(buf)

    sentences = []
    for s in merged:
        s = s.strip()
        if not s:
            continue
        if BULLET_HEADER_RE.search(s):
            bullets = BULLET_HEADER_RE.split(s)
            markers = BULLET_HEADER_RE.findall(s)
            for i, b in enumerate(bullets):
                b = b.strip()
                if not b:
                    continue
                if i < len(markers):
                    b = markers[i].strip() + " " + b
                sentences.append(b)
        else:
            sentences.append(s)

    return [s for s in sentences if len(s.split()) >= 3]


# ─────────────────────────────────────────────────────────────────────────────
# 7.  LONG-SENTENCE SPLITTER  (UNCHANGED from v2)
# ─────────────────────────────────────────────────────────────────────────────

def split_long_sentence(sentence: str, hard_cap: int) -> List[str]:
    words = sentence.split()
    if len(words) <= hard_cap:
        return [sentence]

    clause_boundaries = [",", ";", ":", "—", "–"]
    parts = [sentence]
    for delim in clause_boundaries:
        new_parts = []
        for part in parts:
            if len(part.split()) > hard_cap:
                sub = part.split(delim)
                reconstructed = []
                buf = ""
                for i, seg in enumerate(sub):
                    candidate = (buf + delim + seg) if buf else seg
                    if len(candidate.split()) <= hard_cap:
                        buf = candidate
                    else:
                        if buf:
                            reconstructed.append(buf.strip())
                        buf = seg
                if buf:
                    reconstructed.append(buf.strip())
                new_parts.extend(reconstructed)
            else:
                new_parts.append(part)
        parts = new_parts

    final = []
    for part in parts:
        part_words = part.split()
        if len(part_words) <= hard_cap:
            final.append(part)
        else:
            for i in range(0, len(part_words), hard_cap):
                chunk = " ".join(part_words[i:i + hard_cap])
                if chunk.strip():
                    final.append(chunk.strip())

    return [p for p in final if p.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# 8.  CORE CHUNKER  (UNCHANGED from v2 — DO NOT MODIFY)
# ─────────────────────────────────────────────────────────────────────────────

def semantic_chunk(
    text: str,
    target_max: int = CFG.target_max,
    hard_cap:   int = CFG.hard_cap,
    overlap_n:  int = CFG.overlap_sentences,
) -> List[str]:
    sentences = split_sentences(text)
    if not sentences:
        return []

    expanded: List[str] = []
    for sent in sentences:
        if len(sent.split()) > hard_cap:
            expanded.extend(split_long_sentence(sent, hard_cap))
        else:
            expanded.append(sent)
    sentences = expanded

    chunks: List[str] = []
    current: List[str] = []
    current_len: int = 0

    for sent in sentences:
        sent_len = len(sent.split())
        if current_len + sent_len > target_max and current:
            chunk_text = " ".join(current).strip()
            if chunk_text:
                chunks.append(chunk_text)
            overlap = current[-overlap_n:] if len(current) >= overlap_n else current[:]
            current = overlap + [sent]
            current_len = sum(len(s.split()) for s in current)
        else:
            current.append(sent)
            current_len += sent_len

    if current:
        chunk_text = " ".join(current).strip()
        if chunk_text:
            chunks.append(chunk_text)

    final: List[str] = []
    for ch in chunks:
        if len(ch.split()) > hard_cap:
            final.extend(split_long_sentence(ch, hard_cap))
        else:
            final.append(ch)

    return [c for c in final if c.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# 9.  PER-RECORD PROCESSOR
# ─────────────────────────────────────────────────────────────────────────────

def _section_hash(section: str) -> str:
    """4-char hex hash of section name — used in chunk_id to prevent collisions."""
    return hashlib.md5(section.encode()).hexdigest()[:4]


# Module-level counter: tracks how many chunks have been emitted per
# (paper_id, section) pair within a single worker batch.
# Resets between worker calls because each worker is a fresh process.
_CHUNK_COUNTER: Counter = Counter()

def remove_garbage_blocks(text: str) -> str:
    """
    Sentence-fragment-level garbage removal.
    Splits on '. ' boundaries and drops fragments where >30% of tokens
    are long-and-corrupted (low alpha ratio in a long token).
    Also strips any residual base64-like or latexit inline tags.

    NOTE: filter_sentences() is the primary sentence-level filter in v5.
    This function is kept as a secondary pass for garbage that arrives
    as multi-sentence blobs before sentence tokenisation.
    """
    lines = text.split(". ")
    clean_lines = []

    for line in lines:
        words = line.split()
        if not words:
            continue

        # Detect corrupted tokens: long AND mostly non-alpha
        weird = sum(
            1 for w in words
            if len(w) > 12 and sum(c.isalpha() for c in w) < len(w) * 0.5
        )
        if weird / len(words) > 0.3:
            continue

        # Strip compact base64-like tokens (≥20 chars, base64 charset)
        line = re.sub(r'[A-Za-z0-9+/]{20,}={0,2}', '', line)

        # Strip latexit inline tags
        line = re.sub(r'<\s*/?\s*latexit[^>]*>', '', line)

        clean_lines.append(line)

    return ". ".join(clean_lines)


def process_record(record: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """
    Per-record processing pipeline — v5.

    Stage order:
      0. Validate record (paper_id, is_table, min length, is_noise)
      1. Extract metadata
      2. clean_text()       — title strip, citations, email, whitespace
      3. URL removal
      4. fix_ocr_noise()    — char-break repair + font-split artifact repair
      5. remove_garbage_blocks() — fragment-level secondary sweep
      6. clean_deep()       — deep garbage (hashes, latexit, hyphens, etc.)
      7. COMMON_FIXES       — confirmed corpus typo dict
      8. filter_sentences() — sentence-level pre-filter (v5 NEW)
      9. Word-count + is_noise guard (post-clean)
     10. Title handling
     11. semantic_chunk()   — UNCHANGED core chunker
     12. Per-chunk quality gate + noise filter
     13. Build output records
    """
    raw_text = record.get("text", "").strip()
    meta     = record.get("metadata", {})

    # ─────────────────────────────────────────────
    # 0. VALIDATE RECORD
    # ─────────────────────────────────────────────
    paper_id = meta.get("paper_id")
    if not paper_id or len(str(paper_id)) < 5:
        return None

    if meta.get("is_table"):
        return None

    if not raw_text or len(raw_text.split()) < 20:
        return None

    if is_noise(raw_text):
        return None

    # ─────────────────────────────────────────────
    # 1. METADATA EXTRACTION
    # ─────────────────────────────────────────────
    paper_title  = meta.get("paper_title", "")
    section_raw  = meta.get("section", "")
    citations    = meta.get("citations", [])
    section_norm = normalise_section(section_raw)
    section_norm = enforce_section_whitelist(section_norm)
    is_important = section_norm in {"abstract", "introduction", "conclusion"}

    # ─────────────────────────────────────────────
    # 2. LIGHT CLEANING  (Stage 1)
    # ─────────────────────────────────────────────
    text = clean_text(raw_text, paper_title=paper_title)

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    if len(text.split()) < 20:
        return None

    # ─────────────────────────────────────────────
    # 3. OCR REPAIR  (Stage 2 — includes font-split in v5)
    # ─────────────────────────────────────────────
    text = fix_ocr_noise(text)

    # ─────────────────────────────────────────────
    # 4. GARBAGE BLOCK REMOVAL  (secondary sweep)
    # ─────────────────────────────────────────────
    text = remove_garbage_blocks(text)

    # ─────────────────────────────────────────────
    # 5. DEEP CLEANING  (Stage 3 — v5 comprehensive)
    # ─────────────────────────────────────────────
    text = clean_deep(text)

    # ─────────────────────────────────────────────
    # 6. CONFIRMED CORPUS TYPO FIXES
    # ─────────────────────────────────────────────
    # Covers dropped-first-letter OCR errors (e.g. "ptimization" = dropped 'o').
    # ooptimization / sscene(s) are already handled by clean_deep() above.
    # CRITICAL: use word-boundary regex, NOT str.replace — plain replace("cene","scene")
    # would corrupt already-fixed "scenes" back to "sscenes", and "optimization" → "ooptimization".
    _TYPO_FIXES = [
        (re.compile(r'(?<!\w)ptimization(?!\w)'),  "optimization"),
        (re.compile(r'(?<!\w)taret(?!\w)'),         "target"),
        (re.compile(r'(?<!\w)cene(?!\w)'),          "scene"),
        (re.compile(r'(?<!\w)texure(?!\w)'),        "texture"),
        (re.compile(r'(?<!\w)nderstood(?!\w)'),     "understood"),
        (re.compile(r'(?<!\w)ccuracy(?!\w)'),       "accuracy"),
        (re.compile(r'(?<!\w)mprovement(?!\w)'),    "improvement"),
    ]
    for pat, replacement in _TYPO_FIXES:
        text = pat.sub(replacement, text)

    if len(text.split()) < 20:
        return None

    if is_noise(text):
        return None

    # ─────────────────────────────────────────────
    # 7. SENTENCE-LEVEL PRE-FILTER  (Stage 4 — v5 NEW)
    # ─────────────────────────────────────────────
    text = filter_sentences(text)

    if len(text.split()) < 20:
        return None

    # ─────────────────────────────────────────────
    # 8. TITLE HANDLING
    # ─────────────────────────────────────────────
    def extract_title_from_text(t: str) -> str:
        first_line = t.split("\n")[0]
        return first_line[:120] if len(first_line.split()) > 4 else ""

    title_clean = clean_title(paper_title)
    if not title_clean:
        fallback    = extract_title_from_text(raw_text)
        title_clean = fallback or f"Paper {paper_id}"

    # ─────────────────────────────────────────────
    # 9. CHUNKING  (Stage 5 — UNCHANGED)
    # ─────────────────────────────────────────────
    effective_max = CFG.important_ceiling if is_important else CFG.target_max

    chunks = semantic_chunk(
        text,
        target_max=effective_max,
        hard_cap=CFG.hard_cap,
        overlap_n=CFG.overlap_sentences,
    )

    if not chunks:
        return None

    total    = len(chunks)
    sec_hash = _section_hash(section_norm)

    output_records = []

    # ─────────────────────────────────────────────
    # 10. PER-CHUNK QUALITY GATE  (Stage 6)
    # ─────────────────────────────────────────────
    for i, chunk in enumerate(chunks):
        n_words = len(chunk.split())

        if n_words < CFG.target_min or n_words > CFG.hard_cap:
            continue

        if is_noise(chunk):
            continue

        # Final gibberish check on individual chunk
        # (chunk may have been assembled from multiple sentences, some clean,
        #  some with residual garbage that only shows up at chunk level)
        if _gibberish_token_ratio(chunk) > 0.30:
            continue

        enriched_text = chunk

        uid      = hashlib.md5((chunk + paper_id).encode()).hexdigest()[:8]
        chunk_id = f"{paper_id}_{sec_hash}_{uid}"

        output_records.append({
            "text":     enriched_text,
            "raw_text": chunk,
            "metadata": {
                "chunk_id":      chunk_id,
                "doc_id":        paper_id,
                "paper_id":      paper_id,
                "paper_title":   title_clean,
                "section":       section_norm,
                "section_level": meta.get("section_level", 1),
                "page_range":    meta.get("page_range", ""),
                "source_file":   meta.get("source_file", ""),
                "parser_used":   meta.get("parser_used", ""),
                "chunk_index":   i,
                "total_chunks":  total,
                "token_estimate": n_words,
                "is_important":  is_important,
                "has_overlap":   (i > 0),
                "citations":     citations,
            }
        })

    return output_records if output_records else None

# ─────────────────────────────────────────────────────────────────────────────
# 10.  BATCH WORKER  (UNCHANGED structure from v2)
# ─────────────────────────────────────────────────────────────────────────────

def _worker_batch(batch: List[str]) -> tuple:
    global _CHUNK_COUNTER
    _CHUNK_COUNTER = Counter()   # reset per batch (each worker process is fresh)
    results = []
    stats   = Counter()

    for line in batch:
        line = line.strip()
        if not line:
            continue
        stats["total"] += 1
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            stats["parse_error"] += 1
            continue

        if record.get("metadata", {}).get("is_table"):
            stats["table_skip"] += 1
            continue
        chunks = process_record(record)
        if chunks:
            results.extend(chunks)
            stats["kept"] += len(chunks)
        else:
            stats["skipped"] += 1

    return results, stats


# ─────────────────────────────────────────────────────────────────────────────
# 11.  STREAMING READER  (UNCHANGED from v2)
# ─────────────────────────────────────────────────────────────────────────────

def iter_batches(filepath: Path, batch_size: int) -> Iterator[List[str]]:
    batch = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            batch.append(line)
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


# ─────────────────────────────────────────────────────────────────────────────
# 12.  STATISTICS REPORTER  (UNCHANGED from v2)
# ─────────────────────────────────────────────────────────────────────────────

def compute_and_report_stats(token_counts: List[int], total_stats: Counter, elapsed: float):
    if not token_counts:
        log.warning("No chunks produced – nothing to report.")
        return

    s = sorted(token_counts)
    n = len(s)

    def pct(p: float) -> int:
        return s[min(int(math.ceil(n * p / 100)) - 1, n - 1)]

    avg = sum(token_counts) / n
    med = s[n // 2]

    over180 = sum(1 for t in token_counts if t > 180)
    under60 = sum(1 for t in token_counts if t < 60)
    kept    = total_stats.get("kept", 0)
    imp_pct = (total_stats.get("important", 0) / kept * 100) if kept else 0

    # Duplicate chunk_id check (requires all records in memory — only in stats pass)
    sep = "═" * 62
    log.info("\n" + sep)
    log.info("  CHUNKING PIPELINE v3 — FINAL STATS")
    log.info(sep)
    log.info(f"  Input records        : {total_stats['total']:>10,}")
    log.info(f"  is_table skipped     : {total_stats['table_skip']:>10,}")
    log.info(f"  Output chunks        : {kept:>10,}")
    log.info(f"  Skipped (noise/short): {total_stats['skipped']:>10,}")
    log.info(f"  Parse errors         : {total_stats['parse_error']:>10,}")
    log.info(f"  Elapsed              : {elapsed:>9.1f}s")
    log.info(sep)
    log.info("  TOKEN DISTRIBUTION (word-count proxy)")
    log.info(f"  Mean                 : {avg:>10.1f}")
    log.info(f"  Median               : {med:>10}")
    log.info(f"  Min / Max            : {s[0]:>5} / {s[-1]}")
    log.info(f"  P5  / P25            : {pct(5):>5} / {pct(25)}")
    log.info(f"  P75 / P95 / P99      : {pct(75)} / {pct(95)} / {pct(99)}")
    log.info(sep)
    log.info("  QUALITY GATES")
    log.info(f"  Chunks > 180 tokens  : {over180:>10,}  ← must be 0")
    log.info(f"  Chunks < 60  tokens  : {under60:>10,}  ← must be 0")
    log.info(f"  Important chunks     : {imp_pct:>9.1f}%  (target 10–20%)")
    log.info(sep)

    grade_ok = True
    if over180 > 0:
        log.warning(f"  ⚠  {over180} chunks exceed 180-token hard cap!")
        grade_ok = False
    if under60 > 0:
        log.warning(f"  ⚠  {under60} chunks below 60-token floor!")
        grade_ok = False
    if not (108 <= avg <= 148):
        log.warning(f"  ⚠  Average {avg:.1f} outside 108–148 target range")
        grade_ok = False
    if grade_ok:
        log.info("  ✓  All quality gates passed — PRODUCTION READY")
    log.info(sep + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# 13.  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run(cfg: ChunkConfig = CFG):
    input_path  = Path(cfg.input_file)
    output_path = Path(cfg.output_file)

    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path.resolve()}")

    log.info(f"Input  : {input_path}")
    log.info(f"Output : {output_path}")
    log.info(f"Workers: {cfg.num_workers}  |  Batch: {cfg.batch_size}")

    total_lines   = sum(1 for _ in open(input_path, encoding="utf-8"))
    total_batches = math.ceil(total_lines / cfg.batch_size)

    total_stats      = Counter()
    all_token_counts: List[int] = []
    seen_chunk_ids:   set = set()
    dup_count = 0

    t0 = time.perf_counter()

    with open(output_path, "w", encoding="utf-8") as out_f:
        with ProcessPoolExecutor(max_workers=cfg.num_workers) as pool:
            futures = {
                pool.submit(_worker_batch, batch): batch
                for batch in iter_batches(input_path, cfg.batch_size)
            }

            pbar = tqdm(as_completed(futures), total=total_batches,
                        desc="Chunking v3", unit="batch")

            for future in pbar:
                records, stats = future.result()
                total_stats.update(stats)

                for rec in records:
                    # Deduplicate chunk_ids at write time (safety net)
                    cid = rec["metadata"]["chunk_id"]
                    if cid in seen_chunk_ids:
                        dup_count += 1
                        # Make it unique by appending a suffix
                        rec["metadata"]["chunk_id"] = f"{cid}_d{dup_count}"
                    seen_chunk_ids.add(cid)

                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    tok = rec["metadata"]["token_estimate"]
                    all_token_counts.append(tok)
                    if rec["metadata"].get("is_important"):
                        total_stats["important"] += 1

                pbar.set_postfix(chunks=total_stats["kept"],
                                 skipped=total_stats["skipped"])

    elapsed = time.perf_counter() - t0

    if dup_count:
        log.warning(f"  ⚠  {dup_count} chunk_id collisions auto-resolved")
    else:
        log.info("  ✓  Zero chunk_id duplicates")

    compute_and_report_stats(all_token_counts, total_stats, elapsed)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT  — no argparse, just run
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run(CFG)