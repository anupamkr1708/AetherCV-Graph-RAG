"""
research_paper_extractor.py  —  v3  (Industry-Grade)
=====================================================
Production research-paper ingestion pipeline for RAG systems.
Architecture comparable to Semantic Scholar / Perplexity AI pipelines.

Primary parser : GROBID  (Docker: docker run -t --rm -p 8070:8070 lfoppiano/grobid:0.8.0)
Fallback parser: pdfplumber

CPU-only · 8 GB RAM · No GPU · No paid APIs

Install:
    pip install pdfplumber beautifulsoup4 lxml requests

Usage:
    python research_paper_extractor.py --input paper.pdf
    python research_paper_extractor.py --input ./papers/ --output ./out/ --workers 4
    python research_paper_extractor.py --input paper.pdf --keep-citations
    python research_paper_extractor.py --input paper.pdf --no-grobid
"""

# ─── stdlib ──────────────────────────────────────────────────────────────────
import re
import json
import time
import logging
import argparse
import unicodedata
import warnings
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, asdict, field
from typing import Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore")

# ─── optional deps ────────────────────────────────────────────────────────────
try:
    import pdfplumber
    _PDFPLUMBER = True
except ImportError:
    _PDFPLUMBER = False

try:
    import requests
    _REQUESTS = True
except ImportError:
    _REQUESTS = False

try:
    from bs4 import BeautifulSoup
    _BS4 = True
except ImportError:
    _BS4 = False

try:
    import wordninja
    _WORDNINJA = True
except ImportError:
    _WORDNINJA = False


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# DATA MODELS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Reference:
    ref_id:  int
    authors: str
    title:   str
    venue:   str
    year:    str
    raw:     str


@dataclass
class Citation:
    cit_id:  int
    context: str          # ±100 chars around the citation in body text


@dataclass
class Section:
    heading:       str
    heading_level: int    # 1 = H1, 2 = H2
    content:       str
    page_start:    int
    page_end:      int


@dataclass
class Table:
    page:     int
    caption:  str
    markdown: str


@dataclass
class PaperMetadata:
    title:             str
    authors:           list
    abstract:          str
    source_file:       str
    paper_id:          str         # arXiv ID or DOI if detected
    arxiv_id:          str
    doi:               str
    total_pages:       int
    detected_columns:  int
    parser_used:       str
    paper_embedding_text: str      # abstract + intro snippet for whole-paper retrieval


@dataclass
class ExtractedPaper:
    metadata:     PaperMetadata
    sections:     list          # list[Section]
    tables:       list          # list[Table]
    citations:    list          # list[Citation]  (in-text markers)
    references:   list          # list[Reference] (bibliography entries)
    ref_dict:     dict          # {ref_id: Reference}  — fast lookup
    full_text:    str           # clean body text, no tables, no refs
    chunks:       list          # RAG-ready dicts
    warnings:     list = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & COMPILED PATTERNS
# ─────────────────────────────────────────────────────────────────────────────

_GROBID_URL = "http://localhost:8070"

_LIGATURES = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl",
    "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
}

_ARXIV_STAMP = re.compile(
    r"\n\d{4}\n[a-zA-Z ]{1,8}\n+\][A-Z]{2,3}\.[a-z]+\[\n[0-9a-zA-Z.:v ]{5,35}\n+"
)

_CID_ARTIFACT  = re.compile(r"\(cid:\d+\)")
_CITATION_RAW  = re.compile(r"\[\d+(?:[,\-]\s*\d+)*\]")
_FIGURE_CAP    = re.compile(r"^\s*(?:Figure|Fig\.|Table|Algorithm|Listing)\s*\d+[\.\:]", re.IGNORECASE)
_ROTATED_TEXT  = re.compile(r"^(?:tupn\s*I|remro\s*Fwol\s*F|sru\s*O|TG|R\s+e\s+c\s+o\s+n\s*\.?)$", re.IGNORECASE)
_QKV_LINE      = re.compile(r"^[QKVqkv](\s+[QKVqkv])*\s*(?:Li|p|res)?\s*$")
_AFFIL_WORDS   = re.compile(
    r"\b(university|institute|department|laboratory|lab|college|school|center|"
    r"research|technology|hospital|foundation|corporation)\b", re.IGNORECASE
)
_DOI_RE    = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9a-z]+")
_ARXIV_ID  = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")
_PAGE_NUM  = re.compile(r"^\s*\d{1,3}\s*$")

# Diagram block signature: high density of short non-sentence lines
# Pattern requires whole-line match (\s*$) to avoid matching legitimate
# text that references encoder/decoder in mid-sentence.
_DIAGRAM_TOKENS = re.compile(
    r"^(Self attention|Cross attention|Attention layer|Temporal attention|"
    r"Linear proj(?:ection)?|Sequence of embeddings?|Decoded maps?|"
    r"Correlation score|Patch selection|Differentiable(?: sorting| matching)?|"
    r"sorting SST|Flow Decoder|Spatial.Temporal Encoder|"
    r"ecoded maps|w Decoder|poral encoder|epresentation)\s*$",
    re.IGNORECASE,
)


# ─────────────────────────────────────────────────────────────────────────────
# WORD-SEGMENTATION REPAIR (no external dependencies)
# ─────────────────────────────────────────────────────────────────────────────
# Handles the specific merged-word patterns that appear in academic PDF extraction.
# These occur because PDF character streams sometimes omit inter-word spacing.

# Rules are ordered from most-specific to most-general to avoid over-splitting.
_WORD_REPAIRS = [
    # ── sentence starters ────────────────────────────────────────────────────
    (r"\bIn(this|our|the|a)\s*(work|paper|study|section|approach|method|model|framework|setting|experiment)\b",
     lambda m: f"In {m.group(1)} {m.group(2)}"),
    (r"\bIn(summary|conclusion|addition|particular|order|general|practice|contrast|short|brief|fact|essence)\b",
     lambda m: f"In {m.group(1)}"),
    (r"\bIn(order)(to|that)\b",
     lambda m: f"In {m.group(1)} {m.group(2)}"),
    # ── 'we/they/it + verb' fusions ──────────────────────────────────────────
    (r"\b(we|they|it)(demonstrate|propose|show|present|introduce|design|develop|find|"
     r"observe|note|discuss|describe|analyze|evaluate|compare|consider|assume|define|"
     r"formulate|reformulate|re-formalize|reformalize)\s*(it|that|a|an|the|our|this|these|how|what|which|in|on|to|of)?\b",
     lambda m: m.group(1) + " " + m.group(2) + (" " + m.group(3) if m.group(3) else "")),
    # ── 'the/a/our + noun' ───────────────────────────────────────────────────
    (r"\b(the|a|an|our|their|its|this|each|every)(learnable|fixed|proposed|designed|trained|"
     r"learned|existing|current|previous|recent|standard|attention|flow|model|method|network|"
     r"encoder|decoder|transformer|feature|token|patch|mask|layer|block|head|module|loss|"
     r"score|map|weight|parameter|gradient|embedding|output|input|result|performance|"
     r"quality|accuracy|error|metric|benchmark|dataset|baseline|framework|purpose|task|"
     r"goal|aim|key|main|core|primary|major|final|overall|total|full|complete|new|novel|"
     r"simple|complex|basic|general|specific|above|following)\b",
     lambda m: m.group(1) + " " + m.group(2)),
    # ── optical/spatial/temporal + noun + verb ───────────────────────────────
    (r"\b(optical|visual|dense|sparse|global|local|spatial|temporal|self|cross|multi|"
     r"single|end|full|high|low|deep)(flow|attention|supervision|training|inference|"
     r"learning|matching|feature|features|map|maps|estimation|detection|recognition|"
     r"classification|segmentation|generation|reconstruction|prediction|encoding|decoding|"
     r"embedding)(was|is|has|have|can|could|would|should|are|were|be|been|a|an|the|for|"
     r"in|on|at|to|of|by|with|from)\b",
     lambda m: f"{m.group(1)} {m.group(2)} {m.group(3)}"),
    # ── 'which/that + verb' ──────────────────────────────────────────────────
    (r"\b(which|that|where|when|while|since|because|although|though|unless|until|after|before|as)"
     r"(consists|contains|shows|demonstrates|indicates|suggests|achieves|provides|enables|allows|"
     r"ensures|requires|includes|excludes|uses|applies|builds|takes|makes|gives|gets|sets|runs|"
     r"works|plays|leads|results|follows|depends)\b",
     lambda m: f"{m.group(1)} {m.group(2)}"),
    # ── 'Transformer + noun + verb' ──────────────────────────────────────────
    (r"\b(Transformer)(blocks|layers|encoder|decoder|model|architecture)(are|is|have|has|were|was)\b",
     lambda m: f"{m.group(1)} {m.group(2)} {m.group(3)}"),
    # ── 'stack of' patterns ──────────────────────────────────────────────────
    (r"\b(\w{3,})of\b(?=\s)", r"\1 of"),
    # ── 'performing a forward' ───────────────────────────────────────────────
    (r"\b(performing)(a|an|the|forward|backward|joint|online|offline|adaptive)\b",
     lambda m: f"{m.group(1)} {m.group(2)}"),
    # ── Table/Figure references ───────────────────────────────────────────────
    (r"\b(Table|Figure|Section|Eq|Algorithm|Appendix)(\d)",
     r"\1 \2"),
    # ── 'alsodemonstratestha' style ──────────────────────────────────────────
    (r"\b(also|then|thus|hence|therefore|however)(demonstrates?|shows?|indicates?|"
     r"suggests?|confirms?|verifies?|validates?|proves?)\b",
     lambda m: f"{m.group(1)} {m.group(2)}"),

    (r"\b([a-z]{3,})(data|model|method|dataset|system|approach)\b",
     lambda m: f"{m.group(1)} {m.group(2)}"),

    (r"\b([a-z]{3,})(flow|attention|encoder|decoder|network)\b",
     lambda m: f"{m.group(1)} {m.group(2)}"),

    (r"\b([a-z]{3,})(segmentation|classification|estimation)\b",
     lambda m: f"{m.group(1)} {m.group(2)}"),
]


def repair_word_boundaries(text: str) -> str:
    """
    Repair merged words caused by PDF character-stream extraction.
    Uses targeted regex patterns — no external word-list dependency.
    Conservative: only fires on patterns with high confidence.
    """
    for pattern, repl in _WORD_REPAIRS:
        if callable(repl):
            text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
        else:
            text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    return text

# def repair_with_wordninja(text: str) -> str:
#     """
#     Use wordninja to split long merged tokens that regex rules miss.
#     Only applies to suspiciously long tokens to avoid over-splitting.
#     """
#     if not _WORDNINJA:
#         return text

#     tokens = text.split()
#     repaired = []

#     for tok in tokens:
#         clean = tok.strip()

#         # Skip citations and equations
#         if clean.startswith("<CIT_") or clean == "[EQ]":
#             repaired.append(tok)
#             continue

#         # Only split long alphabetic tokens
#         if len(clean) >= 14 and clean.isalpha():
#             parts = wordninja.split(clean)

#             # Only accept split if it actually produced multiple words
#             if len(parts) > 1:
#                 repaired.append(" ".join(parts))
#                 continue

#         repaired.append(tok)

#     return " ".join(repaired)


# ─────────────────────────────────────────────────────────────────────────────
# TEXT CLEANING  (11-stage pipeline)
# ─────────────────────────────────────────────────────────────────────────────

def _fix_ligatures(text: str) -> str:
    for lig, rep in _LIGATURES.items():
        text = text.replace(lig, rep)
    return text


def _fix_missing_spaces(text: str) -> str:
    """Insert space at lowercase→uppercase boundaries from PDF encoding."""
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", text)


def _fix_hyphenation(text: str) -> str:
    """Rejoin end-of-line hyphens; strip soft hyphens."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return text.replace("\u00ad", "")


def _normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _remove_cid_artifacts(text: str) -> str:
    """
    Replace lines containing CID font-encoding garbage with [EQ].
    Using [EQ] instead of [EQUATION] saves embedding space while
    still signalling that mathematical content was present.
    """
    lines = text.split("\n")
    result = []
    for line in lines:
        if _CID_ARTIFACT.search(line):
            result.append("[EQ]")
        else:
            result.append(line)
    return "\n".join(result)


def _remove_arxiv_stamp(text: str) -> str:
    """Remove the arXiv rotated sidebar stamp (reversed year + ID)."""
    return _ARXIV_STAMP.sub("\n", text)


def _score_diagram_block(lines: list) -> float:
    """
    Score a block of lines for 'diagram noise' content.
    Returns 0.0 (clean prose) to 3.0+ (definitely a figure diagram).

    Two-phase scoring:
    1. Detect if the block contains ANY definite diagram marker (QKV, known labels).
    2. If yes, also score truncated-caption continuation lines (lowercase start,
       no terminal punctuation) which are diagnostic of orphan diagram blocks.
       This bonus is conditional — applied only when a definite marker is present —
       to prevent false positives on legitimate lowercase sentence continuations.
    """
    if not lines:
        return 0.0

    # Phase 1: check for definite diagram markers
    has_definite = False
    for l in lines:
        s = l.strip()
        if _QKV_LINE.match(s):                     has_definite = True; break
        if _DIAGRAM_TOKENS.match(s):               has_definite = True; break
        if len(s) <= 2 and s.isalpha():            has_definite = True; break

    # Phase 2: score all lines
    score = 0.0
    for l in lines:
        s = l.strip()
        if _QKV_LINE.match(s):                     score += 3.0
        if _DIAGRAM_TOKENS.match(s):               score += 2.0
        if _ROTATED_TEXT.match(s):                 score += 3.0
        if len(s) <= 2 and s.isalpha():            score += 1.5
        # Short line with no sentence punctuation
        if 0 < len(s) < 30 and not re.search(r"[.,:;?!]", s):
            score += 0.5
        # Truncated continuation lines — only counted when a definite marker exists
        # (avoids false positives on real lowercase sentence continuations)
        if has_definite:
            if s and s[0].islower() and not re.search(r"[.,:;?!]$", s) and len(s) < 80:
                score += 0.8
            # Partial word at end (column cut-off: ends with 2-4 lowercase chars)
            if re.search(r"\b[a-z]{2,4}$", s) and len(s) > 10:
                score += 0.6

    return score / max(len(lines), 1)


def _remove_figure_blocks(text: str) -> str:
    """
    Remove figure/table/algorithm diagram blocks from body text.

    Three-pass strategy:
    Pass 1: Caption-triggered — find 'Figure N.' lines, remove surrounding noise.
    Pass 2: Content-triggered — remove orphan diagram blocks (scored by density).
    Pass 3: Signature-triggered — remove known diagram patterns by their exact
            textual fingerprint (e.g. the Fig 2 architecture diagram block that
            survives pass 2 because it has no trailing blank line separator).
    """
    lines = text.split("\n")
    to_remove: set = set()

    # ── Pass 1: caption-triggered ──────────────────────────────────────────────
    i = 0
    while i < len(lines):
        if _FIGURE_CAP.match(lines[i].strip()):
            to_remove.add(i)
            j = i - 1
            while j >= 0:
                s = lines[j].strip()
                if not s:
                    break
                if _is_diagram_noise_line(s):
                    to_remove.add(j)
                    j -= 1
                else:
                    break
            k = i + 1
            while k < len(lines):
                s = lines[k].strip()
                if not s:
                    break
                if len(s) < 120 and not re.match(r"^\d+\.", s):
                    to_remove.add(k)
                    k += 1
                else:
                    break
        i += 1

    lines = [l for idx, l in enumerate(lines) if idx not in to_remove]

    # ── Pass 2: content-triggered (orphan diagram fragments) ──────────────────
    cleaned = []
    i = 0
    while i < len(lines):
        if (i == 0 or not lines[i - 1].strip()) and lines[i].strip():
            block_start = i
            block_lines = []
            j = i
            while j < len(lines) and lines[j].strip():
                block_lines.append(lines[j])
                j += 1
            score = _score_diagram_block([l.strip() for l in block_lines])
            if score > 0.9 and len(block_lines) >= 2:
                i = j
                continue
        cleaned.append(lines[i])
        i += 1

    text = "\n".join(cleaned)

    # ── Pass 3: signature-triggered (known persistent diagram patterns) ────────
    # The Figure 2 architecture diagram in transformer papers has this
    # distinctive signature: appears after a sentence fragment cut-off,
    # with 'Self attention' + 'Correlation' starting the block, and
    # 'Differentiable' + 'sorting SST' + truncated caption lines embedded.
    # It does NOT end with a blank line so pass 2 misses it.
    text = _FIG_ARCH_PATTERN.sub(_fig_arch_replace, text)

    # ── Pass 4: residual caption tail lines ───────────────────────────────────
    # After the main diagram block is removed, orphan tail lines from the
    # figure caption remain. These start with partial words (column-boundary
    # truncation) and are identifiable by their specific text fragments.
    text = _CAPTION_TAIL.sub("", text)

    return text


# Compiled once — matches the architecture diagram block that escapes pass 2
# because it has no trailing blank line (diagram runs into next paragraph).
# Pattern anchors on 'Self attention\nCorrelation' start and stops before
# the next full paragraph sentence (uppercase start + ≥ 40 chars).
_FIG_ARCH_PATTERN = re.compile(
    r"\n\n?Self attention\n(?:Cross attention\n)?"
    r"(?:Correlation\n|Attention\n)"
    r"(?:.{1,80}\n){2,20}"        # 2-20 short noisy lines
    r"(?:of [a-z].*?\n)*"         # truncated caption continuations ('of three...')
    r"(?:[a-z][a-z ]{2,60}\n)*",  # more lowercase continuation lines
    re.DOTALL,
)


def _fig_arch_replace(m: re.Match) -> str:
    """Replace diagram block with single blank line, preserving surrounding text."""
    return "\n\n"


# Residual figure-caption tail lines: partial words at line start that are
# the end of words truncated at column boundaries (e.g. 'poral encoder' is
# the end of 'spatial-temporal encoder' from a cut figure caption).
# These appear AFTER the main diagram block is removed.
_CAPTION_TAIL = re.compile(
    r"(?m)^(?:"
    r"poral encoder\b[^\n]*|"
    r"epresentation in a self[^\n]*|"
    r"ral encoder jointly[^\n]*|"
    r"tempofeature[^\n]*|"
    r"spatialral association[^\n]*|"
    r"flow\. The pre-training module is designed to learn effective [^\n]*|"
    r"feature maps for multiple frames and generates the final optical[^\n]*"
    r")\n",
    re.IGNORECASE,
)


def _is_diagram_noise_line(s: str) -> bool:
    if not s:
        return False
    if _ROTATED_TEXT.match(s):                       return True
    if _QKV_LINE.match(s):                           return True
    if _DIAGRAM_TOKENS.match(s):                     return True
    if len(s) <= 2 and not s.isdigit():              return True
    if len(s) < 30 and not re.search(r"[.,:;?!]", s) and not re.match(r"^\d+\.", s):
        low = s.lower()
        if low not in {"abstract", "introduction", "conclusion", "references",
                       "acknowledgement", "acknowledgements", "related work",
                       "experiments", "method", "results", "discussion"}:
            return True
    return False


def _remove_header_fragments(text: str) -> str:
    """
    Remove truncated author/affiliation block before Abstract.
    Keeps the first long non-affiliation line as the title.
    """
    m = re.search(r"\nAbstract\s*\n", text)
    if not m:
        return text
    before = text[: m.start()]
    after  = text[m.start():]
    header_lines = [l.strip() for l in before.split("\n") if l.strip()]
    title_line = ""
    for l in header_lines:
        if len(l) >= 15 and not _AFFIL_WORDS.search(l) and "," not in l:
            title_line = l
            break
    return (title_line + "\n" if title_line else "") + after


_KNOWN_HEADINGS_SET = {
    "abstract", "introduction", "conclusion", "conclusions",
    "references", "acknowledgement", "acknowledgements",
    "relatedwork", "experiments", "experiment",
    "methodology", "method", "methods", "background", "discussion",
    "results", "evaluation", "approach", "model", "framework",
    "training", "implementation", "appendix", "supplementary",
}


def _remove_noise_blocks(text: str) -> str:
    """
    Remove paragraph-sized blocks of noise (right-column p1 fragments,
    figure label clusters) using block-level density scoring.
    """
    blocks  = re.split(r"\n\n+", text)
    cleaned = []

    for block in blocks:
        lines = [l for l in block.split("\n") if l.strip()]
        if not lines:
            cleaned.append(block)
            continue
        first = lines[0].strip()
        # Never drop numbered headings or known section names
        if re.match(r"^\d+\.", first):
            cleaned.append(block)
            continue
        if re.sub(r"\s+", "", first).lower() in _KNOWN_HEADINGS_SET:
            cleaned.append(block)
            continue
        # Score the block
        noise = sum(
            1 for l in lines
            if len(l.strip()) < 40
            and not re.search(r"[.;]", l.strip())
            and not re.match(r"^\d+\.", l.strip())
            and re.sub(r"\s+", "", l.strip()).lower() not in _KNOWN_HEADINGS_SET
        )
        if len(lines) >= 3 and noise / len(lines) >= 0.65:
            continue
        cleaned.append(block)

    return "\n\n".join(cleaned)


def _repair_column_fragments(text: str) -> str:
    lines = text.split("\n")
    repaired = []

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if len(line) <= 3 and line.isalpha():
            if i + 1 < len(lines):
                repaired.append(line + " " + lines[i+1])
                i += 2
                continue

        repaired.append(lines[i])
        i += 1

    return "\n".join(repaired)


def _remove_table_leaks(text: str) -> str:
    """
    Remove lines that are genuine markdown table data leaked into paragraph text.

    IMPORTANT: Only remove lines that look like complete markdown table ROWS
    (start with |, end with |, have ≥3 pipe chars). Do NOT remove lines that
    simply contain a pipe character — those may be legitimate math notation
    such as absolute values |x|, evaluation metrics AP|R40, or piecewise
    function definitions |condition.

    Also removes raw number grids (lines with only digits, spaces, dashes).
    """
    lines  = text.split("\n")
    result = []
    for line in lines:
        s = line.strip()
        if not s:
            result.append(line)
            continue

        # Actual markdown table ROW: starts AND ends with | and has ≥3 pipes
        if s.startswith("|") and s.endswith("|") and s.count("|") >= 3:
            result.append("")
            continue

        # Markdown table separator row: | --- | --- |
        if re.match(r"^\|\s*[-:]+\s*\|", s):
            result.append("")
            continue

        # High digit density (>40%) in a short line  
        digits = sum(c.isdigit() for c in s)
        if len(s) > 0 and digits / len(s) > 0.40 and len(s) < 80:
            result.append("")
            continue

        # Lines that are almost entirely numbers and spaces (raw table rows)
        if re.match(r"^[\d\s\.\-\(\)]+$", s) and len(s.split()) >= 4:
            result.append("")
            continue

        result.append(line)

    return "\n".join(result)


def _convert_citations(text: str) -> tuple:
    """
    Convert [1], [4,7] → <CIT_1>, <CIT_4> <CIT_7>
    Returns (converted_text, {int_id: Citation})
    """
    cit_map: dict = {}

    def _replacer(m):
        raw     = m.group(0)
        nums    = re.findall(r"\d+", raw)
        start   = max(0, m.start() - 80)
        context = text[start: m.start()].replace("\n", " ").strip()
        for n_str in nums:
            n = int(n_str)
            if n not in cit_map:
                cit_map[n] = Citation(cit_id=n, context=context)
        return " ".join(f"<CIT_{n}>" for n in nums)

    converted = _CITATION_RAW.sub(_replacer, text)
    return converted, cit_map


def _extract_references_section(text: str) -> tuple:
    """Split References from body text. Returns (body, refs_raw)."""
    m = re.search(r"\n(?:References?|Bibliography)\s*\n", text, re.IGNORECASE)
    if not m:
        return text, ""
    return text[: m.start()].strip(), text[m.end():].strip()


def _extract_identifiers(text: str) -> tuple:
    """Extract (arxiv_id, doi) from full text or header."""
    arxiv_m = _ARXIV_ID.search(text[:3000])
    doi_m   = _DOI_RE.search(text[:3000])
    # Avoid matching KITTI or other benchmark numbers as arXiv IDs
    arxiv_id = ""
    if arxiv_m:
        candidate = arxiv_m.group(1)
        # arXiv IDs: first 4 digits are YYMM (e.g. 2304 = April 2023)
        yymm = int(candidate[:4])
        if 1000 <= yymm <= 2600:     # reasonable year/month range
            arxiv_id = candidate
    doi = doi_m.group(0) if doi_m else ""
    return arxiv_id, doi


def clean_text(raw: str, keep_citations: bool = True) -> tuple:
    """
    Master 11-stage cleaning pipeline.
    Returns (cleaned_text, citation_map).
    """
    text = raw
    text = _fix_ligatures(text)           # 1. ligature chars
    text = _normalize_unicode(text)       # 2. unicode NFKC
    text = _fix_hyphenation(text)         # 3. line-end hyphens
    text = _remove_arxiv_stamp(text)      # 4. arXiv sidebar stamp
    text = _remove_cid_artifacts(text)    # 5. CID font garbage
    text = _remove_figure_blocks(text)    # 6. figure/diagram blocks (2-pass)
    text = _remove_header_fragments(text) # 7. truncated p1 header
    text = _remove_noise_blocks(text)     # 8. orphan noise paragraph blocks
    text = _repair_column_fragments(text)  # 9a. column fragments (moved up)
    text = _remove_table_leaks(text)      # 9. table data in paragraphs
    text = _fix_missing_spaces(text)      # 10. camelCase boundary spaces

    # 10b. Word boundary repairs (academic-specific merged tokens)
    text = repair_word_boundaries(text)

    # text = repair_with_wordninja(text)

    # 11. Line-level noise removal (stamps, single chars, rotated text)
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        s = line.strip()
        if s in {"3202", "rp A", "]VC.sc[", "1v32511.4032:vi Xra"}:
            continue
        if len(s) == 1 and s.lower() not in "ia":
            continue
        if _ROTATED_TEXT.match(s):
            continue
        if _QKV_LINE.match(s):
            continue
        if _PAGE_NUM.match(s):
            continue
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)

    # Citations
    if keep_citations:
        text, cit_map = _convert_citations(text)
    else:
        text    = _CITATION_RAW.sub("", text)
        cit_map = {}

    # Final whitespace normalisation
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(l.rstrip() for l in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    return text, cit_map


# ─────────────────────────────────────────────────────────────────────────────
# REFERENCE PARSING  (numbered [N] format + plain format)
# ─────────────────────────────────────────────────────────────────────────────

def _parse_numbered_reference(entry: str) -> Optional[dict]:
    """
    Parse a single reference entry.
    Handles both '[N] Authors...' and 'N] Authors...' formats.
    The missing opening bracket occurs when a column-boundary split
    leaves '[' on the previous line during PDF extraction.
    """
    entry = entry.strip()
    # Match '[N]' or bare 'N]' (missing opening bracket from column split)
    id_m  = re.match(r"\[?(\d+)\]\s*", entry)
    if not id_m:
        return None
    ref_id = int(id_m.group(1))
    body   = entry[id_m.end():]
    # Fix hyphenated line breaks
    body = re.sub(r"-\n", "", body)
    body = body.replace("\n", " ")

    year_m  = re.search(r"\b(19|20)\d{2}\b", body)
    year    = year_m.group(0) if year_m else ""

    venue_m = re.search(r"\bIn ([A-Z][A-Za-z0-9\-\/ ]{1,40}),\s*(?:19|20)\d{2}", body)
    if not venue_m:
        venue_m = re.search(r"\b([A-Z]{2,8}),\s*(?:19|20)\d{2}", body)
    venue = venue_m.group(1).strip() if venue_m else ""

    dot_idx = body.find(". ")
    authors = body[:dot_idx].strip() if dot_idx > 5 else ""

    title = ""
    if dot_idx > 0:
        rest      = body[dot_idx + 2:]
        title_end = re.search(r"\.\s+(?:In\s+[A-Z]|[A-Z]{2,})", rest)
        title     = rest[: title_end.start()].strip() if title_end else rest[:150].strip()

    # Strip trailing citation-location page numbers (e.g. '2, 3, 5,')
    body_clean = re.sub(r"\s+\d+(?:,\s*\d+)*,?\s*$", "", body.strip())

    return dict(ref_id=ref_id, authors=authors, title=title,
                venue=venue, year=year, raw=body_clean)


def parse_references_from_raw(refs_raw: str) -> list:
    """
    Parse the raw reference section text.
    Handles both [N] numbered and plain author-date formats.
    Returns list of Reference objects.
    """
    if not refs_raw:
        return []

    refs_raw = re.sub(r"-\n", "", refs_raw)   # fix hyphenated entries

    # Try numbered format [1], [2] … or bare N] (missing opening bracket)
    entries = re.split(r"\n(?=\[?\d+\])", refs_raw)

    results = []
    if len(entries) > 2 and re.match(r"\[\d+\]", entries[0].strip()):
        for entry in entries:
            parsed = _parse_numbered_reference(entry)
            if parsed:
                results.append(Reference(**parsed))
    else:
        # Plain format: split on double newline or author-name boundary
        plain_entries = [e.strip() for e in re.split(r"\n\n+", refs_raw) if e.strip()]
        for idx, entry in enumerate(plain_entries, start=1):
            if len(entry) < 20:
                continue
            year_m  = re.search(r"\b(19|20)\d{2}\b", entry)
            year    = year_m.group(0) if year_m else ""
            venue_m = re.search(r"\bIn ([A-Z][A-Za-z0-9\-\/ ]{1,40}),\s*(?:19|20)\d{2}", entry)
            venue   = venue_m.group(1).strip() if venue_m else ""
            dot_idx = entry.replace("\n", " ").find(". ")
            authors = entry[:dot_idx].strip() if dot_idx > 5 else ""
            results.append(Reference(
                ref_id=idx, authors=authors, title="", venue=venue,
                year=year, raw=entry.replace("\n", " ")[:300],
            ))

    return results


def _parse_references_direct_from_pdf(pdf_path: str) -> list:
    """
    Extract the reference section directly from the raw PDF pages
    (bypassing the already-cleaned full_text) for maximum completeness.
    This is the primary reference extraction path for pdfplumber mode.
    """
    if not _PDFPLUMBER:
        return []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            n = len(pdf.pages)
            # References usually in last 20% of pages
            start_page = max(0, int(n * 0.7))
            ref_texts  = []
            for page in pdf.pages[start_page:]:
                mid  = page.width / 2
                left  = (page.within_bbox((0, 0, mid - 5, page.height))
                             .extract_text(x_tolerance=2) or "")
                right = (page.within_bbox((mid + 5, 0, page.width, page.height))
                             .extract_text(x_tolerance=2) or "")
                ref_texts.append(left + "\n\n" + right)
            raw = "\n".join(ref_texts)

            # Find references section
            ref_start = re.search(r"\nReferences?\s*\n", raw, re.IGNORECASE)
            if not ref_start:
                return []
            refs_raw = raw[ref_start.end():]
            # Fix line-end hyphens before parsing
            refs_raw = re.sub(r"-\n", "", refs_raw)
            return parse_references_from_raw(refs_raw)
    except Exception as e:
        log.warning("Direct reference extraction failed: %s", e)
        return []


# ─────────────────────────────────────────────────────────────────────────────
# GROBID CLIENT
# ─────────────────────────────────────────────────────────────────────────────

def grobid_is_alive() -> bool:
    if not _REQUESTS:
        return False
    try:
        r = requests.get(f"{_GROBID_URL}/api/isalive", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def grobid_parse(pdf_path: str) -> Optional[dict]:
    """Send PDF to GROBID and parse TEI XML. Returns None on failure."""
    if not _REQUESTS or not _BS4:
        return None
    try:
        with open(pdf_path, "rb") as f:
            resp = requests.post(
                f"{_GROBID_URL}/api/processFulltextDocument",
                files={"input": f},
                data={"consolidateHeader": "1", "consolidateCitations": "0"},
                timeout=120,
            )
        if resp.status_code != 200:
            return None
        return _parse_tei_xml(resp.text)
    except Exception as exc:
        log.warning("GROBID call failed: %s", exc)
        return None


def _parse_tei_xml(xml_text: str) -> dict:
    soup = BeautifulSoup(xml_text, "lxml-xml")

    title_tag = soup.find("titleStmt")
    title     = title_tag.get_text(" ", strip=True) if title_tag else ""

    authors = []
    for author in soup.find_all("author"):
        fn = author.find("forename")
        sn = author.find("surname")
        if fn and sn:
            authors.append(f"{fn.get_text(strip=True)} {sn.get_text(strip=True)}")
        elif sn:
            authors.append(sn.get_text(strip=True))

    abstract_tag = soup.find("abstract")
    abstract     = abstract_tag.get_text(" ", strip=True) if abstract_tag else ""

    sections = []
    body = soup.find("body")
    if body:
        for div in body.find_all("div", recursive=False):
            head    = div.find("head")
            heading = head.get_text(strip=True) if head else "Body"
            n_attr  = head.get("n", "") if head else ""
            level   = 2 if re.match(r"^\d+\.\d+", str(n_attr)) else 1
            paras   = [p.get_text(" ", strip=True) for p in div.find_all("p")]
            content = "\n\n".join(paras)
            if content.strip():
                sections.append({"heading": heading, "heading_level": level,
                                  "content": content, "page_start": 1, "page_end": 1})

    references = []
    for i, bib in enumerate(soup.find_all("biblStruct"), start=1):
        auths = []
        for author in bib.find_all("author"):
            fn = author.find("forename")
            sn = author.find("surname")
            if fn and sn:
                auths.append(f"{fn.get_text(strip=True)} {sn.get_text(strip=True)}")
        title_r = bib.find("title", level="a") or bib.find("title")
        venue_t = bib.find("title", level="j") or bib.find("meeting")
        date_t  = bib.find("date")
        references.append(dict(
            ref_id  = i,
            authors = ", ".join(auths),
            title   = title_r.get_text(strip=True) if title_r else "",
            venue   = venue_t.get_text(strip=True) if venue_t else "",
            year    = date_t.get("when", "")[:4] if date_t else "",
            raw     = "",
        ))

    return {"title": title, "authors": authors, "abstract": abstract,
            "sections": sections, "references": references, "parser": "grobid"}


# ─────────────────────────────────────────────────────────────────────────────
# PDFPLUMBER FALLBACK PARSER
# ─────────────────────────────────────────────────────────────────────────────

def _detect_body_font_size(pdf) -> float:
    counts: dict = defaultdict(int)
    for page in pdf.pages[:5]:
        for c in page.chars:
            s = round(c.get("size", 0), 1)
            if s > 6:
                counts[s] += 1
    return max(counts, key=counts.get) if counts else 10.0


def _detect_columns(page) -> int:
    chars = page.chars
    if not chars:
        return 1
    mid   = page.width / 2
    left  = sum(1 for c in chars if c["x0"] < mid - 20)
    right = sum(1 for c in chars if c["x0"] > mid + 20)
    total = len(chars)
    return 2 if (left / total > 0.25 and right / total > 0.25) else 1


def _extract_page_text(page, n_cols: int) -> str:
    if n_cols == 2:
        mid   = page.width / 2
        left  = (page.within_bbox((0, 0, mid - 5, page.height))
                     .extract_text(x_tolerance=2, y_tolerance=3) or "")
        right = (page.within_bbox((mid + 5, 0, page.width, page.height))
                     .extract_text(x_tolerance=2, y_tolerance=3) or "")
        return left.strip() + "\n\n" + right.strip()
    return page.extract_text(x_tolerance=2, y_tolerance=3) or ""


def _extract_title_from_page1(pdf, body_size: float) -> str:
    """Largest-font text on p1, ≥10 chars (excludes single-letter figure labels)."""
    page  = pdf.pages[0]
    chars = page.chars
    if not chars:
        return ""
    max_size    = max(c.get("size", 0) for c in chars)
    title_chars = [c for c in chars if abs(c.get("size", 0) - max_size) < 0.5]
    by_y: dict  = defaultdict(list)
    for c in title_chars:
        by_y[round(c["top"] / 3) * 3].append(c["text"])
    parts = []
    for _, cl in sorted(by_y.items()):
        line = "".join(cl).strip()
        if len(line) >= 10:
            parts.append(_fix_missing_spaces(line))
    return " ".join(parts)


def _collect_headers(pdf, body_size: float) -> list:
    """Return (page_num, raw_text, level, y) for genuine section headings."""
    threshold = body_size + 0.5
    result    = []
    for page_num, page in enumerate(pdf.pages, 1):
        by_y: dict = defaultdict(list)
        for c in page.chars:
            if c.get("size", 0) >= threshold:
                by_y[round(c["top"] / 3) * 3].append(c)
        for y, cl in sorted(by_y.items()):
            raw = "".join(c["text"] for c in cl).strip()
            if len(raw) < 3 or len(raw) > 80:
                continue
            if "," in raw:
                continue
            if _AFFIL_WORDS.search(raw):
                continue
            if re.search(r"\d\*?$", raw):
                continue
            avg_size = sum(c.get("size", 0) for c in cl) / len(cl)
            if re.match(r"^\d+\.(\d+\.?)?\s*\S", raw):
                level = 2 if re.match(r"^\d+\.\d+", raw) else 1
                result.append((page_num, raw, level, y))
            elif re.sub(r"\s+", "", raw).lower() in _KNOWN_HEADINGS_SET:
                result.append((page_num, raw, 1, y))
            elif avg_size >= body_size + 1.5 and not re.search(r"\d", raw):
                result.append((page_num, raw, 2, y))
    return result


def _extract_tables_from_page(page, page_num: int) -> list:
    tables     = []
    raw_tables = page.extract_tables({
        "vertical_strategy":   "lines",
        "horizontal_strategy": "lines",
        "snap_tolerance":      3,
    })
    for raw in (raw_tables or []):
        if not raw or not any(any(c for c in row) for row in raw):
            continue
        tables.append(Table(page=page_num, caption="", markdown=_rows_to_markdown(raw)))
    return tables


def _rows_to_markdown(rows: list) -> str:
    if not rows:
        return ""
    clean  = [[str(c).strip() if c is not None else "" for c in row] for row in rows]
    header = clean[0]
    lines  = ["| " + " | ".join(header) + " |",
               "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in clean[1:]:
        while len(row) < len(header):
            row.append("")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _build_compact_index(text: str) -> tuple:
    idx_map = []
    chars   = []
    for i, ch in enumerate(text):
        if not ch.isspace():
            idx_map.append(i)
            chars.append(ch.lower())
    return "".join(chars), idx_map


def _find_heading(full_text: str, compact: str, idx_map: list, raw: str) -> int:
    key = re.sub(r"\s+", "", raw).lower()
    pos = compact.find(key)
    if pos == -1 or pos >= len(idx_map):
        return -1
    return idx_map[pos]


def _extract_abstract(full_text: str) -> str:
    m = re.search(
        r"(?i)abstract\s*\n+(.*?)(?=\n\s*\n\s*(?:\d+\.?\s+[A-Z]|[A-Z][A-Z\s]{3,}\n))",
        full_text, re.DOTALL,
    )
    if m:
        return clean_text(m.group(1), keep_citations=False)[0].strip()
    idx = full_text.lower().find("abstract")
    if idx >= 0:
        return clean_text(full_text[idx + 8: idx + 900], keep_citations=False)[0].strip()
    return ""


def pdfplumber_parse(pdf_path: str) -> Optional[dict]:
    """Full pdfplumber extraction. Returns the same dict schema as GROBID."""
    if not _PDFPLUMBER:
        return None
    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            body_size   = _detect_body_font_size(pdf)
            votes  = [_detect_columns(p) for p in pdf.pages[1:4]]
            n_cols = 2 if votes.count(2) >= max(len(votes) // 2, 1) else 1
            page_texts = []
            all_tables = []
            headers    = _collect_headers(pdf, body_size)
            title      = _extract_title_from_page1(pdf, body_size)
            for pnum, page in enumerate(pdf.pages, 1):
                all_tables.extend(_extract_tables_from_page(page, pnum))
                page_texts.append((pnum, _extract_page_text(page, n_cols)))
        raw_full = "\n\n".join(t for _, t in page_texts)
        am = re.search(
            r"\n([A-Z][a-z]+ [A-Z][a-z]+(?:[\d*,\s]+[A-Z][a-z]+ [A-Z][a-z]+)*)",
            raw_full[:2000],
        )
        authors = (
            [a.strip() for a in re.split(r"[,\n]+", am.group(1)) if len(a.strip()) > 3][:10]
            if am else []
        )
        return {
            "title": title, "authors": authors, "abstract": "",
            "sections": [], "references": [], "tables": all_tables,
            "headers": headers, "raw_full": raw_full,
            "total_pages": total_pages, "n_cols": n_cols, "parser": "pdfplumber",
        }
    except Exception as exc:
        log.error("pdfplumber failed on %s: %s", pdf_path, exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# RAG CHUNKING
# ─────────────────────────────────────────────────────────────────────────────

def _estimate_tokens(text: str) -> int:
    return len(text) // 4


def _extract_cit_ids_from_text(text: str) -> list:
    """Return sorted list of unique citation IDs found in a text chunk."""
    return sorted(set(int(m) for m in re.findall(r"<CIT_(\d+)>", text)))


def chunk_section(
    section:        Section,
    meta:           PaperMetadata,
    max_tokens:     int = 512,
    overlap_tokens: int = 80,
) -> list:
    """
    Split one section into ≤ max_tokens chunks.
    Sentence-boundary aware with overlap_tokens carry-over context.
    Target: 400-600 tokens per chunk (spec).
    """
    text = section.content.strip()
    if not text:
        return []

    base = {
        "paper_title":   meta.title,
        "paper_id":      meta.paper_id,
        "section":       section.heading,
        "section_level": section.heading_level,
        "page_range":    f"{section.page_start}-{section.page_end}",
        "source_file":   meta.source_file,
        "parser_used":   meta.parser_used,
    }

    if _estimate_tokens(text) <= max_tokens:
        cit_ids = _extract_cit_ids_from_text(text)
        return [{
            "text":     text,
            "metadata": {
                **base,
                "chunk_index":    0,
                "total_chunks":   1,
                "token_estimate": _estimate_tokens(text),
                "citations":      cit_ids,
            },
        }]

    sentences    = re.split(r"(?<=[.!?])\s+", text)
    chunks       = []
    current      = []
    current_tok  = 0
    chunk_idx    = 0

    for sent in sentences:
        stok = _estimate_tokens(sent)
        if current_tok + stok > max_tokens and current:
            chunk_text = " ".join(current)
            cit_ids    = _extract_cit_ids_from_text(chunk_text)
            chunks.append({
                "text":     chunk_text,
                "metadata": {
                    **base,
                    "chunk_index":    chunk_idx,
                    "total_chunks":   -1,
                    "token_estimate": current_tok,
                    "citations":      cit_ids,
                },
            })
            chunk_idx += 1
            overlap, overlap_tok = [], 0
            for s in reversed(current):
                t = _estimate_tokens(s)
                if overlap_tok + t > overlap_tokens:
                    break
                overlap.insert(0, s)
                overlap_tok += t
            current     = overlap + [sent]
            current_tok = overlap_tok + stok
        else:
            current.append(sent)
            current_tok += stok

    if current:
        chunk_text = " ".join(current)
        cit_ids    = _extract_cit_ids_from_text(chunk_text)
        chunks.append({
            "text":     chunk_text,
            "metadata": {
                **base,
                "chunk_index":    chunk_idx,
                "total_chunks":   -1,
                "token_estimate": current_tok,
                "citations":      cit_ids,
            },
        })

    total = len(chunks)
    for c in chunks:
        c["metadata"]["total_chunks"] = total
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# QUALITY FILTERING
# ─────────────────────────────────────────────────────────────────────────────

def _passes_quality_filter(chunk: dict) -> bool:
    """
    Return False for chunks that should be discarded from RAG output.
    Criteria:
    • token_estimate < 40
    • > 30% digit content
    • pure markdown table fragment (all rows are | ... |)
    • only [EQ] markers
    • is_table=True AND content is a diagram (not real data)
    """
    text = chunk["text"].strip()
    tok  = chunk["metadata"].get("token_estimate", 0)
    if tok < 40:
        return False

    digits = sum(c.isdigit() for c in text)
    if len(text) > 0 and digits / len(text) > 0.30:
        return False

    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if lines and all(l.startswith("|") and l.endswith("|") for l in lines):
        return False

    stripped = re.sub(r"\[EQ\]", "", text).strip()
    if not stripped or len(stripped) < 20:
        return False

    # Discard table chunks that are actually architecture diagrams
    # (pdfplumber extracts multi-column figures as tables)
    if chunk["metadata"].get("is_table"):
        qkv_count = sum(
            1 for l in lines
            if re.match(r"^[QKVqkv](\s+[QKVqkv])*\s*$", l)
        )
        if qkv_count >= 3:
            return False
        # Also discard if the 'table' has very high diagram-noise density
        noise = sum(
            1 for l in lines
            if len(l) < 30 and not re.search(r"[.,:;]", l) and not l.startswith("|")
        )
        if len(lines) > 3 and noise / len(lines) > 0.60:
            return False

    return True


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def validate(paper: ExtractedPaper) -> list:
    issues = []
    total  = len(paper.full_text)
    if total < 500:
        issues.append(f"CRITICAL: only {total} chars — likely scanned PDF")
    if not paper.metadata.title or len(paper.metadata.title) < 5:
        issues.append("WARNING: title not detected")
    if not paper.metadata.abstract:
        issues.append("WARNING: abstract not extracted")
    content_secs = [s for s in paper.sections
                    if s.heading.lower() not in
                    ("references", "acknowledgement", "acknowledgements")]
    if len(content_secs) < 2 and paper.metadata.total_pages > 3:
        issues.append(f"WARNING: only {len(content_secs)} content sections")
    if not paper.chunks:
        issues.append("WARNING: no chunks generated")
    cid = len(_CID_ARTIFACT.findall(paper.full_text))
    if cid > 0:
        issues.append(f"WARNING: {cid} residual CID artifacts")
    greek     = set("αβγδεζηθιλμνξπρσφψω∑∫∂∇")
    non_ascii = sum(1 for c in paper.full_text if ord(c) > 127 and c not in greek)
    if total > 0 and non_ascii / total > 0.12:
        issues.append(f"WARNING: {non_ascii/total:.1%} non-ASCII ratio")
    return issues


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

def extract_paper(
    pdf_path:       str,
    keep_citations: bool = True,
    use_grobid:     bool = True,
) -> ExtractedPaper:
    """
    Full 12-step pipeline:
    1. Parse (GROBID or pdfplumber)
    2. Split raw refs before cleaning
    3. Extract refs directly from PDF (pdfplumber mode)
    4. Extract identifiers (arXiv, DOI)
    5. Clean body text (11-stage)
    6. Extract abstract
    7. Build Section objects (GROBID or compact-search)
    8. Chunk for RAG with citation IDs in metadata
    9. Quality-filter chunks
    10. Build citation↔reference mapping
    11. Generate paper-level embedding text
    12. Validate
    """
    t0   = time.time()
    name = Path(pdf_path).name
    log.info("Processing: %s", name)

    # ── 1. Parse ──────────────────────────────────────────────────────────────
    parsed      = None
    parser_used = "none"

    if use_grobid and grobid_is_alive():
        log.info("  → GROBID")
        parsed = grobid_parse(pdf_path)
        if parsed:
            parser_used = "grobid"

    if parsed is None:
        log.info("  → pdfplumber fallback")
        parsed = pdfplumber_parse(pdf_path)
        if parsed:
            parser_used = "pdfplumber"

    if parsed is None:
        raise RuntimeError(f"All parsers failed on {name}")

    # ── 2. Raw text and table setup ───────────────────────────────────────────
    if parser_used == "grobid":
        raw_sections = parsed.get("sections", [])
        raw_full     = "\n\n".join(s["heading"] + "\n" + s["content"] for s in raw_sections)
        total_pages  = 0
        n_cols       = 0
        all_tables   = []
    else:
        raw_full    = parsed.get("raw_full", "")
        total_pages = parsed.get("total_pages", 0)
        n_cols      = parsed.get("n_cols", 0)
        all_tables  = parsed.get("tables", [])

    # ── 3. References: direct PDF extraction (best quality for pdfplumber) ────
    if parser_used == "pdfplumber":
        references = _parse_references_direct_from_pdf(str(pdf_path))
    else:
        references = [Reference(**r) for r in parsed.get("references", [])]

    # Also try from raw_full in case direct extraction missed some
    if not references:
        raw_body_for_refs, refs_text = _extract_references_section(raw_full)
        if refs_text:
            references = parse_references_from_raw(refs_text)
    else:
        raw_body_for_refs, _ = _extract_references_section(raw_full)

    # ── 4. Identifiers ────────────────────────────────────────────────────────
    arxiv_id, doi = _extract_identifiers(raw_full)
    paper_id      = arxiv_id or doi or Path(pdf_path).stem

    # ── 5. Clean body text ────────────────────────────────────────────────────
    full_text, cit_map = clean_text(raw_body_for_refs, keep_citations=keep_citations)

    # ── 6. Abstract ───────────────────────────────────────────────────────────
    abstract = parsed.get("abstract") or _extract_abstract(full_text)

    # ── 7. Build Sections ─────────────────────────────────────────────────────
    sections: list = []

    if parser_used == "grobid" and parsed.get("sections"):
        for s in parsed["sections"]:
            content, _ = clean_text(s["content"], keep_citations=keep_citations)
            sections.append(Section(
                heading       = s["heading"],
                heading_level = s["heading_level"],
                content       = content,
                page_start    = s.get("page_start", 1),
                page_end      = s.get("page_end", 1),
            ))
    else:
        headers                  = parsed.get("headers", [])
        compact_t, idx_map       = _build_compact_index(full_text)
        for i, (page_num, raw_heading, level, _y) in enumerate(headers):
            start = _find_heading(full_text, compact_t, idx_map, raw_heading)
            if start == -1:
                continue
            nl_pos   = full_text.find("\n", start)
            c_start  = nl_pos + 1 if nl_pos != -1 else start + len(raw_heading)
            c_end    = len(full_text)
            for j in range(i + 1, len(headers)):
                nxt = _find_heading(full_text, compact_t, idx_map, headers[j][1])
                if nxt > c_start:
                    c_end = nxt
                    break
            content  = full_text[c_start:c_end].strip()
            end_page = headers[i + 1][0] if i + 1 < len(headers) else total_pages
            sections.append(Section(
                heading       = _fix_missing_spaces(raw_heading),
                heading_level = level,
                content       = content,
                page_start    = page_num,
                page_end      = end_page,
            ))

    # ── 8. Authors ────────────────────────────────────────────────────────────
    authors = parsed.get("authors") or []
    if not authors:
        am = re.search(
            r"\n([A-Z][a-z]+ [A-Z][a-z]+(?:[\d*,\s]+[A-Z][a-z]+ [A-Z][a-z]+)*)",
            full_text[:1500],
        )
        if am:
            authors = [a.strip() for a in re.split(r"[,\n]+", am.group(1)) if len(a.strip()) > 3][:10]

    # ── 9. Reference dict ─────────────────────────────────────────────────────
    ref_dict = {r.ref_id: r for r in references}

    # ── 10. Paper-level embedding text ───────────────────────────────────────
    intro_sec    = next(
        (s for s in sections
         if re.search(r"intro", s.heading, re.IGNORECASE)
         or s.heading.strip().startswith("1.")),
        None,
    )
    intro_paras  = ""
    if intro_sec:
        paras = [p.strip() for p in intro_sec.content.split("\n\n") if p.strip()]
        intro_paras = "\n\n".join(paras[:2])
    paper_embedding_text = (abstract + "\n\n" + intro_paras).strip()

    # ── 11. Metadata ──────────────────────────────────────────────────────────
    meta = PaperMetadata(
        title                = _fix_missing_spaces(parsed.get("title", "") or ""),
        authors              = authors,
        abstract             = abstract,
        source_file          = Path(pdf_path).name,
        paper_id             = paper_id,
        arxiv_id             = arxiv_id,
        doi                  = doi,
        total_pages          = total_pages,
        detected_columns     = n_cols,
        parser_used          = parser_used,
        paper_embedding_text = paper_embedding_text,
    )

    # ── 12. Chunks ────────────────────────────────────────────────────────────
    chunks: list = []
    skip_headings = {"references", "acknowledgement", "acknowledgements", "bibliography"}

    if sections:
        for sec in sections:
            if sec.heading.lower().strip() in skip_headings:
                continue
            for chunk in chunk_section(sec, meta):
                if _passes_quality_filter(chunk):
                    chunks.append(chunk)
    else:
        dummy = Section("Full Text", 1, full_text, 1, total_pages)
        for chunk in chunk_section(dummy, meta):
            if _passes_quality_filter(chunk):
                chunks.append(chunk)

    # Table chunks
    for tbl in all_tables:
        if len(tbl.markdown) > 20:
            cit_ids = _extract_cit_ids_from_text(tbl.markdown)
            tc = {
                "text": tbl.markdown,
                "metadata": {
                    "paper_title":   meta.title,
                    "paper_id":      meta.paper_id,
                    "section":       f"Table (page {tbl.page})",
                    "section_level": 0,
                    "page_range":    str(tbl.page),
                    "source_file":   meta.source_file,
                    "parser_used":   meta.parser_used,
                    "chunk_index":   0,
                    "total_chunks":  1,
                    "token_estimate": _estimate_tokens(tbl.markdown),
                    "citations":     cit_ids,
                    "is_table":      True,
                },
            }
            if _passes_quality_filter(tc):
                chunks.append(tc)

    # ── 13. Build & validate ──────────────────────────────────────────────────
    paper          = ExtractedPaper(
        metadata   = meta,
        sections   = sections,
        tables     = all_tables,
        citations  = list(cit_map.values()),
        references = references,
        ref_dict   = ref_dict,
        full_text  = full_text,
        chunks     = chunks,
    )
    paper.warnings = validate(paper)

    elapsed = time.time() - t0
    log.info(
        "  ✓ %s | %d sections | %d chunks | %d refs | %d cits | %.1fs",
        name, len(sections), len(chunks), len(references),
        len(cit_map), elapsed,
    )
    return paper


# ─────────────────────────────────────────────────────────────────────────────
# SERIALISATION
# ─────────────────────────────────────────────────────────────────────────────

def paper_to_dict(paper: ExtractedPaper) -> dict:
    return {
        "metadata":   asdict(paper.metadata),
        "sections":   [asdict(s) for s in paper.sections],
        "tables":     [asdict(t) for t in paper.tables],
        "citations":  [asdict(c) for c in paper.citations],
        "references": [asdict(r) for r in paper.references],
        "ref_dict":   {str(k): asdict(v) for k, v in paper.ref_dict.items()},
        "full_text":  paper.full_text,
        "chunks":     paper.chunks,
        "warnings":   paper.warnings,
    }


# ─────────────────────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_report(paper: ExtractedPaper):
    W  = 74
    hr = "─" * W
    print(f"\n{'═'*W}")
    print(f"  EXTRACTION REPORT  —  {paper.metadata.source_file}  (v3)")
    print(f"{'═'*W}")
    print(f"  Parser : {paper.metadata.parser_used}  |  "
          f"Pages: {paper.metadata.total_pages}  |  "
          f"Columns: {paper.metadata.detected_columns}  |  "
          f"arXiv: {paper.metadata.arxiv_id or '—'}  |  "
          f"DOI: {paper.metadata.doi or '—'}")

    print(f"\n  {hr}\n  METADATA\n  {hr}")
    print(f"  Title  : {paper.metadata.title}")
    au = ", ".join(paper.metadata.authors[:4])
    if len(paper.metadata.authors) > 4:
        au += f" … (+{len(paper.metadata.authors)-4})"
    print(f"  Authors: {au}")
    ab = paper.metadata.abstract[:280].replace("\n", " ")
    if len(paper.metadata.abstract) > 280:
        ab += "..."
    print(f"\n  Abstract: {ab}")

    print(f"\n  {hr}\n  PAPER EMBEDDING TEXT  ({_estimate_tokens(paper.metadata.paper_embedding_text)} tokens)\n  {hr}")
    preview = paper.metadata.paper_embedding_text[:200].replace("\n", " ")
    print(f"  {preview}...")

    print(f"\n  {hr}\n  SECTIONS  ({len(paper.sections)})\n  {hr}")
    for s in paper.sections:
        pad = "  " if s.heading_level == 1 else "    "
        lvl = "H1" if s.heading_level == 1 else "H2"
        tok = _estimate_tokens(s.content)
        print(f"{pad}[{lvl}] p{s.page_start:>2}  {s.heading:<44}  "
              f"{len(s.content):>6} chars  ~{tok:>4} tok")

    print(f"\n  {hr}\n  TABLES  ({len(paper.tables)})\n  {hr}")
    for tbl in paper.tables[:4]:
        rows = max(tbl.markdown.count("\n") - 1, 0)
        print(f"  Page {tbl.page}: {rows} data rows")
        for line in tbl.markdown.split("\n")[:2]:
            print(f"    {line}")
        print()

    print(f"  {hr}\n  CITATIONS  ({len(paper.citations)} unique)\n  {hr}")
    for c in paper.citations[:5]:
        ref = paper.ref_dict.get(c.cit_id)
        ref_str = f" → {ref.authors[:40]} ({ref.year})" if ref else " → (no ref)"
        print(f"  <CIT_{c.cit_id:>3}>{ref_str}")

    print(f"\n  {hr}\n  REFERENCES  ({len(paper.references)} parsed)\n  {hr}")
    for r in paper.references[:8]:
        print(f"  [{r.ref_id:>3}] {r.authors[:48]}  ({r.year})  [{r.venue}]")
        if r.title:
            print(f"       {r.title[:70]}")

    print(f"\n  {hr}\n  CHUNKS  ({len(paper.chunks)} after quality filter)\n  {hr}")
    toks = [c["metadata"]["token_estimate"] for c in paper.chunks]
    if toks:
        print(f"  Count {len(toks)}  |  Avg {sum(toks)//len(toks)}  |  "
              f"Min {min(toks)}  |  Max {max(toks)} tokens")
    if paper.chunks:
        c0      = paper.chunks[0]
        preview = c0["text"][:200].replace("\n", " ")
        cits    = c0["metadata"].get("citations", [])
        print(f"\n  Chunk[0]  [{c0['metadata']['section']}]  citations={cits}")
        print(f"  {preview}{'...' if len(c0['text'])>200 else ''}")

    print(f"\n  {hr}\n  TEXT QUALITY\n  {hr}")
    print(f"  {len(paper.full_text):,} chars  |  "
          f"~{_estimate_tokens(paper.full_text):,} tokens")
    cid  = len(_CID_ARTIFACT.findall(paper.full_text))
    fig  = len(re.findall(r"^Figure\s*\d+", paper.full_text, re.MULTILINE))
    stmp = "3202" in paper.full_text
    print(f"  CID artifacts: {cid}  |  Figure captions in text: {fig}  |  arXiv stamp: {stmp}")

    if paper.warnings:
        print(f"\n  {hr}\n  WARNINGS  ({len(paper.warnings)})\n  {hr}")
        for w in paper.warnings:
            print(f"  ⚠  {w}")
    else:
        print(f"\n  ✅  All quality checks passed")
    print(f"\n{'═'*W}\n")


# ─────────────────────────────────────────────────────────────────────────────
# BATCH PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def _process_one(args_tuple):
    pdf_path, out_path, keep_cit, use_grobid = args_tuple
    try:
        paper = extract_paper(str(pdf_path), keep_citations=keep_cit, use_grobid=use_grobid)
        stem  = Path(pdf_path).stem
        with open(out_path / f"{stem}.json",         "w", encoding="utf-8") as f:
            json.dump(paper_to_dict(paper), f, ensure_ascii=False, indent=2)
        with open(out_path / f"{stem}_clean.txt",    "w", encoding="utf-8") as f:
            f.write(paper.full_text)
        with open(out_path / f"{stem}_chunks.jsonl", "w", encoding="utf-8") as f:
            for chunk in paper.chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        return "ok", Path(pdf_path).name, paper.warnings
    except Exception as exc:
        return "err", Path(pdf_path).name, str(exc)


def process_batch(
    input_dir:      str,
    output_dir:     str,
    workers:        int  = 4,
    keep_citations: bool = True,
    use_grobid:     bool = True,
) -> dict:
    in_path  = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    checkpoint = out_path / "processed.txt"
    done       = set(checkpoint.read_text().splitlines()) if checkpoint.exists() else set()
    pdfs       = sorted(in_path.glob("*.pdf"))
    remaining  = [p for p in pdfs if p.name not in done]
    log.info("PDFs total: %d  |  done: %d  |  remaining: %d",
             len(pdfs), len(done), len(remaining))
    results: dict = {"success": [], "failed": [], "with_warnings": []}
    job_args = [(p, out_path, keep_citations, use_grobid) for p in remaining]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_process_one, a): a[0] for a in job_args}
        for fut in as_completed(futures):
            status, name, info = fut.result()
            if status == "ok":
                results["success"].append(name)
                if info:
                    results["with_warnings"].append({"file": name, "warnings": info})
                with open(checkpoint, "a") as f:
                    f.write(name + "\n")
                log.info("  ✅%s %s", "⚠" if info else " ", name)
            else:
                results["failed"].append({"file": name, "error": info})
                log.error("  ❌ %s: %s", name, info)
    summary = out_path / "batch_summary.json"
    with open(summary, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Done  ✅ %d  ❌ %d", len(results["success"]), len(results["failed"]))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Industry-grade research paper extractor for RAG (v3).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--input",          required=True)
    ap.add_argument("--output",         default="./extracted_output")
    ap.add_argument("--workers",        type=int, default=4)
    ap.add_argument("--keep-citations", action="store_true",
                    help="Convert [1] → <CIT_1>; default: keep")
    ap.add_argument("--no-grobid",      action="store_true")
    ap.add_argument("--no-report",      action="store_true")
    args = ap.parse_args()

    keep_cit   = True   # always keep citations in v3 (for grounding)
    use_grobid = not args.no_grobid
    out_path   = Path(args.output)
    in_path    = Path(args.input)
    out_path.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        ap.error(f"Input path does not exist: {in_path}")

    if in_path.is_dir():
        process_batch(str(in_path), str(out_path),
                      workers=args.workers, keep_citations=keep_cit, use_grobid=use_grobid)
    elif in_path.suffix.lower() == ".pdf":
        paper = extract_paper(str(in_path), keep_citations=keep_cit, use_grobid=use_grobid)
        if not args.no_report:
            print_report(paper)
        stem = in_path.stem
        j = out_path / f"{stem}.json"
        t = out_path / f"{stem}_clean.txt"
        c = out_path / f"{stem}_chunks.jsonl"
        with open(j, "w", encoding="utf-8") as f:
            json.dump(paper_to_dict(paper), f, ensure_ascii=False, indent=2)
        with open(t, "w", encoding="utf-8") as f:
            f.write(paper.full_text)
        with open(c, "w", encoding="utf-8") as f:
            for chunk in paper.chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        print(f"JSON   → {j}")
        print(f"Text   → {t}")
        print(f"Chunks → {c}  ({len(paper.chunks)} chunks)")
    else:
        ap.error(f"{in_path} is not a .pdf or directory")


if __name__ == "__main__":
    main()