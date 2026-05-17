#!/usr/bin/env python3
"""
clean_jsonl_v7.py — FINAL PRODUCTION CLEANER
"""

import json
import re
import sys
from pathlib import Path
from collections import Counter

INPUT_FILE  = Path("knowledge_base_final_v6.jsonl")
OUTPUT_FILE = Path("knowledge_base_final_v7_clean.jsonl")

# =============================
# EXISTING PATTERNS (UNCHANGED)
# =============================

_INLINE_HASH_RE = re.compile(
    r'(?:(?:[A-Za-z0-9]{2,8}[+/=]|[A-Za-z][0-9]|[0-9][A-Za-z])[A-Za-z0-9+/=]*\s){4,}'
    r'[A-Za-z0-9+/=]{1,8}'
)

def _strip_if_garbage(m):
    tokens = m.group(0).split()
    weird = sum(
        1 for t in tokens
        if (re.search(r'\d', t) and re.search(r'[A-Za-z]', t))
        or re.search(r'[+/=]', t)
    )
    return "" if weird >= 3 else m.group(0)

_LATEXIT_SHA_RE = re.compile(
    r'<\s*latexit(?:sha)?\s*(?:\d\s*_\s*base\s*\d\s*\d\s*=\s*"?)?'
    r'[A-Za-z0-9+/= \t]{0,300}?(?:"|>)',
    re.IGNORECASE,
)

_PDF_HYPHEN_RE = re.compile(r'([a-z]{2,})-\s+([a-z]{2,})')

_DOUBLE_O_OPT_RE  = re.compile(r'\boo(ptimizat\w*)\b', re.IGNORECASE)
_DOUBLE_S_SCENE_RE = re.compile(r'\bss(cenes?)\b', re.IGNORECASE)

_PAREN_FIG_RE = re.compile(
    r'\(\s*(?:see\s+)?(?:Fig\.?|Figure|Table|Tab\.?|Eq\.?|Equation)\s*[\d\w\.\(\)]+\s*\)',
    re.IGNORECASE,
)

# =============================
# 🔥 NEW SMART CLEANING
# =============================

def remove_weird_tokens(text):
    words = text.split()
    clean = []

    for w in words:
        if len(w) < 4:
            clean.append(w)
            continue

        alpha = sum(c.isalpha() for c in w)
        ratio = alpha / len(w) if w else 0

        # Detect OCR garbage tokens
        if (
            len(w) > 5 and
            ratio > 0.7 and
            sum(c.isupper() for c in w) > 2 and
            sum(c.islower() for c in w) > 2
        ):
            continue

        clean.append(w)

    return " ".join(clean)


def remove_garbage_phrases(text):
    parts = text.split(",")
    clean_parts = []

    for p in parts:
        words = p.split()
        if not words:
            continue

        weird = sum(
            1 for w in words
            if len(w) > 5 and sum(c.isupper() for c in w) > 2
        )

        if weird / len(words) > 0.4:
            continue

        clean_parts.append(p)

    return ", ".join(clean_parts)


def has_noise_density(text):
    words = text.split()
    if not words:
        return False

    weird = sum(
        1 for w in words
        if len(w) > 6 and sum(c.isupper() for c in w) > 2
    )

    return weird / len(words) > 0.18   # SAFE threshold


# =============================
# CORE CLEAN FUNCTION
# =============================

def clean_text_full(text):
    if not text:
        return text

    # A — inline hash
    text = _INLINE_HASH_RE.sub(_strip_if_garbage, text)

    # B — latex sha
    text = _LATEXIT_SHA_RE.sub("", text)

    # C — hyphen fix
    text = _PDF_HYPHEN_RE.sub(r'\1\2', text)

    # D — OCR double letters
    text = _DOUBLE_O_OPT_RE.sub(r'o\1', text)
    text = _DOUBLE_S_SCENE_RE.sub(r's\1', text)

    # E — fig refs
    text = _PAREN_FIG_RE.sub("", text)

    # 🔥 NEW
    text = remove_weird_tokens(text)
    text = remove_garbage_phrases(text)

    # Final cleanup
    text = re.sub(r'\(\s*\)', '', text)
    text = re.sub(r'\s{2,}', ' ', text)
    text = re.sub(r'\s+([,\.])', r'\1', text)

    return text.strip()


# =============================
# MAIN
# =============================

def main():
    if not INPUT_FILE.exists():
        print(f"ERROR: {INPUT_FILE} not found.", file=sys.stderr)
        sys.exit(1)

    total = 0
    kept = 0
    removed = 0

    with open(INPUT_FILE, encoding="utf-8") as fin, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue

            total += 1

            try:
                rec = json.loads(line)
            except:
                continue

            text = rec.get("text", "")
            raw  = rec.get("raw_text", "")

            cleaned_text = clean_text_full(text)
            cleaned_raw  = clean_text_full(raw)

            # 🔥 FINAL FILTER (SAFE)
            if has_noise_density(cleaned_text):
                removed += 1
                continue

            rec["text"] = cleaned_text
            rec["raw_text"] = cleaned_raw

            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1

    print("\n" + "="*60)
    print(" FINAL CLEANING COMPLETE (v7)")
    print("="*60)
    print(f"Total records : {total}")
    print(f"Kept          : {kept}")
    print(f"Removed       : {removed} ({removed/max(total,1)*100:.2f}%)")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()