import json
import hashlib
from pathlib import Path
from tqdm import tqdm

INPUT_DIR = Path("datasets/extracted")
OUT_FILE = "knowledge_base.jsonl"

seen = set()

total = 0
kept = 0
skipped_short = 0
skipped_bad = 0

MIN_CHARS = 200   # quality filter

def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

with open(OUT_FILE, "w", encoding="utf-8") as out:

    files = list(INPUT_DIR.glob("*_chunks.jsonl"))

    for file in tqdm(files, desc="Merging files"):
        with open(file, encoding="utf-8") as f:
            for line in f:
                total += 1

                try:
                    item = json.loads(line)
                except:
                    skipped_bad += 1
                    continue

                text = item.get("text", "").strip()
                meta = item.get("metadata", {})

                # 🔹 Skip empty / weak chunks
                if len(text) < MIN_CHARS:
                    skipped_short += 1
                    continue

                # 🔹 Skip bad papers (optional but recommended)
                if meta.get("section", "").lower() == "references":
                    continue

                # 🔹 Stable dedup key
                key = (
                    meta.get("paper_id", ""),
                    stable_hash(text)
                )

                if key in seen:
                    continue

                seen.add(key)

                # 🔥 Optional: enrich text (VERY IMPORTANT)
                title = meta.get("paper_title", "")
                if title:
                    item["text"] = f"{title}\n\n{text}"

                out.write(json.dumps(item, ensure_ascii=False) + "\n")
                kept += 1


print("\n==== MERGE STATS ====")
print(f"Total chunks: {total}")
print(f"Kept chunks: {kept}")
print(f"Duplicates removed: {total - kept}")
print(f"Skipped short: {skipped_short}")
print(f"Skipped bad json: {skipped_bad}")