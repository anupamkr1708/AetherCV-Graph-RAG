#!/usr/bin/env python3

import pandas as pd
import requests
import arxiv
import time
import re
from pathlib import Path

# =========================
# CONFIG
# =========================

INPUT_METADATA = "datasets/metadata/papers_metadata.csv"
OUTPUT_FILE = "datasets/discovery/papers_discovery_dataset.csv"
FAILED_FILE = "datasets/discovery/failed_ids.txt"

SEMANTIC_API = "https://api.semanticscholar.org/graph/v1/paper/arXiv:"

REQUEST_DELAY = 1.5
SAVE_INTERVAL = 20

HEADERS = {
    "User-Agent": "Academic Research Bot (contact: research@example.com)"
}

Path("datasets/discovery").mkdir(parents=True, exist_ok=True)

# =========================
# NORMALIZE ARXIV ID
# =========================

def normalize_arxiv_id(arxiv_id):

    if pd.isna(arxiv_id):
        return None

    arxiv_id = str(arxiv_id).strip()

    # remove version
    arxiv_id = re.sub(r'v\d+$', '', arxiv_id)

    return arxiv_id


# =========================
# FETCH FROM SEMANTIC SCHOLAR
# =========================

def fetch_semantic(arxiv_id):

    url = SEMANTIC_API + arxiv_id

    params = {
        "fields": "title,abstract,year,authors,fieldsOfStudy"
    }

    try:

        r = requests.get(url, headers=HEADERS, params=params, timeout=10)

        if r.status_code != 200:

            print("Semantic API error:", r.status_code)
            return None

        data = r.json()

        if data.get("abstract") is None:
            return None

        authors = ", ".join([a["name"] for a in data.get("authors", [])])
        categories = ", ".join(data.get("fieldsOfStudy", []))

        return {
            "abstract": data.get("abstract", ""),
            "published": data.get("year", ""),
            "categories": categories,
            "authors": authors
        }

    except Exception as e:

        print("Semantic Scholar exception:", e)
        return None


# =========================
# FETCH FROM ARXIV
# =========================

def fetch_arxiv(client, arxiv_id):

    try:

        search = arxiv.Search(id_list=[arxiv_id])
        results = list(client.results(search))

        if not results:
            return None

        r = results[0]

        authors = ", ".join([a.name for a in r.authors])

        return {
            "abstract": r.summary,
            "published": r.published.strftime("%Y-%m-%d"),
            "categories": ",".join(r.categories),
            "authors": authors
        }

    except Exception as e:

        print("arXiv API error:", e)
        return None


# =========================
# MAIN PIPELINE
# =========================

def main():

    metadata = pd.read_csv(INPUT_METADATA)

    metadata["arxiv_id"] = metadata["arxiv_id"].apply(normalize_arxiv_id)

    metadata = metadata.dropna(subset=["arxiv_id"])
    metadata = metadata.drop_duplicates(subset=["arxiv_id"])

    total = len(metadata)

    print("Total arXiv papers:", total)

    # =========================
    # RESUME SUPPORT
    # =========================

    if Path(OUTPUT_FILE).exists():

        existing = pd.read_csv(OUTPUT_FILE)

        processed = set(existing["arxiv_id"])

        print("Already processed:", len(processed))

    else:

        existing = pd.DataFrame()
        processed = set()

    # =========================
    # FAILED CACHE
    # =========================

    failed_ids = set()

    if Path(FAILED_FILE).exists():
        with open(FAILED_FILE) as f:
            failed_ids = set([x.strip() for x in f.readlines()])

    client = arxiv.Client()

    new_records = []

    for _, row in metadata.iterrows():

        arxiv_id = row["arxiv_id"]

        if arxiv_id in processed or arxiv_id in failed_ids:
            continue

        print(f"Processing {arxiv_id}")

        # ---------------------
        # TRY SEMANTIC SCHOLAR
        # ---------------------

        data = fetch_semantic(arxiv_id)

        if data:

            source = "semantic"

        else:

            # ---------------------
            # FALLBACK TO ARXIV
            # ---------------------

            data = fetch_arxiv(client, arxiv_id)

            source = "arxiv"

        if data is None:

            print("FAILED:", arxiv_id)

            failed_ids.add(arxiv_id)

            with open(FAILED_FILE, "a") as f:
                f.write(arxiv_id + "\n")

            continue

        record = {
            "paper_id": row.get("paper_id"),
            "title": row.get("title"),
            "authors": data.get("authors", row.get("authors")),
            "arxiv_id": arxiv_id,
            "arxiv_link": row.get("arxiv_link"),
            "abstract": data["abstract"],
            "categories": data["categories"],
            "published": data["published"],
            "conference": row.get("conference"),
            "year": row.get("year"),
            "source": source
        }

        new_records.append(record)

        if len(new_records) % SAVE_INTERVAL == 0:

            combined = pd.concat([existing, pd.DataFrame(new_records)])

            combined.to_csv(OUTPUT_FILE, index=False)

            print("Saved progress:", len(combined))

        time.sleep(REQUEST_DELAY)

    final = pd.concat([existing, pd.DataFrame(new_records)])

    final.to_csv(OUTPUT_FILE, index=False)

    print("\nDiscovery dataset completed")
    print("Total records:", len(final))


if __name__ == "__main__":
    main()