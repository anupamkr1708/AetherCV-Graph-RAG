#!/usr/bin/env python3

import time
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import fitz
from tqdm import tqdm

# =============================
# CONFIGURATION
# =============================

INPUT_CSV = r"H:\sem 8\NLP\NLP PROJECT\ARXIV VISION RAG AGENT\TASK_1_DATA_COLLECTION\cvpr2024_accepted_papers_with_arxiv_links.csv"
OUTPUT_CSV = "datasets/processed/cvpr2024_full_dataset.csv"

PDF_DIR = Path("datasets/pdfs")

MAX_WORKERS = 8
SAVE_INTERVAL = 50
MAX_RETRIES = 5

MIN_PDF_SIZE = 50000

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}

# =============================
# SETUP
# =============================

def setup():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)

# =============================
# ARXIV ID
# =============================

def extract_arxiv_id(url):
    if isinstance(url, str) and "arxiv" in url:
        return url.rstrip("/").split("/")[-1]
    return ""

# =============================
# PDF DOWNLOAD
# =============================

def download_pdf(arxiv_id):

    pdf_path = PDF_DIR / f"{arxiv_id}.pdf"

    if pdf_path.exists():
        if pdf_path.stat().st_size > MIN_PDF_SIZE:
            return pdf_path

    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

    for attempt in range(MAX_RETRIES):

        try:
            r = requests.get(url, headers=HEADERS, timeout=60)

            if r.status_code == 200:

                with open(pdf_path, "wb") as f:
                    f.write(r.content)

                if pdf_path.stat().st_size > MIN_PDF_SIZE:
                    return pdf_path

        except:
            pass

        time.sleep(2 * (attempt + 1))

    return None

# =============================
# TEXT EXTRACTION
# =============================

def extract_text(pdf_path):

    try:

        doc = fitz.open(pdf_path)

        text = []

        for page in doc:
            text.append(page.get_text("text"))

        doc.close()

        return "\n".join(text)

    except:
        return ""

# =============================
# PROCESS PAPER
# =============================

def process_row(index, row):

    arxiv_id = extract_arxiv_id(row["arXiv_link"])

    if not arxiv_id:
        return index, None

    pdf_path = download_pdf(arxiv_id)

    if not pdf_path:
        return index, None

    text = extract_text(pdf_path)

    return index, {
        "pdf_path": str(pdf_path),
        "full_text": text
    }

# =============================
# MAIN PIPELINE
# =============================

def main():

    setup()

    df = pd.read_csv(INPUT_CSV)

    if "pdf_path" not in df.columns:
        df["pdf_path"] = ""

    if "full_text" not in df.columns:
        df["full_text"] = ""

    print("\nDownloading PDFs and extracting text...\n")

    futures = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

        for index, row in df.iterrows():

            if isinstance(row["full_text"], str) and len(row["full_text"]) > 100:
                continue

            futures[executor.submit(process_row, index, row)] = index

        completed = 0

        for future in tqdm(as_completed(futures), total=len(futures)):

            index, result = future.result()

            if result:
                df.at[index, "pdf_path"] = result["pdf_path"]
                df.at[index, "full_text"] = result["full_text"]

            completed += 1

            if completed % SAVE_INTERVAL == 0:
                df.to_csv(OUTPUT_CSV, index=False)

    df.to_csv(OUTPUT_CSV, index=False)

    print("\nDataset completed.")
    print("PDFs saved in:", PDF_DIR)

# =============================
# ENTRYPOINT
# =============================

if __name__ == "__main__":
    main()