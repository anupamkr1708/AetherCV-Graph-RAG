import os
import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from rapidfuzz import fuzz

# ==========================================
# CONFIG
# ==========================================

CVPR_YEAR = 2025

URL = f"https://cvpr.thecvf.com/Conferences/{CVPR_YEAR}/AcceptedPapers"

DATASET_DIR = "datasets"
RAW_CSV = os.path.join(DATASET_DIR, f"cvpr{CVPR_YEAR}_raw_papers.csv")
OUTPUT_CSV = os.path.join(DATASET_DIR, f"cvpr{CVPR_YEAR}_papers_with_arxiv.csv")

ARXIV_API = "http://export.arxiv.org/api/query"

MAX_WORKERS = 12
TIMEOUT = 15
RETRY_LIMIT = 3

SIMILARITY_THRESHOLD = 80


# ==========================================
# SETUP
# ==========================================

def setup():
    os.makedirs(DATASET_DIR, exist_ok=True)


# ==========================================
# FETCH CVPR PAGE
# ==========================================

def fetch_page():

    for attempt in range(RETRY_LIMIT):

        try:

            r = requests.get(URL, timeout=30)

            r.raise_for_status()

            return r.text

        except Exception:

            print(f"Retry {attempt+1}/{RETRY_LIMIT}")

            time.sleep(2)

    raise RuntimeError("Failed to fetch CVPR page")


# ==========================================
# CLEAN TEXT
# ==========================================

def normalize_title(text):

    text = text.lower()

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# PARSE CVPR PAPERS
# ==========================================

def parse_papers(html):

    soup = BeautifulSoup(html, "html.parser")

    rows = soup.select("table tr")

    papers = []

    for row in rows:

        td = row.find("td")

        if not td:
            continue

        title_tag = td.find("a")

        if not title_tag:
            continue

        title = title_tag.get_text(strip=True)

        authors_tag = td.find("i")

        authors = "Unknown"

        if authors_tag:
            authors = authors_tag.get_text(strip=True)
            authors = authors.replace("·", ", ")

        link = title_tag.get("href", "")

        papers.append({
            "Title": title,
            "Authors": authors,
            "Link": link
        })

    return papers


# ==========================================
# SAVE RAW DATA
# ==========================================

def save_raw(papers):

    df = pd.DataFrame(papers)

    df.drop_duplicates(subset=["Title"], inplace=True)

    df.to_csv(RAW_CSV, index=False)

    print(f"Saved raw dataset → {RAW_CSV}")


# ==========================================
# ARXIV SEARCH
# ==========================================

session = requests.Session()

def search_arxiv(title):

    clean_title = normalize_title(title)

    keywords = " ".join(clean_title.split()[:6])

    query = f"all:{keywords}"

    try:

        params = {
            "search_query": query,
            "start": 0,
            "max_results": 5
        }

        r = session.get(
            ARXIV_API,
            params=params,
            timeout=TIMEOUT
        )

        if r.status_code != 200:
            return ""

        entries = re.findall(
            r"<entry>(.*?)</entry>",
            r.text,
            re.DOTALL
        )

        best_score = 0
        best_link = ""

        for entry in entries:

            title_match = re.search(
                r"<title>(.*?)</title>",
                entry,
                re.DOTALL
            )

            id_match = re.search(
                r"<id>(.*?)</id>",
                entry
            )

            if not title_match or not id_match:
                continue

            arxiv_title = normalize_title(title_match.group(1))

            score = fuzz.token_set_ratio(
                clean_title,
                arxiv_title
            )

            if score > best_score:

                best_score = score

                best_link = id_match.group(1)

        if best_score >= SIMILARITY_THRESHOLD:

            return best_link

    except Exception:

        pass

    return ""


# ==========================================
# PARALLEL RESOLUTION
# ==========================================

def resolve_arxiv_links(df):

    arxiv_links = [""] * len(df)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

        futures = {
            executor.submit(search_arxiv, title): idx
            for idx, title in enumerate(df["Title"])
        }

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Resolving arXiv"
        ):

            idx = futures[future]

            try:

                arxiv_links[idx] = future.result()

            except:

                arxiv_links[idx] = ""

    df["arXiv_link"] = arxiv_links

    return df


# ==========================================
# MAIN
# ==========================================

def main():

    setup()

    print("Fetching CVPR page...")

    html = fetch_page()

    papers = parse_papers(html)

    print(f"Found {len(papers)} papers")

    save_raw(papers)

    df = pd.read_csv(RAW_CSV)

    print("Resolving arXiv links...")

    df = resolve_arxiv_links(df)

    df.to_csv(OUTPUT_CSV, index=False)

    print(f"Dataset ready → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()