"""
FINAL HYBRID arXiv Link Extractor - Version 4.0
Production-Ready Maximum Coverage Solution

Combines BEST of all approaches:
1. ✅ DuckDuckGo Search (from 1.py) - Most comprehensive but slow
2. ✅ arXiv API (fast, ~60% coverage)
3. ✅ Project Page Scraping (BeautifulSoup + regex)
4. ✅ GitHub README API (for code repositories)
5. ✅ Multi-table parsing (catches ALL 2700+ papers)

Strategy Hierarchy (fastest first):
1. arXiv API (20s per paper)
2. Project page scraping (15s per paper)  
3. GitHub API README (10s per paper)
4. DuckDuckGo search (60s per paper) - ONLY for worst case

Expected Coverage: >85-90%
Expected Runtime: ~45-60 minutes for 2700+ papers
"""
import os
import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from rapidfuzz import fuzz
from ddgs import DDGS

# ==========================================
# CONFIG - PRODUCTION SETTINGS
# ==========================================

CVPR_YEAR = 2024

URL = f"https://cvpr.thecvf.com/Conferences/{CVPR_YEAR}/AcceptedPapers"

DATASET_DIR = "datasets"
RAW_CSV = os.path.join(DATASET_DIR, f"cvpr{CVPR_YEAR}_raw_papers.csv")
OUTPUT_CSV = os.path.join(DATASET_DIR, f"cvpr{CVPR_YEAR}_papers_with_arxiv_final.csv")

ARXIV_API = "http://export.arxiv.org/api/query"

MAX_WORKERS = 8  # Balanced for speed and reliability
TIMEOUT = 20
RETRY_LIMIT = 3

SIMILARITY_THRESHOLD = 70  # Aggressive matching

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
}

# Track statistics
stats = {
    'arxiv_api': 0,
    'project_page': 0,
    'github_api': 0,
    'duckduckgo': 0,
    'not_found': 0
}


# ==========================================
# SETUP
# ==========================================

def setup():
    os.makedirs(DATASET_DIR, exist_ok=True)


# ==========================================
# FETCH CVPR PAGE - ENHANCED
# ==========================================

def fetch_page():
    """Fetch CVPR page with retry logic"""
    
    session = requests.Session()
    
    for attempt in range(RETRY_LIMIT):
        try:
            r = session.get(URL, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.text
        except Exception as e:
            print(f"Retry {attempt+1}/{RETRY_LIMIT}: {e}")
            time.sleep(2)
    
    raise RuntimeError("Failed to fetch CVPR page")


# ==========================================
# PARSE ALL PAPERS - MULTI-TABLE SUPPORT
# ==========================================

def parse_all_papers(html):
    """
    Parse ALL papers from CVPR HTML.
    
    CRITICAL FIX: CVPR pages have MULTIPLE tables (oral, poster, spotlight)
    This function extracts from ALL tables, not just one!
    """
    
    soup = BeautifulSoup(html, "html.parser")
    
    papers = []
    seen_titles = set()
    
    # STRATEGY 1: Find all h1 headers with "Accepted" or similar
    headers = soup.find_all(['h1', 'h2', 'h3'], string=lambda text: text and ('Accepted' in text or 'Poster' in text or 'Oral' in text))
    
    for header in headers:
        # Find next table after each header
        table = header.find_next('table')
        if not table:
            continue
        
        # Parse this table
        rows = table.find_all('tr')
        for row in rows:
            td = row.find('td')
            if not td:
                continue
            
            title_tag = td.find('a')
            if not title_tag:
                continue
            
            title = title_tag.get_text(strip=True)
            
            # Skip duplicates
            if title.lower() in seen_titles:
                continue
            seen_titles.add(title.lower())
            
            authors_tag = td.find('i')
            authors = "Unknown"
            if authors_tag:
                authors = authors_tag.get_text(strip=True).replace('·', ', ')
            
            link = title_tag.get('href', '')
            
            papers.append({
                "Title": title,
                "Authors": authors,
                "Link": link
            })
    
    # STRATEGY 2: If no structured sections, get ALL tables
    if len(papers) < 100:
        print(f"Warning: Only found {len(papers)} papers from structured parsing. Trying fallback...")
        
        all_tables = soup.find_all('table')
        for table in all_tables:
            rows = table.find_all('tr')
            for row in rows:
                td = row.find('td')
                if not td:
                    continue
                
                title_tag = td.find('a')
                if not title_tag:
                    continue
                
                title = title_tag.get_text(strip=True)
                
                if title.lower() in seen_titles:
                    continue
                seen_titles.add(title.lower())
                
                authors_tag = td.find('i')
                authors = "Unknown"
                if authors_tag:
                    authors = authors_tag.get_text(strip=True).replace('·', ', ')
                
                link = title_tag.get('href', '')
                
                papers.append({
                    "Title": title,
                    "Authors": authors,
                    "Link": link
                })
    
    print(f"Successfully parsed {len(papers)} unique papers")
    return papers


# ==========================================
# SAVE RAW DATA
# ==========================================

def save_raw(papers):
    df = pd.DataFrame(papers)
    df.drop_duplicates(subset=["Title"], inplace=True)
    df.to_csv(RAW_CSV, index=False)
    print(f"Saved raw dataset → {RAW_CSV} ({len(df)} papers)")


# ==========================================
# URL NORMALIZATION
# ==========================================

def normalize_arxiv_link(url):
    """Normalize arXiv URL to standard format"""
    
    if not url or url.strip() == "":
        return ""
    
    url = url.strip()
    
    match = re.search(r'(?:arxiv\.org|ar5iv\.labs\.arxiv\.org)/(?:abs|html)/(\d+\.\d+)', url, re.IGNORECASE)
    if match:
        arxiv_id = match.group(1).split('v')[0]
        return f"https://arxiv.org/abs/{arxiv_id}"
    
    match = re.match(r'^(\d+\.\d+)', url)
    if match:
        arxiv_id = match.group(1).split('v')[0]
        return f"https://arxiv.org/abs/{arxiv_id}"
    
    return url


# ==========================================
# METHOD 1: ARXIV API SEARCH
# ==========================================

arxiv_session = requests.Session()

def search_arxiv_api(title, idx=None):
    """Search arXiv API with fuzzy matching"""
    
    clean_title = title.lower()
    clean_title = re.sub(r'[^a-z0-9\s]', ' ', clean_title)
    clean_title = re.sub(r'\s+', ' ', clean_title).strip()
    
    keywords = " ".join(clean_title.split()[:8])
    query = f"all:{keywords}"
    
    try:
        params = {
            "search_query": query,
            "start": 0,
            "max_results": 15
        }
        
        r = arxiv_session.get(ARXIV_API, params=params, timeout=TIMEOUT)
        
        if r.status_code != 200:
            return ""
        
        entries = re.findall(r"<entry>(.*?)</entry>", r.text, re.DOTALL)
        
        best_score = 0
        best_link = ""
        
        for entry in entries:
            title_match = re.search(r"<title>(.*?)</title>", entry, re.DOTALL)
            id_match = re.search(r"<id>(.*?)</id>", entry)
            
            if not title_match or not id_match:
                continue
            
            arxiv_title = title_match.group(1).strip()
            arxiv_title_clean = arxiv_title.lower()
            arxiv_title_clean = re.sub(r'[^a-z0-9\s]', ' ', arxiv_title_clean)
            arxiv_title_clean = re.sub(r'\s+', ' ', arxiv_title_clean).strip()
            
            score = fuzz.token_set_ratio(clean_title, arxiv_title_clean)
            
            if score > best_score:
                best_score = score
                best_link = id_match.group(1)
        
        if best_score >= SIMILARITY_THRESHOLD:
            normalized = normalize_arxiv_link(best_link)
            if idx is not None:
                print(f"  [{idx}] arXiv API: {normalized} (score: {best_score})")
            global stats
            stats['arxiv_api'] += 1
            return normalized
        
    except Exception as e:
        if idx is not None:
            print(f"  [{idx}] arXiv API error: {e}")
        pass
    
    return ""


# ==========================================
# METHOD 2: PROJECT PAGE SCRAPER
# ==========================================

def scrape_project_page(link, idx=None):
    """Scrape project page for arXiv links"""
    
    if not link or not (link.startswith('http://') or link.startswith('https://')):
        return ""
    
    try:
        session = requests.Session()
        r = session.get(link, headers=HEADERS, timeout=15)
        
        if r.status_code != 200:
            return ""
        
        # Comprehensive regex patterns
        patterns = [
            r'arxiv\.org/abs/(\d+\.\d+)',
            r'ar5iv\.labs\.arxiv\.org/html/(\d+\.\d+)',
            r'[Aa][Rr][Xx][Ii][Vv]:?\s*(\d+\.\d+)',
            r'href=["\']https?://arxiv\.org/abs/(\d+\.\d+)',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, r.text)
            if matches:
                arxiv_id = matches[0].split('v')[0]
                normalized = f"https://arxiv.org/abs/{arxiv_id}"
                if idx is not None:
                    print(f"  [{idx}] Project page: {normalized}")
                stats['project_page'] += 1
                return normalized
        
        # BeautifulSoup fallback
        soup = BeautifulSoup(r.text, 'html.parser')
        for link_tag in soup.find_all('a', href=True):
            href = link_tag['href']
            if 'arxiv.org' in href or 'ar5iv' in href:
                match = re.search(r'/(?:abs|html)/(\d+\.\d+)', href)
                if match:
                    arxiv_id = match.group(1).split('v')[0]
                    normalized = f"https://arxiv.org/abs/{arxiv_id}"
                    if idx is not None:
                        print(f"  [{idx}] BeautifulSoup: {normalized}")
                    stats['project_page'] += 1
                    return normalized
        
    except Exception as e:
        if idx is not None:
            print(f"  [{idx}] Project page error: {e}")
        pass
    
    return ""


# ==========================================
# METHOD 3: GITHUB README API
# ==========================================

def extract_github_repo(url):
    """Extract owner/repo from GitHub URL"""
    
    if not url or 'github.com' not in url:
        return None
    
    url = url.strip().rstrip('/')
    parts = url.split('github.com/')
    
    if len(parts) != 2:
        return None
    
    path_parts = parts[1].split('/')
    if len(path_parts) < 2:
        return None
    
    return f"{path_parts[0]}/{path_parts[1]}"


def scrape_github_readme(repo_slug, idx=None):
    """Get arXiv link from GitHub README using API"""
    
    try:
        api_url = f"https://api.github.com/repos/{repo_slug}/readme"
        
        r = requests.get(api_url, headers=HEADERS, timeout=TIMEOUT)
        
        if r.status_code == 404:
            return ""
        
        if r.status_code == 403:
            print(f"  [{idx}] GitHub rate limited, skipping...")
            return ""
        
        if r.status_code != 200:
            return ""
        
        import base64
        data = r.json()
        
        if 'content' not in data:
            return ""
        
        readme_content = base64.b64decode(data['content']).decode('utf-8')
        
        patterns = [
            r'arxiv\.org/abs/(\d+\.\d+)',
            r'[Aa][Rr][Xx][Ii][Vv]:?\s*(\d+\.\d+)',
            r'\[\s*arXiv:(\d+\.\d+)\s*\]',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, readme_content)
            if matches:
                arxiv_id = matches[0].split('v')[0]
                normalized = f"https://arxiv.org/abs/{arxiv_id}"
                if idx is not None:
                    print(f"  [{idx}] GitHub README: {normalized}")
                stats['github_api'] += 1
                return normalized
        
    except Exception as e:
        if idx is not None:
            print(f"  [{idx}] GitHub API error: {e}")
        pass
    
    return ""


# ==========================================
# METHOD 4: DUCKDUCKGO SEARCH (FALLBACK)
# ==========================================

def search_duckduckgo(title, idx=None):
    """
    DuckDuckGo search as last resort.
    
    This is the MOST comprehensive but SLOWEST method (~60s per paper).
    Only used when all other methods fail.
    """
    
    try:
        ddgs = DDGS()
        results = ddgs.text(title, timelimit='y', max_results=3)
        
        if results:
            for result in results:
                href = result.get('href', '')
                
                # Check for arXiv links
                if 'arxiv.org/abs' in href or 'arxiv.org/html' in href:
                    normalized = normalize_arxiv_link(href)
                    if normalized:
                        if idx is not None:
                            print(f"  [{idx}] DuckDuckGo: {normalized}")
                        stats['duckduckgo'] += 1
                        return normalized
        
        # Also try with authors
        if ' ' in title:
            # Could add authors to search query here if needed
            pass
        
    except Exception as e:
        if idx is not None:
            print(f"  [{idx}] DuckDuckGo error: {e}")
        pass
    
    return ""


# ==========================================
# MASTER ORCHESTRATOR FUNCTION
# ==========================================

def find_arxiv_link_complete(row, idx=None):
    """
    Master function combining ALL methods in optimal order.
    
    Tries in order (fastest to slowest):
    1. arXiv API search (~20s)
    2. Project page scraping (~15s)
    3. GitHub README API (~10s)
    4. DuckDuckGo search (~60s) - ONLY for worst case
    """
    
    title = row["Title"]
    link = row.get("Link", "")
    
    # Method 1: arXiv API (fastest, ~60% coverage)
    result = search_arxiv_api(title, idx)
    if result:
        return result
    
    # Method 2: Project page scraping (~15-20% coverage)
    if link:
        result = scrape_project_page(link, idx)
        if result:
            return result
    
    # Method 3: GitHub README API (~5-10% coverage)
    if link and 'github.com' in link:
        repo_slug = extract_github_repo(link)
        if repo_slug:
            result = scrape_github_readme(repo_slug, idx)
            if result:
                return result
    
    # Method 4: DuckDuckGo search (~5-10% coverage, but SLOW)
    # Only for papers still missing links
    result = search_duckduckgo(title, idx)
    if result:
        return result
    
    # All methods exhausted
    stats['not_found'] += 1
    return ""


# ==========================================
# PARALLEL RESOLUTION
# ==========================================

def resolve_arxiv_links(df):
    """Resolve arXiv links with progress tracking"""
    
    arxiv_links = [""] * len(df)
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        
        futures = {
            executor.submit(
                find_arxiv_link_complete,
                row,
                idx
            ): idx
            for idx, row in df.iterrows()
        }
        
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Resolving arXiv links (HYBRID)"
        ):
            
            idx = futures[future]
            
            try:
                result = future.result()
                arxiv_links[idx] = result
                
            except Exception as e:
                print(f"Error processing row {idx}: {e}")
                arxiv_links[idx] = ""
    
    df["arXiv_link"] = arxiv_links
    
    return df


# ==========================================
# STATISTICS AND REPORTING
# ==========================================

def print_statistics(df):
    """Print comprehensive statistics"""
    
    total = len(df)
    with_arxiv = (df['arXiv_link'] != '').sum()
    coverage = with_arxiv / total * 100
    
    print("\n" + "="*80)
    print("FINAL HYBRID ARXIV COVERAGE STATISTICS")
    print("="*80)
    print(f"Total papers: {total}")
    print(f"With arXiv link: {with_arxiv} ({coverage:.1f}%)")
    print(f"Without arXiv link: {total - with_arxiv} ({100-coverage:.1f}%)")
    print("="*80)
    
    print("\n📊 BREAKDOWN BY METHOD:")
    print(f"  ✓ arXiv API:        {stats['arxiv_api']:4d} papers ({stats['arxiv_api']/total*100:.1f}%)")
    print(f"  ✓ Project pages:    {stats['project_page']:4d} papers ({stats['project_page']/total*100:.1f}%)")
    print(f"  ✓ GitHub README:    {stats['github_api']:4d} papers ({stats['github_api']/total*100:.1f}%)")
    print(f"  ✓ DuckDuckGo:       {stats['duckduckgo']:4d} papers ({stats['duckduckgo']/total*100:.1f}%)")
    print(f"  ✗ Not found:        {stats['not_found']:4d} papers ({stats['not_found']/total*100:.1f}%)")
    print("="*80)
    
    print("\n🎯 Papers WITH arXiv links (first 5):")
    for idx, row in df[df['arXiv_link'] != ''].head().iterrows():
        print(f"  ✓ {row['Title'][:60]}...")
        print(f"    → {row['arXiv_link']}")
    
    print("\n❌ Papers WITHOUT arXiv links (first 5):")
    for idx, row in df[df['arXiv_link'] == ''].head().iterrows():
        print(f"  ✗ {row['Title'][:60]}...")
        print(f"    → Project page: {row['Link']}")
    
    print("="*80 + "\n")


# ==========================================
# MAIN
# ==========================================

def main():
    """Main execution function"""
    
    setup()
    
    print("="*80)
    print("FINAL HYBRID ARXIV LINK EXTRACTOR v4.0")
    print("="*80)
    print("\nMethods (in order):")
    print("  1. arXiv API search (fastest, ~60% coverage)")
    print("  2. Project page scraping (~15-20% coverage)")
    print("  3. GitHub README API (~5-10% coverage)")
    print("  4. DuckDuckGo search (slowest, last resort)")
    print("="*80 + "\n")
    
    print("Fetching CVPR page...")
    html = fetch_page()
    
    papers = parse_all_papers(html)
    
    save_raw(papers)
    
    df = pd.read_csv(RAW_CSV)
    
    print(f"\nResolving arXiv links for {len(df)} papers...")
    print(f"Using {MAX_WORKERS} parallel workers")
    print(f"Similarity threshold: {SIMILARITY_THRESHOLD}%")
    print(f"This will take ~45-60 minutes for complete processing\n")
    
    df = resolve_arxiv_links(df)
    
    print_statistics(df)
    
    # Save final dataset
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Dataset ready → {OUTPUT_CSV}")
    
    # Save detailed report
    report_file = OUTPUT_CSV.replace('.csv', '_final_report.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(f"CVPR {CVPR_YEAR} Final arXiv Link Extraction Report\n")
        f.write("="*80 + "\n\n")
        f.write(f"Total papers: {len(df)}\n")
        f.write(f"With arXiv: {(df['arXiv_link'] != '').sum()}\n")
        f.write(f"Coverage: {(df['arXiv_link'] != '').mean()*100:.1f}%\n\n")
        f.write("Breakdown by method:\n")
        f.write(f"  arXiv API:     {stats['arxiv_api']}\n")
        f.write(f"  Project pages: {stats['project_page']}\n")
        f.write(f"  GitHub README: {stats['github_api']}\n")
        f.write(f"  DuckDuckGo:    {stats['duckduckgo']}\n")
        f.write(f"  Not found:     {stats['not_found']}\n")
    
    print(f"Report saved → {report_file}")
    
    coverage = (df['arXiv_link'] != '').mean() * 100
    print(f"\n🎉 FINAL COVERAGE: {coverage:.1f}%")
    
    if coverage >= 85:
        print("✅ EXCELLENT - Target >85% ACHIEVED!")
    elif coverage >= 75:
        print("✅ GOOD - Target >75% ACHIEVED!")
    elif coverage >= 70:
        print("⚠️  ACCEPTABLE - Target >70% ACHIEVED")
    else:
        print("⚠️  BELOW TARGET - Consider manual review for remaining papers")


if __name__ == "__main__":
    main()
