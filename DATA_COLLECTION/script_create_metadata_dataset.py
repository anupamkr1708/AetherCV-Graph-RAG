import pandas as pd

INPUT = "cvpr2024_accepted_papers_with_arxiv_links.csv"
OUTPUT = "datasets/metadata/papers_metadata.csv"

df = pd.read_csv(INPUT)

def extract_arxiv_id(url):
    if isinstance(url,str) and "arxiv" in url:
        return url.split("/")[-1]
    return ""

metadata = pd.DataFrame()

metadata["paper_id"] = range(1,len(df)+1)
metadata["title"] = df["Title"]
metadata["authors"] = df["Authors"]
metadata["arxiv_link"] = df["arXiv_link"]
metadata["arxiv_id"] = df["arXiv_link"].apply(extract_arxiv_id)
metadata["other_link"] = df["other_link"]
metadata["conference"] = "CVPR"
metadata["year"] = 2024

metadata.to_csv(OUTPUT,index=False)

print("Metadata dataset created")