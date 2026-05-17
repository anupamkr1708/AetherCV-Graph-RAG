import json
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from research_paper_extractor import extract_paper, paper_to_dict

PDF_DIR = Path('datasets/pdfs')
OUT_DIR = Path('datasets/extracted')
LOG_FILE = 'failed_pdfs.log'
OUT_DIR.mkdir(exist_ok=True, parents=True)

MAX_WORKERS = 4  # adjust (4–6 for 8GB RAM)

def process_pdf(pdf_path: Path):
    try:
        paper = extract_paper(str(pdf_path))
        out_file = OUT_DIR / f"{pdf_path.stem}_chunks.jsonl"
        with open(out_file, 'w', encoding='utf-8') as f:
            for chunk in paper.chunks:
                f.write(json.dumps(chunk) + '\n')
        return (pdf_path.name, True, )
    except Exception as e:
        return (pdf_path.name, False, str(e))

def main():
    pdfs = list(PDF_DIR.glob('*.pdf'))

    # ✅ Skip already processed (checkpointing)
    done = set(p.stem.replace('_chunks', '') for p in OUT_DIR.glob('*_chunks.jsonl'))
    pdfs = [p for p in pdfs if p.stem not in done]

    print(f"Total PDFs: {len(pdfs)}")
    print(f"Already done: {len(done)}")

    results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_pdf, pdf): pdf for pdf in pdfs}
        
        for i, future in enumerate(as_completed(futures), 1):
            name, success, err = future.result()
            if success:
                print(f"[{i}] ✅ {name}")
            else:
                print(f"[{i}] ❌ {name}")
                with open(LOG_FILE, 'a') as log:
                    log.write(f"{name} :: {err}\n")
            results.append(success)

    print("\nSummary:")
    print(f"Success: {sum(results)}")
    print(f"Failed: {len(results) - sum(results)}")

if __name__ == '__main__':
    main()
