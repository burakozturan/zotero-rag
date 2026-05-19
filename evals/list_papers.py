"""
list_papers.py — Print paper APA key, zotero key, and title.

Run:
    python3 -m evals.list_papers           # all papers
    python3 -m evals.list_papers bias      # filter titles containing 'bias'
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.citation_keys import load_key_map

load_dotenv()


def main() -> None:
    meta_path = Path(os.environ.get("META_PATH", "./data/meta.json"))
    records = json.loads(meta_path.read_text())
    km = load_key_map()
    filter_str = (sys.argv[1] if len(sys.argv) > 1 else "").lower()

    rows = []
    for r in records:
        title = (r.get("title") or "").strip()
        if filter_str and filter_str not in title.lower():
            continue
        zk = r.get("zotero_key", "")
        apa = km["zot_to_apa"].get(zk, "")
        has_pdf = "✓" if r.get("pdf_path") else " "
        rows.append((apa, zk, has_pdf, title[:80]))

    # Sort by APA key for readability
    rows.sort(key=lambda x: x[0])
    print(f"{'APA key':28s}  {'Zotero':10s}  PDF  Title")
    print("-" * 110)
    for apa, zk, pdf, title in rows:
        print(f"{apa:28s}  {zk:10s}  [{pdf}]  {title}")


if __name__ == "__main__":
    main()
