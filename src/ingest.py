"""
ingest.py — Pull papers from a Zotero collection.

For each item in the target collection:
  - Save metadata (title, authors, year, abstract, DOI, tags) to meta.json
  - If a PDF attachment exists in the Zotero cloud, download it
  - Otherwise, fall back to the local Zotero storage folder (~/Zotero/storage/<KEY>/*.pdf)
  - If neither is available, flag 'missing_pdf' for later chasing

Usage:
    python -m src.ingest --collection BXBZ54TX
    python -m src.ingest --collection BXBZ54TX --limit 10
"""

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pyzotero import zotero

load_dotenv()

LOCAL_STORAGE = Path(
    os.environ.get("ZOTERO_LOCAL_STORAGE", str(Path.home() / "Zotero" / "storage"))
)


def get_client() -> zotero.Zotero:
    return zotero.Zotero(
        library_id=os.environ["ZOTERO_USER_ID"],
        library_type=os.environ.get("ZOTERO_LIBRARY_TYPE", "user"),
        api_key=os.environ["ZOTERO_API_KEY"],
    )


def extract_metadata(item: dict) -> dict:
    data = item.get("data", {})
    return {
        "zotero_key": data.get("key"),
        "item_type": data.get("itemType"),
        "title": data.get("title"),
        "authors": [
            f"{c.get('firstName', '')} {c.get('lastName', '')}".strip()
            for c in data.get("creators", [])
            if c.get("creatorType") == "author"
        ],
        "year": (data.get("date") or "")[:4],
        "abstract": data.get("abstractNote", ""),
        "doi": data.get("DOI", ""),
        "url": data.get("url", ""),
        "tags": [t.get("tag") for t in data.get("tags", [])],
    }


def find_local_pdf(attachment_key: str) -> Optional[Path]:
    """
    Zotero stores attachments at ~/Zotero/storage/<KEY>/<filename>.pdf
    """
    folder = LOCAL_STORAGE / attachment_key
    if not folder.exists() or not folder.is_dir():
        return None
    pdfs = list(folder.glob("*.pdf"))
    if pdfs:
        return pdfs[0]
    return None


def fetch_pdf(zot: zotero.Zotero, parent_key: str, pdf_dir: Path) -> tuple[Optional[str], str]:
    """
    For a parent item, try cloud then local for each PDF child attachment.
    Returns (local_path_in_pdf_dir, source) where source is 'cloud', 'local', or 'none'.
    """
    children = zot.children(parent_key)
    pdf_children = [c for c in children if c.get("data", {}).get("contentType") == "application/pdf"]
    if not pdf_children:
        return None, "none"

    out_path = pdf_dir / f"{parent_key}.pdf"

    # Try cloud first
    for child in pdf_children:
        att_key = child["data"]["key"]
        try:
            pdf_bytes = zot.file(att_key)
            out_path.write_bytes(pdf_bytes)
            return str(out_path), "cloud"
        except Exception:
            pass

    # Fall back to local storage
    for child in pdf_children:
        att_key = child["data"]["key"]
        local = find_local_pdf(att_key)
        if local:
            shutil.copy(local, out_path)
            return str(out_path), "local"

    return None, "none"


def ingest(collection_key: str, limit: Optional[int] = None) -> None:
    zot = get_client()
    pdf_dir = Path(os.environ.get("PDF_DIR", "./data/pdfs"))
    pdf_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path(os.environ.get("META_PATH", "./data/meta.json"))
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    items = zot.collection_items_top(collection_key)
    if limit:
        items = items[:limit]
    print(f"Found {len(items)} items in collection {collection_key}")
    print(f"Local Zotero storage: {LOCAL_STORAGE}  exists={LOCAL_STORAGE.exists()}")

    records = []
    counts = {"cloud": 0, "local": 0, "none": 0}
    for i, item in enumerate(items, 1):
        meta = extract_metadata(item)
        pdf_path, source = fetch_pdf(zot, meta["zotero_key"], pdf_dir)
        meta["pdf_path"] = pdf_path
        meta["pdf_source"] = source
        meta["missing_pdf"] = pdf_path is None
        counts[source] += 1
        tag = {"cloud": "yes(cloud)", "local": "yes(local)", "none": "NO"}[source]
        print(f"  [{i}/{len(items)}] {meta['title'][:60]:60s}  pdf={tag}")
        records.append(meta)

    meta_path.write_text(json.dumps(records, indent=2, ensure_ascii=False))
    print(f"\nWrote {len(records)} records to {meta_path}")
    print(f"PDFs:  cloud={counts['cloud']}  local={counts['local']}  missing={counts['none']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default=os.environ.get("ZOTERO_COLLECTION_KEY"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    ingest(args.collection, args.limit)
