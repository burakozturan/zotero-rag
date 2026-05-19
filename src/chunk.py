"""
chunk.py — Read PDFs, split into overlapping token-windowed chunks.

Design choices:
  - 500 tokens, 50 overlap: standard starting point. Tune with eval, not feel.
  - Section-aware split is a stretch goal: detect 'Abstract', 'Introduction',
    'Methods', etc., and keep section boundaries when possible.
  - tiktoken's cl100k_base matches OpenAI embeddings, so chunk size in tokens
    is consistent with what the embedding model will see.

Output: chunks.jsonl, one JSON object per chunk with paper_id, chunk_id, text,
and basic positional metadata.
"""

import json
import os
from pathlib import Path
from typing import Iterable

import tiktoken
from pypdf import PdfReader

CHUNK_TOKENS = 500
OVERLAP_TOKENS = 50
ENCODING = "cl100k_base"


def read_pdf_text(pdf_path: Path) -> str:
    """Extract text from PDF. Fallback to pdfplumber if pypdf returns nothing."""
    try:
        reader = PdfReader(str(pdf_path))
        pages = [p.extract_text() or "" for p in reader.pages]
        text = "\n".join(pages)
        if len(text.strip()) > 200:
            return text
    except Exception as e:
        print(f"  [pypdf failed] {pdf_path.name}: {e}")

    try:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            return "\n".join((p.extract_text() or "") for p in pdf.pages)
    except Exception as e:
        print(f"  [pdfplumber failed] {pdf_path.name}: {e}")
        return ""


def token_chunks(text: str, size: int = CHUNK_TOKENS, overlap: int = OVERLAP_TOKENS) -> Iterable[str]:
    enc = tiktoken.get_encoding(ENCODING)
    toks = enc.encode(text)
    if len(toks) == 0:
        return
    step = size - overlap
    for start in range(0, len(toks), step):
        chunk_toks = toks[start : start + size]
        if not chunk_toks:
            break
        yield enc.decode(chunk_toks)


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()

    meta_path = Path(os.environ.get("META_PATH", "./data/meta.json"))
    out_path = Path("./data/chunks.jsonl")
    records = json.loads(meta_path.read_text())

    total = 0
    with out_path.open("w") as f:
        for rec in records:
            if not rec.get("pdf_path"):
                continue
            text = read_pdf_text(Path(rec["pdf_path"]))
            if not text.strip():
                continue
            for i, chunk in enumerate(token_chunks(text)):
                obj = {
                    "paper_id": rec["zotero_key"],
                    "chunk_id": f"{rec['zotero_key']}::{i:04d}",
                    "title": rec["title"],
                    "year": rec["year"],
                    "authors": rec["authors"],
                    "text": chunk,
                }
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                total += 1
    print(f"Wrote {total} chunks to {out_path}")


if __name__ == "__main__":
    main()
