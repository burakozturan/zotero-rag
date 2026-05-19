"""
retrieve.py — Vector, BM25, and hybrid retrieval.

Why hybrid:
  - Vector search misses exact-term queries like method names ('Theil H',
    'DiD', 'BERT-base') because embeddings dilute rare tokens.
  - BM25 misses paraphrase ('audit study' vs 'experimental probe').
  - Reciprocal Rank Fusion (RRF) combines them with a simple, parameter-light
    formula. Strong baseline before introducing rerankers.

Output of retrieve():
  list of dicts with chunk_id, text, score, paper_id, title.
"""

import json
import os
from pathlib import Path
from typing import Literal

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

load_dotenv()

COLLECTION_NAME = "zotero_papers"
RRF_K = 60  # standard default


def _load_chroma():
    client = chromadb.PersistentClient(path=os.environ.get("CHROMA_DIR", "./data/chroma"))
    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"],
        model_name="text-embedding-3-small",
    )
    return client.get_collection(name=COLLECTION_NAME, embedding_function=ef)


def _load_bm25():
    docs, meta = [], []
    with Path("./data/chunks.jsonl").open() as f:
        for line in f:
            obj = json.loads(line)
            docs.append(obj["text"])
            meta.append(obj)
    tokenized = [d.lower().split() for d in docs]
    return BM25Okapi(tokenized), docs, meta


def vector_search(query: str, k: int = 10) -> list[dict]:
    coll = _load_chroma()
    res = coll.query(query_texts=[query], n_results=k)
    out = []
    for i in range(len(res["ids"][0])):
        out.append({
            "chunk_id": res["ids"][0][i],
            "text": res["documents"][0][i],
            "title": res["metadatas"][0][i].get("title", ""),
            "paper_id": res["metadatas"][0][i].get("paper_id", ""),
            "score": 1.0 - (res["distances"][0][i] if res.get("distances") else 0),
        })
    return out


def bm25_search(query: str, k: int = 10) -> list[dict]:
    bm25, docs, meta = _load_bm25()
    scores = bm25.get_scores(query.lower().split())
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        {
            "chunk_id": meta[i]["chunk_id"],
            "text": meta[i]["text"],
            "title": meta[i]["title"],
            "paper_id": meta[i]["paper_id"],
            "score": float(scores[i]),
        }
        for i in top
    ]


def hybrid_search(query: str, k: int = 10) -> list[dict]:
    """Reciprocal Rank Fusion of vector and BM25 results."""
    v = vector_search(query, k=k * 2)
    b = bm25_search(query, k=k * 2)
    rrf: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for rank, r in enumerate(v):
        rrf[r["chunk_id"]] = rrf.get(r["chunk_id"], 0) + 1.0 / (RRF_K + rank + 1)
        by_id[r["chunk_id"]] = r
    for rank, r in enumerate(b):
        rrf[r["chunk_id"]] = rrf.get(r["chunk_id"], 0) + 1.0 / (RRF_K + rank + 1)
        by_id.setdefault(r["chunk_id"], r)
    top_ids = sorted(rrf.keys(), key=lambda x: rrf[x], reverse=True)[:k]
    out = []
    for cid in top_ids:
        r = dict(by_id[cid])
        r["score"] = rrf[cid]
        out.append(r)
    return out


def retrieve(query: str, mode: Literal["vector", "bm25", "hybrid"] = "hybrid", k: int = 10):
    if mode == "vector":
        return vector_search(query, k)
    if mode == "bm25":
        return bm25_search(query, k)
    return hybrid_search(query, k)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "audit methods for political bias in LLMs"
    for r in retrieve(q, mode="hybrid", k=5):
        print(f"[{r['score']:.4f}] {r['title'][:60]}")
        print(f"  {r['text'][:200]}...\n")
