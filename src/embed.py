"""
embed.py — Embed chunks with OpenAI and store in a local Chroma collection.

Design choices:
  - text-embedding-3-small: 1536 dim, $0.02 / 1M tokens. 78 papers * ~50 chunks
    each * 500 tokens is well under $1 to embed.
  - Batched API calls (100 at a time) to stay under the rate limit.
  - One chroma collection per run; metadata stored alongside vectors for filtering.
"""

import json
import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

EMBED_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "zotero_papers"
BATCH = 100


def main() -> None:
    chunks_path = Path("./data/chunks.jsonl")
    chroma_dir = os.environ.get("CHROMA_DIR", "./data/chroma")

    client = chromadb.PersistentClient(path=chroma_dir)
    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"],
        model_name=EMBED_MODEL,
    )
    # Recreate cleanly so re-runs don't dedupe by id mismatch
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    coll = client.create_collection(name=COLLECTION_NAME, embedding_function=ef)

    docs, ids, metas = [], [], []
    with chunks_path.open() as f:
        for line in f:
            obj = json.loads(line)
            docs.append(obj["text"])
            ids.append(obj["chunk_id"])
            metas.append({
                "paper_id": obj["paper_id"],
                "title": obj["title"],
                "year": obj["year"],
                "authors": "; ".join(obj["authors"][:5]),
            })

    print(f"Embedding {len(docs)} chunks in batches of {BATCH}...")
    for i in range(0, len(docs), BATCH):
        coll.add(
            documents=docs[i : i + BATCH],
            ids=ids[i : i + BATCH],
            metadatas=metas[i : i + BATCH],
        )
        print(f"  {min(i + BATCH, len(docs))}/{len(docs)}")
    print(f"Collection size: {coll.count()}")


if __name__ == "__main__":
    main()
