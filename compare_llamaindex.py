"""
compare_llamaindex.py - Build a LlamaIndex retrieval pipeline over the same chunks
used by the LangChain pipeline, run both on the 25-question eval set, and print
a comparison table.

Run from the repo root after the main pipeline has populated data/chunks.jsonl
and data/key_map.json.
"""

import json
import os
import time
from pathlib import Path
from statistics import mean, median

import chromadb
from dotenv import load_dotenv
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.citation_keys import load_key_map
from src.retrieve import vector_search  # existing LangChain/Chroma vector retriever

load_dotenv()

CHUNKS_PATH = Path("./data/chunks.jsonl")
QUESTIONS_PATH = Path("./evals/questions.jsonl")
LLAMA_CHROMA_DIR = "./data/chroma_llamaindex"  # separate dir to not collide
LLAMA_COLLECTION = "zotero_papers_llamaindex"


def load_nodes() -> list[TextNode]:
    """Read existing chunks and turn them into LlamaIndex TextNodes."""
    nodes = []
    with CHUNKS_PATH.open() as f:
        for line in f:
            obj = json.loads(line)
            nodes.append(TextNode(
                text=obj["text"],
                id_=obj["chunk_id"],
                metadata={
                    "paper_id": obj["paper_id"],
                    "title": obj["title"],
                },
            ))
    return nodes


def build_llama_index() -> VectorStoreIndex:
    """Build a LlamaIndex VectorStoreIndex on top of a fresh local Chroma collection."""
    client = chromadb.PersistentClient(path=LLAMA_CHROMA_DIR)
    # Recreate cleanly each run
    try:
        client.delete_collection(LLAMA_COLLECTION)
    except Exception:
        pass
    coll = client.create_collection(LLAMA_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=coll)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    embed_model = OpenAIEmbedding(model="text-embedding-3-small")

    nodes = load_nodes()
    print(f"Indexing {len(nodes)} nodes with LlamaIndex...")
    index = VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        embed_model=embed_model,
    )
    return index


def llama_retrieve(index: VectorStoreIndex, query: str, k: int = 5) -> list[dict]:
    """Top-k retrieval via LlamaIndex returning the same shape as src.retrieve."""
    retriever = index.as_retriever(similarity_top_k=k)
    results = retriever.retrieve(query)
    return [
        {
            "paper_id": r.node.metadata.get("paper_id"),
            "title": r.node.metadata.get("title"),
            "chunk_id": r.node.id_,
            "score": r.score or 0.0,
        }
        for r in results
    ]


def hit_rate(retrieved_pids: list[str], gold_pids: list[str]) -> int:
    return int(any(p in gold_pids for p in retrieved_pids))


def reciprocal_rank(retrieved_pids: list[str], gold_pids: list[str]) -> float:
    for i, p in enumerate(retrieved_pids, 1):
        if p in gold_pids:
            return 1.0 / i
    return 0.0


def run_eval(retrieve_fn, questions, key_map, k=5):
    hits, rrs, lats = [], [], []
    for q in questions:
        gold_zot = [
            key_map["apa_to_zot"].get(k)
            for k in q.get("gold_apa_keys", [])
        ]
        gold_zot = [g for g in gold_zot if g]
        if not gold_zot:
            continue
        t0 = time.time()
        results = retrieve_fn(q["question"], k=k)
        lat = time.time() - t0
        retrieved_pids = [r["paper_id"] for r in results]
        hits.append(hit_rate(retrieved_pids, gold_zot))
        rrs.append(reciprocal_rank(retrieved_pids, gold_zot))
        lats.append(lat)
    return {
        "n": len(hits),
        f"hit@{k}": round(mean(hits), 3),
        "mrr": round(mean(rrs), 3),
        "p50": round(median(lats), 3),
        "p95": round(sorted(lats)[int(0.95 * len(lats))] if len(lats) > 1 else lats[0], 3),
    }


def main():
    questions = [json.loads(l) for l in QUESTIONS_PATH.read_text().splitlines() if l.strip()]
    key_map = load_key_map()
    print(f"Loaded {len(questions)} eval questions\n")

    print("=" * 60)
    print("Building LlamaIndex pipeline...")
    print("=" * 60)
    llama_idx = build_llama_index()

    print("\nRunning LangChain vector retrieval (existing pipeline)...")
    lc_results = run_eval(
        lambda q, k: vector_search(q, k=k),
        questions, key_map, k=5,
    )

    print("Running LlamaIndex retrieval...")
    li_results = run_eval(
        lambda q, k: llama_retrieve(llama_idx, q, k=k),
        questions, key_map, k=5,
    )

    # Print side-by-side
    print("\n" + "=" * 60)
    print("Comparison: LangChain vs LlamaIndex (k=5)")
    print("=" * 60)
    print(f"{'Metric':<10} {'LangChain':<12} {'LlamaIndex':<12}")
    print("-" * 36)
    for key in ["n", "hit@5", "mrr", "p50", "p95"]:
        print(f"{key:<10} {str(lc_results[key]):<12} {str(li_results[key]):<12}")

    # Save results
    Path("./evals/llamaindex_comparison.json").write_text(json.dumps({
        "langchain": lc_results,
        "llamaindex": li_results,
    }, indent=2))
    print("\nWrote evals/llamaindex_comparison.json")


if __name__ == "__main__":
    main()
