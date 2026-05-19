"""
answer.py — LangChain RAG pipeline: retrieve, format with APA keys, generate, then re-render citations.

Design choices:
  - The LLM is told to cite as [@ApaKey], e.g. [@BenderEtAl2021]
  - We pass the APA key in the context block so the LLM has the right token to emit
  - If the LLM hallucinates a key not in the map, we leave it untouched (and surface it in retrieved list)
  - Temperature 0 for reproducibility during eval
"""

import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from .citation_keys import load_key_map, zot_to_apa
from .retrieve import retrieve

load_dotenv()

SYSTEM = """\
You are a research assistant answering questions about a curated corpus of papers on LLMs as information intermediaries.

Rules:
1. Answer ONLY from the provided context. If the context is insufficient, say "The corpus doesn't directly answer this."
2. Cite supporting papers inline as [@APA_KEY] using the keys shown in the context (e.g., [@BenderEtAl2021]).
3. Be specific: name methods, datasets, and authors when relevant.
4. Keep answers under 300 words unless the question demands more.
"""

USER_TEMPLATE = """\
Question: {question}

Context (each item is a chunk from a paper, prefixed with [@APA_KEY] for citation):
{context}

Answer concisely with inline [@APA_KEY] citations.
"""


def format_context(chunks: list[dict], key_map: dict) -> str:
    blocks = []
    for c in chunks:
        apa = zot_to_apa(c["paper_id"], key_map)
        title = c.get("title") or ""
        blocks.append(f"[@{apa}] (paper title: \"{title[:90]}\")\n{c['text']}")
    return "\n\n".join(blocks)


def answer(question: str, k: int = 6, mode: str = "hybrid", model: str = "gpt-4o") -> dict:
    key_map = load_key_map()
    chunks = retrieve(question, mode=mode, k=k)
    context = format_context(chunks, key_map)
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("user", USER_TEMPLATE)])
    llm = ChatOpenAI(model=model, temperature=0)
    chain = prompt | llm
    resp = chain.invoke({"question": question, "context": context})

    return {
        "question": question,
        "answer": resp.content,
        "retrieved": [
            {
                "apa_key": zot_to_apa(c["paper_id"], key_map),
                "paper_id": c["paper_id"],
                "title": c["title"],
                "chunk_id": c["chunk_id"],
            }
            for c in chunks
        ],
    }


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What methods do papers in this corpus use to audit political bias in LLMs?"
    out = answer(q)
    print(out["answer"])
    print("\n--- retrieved ---")
    for r in out["retrieved"]:
        print(f"  [@{r['apa_key']:30s}] {r['title'][:60]}")
