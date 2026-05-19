"""
api.py — Minimal FastAPI surface for the system.

Endpoints:
  POST /ask        -> RAG answer with citations
  POST /retrieve   -> retrieval only (for eval and debugging)
  GET  /kg/methods -> most common methods across the corpus

This is the 'lightweight service layer' the Gallup posting lists as preferred.
Run:  uvicorn src.api:app --reload
"""

from fastapi import FastAPI
from pydantic import BaseModel

from .answer import answer
from .kg import load_graph, most_common_methods
from .retrieve import retrieve

app = FastAPI(title="Zotero RAG", version="0.1.0")


class Ask(BaseModel):
    q: str
    k: int = 6
    mode: str = "hybrid"
    model: str = "gpt-4o"


class Retrieve(BaseModel):
    q: str
    k: int = 10
    mode: str = "hybrid"


@app.post("/ask")
def post_ask(req: Ask):
    return answer(req.q, k=req.k, mode=req.mode, model=req.model)


@app.post("/retrieve")
def post_retrieve(req: Retrieve):
    return {"results": retrieve(req.q, mode=req.mode, k=req.k)}


@app.get("/kg/methods")
def get_methods(top_n: int = 20):
    G = load_graph()
    return {"methods": [{"method": m, "count": c} for m, c in most_common_methods(G, top_n)]}


@app.get("/health")
def health():
    return {"ok": True}
