# zotero-rag

A retrieval and reasoning system over a curated corpus of academic papers on **LLMs as information intermediaries**.

The corpus is my own Zotero collection: 78 papers on three thematic pillars, (1) simulating human behavior, (2) auditing bias in LLMs, (3) multi-agent dynamics. Chunked into ~3,000 segments, embedded with OpenAI, indexed in Chroma, retrieved via hybrid vector+BM25 with reciprocal rank fusion, answered with GPT-4o, evaluated on a hand-labeled question set.

This is a research-grade prototype, not a production system. The point is to test design choices in retrieval, knowledge extraction, and evaluation on a real, narrowly scoped scientific corpus.

## What it does

1. **Ingests** papers from a Zotero collection (cloud API, with local-storage fallback for papers stored only on disk).
2. **Generates citation keys** in APA style (`BenderEtAl2021`) from author and year metadata, persisted as a bidirectional map to Zotero keys.
3. **Chunks** each paper into 500-token windows with 50-token overlap.
4. **Embeds** chunks with `text-embedding-3-small` and stores them in a local Chroma collection.
5. **Extracts** entities and relations (methods, datasets, claims, citations) using GPT-4o-mini with strict JSON output, stored as a NetworkX graph.
6. **Retrieves** relevant context using vector search, BM25, or RRF hybrid.
7. **Answers** user questions with inline `[@APAKey]` citations, using GPT-4o.
8. **Evaluates** retrieval and answer quality on 20 hand-labeled questions across all three pillars.

## Citation keys

Internally the system uses Zotero attachment keys (e.g. `VGL2DM8W`). For human readability and to match how the literature is normally cited, the system also generates APA-style keys:

| Rule | Example |
|---|---|
| 1 author | `Bender2021` |
| 2 authors | `BenderGebru2021` |
| 3+ authors | `BenderEtAl2021` |
| Collision suffix | `Smith2024a`, `Smith2024b` |

The map is built from `data/meta.json` and saved to `data/key_map.json`. Build or rebuild with:

```bash
python -m src.citation_keys
```

This adds no cost and is reversible: the canonical identifier in Chroma remains the Zotero key.

## Architecture

```
Zotero (cloud + local) ──► ingest.py ──► PDFs + metadata
                                              │
                              ┌───────────────┤
                              ▼               ▼
                       citation_keys.py    chunk.py  (500 tok, 50 overlap)
                              │                       │
                              ▼                       ▼
                       data/key_map.json       embed.py / extract.py
                                                       │
                              ┌─────────────────┬──────┴─────┐
                              ▼                 ▼            ▼
                          Chroma          NetworkX      meta.json
                              │                 │
                              └────────┬────────┘
                                       ▼
                              retrieve.py  (vector | BM25 | hybrid RRF)
                                       │
                                       ▼
                              answer.py  (citations rendered as [@ApaKey])
                                       │
                                       ▼
                              FastAPI  (POST /ask, /retrieve, GET /kg/methods)
```

## Corpus stats

- **81 items** in source collection (incl. 1 garbage entry and a small number of duplicates, kept for honesty)
- **60 PDFs** retrieved (55 via Zotero cloud API, 5 via local-storage fallback)
- **21 missing** (no PDF attached in Zotero, future work: chase via Unpaywall + DOI)
- **2,952 chunks** after tokenization
- **~49 chunks per paper** on average

## Evaluation

Hand-labeled question set of 25 questions across the three pillars (auditing bias, simulating behavior, multi-agent dynamics) plus cross-pillar synthesis questions. Each question is annotated with the set of papers known to answer it from a domain-expert read of the corpus, covering 62 unique papers in total.

Metrics:
- **hit@k**: did any retrieved paper appear in the gold set, in the top k?
- **mrr**: mean reciprocal rank of the first relevant paper
- **latency p50 / p95** across all 25 questions

Results (`python -m evals.run_eval`):

| Retriever | k  | hit@k | mrr   | p50 latency | p95 latency |
|-----------|----|-------|-------|-------------|-------------|
| vector    | 5  | 0.880 | 0.808 | 0.40s       | 3.90s*      |
| vector    | 10 | 0.880 | 0.808 | 0.31s       | 9.68s*      |
| bm25      | 5  | 0.760 | 0.680 | 0.17s       | 0.21s       |
| bm25      | 10 | 0.880 | 0.694 | 0.18s       | 0.20s       |
| **hybrid**| **5**  | **0.920** | **0.813** | 0.46s       | 0.64s       |
| hybrid    | 10 | 0.920 | 0.760 | 0.45s       | 1.19s       |

*High p95 latency for vector reflects occasional cold-start OpenAI embedding calls. Hybrid latency is more stable because BM25 dominates the p95 path.*

### Findings

**Hybrid retrieval slightly outperforms vector on hit@k.** Hybrid retrieves at least one correct paper for 92% of questions at k=5; vector for 88%. BM25 alone is worst on hit@5 (76%) but catches up at k=10 (88%), suggesting it finds the right papers, just lower in the ranking.

**The MRR story is more interesting than the hit@k story.** At k=5, hybrid and vector are essentially tied on MRR (0.813 vs 0.808). At k=10, vector beats hybrid (0.808 vs 0.760). So hybrid is finding correct papers *more often*, but when both retrievers return a hit, vector tends to rank it higher. The fusion (RRF) is helping recall but hurting precision-of-top-rank.

**Diagnosis: the bottleneck isn't retrieval, it's reranking.** With hit@5 already at 92%, the system pulls in relevant papers reliably. The remaining 8% miss rate at k=5, and the MRR gap between hit@k and ideal ranking, are both reranker problems. A cross-encoder over the top 20 hybrid results would likely close both gaps.

**Next iteration:** drop the choice between vector and hybrid (the difference is small enough that either is defensible), and invest the latency budget in a cross-encoder reranker. Compare reranker-on-top-of-vector vs reranker-on-top-of-hybrid against the same 25-question gold set.

### LangChain vs LlamaIndex

Built a parallel retrieval pipeline using LlamaIndex over the same chunked corpus and embeddings (`text-embedding-3-small`, persistent Chroma) and ran both against the 25-question eval (`python -m compare_llamaindex`):

| Pipeline   | hit@5 | MRR   | p50 latency | p95 latency |
|------------|-------|-------|-------------|-------------|
| LangChain  | 0.88  | 0.808 | 0.27s       | 0.59s       |
| LlamaIndex | 0.88  | 0.745 | 0.17s       | 0.66s       |

Both pipelines retrieved the right papers equally often (hit@5 tied at 0.88). LangChain ranked them better when both found a hit (MRR 0.81 vs 0.75); LlamaIndex was faster at the median but more variable at the tail.

Kept LangChain for the main pipeline because the modular retriever interface made it straightforward to swap in BM25 and the RRF hybrid retriever for the eval. LlamaIndex's higher-level query engines abstract retrieval mechanics in ways that would slow down direct experimentation with different retrievers. Would revisit LlamaIndex for use cases that benefit from its built-in agent and query-engine abstractions.

## Diagnostic finding

After running 5 representative queries across the three pillars (see `EXAMPLES.md`), a consistent failure mode emerged: **the system handles argumentative and claim-based queries well, but underperforms on methods-specific queries.**

A query like "What evidence shows LLMs have ideological positions?" produces a specific, well-attributed answer naming concrete findings (pro-environmental views, left-libertarian alignment, framing sensitivity). A query like "What methods do papers use to audit political bias?" produces a generic answer that a reader could have written without reading the cited papers.

The structural cause is that academic papers state arguments throughout (intro, discussion, conclusion) but concentrate methods information in a single 2-3 page block. Fixed-length, section-unaware chunks under-sample methods sections and over-sample argumentative passages, so hybrid retrieval is more likely to find chunks containing claims than chunks describing techniques.

Planned fix: section-aware chunking. Split papers by detected section heading (Abstract, Introduction, Methods, Results, Discussion, Conclusion) and apply a retrieval boost to methods-section chunks when the query contains "method," "approach," "technique," "how do," or similar markers.

## Knowledge graph layer

Beyond retrieval, the system extracts a structured knowledge graph from each paper: methods, datasets, claims, and prior-work citations. Methods are restricted to a 25-item controlled vocabulary picked from the literature (audit study, agent-based simulation, fine-tuning, prompt engineering, etc.), with at most 3 per paper, ranked by centrality.

The KG enables analytical queries that vector RAG cannot answer well: "which methods co-occur across this literature," "which papers use both X and Y," "how is method usage distributed." It complements RAG rather than replacing it.

Graph stats after running `python -m src.extract` on 60 papers:

- **852 nodes**, **1,039 edges**
- **22 distinct methods**, **140 dataset mentions**, **60 papers**, ~50 author nodes

Top methods across the corpus:

| Method | Papers |
|---|---|
| benchmark evaluation | 34 |
| prompt engineering | 23 |
| theoretical framework | 21 |
| qualitative coding | 13 |
| behavioral experiment | 12 |
| literature review | 12 |
| fine-tuning | 10 |
| multi-agent simulation | 5 |
| content analysis | 4 |
| survey simulation, human comparison study | 3 each |

Top method co-occurrences:

| Pair | Co-occurring papers |
|---|---|
| benchmark evaluation + prompt engineering | 19 |
| literature review + theoretical framework | 11 |
| benchmark evaluation + qualitative coding | 11 |
| fine-tuning + prompt engineering | 8 |
| benchmark evaluation + theoretical framework | 8 |

### Documented KG limitations

**Recall-precision tradeoff from the methods cap.** The 3-method cap improves precision (no more "nine studies" as a method) but trades recall: foundational papers sometimes get tagged with their broadest methods rather than their most distinctive ones. Argyle et al.'s "Out of One, Many" is the canonical survey-simulation paper, but the controlled-vocabulary extractor tagged it with broader categories. Fix: drop the cap and allow multi-label tagging, or post-process with embedding similarity to merge overlapping method nodes.

**Datasets are not controlled.** 140 dataset mentions across 60 papers is too high. "ANES" / "American National Election Studies" / "ANES 2020" become separate nodes. Datasets are free-form text in the schema because the vocabulary is open-ended. Fix: pass two: cluster dataset strings with embedding similarity and merge nodes within a threshold.

**No higher-order relations.** The KG captures `uses_method`, `evaluated_on`, `makes_claim`, `cites`. It does not capture `critiques`, `extends`, `replicates`, which are the more interesting relations across this literature. Adding them needs either fine-tuned NER or much more careful prompting.

These are real engineering tradeoffs, not unfinished work. Each has a concrete fix and a concrete reason it wasn't taken in v1.

## Layout

```
zotero-rag/
├── README.md
├── EXAMPLES.md
├── requirements.txt
├── .env.example
├── src/
│   ├── ingest.py        # Zotero API + local-storage fallback
│   ├── citation_keys.py # APA-style key generation + persisted map
│   ├── chunk.py         # 500-token windowed chunking
│   ├── embed.py         # OpenAI embeddings -> Chroma
│   ├── extract.py       # LLM-based entity/relation extraction -> NetworkX
│   ├── retrieve.py      # vector / BM25 / RRF hybrid
│   ├── answer.py        # LangChain RAG with [@ApaKey] citations
│   ├── kg.py            # graph queries (methods, papers, traversal)
│   └── api.py           # FastAPI endpoints
├── evals/
│   ├── questions.jsonl  # 20 hand-labeled Q/gold-APA-key pairs
│   ├── list_papers.py   # helper for filling gold APA keys
│   ├── run_eval.py      # retrieval@k, MRR, latency harness
│   └── results.jsonl    # eval output
├── data/                # gitignored: PDFs, chroma db, KG pickle, meta, key_map
└── notebooks/           # exploratory work
```

## Quickstart

```bash
git clone <this repo>
cd zotero-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in OPENAI_API_KEY, ZOTERO_API_KEY, ZOTERO_USER_ID

# one-time pipeline
python -m src.ingest --collection <your_collection_key>
python -m src.citation_keys   # build APA key map
python -m src.chunk
python -m src.embed
python -m src.extract         # optional; needed for /kg endpoints

# ask a question
python -m src.answer "What datasets are used to benchmark political bias in LLMs?"

# run the API
uvicorn src.api:app --reload
# then: curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"q": "..."}'

# evaluate
python -m evals.run_eval
```

## Design decisions

| Decision | Choice | Why | What I'd reconsider in production |
|---|---|---|---|
| Vector DB | Chroma (local persistent) | Zero infra, works offline, dev-fast | Qdrant or Weaviate for scale + filtering |
| Embeddings | `text-embedding-3-small` (1536d) | $0.02 per 1M tokens, good enough for 78 papers | Benchmark BGE, E5, voyage against eval set |
| Chunking | 500 tokens, 50 overlap, character-naive | Standard baseline | Section-aware chunking (see diagnostic above) |
| Retrieval | Hybrid (vector + BM25, RRF k=60); **hybrid wins on hit@k, vector wins on MRR at higher k** (see Evaluation) | Different retrievers make different kinds of errors; eval reveals reranking is the bottleneck | Add cross-encoder reranker over top-20, measure lift |
| Citation keys | APA-style generated from metadata | Readable in answers and eval; no plugin dependency | BetterBibTeX keys if user has them |
| KG storage | NetworkX pickle | In-memory, integrates with existing network analysis stack | Neo4j or NebulaGraph for production graph queries |
| Extraction LLM | GPT-4o-mini, JSON-schema-constrained | Cost-quality tradeoff for structured fields | Test open-source for cost |
| Answer LLM | GPT-4o, temperature 0 | Reproducibility during eval | Quantize/host smaller model if cost-sensitive |

## What's intentionally not here

- **No fine-tuning.** Push as far as possible with retrieval and prompting before training anything.
- **No agentic loop.** RAG quality needs to be isolated before adding multi-step reasoning. LangGraph integration planned as next iteration.
- **No reranker.** Baseline first; add a cross-encoder once the eval set has stabilized.

## What's next

1. **Cross-encoder reranker over top-20 retrieved results.** The eval shows the system's main bottleneck is reranking, not retrieval. Hit@5 is already 92%; closing the MRR gap means a reranker, not a different retriever.
2. **Section-aware chunking** for the methods-vs-claims asymmetry described above. Even at 92% hit@5, answer specificity on methods queries is low.
3. LangGraph agent: search → follow citations → multi-paper synthesis. Adds the "agentic workflows" piece.
4. Streamlit interface so non-coders (including me, in actual literature review work) can use the corpus.
5. Synthetic question generation against a held-out hand-labeled gold set, to scale eval beyond 25 questions.

## Why this corpus

Generic RAG demos use Wikipedia or arbitrary PDF dumps. This is a curated, domain-specific scientific corpus with a known thematic structure, so the retrieval problem is well-defined and evaluable: a question about "audit methods for political bias in LLMs" should pull from the bias-auditing pillar, not the multi-agent papers. That structure makes hit@k and MRR meaningful in a way they aren't for open-domain RAG demos.

The corpus is also the literature review for my dissertation work on LLMs as information intermediaries, so improvements to this system pay off in actual research, not just as a portfolio piece.
