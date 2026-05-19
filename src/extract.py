"""
extract.py — Use an LLM to extract structured entities and relations from each paper.

Design (v2):
  - **Controlled methods vocabulary**: GPT-4o-mini picks methods from a fixed list
    of 25 categories common in the LLMs-as-information-intermediaries literature,
    rather than free-form extraction. Trades coverage for cleanliness.
  - **Capped extraction**: at most 3 primary methods, 3 datasets, 3 claims per paper.
    Forces ranking instead of dumping every nounish phrase.
  - **Per-paper text**: abstract + first chunks of body, capped at 8000 chars.
  - **Strict JSON schema** via function calling.
  - **Entity resolution**: method names normalized through canonical_method() before
    being added to the graph, so casing and spacing variants collapse.

What's intentionally NOT here (and is in the limitations section of README):
  - The vocabulary is hand-curated, not learned from the corpus.
  - No relation extraction beyond uses_method / evaluated_on / makes_claim / cites.
  - Entity resolution is rule-based, not embedding-based clustering.
"""

import json
import os
import pickle
import re
from pathlib import Path

import networkx as nx
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

# Controlled vocabulary, curated from common methods in the LLMs as information
# intermediaries literature (three pillars: simulating behavior, auditing bias,
# multi-agent dynamics). Categories are intentionally broad to maximize hits.
METHOD_VOCAB = [
    "audit study",
    "agent-based simulation",
    "multi-agent simulation",
    "survey simulation",
    "behavioral experiment",
    "human comparison study",
    "fine-tuning",
    "prompt engineering",
    "prompting variation analysis",
    "embedding analysis",
    "retrieval-augmented generation",
    "knowledge probing",
    "benchmark evaluation",
    "qualitative coding",
    "content analysis",
    "sentiment analysis",
    "regression analysis",
    "causal inference",
    "network analysis",
    "game-theoretic experiment",
    "naming game / convention experiment",
    "moral dilemma evaluation",
    "theory of mind task",
    "literature review",
    "theoretical framework",
]

EXTRACTION_PROMPT = """\
You are extracting structured knowledge from a scientific paper on LLMs as information intermediaries.

From the text below, identify:
- methods: techniques the paper USES. Pick from this fixed vocabulary ONLY. Return at most 3, ranked by centrality to the paper. If none fit, return an empty list.
  Vocabulary: {vocab}
- datasets: data sources or benchmarks the paper relies on, e.g. specific corpora, surveys, or model outputs. Return at most 3, short noun phrases.
- claims: at most 3 main empirical or theoretical claims. Short noun phrases or single short sentences, not full paragraphs.
- cites: at most 5 specific prior works the paper builds on or argues against. Use 'Author Year' format.

Return STRICT JSON matching the schema. Do not invent methods outside the vocabulary.
"""

SCHEMA = {
    "name": "extract_paper_knowledge",
    "description": "Extract structured entities from a paper.",
    "parameters": {
        "type": "object",
        "properties": {
            "methods": {
                "type": "array",
                "items": {"type": "string", "enum": METHOD_VOCAB},
                "maxItems": 3,
            },
            "datasets": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
            "claims": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
            "cites": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        },
        "required": ["methods", "datasets", "claims", "cites"],
    },
}


def canonical_method(s: str) -> str:
    """Normalize a method label: lowercase, strip, collapse whitespace."""
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def canonical_dataset(s: str) -> str:
    """Lighter normalization for datasets (preserve casing of acronyms)."""
    return re.sub(r"\s+", " ", s.strip())


def extract_one(text: str) -> dict:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": EXTRACTION_PROMPT.format(vocab=", ".join(METHOD_VOCAB))},
            {"role": "user", "content": text[:8000]},
        ],
        tools=[{"type": "function", "function": SCHEMA}],
        tool_choice={"type": "function", "function": {"name": "extract_paper_knowledge"}},
        temperature=0,
    )
    args = resp.choices[0].message.tool_calls[0].function.arguments
    return json.loads(args)


def main() -> None:
    meta_path = Path(os.environ.get("META_PATH", "./data/meta.json"))
    chunks_path = Path("./data/chunks.jsonl")
    out_jsonl = Path("./data/extractions.jsonl")
    kg_path = Path(os.environ.get("KG_PATH", "./data/kg.pkl"))

    # Concatenate the first few chunks per paper into ~8000 chars
    paper_text: dict[str, str] = {}
    with chunks_path.open() as f:
        for line in f:
            obj = json.loads(line)
            pid = obj["paper_id"]
            if pid not in paper_text:
                paper_text[pid] = ""
            if len(paper_text[pid]) < 8000:
                paper_text[pid] += "\n" + obj["text"]

    meta_by_id = {r["zotero_key"]: r for r in json.loads(meta_path.read_text())}
    G = nx.MultiDiGraph()

    with out_jsonl.open("w") as f:
        for i, (pid, text) in enumerate(paper_text.items(), 1):
            meta = meta_by_id.get(pid, {})
            print(f"  [{i}/{len(paper_text)}] {meta.get('title', pid)[:60]}")
            try:
                ext = extract_one(text)
            except Exception as e:
                print(f"    extraction failed: {e}")
                continue
            f.write(json.dumps({"paper_id": pid, **ext}) + "\n")

            G.add_node(pid, type="paper", title=meta.get("title", ""), year=meta.get("year", ""))
            for author in meta.get("authors", []):
                a = canonical_method(author)
                if not a:
                    continue
                G.add_node(a, type="author", label=author)
                G.add_edge(pid, a, rel="authored_by")
            for m in ext["methods"]:
                cm = canonical_method(m)
                n = f"method::{cm}"
                G.add_node(n, type="method", label=m, canonical=cm)
                G.add_edge(pid, n, rel="uses_method")
            for d in ext["datasets"]:
                cd = canonical_dataset(d)
                n = f"dataset::{cd.lower()}"
                G.add_node(n, type="dataset", label=d, canonical=cd)
                G.add_edge(pid, n, rel="evaluated_on")
            for c in ext["claims"]:
                n = f"claim::{c.lower()[:80]}"
                G.add_node(n, type="claim", label=c)
                G.add_edge(pid, n, rel="makes_claim")
            for cit in ext["cites"]:
                n = f"cite::{cit.lower()[:80]}"
                G.add_node(n, type="cite_ref", label=cit)
                G.add_edge(pid, n, rel="cites")

    with kg_path.open("wb") as f:
        pickle.dump(G, f)
    print(f"\nKG: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges -> {kg_path}")


if __name__ == "__main__":
    main()
