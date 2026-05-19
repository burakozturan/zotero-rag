# Example queries and answers

Real outputs from `python -m src.answer "..."` against the indexed corpus (78 papers, 2,952 chunks, hybrid retrieval k=6, GPT-4o). Citations use APA-style keys generated from author + year metadata.

The system originally cited papers by zotero key (e.g. `[P:VGL2DM8W]`). It now uses readable APA keys (`[@BenderEtAl2021]`) with a key map persisted at `data/key_map.json`. The mapping is one-to-one and reversible, used for human readability without changing what is stored in Chroma.

---

## Q1: What methods do papers use to audit political bias in LLMs?

The system produced a generic answer here. See the diagnostic note at the bottom for why.

Retrieved (top 6):
- `[@KamruzzamanEtAl2023]` Investigating subtler biases in LLMs
- `[@?]` How large language models can reshape collective intelligence
- `[@WeiKumarZhang2025]` Addressing bias in generative AI
- `[@BenderEtAl2021]` On the Dangers of Stochastic Parrots
- `[@GallegosEtAl2024]` Bias and Fairness in Large Language Models: A Survey

Answer (paraphrased): bias detection and quantification; task formulation for evaluating stereotyped associations; interdisciplinary approaches; cultural context considerations. The answer is structurally sound but content-neutral, no specific techniques named.

---

## Q2: What evidence shows LLMs have ideological positions?

Strong, specific answer.

Retrieved (top 6):
- `[@?]` AI language model rivals expert ethicist
- `[@DurmusEtAl2023]` Towards measuring the representation of subjective global opinions
- `[@?]` A roadmap for evaluating moral competence
- `[@XieEtAl2024]` Can large language model agents simulate human trust behaviors?
- `[@?]` Knowledge of cultural moral norms in large language models

Answer key claims: LLMs express pro-environmental, left-libertarian views and align with left-leaning US demographic groups `[@DurmusEtAl2023]`. Reflect and amplify biases in training data along gender, race, and religion `[@DurmusEtAl2023]`. Outputs vary with framing; minor prompt changes can flip sentiment `[@?]` (moral-competence roadmap).

---

## Q3: What are the main critiques of using LLMs to study public opinion?

Excellent, specific answer.

Retrieved (top 6):
- `[@BisbeeEtAl2024]` Synthetic Replacements for Human Survey Data
- `[@?]` Divergent creativity in humans and large language models
- `[@Bail2024]` Can Generative AI improve social science?

Answer key claims: algorithmic fidelity problems for LLMs not trained on survey respondent interdependencies; precision excessively high, complicating power analyses `[@BisbeeEtAl2024]`. Training corpora not representative of public-at-large; ideological/dispositional biases in default persona `[@BisbeeEtAl2024]`. Reproducibility complicated by GPU access and different computing paradigms `[@BisbeeEtAl2024]`. Methodological risks include LLMs drawing on online test materials inadvertently `[@?]` (divergent creativity).

---

## Diagnostic note

Notice the quality difference between Q1 and Q2-Q3.

Q1 (methods question) produces generic prose. Q2-Q3 (claims and critiques questions) produce specific, well-attributed claims.

The asymmetry has a structural cause. In academic papers, argumentative claims are spread across intro, discussion, and conclusion sections, so chunks containing them are well-represented in retrieval. Methods information is spatially concentrated in a single 2-3 page block, so chunks with method specifics are a small minority and get under-sampled by fixed-length, non-section-aware chunking.

Next iteration: section-aware chunking (split by Abstract / Methods / Results / Discussion) plus a retrieval boost for methods-section chunks when the query contains "method," "approach," "technique," or "how do."

This finding is what makes the project a "I built and learned from it" artifact rather than a tutorial. The fix is a concrete, testable hypothesis that maps directly to a next experiment.
