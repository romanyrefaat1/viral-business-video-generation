# Step 3 — Retrieval upgrade

This patch replaces the current keyword-only, soft-constraint retriever with a deterministic retrieval stage that is easier to inspect and benchmark.

## Files

- `src/knowledge/retrieval.py` — replacement for the current module.
- `src/knowledge/routing_matrix.json` — Step 2 routing matrix extended with explicit phrase triggers in English and Egyptian Arabic.
- `evals/test_retrieval.py` — focused unit tests for routing, ranking, language normalization, hard constraints, and recipe diversity.
- `evals/retrieval_cases.json` — reusable smoke-test prompts covering all six route families, Arabic prompts, one-shot constraints, and a vague prompt.
- `evals/run_retrieval_eval.py` — runs the cases against the real local Layer 3 index and saved business profile.

## What changed

1. **Intent-first ranking.** Primary recipe routes now carry more weight than incidental product-word overlap. Supporting recipes remain eligible but rank lower.
2. **No generic collection confusion.** A launch teaser is not automatically treated as a collection montage just because the prompt mentions a collection.
3. **English + Egyptian Arabic phrase matching.** Intent triggers and token normalization handle common Arabic spelling variants, including alef forms.
4. **Hard shot constraints.** A request for one shot excludes formats whose shot count is greater than one or unknown. The index must therefore mark compatible source formats with `shot_count: 1`. If it has no verified compatible candidate, retrieval raises `RetrievalConstraintError` instead of quietly passing a mismatch to the selector.
5. **Product fit is secondary, not the whole idea.** Product and category overlap can help rank a candidate, but should not cause a format to win over a clear creative objective.
6. **Recipe diversity.** The top-k list prefers one record per recipe before filling remaining slots with duplicates.
7. **Explainable ranking.** Every candidate includes a score and a human-readable breakdown of the signals that affected it.

## Apply the patch

From the backend repository root, replace `src/knowledge/retrieval.py`, add `src/knowledge/routing_matrix.json`, and add the three `evals/` files from this package. Keep `routing_matrix.json` next to `retrieval.py`; it is a runtime dependency.

The patch does not change the generation pipeline, format-selector prompt, creative director, or validator.

## Run tests

```bash
python -m pytest evals/test_retrieval.py -q
```

## Run against your current local knowledge base

```bash
python -m evals.run_retrieval_eval --brand go-native
```

The command writes `results.json` and `report.md` under `evals/runs/retrieval_<timestamp>/`.

## Important interpretation note

The expected recipe groups in `retrieval_cases.json` are routing smoke-test labels based on the current creative taxonomy. They verify that the implementation routes known prompt types to the intended recipe families. They are **not** independent human judgements, a claim that a recipe is the single best creative answer, or a prediction of views/virality. Review the retrieved candidates and their `reason_for_retrieval` fields against your actual Layer 3 index before tuning weights.

Because the current `data/knowledge/` directory is excluded from the public repository, I could not run this benchmark against your updated local Layer 3 file here. The unit tests use synthetic format records and validate the retrieval logic independently of your local data.
