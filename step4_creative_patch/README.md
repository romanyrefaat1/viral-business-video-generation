# Step 4 — Recipe-first creative generation

This patch adds a dedicated strategy pass before the existing detailed VideoBlueprint generation call.

## What changes

- The highest-ranked retrieved format is treated as the single primary creative engine.
- The strategist copies every canonical recipe invariant and maps it to a specific beat.
- It separates replaceable elements from changes that invalidate the recipe.
- A second selected format is optional and must have a clearly subordinate role.
- It explicitly plans the audience moment, product connection, localization/register, beat map, originality changes, scene count, and duration.
- Deterministic checks reject a plan that changes the primary recipe, omits or invents invariants, violates a user or recipe-level single-shot requirement, uses an unselected supporting format, or exceeds a stated duration limit.
- The generated storyboard is checked against the accepted plan: scene count, structure mode, duration, format/recipe citations, and source-post citations must agree.
- The accepted strategy plan is attached to each newly generated `VideoBlueprint` as `creative_strategy` and persisted in evaluation results for debugging and later evaluation.
- The pipeline creates the strategy once per concept and reuses the same plan across validator-driven revisions. A revision can improve execution without silently changing the chosen creative direction.
- Old saved blueprints remain parseable because `creative_strategy` is optional at the schema level.

The patch does not modify retrieval, the validator, or the video schema beyond the optional strategy metadata field. It does not claim to prove that a joke is funny; it makes recipe adherence and strategic decisions explicit and testable. Step 5 should then make the validator check the strategy and the actual scenes against the canonical recipe contract.

## Apply

Extract the ZIP into the backend repository root, then run:

```bash
python step4_creative_patch/apply_step4.py
cp step4_creative_patch/evals/test_creative_planning.py evals/
```

The installer checks each insertion point and refuses to overwrite an existing planning module with different contents. Commit or stash your current work first. If your source files have changed, it stops rather than forcing edits.

## Test

```bash
python -m pytest evals/test_creative_planning.py -q
```

Then smoke-test the existing pipeline on three contrasting briefs before running the full 20-prompt suite:

```bash
python -m evals.run_eval run --brand go-native --only wardrobe-1,single-1,drop-1
```

The new planning pass uses one extra Ollama call per concept, not per revision. It uses the same model as the detailed generation stage and a low temperature for planning. This is a deliberate quality/latency trade-off. The 19 focused unit tests run without calling Ollama; the smoke test is the first check of actual local-model behavior.

## Important limitation

The unit tests use representative recipe/context objects. The real creative quality still needs to be evaluated by running the generation benchmark on your current local knowledge base and then human-scoring the output with TC01–TC06. A structurally valid plan is not evidence that the final joke is effective.
