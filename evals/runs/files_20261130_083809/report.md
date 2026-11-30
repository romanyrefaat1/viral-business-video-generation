# Eval report: 2026-11-30T08:38:09+00:00

- items: 8 (crashed: 6)
- mean score: **0.2** (deterministic 0.681, judge 0.916)
- pipeline's own validator pass rate: None
- distinct primary recipes: 2, title unique rate: 1.0
- mean seconds per item: None

## Check pass rates
- caption_length: 1.0
- caption_not_repeated: 0.5
- cited_posts_declared: 0.5
- dialogue_in_scenes: 0.5
- product_claims_grounded: 0.5
- product_on_screen: 1.0
- reasoning_not_rule_ids: 0.5
- scene_pacing: 1.0
- single_format_reference: 0.5
- text_list_consistent: 0.5
- timeline_fits_duration: 1.0

## Judge yes rates
- captions_dont_narrate: 1.0
- consistent: 1.0
- product_in_joke: 1.0
- punchline: 1.0
- relatable: 1.0
- setup_fast: 0.5

## Per item
| id | score | det | judge | recipe | failed checks | title |
|---|---|---|---|---|---|---|
| go-native_20261129_170402_blueprint | 0.0 | 0.0 | None | - | CRASH: ValidationError: 18 validation errors for VideoBlueprint
con |  |
| go-native_20261129_171642_blueprint | 0.0 | 0.0 | None | - | CRASH: ValidationError: 18 validation errors for VideoBlueprint
con |  |
| go-native_20261129_171643_blueprint | 0.0 | 0.0 | None | - | CRASH: ValidationError: 18 validation errors for VideoBlueprint
con |  |
| go-native_20261129_183336_blueprint | 0.0 | 0.0 | None | - | CRASH: ValidationError: 18 validation errors for VideoBlueprint
con |  |
| go-native_20261129_211729_blueprint | 0.0 | 0.0 | None | - | CRASH: ValidationError: 17 validation errors for VideoBlueprint
con |  |
| go-native_20261129_222222_blueprint | 0.0 | 0.0 | None | - | CRASH: ValidationError: 17 validation errors for VideoBlueprint
con |  |
| go-native_20261130_011529_blueprint | 0.909 | 0.818 | 1.0 | FR03 | product_claims_grounded, single_format_reference | When My Sister Sees My New Suit Collecti |
| go-native_20261130_100138_blueprint | 0.689 | 0.545 | 0.833 | FR02 | caption_not_repeated, text_list_consistent, dialogue_in_scenes, reasoning_not_rule_ids, cited_posts_declared | POV: Your Partner Wears Your Oversized J |