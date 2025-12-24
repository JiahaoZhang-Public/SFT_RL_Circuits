# Tasks Module

This package implements the rule-based textual scoring game described in the top-level README.

## Card game rules
Cards are `(COLOR, VALUE)` where:
- `COLOR ∈ {RED, BLUE, GREEN, YELLOW}`
- `VALUE ∈ [0, 9]` (inclusive)

Each sample presents a natural-language rule and a list of cards, and the model must output either:
- a single integer (numeric task), or
- a label in `{BIG, SMALL}` (classification task),

using the fixed output contract with `<analysis>...</analysis>` and `<final>...</final>`.

### In-distribution (ID) rules (`rules.IN_DISTRIBUTION_RULES`)
- `red_minus_blue`: add all RED values and subtract all BLUE values.
- `sum_greater_than_4`: add card values strictly greater than 4.
- `odd_minus_even`: add all odd values and subtract all even values.

### Out-of-distribution (OOD) evaluation categories
OOD splits are grouped by *shift type* (`rules.OOD_RULE_FAMILIES`, sampled by `dataset._build_ood_split`):
- `new_colors`: same algebra, but swapped colors (e.g. GREEN minus YELLOW).
- `compositional`: color + predicate rules (e.g. sum RED values greater than 4).
- `paraphrase`: ID rules with paraphrased rule text.
- `length_shift`: ID rules but with longer card lists (more distractors).
- `classification`: compute the sum of **all card values**, then output `BIG` if total > 10 else `SMALL`.

## Dataset construction pipeline
The end-to-end construction flow is:
1. **Generate** structured examples (`generators.generate_example`):
   - sample a `RuleSpec`
   - sample cards (ensuring required colors appear)
   - evaluate the rule to obtain the ground-truth answer + intermediates
2. **Format** into LM prompts/targets (`formatting.format_example` → `Sample`)
3. **Split** into ID train/val/test and OOD test categories (`dataset.build_task_datasets`)
   - enforces **no sample leakage** across splits by deduplicating `(rule_name, cards)` signatures
4. **Validate** labels/metadata (`validation.validate_bundle`) and save to disk (`data/io.save_dataset`)

## Example
```python
from sft_rl_circuits.tasks import dataset

bundle = dataset.build_task_datasets()
print(bundle.train.formatted[0].prompt)
print(bundle.train.formatted[0].target)
```
