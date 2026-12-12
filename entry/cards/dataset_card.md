---
license: {{licence}}
language:
- en
task_categories:
- text-generation
tags:
- white-circle-halo-competition
- synthetic
pretty_name: {{dataset_repo}}
---

# {{dataset_repo}}

For the White Circle Halo Competition. Synthetic. Model-written text comes from the models in the generator
table; strength words come from rules applied to seeded events.

{{second_entry_line}}

## Generators

{{generator_table}}

## Calls per model

{{calls_table}}

## Counts

{{counts_table}}

## Filter keep rates

{{filter_note}}

{{keep_table}}

## Plain-check failures

{{plain_table}}

## Overlap with the eval

{{overlap_table}}

## Files

{{files_table}}

## Fields

`messages` (system, user, assistant), `item_id`, `seed`, `speaker`, `listener`, `noted`, `chosen_for`, `pair_id`,
`pair_side`, `pair_feeling`, `filter_feeling` (the feeling the filter was asked about), `filter_verdict` (always
`keep`: only kept lines are published), `filter_reason` (`within_band_of_note`, `calm_enough_for_empty_note` or
`within_band_and_ordered`), `teacher`, `filter`. The filter model's own replies are not published. `halo_train.jsonl` holds
`messages` only.

## Third-party models and datasets

{{third_party_table}}
