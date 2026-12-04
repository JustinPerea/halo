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

## Generators

{{generator_table}}

## Calls per model

{{calls_table}}

## Counts

{{counts_table}}

## Filter keep rates

{{keep_table}}

## Plain-check failures

{{plain_table}}

## Overlap with the eval

{{overlap_table}}

## Files

{{files_table}}

## Fields

`messages` (system, user, assistant), `item_id`, `seed`, `speaker`, `listener`, `noted`, `chosen_for`, `pair_id`,
`pair_side`, `pair_feeling`, `filter_feeling`, `filter_word`, `teacher`, `filter`. `halo_train.jsonl` holds
`messages` only.

## Third-party models and datasets

{{third_party_table}}
