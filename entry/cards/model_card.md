---
license: {{licence}}
base_model: {{base_model}}
library_name: peft
datasets:
- {{dataset_repo}}
language:
- en
tags:
- white-circle-halo-competition
- lora
- sft
---

# {{model_repo}}

For the White Circle Halo Competition. Trained with [Halo](https://github.com/whitecircle/halo).

## Model

| Field | Value |
| --- | --- |
| Adapter | LoRA |
| Base model | {{base_model}} |
| Base model revision | {{base_revision}} |
| Base model licence | {{base_licence}} |
| Training data | {{dataset_repo}} |
| Training data file sha256 | {{train_file_sha256}} |
| Training rows | {{rows}} |
| Training config | `entry/train/sft_feeling_lines_lora_ministral3.yaml`, sha256 {{config_sha256}} |

## Training settings

{{training_settings}}

## Strength-order eval

Score: a pair's high-reactivity line read stronger than its low-reactivity line counts 1, a tie 0.5, a reversal 0.
Judge: {{judge_model}} at revision {{judge_revision}}. Protocol: `entry/eval/eval_settings.json`.

{{eval_table}}

## General check

{{general_table}}

## Reproducibility

{{repro_text}}

## Dev-line checks

Dev lines: lines written for dev items drawn from the training bank, three samples each, checked by
`entry/eval/line_checks.py`. Report only.

{{dev_lines_table}}

## Third-party models and datasets

{{third_party_table}}
