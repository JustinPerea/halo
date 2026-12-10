# Spend ledger: Halo second entry (ft-mistral)

Cap: $50 of contest credits in total (Justin, Dec 8). Contest credits only. Anything over the cap, or any money that is not contest credit, goes to the Halo Coordinator first.

| Date (ET) | Platform | Credit | What ran | Units | USD | Running total |
|---|---|---|---|---|---|---|
| 2026-12-08 | none | none | Setup and planning; no paid call | 0 | 0.00 | 0.00 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:check_train_image: image checks (imports, Halo version), no GPU (ok) | 31 s, CPU | 0.00 | 0.00 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:check_eval_image: image checks (imports, Halo version), no GPU (ok) | 26 s, CPU | 0.00 | 0.00 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:smoke_remote: smoke run smoke-1: 5 training steps (ok) | 155 s, H100 | 0.19 | 0.19 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:dev_lines_remote: dev lines serve-hf-1: base and tuned on route hf (runs/smoke-1/smoke/checkpoints/checkpoint-5), base (ok) | 157 s, H100 | 0.19 | 0.37 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:dev_lines_remote: dev lines serve-hf-1: base and tuned on route hf (runs/smoke-1/smoke/checkpoints/checkpoint-5), tuned (ok) | 191 s, H100 | 0.23 | 0.60 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:dev_judge_remote: dev judging serve-hf-1, base (ok) | 154 s, H100 | 0.18 | 0.78 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:dev_lines_remote: dev lines base-dev-1: base on route hf, base (ok) | 169 s, H100 | 0.20 | 0.98 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:dev_judge_remote: dev judging base-dev-1, base (ok) | 126 s, H100 | 0.15 | 1.14 |
| 2026-12-08 | Modal | contest credit | Billing adjustment: Modal billing reconcile 2026-12-08..2026-12-09: feeling-lines-ministral billed 1.2191 vs guard 1.1351 | n/a | 0.08 | 1.22 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:train_remote: training run train-1: LoRA SFT (sft_feeling_lines_lora_ministral3.yaml) (ok) | 240 s, H100 | 0.29 | 1.51 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:eval_seed_remote: eval eval-1 on route hf, base, seed 0 (ok) | 501 s, H100 | 0.60 | 2.10 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:eval_seed_remote: eval eval-1 on route hf, tuned, seed 0 (ok) | 574 s, H100 | 0.68 | 2.79 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:eval_seed_remote: eval eval-1 on route hf, tuned, seed 2 (ok) | 584 s, H100 | 0.70 | 3.48 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:eval_seed_remote: eval eval-1 on route hf, tuned, seed 1 (ok) | 596 s, H100 | 0.71 | 4.19 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:eval_seed_remote: eval eval-1 on route hf, base, seed 2 (ok) | 601 s, H100 | 0.72 | 4.91 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:eval_seed_remote: eval eval-1 on route hf, base, seed 1 (ok) | 627 s, H100 | 0.75 | 5.66 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:curve_lines_remote: curve lines curve-1: base,ck8,ck116 on route hf (ok) | 254 s, H100 | 0.30 | 5.96 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:curve_judge_remote: curve judge curve-1: base,ck8,ck116 (ok) | 232 s, H100 | 0.28 | 6.24 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:curve_lines_remote: curve lines curve-1: ck16,ck24,ck32,ck40,ck48,ck56,ck64,ck72,ck80,ck88,ck96,ck104,ck112 on route hf (ok) | 461 s, H100 | 0.55 | 6.79 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:curve_judge_remote: curve judge curve-1: ck16,ck24,ck32,ck40,ck48,ck56,ck64,ck72,ck80,ck88,ck96,ck104,ck112 (ok) | 1114 s, H100 | 1.33 | 8.11 |
| 2026-12-08 | Modal | contest credit | feeling-lines-ministral:embed_remote: embed embed-1: one pass over texts.jsonl (ok) | 32 s, H100 | 0.04 | 8.15 |
| 2026-12-09 | Modal | contest credit | feeling-lines-ministral:rehearsal_train_remote: clean-clone rehearsal, train phase (exit 1) | 32 s, H100 | 0.04 | 8.19 |
| 2026-12-09 | Modal | contest credit | feeling-lines-ministral:rehearsal_train_remote: clean-clone rehearsal, train phase (ok) | 329 s, H100 | 0.39 | 8.58 |
| 2026-12-09 | Modal | contest credit | feeling-lines-ministral:rehearsal_eval_remote: clean-clone rehearsal, eval phase, tuned role (ok) | 759 s, H100 | 0.90 | 9.49 |
| 2026-12-09 | Modal | contest credit | feeling-lines-ministral:rehearsal_eval_remote: clean-clone rehearsal, eval phase, base role (ok) | 659 s, H100 | 0.79 | 10.27 |
