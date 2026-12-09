# Run records of the submitted model (V1)

- `eval-v1/base-seed{0,1,2}/score.json` and `eval-v1/tuned-seed{0,1,2}/score.json`: the held-out eval
  (`finetune.eval_command`) on the base model and on the submitted adapter, three seeds each. `result` in
  `submission.yaml` is the mean of these. `eval-v1/summary.json` is the per-seed summary of the tuned runs.
- `train-v1/v1-rank16-train.log` and `train-v1/v1-rank16-det2-train.log`: Halo's SFT log of the training run that
  produced the published adapter, and of a second run with the same recipe and data. The two adapters are bitwise
  equal. Paths under `/mnt/halo/` are the training volume.
- `variants-choice.json`: the rule's choice among the recipe variants, read on dev pairs and the general check,
  never on the held-out eval.
