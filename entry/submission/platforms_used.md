## Platforms used

Figures from the entry's spend ledger, as of 2026-12-08. Token platforms: estimates from their listed prices and the token counts in their replies. Compute: the platform's own bill.

### Modal (best-use track `modal`)

Every GPU job ran on Modal: Halo's SFT training of the LoRA adapter (one H100 per run), generating both models' lines on the dev pairs, the Gemma judge, and the general check (IFEval, GSM8K, MMLU-Pro and BFCL, served with vLLM). One run on a B200 tried the recipe on Halo's Blackwell image.

- Use: 39 apps with 35 recorded runs; 2.91 GPU-hours, $13.35 (the platform's bill where it has reported one, else the estimate from listed prices).
- GPUs requested: B200, H100; GPUs the runs reported: B200, H100 80GB, H100 80GB HBM3, H200.
- Of that, 9 apps ($2.52, 0.54 GPU-hours) ran code that is not in this fork: 8 ran `pilot/modal_amendment1.py` (checks of the judge against the team lead's labels, kept with the pilot); 1 has no recorded code.
- Code: `entry/train/modal_app.py`, `entry/train/modal_blackwell.py`

### Baseten (Model APIs) (best-use track `baseten`)

Baseten's Model APIs wrote all of the training and held-out text. reflection/Beam-1.0 drafted the scene banks, and zai-org/GLM-5.3 wrote the candidate lines. Before that, a trial of five models on Baseten fed the team lead's blind pick of the teacher.

- Use: 3,773 calls; 4,654,545 input and 2,956,714 output tokens (1,325,183 of them reasoning), and 17 not split into input and output; about $11.10 at listed prices.
- Code: `entry/datagen/`, `entry/providers/client.py`

### Nebius Token Factory (best-use track `nebius`)

deepseek-ai/DeepSeek-V4.1-Flash-1017 on Token Factory was the data filter. It read the strength of every candidate line, and that reading decided whether the line was kept. It did no judging of base against tuned lines; the eval's judge is Gemma on Modal.

- Use: 44,784 calls; 10,868,836 input and 5,967,938 output tokens (5,796,635 of them reasoning); about $10.50 at listed prices.
- Code: `entry/datagen/filter.py`, `entry/providers/client.py`

### White Circle (best-use track `white-circle`)

An audit, not a reward. One policy with four rules checked each line alone: names the feeling outright, states a number or meter name, steps out of character, narrates. It read the lines that the base model and two fine-tuned candidates wrote on the dev pairs (1,800 lines a pass), and control lines written to break each rule. Nothing in training read its results, and it was not used as an RL reward: the entry runs no RL. Its verdicts were not fully repeatable over two passes on the same lines.

- Use: 9,080 policy checks; about $22.70 at listed prices.
- Code: `entry/wc_audit/`

### Hugging Face

Hosts the adapter, the training dataset and the writeup Space. It has no best-use track.
