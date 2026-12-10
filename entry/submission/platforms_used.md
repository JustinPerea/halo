## Platforms used

Figures from the entry's spend ledger, as of 2026-12-09. Compute: the platform's own bill.

### Modal (best-use track `modal`)

Every GPU job ran on Modal. Halo's SFT training of the LoRA adapter used one H100. On the held-out eval, Modal generated both models' lines, three seeds each, and ran the Gemma judge. The general check (IFEval, GSM8K, MMLU-Pro and BFCL) served both models with vLLM there, and the checkpoint curve wrote and judged lines for every saved checkpoint. One embedding pass over the lines, the smoke run and the serving spike before training ran there too, and so did the rehearsal that runs the manifest's two commands from a clean clone in Halo's public images.

- Use: 18 apps with 24 recorded runs; 2.37 GPU-hours, $10.27 (the platform's bill where it has reported one, else the estimate from listed prices).
- GPUs requested: H100; GPUs the runs reported: H100 80GB HBM3.
- Code: `entry/train/modal_app.py`

### Hugging Face

Hosts the adapter and the showcase Space, a static page. It has no best-use track, and the ledger records no contest credit spent there.

### A laptop

The projection of the embeddings (a UMAP fit and transform) and every build ran on the author's laptop, at no cost.
