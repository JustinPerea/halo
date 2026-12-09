## Platforms used

Figures from the entry's spend ledger, as of 2026-12-09. Compute: the platform's own bill.

### Modal (best-use track `modal`)

Every GPU job ran on Modal: Halo's SFT training of the LoRA adapter (one H100), generating both models' lines on the held-out eval (three seeds each) and the Gemma judge, the general check (IFEval, GSM8K, MMLU-Pro and BFCL, served with vLLM), the checkpoint curve (lines and judge for every saved checkpoint), and one embedding pass over the lines. The smoke run and the serving spike before training ran there too.

- Use: 14 apps with 20 recorded runs; 1.88 GPU-hours, $8.15 (the platform's bill where it has reported one, else the estimate from listed prices).
- GPUs requested: H100; GPUs the runs reported: H100 80GB HBM3.
- Code: `entry/train/modal_app.py`

### Hugging Face

Hosts the adapter and the showcase Space, a static page. It has no best-use track, and the ledger records no contest credit spent there.

### A laptop

The projection of the embeddings (a UMAP fit and transform) and every build ran on the author's laptop, at no cost.
