"""Sentence embeddings of the painting's lines, from one public embedder pinned by revision.

  python viz/embed_texts.py --texts texts.jsonl --out DIR

Writes DIR/vectors.f32 (little-endian float32, n x 768, unit length, in the order of the texts file) and
DIR/vectors.json (n, dim, model, revision, texts_sha256, pooling). The pooling and normalisation the repo declares
are read at the pinned revision and checked before any weight loads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

MODEL_ID = "BAAI/bge-base-en-v1.5"
REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
MAX_TOKENS = 512


def require_cls_normalized(modules: list, pooling: dict) -> str:
    """"cls" when the repo's sentence-transformers config pools the CLS token and ends in a Normalize module."""
    kinds = [m.get("type", "").rsplit(".", 1)[-1] for m in modules]
    if "Normalize" not in kinds:
        raise ValueError(f"{MODEL_ID}: no Normalize module in modules.json ({kinds})")
    if not pooling.get("pooling_mode_cls_token") or any(
            pooling.get(k) for k in ("pooling_mode_mean_tokens", "pooling_mode_max_tokens",
                                     "pooling_mode_lasttoken", "pooling_mode_mean_sqrt_len_tokens")):
        raise ValueError(f"{MODEL_ID}: pooling is not CLS only ({pooling})")
    return "cls"


def length_order(texts: list) -> list:
    """Indices of texts, shortest first (stable), so a batch holds similar lengths."""
    return sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))


def _repo_config(name: str) -> dict:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 - absent from the host test venv
    with open(hf_hub_download(MODEL_ID, name, revision=REVISION), encoding="utf-8") as f:
        return json.load(f)


def embed(texts: list, model_id: str = MODEL_ID, revision: str = REVISION, batch: int = 256):
    """An n x 768 float32 numpy array of unit vectors in the order of `texts`."""
    import numpy as np  # noqa: PLC0415 - optional heavy dependencies, present in the image only
    import torch  # noqa: PLC0415
    from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

    require_cls_normalized(_repo_config("modules.json"), _repo_config("1_Pooling/config.json"))
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision, torch_dtype=torch.float32).cuda().eval()
    out = np.zeros((len(texts), model.config.hidden_size), dtype="<f4")
    order = length_order(texts)
    with torch.no_grad():
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_TOKENS,
                      return_tensors="pt").to("cuda")
            cls = model(**enc).last_hidden_state[:, 0]
            cls = torch.nn.functional.normalize(cls, p=2, dim=1)
            out[idx] = cls.float().cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("embedding has a non-finite value")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    with open(args.texts, "rb") as f:
        raw = f.read()
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    if [r["i"] for r in rows] != list(range(len(rows))):
        raise ValueError("texts.jsonl rows are not 0..n-1 in order")
    vectors = embed([r["text"] for r in rows])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "vectors.f32"), "wb") as f:
        f.write(vectors.astype("<f4").tobytes())
    meta = {"n": len(rows), "dim": int(vectors.shape[1]), "model": MODEL_ID, "revision": REVISION,
            "texts_sha256": hashlib.sha256(raw).hexdigest(), "pooling": "cls"}
    with open(os.path.join(args.out, "vectors.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
