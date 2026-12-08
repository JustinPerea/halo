"""Helpers for finding a LoRA adapter's base model and loading the tokenizer that goes with it."""
import json
from pathlib import Path


def adapter_base(spec):
    """The base model id when `spec` is a LoRA adapter (it has adapter_config.json), else None."""
    path = Path(spec) / "adapter_config.json"
    if path.is_file():
        return json.loads(path.read_text())["base_model_name_or_path"]
    if Path(spec).exists():
        return None
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
    except ImportError:
        return None
    try:
        cfg = hf_hub_download(repo_id=spec, filename="adapter_config.json")
    except EntryNotFoundError:
        return None
    return json.loads(Path(cfg).read_text())["base_model_name_or_path"]


def load_tokenizer(adapter, model_id, revision=None):
    from transformers import AutoTokenizer

    if adapter:
        try:
            return AutoTokenizer.from_pretrained(adapter)
        except (OSError, ValueError):
            pass  # an adapter repo may ship no tokenizer; the base model's is the same one
    return AutoTokenizer.from_pretrained(model_id, revision=revision)
