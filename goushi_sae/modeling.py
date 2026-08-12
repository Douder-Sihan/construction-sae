from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_local_gemma(
    model_dir: str | Path,
    device: str = "cuda",
    torch_dtype: str = "bfloat16",
):
    dtype = getattr(torch, torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "local_files_only": True,
        "device_map": {"": device} if device != "cpu" else None,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, **model_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, **model_kwargs)
    model.eval()
    return tokenizer, model


def validate_model_for_sae(model, layer: int, sae_d_in: int) -> None:
    hidden_size = int(model.config.hidden_size)
    num_layers = int(model.config.num_hidden_layers)
    if layer >= num_layers:
        raise ValueError(
            f"SAE layer_{layer} cannot be used with this model: "
            f"model has only {num_layers} layers."
        )
    if hidden_size != sae_d_in:
        raise ValueError(
            f"Model/SAE hidden-size mismatch: model hidden_size={hidden_size}, "
            f"SAE expects d_in={sae_d_in}. This usually means the SAE was trained "
            f"for a different Gemma checkpoint."
        )
