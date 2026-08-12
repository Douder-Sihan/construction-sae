from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class SAEInfo:
    path: Path
    layer: int
    d_in: int
    d_sae: int
    has_threshold: bool


def infer_layer_from_path(path: Path) -> int:
    for part in path.parts:
        if part.startswith("layer_"):
            return int(part.split("_", 1)[1])
    raise ValueError(f"Could not infer layer number from {path}")


def find_sae_param_files(root: str | Path) -> list[Path]:
    root = Path(root)
    files = sorted(root.glob("layer_*/width_*/*/params.npz"))
    if not files:
        files = sorted(root.rglob("params.npz"))
    if not files:
        raise FileNotFoundError(f"No params.npz files found under {root}")
    return files


def inspect_sae(path: str | Path) -> SAEInfo:
    path = Path(path)
    with np.load(path) as params:
        if "W_enc" not in params:
            raise KeyError(f"{path} does not contain W_enc")
        w_enc_shape = params["W_enc"].shape
        has_threshold = "threshold" in params
    if len(w_enc_shape) != 2:
        raise ValueError(f"Expected W_enc to be 2D in {path}, got {w_enc_shape}")
    return SAEInfo(
        path=path,
        layer=infer_layer_from_path(path),
        d_in=int(w_enc_shape[0]),
        d_sae=int(w_enc_shape[1]),
        has_threshold=has_threshold,
    )


class JumpReLUSAE:
    """Minimal Gemma Scope-style SAE encoder.

    Gemma Scope residual SAEs store W_enc, W_dec, b_dec, b_enc, and often
    threshold. For feature discovery we only need the encoder activations.
    """

    def __init__(self, params_path: str | Path, device: torch.device, dtype: torch.dtype):
        self.params_path = Path(params_path)
        arrays = np.load(self.params_path)
        required = ["W_enc", "b_enc", "b_dec"]
        missing = [key for key in required if key not in arrays]
        if missing:
            raise KeyError(f"{self.params_path} is missing SAE keys: {missing}")

        self.W_enc = torch.from_numpy(arrays["W_enc"]).to(device=device, dtype=dtype)
        self.b_enc = torch.from_numpy(arrays["b_enc"]).to(device=device, dtype=dtype)
        self.b_dec = torch.from_numpy(arrays["b_dec"]).to(device=device, dtype=dtype)
        self.threshold = None
        if "threshold" in arrays:
            self.threshold = torch.from_numpy(arrays["threshold"]).to(device=device, dtype=dtype)

        self.d_in = int(self.W_enc.shape[0])
        self.d_sae = int(self.W_enc.shape[1])

    @torch.no_grad()
    def encode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-1] != self.d_in:
            raise ValueError(
                f"SAE input dim mismatch for {self.params_path}: "
                f"hidden states have {hidden_states.shape[-1]}, SAE expects {self.d_in}."
            )
        pre = (hidden_states - self.b_dec) @ self.W_enc + self.b_enc
        if self.threshold is not None:
            return torch.where(pre > self.threshold, pre, torch.zeros_like(pre))
        return torch.relu(pre)
