#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from goushi_sae.sae import find_sae_param_files, inspect_sae


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect local Gemma and SAE resources.")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2b")
    parser.add_argument("--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res")
    args, _ = parser.parse_known_args()

    config_path = Path(args.model_dir) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    print("Model")
    print(f"  path: {args.model_dir}")
    print(f"  model_type: {config.get('model_type')}")
    print(f"  hidden_size: {config.get('hidden_size')}")
    print(f"  num_hidden_layers: {config.get('num_hidden_layers')}")

    print("\nSAEs")
    for path in find_sae_param_files(args.sae_root):
        info = inspect_sae(path)
        status = []
        if config.get("hidden_size") != info.d_in:
            status.append("hidden-size mismatch")
        if config.get("num_hidden_layers") is not None and info.layer >= int(config["num_hidden_layers"]):
            status.append("layer out of range")
        suffix = f"  WARNING: {', '.join(status)}" if status else ""
        print(f"  layer_{info.layer}: d_in={info.d_in}, d_sae={info.d_sae}, path={path}{suffix}")


if __name__ == "__main__":
    main()
