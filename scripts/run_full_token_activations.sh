#!/usr/bin/env bash
set -euo pipefail

source /data/softwares/miniconda3/etc/profile.d/conda.sh
conda activate goushi-sae

if [[ "$(hostname)" != "compute2" ]]; then
  echo "ERROR: this pipeline must run on compute2. Current host: $(hostname)" >&2
  echo "Run: salloc -N 1 -G 1, then ssh compute2, then rerun this script." >&2
  exit 1
fi

nvidia-smi >/dev/null

cd /home/s202510009/workspace/sihan/goushi
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

python scripts/extract_full_token_activations.py \
  --features-xlsx /home/s202510009/workspace/sihan/goushi/dataset/features.xlsx \
  --dataset /home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl \
  --model-dir /home/s202510009/workspace/sihan/gemma-2-2b \
  --sae-root /home/s202510009/workspace/sihan/gemma-scope-2b-pt-res \
  --output-dir /home/s202510009/workspace/sihan/goushi/outputs/full_token_activations \
  --scope within \
  --batch-size 4