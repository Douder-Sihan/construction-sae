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

python scripts/inspect_resources.py "$@"
python scripts/extract_sae_activations.py "$@"
python scripts/discover_features.py
