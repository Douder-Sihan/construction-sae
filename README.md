# Goushi SAE Feature Discovery

This project extracts Gemma Scope SAE feature activations for the construction
dataset and ranks features that distinguish each construction's positive
examples from its controls.

## Environment

The server environment created for this project is:

```bash
source /data/softwares/miniconda3/etc/profile.d/conda.sh
conda activate goushi-sae
cd /home/s202510009/workspace/sihan/goushi
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

Installed packages are listed in `requirements.txt`.

## Important Resource Check

Run:

```bash
python scripts/inspect_resources.py
```

At the time this code was written, the local model at
`/home/s202510009/workspace/sihan/gemma-2b` has `hidden_size=2048` and 18
layers, while the downloaded Gemma Scope SAE files have `d_in=2304` and include
`layer_20`. That means these SAE params likely belong to a different Gemma
checkpoint, most likely Gemma 2 2B. Extraction will stop with a clear error
until the model and SAE dimensions match.

## Run

After placing a matching model in `--model-dir`, run the whole pipeline:

```bash
bash scripts/run_pipeline.sh --model-dir /path/to/matching/gemma --batch-size 8
```

Or run the stages separately:

```bash
python scripts/extract_sae_activations.py \
  --model-dir /path/to/matching/gemma \
  --sae-root /home/s202510009/workspace/sihan/gemma-scope-2b-pt-res \
  --dataset /home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl \
  --output-dir /home/s202510009/workspace/sihan/goushi/outputs/sae_activations \
  --pool max \
  --batch-size 8

python scripts/discover_features.py \
  --activation-dir /home/s202510009/workspace/sihan/goushi/outputs/sae_activations \
  --output-dir /home/s202510009/workspace/sihan/goushi/outputs/feature_discovery
```

## Outputs

`extract_sae_activations.py` writes:

- `outputs/sae_activations/metadata.csv`
- `outputs/sae_activations/run_config.json`
- `outputs/sae_activations/layer_*/feature_matrix.npz`
- `outputs/sae_activations/layer_*/summary.json`

`discover_features.py` writes:

- `outputs/feature_discovery/layer_*_feature_discovery.csv`
- `outputs/feature_discovery/layer_*_top_examples.jsonl`

The feature discovery table ranks SAE features by positive-vs-control
selectivity within each construction, using mean difference, Cohen's d,
activation-rate difference, Welch t-test p-value, and ROC AUC.

## License

This repository uses separate licenses for source code
and research data:

- **Source code:** Licensed under the MIT License.
  See [LICENSE](LICENSE).
- **Dataset and supplementary feature data:** Licensed
  under the Creative Commons Attribution 4.0 International
  (CC BY 4.0) license.
  See [dataset/LICENSE.md](dataset/LICENSE.md).

Third-party models, SAE weights, and software dependencies
remain subject to their respective licenses.
