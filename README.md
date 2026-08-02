# LRTox

LRTox is a label-relation-aware model for interpretable multi-label protein
toxicity prediction. It predicts 11 UniProt toxicity annotations from amino
acid sequences using a pretrained protein language model and a Label-Query
Decoder.

## Method

- ESM2-650M sequence encoder with RS-LoRA adaptation
- Learnable toxicity-label queries
- Label self-attention and label-to-sequence cross-attention
- Representation-Space Mixup with a linear warmup schedule
- BCE and soft Jaccard composite objective

The main paper configuration is documented in
[`configs/lrtox_final.env`](configs/lrtox_final.env).

## Repository Layout

```text
configs/              Reproducible experiment configurations
data/dataset/lrtox/   Train, validation, test, and source data
docs/                 Reproducibility and release notes
scripts/              Training, inference, evaluation, and analysis entry points
src/                  Model, training, evaluation, and visualization code
tests/                Lightweight regression tests
```

Local manuscripts, drawing sources, checkpoints, pretrained weights, and
generated results are intentionally excluded from version control.

## Installation

```bash
pip install -r requirements.txt
```

Prepare the ESM2 checkpoint expected by the training scripts under
`data/models/pre-trained/ESM2/esm2_t33_650M_UR50D`, or adjust the model path in
the relevant command.

## Quick Start

Run the complete fixed-threshold pipeline:

```bash
bash scripts/run_pipeline.sh
```

Run individual stages:

```bash
bash scripts/train.sh
MODE=csv bash scripts/infer.sh
bash scripts/evaluate.sh
```

The primary paper evaluation uses a fixed threshold of `0.5`.
Validation-based threshold search is retained only as a diagnostic:

```bash
MODE=val_csv bash scripts/infer.sh
bash scripts/search_thresholds.sh
```

Run the CNN baseline:

```bash
bash scripts/run_cnn_baseline.sh
```

Run label-relation analysis after a trained checkpoint is available:

```bash
bash scripts/analyze_label_relations.sh
```

## Data Splits

| Split | File | Proteins |
|---|---|---:|
| Train | `data/dataset/lrtox/train.csv` | 3,946 |
| Validation | `data/dataset/lrtox/validation.csv` | 988 |
| Test | `data/dataset/lrtox/test.csv` | 508 |

The test set is reserved for final evaluation. Model fitting uses the training
set, and checkpoint selection uses validation Subset Accuracy.

## Generated Files

The following paths are local-only and ignored by Git:

```text
data/models/
data/weights/
logs/
result/
artifacts/
outputs/
```

See [`docs/reproducibility.md`](docs/reproducibility.md) for the reporting
protocol and reproducibility boundary.
