# LRTox Reproducibility Notes

## Primary Protocol

- Train: `data/dataset/lrtox/train.csv`
- Validation: `data/dataset/lrtox/validation.csv`
- Test: `data/dataset/lrtox/test.csv`
- Primary decision threshold: `0.5`
- Checkpoint selection: validation Subset Accuracy
- Final reporting: mean and standard deviation across three seeds

Validation loss is recorded for diagnostics but is not the checkpoint-selection
criterion. Validation-searched label thresholds are also diagnostic and are not
used in the primary paper results.

## Final Model

The paper-facing configuration is stored in:

```text
configs/lrtox_final.env
```

The current final model uses ESM2-650M, QKV-only RS-LoRA, a three-layer
Label-Query Decoder, Representation-Space Mixup, and a composite objective of
`0.8 * BCE + 0.2 * soft Jaccard`.

## Commands

```bash
bash scripts/run_pipeline.sh
```

or:

```bash
bash scripts/train.sh
MODE=csv bash scripts/infer.sh
bash scripts/evaluate.sh
```

## Files Excluded From Git

Checkpoints, pretrained weights, generated outputs, logs, manuscript drafts,
drawing sources, patents, local IDE configuration, and internal handoff notes
are excluded. They are either machine-specific, private, generated, or too large
for a source repository.

The public repository should contain only source code, reproducible
configurations, the processed benchmark data permitted for redistribution, and
documentation needed to run the method.

## Naming

The public model and repository name is **LRTox**. Historical experiment names
are not part of the current source tree. Git history may still retain earlier
filenames, which does not affect the current release.
