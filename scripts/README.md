# LRTox Scripts

All commands are designed to be launched from the repository root. Each script
also resolves the repository root internally, so it can be called from another
working directory.

## Main Workflow

```bash
bash scripts/train.sh
MODE=csv bash scripts/infer.sh
bash scripts/evaluate.sh
```

The equivalent end-to-end command is:

```bash
bash scripts/run_pipeline.sh
```

## Baseline And Analysis

```bash
bash scripts/run_cnn_baseline.sh
bash scripts/analyze_label_relations.sh
bash scripts/plot_label_relations.sh
```

## Figures

```bash
bash scripts/plot_training.sh
bash scripts/plot_ablation.sh
bash scripts/plot_external_comparison.sh
```

## Diagnostic Workflows

Validation-set threshold search is not part of the paper's primary evaluation
protocol. It remains available for diagnostic analysis:

```bash
MODE=val_csv bash scripts/infer.sh
bash scripts/search_thresholds.sh
```

`scripts/run_esmc_comparison.sh` reproduces the later ESM-C encoder comparison;
it is not the final paper model.
