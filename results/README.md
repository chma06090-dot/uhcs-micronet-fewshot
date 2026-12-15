# results

Files of the reported study, written by section 10 of the notebook with `PUBLISH = True`.

| File | Content |
|---|---|
| `runs.csv` | one row per training run. Each row has: <ul><li>the settings;</li><li>run and protocol ids;</li><li>data, split and weight fingerprints;</li><li>training images and samples;</li><li>iterations and skipped mixed-precision updates;</li><li>metrics, run time and environment.</li></ul> |
| `splits_sample_id_4fold_seed0.json` | the four folds used by every run |
| `summary.md` | all result tables, including those not shown in the main README |
| `figures/` | few-shot learning curve; training curves and validation predictions for fold 0 (ImageNet, fine-tuned, seed 0) |
| `legacy_v1/` | an earlier run of the same study, kept for comparison |
