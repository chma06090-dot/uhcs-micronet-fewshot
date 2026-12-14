# results

Section 10 of the notebook writes this folder, and only under two conditions:

- `PUBLISH = True` is set;
- every run and figure of the study exists for the current protocol.

It first writes and checks all files in a temporary folder, then replaces the published ones.

| File | Content |
|---|---|
| `runs.csv` | one row per training run, with: <ul><li>identity: run id and protocol id;</li><li>the full configuration, the split and data fingerprints;</li><li>encoder weights: their source and a fingerprint of the initial encoder weights;</li><li>training data: the training images and steel samples;</li><li>training: the iterations and skipped updates;</li><li>results: the metrics, run time and training environment.</li></ul> |
| `splits_sample_id_4fold_seed0.json` | the pinned 4-fold split used by every run |
| `summary.md` | result tables, the training environments from the run log, and the export environment |
| `figures/` | few-shot learning curve; fold-0 training curves and predictions (ImageNet, fine-tuned, seed 0) |
| `legacy_v1/` | the first run log (192 runs) behind the current README, kept unchanged; see its README |

Until the study is re-run with the current notebook and published, only `legacy_v1/` is present.
