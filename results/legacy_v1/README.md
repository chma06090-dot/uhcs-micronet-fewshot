# An earlier run of the study

This folder holds the first complete run of the study (192 training runs). It was made with the notebook versions committed as `5841f9e` (ImageNet and MicroNet) and `6714d29` (adding ImageNet → MicroNet).
The results in the main README come from a second run with the same settings and a more complete log ([`../runs.csv`](../runs.csv)). This run is kept unchanged for comparison.

| File | Content |
|---|---|
| `results.csv` | one row per run, as logged at the time |
| `splits_sample_id_4fold_seed0.json` | the four folds, identical to those of the second run |
| `summary.md`, `figures/` | tables and figures exported at the time |
| `fewshot_subsets_reconstructed.csv` | the training images of each run, reconstructed afterwards (see below) |

## Comparison with the second run

Mean validation mIoU of the fine-tuned encoders (three seeds, four folds each), first run → second run:

| Training images | ImageNet | MicroNet | ImageNet → MicroNet |
|---|---|---|---|
| 2 | 0.657 → 0.653 | 0.492 → 0.492 | 0.627 → 0.634 |
| 4 | 0.710 → 0.710 | 0.565 → 0.563 | 0.690 → 0.691 |
| 8 | 0.733 → 0.732 | 0.595 → 0.596 | 0.707 → 0.706 |
| 16 | 0.742 → 0.734 | 0.615 → 0.615 | 0.727 → 0.728 |
| all | 0.745 → 0.740 | 0.614 → 0.614 | 0.727 → 0.728 |

- **Ordering.** Both runs put ImageNet first at every training-set size, and no mean changed by more than 0.008.
- **Source of the changes.** The two runs used the same data, folds, seeds and training subsets, so the changes most likely come from non-deterministic GPU computation rather than from different inputs.
- **Gap to ImageNet.** The ImageNet → MicroNet gap was 0.015–0.030 in this run and 0.006–0.026 in the second.

## What this run did not log

The log has one row per run with the encoder, frozen or fine-tuned, fold, seed, number of epochs, number of training images, the metrics and the run time.

- **Hyper-parameters.** The other settings were constants of the notebook, identical in both commits, but they are not stored per row:
  - 384 px crops, batch 8, 20 iterations per epoch;
  - AdamW with lr 2e-4 and weight decay 1e-4;
  - class-weighted cross-entropy + Dice;
  - mixed precision.
- **Other gaps.** The log also lacks the training images, checksums of the encoder weights, the number of skipped mixed-precision updates and the per-run environment.
- **Annotations and data.** The annotations came from the default branch of `bdecost/uhcs-segment`. The clone used for these runs is at commit `7aea6f3`, the commit the current notebook pins, and its data have the same fingerprint as in the second run.

The current notebook identifies runs by their full configuration, so it does not read this log.

## Few-shot subsets

`fewshot_subsets_reconstructed.csv` recomputes each training subset with the notebook's subset code: a permutation of the fold's training images drawn with `numpy.random.default_rng(seed)`, cut to the first n images.

- **Match with the second run.** The second run logs its training images, and they are identical to these subsets in all 192 runs. The same code and seeds were used here.
- **Single-sample subsets.** In 5 of the 12 two-image subsets, both images come from the same steel sample.
