# Run log v1

These files hold the 192 training runs behind the results in the main README. They were produced with the notebook versions committed as `5841f9e` (ImageNet and MicroNet encoders) and `6714d29` (adding the ImageNet → MicroNet encoder). They are kept as they were exported; nothing has been added to them afterwards.

| File | Content |
|---|---|
| `results.csv` | one row per run, as logged by that notebook |
| `splits_sample_id_4fold_seed0.json` | the pinned 4-fold split |
| `summary.md` | the tables as exported by that notebook |
| `figures/` | data overview, few-shot learning curve, fold-0 training curves and predictions (ImageNet, fine-tuned, seed 0) |
| `fewshot_subsets_reconstructed.csv` | the training images of every (fold, seed, size), reconstructed afterwards (see below) |

## What each run recorded

- **Logged per run:** run key, encoder name and weights, frozen or fine-tuned, split settings (`group_by`, `n_folds`, `split_seed`), fold, seed, epochs, requested and actual number of training images, number of validation images, mIoU, per-class IoU, pixel accuracy and run time.
- **Not logged; notebook constants identical in both commits:**
  - 384 px crops, batch 8, 20 iterations per epoch;
  - AdamW with lr 2e-4 and weight decay 1e-4, one-cycle schedule;
  - class-weighted cross-entropy + Dice;
  - mixed precision.

  They can be read from the notebook at those commits, but the log itself does not confirm them for each row.
- **Not logged at all:**
  - **Annotations.** The notebook cloned the default branch of `bdecost/uhcs-segment`. The clone still in the working directory of these runs is at commit `7aea6f3`, the commit the current notebook pins.
  - **Data.** The images and labels in that working directory have the SHA-256 fingerprint `9741484fb98c71a510dc2423acfd883658b0dd62de0316704486f2fb0b352b3c`. The current notebook compares its data with this value.
  - **Encoder weights.** The weights were downloaded from the `main` branch of the two Hugging Face repositories, and no checksum was stored.
  - **Training images.** The training images of each run were drawn from the split and the seed but not written to the log.
  - **Skipped updates.** The number of updates skipped by mixed precision was not counted.
  - **Environment.** The software and hardware environment was not recorded per run. `summary.md` gives the environment at export time.

Because of these gaps, the current notebook does not import these runs into its own log (`runs.csv`). A run there is identified by its complete configuration, which these rows cannot supply.

## Few-shot subsets (reconstructed)

`fewshot_subsets_reconstructed.csv` recomputes each subset with the subset code of the notebook: a permutation of the fold's training images drawn with `numpy.random.default_rng(seed)`, cut to the first n images.

- **Check against the log.** For all 192 runs, the reconstructed number of training images equals the logged `n_train`. The identity of the images, however, was not logged and cannot be checked.
- **Samples per subset.** The subsets are counted in images, not in samples. On average, the 2-, 4-, 8- and 16-image subsets cover 1.6, 3.2, 5.3 and 8.4 steel samples. The full training folds cover 7–11 samples.
- **Single-sample subsets.** In 5 of the 12 two-image subsets, both images come from the same sample.
- **Mean mIoU by type of two-image subset** (5 single-sample vs. 7 two-sample subsets):

  | Encoder | One sample | Two samples |
  |---|---|---|
  | ImageNet | 0.663 | 0.653 |
  | ImageNet → MicroNet | 0.619 | 0.633 |
  | MicroNet | 0.512 | 0.477 |

  With this few subsets, the differences cannot be interpreted. A two-image experiment with images from different samples has not been run.
