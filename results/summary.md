# Results

Protocol `a6b93df8a9`: encoder_name=resnet50, n_folds=4, group_by=sample_id, split_seed=0, crop=384, batch_size=8, steps_per_epoch=20, epochs=50, lr=0.0002, weight_decay=0.0001, loss=ce+dice, class_weighting=True, amp=True; split `21f0fea119ac93e8`, data `9741484fb98c`; last-iteration model, no checkpoint selection.

**Full training folds** (mean ± SD over 4 folds, seed 0)

| configuration | mIoU | IoU matrix | IoU network | IoU spheroidite | IoU widmanstatten |
|---|---|---|---|---|---|
| ImageNet, fine-tuned | 0.741 ± 0.048 | 0.640 ± 0.092 | 0.839 ± 0.098 | 0.918 ± 0.019 | 0.566 ± 0.048 |
| MicroNet, fine-tuned | 0.617 ± 0.040 | 0.554 ± 0.069 | 0.762 ± 0.071 | 0.875 ± 0.015 | 0.276 ± 0.042 |
| ImageNet → MicroNet, fine-tuned | 0.732 ± 0.038 | 0.638 ± 0.079 | 0.848 ± 0.078 | 0.914 ± 0.010 | 0.526 ± 0.031 |
| ImageNet, frozen encoder | 0.735 ± 0.033 | 0.628 ± 0.071 | 0.849 ± 0.076 | 0.912 ± 0.011 | 0.552 ± 0.056 |
| MicroNet, frozen encoder | 0.601 ± 0.039 | 0.525 ± 0.067 | 0.718 ± 0.048 | 0.870 ± 0.015 | 0.292 ± 0.061 |
| ImageNet → MicroNet, frozen encoder | 0.711 ± 0.032 | 0.603 ± 0.079 | 0.820 ± 0.081 | 0.908 ± 0.006 | 0.514 ± 0.050 |

Paired difference MicroNet − ImageNet, fine-tuned, all training images (3 seeds × 4 folds):

| Δ mIoU (mean) | Δ SD | MicroNet better |
|---|---|---|
| -0.126 | 0.029 | 0 / 12 |

Paired difference ImageNet → MicroNet − ImageNet, fine-tuned, all training images (3 seeds × 4 folds):

| Δ mIoU (mean) | Δ SD | ImageNet → MicroNet better |
|---|---|---|
| -0.011 | 0.014 | 3 / 12 |

Paired difference MicroNet − ImageNet, frozen encoder, all training images (1 seed × 4 folds):

| Δ mIoU (mean) | Δ SD | MicroNet better |
|---|---|---|
| -0.134 | 0.033 | 0 / 4 |

Paired difference ImageNet → MicroNet − ImageNet, frozen encoder, all training images (1 seed × 4 folds):

| Δ mIoU (mean) | Δ SD | ImageNet → MicroNet better |
|---|---|---|
| -0.024 | 0.014 | 0 / 4 |

**Few-shot** (validation mIoU, mean ± SD over the seeds common to all encoders; each seed averaged over 4 folds)

| training images | ImageNet | MicroNet | ImageNet → MicroNet | seeds | steel samples per subset (mean) |
|---|---|---|---|---|---|
| 2 | 0.653 ± 0.049 | 0.492 ± 0.049 | 0.634 ± 0.047 | 3 | 1.6 |
| 4 | 0.710 ± 0.021 | 0.563 ± 0.036 | 0.691 ± 0.007 | 3 | 3.2 |
| 8 | 0.732 ± 0.008 | 0.596 ± 0.015 | 0.706 ± 0.008 | 3 | 5.3 |
| 16 | 0.734 ± 0.002 | 0.615 ± 0.002 | 0.728 ± 0.004 | 3 | 8.4 |
| all | 0.740 ± 0.004 | 0.614 ± 0.003 | 0.728 ± 0.004 | 3 | 9.0 |

Paired difference MicroNet − ImageNet (fine-tuned), over seeds × folds (not independent: nested subsets, shared validation folds):

| training images | seeds | Δ mIoU (mean) | Δ SD | MicroNet better |
|---|---|---|---|---|
| 2 | 3 | -0.162 | 0.071 | 0 / 12 |
| 4 | 3 | -0.147 | 0.051 | 0 / 12 |
| 8 | 3 | -0.135 | 0.026 | 0 / 12 |
| 16 | 3 | -0.120 | 0.022 | 0 / 12 |
| all | 3 | -0.126 | 0.029 | 0 / 12 |

Paired difference ImageNet → MicroNet − ImageNet (fine-tuned), over seeds × folds (not independent: nested subsets, shared validation folds):

| training images | seeds | Δ mIoU (mean) | Δ SD | ImageNet → MicroNet better |
|---|---|---|---|---|
| 2 | 3 | -0.019 | 0.042 | 5 / 12 |
| 4 | 3 | -0.018 | 0.026 | 2 / 12 |
| 8 | 3 | -0.026 | 0.038 | 2 / 12 |
| 16 | 3 | -0.006 | 0.017 | 4 / 12 |
| all | 3 | -0.011 | 0.014 | 3 / 12 |

![few-shot learning curve](figures/fewshot_curve.png)

**Validation predictions, fold 0** (ImageNet, fine-tuned)

![fold 0 predictions](figures/fold0_predictions.png)

_Training environments (from the run log):_ NVIDIA GeForce RTX 2080 Super with Max-Q Design; Python 3.12.16; PyTorch 2.6.0+cu124; segmentation-models-pytorch 0.6.0; scikit-learn 1.10.0 (192 runs)

_Export environment: NVIDIA GeForce RTX 2080 Super with Max-Q Design; Python 3.12.16; PyTorch 2.6.0+cu124; segmentation-models-pytorch 0.6.0; scikit-learn 1.10.0. Generated 2026-12-15._
