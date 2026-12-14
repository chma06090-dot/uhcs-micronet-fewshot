# Results

Protocol: U-Net + resnet50, 4-fold CV grouped by `sample_id` (pinned split), 1000 steps × batch 8, loss `ce+dice`, last-epoch model.

**Full training folds** (mean ± SD over 4 folds, seed 0)

| configuration | mIoU | IoU matrix | IoU network | IoU spheroidite | IoU widmanstatten |
|---|---|---|---|---|---|
| ImageNet, fine-tuned | 0.744 ± 0.038 | 0.640 ± 0.091 | 0.856 ± 0.074 | 0.915 ± 0.019 | 0.564 ± 0.048 |
| MicroNet, fine-tuned | 0.617 ± 0.045 | 0.554 ± 0.073 | 0.762 ± 0.077 | 0.875 ± 0.016 | 0.276 ± 0.045 |
| ImageNet → MicroNet, fine-tuned | 0.734 ± 0.038 | 0.639 ± 0.080 | 0.843 ± 0.080 | 0.915 ± 0.009 | 0.540 ± 0.038 |
| ImageNet, frozen encoder | 0.736 ± 0.036 | 0.628 ± 0.072 | 0.846 ± 0.082 | 0.913 ± 0.011 | 0.556 ± 0.048 |
| MicroNet, frozen encoder | 0.601 ± 0.040 | 0.524 ± 0.067 | 0.720 ± 0.049 | 0.870 ± 0.015 | 0.291 ± 0.060 |
| ImageNet → MicroNet, frozen encoder | 0.711 ± 0.031 | 0.604 ± 0.079 | 0.818 ± 0.081 | 0.909 ± 0.007 | 0.515 ± 0.051 |

Paired difference MicroNet − ImageNet, fine-tuned (mIoU, over folds and seeds):

| Δ mIoU (mean) | Δ SD | MicroNet better |
|---|---|---|
| -0.131 | 0.027 | 0 / 12 |

Paired difference ImageNet → MicroNet − ImageNet, fine-tuned (mIoU, over folds and seeds):

| Δ mIoU (mean) | Δ SD | ImageNet → MicroNet better |
|---|---|---|
| -0.018 | 0.014 | 0 / 12 |

Paired difference MicroNet − ImageNet, frozen encoder (mIoU, over folds):

| Δ mIoU (mean) | Δ SD | MicroNet better |
|---|---|---|
| -0.135 | 0.035 | 0 / 4 |

Paired difference ImageNet → MicroNet − ImageNet, frozen encoder (mIoU, over folds):

| Δ mIoU (mean) | Δ SD | ImageNet → MicroNet better |
|---|---|---|
| -0.024 | 0.015 | 0 / 4 |

**Few-shot** (validation mIoU, mean ± SD over seeds; each seed averaged over 4 folds)

| training images | ImageNet | MicroNet | ImageNet → MicroNet |
|---|---|---|---|
| 2 | 0.657 ± 0.051 | 0.492 ± 0.049 | 0.627 ± 0.041 |
| 4 | 0.710 ± 0.019 | 0.565 ± 0.033 | 0.690 ± 0.005 |
| 8 | 0.733 ± 0.004 | 0.595 ± 0.015 | 0.707 ± 0.008 |
| 16 | 0.742 ± 0.002 | 0.615 ± 0.002 | 0.727 ± 0.001 |
| all | 0.745 ± 0.004 | 0.614 ± 0.003 | 0.727 ± 0.007 |

Paired difference MicroNet − ImageNet (fine-tuned), over seeds × folds:

| training images | Δ mIoU (mean) | Δ SD | MicroNet better |
|---|---|---|---|
| 2 | -0.166 | 0.084 | 0 / 12 |
| 4 | -0.145 | 0.050 | 0 / 12 |
| 8 | -0.138 | 0.024 | 0 / 12 |
| 16 | -0.127 | 0.023 | 0 / 12 |
| all | -0.131 | 0.027 | 0 / 12 |

Paired difference ImageNet → MicroNet − ImageNet (fine-tuned), over seeds × folds:

| training images | Δ mIoU (mean) | Δ SD | ImageNet → MicroNet better |
|---|---|---|---|
| 2 | -0.030 | 0.046 | 3 / 12 |
| 4 | -0.020 | 0.025 | 2 / 12 |
| 8 | -0.026 | 0.024 | 2 / 12 |
| 16 | -0.015 | 0.015 | 1 / 12 |
| all | -0.018 | 0.014 | 0 / 12 |

![few-shot learning curve](figures/fewshot_curve.png)

**Validation predictions, fold 0** (ImageNet, fine-tuned)

![fold 0 predictions](figures/imagenet_fold0_predictions.png)

_Environment: NVIDIA GeForce RTX 2080 Super with Max-Q Design; Python 3.12.16; PyTorch 2.6.0+cu124; segmentation-models-pytorch 0.6.0; scikit-learn 1.10.0. Generated 2026-12-15._
