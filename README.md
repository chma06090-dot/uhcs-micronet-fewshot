# Microscopy vs. ImageNet pre-training for few-shot segmentation of steel micrographs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chma06090-dot/uhcs-micronet-fewshot/blob/main/notebooks/uhcs_pretraining_study.ipynb)

Pixel-level annotation of micrographs is slow and needs domain expertise, so segmentation datasets in materials science are usually very small.
Encoders pre-trained on large collections of microscopy images (MicroNet; Stuckner et al., 2022) have been reported to segment better than ImageNet encoders when training data are scarce.
This project tests that claim on the ultrahigh-carbon steel (UHCS) benchmark (DeCost et al., 2019), using a stricter evaluation protocol than the benchmark's original split.

**Compared:**

- ImageNet- and MicroNet-pre-trained ResNet50 encoders in a U-Net, either fine-tuned or with the encoder frozen;
- learning curves from 2 training images up to the full training fold.

Every model is evaluated with the same sample-grouped 4-fold cross-validation and gets the same training budget.

The whole pipeline is in a single notebook, [`notebooks/uhcs_pretraining_study.ipynb`](notebooks/uhcs_pretraining_study.ipynb). It covers data download, checks, splitting, training, evaluation and the export of the tables below.

## Key findings

- **The benchmark's original split leaks.** In the original split, 5 of the 12 steel samples (17 of 24 images) have images on both sides of a train/validation boundary.
  All results below use a sample-grouped, pinned 4-fold split instead.
- **ImageNet beats MicroNet at every training-set size.** On the full training folds, the ImageNet-pre-trained ResNet50 reaches 0.744 ± 0.038 mIoU, against 0.617 ± 0.045 for MicroNet.
  MicroNet is worse in every one of the 60 paired fine-tuned comparisons (5 training-set sizes × 3 seeds × 4 folds) and in all 4 frozen-encoder folds.
- **The gap widens as data shrink.** The paired difference MicroNet − ImageNet is −0.131 mIoU with all training images and −0.166 with 2.
  This is the opposite of the expectation that domain-specific pre-training helps most when labels are scarce.
- **ImageNet features are already sufficient for this task.**
  - Freezing the ImageNet encoder costs only 0.008 mIoU (0.736 vs. 0.744).
  - With 8 training images, the model reaches 0.733 mIoU, within 0.012 of the full training folds.
- **MicroNet loses most on the rarest constituent.** Its Widmanstätten cementite IoU is 0.276, against 0.564 for ImageNet. The second-largest gap is on the cementite network (0.762 vs. 0.856).

These results concern the single MicroNet encoder tested here: a ResNet50 pre-trained on MicroNet from scratch.
In the authors' own benchmark, this is one of the weaker MicroNet encoders, at 62–77 % top-1 accuracy on MicroNet depending on the version.
The ResNet50 that was first pre-trained on ImageNet and then fine-tuned on MicroNet reaches 90 %.
The results therefore do not show that microscopy pre-training is unhelpful in general.

## Dataset

The data are the UHCS segmentation benchmark: 24 SEM micrographs of ultrahigh-carbon steel after different heat treatments, with pixel-level annotations for four microconstituents.
Each image is 645 × 484 px after cropping the instrument bar.

| Class | Description | Pixel share |
|---|---|---|
| matrix | ferrite matrix | 16.1 % |
| network | proeutectoid (grain-boundary) cementite network | 13.0 % |
| spheroidite | spheroidised cementite particles | 68.2 % |
| widmanstatten | Widmanstätten cementite laths | 2.7 % |

The 24 images come from 12 steel samples and 10 heat-treatment conditions. The pixel size varies about tenfold across the images (0.039–0.388 µm/px).
The notebook downloads the annotations from [`bdecost/uhcs-segment`](https://github.com/bdecost/uhcs-segment) and the micrographs from the [NIST / MDF record](https://hdl.handle.net/11256/940). No data are redistributed in this repository.

## Evaluation protocol

### The original split leaks between training and validation

The benchmark's six folds were made per image. Images of the same steel sample come from the same piece of material with the same heat treatment, so they are near-duplicates at the microstructure level.
In the original split, **5 of the 12 samples (17 of 24 images) have images on both sides of a train/validation boundary**.

![Official split leakage](figures/official_split_leakage.png)

### Grouped, stratified and pinned folds

- **Grouped.** Folds are grouped by steel sample (`StratifiedGroupKFold`), so no sample is ever in both the training and the validation set.
  A stricter variant groups by heat-treatment condition (`group_by='condition'`).
- **Stratified.** Folds are stratified on the presence of Widmanstätten cementite, so that every validation fold contains the rarest class.
- **Pinned.** The fold assignment of `StratifiedGroupKFold` changes between scikit-learn versions: with the same code, one version produced 7 / 6 / 6 / 5 validation images per fold and another 2 / 10 / 6 / 6.
  The folds are therefore written into the notebook, and every experiment uses the same validation images.

### Training and scoring

| Choice | Reason |
|---|---|
| Fixed budget of 1000 steps (50 epochs × 20 steps × batch 8) for every run | Points on the learning curve differ only in the amount of data, not in the number of updates |
| The last-epoch model is reported; no checkpoint is selected | There is no separate test set. Selecting a checkpoint on the validation fold would bias the score that is then reported on that same fold |
| IoU is computed from the confusion matrix pooled over each validation fold | Many images contain almost no Widmanstätten cementite, and per-image averaging would be dominated by them |
| Class-weighted cross-entropy + soft Dice loss | Widmanstätten cementite covers only 2.7 % of the pixels |
| Nested few-shot subsets (the 2-image subset is contained in the 4-image subset, ...) and 3 seeds | Gives smoother curves and separates the effect of data quantity from the effect of which images are chosen |
| Paired comparison per (fold, seed) | Both encoders see identical training and validation images, so fold-to-fold variance cancels out of the difference |
| Identical augmentation, normalisation and hyper-parameters for both encoders | The encoder initialisation is the only variable |

## Experiments

| | Configurations | Training images per fold | Seeds | Runs |
|---|---|---|---|---|
| Comparison | {ImageNet, MicroNet} × {fine-tuned, frozen encoder} | all (17–19) | 1 | 16 |
| Few-shot | {ImageNet, MicroNet}, fine-tuned | 2, 4, 8, 16, all | 3 | 120 |

The two experiments share 8 runs, so the whole study is 128 training runs.

## Results

<!-- results:start -->
Protocol: U-Net + resnet50, 4-fold CV grouped by `sample_id` (pinned split), 1000 steps × batch 8, loss `ce+dice`, last-epoch model.

**Full training folds** (mean ± SD over 4 folds, seed 0)

| configuration | mIoU | IoU matrix | IoU network | IoU spheroidite | IoU widmanstatten |
|---|---|---|---|---|---|
| ImageNet, fine-tuned | 0.744 ± 0.038 | 0.640 ± 0.091 | 0.856 ± 0.074 | 0.915 ± 0.019 | 0.564 ± 0.048 |
| MicroNet, fine-tuned | 0.617 ± 0.045 | 0.554 ± 0.073 | 0.762 ± 0.077 | 0.875 ± 0.016 | 0.276 ± 0.045 |
| ImageNet, frozen encoder | 0.736 ± 0.036 | 0.628 ± 0.072 | 0.846 ± 0.082 | 0.913 ± 0.011 | 0.556 ± 0.048 |
| MicroNet, frozen encoder | 0.601 ± 0.040 | 0.524 ± 0.067 | 0.720 ± 0.049 | 0.870 ± 0.015 | 0.291 ± 0.060 |

Paired difference MicroNet − ImageNet, fine-tuned (mIoU, over folds and seeds):

| Δ mIoU (mean) | Δ SD | MicroNet better |
|---|---|---|
| -0.131 | 0.027 | 0 / 12 |

Paired difference MicroNet − ImageNet, frozen encoder (mIoU, over folds):

| Δ mIoU (mean) | Δ SD | MicroNet better |
|---|---|---|
| -0.135 | 0.035 | 0 / 4 |

**Few-shot** (validation mIoU, mean ± SD over seeds; each seed averaged over 4 folds)

| training images | ImageNet | MicroNet |
|---|---|---|
| 2 | 0.657 ± 0.051 | 0.492 ± 0.049 |
| 4 | 0.710 ± 0.019 | 0.565 ± 0.033 |
| 8 | 0.733 ± 0.004 | 0.595 ± 0.015 |
| 16 | 0.742 ± 0.002 | 0.615 ± 0.002 |
| all | 0.745 ± 0.004 | 0.614 ± 0.003 |

Paired difference MicroNet − ImageNet (fine-tuned), over seeds × folds:

| training images | Δ mIoU (mean) | Δ SD | MicroNet better |
|---|---|---|---|
| 2 | -0.166 | 0.084 | 0 / 12 |
| 4 | -0.145 | 0.050 | 0 / 12 |
| 8 | -0.138 | 0.024 | 0 / 12 |
| 16 | -0.127 | 0.023 | 0 / 12 |
| all | -0.131 | 0.027 | 0 / 12 |

![few-shot learning curve](results/figures/fewshot_curve.png)

**Validation predictions, fold 0** (ImageNet, fine-tuned)

![fold 0 predictions](results/figures/imagenet_fold0_predictions.png)

_Environment: NVIDIA GeForce RTX 2080 Super with Max-Q Design; Python 3.12.16; PyTorch 2.6.0+cu124; segmentation-models-pytorch 0.6.0; scikit-learn 1.10.0. Generated 2026-12-12._
<!-- results:end -->

## Reproducing

**Colab.** Open the notebook with the badge above, select a GPU runtime and run all cells.

- To keep results across disconnects, set `USE_DRIVE = True`.
- The few-shot experiment is switched on with `RUN_FEWSHOT = True`. Runs that are already in `results.csv` are skipped, so the study can be completed over several sessions.

**Local (conda).**

```bash
conda env create -f environment.yml
conda activate uhcs
jupyter lab notebooks/uhcs_pretraining_study.ipynb
```

To run the full study without a browser, set `RUN_FEWSHOT = True` in the notebook and run:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/uhcs_pretraining_study.ipynb
```

When the notebook runs inside the repository, it copies its outputs to `results/` and rewrites the Results section of this README.
One training run takes about 4 minutes on a laptop RTX 2080 Super (Max-Q), so the full study takes about 8–9 hours.
[`docs/setup.md`](docs/setup.md) covers other CUDA versions, Apple silicon and common installation problems.

## Repository layout

```
notebooks/uhcs_pretraining_study.ipynb   full pipeline: data, split, training, evaluation, export
results/                                 results.csv, pinned split, summary.md and figures (written by the notebook)
figures/                                 static figures used in this README
docs/setup.md                            environment notes and troubleshooting
environment.yml, requirements.txt        dependencies
```

## Limitations

- **Small data.** There are 24 images from 12 samples, and each validation fold holds 1–5 samples. Fold-to-fold variation is large, which is why paired differences are reported alongside the means.
- **Scale is not normalised.** The pixel size varies about tenfold, so the same constituent appears at very different scales.
- **Related samples.** Samples 29, 33 and 40 share one anneal and differ only in the cooling method. They can be split apart under `group_by='sample_id'`; `group_by='condition'` keeps them together.
- **One setting.** The study uses one architecture (U-Net / ResNet50) and one hyper-parameter setting for both encoders. Tuning each encoder separately could change the size of the gap.
- **One MicroNet encoder.** Only the ResNet50 pre-trained on MicroNet from scratch was tested, because ImageNet → MicroNet ResNet50 weights could not be found on Hugging Face.
  A stronger microscopy encoder, such as the MicroNet SE-ResNeXt50 compared against its ImageNet counterpart, is the natural next experiment.

## References

- B. L. DeCost, B. Lei, T. Francis, E. A. Holm. High throughput quantitative metallography for complex microstructures using deep learning: a case study in ultrahigh carbon steel. *Microscopy and Microanalysis* 25(1), 2019.
- Ultrahigh carbon steel micrographs. NIST Materials Data Repository, [hdl.handle.net/11256/940](https://hdl.handle.net/11256/940).
- J. Stuckner, B. Harder, T. M. Smith. Microstructure segmentation with deep learning encoders pre-trained on a large microscopy dataset. *npj Computational Materials*, 2022. [doi:10.1038/s41524-022-00878-5](https://doi.org/10.1038/s41524-022-00878-5).
  The MicroNet encoder weights are from [`jstuckner/microscopy-resnet50-micronet`](https://huggingface.co/jstuckner/microscopy-resnet50-micronet).
  The encoder accuracies on MicroNet are taken from [`nasa/pretrained-microscopy-models`](https://github.com/nasa/pretrained-microscopy-models).
- P. Iakubovskii. [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch).

## License

The code is released under the MIT license (see [LICENSE](LICENSE)). The dataset and the pre-trained weights keep their original licences.
