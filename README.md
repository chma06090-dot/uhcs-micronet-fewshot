# Microscopy vs. ImageNet pre-training for few-shot segmentation of steel micrographs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chma06090-dot/uhcs-micronet-fewshot/blob/main/notebooks/uhcs_pretraining_study.ipynb)

Pixel-level annotation of micrographs is slow and needs domain expertise, so segmentation datasets in materials science are usually very small.
Encoders pre-trained on large collections of microscopy images (MicroNet; Stuckner et al., 2022) have been reported to segment better than ImageNet encoders when training data are scarce.
This project tests that claim on the ultrahigh-carbon steel (UHCS) benchmark (DeCost et al., 2019), using a stricter evaluation protocol than the benchmark's original split.

**Compared:**

- three ResNet50 encoders in a U-Net:
  - **ImageNet**: the standard ImageNet weights;
  - **MicroNet**: pre-trained on MicroNet from scratch;
  - **ImageNet → MicroNet**: ImageNet weights further pre-trained on MicroNet;
- each encoder either fine-tuned or frozen;
- learning curves from 2 training images up to the full training fold.

Every model is evaluated with the same sample-grouped 4-fold cross-validation and gets the same training budget.

The whole pipeline is in a single notebook, [`notebooks/uhcs_pretraining_study.ipynb`](notebooks/uhcs_pretraining_study.ipynb). It covers data download, checks, splitting, training, evaluation and the export of the tables below.

## Key findings

- **The benchmark's original split leaks.** In the original split, 5 of the 12 steel samples (17 of 24 images) have images on both sides of a train/validation boundary.
  All results below use a sample-grouped, pinned 4-fold split instead.
- **ImageNet has the highest mean mIoU of the three encoders at every training-set size**, from 2 images to the full training fold. Neither microscopy encoder overtakes it on average when labels are scarce.
- **The encoder pre-trained on MicroNet from scratch trails ImageNet by 0.13–0.17 mIoU.**
  - It scores lower than ImageNet in all 60 paired fine-tuned runs (5 training-set sizes × 3 seeds × 4 folds).
  - The mean paired difference is −0.131 mIoU with all training images and −0.166 with 2.
  - On the full training folds (seed 0), its Widmanstätten cementite IoU is about half that of ImageNet (0.276 vs. 0.564).
- **The ImageNet → MicroNet encoder comes much closer.**
  - Across the five training-set sizes, ImageNet → MicroNet trailed ImageNet by 0.015–0.030 mean mIoU. With all training images, mean mIoU was 0.727 versus 0.745 across three seeds and four folds.
  - It scores higher than ImageNet in 8 of the 60 paired runs, all with 16 or fewer training images.
  - On this dataset, the additional pre-training on MicroNet gave no gain over the ImageNet weights it started from (mean paired difference −0.022 mIoU).
- **ImageNet features already go a long way on this task.**
  - On the full training folds (seed 0), freezing the ImageNet encoder lowers mIoU by 0.008 (0.736 vs. 0.744).
  - With 8 training images, mean mIoU over three seeds is 0.733, against 0.745 with all training images.

**Scope of these results.**

- **The paired runs are not independent observations.** At one training-set size, the 12 paired differences share their validation folds, and the subsets of one seed are nested across sizes.
  The win counts and SDs therefore describe how consistent the differences are across runs; they are not a significance test.
- **The cause of the gap between the two microscopy encoders is not isolated.** The gap fits the MicroNet authors' own benchmark.
  There, the ResNet50 pre-trained on MicroNet from scratch is a much weaker classifier (62–77 % top-1 accuracy on MicroNet, depending on the version) than the ImageNet → MicroNet ResNet50 (90 %).
  Attributing the gap to the starting weights alone would require both encoders to share the same MicroNet data version, pre-training recipe and budget, which this study did not check.
- **Result.** On UHCS, with this architecture and training budget, neither microscopy encoder improved on ImageNet, even with two labelled images.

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
| Fixed budget of 1000 optimiser iterations (50 epochs × 20 iterations × batch 8) for every run | Points on the learning curve differ only in the amount of data, not in the number of iterations. With mixed precision, an iteration whose gradients overflow skips its parameter update while the learning-rate schedule advances; the current notebook logs the number of skipped updates per run |
| The model after the last iteration is reported; no checkpoint is selected | There is no separate test set. Selecting a checkpoint on the validation fold would bias the score that is then reported on that same fold |
| IoU is computed from the confusion matrix pooled over each validation fold | Many images contain almost no Widmanstätten cementite, and per-image averaging would be dominated by them |
| Class-weighted cross-entropy + soft Dice loss | Widmanstätten cementite covers only 2.7 % of the pixels |
| Nested few-shot subsets (the 2-image subset is contained in the 4-image subset, ...) and 3 seeds | Gives smoother curves and separates the effect of data quantity from the effect of which images are chosen |
| Paired comparison per (fold, seed) | All encoders see identical training and validation images, so fold-to-fold variance cancels out of the difference |
| Identical augmentation, normalisation and hyper-parameters for all encoders | Within this study, the encoder initialisation is the only variable |
| Every run is identified by a hash of its full configuration, the split and data fingerprints and the encoder-weight source | A cached run is reused only if nothing that affects training has changed, and the result tables include only runs of the current protocol |

## Experiments

| | Configurations | Training images per fold | Seeds | Runs |
|---|---|---|---|---|
| Comparison | {ImageNet, MicroNet, ImageNet → MicroNet} × {fine-tuned, frozen encoder} | all (17–19) | 1 | 24 |
| Few-shot | {ImageNet, MicroNet, ImageNet → MicroNet}, fine-tuned | 2, 4, 8, 16, all | 3 | 180 |

The two experiments share 12 runs, so the whole study is 192 training runs.

**Pinned inputs.**

- **Annotations.** `bdecost/uhcs-segment` at commit `7aea6f3`.
- **Encoder weights.** The two Hugging Face weight files at fixed revisions, verified by SHA-256.
- **Data fingerprint.** The images and labels are fingerprinted after loading and compared with the fingerprint of the data behind the reported results.

## Results

<!-- results:start -->
_Run log v1: 192 runs in [`results/legacy_v1/`](results/legacy_v1/), made with the notebook versions committed as `5841f9e` and `6714d29`. Protocol: U-Net + ResNet50; 4-fold cross-validation grouped by steel sample (pinned split); 1000 iterations × batch 8, 384 px crops; AdamW, lr 2e-4, weight decay 1e-4; class-weighted cross-entropy + Dice; mixed precision; last-iteration model. These settings were constants of the notebook and are not stored in the log; the [legacy notes](results/legacy_v1/README.md) list what each run recorded._

**Full training folds** (mean ± SD over 4 folds, seed 0)

| configuration | mIoU | IoU matrix | IoU network | IoU spheroidite | IoU widmanstatten |
|---|---|---|---|---|---|
| ImageNet, fine-tuned | 0.744 ± 0.038 | 0.640 ± 0.091 | 0.856 ± 0.074 | 0.915 ± 0.019 | 0.564 ± 0.048 |
| MicroNet, fine-tuned | 0.617 ± 0.045 | 0.554 ± 0.073 | 0.762 ± 0.077 | 0.875 ± 0.016 | 0.276 ± 0.045 |
| ImageNet → MicroNet, fine-tuned | 0.734 ± 0.038 | 0.639 ± 0.080 | 0.843 ± 0.080 | 0.915 ± 0.009 | 0.540 ± 0.038 |
| ImageNet, frozen encoder | 0.736 ± 0.036 | 0.628 ± 0.072 | 0.846 ± 0.082 | 0.913 ± 0.011 | 0.556 ± 0.048 |
| MicroNet, frozen encoder | 0.601 ± 0.040 | 0.524 ± 0.067 | 0.720 ± 0.049 | 0.870 ± 0.015 | 0.291 ± 0.060 |
| ImageNet → MicroNet, frozen encoder | 0.711 ± 0.031 | 0.604 ± 0.079 | 0.818 ± 0.081 | 0.909 ± 0.007 | 0.515 ± 0.051 |

**Paired difference to ImageNet, all training images** (mIoU, microscopy encoder minus ImageNet, same fold and seed)

| encoder | training | seeds × folds | Δ mIoU (mean) | Δ SD | better than ImageNet |
|---|---|---|---|---|---|
| MicroNet | fine-tuned | 3 × 4 | -0.131 | 0.027 | 0 / 12 |
| ImageNet → MicroNet | fine-tuned | 3 × 4 | -0.018 | 0.014 | 0 / 12 |
| MicroNet | frozen encoder | 1 × 4 | -0.135 | 0.035 | 0 / 4 |
| ImageNet → MicroNet | frozen encoder | 1 × 4 | -0.024 | 0.015 | 0 / 4 |

**Few-shot** (validation mIoU, mean ± SD over 3 seeds; each seed averaged over 4 folds)

| training images | ImageNet | MicroNet | ImageNet → MicroNet | steel samples per subset (mean) |
|---|---|---|---|---|
| 2 | 0.657 ± 0.051 | 0.492 ± 0.049 | 0.627 ± 0.041 | 1.6 |
| 4 | 0.710 ± 0.019 | 0.565 ± 0.033 | 0.690 ± 0.005 | 3.2 |
| 8 | 0.733 ± 0.004 | 0.595 ± 0.015 | 0.707 ± 0.008 | 5.3 |
| 16 | 0.742 ± 0.002 | 0.615 ± 0.002 | 0.727 ± 0.001 | 8.4 |
| all | 0.745 ± 0.004 | 0.614 ± 0.003 | 0.727 ± 0.007 | 9.0 |

The few-shot subsets are counted in images, so a small subset can hold several images of one steel sample. In 5 of the 12 two-image subsets, both images come from the same sample. The sample counts were reconstructed from the split and the seed, because the v1 log does not store the chosen images (see the legacy notes).

Paired difference MicroNet − ImageNet (fine-tuned):

| training images | seeds × folds | Δ mIoU (mean) | Δ SD | MicroNet better |
|---|---|---|---|---|
| 2 | 3 × 4 | -0.166 | 0.084 | 0 / 12 |
| 4 | 3 × 4 | -0.145 | 0.050 | 0 / 12 |
| 8 | 3 × 4 | -0.138 | 0.024 | 0 / 12 |
| 16 | 3 × 4 | -0.127 | 0.023 | 0 / 12 |
| all | 3 × 4 | -0.131 | 0.027 | 0 / 12 |

Paired difference ImageNet → MicroNet − ImageNet (fine-tuned):

| training images | seeds × folds | Δ mIoU (mean) | Δ SD | ImageNet → MicroNet better |
|---|---|---|---|---|
| 2 | 3 × 4 | -0.030 | 0.046 | 3 / 12 |
| 4 | 3 × 4 | -0.020 | 0.025 | 2 / 12 |
| 8 | 3 × 4 | -0.026 | 0.024 | 2 / 12 |
| 16 | 3 × 4 | -0.015 | 0.015 | 1 / 12 |
| all | 3 × 4 | -0.018 | 0.014 | 0 / 12 |

The paired differences at one training-set size are not independent: the subsets of one seed are nested, and every seed uses the same four validation folds.

![few-shot learning curve](results/legacy_v1/figures/fewshot_curve.png)

**Validation predictions, fold 0** (ImageNet, fine-tuned, seed 0)

![fold 0 predictions](results/legacy_v1/figures/imagenet_fold0_predictions.png)

_Environment at export (not recorded per run): NVIDIA GeForce RTX 2080 Super with Max-Q Design; Python 3.12.16; PyTorch 2.6.0+cu124; segmentation-models-pytorch 0.6.0; scikit-learn 1.10.0._
<!-- results:end -->

## Reproducing

**Colab.** Open the notebook with the badge above, select a GPU runtime and run all cells.

- To keep results across disconnects, set `USE_DRIVE = True`.
- The few-shot experiment is switched on with `RUN_FEWSHOT = True`. Runs that are already in `runs.csv` with the same configuration are skipped, so the study can be completed over several sessions.

**Local (conda).**

```bash
conda env create -f environment.yml
conda activate uhcs
jupyter lab notebooks/uhcs_pretraining_study.ipynb
```

To run the full study without a browser, set `RUN_FEWSHOT = True` in the notebook (and `PUBLISH = True` to update `results/` and this README at the end), then run:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/uhcs_pretraining_study.ipynb
```

The notebook writes its tables to `notebooks/workdir/results/summary_<protocol id>.md`. It changes `results/` and the Results section of this README only when `PUBLISH = True` is set and every run and figure of the study exists for the current protocol.
If anything is missing, it lists the missing runs and leaves the repository unchanged.
One training run takes about 4 minutes on a laptop RTX 2080 Super (Max-Q), so the full study takes about 13 hours.
[`docs/setup.md`](docs/setup.md) covers other CUDA versions, Apple silicon and common installation problems.

## Repository layout

```
notebooks/uhcs_pretraining_study.ipynb   full pipeline: data, split, training, evaluation, export
results/                                 published run log (runs.csv), pinned split, summary.md and figures (written with PUBLISH = True)
results/legacy_v1/                       first run log (192 runs) behind the results above, kept unchanged
figures/                                 static figures used in this README
docs/setup.md                            environment notes and troubleshooting
environment.yml, requirements.txt        dependencies
```

## Limitations

- **Small data.** There are 24 images from 12 samples, and each validation fold holds 1–5 samples. Fold-to-fold variation is large, which is why paired differences are reported alongside the means.
- **Scale is not normalised.** The pixel size varies about tenfold, so the same constituent appears at very different scales.
- **Related samples.** Samples 29, 33 and 40 share one anneal and differ only in the cooling method. They can be split apart under `group_by='sample_id'`; `group_by='condition'` keeps them together.
- **One setting.** The study uses one hyper-parameter setting for all encoders. Tuning each encoder separately could change the size of the gaps.
- **Few-shot subsets are drawn per image.** A two-image subset can hold two images of the same steel sample, which happened in 5 of the 12 two-image subsets.
  A variant that forces the images of a subset to come from different samples has not been run.
- **Provenance of the reported runs.** The reported runs come from an earlier version of the notebook.
  - Their log stores, per run, the encoder, the training-set size, the fold, the seed and the metrics. The remaining hyper-parameters were constants of that notebook.
  - That version did not record the chosen training images, the weight checksums, the skipped updates or the per-run environment.
  - The current notebook records all of these, so a rerun with it would make every reported number traceable to a fully specified run.
- **One architecture.** Only ResNet50 encoders were compared. In the MicroNet benchmark, other architectures such as SE-ResNeXt are stronger microscopy encoders.
  Comparing one of them against its own ImageNet counterpart is the natural next experiment.

## References

- B. L. DeCost, B. Lei, T. Francis, E. A. Holm. High throughput quantitative metallography for complex microstructures using deep learning: a case study in ultrahigh carbon steel. *Microscopy and Microanalysis* 25(1), 2019.
- Ultrahigh carbon steel micrographs. NIST Materials Data Repository, [hdl.handle.net/11256/940](https://hdl.handle.net/11256/940).
- J. Stuckner, B. Harder, T. M. Smith. Microstructure segmentation with deep learning encoders pre-trained on a large microscopy dataset. *npj Computational Materials*, 2022. [doi:10.1038/s41524-022-00878-5](https://doi.org/10.1038/s41524-022-00878-5).
  The microscopy encoder weights are from [`jstuckner/microscopy-resnet50-micronet`](https://huggingface.co/jstuckner/microscopy-resnet50-micronet)
  and [`jstuckner/microscopy-resnet50-imagenet-micronet`](https://huggingface.co/jstuckner/microscopy-resnet50-imagenet-micronet).
  The encoder accuracies on MicroNet are taken from [`nasa/pretrained-microscopy-models`](https://github.com/nasa/pretrained-microscopy-models).
- P. Iakubovskii. [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch).

## License

The code is released under the MIT license (see [LICENSE](LICENSE)). The dataset and the pre-trained weights keep their original licences.
