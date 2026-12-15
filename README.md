# Microscopy vs. ImageNet pre-training for few-shot segmentation of steel micrographs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chma06090-dot/uhcs-micronet-fewshot/blob/main/notebooks/uhcs_pretraining_study.ipynb)

Labelling micrographs pixel by pixel is slow and requires metallurgical expertise, so segmentation datasets in materials science are usually small.
Stuckner et al. (2022) reported that encoders pre-trained on MicroNet, a large collection of microscopy images, segment better than ImageNet encoders when training data are scarce.
I wanted to find out whether this holds for the ultrahigh carbon steel (UHCS) benchmark of DeCost et al. (2019) when only a few labelled micrographs are available.

While setting up the evaluation, I noticed that the benchmark's original folds place micrographs of the same steel sample in different folds.
I therefore grouped the images by sample before comparing three ResNet50 initialisations of a U-Net encoder:

- **ImageNet**: the standard ImageNet weights;
- **MicroNet**: pre-trained on MicroNet from scratch;
- **ImageNet → MicroNet**: ImageNet weights further pre-trained on MicroNet.

The encoders were fine-tuned on 2 to 19 training images and also tested frozen on the full training folds.
Across 192 training runs, ImageNet achieved the highest mean mIoU at every training-set size I tested.
The whole pipeline, from data download to the tables below, is in [`notebooks/uhcs_pretraining_study.ipynb`](notebooks/uhcs_pretraining_study.ipynb).

## Key findings

Unless stated otherwise, the numbers are validation mIoU averaged over four folds and three seeds.

- MicroNet trained from scratch was clearly weaker than ImageNet. It scored 0.120–0.162 lower at every training-set size and lower in all 60 paired runs (5 sizes × 3 seeds × 4 folds).
  It lost most on the rarest class, Widmanstätten cementite, where its IoU was about half of ImageNet's (0.276 vs. 0.566, full training folds, seed 0).
- ImageNet → MicroNet came close to ImageNet but did not overtake it on average. The gap was 0.006–0.026 depending on the training-set size (0.728 vs. 0.740 with all training images), and it scored higher in 16 of the 60 paired runs.
- Fine-tuning the ImageNet encoder added little. A frozen encoder reached 0.735, against 0.741 fine-tuned (seed 0), and eight labelled images already gave 0.732.
- The ranking held in an earlier complete run of the study with the same settings ([`results/legacy_v1/`](results/legacy_v1/)).
  Between the two runs, each encoder's mean mIoU at each size changed by at most 0.008, so gaps of about 0.01 between ImageNet and ImageNet → MicroNet are close to the run-to-run variation.

Two caveats. The paired runs are not independent: at one training-set size they share validation folds, and the subsets of one seed are nested, so the win counts show consistency rather than significance.
The study also does not explain why MicroNet trained from scratch is so much weaker. Its authors report it as a far weaker classifier on MicroNet (62–77 % top-1 accuracy, depending on the version, against 90 % for ImageNet → MicroNet).
However, the two encoders may also differ in pre-training data version, recipe and budget, which I did not check.

## Dataset

The UHCS segmentation benchmark contains 24 SEM micrographs of a single ultrahigh carbon steel after different heat treatments, with pixel-level annotations for four microconstituents.
Each image is 645 × 484 px after the instrument bar is cropped.

| Class | Description | Pixel share |
|---|---|---|
| matrix | ferrite matrix | 16.1 % |
| network | proeutectoid (grain-boundary) cementite network | 13.0 % |
| spheroidite | spheroidised cementite particles | 68.2 % |
| widmanstatten | Widmanstätten cementite laths | 2.7 % |

The 24 micrographs come from 12 steel samples, covering nine documented annealing temperature–time combinations; one sample has no recorded heat treatment.
The pixel size varies about tenfold across the images (0.039–0.388 µm/px).
The notebook downloads the annotations from [`bdecost/uhcs-segment`](https://github.com/bdecost/uhcs-segment) at a fixed commit and the micrographs from the [NIST record](https://hdl.handle.net/11256/940). No data are redistributed in this repository.

## Evaluation protocol

### Sample overlap in the original split

The original six-fold split assigns individual micrographs to folds.
I found that 5 of the 12 steel samples contributed images to more than one fold, affecting 17 of the 24 micrographs.
Images of one sample share the material and the heat treatment, so a score on such a fold says less about how a model handles a sample it has not seen.
To evaluate generalisation to unseen steel samples, I grouped the images by sample ID. I did not measure how much the original split changes the scores.

![Sample overlap in the original split](figures/official_split_leakage.png)

### Folds

The four folds come from `StratifiedGroupKFold`, grouped by steel sample and stratified on whether an image contains Widmanstätten cementite, so that every validation fold includes the rarest class.
The fold assignment turned out to depend on the scikit-learn version (7 / 6 / 6 / 5 validation images per fold with one version, 2 / 10 / 6 / 6 with another), so I fixed the folds in the notebook.
A stricter variant groups by heat treatment (`group_by='condition'`).

### Training and scoring

| Choice | Reason |
|---|---|
| Fixed budget of 1000 iterations (batch 8) for every run | Points on the learning curve differ only in the amount of data |
| The model after the last iteration is scored; no checkpoint is selected | There is no separate test set, and choosing a checkpoint on the validation fold would bias its score |
| IoU from the confusion matrix pooled over each validation fold | Per-image averaging would be dominated by images with almost no Widmanstätten cementite |
| Class-weighted cross-entropy + soft Dice loss | Widmanstätten cementite covers only 2.7 % of the pixels |
| Nested few-shot subsets and 3 seeds | Separates the amount of data from the choice of images |
| Paired comparison per fold and seed | All encoders see the same images, so fold-to-fold variance cancels in the difference |
| Same augmentation, normalisation and hyper-parameters for all encoders | The encoder initialisation is the only thing that changes |

## Experiments

| | Configurations | Training images per fold | Seeds | Runs |
|---|---|---|---|---|
| Comparison | {ImageNet, MicroNet, ImageNet → MicroNet} × {fine-tuned, frozen encoder} | all (17–19) | 1 | 24 |
| Few-shot | {ImageNet, MicroNet, ImageNet → MicroNet}, fine-tuned | 2, 4, 8, 16, all | 3 | 180 |

The two experiments share 12 runs, so the study consists of 192 training runs, about 13 hours on a laptop RTX 2080 Super (Max-Q).
Every run is logged in [`results/runs.csv`](results/runs.csv) with its settings, training images, data and weight fingerprints and software environment.
[`docs/setup.md`](docs/setup.md#how-runs-are-logged-and-published) describes how runs are identified, cached and published.

## Results

<!-- results:start -->
Sample-grouped 4-fold cross-validation, 1000 iterations per run, model after the last iteration. Full tables (including the frozen-encoder differences) are in [`results/summary.md`](results/summary.md), and every run with its settings is in [`results/runs.csv`](results/runs.csv) (protocol `a6b93df8a9`).

**Few-shot learning curve.** Validation mIoU, mean ± SD over 3 seeds, each seed averaged over 4 folds.

| training images | ImageNet | MicroNet | ImageNet → MicroNet | steel samples per subset |
|---|---|---|---|---|
| 2 | 0.653 ± 0.049 | 0.492 ± 0.049 | 0.634 ± 0.047 | 1.6 |
| 4 | 0.710 ± 0.021 | 0.563 ± 0.036 | 0.691 ± 0.007 | 3.2 |
| 8 | 0.732 ± 0.008 | 0.596 ± 0.015 | 0.706 ± 0.008 | 5.3 |
| 16 | 0.734 ± 0.002 | 0.615 ± 0.002 | 0.728 ± 0.004 | 8.4 |
| all | 0.740 ± 0.004 | 0.614 ± 0.003 | 0.728 ± 0.004 | 9.0 |

**Paired differences to ImageNet** (fine-tuned). Mean mIoU difference over seeds × folds; in brackets, the runs in which the microscopy encoder scored higher. The pairs share validation folds and nested subsets, so they are not independent.

| training images | MicroNet − ImageNet | ImageNet → MicroNet − ImageNet |
|---|---|---|
| 2 | −0.162 (0 / 12) | −0.019 (5 / 12) |
| 4 | −0.147 (0 / 12) | −0.018 (2 / 12) |
| 8 | −0.135 (0 / 12) | −0.026 (2 / 12) |
| 16 | −0.120 (0 / 12) | −0.006 (4 / 12) |
| all | −0.126 (0 / 12) | −0.011 (3 / 12) |

![few-shot learning curve](results/figures/fewshot_curve.png)

**Full training folds**, seed 0 (mean ± SD over folds).

| configuration | mIoU | IoU matrix | IoU network | IoU spheroidite | IoU widmanstatten |
|---|---|---|---|---|---|
| ImageNet, fine-tuned | 0.741 ± 0.048 | 0.640 ± 0.092 | 0.839 ± 0.098 | 0.918 ± 0.019 | 0.566 ± 0.048 |
| MicroNet, fine-tuned | 0.617 ± 0.040 | 0.554 ± 0.069 | 0.762 ± 0.071 | 0.875 ± 0.015 | 0.276 ± 0.042 |
| ImageNet → MicroNet, fine-tuned | 0.732 ± 0.038 | 0.638 ± 0.079 | 0.848 ± 0.078 | 0.914 ± 0.010 | 0.526 ± 0.031 |
| ImageNet, frozen encoder | 0.735 ± 0.033 | 0.628 ± 0.071 | 0.849 ± 0.076 | 0.912 ± 0.011 | 0.552 ± 0.056 |
| MicroNet, frozen encoder | 0.601 ± 0.039 | 0.525 ± 0.067 | 0.718 ± 0.048 | 0.870 ± 0.015 | 0.292 ± 0.061 |
| ImageNet → MicroNet, frozen encoder | 0.711 ± 0.032 | 0.603 ± 0.079 | 0.820 ± 0.081 | 0.908 ± 0.006 | 0.514 ± 0.050 |

![fold 0 predictions](results/figures/fold0_predictions.png)

_Validation predictions on fold 0 (ImageNet, fine-tuned, seed 0)._

_Trained on NVIDIA GeForce RTX 2080 Super with Max-Q Design; Python 3.12.16; PyTorch 2.6.0+cu124; segmentation-models-pytorch 0.6.0; scikit-learn 1.10.0 (192 runs). Tables generated 2026-12-15._
<!-- results:end -->

## Reproducing

On Colab, open the notebook with the badge above, select a GPU runtime and run all cells. Set `USE_DRIVE = True` to keep the run log across disconnects.

Locally:

```bash
conda env create -f environment.yml
conda activate uhcs
jupyter lab notebooks/uhcs_pretraining_study.ipynb
```

"Run All" trains the 24 comparison runs; `RUN_FEWSHOT = True` adds the few-shot curves. Finished runs are read from the log instead of being retrained, so the study can be completed over several sessions.
Results go to `notebooks/workdir/`. The notebook updates `results/` and the Results section above only when `PUBLISH = True` is set and every run of the study exists.
[`docs/setup.md`](docs/setup.md) covers running without a browser, other CUDA versions, Apple silicon and common installation problems.

## Repository layout

```
notebooks/uhcs_pretraining_study.ipynb   the full pipeline
results/                                 run log, folds, tables and figures of the reported study
results/legacy_v1/                       an earlier run of the same study, kept for comparison
figures/                                 figures used in this README
docs/setup.md                            installation, run logging and troubleshooting
environment.yml, requirements.txt        dependencies
```

## Limitations

- The dataset is small: 24 images from 12 samples, with 1–5 samples per validation fold, so scores vary a lot between folds. This is why the paired differences are reported next to the means.
- The pixel size varies about tenfold and is not normalised, so the same microconstituent appears at very different scales.
- Samples 29, 33 and 40 share one anneal and differ only in the cooling method, so grouping by sample can put closely related material on both sides of a split. `group_by='condition'` keeps them together.
- All encoders use one hyper-parameter setting. Tuning each encoder separately could change the size of the gaps.
- In 5 of the 12 two-image subsets, both images come from the same sample. I have not run a variant that draws the images from different samples.
- Only ResNet50 encoders were compared. In the MicroNet benchmark, other architectures such as SE-ResNeXt are stronger microscopy encoders, so comparing one of them with its own ImageNet counterpart would be the next experiment.

## References

- B. L. DeCost, B. Lei, T. Francis, E. A. Holm. High throughput quantitative metallography for complex microstructures using deep learning: a case study in ultrahigh carbon steel. *Microscopy and Microanalysis* 25(1), 2019.
- M. D. Hecht, B. L. DeCost, T. Francis, E. A. Holm, Y. N. Picard, B. A. Webler. *Ultrahigh Carbon Steel Micrographs*. NIST Materials Data Repository, [hdl.handle.net/11256/940](https://hdl.handle.net/11256/940).
- B. L. DeCost, M. D. Hecht, T. Sibley, T. Francis, B. A. Webler, Y. N. Picard, E. A. Holm. *Ultrahigh Carbon Steel Microconstituent Annotations*. NIST Materials Data Repository, 2018, [hdl.handle.net/11256/964](https://hdl.handle.net/11256/964).
  The notebook takes the labels from [`bdecost/uhcs-segment`](https://github.com/bdecost/uhcs-segment).
- B. L. DeCost, M. D. Hecht, T. Francis, B. A. Webler, Y. N. Picard, E. A. Holm. UHCSDB (UltraHigh Carbon Steel micrograph DataBase): tools for exploring large heterogeneous microstructure datasets. *Integrating Materials and Manufacturing Innovation* 6(2), 197–205, 2017. [doi:10.1007/s40192-017-0097-0](https://doi.org/10.1007/s40192-017-0097-0).
- J. Stuckner, B. Harder, T. M. Smith. Microstructure segmentation with deep learning encoders pre-trained on a large microscopy dataset. *npj Computational Materials*, 2022. [doi:10.1038/s41524-022-00878-5](https://doi.org/10.1038/s41524-022-00878-5).
  The microscopy encoder weights are from [`jstuckner/microscopy-resnet50-micronet`](https://huggingface.co/jstuckner/microscopy-resnet50-micronet)
  and [`jstuckner/microscopy-resnet50-imagenet-micronet`](https://huggingface.co/jstuckner/microscopy-resnet50-imagenet-micronet).
  The encoder accuracies on MicroNet are taken from [`nasa/pretrained-microscopy-models`](https://github.com/nasa/pretrained-microscopy-models).
- P. Iakubovskii. [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch).

## License

The code is released under the MIT license (see [LICENSE](LICENSE)). The dataset and the pre-trained weights keep their original licences.
