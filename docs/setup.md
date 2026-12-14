# Setup notes

## Colab

1. Open `notebooks/uhcs_pretraining_study.ipynb` in Colab.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Run all cells.

The first cell installs the two packages Colab does not ship: `segmentation-models-pytorch` and `tifffile`.
With `USE_DRIVE = True`, results are stored in `MyDrive/uhcs_results/` and survive a disconnect. Re-running the notebook resumes where it stopped.

## Local install (conda)

`environment.yml` pins the versions used for the reported results. These are PyTorch 2.6.0 built for CUDA 12.4, the last PyTorch release with CUDA 12.4 wheels, and `segmentation-models-pytorch` 0.6.0.

```bash
conda env create -f environment.yml
conda activate uhcs
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expected: 2.6.0+cu124 True
jupyter lab notebooks/uhcs_pretraining_study.ipynb
```

This environment works with any NVIDIA driver whose `nvidia-smi` reports CUDA 12.4 or newer, on GPUs up to the RTX 40 series. On other platforms, create the environment by hand:

```bash
conda create -n uhcs python=3.12 -y
conda env config vars set PYTHONNOUSERSITE=1 -n uhcs
conda activate uhcs
# NVIDIA: the install command from https://pytorch.org/get-started/locally/ (pip, your CUDA version)
# Apple silicon / CPU: pip install torch torchvision
pip install -r requirements.txt
```

- **Device.** The notebook picks the device automatically: CUDA with mixed precision, Apple-silicon MPS (without mixed precision), or the CPU.
  On the CPU every run is very slow.
- **Smoke test.** To check the installation in a few minutes, set `epochs=2` in `PROTOCOL` and `EVAL_EVERY = 1`, then run up to section 7.
  Changing the protocol changes the protocol id, so the smoke runs are logged separately and never enter the tables of the study.
- **Files.** Outside Colab, downloaded data and intermediate results go to `notebooks/workdir/`, which is git-ignored. Set the `UHCS_WORK` environment variable to use another location.
  - Every finished run is logged to `notebooks/workdir/results/runs.csv` with its full configuration.
  - The tables of a protocol are written to `summary_<protocol id>.md`.
  - Section 10 changes `results/` and the README only when `PUBLISH = True` is set and the study is complete for the current protocol.
- **Pinned inputs.** The annotations are fetched at a fixed commit of `bdecost/uhcs-segment`, and the MicroNet weights at fixed Hugging Face revisions; the weights are checked by SHA-256.
  A weight file that fails the check is deleted and the run stops with an error.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` on an NVIDIA machine | A CPU-only wheel was installed. Uninstall `torch` and `torchvision`, then reinstall them from the PyTorch index for your CUDA version |
| The latest PyTorch offers no wheel for the CUDA version shown by `nvidia-smi` | Either update the NVIDIA driver, or use an older PyTorch release that matches the driver (e.g. `environment.yml` for CUDA 12.4) |
| `CUDA out of memory` | Set `batch_size=4, steps_per_epoch=40` in `PROTOCOL` (same number of training crops). These runs get their own protocol id and are not mixed with runs at batch size 8 |
| The first cell warns that packages come from the user site-packages, or tracebacks point to `AppData\Roaming\Python` | Packages installed with `pip --user` shadow the environment. Run `conda env config vars set PYTHONNOUSERSITE=1 -n uhcs`, reactivate the environment, reinstall the requirements and restart Jupyter (`environment.yml` already sets this) |
| `ModuleNotFoundError: torch` inside Jupyter while it works in the terminal | Jupyter was started from another environment. Start `jupyter lab` from the activated `uhcs` environment |
| Micrograph download fails | Download `micrographs.zip` from [hdl.handle.net/11256/940](https://hdl.handle.net/11256/940), put it in your Downloads folder or in `notebooks/workdir/`, and re-run the data cell. It does not need to be unzipped |
| `pip` aborts with `IncompleteRead` / connection errors | Re-run with `--retries 10 --timeout 60`, or with `-i https://pypi.org/simple` if a mirror is configured |
| `CERTIFICATE_VERIFY_FAILED` on macOS | Run `Install Certificates.command` from the Python folder in `/Applications` |
| A long run stops when the laptop sleeps | Disable sleep while training. Re-running the notebook continues with the unfinished runs |
| The data cell warns that the data fingerprint differs | The micrographs or labels differ from those behind the published results (for example a different annotation commit or a re-encoded image). The runs are still logged, under a different protocol id |
