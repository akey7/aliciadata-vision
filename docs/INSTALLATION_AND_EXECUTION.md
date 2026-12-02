# Installation and Execution

This guide covers installing the environment, obtaining the data, and running the pipeline.
Sections marked **(planned)** describe code that is not written yet; their commands are
placeholders and will change.

All commands are run from the repository root. Every Python command goes through `uv run`.

---

## 1. Requirements

| Item | Version / notes |
|---|---|
| Python | 3.13.x (installed by `uv`; see `.python-version`) |
| PyTorch | 2.14.x (`torch>=2.14,<2.15`) |
| torchvision | 0.29.x, paired with torch 2.14 |
| Package manager | [`uv`](https://docs.astral.sh/uv/) (the only supported installer) |
| GPU (optional) | NVIDIA GPU with a driver that supports CUDA 13.0 or later (check `nvidia-smi`). Apple Silicon (MPS) and CPU-only machines are also supported. |

### Where PyTorch comes from

`pyproject.toml` selects the PyTorch wheels per platform (`[tool.uv.sources]`):

| Platform | Wheels | Why |
|---|---|---|
| Windows | CUDA 13.0 (`cu130` index) | PyPI only has CPU-only torch for Windows |
| Linux | CPU (`cpu` index) | Keeps CI fast; **a Linux machine with a GPU also gets CPU wheels** unless this is changed |
| macOS | PyPI default | Includes MPS support |

---

## 2. Install

1. Install `uv` by following the [official instructions](https://docs.astral.sh/uv/getting-started/installation/).
2. Install Python and the project environment:

   ```bash
   uv python install 3.13
   uv sync
   ```

   `uv sync` creates `.venv/` and installs the exact versions in `uv.lock`, including the
   development tools (pytest, Ruff, mypy, ipykernel).

3. Check that PyTorch sees your accelerator:

   ```bash
   uv run python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
   ```

   On Windows with an NVIDIA GPU, the torch version should end in `+cu130` and the last value
   should be `True`.

### Optional environment variables

Set these in a `.env` file at the repository root (never committed) or in your shell. All are
optional.

| Variable | Purpose |
|---|---|
| `ALICIADATA_VISION_DATA_DIR` | Use a different `data/` root |
| `ALICIADATA_VISION_OUTPUT_DIR` | Use a different `output/` root |
| `WANDB_API_KEY` | Only if Weights & Biases tracking is enabled in a config |
| `HF_TOKEN` | Only if pulling gated pretrained weights from Hugging Face |

### Notebooks

Notebooks are run in VS Code's Jupyter extension. Open a notebook in `notebooks/`, choose
**Select Kernel → Python Environments**, and pick `.venv` in this repository
(`.venv\Scripts\python.exe` on Windows, `.venv/bin/python` elsewhere).

---

## 3. Data

`data/` and `output/` are not in version control. You create their contents by running the
scripts below (or by placing the photographs yourself).

```
data/
├── raw/              # source molecule records
├── interim/          # intermediate files (cleaned, deduplicated molecules)
├── processed/        # rendered images, per-image metadata, split manifests
└── textbook_photos/  # case-study photographs (you supply these)
```

### 3.1 Source molecule data (planned)

<!-- TODO(human): name the molecule source, its license, and how to download or retrieve it. -->

- **Source:** _to be decided_
- **License:** _to be added_
- **Retrieval steps:** _to be added_
- **Where it goes:** `data/raw/`

### 3.2 Generate the synthetic dataset (planned)

This step will label molecules with RDKit, deduplicate them, split them (random or scaffold),
and render the images with recorded rendering parameters.

```bash
# Placeholder: command and config path will be confirmed when the code exists.
uv run python -m aliciadata_vision.data.generate --config configs/data/default.yaml
```

### 3.3 Textbook photographs (case study)

The photographs are used only for evaluation. They are **probably not redistributable**,
because the textbook content is under copyright, so they are not in this repository and should
not be published. To reproduce the case study, assemble a comparable set as described below.

**Folder and file layout.** The label of each photo comes **only from its class folder**:

```
data/textbook_photos/
├── 0_non_benzene_ring/    # label 0: diagram contains no benzene ring
│   ├── non_benzene_ring.0015.jpg
│   └── ...
└── 1_benzene_ring/        # label 1: diagram contains a benzene ring (incl. substituted/fused)
    ├── benzene_ring_0060.jpg
    └── ...
```

Rules the loader enforces:

- Each class folder is named `<integer label>_<class name>`, and the mapping must match the
  label mapping in the config.
- Images sit directly inside a class folder: no images at the top level and no nested
  subfolders.
- Accepted extensions are configured (for example `.jpg`, `.jpeg`, `.png`, any case). Hidden
  files such as `.DS_Store` are ignored.
- Filenames are free-form. They are **not** used for labels, so separator differences
  (`benzene_ring_0060` vs `non_benzene_ring.0015`) don't matter.

**What counts as a benzene ring.** Photos are labeled with the same definition as the
synthetic data; see "Label definition" in
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#3-label-definition).

**Source textbooks.** The photos come from the following books. There is no per-photo source
information; this is one list for the whole set.

<!-- TODO(human): list the source textbooks (title, author, edition, year). -->
- _to be added_

**How the photos were captured and labeled.**

<!-- TODO(human): describe the capture device, lighting, cropping, and how labels were assigned and checked. -->
- Capture: _to be added_
- Labeling: _to be added_

**Assembling a comparable set.** Photograph diagrams from printed chemistry books with a phone
or camera, crop each to roughly one diagram, sort them into the two class folders using the
label definition above, and aim for a similar number of images in each class.

---

## 4. Running experiments (planned)

Every run is defined by a YAML config in `configs/`. Runs write their outputs to a run
directory under `output/`.

```bash
# Placeholders: commands and config paths will be confirmed when the code exists.
uv run python -m aliciadata_vision.training.train --config configs/experiment/<name>.yaml
uv run python -m aliciadata_vision.evaluation.evaluate --config configs/experiment/<name>.yaml
```

<!-- TODO: list the experiment configs (baselines, transfer learning, learning curves, robustness, interpretability, photo case study) once they exist. -->

### Outputs

Each run directory will contain the resolved config, an environment summary (Python, torch,
torchvision, device), the git commit, the seed, metrics, checkpoints, and figures. Photo-set
evaluation also writes a per-image predictions table, attribution overlays, and a review sheet
for the human review. See
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#12-run-directory-layout) for the layout.

---

## 5. Tests and checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -m "not slow"   # fast suite (what CI runs)
uv run pytest                 # everything, including slow tests
uv run pytest --cov           # with coverage
```

Tests never read or write the real `data/` or `output/` directories; they create small
stand-in data in temporary folders.

CI (`.github/workflows/ci.yml`) runs the fast suite on Ubuntu with CPU-only PyTorch on every
pull request and on pushes to `main` and `develop`.

---

## 6. Managing dependencies

Use `uv` only:

```bash
uv add <package>          # runtime dependency
uv add --dev <package>    # development tool
uv remove <package>
```

Commit `pyproject.toml` and `uv.lock` together. On another machine, `uv sync` reproduces the
environment exactly.
