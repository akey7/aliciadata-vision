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

Set these in your shell, or in a `.env` file at the repository root (never committed) and pass
it to uv with `uv run --env-file .env ...`. All are optional.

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

### 3.1 Source molecule data: ChEBI

The synthetic dataset is built from [ChEBI](https://www.ebi.ac.uk/chebi/) (Chemical Entities
of Biological Interest), a curated database of named small molecules. It was chosen because
its compounds are closer in size and kind to textbook diagrams than drug-discovery databases.
The project uses the **3-star** entries, which ChEBI curators have checked by hand.

- **File:** `chebi_lite_3_stars.sdf.gz` (about 15 MB) from
  <https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/>. The "lite" SDF holds each structure
  (molfile) with its ChEBI ID, name, and star rating. SMILES and InChIKeys are computed from
  the structure with RDKit, so the project does not depend on ChEBI's precomputed values.
- **Where it goes:** `data/raw/chebi/chebi_lite_3_stars.sdf.gz`, the path set in
  `configs/data/*.yaml` (`source.path`, relative to `data/`).
- **License and citation:**
  ChEBI states that its data are available under the Creative Commons Attribution 4.0
  license (CC BY 4.0) and are also governed by EMBL-EBI's terms of use
  (<https://www.ebi.ac.uk/chebi/about>, checked 2026-12-04). Under "To cite ChEBI", the
  page asks for:

  > Malik, A., Arsalan, M., Moreno, C., Mosquera, J., Félix, E., Kizilören, T.,
  > Muthukrishnan, V., Zdrazil, B., Leach, A. R., and O'Boyle, N. M. (2025). ChEBI:
  > re-engineered for a sustainable future. *Nucleic Acids Research*.
  > doi:[10.1093/nar/gkaf1271](https://doi.org/10.1093/nar/gkaf1271)

  The issue is listed elsewhere as volume 54(D1), D1768–D1778 (January 2026); ChEBI's own
  page gives no volume or pages.
  
- **Versioning:** ChEBI publishes a new release every month, and the file in `SDF/` is
  replaced each time. Older releases are kept under
  <https://ftp.ebi.ac.uk/pub/databases/chebi/archive/>. ChEBI publishes no checksums, so the
  project records its own:

  1. Download the file into `data/raw/chebi/`.
  2. Compute its SHA-256 (PowerShell):

     ```powershell
     (Get-FileHash data/raw/chebi/chebi_lite_3_stars.sdf.gz -Algorithm SHA256).Hash.ToLower()
     ```

  3. Put the hash in `source.sha256` and the release (e.g. its date) in `source.release` in
     every data config that uses the file. Once a hash is set, the pipeline refuses any other
     file, so a later re-download cannot silently change the dataset.

- **SDF property names:** each record carries `ChEBI ID`, `ChEBI NAME` and `STAR` (checked
  against the 2026-11-05 file). The configs set `source.id_property: "ChEBI ID"` and
  `source.name_property: "ChEBI NAME"`. If a future release renames them, the loader stops
  and lists the properties that exist.

### Data configs

| Config | Molecules per class | Renders per molecule | Use |
|---|---|---|---|
| `configs/data/default.yaml` (`chebi_v2`) | 2,800 (matching allows 6,353; fewer leave room for 65% aromatic negatives) | 2 (one Kekulé, one circle) | Experiments |
| `configs/data/dev.yaml` (`chebi_v2_dev`) | 500 | 2 (one Kekulé, one circle) | Writing and debugging code; not for results |

Both use data version 2: molecules with 3–40 heavy atoms made only of C, H, N, O, S, P, F,
Cl, Br and I, 65% of negatives with an aromatic ring, and a 70/15/15 scaffold
split. Both use render version 2: both aromatic depiction styles, no stereo (wedge or hash)
bonds, the same fonts, and the same domain randomization. All settings are listed and
validated in `src/aliciadata_vision/data/config.py`. Version 1 outputs (folders
`chebi_v1` and `chebi_v1_dev`) are not reused; the new names write to new folders.

### 3.2 Fonts for rendering

Stage 4 draws atom labels with four font files, placed in `data/raw/fonts/` (the paths in
`render.fonts`). All are free to use:

| File | Font | Source | License |
|---|---|---|---|
| `LiberationSans-Regular.ttf` | Liberation Sans (metric-compatible with Arial) | <https://github.com/liberationfonts/liberation-fonts/releases> (the `liberation-fonts-ttf-*.tar.gz` archive) | SIL Open Font License 1.1 |
| `LiberationSerif-Regular.ttf` | Liberation Serif | same archive | SIL Open Font License 1.1 |
| `DejaVuSans.ttf` | DejaVu Sans | <https://github.com/dejavu-fonts/dejavu-fonts/releases> (the `dejavu-fonts-ttf-*.zip` archive, `ttf/` folder) | Bitstream Vera / DejaVu license (free) |
| `CourierPrime-Regular.ttf` | Courier Prime | <https://github.com/quoteunquoteapps/CourierPrime> (the archive names the regular face `Courier Prime.ttf`; rename it when copying, and skip the Bold and Italic files) | SIL Open Font License 1.1 |

Versions: the latest release of each font archive as of 2026-12-03. The SHA-256 of each
file (below) pins the exact files used.

Fonts are pinned like the ChEBI file. On the first run, each font's `sha256` is `null`, so
the run logs and records the actual hash (in `render_summary.json`, under `fonts`). Copy
each hash into `render.fonts` in both data configs. From then on, a different file is
refused. To print the hashes yourself (PowerShell):

```powershell
Get-ChildItem data/raw/fonts/*.ttf | ForEach-Object { "$($_.Name) $((Get-FileHash $_ -Algorithm SHA256).Hash.ToLower())" }
```

The font files are not committed to the repository; anyone reproducing the dataset downloads
the same files and checks them against the pinned hashes.

### 3.3 Generate the synthetic dataset

Generation runs in stages. Each stage reads a data config and writes under `data/`.

**Stage 1: prepare molecules.** Checks the source file's SHA-256, then sanitizes,
standardizes, filters, labels and deduplicates every ChEBI record:

```bash
uv run python -m aliciadata_vision.data.prepare_molecules --config configs/data/dev.yaml
uv run python -m aliciadata_vision.data.prepare_molecules --config configs/data/default.yaml
```

It writes to `data/interim/<config name>/`:

| File | Contents |
|---|---|
| `molecules.csv` | One row per kept molecule: ChEBI ID and name, canonical SMILES, InChIKey, label, audit label, `quinone_like`, heavy atoms, ring count, six-membered-ring flag, aromatic-ring flag (`has_aromatic_ring`), heteroatom count (`n_heteroatoms`), Murcko scaffold, whether fragments were removed |
| `excluded.csv` | Every dropped record with its reason (parse or sanitize failure, radical, disallowed element, size, duplicate, ...) |
| `summary.json` | Counts by label and exclusion reason, aromaticity-audit disagreements, source checksum, RDKit version |

It refuses to replace existing files unless you add `--overwrite`. After the first run of
`default.yaml`, record the aromaticity-audit count from `summary.json` in
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#3-label-definition).

**Stage 2: sample molecules.** Selects equal numbers of positives and negatives within
each size and ring-count group, taking negatives with an aromatic ring first, then hard
negatives (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#4-synthetic-data-pipeline-planned), step 6).
Needs stage 1's output for the same config:

```bash
uv run python -m aliciadata_vision.data.sample_molecules --config configs/data/dev.yaml
uv run python -m aliciadata_vision.data.sample_molecules --config configs/data/default.yaml
```

It writes to the same folder:

| File | Contents |
|---|---|
| `sampled.csv` | The selected molecules (stage-1 columns plus `stratum`) |
| `sampling_strata.csv` | Per group: molecules available in each class (and aromatic negatives available), how many were sampled, the most aromatic negatives the group can contribute, and how many it contributed |
| `sampling_summary.json` | Molecules per class (and the most matching allows), hard- and aromatic-negative fractions with the feasible aromatic range (`aromatic_negative_fraction_min`/`_max`), the capacity report (`capacity_by_molecules_per_class`), and per class the mean size, ring count, aromatic-ring share, and heteroatom count |

Like stage 1, it refuses to replace existing files unless you add `--overwrite`.

**The aromatic-negative fraction.** Both configs set
`sampling.aromatic_negative_fraction: 0.65` (an exact share, not a minimum); the reasons, and why `default.yaml` uses
2,800 molecules per class, are in
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#4-synthetic-data-pipeline-planned), step 6.
If you change `molecules_per_class` or the fraction, stage 2 stops with the most the strata
allow when the fraction cannot be met; `aromatic_negative_fraction_max` in
`sampling_summary.json` gives the same number for a successful run.

**Heteroatom-matching probes.** `configs/data/probe_heteroatoms_w2.yaml` and
`probe_heteroatoms_w3.yaml` are not datasets: run only stages 1 and 2 with them and read
`capacity_by_molecules_per_class` and the per-class `n_heteroatoms` statistics in their
`sampling_summary.json` (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#4-synthetic-data-pipeline-planned), step 6).

**Stage 3: split molecules.** Assigns each sampled molecule to train, validation or test
(scaffold split by default; see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#4-synthetic-data-pipeline-planned), step 7):

```bash
uv run python -m aliciadata_vision.data.split_molecules --config configs/data/dev.yaml
uv run python -m aliciadata_vision.data.split_molecules --config configs/data/default.yaml
```

It writes to `data/processed/<config name>/`:

| File | Contents |
|---|---|
| `split_manifest.csv` | One row per molecule: IDs, SMILES, label, scaffold, matching group, split group, split, and `subset_rank` (learning-curve order; -1 outside train) |
| `split_summary.json` | Molecules and class counts per split (also for single-ring molecules), group counts, and the leakage checks (all 0) |

It refuses to replace existing files unless you add `--overwrite`.

**Stage 4: render images.** Draws every split molecule as grayscale PNGs with recorded
rendering parameters and ring positions (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#4-synthetic-data-pipeline-planned), steps
8–9, and section 6). Needs stages 2 and 3 for the same config, and the fonts from section
3.2:

```bash
uv run python -m aliciadata_vision.data.render_molecules --config configs/data/dev.yaml
uv run python -m aliciadata_vision.data.render_molecules --config configs/data/default.yaml
```

Before drawing, it re-checks every molecule's label and InChIKey connectivity block with the
installed RDKit and stops if any changed since stages 1–3. Differences only in the InChIKey's
stereo layer are logged and listed in `render_summary.json`. It writes to `data/processed/<config name>/`:

| File | Contents |
|---|---|
| `images/<image_id>.png` | One grayscale image per render, e.g. `CHEBI_15377_r0.png` (no label or split in the name) |
| `image_metadata.csv` | One row per image: molecule metadata (including `has_aromatic_ring`) and split, image seed, every rendering parameter, measured bond length and line width, stereo bonds drawn, ink fraction, ring and circle counts, and ring regions as JSON |
| `render_summary.json` | RDKit and Pillow versions, render config and its hash, font hashes, split-manifest hash, style counts per split and class, per-class depiction statistics, and the split-inheritance checks (all 0) |
| `render_failures.csv` | Molecules that could not be drawn (empty on success; any failure stops the run) |

It refuses to replace existing stage-4 output unless you add `--overwrite`, which deletes the
old images first. It logs the time per image.

### 3.4 Textbook photographs (case study)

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

- John McMurry, *Organic Chemistry*, 6th edition (2003).
- Susan McMurry and John E. McMurry, *Study Guide and Solutions Manual* for *Organic
  Chemistry*, 6th edition (2003).

Because every photo comes from one textbook and its companion manual, both classes share
one drawing convention, typeface, and print process. That removes the risk that a source
book differs by class, but the photo-set results describe one book's style, not printed
diagrams in general.

**How the photos were captured and labeled.**

- **Capture:** Canon PowerShot S95 digital camera, in sunlight through a window. Shadows
  differ between photos and some were taken at an angle, **on purpose**: the set tests
  whether a model trained on clean renders copes with messier real-world photos.
- **Post-processing (by hand, before the photos go into `data/textbook_photos/`):**
  converted to grayscale, so coloured text in the figures cannot be learned as a feature,
  and levels adjusted for consistent contrast. This removes the colour cast of natural
  light. See [SYSTEM_ARCHITECTURE.md, section 6](SYSTEM_ARCHITECTURE.md#6-shared-preprocessing-planned).
- **Cropping:** one molecule per image.
- **Labeling:** by hand, by the project author, using the label definition above. Each
  photo's label is the class folder it was sorted into. One person labeled the set, and no
  second, independent labeling was done.

**Checking the folder.** This command indexes the photos with the rules above and logs the
count per class. It reads only and writes nothing:

```bash
uv run python -m aliciadata_vision.data.photos --config configs/photos/textbook.yaml
```

If anything breaks a rule, it stops with one message that lists every problem:
- unknown or missing class folders;
- stray or nested files;
- unsupported extensions;
- identical photos (same file contents) in two places.

Identical photos are only reported. Deciding which copy and label are right is up to you.

**Update, 2026-12-06 (photo set v2):** one photo was moved from `1_benzene_ring` to
`0_non_benzene_ring` after the error review, so the set is now 199 / 197. See the photo-set
change log in [SYSTEM_ARCHITECTURE.md, section 10](SYSTEM_ARCHITECTURE.md#photo-set-change-log).
The original check, below, describes v1.

The check passed on 2026-12-04 with **396 photos**: 198 in `0_non_benzene_ring` and 198
in `1_benzene_ring`, so the classes are exactly balanced. It found no layout problems and
no identical files.

**Assembling a comparable set.** Photograph diagrams from printed chemistry books with a phone
or camera, crop each to roughly one diagram, convert to grayscale and even out the contrast,
sort them into the two class folders using the label definition above, and aim for a similar
number of images in each class.

**Ground truth and error review.** The class folders are the labels: sorting the photos into
`0_non_benzene_ring/` and `1_benzene_ring/` is the whole labelling step, and evaluation
compares every prediction with them automatically. There is nothing to classify by hand
afterwards. To look at the errors, run the majority vote (section 4, "Majority vote and
contact sheets") and open its contact sheets. Optionally, record why photos were
misclassified in `reviews/<experiment>_vote.csv` at the repository root (create the folder
the first time), with the columns `image_id`, `error_category` (empty, or `caption_text`,
`unusual_depiction`, `label_ambiguous`, `poor_photo_quality`, `other`, `close_up_scale` or
`ring_adjacent_label`) and `notes`; only the photos you annotate need a row. The file is
yours: code only reads it, and re-running the vote with `--overwrite` counts the categories.

For the blog post, the errors of the two full fine-tuning votes (with and without
degradation) are categorized once, in the shared file `reviews/photo_errors.csv`. It lists
every photo that either vote got wrong. Fill in `error_category` (and `notes` if useful)
while looking at the vote contact sheets, then redraw the error-review outputs:

```bash
uv run python -m aliciadata_vision.evaluation.blog_figures --config configs/figures/blog.yaml --only error_review --overwrite
```

This writes `figures_and_tables/fig10_error_categories.png` and
`figures_and_tables/ERROR_REVIEW.md`. Full description:
[SYSTEM_ARCHITECTURE.md, section 10](SYSTEM_ARCHITECTURE.md#10-photo-ground-truth-and-error-review).

---

## 4. Running experiments (planned)

Every run is defined by a YAML config in `configs/`. Runs write their outputs to a run
directory under `output/`.

### Shortcut-cue baselines (no training needed)

Measures how well drawing properties alone (atom-label count, circles, aromatic rings,
ink, scale) predict the label, fitted on train and scored on validation (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#9-evaluation-planned)). Needs stage 4's
`image_metadata.csv` for the same data config. Heteroatom counts inside and outside rings
are derived from its `smiles` column at run time, so nothing needs re-rendering:

```bash
uv run python -m aliciadata_vision.evaluation.cue_baselines --config configs/data/default.yaml
```

It writes `output/cue_baselines/<config name>/cue_baselines.csv` (one row per subset and
baseline) and `cue_baselines.json` (the pre-declared primary result, all results, and
provenance). It refuses to replace earlier results unless you add `--overwrite`;
`--n-bootstrap` sets the bootstrap replicates (default 1000).

### Classical baselines

Fits the dummy, logistic-regression, and gradient-boosting baselines on the synthetic
train split. Each one's hyperparameters are chosen on validation (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#7-models-planned), section 7). Needs the
rendered dataset named by the experiment config's `data_config`:

```bash
uv run python -m aliciadata_vision.training.fit_baselines --config configs/experiment/baselines.yaml
```

It writes `output/baselines/<experiment name>/`:
- `grid_scores.csv`: validation scores of every grid point;
- `val_predictions.csv`: the selected models' validation predictions;
- `models/`: the fitted models;
- `summary.json`: the selections and provenance.

It never reads the test split or the photos; those are scored later by the evaluation
script. It refuses to replace earlier results unless you add `--overwrite`. Preprocessing
and HOG over about 9,500 images take a few minutes on CPU, and gradient boosting on 6,084
HOG features takes several more.

### Evaluating the baselines on the test split and the photos

Run this once, after the baselines are fitted. It scores the frozen models on the
synthetic test split and the textbook photos (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#9-evaluation-planned), section 9):

```bash
uv run python -m aliciadata_vision.evaluation.evaluate --experiment configs/experiment/baselines.yaml --photos configs/photos/textbook.yaml
```

It writes `output/evaluation/<experiment name>/`:
- `predictions_test.csv` and `predictions_photos.csv`: per-image predictions;
- `metrics.csv`: metrics with 95% bootstrap CIs, per model and slice;
- `comparisons.csv`: pairwise McNemar and paired-bootstrap tests;
- `calibration.csv`;
- `gap.csv`: the synthetic-to-real gap;
- `photo_index.csv`;
- `summary.json`.

It also appends one row per model to `output/evaluation/photo_evaluations.csv`, a log of
every photo evaluation. It refuses to replace earlier results unless you add
`--overwrite`. `--n-bootstrap` sets the resamples (default 2000). It stops if the image
metadata changed after the baselines were fitted; refit them first in that case.

### Small CNN (stage D1)

Trains the small CNN from scratch, once per seed (5 seeds), on the synthetic train split,
with early stopping on validation. It uses the GPU if one is available (CUDA, then MPS,
then CPU). There is one config per depiction-style condition (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#8-training-planned), section 8). Mixed is
the primary condition:

```bash
uv run python -m aliciadata_vision.training.train --config configs/experiment/small_cnn_mixed.yaml
uv run python -m aliciadata_vision.training.train --config configs/experiment/small_cnn_kekule.yaml
uv run python -m aliciadata_vision.training.train --config configs/experiment/small_cnn_circle.yaml
```

Each seed writes `output/runs/<experiment name>/seed_<seed>/`:
- `metrics.csv`: one row per epoch;
- `val_predictions.csv`;
- `checkpoints/best.pt` and `checkpoints/last.pt`;
- `config.resolved.yaml`, `environment.json` and `summary.json`.

Add `--seed N` (repeatable) to train only some seeds. It refuses to replace an existing run
unless you add `--overwrite`. It never reads the test split or the photos. If DataLoader
workers cause trouble on Windows, set `training.num_workers: 0` in the config.

Then score every seed once on the test split and the photos, with the baselines alongside
(needed for the pre-declared primary comparison of the mixed condition):

```bash
uv run python -m aliciadata_vision.evaluation.evaluate --experiment configs/experiment/small_cnn_mixed.yaml --photos configs/photos/textbook.yaml --baselines configs/experiment/baselines.yaml
```

This writes the same files as the baseline evaluation, under
`output/evaluation/<experiment name>/`, plus:
- `seed_summary.csv`: mean ± SD over seeds;
- `primary.json`: the primary comparison (mixed condition only).

The Kekulé-only and circle-only ablations are evaluated the same way with their own
configs. All three conditions are reported, whatever the results.

For networks, the prediction tables also hold each image's raw `logit`, and ROC-AUC /
PR-AUC are computed from it. An evaluation written before this change has no `logit`
column: re-run it with `--overwrite`.

Optionally, compare simple image statistics (grey level, dark-pixel fraction) of the
preprocessed test images and photos with each image's seed-averaged logit. This is a
descriptive diagnostic that reads an existing evaluation and changes no model:

```bash
uv run python -m aliciadata_vision.evaluation.photo_diagnostics --experiment configs/experiment/small_cnn_mixed.yaml --photos configs/photos/textbook.yaml
```

It writes `output/evaluation/<experiment name>/diagnostics/` (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#9-evaluation-planned), "Logits and the
photo diagnostic"). Add `--overwrite` to replace earlier diagnostics.

### ResNet-18 transfer learning (stage D2)

Four regimes of ImageNet-pretrained ResNet-18: frozen backbone + linear head, partial
fine-tuning, full fine-tuning, and random initialization (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#7-models-planned), "Transfer learning").
The first pretrained run downloads torchvision's ImageNet weights (about 45 MB) into
torchvision's cache (`TORCH_HOME`, by default `~/.cache/torch`); later runs and evaluation
reuse it. Train each regime (5 seeds each):

```bash
uv run python -m aliciadata_vision.training.train --config configs/experiment/resnet18_frozen_mixed.yaml
uv run python -m aliciadata_vision.training.train --config configs/experiment/resnet18_partial_mixed.yaml
uv run python -m aliciadata_vision.training.train --config configs/experiment/resnet18_full_mixed.yaml
uv run python -m aliciadata_vision.training.train --config configs/experiment/resnet18_scratch_mixed.yaml
```

Then evaluate each one with the baselines alongside, for example:

```bash
uv run python -m aliciadata_vision.evaluation.evaluate --experiment configs/experiment/resnet18_full_mixed.yaml --photos configs/photos/textbook.yaml --baselines configs/experiment/baselines.yaml
```

All four regimes are reported, whatever the results.

### Majority vote and contact sheets (stage E)

Combine an evaluated experiment's seeds (an odd number) by majority vote, score the vote
against the photo class folders, and draw contact sheets of the photos per outcome. This
reads an existing evaluation and chooses nothing. Run it for every ResNet-18 regime, so
the ensemble result of one regime is not reported in isolation:

```bash
uv run python -m aliciadata_vision.evaluation.majority_vote --experiment configs/experiment/resnet18_frozen_mixed.yaml --photos configs/photos/textbook.yaml
uv run python -m aliciadata_vision.evaluation.majority_vote --experiment configs/experiment/resnet18_partial_mixed.yaml --photos configs/photos/textbook.yaml
uv run python -m aliciadata_vision.evaluation.majority_vote --experiment configs/experiment/resnet18_full_mixed.yaml --photos configs/photos/textbook.yaml
uv run python -m aliciadata_vision.evaluation.majority_vote --experiment configs/experiment/resnet18_scratch_mixed.yaml --photos configs/photos/textbook.yaml
```

Each writes `output/evaluation/<experiment name>/vote/`: per-image votes, metrics with
CIs, paired comparisons with each seed (and the baselines, if they were evaluated
alongside), the synthetic-to-real gap, and `contact_sheets/` (every false positive and
false negative, plus a seeded random sample of 48 correct photos per class;
`--sample-correct` changes the sample size). Add `--overwrite` to replace earlier outputs,
for example after writing a review file.

### Photo-like degradation (stage F1)

ResNet-18 full fine-tuning trained with photo-like degradation of the training images
(`configs/augment/photo_degradation.yaml`; see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#8-training-planned), "Photo-like
degradation"). The degradation runs on the training device through
[Kornia](https://kornia.readthedocs.io/), a project dependency installed by `uv sync`. The
config also sets `cache_images: true`: every training and validation image is prepared once
and kept in memory (about 0.5 GB of RAM for `chebi_v2`), so later epochs read no files.

```bash
uv run python -m aliciadata_vision.training.train --config configs/experiment/resnet18_full_mixed_degrade.yaml
uv run python -m aliciadata_vision.evaluation.evaluate --experiment configs/experiment/resnet18_full_mixed_degrade.yaml --photos configs/photos/textbook.yaml --baselines configs/experiment/baselines.yaml
uv run python -m aliciadata_vision.evaluation.majority_vote --experiment configs/experiment/resnet18_full_mixed_degrade.yaml --photos configs/photos/textbook.yaml
```

The evaluation writes the pre-declared primary comparison to `primary.json`: photo balanced
accuracy averaged over seeds, degradation on minus off. For that, it also scores the
checkpoints of `resnet18_full_mixed` (degradation off), which must already exist in
`output/runs/`.

### Grad-CAM interpretability (stage F3)

Explain ResNet-18 full fine-tuning with degradation off and on, all seeds (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#9-evaluation-planned), "Interpretability").
Both experiments must already be trained, evaluated, and majority-voted:

```bash
uv run python -m aliciadata_vision.evaluation.attribution --config configs/attribution/gradcam_full_degradation.yaml --photos configs/photos/textbook.yaml
```

This writes `output/attribution/gradcam_full_degradation/`:
- ring-localization scores on the synthetic test positives;
- the pre-declared primary comparison (`primary.json`);
- the randomization sanity check;
- photo `edge_mass` per vote outcome (`summary_photos.csv`);
- contact sheets with Grad-CAM overlays, for test positives and for photos per vote outcome.

### Robustness to test-time corruptions (stage F2)

Scores the six trained regimes on the synthetic test split, clean and under 14 corruptions
at several severities, without retraining (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#9-evaluation-planned), "Robustness to
test-time corruptions"). Every experiment in the config must already be trained. Their
photo evaluations are read, if present, for an exploratory comparison; the photos
themselves are not used.

```bash
uv run python -m aliciadata_vision.evaluation.robustness --config configs/robustness/corruptions_v1.yaml
```

This writes `output/robustness/corruptions_v1/`:
- the conditions and the images each keeps (`conditions.csv`);
- per-seed metrics (`metrics.csv`) and degradation curves (`curves.csv`);
- robustness per kind and per scope (`robustness_summary.csv`);
- the pre-declared primary comparison (`primary.json`);
- the exploratory comparison with photo accuracy (`photo_relation.csv`,
  `photo_correlation.csv`);
- every logit (`logits.npz`);
- example figures of the corruptions (`examples/`).

It scores about 30 networks on 1,680 images under 63 conditions, roughly 3 million
forward passes: expect tens of minutes on a GPU. It refuses to replace earlier results
unless you add `--overwrite`.

### Learning curves (stage F4)

Trains three ResNet-18 regimes (pretrained full fine-tuning, from scratch, pretrained with
photo-like degradation) on 50, 100, 250, 500 and 1,000 training molecules per class (see
[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md#9-evaluation-planned), "Learning curves").
The full-data point of each curve is the existing experiment (`resnet18_full_mixed`,
`resnet18_scratch_mixed`, `resnet18_full_mixed_degrade`), so it must already be trained and
evaluated on the current photo set.

1. Train and evaluate each of the 15 configs in `configs/experiment/learning_curve/`. For
   one config:

   ```bash
   uv run python -m aliciadata_vision.training.train --config configs/experiment/learning_curve/resnet18_full_mixed_n0050.yaml
   uv run python -m aliciadata_vision.evaluation.evaluate --experiment configs/experiment/learning_curve/resnet18_full_mixed_n0050.yaml --photos configs/photos/textbook.yaml
   ```

   All of them, in PowerShell:

   ```powershell
   Get-ChildItem configs/experiment/learning_curve/*.yaml | ForEach-Object {
       uv run python -m aliciadata_vision.training.train --config $_.FullName
       if ($LASTEXITCODE -ne 0) { throw "training failed: $($_.Name)" }
       uv run python -m aliciadata_vision.evaluation.evaluate --experiment $_.FullName --photos configs/photos/textbook.yaml
       if ($LASTEXITCODE -ne 0) { throw "evaluation failed: $($_.Name)" }
   }
   ```

2. Summarize the curves:

   ```bash
   uv run python -m aliciadata_vision.evaluation.learning_curves --config configs/learning_curve/resnet18_v1.yaml
   ```

This writes `output/learning_curves/resnet18_v1/`:
- per point and dataset: seed-mean balanced accuracy with CI, SD, ROC-AUC (`points.csv`);
- the synthetic-to-real gap per point (`gap.csv`);
- exploratory regime differences per size (`differences.csv`);
- training length per point and seed (`training.csv`);
- the pre-declared primary comparison (`primary.json`) and a figure
  (`learning_curves.png`).

Cost: 75 training runs (15 configs x 5 seeds). With the per-epoch step floor, each costs
about as much as a full-data run of its regime. The summary step refuses to replace earlier
results unless you add `--overwrite`.

### Figures for the blog post

The script `src/aliciadata_vision/evaluation/blog_figures.py` draws the figures for the
"Methods and Results" post from results that already exist. It trains and scores nothing;
it reads `output/` and a few synthetic renders under `data/`. It needs the outputs of every
stage above: the evaluations, majority votes, learning curves, Grad-CAM, and robustness.
It writes to `figures_and_tables/`, the folder that is committed to the repository, not to
`output/`. The labels, the experiments drawn, and the random seed for the examples are set
in `configs/figures/blog.yaml`.

```bash
uv run python -m aliciadata_vision.evaluation.blog_figures --config configs/figures/blog.yaml
```

This writes `fig01_*.png` to `fig09_*.png` and `FIGURES.md`, plus the error-review outputs
(`fig10_error_categories.png`, `ERROR_REVIEW.md`; section 3.4) from `reviews/photo_errors.csv`. `FIGURES.md` lists each
figure, what it shows, and the files it was drawn from. No figure shows a textbook
photograph. The photo results appear only as numbers, because publishing the photos is a
copyright decision. Figure 2 runs the stage F1 degradation on the CPU, so the `kornia`
dependency of training is needed.

Existing figures are not replaced unless you add `--overwrite`. To redraw some figures
only, add, for example, `--only gap learning_curves`. `FIGURES.md` is rewritten only when
every figure is drawn.

### Outputs

Each run directory will contain the resolved config, an environment summary (Python, torch,
torchvision, device), the git commit, the seed, metrics, checkpoints, and figures. Photo-set
evaluation also writes a per-image predictions table, scored against the photo class
folders; the majority vote adds contact sheets of the errors, and stage F3 draws them again
with Grad-CAM overlays. See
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
