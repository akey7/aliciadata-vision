# System Architecture

How the parts of AliciaData Vision fit together. Most of the code is not written yet. This
document records the intended design, and sections marked **(planned)** will be updated as
the code lands. It describes methods only; results belong in the blog article linked from the
README.

---

## 1. Overview

The project trains image classifiers on **synthetic** molecular diagrams rendered with RDKit
and evaluates them on **real** photographs of diagrams in textbooks. The two data sources
share one preprocessing pipeline at inference time, and are otherwise kept apart.

```mermaid
flowchart LR
    subgraph synthetic["Synthetic data (RDKit)"]
        A[Source molecules<br/>data/raw] --> B[Parse, sanitize,<br/>largest fragment,<br/>label with SMARTS]
        B --> C[Deduplicate<br/>by InChIKey]
        C --> D[Split by molecule<br/>random or scaffold]
        D --> E[Render images<br/>+ per-image metadata]
    end

    subgraph photos["Textbook photographs"]
        P[data/textbook_photos/<br/>class folders] --> Q[Index and validate<br/>labels from folders]
    end

    E --> F[Shared preprocessing<br/>EXIF fix, grayscale,<br/>resize + pad]
    Q --> F

    F --> G[Models<br/>baselines, CNN,<br/>pretrained backbones]
    G --> H[Training<br/>synthetic train/val only]
    H --> I[Evaluation]

    I --> J[Synthetic test:<br/>metrics, robustness,<br/>localization scores]
    I --> K[Photos:<br/>metrics with CIs,<br/>predictions, overlays,<br/>review sheet]
    K --> L[Human review<br/>review file owned<br/>by the human]
```

The photographs are never used for training, model selection, early stopping, threshold
tuning, or augmentation tuning. Models are frozen before they see the photos.

---

## 2. Package layout

```
src/aliciadata_vision/
├── data/         # molecule labeling, deduplication, splitting, rendering, photo loader
├── models/       # baselines and deep architectures
├── training/     # training loop, validation, checkpointing
├── evaluation/   # metrics, robustness, interpretability, review outputs
└── utils/        # device selection, seeding, paths, config loading, logging
```

Entry points run as modules, for example
`uv run python -m aliciadata_vision.<subpackage>.<module> --config <path>`.

---

## 3. Label definition

The positive class means **"the diagram contains a benzene ring."** The same definition
applies to synthetic images (computed by code) and to photographs (assigned by the human).

### In plain language (used for labeling photos)

A diagram is **positive (label 1)** if it contains at least one ring of **six carbon atoms**
that is aromatic: drawn with alternating single and double bonds, or with a circle inside the
hexagon.

- Substituents on the ring are allowed (toluene, phenol, aspirin are positive).
- The ring may be fused to other rings (naphthalene, indole are positive).
- A six-membered aromatic ring that contains any non-carbon atom does **not** count
  (pyridine, pyrimidine are negative unless another ring qualifies).
- Five-membered aromatic rings do not count (thiophene, furan, pyrrole are negative).
- Saturated or partially saturated six-carbon rings do not count (cyclohexane, cyclohexene,
  cyclohexadiene are negative).
- Quinones do not count: a six-carbon ring with two double bonds in the ring and two C=O
  outside it (1,4-benzoquinone) is negative. Other rings in the same molecule still count, so
  anthraquinone is positive because of its two outer benzene rings.
- Charges or unpaired-electron dots elsewhere in the molecule do not change the label
  (phenoxide and benzoate are positive). A charge on a ring atom that breaks the ring's
  aromaticity does (the arenium ion is negative).
- In fused ring systems, label what is drawn: if a six-carbon ring reads as a benzene ring to
  a chemist, it counts.

Otherwise the diagram is **negative (label 0)**.

### In code (synthetic data) (planned)

- The label is an explicit, versioned **SMARTS** query run with RDKit on the source molecule
  (never on the image), after sanitization and aromaticity perception with **RDKit's default
  aromaticity model**.
- Default query: `c1ccccc1` (six aromatic carbons in a ring).
- Before labeling, multi-fragment records (salts, mixtures) are reduced to their **largest
  fragment** (RDKit `LargestFragmentChooser`, which picks by atom count), so counterions are
  neither labeled nor drawn. In a mixture, the larger component decides the label, even if
  the smaller one contains a benzene ring.
- **`quinone_like`** (metadata, not a label) is true if any ring has six carbons, is not
  itself aromatic, has at least two unsaturated ring bonds (double bonds, or aromatic bonds
  shared with a fused ring), and has at least one exocyclic double bond. This covers
  1,4- and 1,2-benzoquinone, cyclohexadienones, naphthoquinones and anthraquinone, and
  excludes cyclohexenone and cyclohexanone.
- Molecules with **radical electrons** are excluded and logged.
- Molecules that fail to parse or sanitize are excluded and logged with a reason.
- **Aromaticity audit:** each molecule is also labeled with RDKit's *simple* aromaticity
  model, which judges each five- or six-membered ring on its own. Every molecule where the
  two models disagree is logged and counted. The default-model label is used. On the
  2026-11-05 ChEBI file, **1 of 22,138** kept molecules showed a disagreement; it is **kept**
  under its default-model label (decided 2026-12-03). The label definition is therefore
  essentially independent of the aromaticity model for this source.
- The query, the **data-version identifier**, and the RDKit version used are recorded with
  every generated dataset, because aromaticity perception can change between RDKit releases.
  Changing the labeling or splitting logic bumps the data version.

Decisions in this section and the edge-case table below form **data version 1**.

### Edge cases

| Case | Example | Decision | Status |
|---|---|---|---|
| Fused benzenoid systems | naphthalene, anthracene, indole, quinoline | Positive (contains a benzene ring) | Decided |
| Six-membered heteroaromatics | pyridine, pyrimidine | Negative | Decided |
| Five-membered heteroaromatics | thiophene, furan, pyrrole | Negative | Decided |
| Saturated / partially saturated rings | cyclohexane, cyclohexene, 1,3-cyclohexadiene | Negative | Decided |
| Kekulé vs aromatic SMILES input | `C1=CC=CC=C1` vs `c1ccccc1` | Same label after aromaticity perception | Decided |
| Charge on a substituent | phenoxide, benzoate, anilinium | Positive (the benzene ring is intact) | Decided |
| Charge on a ring atom that breaks aromaticity | arenium (cyclohexadienyl) cation | Negative (not aromatic; RDKit agrees) | Decided |
| Salts and mixtures | `[Na+].[O-]C(=O)c1ccccc1` | Keep the largest fragment, then label it; counterions are not rendered | Decided |
| Radical species | benzyl radical | Excluded from the dataset and logged (RDKit draws radicals inconsistently) | Decided |
| Quinones and other non-aromatic six-carbon rings with double bonds | 1,4-benzoquinone, cyclohexadienones | Negative; flagged `quinone_like` in metadata as hard negatives | Decided |
| Quinone fused to benzene rings | anthraquinone | Positive (the outer rings are benzene rings) | Decided |
| Six-carbon rings aromatic only within a larger fused system | rare; found by the audit | RDKit default model decides; disagreements with the simple model are logged and counted (1 found in ChEBI; kept) | Decided |

Every decided case gets a unit test.

---

## 4. Synthetic data pipeline (planned)

1. **Load** source molecule records from `data/raw/`: ChEBI 3-star entries
   (`chebi_lite_3_stars.sdf.gz`), checked against the SHA-256 recorded in the config.
   SMILES and InChIKeys are computed with RDKit from each structure.
2. **Parse and sanitize** with RDKit; log and drop failures.
3. **Standardize:** keep the largest fragment; exclude and log molecules with radical
   electrons.
4. **Label** with the SMARTS query (default aromaticity model), run the aromaticity audit
   against the simple model, and set the `quinone_like` flag.
5. **Deduplicate** *before* splitting, by the first block of the InChIKey (atom
   connectivity) by default. Stereoisomers render as near-identical diagrams, so they are
   merged rather than allowed into different splits (`filters.dedupe_key:
   inchikey_connectivity`; `inchikey` keeps them separate). The same key also merges
   charged and neutral forms (ChEBI lists benzoic acid and benzoate separately). The kept
   record is the one with the smallest absolute net charge, so neutral forms are preferred
   because they are the usual textbook depiction; ties go to the first in source order. If
   molecules sharing a key had different labels, all of them would be dropped.

   *Stage 1 (steps 1–5) is implemented in `aliciadata_vision.data.prepare_molecules`.*

   On the 2026-11-05 ChEBI file, stage 1 keeps 22,138 of 52,971 records: 9,498 positives
   and 12,640 negatives. That is fewer than 10,000 positives, so the dataset is not sized
   to a fixed number (see step 6).
6. **Sample** a class-balanced, confound-matched subset. Molecules are grouped into strata
   by heavy-atom count (bins of `sampling.heavy_atom_bin_width`) and ring count (capped at
   `sampling.ring_count_cap`, so rare many-ring molecules share one group). Within every
   stratum, equal numbers of positives and negatives are drawn, so size and ring count
   cannot separate the classes. Each stratum contributes in proportion to its capacity
   (the smaller of its two class counts). Within a stratum, negatives with a six-membered
   ring are taken first, up to `sampling.min_hard_negative_fraction`; the run fails if that
   minimum cannot be met overall. `molecules_per_class: max` (the default config) takes
   every matched pair available; an integer takes fewer. Chosen to stay with ChEBI only:
   adding ChEMBL mainly for positives would make "source database" correlate with the
   label.

   *Stage 2 is implemented in `aliciadata_vision.data.sample_molecules`.*
   On the 2026-11-05 ChEBI file (`default.yaml`, seed 20261203), matching allows **6,353
   molecules per class** (12,706 total) from 29 of 43 strata. Matching worked as intended:
   mean heavy atoms 22.75 (negatives) vs 22.81 (positives), mean rings 2.65 vs 2.66.
   79.6% of sampled negatives have a six-membered ring (minimum 30%), and 200 are
   `quinone_like`. Because positives all contain a six-membered ring, the remaining 20% of
   negatives (no six-membered ring) are the one subgroup a "has a hexagon" shortcut would
   still classify correctly; results should be reported for that subgroup separately.
7. **Split** at the molecule level, so all renderings of one molecule land in the same split
   (70/15/15 by default):
   - `scaffold` (**default; used for the main results**): molecules sharing a Bemis–Murcko
     scaffold form one group, and whole groups go to one split, so test molecules have ring
     systems never seen in training. Acyclic molecules have an empty scaffold; each is its
     own group, since it has no ring system that could leak. **Molecules with exactly one
     ring** (scaffold = benzene, cyclohexane, pyridine, ...) are also each their own group
     (`split.single_ring_scaffolds: per_molecule`, the default). A one-ring scaffold is just
     the ring itself, which for benzene *is* the label. With strict grouping, the benzene
     scaffold was the largest group (1,784 molecules, 40% of training positives) and all
     of it landed in training, leaving validation and test with no simple substituted
     benzenes, the most common positive in textbooks. The rule applies to both classes, so
     it stays symmetric. Cost: close single-ring analogues (toluene, ethylbenzene) can fall
     in different splits, which makes single-ring cases somewhat easier; report results for
     single-ring and multi-ring molecules separately. The strict variant
     (`single_ring_scaffolds: group`) is kept as an ablation. Groups are assigned greedily,
     largest first, to the split where they overshoot the per-class targets least, which
     keeps every split close to 70/15/15 and to 50/50 classes.
   - `random` (comparison): each class is shuffled and cut at the target fractions.

   A benzene ring is always part of a molecule's Murcko scaffold, so every scaffold group
   is single-class. For multi-ring molecules, a scaffold split therefore asks the model to
   recognize benzene rings in ring systems it has never seen, rather than to recall
   familiar scaffolds.

   The manifest (`data/processed/<name>/split_manifest.csv`) lists every molecule with its
   split and group, and is checked on write: no molecule or InChIKey twice, and no group in
   more than one split.

   **Learning curves** use nested subsets of the training split. Each training molecule has
   a seeded random `subset_rank` per class; the subset of size *n* is the molecules with
   rank below *n*, so each smaller subset is contained in every larger one. Validation and
   test sets stay the same for every point. Planned sizes per class: 50, 100, 250, 500,
   1,000, 2,000, 4,000, and all (about 4,447 with 6,353 per class). These sizes will live
   in the experiment configs.

   *Stage 3 is implemented in `aliciadata_vision.data.split_molecules`.*
8. **Render** each molecule one or more times with seeded, recorded rendering parameters:
   aromatic depiction (circle vs Kekulé), font, line width, padding, canvas size, atom-label
   conventions, coordinate seed, and optional domain randomization.
9. **Write metadata** for every image: molecule ID, SMILES, label, `quinone_like` flag,
   rendering parameters, atom count, ring counts, scaffold, and the 2D atom coordinates
   needed for ring masks.

Generation is deterministic given its config and seed. Each dataset also records its data
version, the SMARTS query, the RDKit version, and a log of excluded molecules with reasons
(parse/sanitize failure, radical) and the aromaticity-audit disagreements.

---

## 5. Photo data pipeline (planned)

The photo loader walks `data/textbook_photos/` and builds an in-memory pandas DataFrame with
at least `image_id`, `file_path`, `label`, and `class_name`. `image_id` is the path relative
to `data/textbook_photos/`. No manifest file is written to `data/`.

Validation (the loader fails loudly on any violation):

- Class folders must match `<int>_<class_name>` and map to a label in the config. Class
  folder names are taken from config, not hard-coded.
- Labels come **only** from the folder, never the filename. (`benzene_ring` is a substring of
  `non_benzene_ring`, so filename matching would mislabel photos.)
- No images outside class folders, no nested subfolders, no duplicate image IDs.
- Only configured image extensions (case-insensitive); hidden files are ignored.
- A class-balance report is logged.

Photos carry no per-photo metadata beyond the label. The textbook sources are one list for
the whole set, kept in the docs and shown in the review sheet header.

---

## 6. Shared preprocessing (planned)

Synthetic and photo images go through the same deterministic, config-driven steps at
inference:

1. EXIF orientation fix (`PIL.ImageOps.exif_transpose`)
2. Grayscale conversion
3. Optional contrast normalization or binarization
4. Aspect-preserving resize with padding
5. Grayscale → 3 channels and backbone-specific normalization for pretrained models

Any photo-only step (such as cropping or deskewing) is a documented, config-gated option and
is reported as part of the method.

Training-time augmentation is separate from preprocessing and is switchable per family so
each can be ablated:

- **Domain randomization** (at render time): fonts, line widths, bond styles, aromatic
  depiction, atom labels, canvas size, margins.
- **Photo-realistic degradation** (at training time): paper texture and tint, uneven lighting,
  perspective warp, blur, sensor noise, JPEG compression, halftone, bleed-through,
  distractor text.

<!-- TODO(human): state how augmentation parameters were justified (physics of printing/photography, or a set-aside "look but don't score" photo subset). -->

---

## 7. Models (planned)

- **Baselines:** majority/stratified dummy classifier; logistic regression or gradient
  boosting on HOG or downsampled pixels; a small CNN trained from scratch.
- **Pretrained backbones** from `torchvision.models` (e.g. ResNet-18/50, EfficientNet,
  ConvNeXt-Tiny), each under four regimes: frozen feature extractor + linear head, partial
  fine-tuning, full fine-tuning, and random initialization.

---

## 8. Training (planned)

A plain-PyTorch loop: per-epoch train and validate, early stopping on a validation metric,
LR scheduling, optional gradient clipping, and mixed precision where the device supports it.
Device selection goes through one helper that tries CUDA, then MPS, then CPU. The best and
last checkpoints store model and optimizer state, epoch, config hash, and metrics, and are
loaded with `weights_only=True`.

**Learning curves** train on nested subsets of the training molecules (for example 50, 100,
250, 500, 1k, 5k per class) with the same validation and test sets.

---

## 9. Evaluation (planned)

- **Metrics:** balanced accuracy (primary unless a config says otherwise), ROC-AUC, PR-AUC,
  F1, MCC, confusion matrices, and calibration (ECE, reliability diagrams).
- **Statistics:** at least 5 seeds per headline comparison; mean ± SD and bootstrap 95% CIs;
  paired tests (McNemar, paired bootstrap) with multiple-comparison correction. Photo-set
  metrics always carry CIs.
- **Robustness:** degradation curves (metric vs severity) on the synthetic test set under
  geometric, photometric, and distribution shifts, without retraining. Where possible, these
  are related to photo-set performance.
- **Interpretability:** Captum attributions (e.g. Grad-CAM, Integrated Gradients, occlusion),
  applied identically to both sources. On synthetic images, localization is scored against
  the known ring region (pointing game, attribution mass inside the ring, IoU). The scoring
  functions take a generic mask or box, so they also work on photos if ring boxes are added
  later. Includes a model-parameter randomization sanity check. Qualitative examples are
  chosen by a documented rule, never by hand.
- **Synthetic-to-real gap:** every model is evaluated on both the synthetic test set and the
  photos, and the gap is reported for every condition.

---

## 10. Human review of photo classifications (planned)

Photo-set evaluation writes, into the run directory:

- a per-image predictions table (`image_id`, `file_path`, true label, predicted label,
  probability, model/run ID);
- an attribution overlay per photo;
- a browsable review sheet grouping images into true positives, true negatives, false
  positives, and false negatives, with the predicted probability beside each image. A
  **blinding** option hides predictions so the reviewer can record a judgment first.

The reviewer records notes (for example error categories such as "caption text", "unusual
depiction", "label ambiguous", "poor photo quality") in a separate review file they own.
Analysis code may read that file to count errors by category, but never changes labels.

<!-- TODO(human): decide the review file's location and format. -->

---

## 11. Configuration (planned)

Experiments are defined by YAML files validated by Pydantic models:

```
configs/
├── data/         # molecule source, SMARTS query, data version, split strategy, rendering
├── model/        # architecture, pretrained weights, frozen/partial/full fine-tuning
└── experiment/   # combines data + model + optimizer, schedule, augmentation, seeds,
                  # evaluation suite, primary comparison and metric
```

A config fully determines a run. Defaults live in the schemas, not scattered in code.

**Data configs** (implemented: `aliciadata_vision.data.config.DataConfig`) have these
sections. Unknown keys are errors, and loaded configs are immutable.

| Section | Controls |
|---|---|
| top level | `name` (output folder name), `data_version`, `seed` |
| `source` | ChEBI SDF path (relative to `data/`), release, expected SHA-256, SDF property names |
| `filters` | allowed elements, heavy-atom range (3–40), largest fragment, radical exclusion |
| `labeling` | positive SMARTS, aromaticity model, audit model |
| `sampling` | molecules per class (`max` or a number), heavy-atom bin width, ring-count matching and cap, minimum fraction of hard negatives |
| `split` | `random` or `scaffold`, train/val/test fractions (must sum to 1) |
| `render` | image size, renders per molecule, aromatic styles (`kekule`, `circle`) |

Rendering style randomization (fonts, line widths, comic mode, ...) will be added to `render`
with the renderer.

---

## 12. Run directory layout (planned)

```
output/<run_id>/
├── config.resolved.yaml   # the fully resolved config
├── environment.json       # Python, torch, torchvision, device, git commit, seed
├── metrics/               # per-epoch and final metrics (CSV/JSON)
├── checkpoints/           # best.pt, last.pt
├── figures/
└── photos/                # predictions table, attribution overlays, review sheet
```

<!-- TODO: confirm once the training and evaluation code exists. -->

---

## 13. Reproducibility

- One seeding helper sets Python, NumPy, and torch seeds, including DataLoader workers.
- An optional `deterministic: true` setting enables `torch.use_deterministic_algorithms(True)`.
  Some operations are non-deterministic or unsupported on CUDA and MPS; fallbacks are
  documented in code.
- Dependencies are pinned in `uv.lock`.

---

## 14. Extension points (planned)

- **Add a backbone:** register it in `models/` with its expected input size and normalization.
- **Add a corruption:** implement it in `evaluation/` as a function of image and severity.
- **Add an attribution method:** wrap it in `evaluation/` so it returns a map of the same shape
  as the existing methods, so localization scoring works unchanged.

---

## 15. Known limitations

- **Photo confounds cannot be measured statistically.** Source book, era, drawing convention,
  captions, crop, paper color, lighting, focus, and camera are not recorded per photo. They
  are examined only through attribution overlays and the human review. If one class comes
  mostly from one book or era, photo-set accuracy may reflect that rather than the ring.
- **Small photo set.** With about 400 photos, a 95% CI on accuracy is roughly ±3–5 percentage
  points, so small differences between models on photos are usually not meaningful.
- **Photo labels follow the human's reading** of each diagram using the definition in §3;
  they are not computed from structure.
