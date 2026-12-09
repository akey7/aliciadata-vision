# System Architecture

How the parts of AliciaData Vision fit together, as the design stands now. Every stage
described here is implemented. Why the design looks this way (each experiment, its result,
and the decision it led to, by date) is in [DECISION_LOG.md](DECISION_LOG.md); links marked
"Why:" point there. The frozen numbers quoted in the blog post are in
[figures_and_tables/RESULTS_TABLE.md](../figures_and_tables/RESULTS_TABLE.md), and the
interpretation belongs in the blog article linked from the README.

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
    I --> K[Photos vs folder labels:<br/>metrics with CIs,<br/>predictions, seed vote,<br/>contact sheets]
    K --> L[Error review<br/>optional error categories<br/>owned by the human]
```

The photographs are never used for training, model selection, early stopping, threshold
tuning, or augmentation tuning. Models are frozen before they see the photos.

---

## 2. Package layout

```
src/aliciadata_vision/
├── data/         # molecule labeling, deduplication, splitting, rendering, photo loader
├── models/       # baselines and deep architectures
├── training/     # training loop, validation, checkpointing; photo-like degradation and
│                 # the uint8 input path with the image cache (stage F1)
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

### In code (synthetic data)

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
  two models disagree is logged and counted. The default-model label is used. On the current
  ChEBI file one molecule disagreed and is kept under its default-model label, so the label
  definition is essentially independent of the aromaticity model for this source. Why:
  [Aromaticity audit: one disagreement kept](DECISION_LOG.md#aromaticity-audit-one-disagreement-kept).
- The query, the **data-version identifier**, and the RDKit version used are recorded with
  every generated dataset, because aromaticity perception can change between RDKit releases.
  Changing the labeling or splitting logic bumps the data version.

The decisions in this section and the edge-case table below are the same in data versions
1 and 2 (current). Version 2 changes only sampling (section 4, step 6).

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

## 4. Synthetic data pipeline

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
6. **Sample** a class-balanced, confound-matched subset. Molecules are grouped into strata
   by heavy-atom count (bins of `sampling.heavy_atom_bin_width`) and ring count (capped at
   `sampling.ring_count_cap`, so rare many-ring molecules share one group). Within every
   stratum, equal numbers of positives and negatives are drawn, so size and ring count
   cannot separate the classes. Each stratum contributes in proportion to its capacity
   (the smaller of its two class counts). Negatives are taken in three steps:
   1. **aromatic negatives** (an aromatic ring that is not benzene: pyridine, thiophene,
      pyrrole, ...): exactly `sampling.aromatic_negative_fraction` of *all* negatives (data
      version 2). They are spread across strata as evenly as possible relative to each
      stratum's quota ("water-filling"): every stratum gets the same share, except strata
      with too few aromatic negatives, which give all they have while the others make up
      the difference;
   2. within each stratum, **hard negatives** (a six-membered ring), until
      `sampling.min_hard_negative_fraction` of its quota is reached, counting hard negatives
      already taken in step 1;
   3. any remaining negatives in the stratum, at random.

   Every positive has an aromatic ring, and in circle style every aromatic ring gets a
   circle, so without step 1 "has an aromatic ring" (or "has a circle") would separate most
   of the classes. `sampling_summary.json` reports the achieved fraction and
   `aromatic_negative_fraction_max`, the most the strata can supply at this
   `molecules_per_class`, plus a capacity report (`capacity_by_molecules_per_class`): for
   several values of `molecules_per_class`, the range of exact aromatic fractions the
   strata allow. The run fails if the aromatic target exceeds that maximum, or if the
   hard-negative fraction is below its minimum. A setting of 0 reproduces data version 1
   exactly. The source stays ChEBI only: adding ChEMBL mainly for positives would make
   "source database" correlate with the label.

   **Current values (`chebi_v2`): 65% aromatic negatives, 2,800 molecules per class.** The
   fraction trades off two equally weak shortcuts ("has an aromatic ring → positive" and
   "has a heteroaromatic ring → negative", about 0.67 balanced accuracy each), and 2,800
   per class is the largest size at which the strata can supply it. The same fraction is
   used in `dev.yaml`. Cost: about half the matched data; the largest training set is
   about 1,960 molecules per class. Why:
   [Data version 2: aromatic negatives and dataset size](DECISION_LOG.md#data-version-2-aromatic-negatives-and-dataset-size).

   *Stage 2 is implemented in `aliciadata_vision.data.sample_molecules`.*

   **Heteroatom matching (an option, not used).** With `sampling.match_heteroatoms: true`,
   the strata gain a third key, the heteroatom count (non-carbon heavy atoms, each drawn as
   a text label) in bins of `sampling.heteroatom_bin_width`, with counts from
   `sampling.heteroatom_cap` up sharing one bin (e.g. `heavy_020-024|rings_2|het_04-05`).
   Then atom-label density cannot separate the classes either. The capacity report shows
   the cost in data; its minimum is above 0 when some strata have too few negatives
   *without* an aromatic ring, and the sampler then takes more aromatic negatives there and
   fewer elsewhere. It is off in the v2 configs; the probe configs
   (`configs/data/probe_heteroatoms_w2.yaml` and `_w3.yaml`) stay for reference. Why:
   [Shortcut-cue baselines and heteroatom matching](DECISION_LOG.md#shortcut-cue-baselines-and-heteroatom-matching).

   **Evaluation rules (data version 2).** Synthetic-test results are also reported
   separately for:
   - negatives with and without an aromatic ring (`has_aromatic_ring` in
     `image_metadata.csv`), so any remaining "aromatic ring present" shortcut shows up as a
     gap between the two groups;
   - positives with and without a heteroatom in a ring (`n_ring_heteroatoms` > 0, derived
     from the SMILES by `aliciadata_vision.data.molecules.split_heteroatoms`). A model that
     learned "any heterocycle → negative" instead of looking at the hexagon itself would do
     worse on positives that also contain a heterocycle (e.g. a benzene ring plus a
     pyridine), which are common in drug-like molecules and textbooks.
7. **Split** at the molecule level, so all renderings of one molecule land in the same split
   (70/15/15 by default):
   - `scaffold` (**default; used for the main results**): molecules sharing a Bemis–Murcko
     scaffold form one group, and whole groups go to one split, so test molecules have ring
     systems never seen in training. Acyclic molecules have an empty scaffold; each is its
     own group, since it has no ring system that could leak. **Molecules with exactly one
     ring** (scaffold = benzene, cyclohexane, pyridine, ...) are also each their own group
     (`split.single_ring_scaffolds: per_molecule`, the default), because a one-ring
     scaffold is just the ring itself, which for benzene *is* the label. The rule applies
     to both classes. Cost: close single-ring analogues (toluene, ethylbenzene) can fall in
     different splits, which makes single-ring cases somewhat easier; report results for
     single-ring and multi-ring molecules separately. The strict variant
     (`single_ring_scaffolds: group`) is kept as an ablation. Why:
     [Scaffold split: single-ring molecules split per molecule](DECISION_LOG.md#scaffold-split-single-ring-molecules-split-per-molecule).
     Groups are assigned greedily, largest first, to the split where they overshoot the
     per-class targets least, which keeps every split close to 70/15/15 and to 50/50
     classes.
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
   test sets stay the same for every point. Sizes per class: 50, 100, 250, 500, 1,000, and
   all (about 1,960 with 2,800 per class in data version 2), set in the experiment configs
   (section 9, "Learning curves").

   *Stage 3 is implemented in `aliciadata_vision.data.split_molecules`.*
8. **Render** each molecule `render.renders_per_molecule` times (2 by default) with RDKit's
   Cairo drawer, as 8-bit grayscale PNGs (256 × 256 by default).
   - **Check first.** Each molecule's SMILES is parsed again, and its SMARTS label and
     InChIKey are recomputed with the RDKit on the rendering machine. A changed label or a
     changed InChIKey connectivity block (the dedupe key) stops the run, so rendering on a
     different machine cannot silently change labels. A difference only in the InChIKey's
     stereo layer is logged and listed in `render_summary.json`, not treated as an error.
     Stage 1 computed InChIKeys from the SDF structure, and stereo read from its 2D
     coordinates (for example cis/trans double bonds inside macrocycles such as porphyrins)
     is not always kept in SMILES.
   - **2D layout:** RDKit's default depictor (CoordGen is available as an option), followed
     by a seeded rotation and an optional left-right mirror image of the coordinates. Both
     leave the label unchanged, and RDKit recomputes wedge bonds from the coordinates, so a
     mirrored drawing still shows the correct stereochemistry.
   - **Aromatic depiction.** In `kekule` style every aromatic ring is drawn with
     alternating double bonds. In `circle` style **every** ring whose bonds are all aromatic
     is drawn with single bonds and a circle inside: benzene, and also pyridine,
     thiophene, pyrrole, and each ring of a fused system. RDKit 2026.09 has no built-in
     option for circles, so the renderer draws them: centre at the ring's centroid, radius
     a set fraction of the ring's inscribed radius, same line width as the bonds. Circling
     only benzene rings would make "has a circle" a positive-only cue. Heteroatoms in
     circled rings keep their hydrogens (pyrrole's N is still drawn as NH).
   - **Style assignment** (`style_assignment: balanced`): within each split and class,
     molecules are put in order (training molecules by `subset_rank`, others in a seeded
     random order). The molecule at position *p* gets style `styles[(p + r) mod 2]` for
     render *r*. With two renders (both data configs), every molecule has one Kekulé and one
     circle image. With one render, styles alternate, so every split, class, and nested
     learning-curve subset is balanced to within one image. The run fails if any split and
     class is further out of balance.
   - **Domain randomization** at render time: see section 6.
   - **Fixed choices:** black atom labels (`atom_palette: bw`), since colored labels would
     become lighter grays after grayscale conversion and textbook photos have black ink;
     **no stereo bonds** (`stereo: strip`, render version 2): stereochemistry is removed
     from the drawing copy only, so no wedge or hash bonds are drawn, and labels and
     InChIKeys are unaffected (why:
     [Render version 2: stereo bonds removed](DECISION_LOG.md#render-version-2-stereo-bonds-removed));
     fonts from pinned files under `data/raw/fonts/` (their SHA-256 is checked once pinned
     and always recorded). With no fonts configured, RDKit's bundled FreeSans is used (as
     the tests do).
   - **Seeds:** every image's parameters come from its own random stream, seeded by the
     config seed, the molecule's ChEBI number, and the render index. Images do not depend
     on row order, and any image can be regenerated from its metadata row
     (`render_molecules.render_from_metadata`). RDKit's comic mode jitters lines with the C
     library's random generator, which would otherwise carry state from one drawing to the
     next. It is reseeded from the image seed before each drawing.

   *Stage 4 is implemented in `aliciadata_vision.data.render_molecules` (drawing in
   `aliciadata_vision.data.depiction`).*
9. **Write metadata** for every image (`image_metadata.csv`):
   - **Identity:** `image_id` (e.g. `CHEBI_15377_r0`; it contains neither the label nor the
     split, so file names cannot leak them) and file path.
   - **Molecule:** ID, name, SMILES, InChIKey, label, split, split group, `subset_rank`,
     stratum, scaffold, ring count, heavy atoms, formal charge, six-membered-ring flag,
     aromatic-ring flag (`has_aromatic_ring`), `quinone_like`, fragments removed, number of
     heteroatoms.
   - **Rendering:** render index, image seed, and every rendering parameter (one column
     each), plus the font file.
   - **Measured on the drawing:** bond length and line width in pixels, number of stereo
     bonds drawn, ink fraction.
   - **Ring counts:** aromatic, benzene, and heteroaromatic rings, and circles drawn.
   - **Ring regions:** every ring's polygon and box in image pixels (section 9), as JSON.

   Images inherit their molecule's split. The run checks that every molecule has exactly
   the configured number of images, all in its manifest split, with no split group in more
   than one split. `render_summary.json` records the RDKit and Pillow versions, the resolved
   render config and its hash, the font hashes, the split manifest's hash (tying the images
   to one exact split), style counts per split and class, and per-class statistics used to
   check confounds (section 15).

**The current dataset (`chebi_v2`, data version 2, render version 2)** has 5,600 molecules
(2,800 per class) and 11,200 images: 7,840 train, 1,680 validation, 1,680 test, with as many
Kekulé as circle images in every split and class. It is frozen: any later change to
sampling, splitting, or rendering gets a new version and config name. Its sampling and
render statistics, and the visual spot check of its renders, are in the decision log
([Data version 2](DECISION_LOG.md#data-version-2-aromatic-negatives-and-dataset-size),
[Visual spot check](DECISION_LOG.md#visual-spot-check-of-the-chebi_v2-renders)).

Generation is deterministic given its config and seed. Each dataset also records its data
version, the SMARTS query, the RDKit version, and a log of excluded molecules with reasons
(parse/sanitize failure, radical) and the aromaticity-audit disagreements. Rendering has its
own version (`render.version`), separate from `data_version`, which covers only labeling and
splitting.

---

## 5. Photo data pipeline

`aliciadata_vision.data.photos.index_photos` walks `data/textbook_photos/` and builds an
in-memory pandas DataFrame:
- columns `image_id`, `file_path`, `label`, `class_name`, `sha256`;
- `image_id` is the path relative to `data/textbook_photos/`, with `/` separators.

No manifest file is written to `data/`. The class mapping, accepted extensions, and the list
of source books are in `configs/photos/textbook.yaml` (`PhotoSetConfig`).

Validation. The loader checks everything, then raises one error that lists every problem:

- Class folders must be named `<label>_<class name>` exactly as in the config. Unknown
  labels, misspelled names, and folders that don't follow the pattern are errors, and so is
  a configured class with no folder or with no photos. Folder names come from the config,
  not from the code.
- Labels come **only** from the folder, never the filename. (`benzene_ring` is a substring of
  `non_benzene_ring`, so filename matching would mislabel photos.)
- These are errors too:
  - files outside a class folder;
  - nested subfolders;
  - image IDs that differ only in letter case;
  - files with an extension that isn't configured. Extensions are matched case-insensitively.
    An unsupported file stops the run rather than being skipped silently, so a photo can't
    go missing unnoticed.
- **Identical files** (same SHA-256) are reported. If the same photo sits in both class
  folders, the human decides which label is right; the loader never chooses.
- Hidden files (names starting with `.`) and `Thumbs.db` / `desktop.ini` are ignored.
- A class-balance report is logged.

`aliciadata_vision.data.datasets.PhotoDataset` wraps the index for PyTorch. It uses the same
`Preprocessor` as the synthetic images.

Photos carry no per-photo metadata beyond the label. The textbook sources are one list for
the whole set, kept in the docs and shown in the contact-sheet headers.

**Depiction convention.** According to the human who assembled the set, the photographed
diagrams draw benzene rings with alternating double bonds; none uses an inscribed circle.
This was stated before any model was evaluated on the photos, and is used only to interpret
the depiction-style conditions (section 8). No setting was tuned on photo results. Why:
[Photo depiction convention recorded](DECISION_LOG.md#photo-depiction-convention-recorded).

---

## 6. Shared preprocessing

Synthetic and photo images go through the same deterministic, config-driven steps
(`aliciadata_vision.data.preprocess.Preprocessor`, settings in
`configs/preprocess/default.yaml`):

1. **EXIF orientation fix** (`PIL.ImageOps.exif_transpose`).
2. **Grayscale conversion.** Transparent pixels are put on white first, so they read as
   paper.
3. **Contrast step:** `none` (the default), `autocontrast`, or `binarize` (at a fixed gray
   level or Otsu's threshold). The default is `none` because the photos were already
   contrast-adjusted by hand (below) and the renders are black on white. The other two are
   options for declared conditions, not defaults.
4. **Aspect-preserving resize and padding.** The longer side is scaled to `image_size`
   (224 by default, the ImageNet backbones' size) with bicubic resampling. The image is then
   centered on a white square. Bicubic averages source pixels when shrinking, so thin bond
   lines fade rather than vanish. The transform (scale and offset) is returned with each
   image, so ring regions stay aligned (`ResizeInfo`, `plan_resize`).
5. **Tensor conversion.** Shape `(C, H, W)`, float32, values in [0, 1] (0 = ink, 1 =
   paper). For the pretrained backbones (the default), the gray channel is copied to 3
   channels and normalized with the ImageNet mean and standard deviation.
   `channels: 1, normalize: none` is for models built for grayscale.

Training-time augmentation is not part of this path. It is passed to the `Preprocessor`
separately and runs on the grayscale image between steps 2 and 3, so evaluation never
applies it.

**Datasets.** `aliciadata_vision.data.datasets` has two:
- `SyntheticImageDataset` reads one split of `image_metadata.csv` and keeps that table for
  slicing results later. Loading the **test split requires `allow_test=True`**, so training
  and tuning code cannot load it by accident.
- `PhotoDataset` wraps the photo index.

Both return `(image, label)`.

**Device.** `aliciadata_vision.utils.device.get_device` picks CUDA, then MPS, then CPU. A
device that is requested by name but not available is an error, not a silent fallback.

Any photo-only step (such as cropping or deskewing) is a documented, config-gated option and
is reported as part of the method.

**Photo post-processing done before the pipeline.** The human processed the photos by hand
before they were placed in `data/textbook_photos/`. This is part of the method and is
reported with it, although no code in this repository does it:
- every photo was converted to grayscale, so coloured text in the figures cannot become a
  feature;
- levels were adjusted for consistent contrast.

Synthetic images get neither step outside the pipeline. Grayscale conversion (step 2) makes
no difference to photos that are already gray.

Uneven shadows and photos taken at an angle were left in **on purpose**, to see whether a
model trained on clean renders can cope with messier real-world data. Adding a deskew or
shadow-removal option for photos would therefore change the experiment. Such an option
would have to be reported as a separate condition, not as the default.

Training-time augmentation is separate from preprocessing and is switchable per family so
each can be ablated:

- **Domain randomization** (at render time, implemented in stage 4): see below.
- **Photo-like degradation** (at training time, stage F1): paper texture and tint, uneven
  lighting, shadows, perspective warp, blur, sensor noise, JPEG compression, bleed-through,
  and distractor text. Halftone screens are not imitated. See section 8, "Photo-like
  degradation".

### Render-time domain randomization

Each family is switched on or off in `render.randomization`. A family that is off uses the
value in `render.defaults`, which is close to the ACS Document 1996 drawing style used by
many journals and textbooks. Random values for every family are drawn in a fixed order
whether or not the family is on, so switching one family off (an ablation) leaves every
other family's values for each image unchanged.

| Family | Parameter | Range (default config) | When off |
|---|---|---|---|
| `layout` | rotation; left-right mirror; 2D layout generator | 0–360°; p = 0.5; RDKit only | 0°, no mirror, RDKit |
| `lines` | bond line width, as a fraction of the mean bond length | 0.03–0.08 | 0.042 |
| `bond_spacing` | double-bond spacing (RDKit `multipleBondOffset`), fraction of bond length | 0.12–0.25 | 0.18 |
| `font` | font file (uniform over `render.fonts`); label size (RDKit `baseFontSize`) | 4 fonts; 0.5–0.8 | first font; 0.6 |
| `atom_labels` | terminal methyls as `CH3`; every carbon labeled (`C`, `CH`, `CH2`) | p = 0.2; p = 0.1 | neither |
| `comic` | RDKit `comicMode` (hand-drawn look) | p = 0.1 | off |
| `canvas` | blank margin, fraction of the canvas | 0.03–0.20 | 0.05 |
| `circle` | aromatic circle radius, fraction of the ring's inscribed radius | 0.55–0.70 | 0.62 |

The bond line width is never below `render.min_line_width_px` (1 px). Large molecules are
drawn small, and without this limit their lines would almost disappear. Font sizes are
limited to `render.font_px_limits` (4–64 px), wide enough that the label-size randomization
is not undone by clamping.

**How the ranges were chosen.** From published drawing conventions, without looking at
photo-set performance or at the photos:
- **Line width and bond spacing:** ACS Document 1996 (the ChemDraw style sheet) uses a 0.6 pt
  line for a 14.4 pt bond, about 4% of the bond length, and double-bond spacing of 18% of
  the bond length. The ranges span thinner and heavier print around those values. The
  lower end of `lines` is slightly thinner than the IUPAC minimum line width, on purpose.
- **Label size:** the ACS label font (10 pt Arial with a 14.4 pt bond) sets the scale;
  RDKit's own default label size is 0.6.
- **Fonts:** a sans-serif (Liberation Sans, metric-compatible with Arial), a serif
  (Liberation Serif) as in many older textbooks, DejaVu Sans, and a typewriter face
  (Courier Prime).
- **Rotation, mirror and margin:** none of these changes what a diagram shows, and photos
  are cropped with varying tightness.
- **Explicit carbons and comic mode:** these stand in for older books that write out carbon
  atoms and for hand-drawn diagrams.

The sources (ACS Document 1996 values and the IUPAC 2008 recommendations) and the checks
against them: [Render randomization ranges: sources](DECISION_LOG.md#render-randomization-ranges-sources).

No "look but don't score" photo subset was used. Translation, blur, noise, and paper effects
belong to training-time degradation, not to rendering.

How the training-time degradation ranges were chosen, and the caveat that goes with them,
is in section 8, "Photo-like degradation".

---

## 7. Models

- **Baselines:**
  1. a dummy classifier that always predicts the majority class (the chance reference);
  2. logistic regression on downsampled pixels;
  3. logistic regression on HOG features (scikit-image);
  4. scikit-learn's `HistGradientBoostingClassifier` on HOG features;
  5. a small CNN trained from scratch.

  Every baseline sees only the preprocessed image pixels, the same input as the CNNs. They
  have to be scorable on the photos, which have no metadata. The baselines are tuned on
  validation data only, then scored on the synthetic test set and the photos.
  XGBoost/LightGBM were not chosen: they would duplicate gradient boosting that is already
  installed and add a dependency. A stratified (random-guess) dummy was dropped. Why:
  [Baseline evaluation on the test split and photos](DECISION_LOG.md#baseline-evaluation-on-the-test-split-and-photos).

  **Implementation (baselines 1–4).** Defined in `configs/experiment/baselines.yaml`
  (`BaselineExperimentConfig`), built by `aliciadata_vision.models.baselines`, and fitted by
  `aliciadata_vision.training.fit_baselines`.
  - **Features** (`aliciadata_vision.models.features`) are computed from the shared
    preprocessing's 224 px grayscale image:
    - `pixels`: box-averaged to 32 × 32, values in [0, 1];
    - `hog`: scikit-image HOG with 9 orientations, 16 px cells, and 2 × 2 blocks with
      L2-Hys normalization, giving 6,084 features. At 224 px a bond is about 24 px long,
      so one cell holds about one bond.

    Both depend on position or orientation, and the renders are rotated by up to 360°. So
    these baselines are expected to do poorly, which shows how much the task needs a model
    that is invariant to rotation and position.
  - **Models:**
    - the dummy classifier, always predicting the majority class (the code also supports
      the `stratified` strategy, which is no longer in the config);
    - logistic regression on standardized features, L2 penalty;
    - `HistGradientBoostingClassifier` with early stopping off, since early stopping would
      take its own validation set out of the training data.
  - **Selection:** every point of a small grid (`C` for logistic regression; learning rate
    and leaf count for boosting) is fitted on train and scored on validation. The best by
    validation balanced accuracy is kept, and ties go to the simpler or more regularized
    setting listed first. The fitted model is the one trained on train only; it is not
    refitted on train + validation, so validation scores stay honest.
  - **Never read:** the test split and the photos.
  - **Seeds:** logistic regression and boosting (without subsampling) are deterministic
    given the data. The seed is kept for models that use randomness.
  - **Outputs** in `output/baselines/<experiment>/`:
    - `grid_scores.csv`;
    - `val_predictions.csv`;
    - `models/<baseline>.pkl` (the fitted model with its spec and preprocessing settings);
    - `summary.json` (the selections, resolved configs, metadata hash, seed, git commit, and
      environment).

  Selected settings and scores:
  [Classical baselines chosen and fitted](DECISION_LOG.md#classical-baselines-chosen-and-fitted).

- **Small CNN (baseline 5):** `aliciadata_vision.models.networks`, config
  `configs/model/small_cnn.yaml`. Four stages of two 3 × 3 conv–BatchNorm–ReLU layers and a
  2 × 2 max pool (widths 32, 64, 128, 256), then global average pooling, dropout 0.2, and a
  linear head with one logit. At 224 px the last feature map is 14 × 14. Global average
  pooling makes the prediction largely independent of where the ring is. Input: 1-channel
  grayscale at 224 px, values in [0, 1], no ImageNet normalization
  (`configs/preprocess/grayscale.yaml`, otherwise identical to the shared default). The
  same resolution as the pretrained backbones keeps the two comparable. Every network maps
  `(B, C, H, W)` to logits `(B,)`. The BatchNorm running statistics are recomputed before
  each validation pass (section 8). `norm: group` builds a GroupNorm version, which was
  tried and not adopted (why:
  [Small CNN normalization: runs 1 and 2](DECISION_LOG.md#small-cnn-normalization-runs-1-and-2)).

- **Transfer learning:** an ImageNet-pretrained ResNet-18 from `torchvision.models` under
  four regimes: frozen feature extractor + linear head, partial fine-tuning, full
  fine-tuning, and random initialization. Other backbones (e.g. ResNet-50, EfficientNet,
  ConvNeXt-Tiny) would go in the same place (section 14).

  `ResNetClassifier` in `aliciadata_vision.models.networks` (config kind `resnet`).
  torchvision's ResNet-18 with its 1000-class layer removed. After global average pooling
  (512 features) come dropout 0.2 and a linear head with one logit, as in the small CNN.
  The four regimes are two config settings:

  | Regime | Model config | `pretrained` | `trainable` | Learning rate |
  |---|---|---|---|---|
  | (a) frozen + linear head | `resnet18_frozen.yaml` | true | `head` | 1e-3 |
  | (b) partial fine-tuning | `resnet18_partial.yaml` | true | `layer4` (+ head) | 1e-4 |
  | (c) full fine-tuning | `resnet18_full.yaml` | true | `all` | 1e-4 |
  | (d) random initialization | `resnet18_scratch.yaml` | false | `all` | 1e-3 |

  - **Weights:** torchvision's `IMAGENET1K_V1`, downloaded once by torchvision into its
    own cache (`TORCH_HOME`), never into `data/` or `output/`. Evaluation rebuilds the
    network without the download, since the checkpoint holds every weight.
  - **Input, identical for all four regimes:** the shared default preprocessing
    (`configs/preprocess/default.yaml`): 224 px, the gray image copied to three channels,
    ImageNet mean/SD normalization. So (d) differs from (c) only in initialization. The
    training code refuses a ResNet config without ImageNet normalization.
  - **Frozen layers** keep their ImageNet weights *and* BatchNorm running statistics. Their
    BatchNorm layers stay in evaluation mode while the rest trains. The BatchNorm
    recalibration before each validation pass (section 8) recomputes only the trained
    layers' statistics: layer4 in (b), every layer in (c) and (d), none in (a). Frozen
    parameters are left out of the optimizer, so weight decay cannot move them.
  - **Learning rates (a design choice, not tuned):** the trained-from-scratch parts use the
    small CNN's 1e-3 (the head in (a), the whole network in (d)). Fine-tuning pretrained
    weights uses 1e-4, so the ImageNet features are adapted rather than overwritten
    early. Every other setting is the small CNN's: AdamW, weight decay 1e-4, batch 64,
    cosine schedule, 20–60 epochs, patience 10, 5 seeds. The learning rate therefore
    differs between regimes along with what is trained. That is the usual practice, but it
    means a regime difference cannot be credited to freezing alone.
  - **Status:** exploratory. All four regimes are trained on the "mixed" depiction-style
    condition, evaluated on the test split and the photos with the baselines alongside, and
    all are reported. Why these choices, and the training and evaluation results:
    [Stage D2: ResNet-18 regimes decided and trained](DECISION_LOG.md#stage-d2-resnet-18-regimes-decided-and-trained).

---

## 8. Training

A plain-PyTorch loop: per-epoch train and validate, early stopping on a validation metric,
LR scheduling, optional gradient clipping, and mixed precision where the device supports it.
Device selection goes through one helper that tries CUDA, then MPS, then CPU. The best and
last checkpoints store model and optimizer state, epoch, config hash, and metrics, and are
loaded with `weights_only=True`.

`aliciadata_vision.training.train` is driven by a CNN experiment config
(`CNNExperimentConfig`, e.g. `configs/experiment/small_cnn_mixed.yaml`):

- **One experiment = one network × several seeds** (5: 0–4). Each seed is a separate run.
  The seed sets weight initialization, dropout, and data order (a seeded DataLoader
  generator; workers seeded with `seed_worker`).
- **Data:** train and validation images are filtered to the experiment's `train_styles`
  (the depiction-style conditions below). The test split and the photos are never loaded.
- **Loss and optimizer:** binary cross-entropy on the logit; AdamW (learning rate 0.001,
  weight decay 0.0001), batch size 64, cosine learning-rate decay over at most 60 epochs.
  Classes are balanced in every split, so no class weighting.
- **Early stopping and selection:** after each epoch the validation split is scored. The
  checkpoint with the highest validation balanced accuracy is kept (ties go to the earlier
  epoch), and training stops after 10 epochs without improvement, but not before epoch 20
  (`min_epochs`), so a run is not ended during an initial plateau.
- **BatchNorm recalibration:** before each validation pass, every BatchNorm layer's
  running statistics are recomputed on a fixed, seeded sample of 2,000 training images,
  with the current weights and no gradients (`bn_recalibration_images`). Evaluation-mode
  predictions then match the current weights instead of lagging averages. The saved
  checkpoints contain the recomputed statistics, so later evaluation uses them too. Why:
  [Small CNN normalization: runs 1 and 2](DECISION_LOG.md#small-cnn-normalization-runs-1-and-2)
  and [run 3](DECISION_LOG.md#small-cnn-run-3-batchnorm-with-recalibration).
- **Mixed precision:** float16 autocast with gradient scaling on CUDA only. MPS and CPU run
  in float32, because MPS autocast coverage differs between ops and float16 on CPU is
  slow.
- **Determinism:** `training.deterministic: true` requests deterministic algorithms (off
  by default on the GPU for speed, so GPU runs with the same seed can differ slightly).
- **Augmentation:** none by default. The renders already vary in rotation, mirroring,
  fonts, and line widths (section 6). The degradation augmentations are an experiment
  setting (stage F1, "Photo-like degradation" below).
- **Evaluation:** `aliciadata_vision.evaluation.evaluate` scores each seed's best
  checkpoint once (section 9) and reports mean ± SD over seeds.

Each experiment config declares its primary comparison (section 9, "Pre-declared primary
comparisons").

**Learning curves** train on nested subsets of the training molecules (50, 100, 250, 500,
1,000, and all, about 1,960 per class in data version 2) with the same validation and test
sets. A subset includes every image of each molecule in it. Two optional experiment
settings do this; both are unset in every other config, which then trains, and resolves its
config, exactly as before:
- `train_molecules_per_class: n` keeps the training molecules with `subset_rank < n` in
  each class (after the `train_styles` filter), so every smaller subset is inside every
  larger one. Validation is never subsampled. A class with fewer than `n` molecules is an
  error.
- `training.min_steps_per_epoch` makes each epoch at least that many optimizer steps, by
  running whole passes over a small training set before validating. The learning-curve
  configs use 120, just below the 123 steps of one full-data pass at batch size 64, so:
  - the full-data point runs one pass per epoch and is the existing experiment, not
    retrained;
  - every smaller point gets 120–128 steps per epoch, so `max_epochs`, `min_epochs`, the
    patience, and the cosine schedule (stepped after every pass, spanning `max_epochs x
    passes`) mean about the same number of steps at every size.

  Validation, BatchNorm recalibration, and checkpointing still happen once per epoch.
  `metrics.csv` records the cumulative `optimizer_steps`; the run summary records the
  passes per epoch, steps per pass, total steps, and the training molecules per label.

What this choice controls, and what it does not: small subsets are not under-trained, but
they are seen many more times (about 30 passes per epoch at 50 molecules per class), so
they can overfit more. Early stopping on the full validation set is the guard. This is the
usual fixed-step-budget design for learning curves; a fixed-epoch design would confound
data size with training length. Why:
[Stage F4 pre-declared: learning curves](DECISION_LOG.md#stage-f4-pre-declared-learning-curves).

### Depiction-style conditions

The default dataset has one Kekulé and one circle image of every molecule (section 4, step
8). Which images are used for training is an experimental factor, chosen by filtering on the
`aromatic_style` metadata column, so no re-rendering is needed:

| Condition | Training and validation images | Role |
|---|---|---|
| **Mixed** | Both images of every molecule | **Primary.** The pre-declared condition for the photo case study and the headline results |
| Kekulé only | The Kekulé image of every molecule | Declared ablation |
| Circle only | The circle image of every molecule | Declared ablation: does a model trained only on circles transfer to alternating double bonds? |

- **Why mixed is primary:** the aim is a benzene-ring recognizer that handles both common
  conventions. The textbook photos use alternating double bonds (section 5), so they test
  only the Kekulé half of what a mixed model has learned. Decided before any photo
  evaluation: [Depiction-style conditions pre-declared](DECISION_LOG.md#depiction-style-conditions-pre-declared).
- **Selection:** early stopping and model selection use synthetic validation images of the
  training condition's own style(s). All three conditions are reported on the photos,
  whatever their results, so the primary condition cannot be swapped after the fact.
- **Synthetic test set:** results are reported as a training-style × test-style table. A
  model trained on circles only and tested on Kekulé images directly measures whether it
  learned "circle" rather than "six-carbon aromatic ring".
- **Comparing conditions:** mixed training sees two images per molecule and the single-style
  conditions see one. Comparisons report both the number of molecules and the number of
  images, and learning curves are indexed by molecules per class.

### Photo-like degradation (stage F1)

Training on renders degraded the way printing and photography degrade a page, to narrow the
synthetic-to-real gap. `resnet18_full_mixed_degrade` (degradation on) and
`resnet18_full_mixed` (off) differ only in `degradation_config` and
`training.cache_images`, which is a speed-up that does not change the network input; a test
enforces this. Why, and the results:
[Stage F1 pre-declared](DECISION_LOG.md#stage-f1-pre-declared-photo-like-degradation) and
[Stage F1 results](DECISION_LOG.md#stage-f1-results-photo-like-degradation).

**How it works** (`aliciadata_vision.training.degradation`, `aliciadata_vision.training.inputs`):

- **Training batches only.** Degradation is applied on the training device to each batch
  of training images. It also applies to the BatchNorm recalibration batches, so the
  running statistics describe the images the network is trained on. Validation batches
  are never degraded, so on and off select checkpoints in the same way. The test split and
  the photos are evaluated with the unchanged shared preprocessing (section 6).
- **Where in the pipeline.** Degradation runs on the preprocessed grayscale 224 × 224 image
  (0 = ink, 1 = paper), after resize and padding and before the copy to 3 channels and the
  ImageNet normalization. For the photos, any contrast step comes after their real
  degradation, so degradation requires `contrast: none` (the default; checked).
- **Families, in this order** (`configs/augment/photo_degradation.yaml`; each can be
  switched off for ablations; p = per-image probability):

| Family | What it imitates | Implementation | p |
|---|---|---|---|
| `bleed_through` | Reverse page showing through thin paper: mirrored, blurred, faint | Another image of the batch (never the image itself, never chosen by label) | 0.2 |
| `distractor_text` | Captions and figure numbers near the diagram | Random strings in the renderer's fonts, in the top or bottom 15% | 0.3 |
| `perspective` | Page not parallel to the camera | Kornia `RandomPerspective`; uncovered border filled with paper | 0.5 |
| `paper` | Grey paper and grey ink after photography; paper texture | Ink → 0–0.3, paper → 0.7–1.0, smooth multiplicative texture | 0.8 |
| `lighting` | One-sided room light | Linear fall-off of up to 30% in a random direction | 0.5 |
| `shadow` | Shadows of hand, phone, or page curvature | Kornia `RandomPlasmaShadow` | 0.2 |
| `blur` | Defocus and hand shake | Kornia `RandomGaussianBlur`, sigma 0.2–1.2 px | 0.5 |
| `noise` | Sensor noise | Gaussian, standard deviation 0–0.03 | 0.5 |
| `jpeg` | The camera's JPEG coding | Kornia `RandomJPEG`, quality 50–95 | 0.5 |

- **Not imitated: halftone screens.** Line art in textbooks is printed in solid ink;
  halftone screens apply to continuous-tone images.
- **Bleed-through donors.** A donor of the same class would tie faint rings to the
  positive class, and an image's own mirrored ghost would repeat its own ring. Both would
  be shortcuts, so donors follow a random cycle through the batch (a derangement). A
  negative can therefore show a faint, mirrored benzene ring from a positive donor; the
  label stays that of the drawn molecule, as on a real page with show-through
  ([Bleed-through seen on a negative](DECISION_LOG.md#bleed-through-seen-on-a-negative)).
- **Randomness:** torch's default generators (Kornia's too), seeded per run. A seed
  reproduces a run on CPU; on CUDA, some kernels are not bitwise deterministic.

**How the settings were chosen (and the caveat).** Each range comes from the physics of
printing and photographing a page, given per family in the config file, not from
photo-set results. There is no "look but don't score" photo subset, because every photo had
already been evaluated. **Caveat to report with the results:** the photo diagnostics had
already shown a grey-level shift, which made the paper, lighting, and shadow families the
obvious ones to include. Their ranges are physical, but the decision to include them was
made after seeing photo statistics
([Photo diagnostic results: small CNN](DECISION_LOG.md#photo-diagnostic-results-small-cnn)).

**Image cache (`training.cache_images`).** Every training and validation image is prepared
once (EXIF orientation, grayscale, contrast, resize, pad), held in memory as uint8 (about
50 KB per image, about 0.5 GB for `chebi_v2`), and finished on the device, so the CPU does
not decode and resize every image in every epoch. Without degradation, the network input
equals the standard path's to within 1e-6 (unit test), so cached and uncached runs agree up
to floating-point rounding. DataLoader workers are used only for the caching pass.

---

## 9. Evaluation

This section describes the evaluation tools. Each stage's results are in the decision log,
and the numbers quoted in the blog post (all photo set v2) are in
[figures_and_tables/RESULTS_TABLE.md](../figures_and_tables/RESULTS_TABLE.md).

### Pre-declared primary comparisons

Five stages each declared one primary comparison in its config before any of its results
were seen; everything else in those stages is exploratory.

| Stage | Primary comparison | Test | Declared and reported in |
|---|---|---|---|
| D1 | Small CNN (mixed) minus gradient boosting on HOG, seed-mean photo balanced accuracy | Paired bootstrap over photos | [Stage D1](DECISION_LOG.md#stage-d1-training-loop-and-primary-comparison), [result](DECISION_LOG.md#small-cnn-evaluation-and-the-d1-primary-result) |
| F1 | Degradation on minus off (ResNet-18 full), seed-mean photo balanced accuracy | Paired bootstrap over photos | [Stage F1](DECISION_LOG.md#stage-f1-pre-declared-photo-like-degradation), [result](DECISION_LOG.md#stage-f1-results-photo-like-degradation) |
| F3 | Degradation on minus off, Grad-CAM `ring_mass` on test positives | Paired bootstrap over molecules | [Stage F3](DECISION_LOG.md#stage-f3-grad-cam-pre-declared-and-run) |
| F2 | Degradation on minus off, `unseen` aggregate robustness | Paired bootstrap over molecules | [Stage F2](DECISION_LOG.md#stage-f2-robustness-pre-declared-and-run) |
| F4 | Pretrained full minus scratch, test balanced accuracy averaged over six sizes | Paired bootstrap over molecules | [Stage F4](DECISION_LOG.md#stage-f4-pre-declared-learning-curves), [result](DECISION_LOG.md#stage-f4-results-learning-curves) |

Stage D2 (ResNet-18 regimes) and stage E (majority vote) declared none and are entirely
exploratory.

### Shortcut-cue baselines

Before any CNN is trained, `aliciadata_vision.evaluation.cue_baselines` measures how much of
the label can be predicted from drawing properties a model can see without recognizing a
benzene ring. These are the per-image metadata columns: heteroatom (atom-label) count,
circles drawn, any aromatic ring, aromatic and heteroaromatic ring counts, ink fraction,
bond length, line width, heavy atoms, ring count, and stereo bonds. `n_benzene_rings` is
never used, since it encodes the label.

- **Baselines:** each feature alone as the best single threshold, and logistic regression
  and gradient boosting on six sets of cues:
  - `non_ring_cues`: atom labels, size, ring count, ink, scale, stereo bonds;
  - two parts of it, `heteroatoms_and_size` and `scale_and_ink`, to show which part
    carries any signal;
  - `ring_heteroatoms_and_size` and `nonring_heteroatoms_and_size`, which split the
    heteroatom count into atoms inside a ring and atoms outside every ring. A heteroatom in
    a ring is drawn on the ring and is part of what tells pyridine or thiophene from
    benzene, so a model may fairly use it. A label outside every ring is the shortcut. The
    two counts come from each molecule's SMILES and must add up to the stage-1 heteroatom
    count, which checks that the SMILES is the molecule drawn;
  - `shortcut_cues`: the non-ring cues plus "any aromatic ring" and the circle count.

  Each is run on all images and on each depiction style separately (circle cues exist only
  in circle style).
- **No set may reconstruct the label.** Aromatic rings (or circles, one per aromatic ring in
  circle style) minus heteroaromatic rings is the number of all-carbon aromatic rings, which
  is the label. Each count is a fair cue on its own, but no model sees both; the code
  refuses such a set.
- **Splits:** fitted on train, scored on validation. The test split is never read, because
  the result feeds a data-design decision.
- **Scores:** balanced accuracy with a bootstrap 95% CI that resamples *molecules* (the
  renders of one molecule are not independent), and ROC-AUC.
- **Output:** `output/cue_baselines/<dataset>/cue_baselines.csv` and `.json`, the latter
  with the primary result, the metadata file's SHA-256, git commit, and environment.

The decision rules, the three runs, and the decision not to adopt heteroatom matching:
[Heteroatom-matching decision rule pre-declared](DECISION_LOG.md#heteroatom-matching-decision-rule-pre-declared)
and [Shortcut-cue baselines and heteroatom matching](DECISION_LOG.md#shortcut-cue-baselines-and-heteroatom-matching).

### Evaluation of frozen models

`aliciadata_vision.evaluation.metrics` holds the metric functions, and
`aliciadata_vision.evaluation.evaluate` scores frozen models **once** on the synthetic test
split and the textbook photos. It is the only code that reads the test split. It makes no
choices:

- **Threshold:** fixed at 0.5 (a probability of exactly 0.5 counts as class 1). It is never
  tuned on the test split or the photos.
- **Nothing is refitted.** The models come from stage B (`output/baselines/<name>/models/`)
  and were selected on validation data. Before scoring, the script checks that they were
  fitted on the same dataset and the same `image_metadata.csv` (by SHA-256), that each
  model file matches the config's spec, and that all models used one preprocessing. Images
  are preprocessed with that preprocessing, the same steps for renders and photos.
- **Every model is reported.** Each evaluation's photo results are also appended to
  `output/evaluation/photo_evaluations.csv`, so the number of variants ever scored on the
  photos stays visible (section 2 of CLAUDE.md: no silent test-set selection).

Metrics per model, dataset and slice: balanced accuracy (primary), accuracy, ROC-AUC,
PR-AUC, F1, MCC, expected calibration error (10 equal-width confidence bins over [0.5, 1],
where confidence is the probability of the predicted class), and the confusion counts.
Balanced accuracy and ROC-AUC carry 95% percentile-bootstrap CIs (2,000 resamples by
default):

| Dataset | Bootstrap unit | Why |
|---|---|---|
| synthetic test | molecule (`source_id`): all renders of a molecule move together | renders of one molecule are not independent |
| photos | single photo | there is no per-photo grouping information (no book or page) |

**Slices of the test split** (from the image metadata): `all`; each `aromatic_style`
(`kekule`, `circle`); negatives with and without an aromatic ring (`has_aromatic_ring`);
positives with and without ring heteroatoms (`n_ring_heteroatoms > 0`, computed from the
SMILES as in the cue baselines). A slice with one class reports that class's recall as its
balanced accuracy, and its rank metrics are empty. The photos have one slice, `all`.

**Comparisons** (same images, all pairs of models, per dataset): exact McNemar test on
per-image correctness, and a paired bootstrap of the balanced-accuracy difference, using
the same resamples for both models. P-values are Holm-adjusted within each dataset. For
the baselines no primary comparison is declared, so all comparisons are exploratory.

**Synthetic-to-real gap:** test balanced accuracy minus photo balanced accuracy for each
model. Its CI pairs independent resamples of the two sets.

Outputs (`output/evaluation/<experiment name>/`):

| File | Content |
|---|---|
| `predictions_test.csv` | one row per model and test image: probability, logit (networks), prediction, correctness, and the slice columns (`aromatic_style`, `has_aromatic_ring`, ring/non-ring heteroatoms, `heavy_atoms`) for later slicing |
| `predictions_photos.csv` | one row per model and photo: `run_id`, `model`, `image_id`, `file_path`, true label, class name, probability, logit (networks), prediction, correctness (the input to the majority vote and error review, section 10) |
| `metrics.csv` | one row per model, dataset and slice |
| `comparisons.csv` | pairwise tests, raw and Holm-adjusted |
| `calibration.csv` | reliability-diagram rows (bin, count, mean confidence, accuracy) |
| `gap.csv` | the synthetic-to-real gap per model, with its CI |
| `photo_index.csv` | the photo index used (IDs, paths, labels, SHA-256) |
| `summary.json` | provenance: dataset and data version, metadata hash, photo sources and class balance, threshold, bootstrap settings, seed, git commit, environment, configs |

The scoring is split from the metrics: `evaluate_scores` takes per-image probabilities, so
the CNNs (stage D) reuse the same tables by supplying their own probabilities.

**CNN experiments (stage D1 onward):** each seed's best checkpoint is one model in the tables
(`<experiment>_seed<n>`). Checkpoints are checked against the current image metadata
(SHA-256), like the baselines. With `--baselines`, the classical baselines are scored on
the same images, so all pairwise comparisons are paired. Two extra files:

- `seed_summary.csv`: mean and SD (ddof = 1) over seeds of every metric, per dataset and
  slice;
- `primary.json`: the pre-declared primary comparison: the mean over seeds of the photo
  balanced accuracy minus the named reference's (a baseline or another experiment). Its
  95% CI and p-value come from a paired bootstrap that resamples photos and recomputes
  every seed's score and the reference's on each resample. It is one pre-declared test, so
  it is not corrected for multiple comparisons.

### Logits and the photo diagnostic

Both re-score frozen checkpoints. Neither adds a model variant, changes the threshold, or
tunes anything on the photos. Why they were added:
[Raw logits and the photo diagnostic](DECISION_LOG.md#raw-logits-and-the-photo-diagnostic).

**Raw logits in the evaluation.**
- For networks, the prediction tables have a `logit` column (the network's raw output).
  Probabilities are `sigmoid(logit)`, computed in float64. Baselines have no logit, so the
  column is empty for them.
- ROC-AUC, PR-AUC, and the ROC-AUC CI use the logits when a model has them. The ranking is
  the same as with probabilities, except that logits keep apart images whose probabilities
  round to exactly 0 or 1. `metrics.csv` records which score was used (`rank_score`:
  `logit` or `probability`).
- Balanced accuracy and every thresholded metric still come from the probabilities at 0.5
  (logit ≥ 0).

**Photo diagnostic** (`aliciadata_vision.evaluation.photo_diagnostics`). For every
test-split image and every photo, it measures a few global statistics on the preprocessed
image the network sees, scaled to [0, 1]:
- mean and SD of grey level;
- fraction of dark pixels (below 0.5);
- the same mean and dark fraction inside the resized image only (padding excluded), and
  the padding fraction.

It sets these beside the image's seed-averaged logit and writes, under
`output/evaluation/<experiment>/diagnostics/`:
- `image_stats.csv`: one row per image;
- `group_summary.csv`: mean and 10th/50th/90th percentiles per dataset and label;
- `correlations.csv`: Spearman correlation of each statistic with the mean logit, per
  dataset, over all images and **within each label**. The within-label rows are the ones
  to read: across labels, any statistic that differs between the classes correlates with
  the logit even if the network ignores it.
- `coverage.csv`: the fraction of photos inside the test split's 1st–99th percentile range
  of each statistic, a direct measure of how far the photos lie from the training
  distribution on that statistic.

How to read it:
- A within-label correlation between a statistic and the logit on the photos, with the
  photos outside the test range, suggests that the network uses that statistic out of
  distribution.
- It does not prove it: correlation is not cause, and the photos differ in many ways at
  once (CLAUDE.md, section 3).
- The causal test is an intervention: a declared stage F condition, such as degradation
  augmentation or binarization, chosen on synthetic validation data and then evaluated on
  the photos.
- The diagnostic reads the test split, which has already been used for final evaluation,
  for description only.

### General

- **Metrics:** balanced accuracy (primary unless a config says otherwise), ROC-AUC, PR-AUC,
  F1, MCC, confusion matrices, and calibration (ECE, reliability diagrams).
- **Statistics:** at least 5 seeds per headline comparison; mean ± SD and bootstrap 95% CIs;
  paired tests (McNemar, paired bootstrap) with multiple-comparison correction. Photo-set
  metrics always carry CIs.
- **Robustness:** degradation curves (metric vs severity) on the synthetic test set under
  geometric and photometric corruptions, without retraining, related to photo-set
  performance across models (stage F2 below).
- **Interpretability:** Grad-CAM (stage F3 below), applied identically to both sources. On
  synthetic images, localization is scored against the known ring region (pointing game,
  attribution mass inside the ring, IoU). The scoring functions take a generic mask or
  box, so they also work on photos if ring boxes are added later. Includes a
  model-parameter randomization sanity check. Qualitative examples are chosen by a
  documented rule, never by hand.
- **Ring regions** (`aliciadata_vision.utils.regions`). Stage 4 stores, for each image,
  every ring's polygon (its atoms' drawn positions, in ring order) and bounding box (grown
  by half a line width), in image pixels with the origin at the top-left:

  ```json
  {"image_size": [256, 256],
   "regions": [{"kind": "benzene", "box": [x0, y0, x1, y1], "polygon": [[x, y], ...]}, ...]}
  ```

  `kind` is `benzene` (a match of the label SMARTS), `heteroaromatic`, `aromatic_other`,
  `quinone_like`, `nonaromatic_6`, or `other_ring`. Storing the non-benzene rings too makes
  it possible to ask whether a model attends to the benzene ring specifically or to any
  hexagon. Photo boxes drawn by hand would use the same format with `polygon: null`. Masks
  are rasterized on demand (`rasterize`), not stored. `transform_regions` applies the
  shared preprocessing's resize-and-pad to the regions, so masks stay aligned with
  preprocessed images.
- **Synthetic-to-real gap:** every model is evaluated on both the synthetic test set and the
  photos, and the gap is reported for every condition.

### Interpretability: Grad-CAM (stage F3)

`aliciadata_vision.evaluation.attribution`, driven by
`configs/attribution/gradcam_full_degradation.yaml`. The config explains ResNet-18 full
fine-tuning with degradation off (`resnet18_full_mixed`) and on
(`resnet18_full_mixed_degrade`), all 5 seeds' best checkpoints. Results:
[Stage F3: Grad-CAM pre-declared and run](DECISION_LOG.md#stage-f3-grad-cam-pre-declared-and-run).

**Method.**

- **Grad-CAM of the benzene logit.** The last convolutional stage (`layer4`, 512 × 7 × 7 at
  224 px) is weighted by the mean gradient of the logit per channel, summed over channels,
  and passed through ReLU. The 7 × 7 map is upsampled bilinearly to 224 × 224.
- **Implementation:** a forward hook. A unit test checks that it equals Captum's
  `LayerGradCam`.
- **Same for renders and photos:** the networks are in evaluation mode, and images get the
  same preprocessing as in evaluation.
- **Always the benzene logit, never the predicted class.** For a false positive, the map
  shows what drove the "benzene ring" call.
- **Resolution.** A 7 × 7 map has cells of 32 px, about the size of one ring at typical bond
  lengths. So Grad-CAM can say *which region* drove a decision, not which bond.

**Localization scores** (synthetic test positives; ring mask = filled polygons of every
`benzene` region from `regions_json`, mapped into preprocessed pixels):

| Score | Meaning | Chance level |
|---|---|---|
| `pointing_hit` | The map's maximum lies inside a ring (pointing game) | ≈ `ring_area` |
| `ring_mass` | Share of the map inside the rings | `ring_area` |
| `enrichment` | `ring_mass / ring_area` | 1 |
| `iou` | IoU of the ring mask and the same number of top-valued map pixels | small |
| `edge_mass` | Share of the map in the border band (outer 15%; captions, page edges) | ≈ 0.51 (band area) |

- **Empty maps** (no positive evidence anywhere) get NaN scores, and they are counted.
- **Generic masks:** the functions take a boolean mask, so hand-drawn ring masks for the
  photos would work unchanged.
- **Ring area as context:** `ring_mass` must be read against `ring_area`, because a large
  ring collects map mass by chance. `enrichment` makes that explicit.

**Primary comparison:** `ring_mass`, averaged over the 5 seeds per test positive and then
over images, degradation on minus off, with a paired bootstrap over molecules, so each
molecule's Kekulé and circle images move together.

**Sanity check (model-parameter randomization, Adebayo et al. 2018).** It uses the first
seed's network and the same architecture with every weight re-initialized at random
(independent, not cascading).
- **Data:** 200 seeded test positives.
- **What is reported:**
  - the Spearman rank correlation between the two networks' 7 × 7 maps;
  - each network's `ring_mass`; the random network's value is a chance reference.
- **What to expect:** maps that explain the trained model should correlate weakly with the
  random network's.

**Photos (qualitative).** There are no ring positions for the photos.
- **Maps:** each seed's map is scaled to a maximum of 1, then the 5 are averaged.
- **Overlay:** the average is drawn over the network's preprocessed input.
- **Grouping:** contact sheets per stage E vote outcome, with photos selected by the stage
  E rule (all errors; a seeded sample of 48 correct photos per class).
- **`edge_mass`:** recorded per photo, to see whether errors lean on captions or page edges.
  `summary_photos.csv` gives its mean and median per experiment and vote outcome (TP, FP,
  FN, TN, all), with empty maps counted and left out. It is descriptive: the stage E vote
  outcome is itself a result, so this table is exploratory.

**Example rule (synthetic).** 48 test positives, a seeded random sample, the same images
for both experiments, with the ring polygons outlined.

### Robustness to test-time corruptions (stage F2)

How fast each trained model's accuracy falls when the synthetic test images are corrupted,
and whether F1's degradation training helps against corruptions it was **not** trained on.
Results: [Stage F2: robustness pre-declared and run](DECISION_LOG.md#stage-f2-robustness-pre-declared-and-run).

**Method** (`aliciadata_vision.evaluation.robustness`, corruptions in
`aliciadata_vision.evaluation.corruptions`, config `configs/robustness/corruptions_v1.yaml`):
- **Scope:** no model is retrained, selected, or tuned, and the photos are not used. Their
  existing evaluation results are read only, for the exploratory comparison with photo
  accuracy.
- **Models:** every seed's best checkpoint of the six regimes evaluated on the photos:
  - the small CNN;
  - ResNet-18 frozen, partial, full, and scratch;
  - ResNet-18 full with F1 degradation.
- **Images:** the 1,680 test images, prepared once (resize and pad, uint8).
- **Corruption:** applied on the device after resizing, before each experiment's own
  channel copy and normalization. Every network sees exactly the same corrupted images.
  This requires `contrast: none`, which every current experiment uses.
- **Separate from F1 training code:** the test corruptions share no code with the F1
  training degradation.

**Corruptions** (14 kinds; 5 severities each, flips 1). Each kind is tagged with whether
the F1 training degradation contains a similar effect.

| Kind | Severities | Similar in F1 training? |
|---|---|---|
| `rotation` (degrees; atom labels rotate too) | 15, 30, 45, 90, 180 | no |
| `zoom_out` (scale) | 0.9, 0.8, 0.7, 0.6, 0.5 | no |
| `zoom_in` (scale; close-up crops) | 1.1, 1.2, 1.3, 1.4, 1.5 | no |
| `translation` (fraction of the side) | 0.05, 0.1, 0.15, 0.2, 0.25 | no |
| `hflip`, `vflip` (mirror images) | 1 | no |
| `page_wave` (curved page; amplitude, fraction of the side) | 0.01–0.05 | no |
| `line_thicken` (pixels added on each side) | 1–5 | no |
| `salt_pepper` (fraction of pixels) | 0.01, 0.02, 0.05, 0.1, 0.2 | no |
| `gaussian_noise` (standard deviation) | 0.05, 0.1, 0.15, 0.2, 0.3 | yes (noise) |
| `gaussian_blur` (sigma, pixels) | 0.5, 1, 1.5, 2, 3 | yes (blur) |
| `jpeg` (quality) | 50, 30, 20, 10, 5 | yes (jpeg) |
| `contrast` (factor towards mid-grey) | 0.8, 0.6, 0.4, 0.3, 0.2 | yes (paper levels) |
| `downsample` (factor) | 1.5, 2, 3, 4, 6 | yes (counted with blur) |

- **Where the severities came from:** set from geometry and the physics of printing and
  photography (justified per kind in the config), before any F2 result existed. The photo
  contact sheets of earlier stages had been seen, as for F1. `line_thicken` at 3–5 px fills
  the rings into solid blobs, so those severities test illegible drawings rather than
  robustness (found in the example figures after the run).
- **Not tested:**
  - *Line thinning:* rendered lines are only 1–2 px wide at 224 px, so thinning erases
    them.
  - *Occlusion:* covering part of a drawing could remove the ring, so the label would no
    longer be certain.

**Label preservation.** A geometric corruption can push a positive's benzene ring off the
canvas.
- **Rule:** a positive counts only if at least one of its benzene rings (the stored
  polygon) stays wholly on the canvas.
- **Dropped positives:** counted per condition in `conditions.csv` and left out of that
  condition's metrics.
- **Negatives:** always count, because cropping cannot create a benzene ring.
- **`page_wave`:** not checked. It moves pixels by at most 5% of the side.

**Metrics and statistics.**
- **Per seed and condition:** balanced accuracy (threshold 0.5), accuracy and ROC-AUC.
- **Curves:** seed mean ± SD per severity.
- **Bootstrap:** one bootstrap over molecules (2,000 resamples) serves every confidence
  interval, so differences between experiments are paired.
- **Aggregate robustness of a set of kinds:** per kind, the mean balanced accuracy over
  its severities; then the mean over kinds, so each kind weighs the same.
- **Scopes:** `unseen` (no similar effect in F1), `f1_overlap`, and `all`.
- **Primary comparison:** `unseen` aggregate robustness, seed mean,
  `resnet18_full_mixed_degrade` minus `resnet18_full_mixed`, paired bootstrap over
  molecules. The comparison with photo accuracy across the six regimes is a 6-point
  Spearman correlation, descriptive only.

**Checks.**
- **Clean consistency:** the clean condition's logits are compared with each experiment's
  stage D/F evaluation (`summary.json`, `clean_check`, the largest absolute logit
  difference). It should be near 0.
- **Example figures:** they show two seeded random test positives under every condition,
  so the severities can be checked by eye.

### Learning curves (stage F4)

How much ImageNet pretraining helps as the training set shrinks, and how the synthetic test
score, the photo score, and the gap between them change with training-set size. Results:
[Stage F4 results: learning curves](DECISION_LOG.md#stage-f4-results-learning-curves).

**Design** (training settings in section 8; summary in
`aliciadata_vision.evaluation.learning_curves`; config
`configs/learning_curve/resnet18_v1.yaml`):

| Regime | Experiments | Full-data point |
|---|---|---|
| `pretrained_full` | `configs/experiment/learning_curve/resnet18_full_mixed_n*.yaml` | `resnet18_full_mixed` |
| `scratch` | `configs/experiment/learning_curve/resnet18_scratch_mixed_n*.yaml` | `resnet18_scratch_mixed` |
| `pretrained_full_degrade` | `configs/experiment/learning_curve/resnet18_full_mixed_degrade_n*.yaml` | `resnet18_full_mixed_degrade` |

- **Sizes:** 50, 100, 250, 500, 1,000 molecules per class, plus the full set (about 1,960).
  Two renders per molecule, so 200 to 7,840 training images.
- **Everything else is the full-data experiment's:** network, learning rate, schedule,
  early stopping, seeds 0–4, validation split. A test checks that each point differs from
  its full-data experiment only in the subset, the step floor, and the image cache (a
  speed-up that does not change the input).
- **Evaluation:** each point is evaluated like any CNN experiment (stage C/D,
  `evaluation.evaluate`): the full synthetic test split and the photos, every photo
  evaluation logged. The photos are never used to choose anything.
- **Summary:** the learning-curve module reads those predictions and the run summaries;
  it trains and scores nothing. It checks that:
  - every point was scored on the same test images and photos with the same labels;
  - every regime has the same sizes;
  - the points of a regime differ only in the allowed settings;
  - the full-data point's one pass is at least the step floor of the other points.

**Statistics.**
- Per point and dataset: seed-mean balanced accuracy with a bootstrap 95% CI, seed SD,
  and seed-mean ROC-AUC from the logits.
- Bootstrap: molecules on the test split, single images on the photos. One set of
  resamples per dataset is shared by every number, so differences between regimes and
  between sizes are paired.
- Synthetic-to-real gap per point: test minus photos, with a CI from independent
  resamples of the two sets.
- Primary comparison: on the synthetic test split, seed-mean balanced accuracy of
  `pretrained_full` minus `scratch` at each size, averaged over the six sizes (each size
  weighs the same); paired bootstrap over test molecules. Exploratory: every photo result,
  the gap, the degradation regime, and the pairwise regime differences at each size
  (Holm-adjusted within each dataset).

**Cost.** 15 experiments x 5 seeds = 75 runs. With the step floor, each run costs about as
much as a full-data run of the same regime, plus validation once per epoch.

---

## 10. Photo ground truth and error review

**Ground truth: the class folders.** Each photo's label is the class folder it sits in
(`0_non_benzene_ring/` or `1_benzene_ring/`, section 5). The human sorted the photos into
these folders, using the label definition of section 3, before any model was trained. That
sort is therefore an independent judgment, made blind to every model's output, and it is
the only label the photos need. There is **no manual labelling step**: no review web page,
no blinding option, and no second per-photo judgment. Evaluation compares every prediction
with the folder label automatically. No code changes a label. If the models consistently
disagree with a photo's folder label, the photo is listed among the errors, and the human
decides what, if anything, to do about it. Why:
[Photo ground truth: the class folders](DECISION_LOG.md#photo-ground-truth-the-class-folders).

### Photo-set change log

Every change to the class folders after models were evaluated on them is listed here. The
human makes these changes; no code does. Each evaluation's `photo_index.csv` records the
path, label and file hash of every photo it scored, so any run can be matched to its
version of the set.

| Version | Date | Photos (0 / 1) | Change |
|---|---|---|---|
| v1 | 2026-12-04 | 396 (198 / 198) | Initial sort, made before any model was trained. |
| v2 (current) | 2026-12-06 | 396 (199 / 197) | One photo moved: `1_benzene_ring/benzene_ring.9896.jpg` → `0_non_benzene_ring/non_benzene_ring.9896.jpg`. |

Why the photo was moved, the bias that correcting only errors introduces, and the v2
re-scores of every model:
[Photo set v2: one photo moved](DECISION_LOG.md#photo-set-v2-one-photo-moved) and
[every model re-scored](DECISION_LOG.md#photo-set-v2-every-model-re-scored). The v1
outputs are archived in `output/archive/photos_v1/`.

### Majority vote over seeds (stage E)

`aliciadata_vision.evaluation.majority_vote` combines the seeds of one evaluated CNN
experiment. It reads `output/evaluation/<experiment>/predictions_*.csv` and chooses nothing:
no model, threshold, or seed is selected, and the photos are used for scoring only.

| Quantity | Definition | Used for |
|---|---|---|
| `votes` | number of seeds predicting class 1 (probability ≥ 0.5) | |
| `vote` | 1 if `votes` is more than half of the seeds; the number of seeds must be odd, so there are no ties | balanced accuracy, accuracy, F1, MCC, confusion counts |
| `mean_logit` | mean raw logit over the seeds | ROC-AUC, PR-AUC (`votes` takes only *n* + 1 values, too coarse to rank) |
| `ensemble_probability` | sigmoid of `mean_logit` | shown on the contact sheets only |
| `unanimous` | all seeds agree | counting confident errors |
| `outcome` | `TP`, `TN`, `FP`, or `FN` against the folder label | contact sheets, error counts |

Confidence intervals are 95% bootstraps, resampling molecules on the test split and single
photos on the photo set (as in section 9). The vote is compared on the same images with
every other model in the evaluation: each seed, and the baselines if they were evaluated
alongside. The comparisons use an exact McNemar test and a paired bootstrap of the
balanced-accuracy difference, Holm-adjusted per dataset. They are exploratory. The
synthetic-to-real gap is reported for the vote as well. The vote's photo result is appended
to `output/evaluation/photo_evaluations.csv` with every other photo evaluation.

**Which experiments.** The vote is computed for every ResNet-18 regime of a comparison
(frozen, partial, full, scratch, and full with degradation), not only the one that looks
best on the photos, and every result is reported. The contact sheets and the error review
are inspected for full fine-tuning with and without degradation; that regime was chosen
after its photo results had been seen. Why, and the results:
[Stage E: majority vote over seeds](DECISION_LOG.md#stage-e-majority-vote-over-seeds).

### Contact sheets

Static PNG grids in `vote/contact_sheets/`, one set per outcome (`FP_01.png`, `FN_01.png`,
`TP_01.png`, `TN_01.png`, ...; 48 photos per page). Each photo is shown as stored (EXIF
orientation fixed, grayscale, no contrast stretch), with its file name, vote count, and
ensemble probability. The header names the experiment, the outcome, and the textbook
sources. Selection rule, fixed in advance (CLAUDE.md, section 8):

- `FP` and `FN`: every photo, most confident first (FP by descending `mean_logit`, FN by
  ascending).
- `TP` and `TN`: a seeded random sample of at most 48 photos (`--sample-correct`; seed = the
  experiment's first seed), sorted the same way.

They are for looking at the errors, not for labelling. Stage F3 draws the same selection again
with Grad-CAM overlays (section 9, "Interpretability"), in
`output/attribution/<run>/contact_sheets/<experiment>/`.

### Optional error categories

If the human wants to record *why* photos were misclassified, they write
`reviews/<experiment>_vote.csv` at the repository root. The folder is outside `output/`
because the file is written by hand, while `output/` holds only generated files. No code
creates or edits it.

| Column | Content |
|---|---|
| `image_id` | the photo's ID, exactly as in `votes_photos.csv` |
| `error_category` | empty, or one of `caption_text`, `unusual_depiction`, `label_ambiguous`, `poor_photo_quality`, `other`, `close_up_scale`, `ring_adjacent_label` |
| `notes` | free text (not analysed) |

- `close_up_scale`: a close-up crop where the ring is larger than any ring in the training
  images.
- `ring_adjacent_label`: lines and/or letters close to a ring, whether a benzene ring or
  not, for a false positive or a false negative. A human review suggested that such
  clutter near a ring confuses the networks. The category includes, but is broader than,
  the suspected false-positive shortcut (atom labels next to a non-benzene ring).

These two were added from the Grad-CAM review before any photo was categorized
([Error categories added](DECISION_LOG.md#error-categories-added)). The definition of
`ring_adjacent_label` above is the one the human applied; it was written down afterwards
([`ring_adjacent_label`: the definition as applied](DECISION_LOG.md#ring_adjacent_label-the-definition-as-applied)).

Only the photos the human wants to annotate need a row. When the file exists, the vote
script validates it (fails on unknown IDs, duplicates, or categories) and writes
`review_counts.csv`: the number of photos per outcome and category, with unannotated photos
counted as `(none recorded)`. The file carries no label column, and nothing in it changes a
label. Error analysis is reported by outcome and category with counts, never with
hand-picked examples. Whether to commit the review files is the human's choice.

**The error review for the blog post** uses one shared file, `reviews/photo_errors.csv`, for
the votes of full fine-tuning and full fine-tuning with degradation. With one file, a photo
that both models get wrong gets a single category. It lists the photos that are errors in
either vote, with each vote's outcome in `outcome_resnet18_full_mixed` and
`outcome_resnet18_full_mixed_degrade`, and `error_category` and `notes` columns. The human
fills in the categories; no code writes to the file
([Error-review template created](DECISION_LOG.md#error-review-template-created)). The
outcome columns are a reading aid only. The tabulation checks them against the current
votes and stops if they differ, so a review is never applied to other votes.

`aliciadata_vision.evaluation.error_review`, run by the blog-figures script, tabulates
the file. It writes `figures_and_tables/fig10_error_categories.png` and
`figures_and_tables/ERROR_REVIEW.md`:
- errors per vote, outcome (FP, FN), and category;
- per category, the photos wrong in both votes, wrong only without degradation (`fixed`),
  and wrong only with degradation (`new`).

Outcomes always come from the votes. Errors without a category are counted as
`(none recorded)`. The per-experiment files `reviews/<experiment>_vote.csv` read by the vote
script still work, but the blog post uses the shared file. What the review found:
[Error review recorded](DECISION_LOG.md#error-review-recorded).

---

## 11. Configuration

Experiments are defined by YAML files validated by Pydantic models:

```
configs/
├── data/         # molecule source, SMARTS query, data version, split strategy, rendering
├── model/        # architecture, pretrained weights, frozen/partial/full fine-tuning
├── preprocess/   # shared preprocessing (section 6)
├── augment/      # training-time degradation families (stage F1, section 8)
├── photos/       # the textbook-photo set: class folders, extensions, sources
├── attribution/  # Grad-CAM runs (stage F3)
├── robustness/   # test-time corruptions and severities (stage F2)
├── learning_curve/  # regimes, their points, primary comparison (stage F4)
├── figures/      # blog-post figures: which outputs to draw and their labels
└── experiment/   # combines data + model + optimizer, schedule, degradation, seeds,
    │             # image cache, primary comparison and metric
    └── learning_curve/  # one experiment per regime and training-set size (stage F4)
```

A primary comparison names either one classical `baseline` or a `reference_experiment` (a
CNN experiment config whose seed-averaged metric is the reference, e.g. degradation off).

A config fully determines a run. Defaults live in the schemas, not scattered in code.

**Data configs** (`aliciadata_vision.data.config.DataConfig`) have these sections. Unknown
keys are errors, and loaded configs are immutable.

| Section | Controls |
|---|---|
| top level | `name` (output folder name), `data_version`, `seed` |
| `source` | ChEBI SDF path (relative to `data/`), release, expected SHA-256, SDF property names |
| `filters` | allowed elements, heavy-atom range (3–40), largest fragment, radical exclusion |
| `labeling` | positive SMARTS, aromaticity model, audit model |
| `sampling` | molecules per class (`max` or a number), heavy-atom bin width, ring-count matching and cap, minimum fraction of hard negatives, exact fraction of aromatic negatives (data version 2), optional heteroatom-count matching and its bins, and the sizes listed in the capacity report |
| `split` | `random` or `scaffold`, train/val/test fractions (must sum to 1) |
| `render` | render version, image size, renders per molecule, aromatic styles (`kekule`, `circle`) and their assignment, atom palette, stereo, font files (with SHA-256), line-width and font-size limits, `defaults`, and `randomization` (one switchable family per factor; section 6) |

---

## 12. Run directory layout

Every folder is written only when the human runs the scripts.

```
output/
├── baselines/<experiment>/          # classical baselines (stage B)
│   ├── grid_scores.csv, val_predictions.csv, summary.json
│   └── models/<baseline>.pkl
├── cue_baselines/<dataset>/         # shortcut-cue baselines (section 9)
│   └── cue_baselines.csv, cue_baselines.json
├── runs/<experiment>/seed_<seed>/   # one CNN run (stage D)
│   ├── config.resolved.yaml         # experiment, network, preprocessing, data configs
│   │                                #   (+ degradation config, stage F1)
│   ├── environment.json             # Python and packages, device, git commit, seed
│   ├── metrics.csv                  # one row per epoch
│   ├── val_predictions.csv          # best epoch, per image
│   ├── summary.json                 # best epoch and score, image counts, data hash,
│   │                                #   degradation name and families, cache_images
│   └── checkpoints/best.pt, last.pt
└── evaluation/
    ├── photo_evaluations.csv        # append-only log of every photo evaluation
    └── <experiment>/                # test-split and photo evaluation (section 9)
        ├── predictions_test.csv, predictions_photos.csv
        ├── metrics.csv, comparisons.csv, calibration.csv, gap.csv
        ├── seed_summary.csv, primary.json   # CNN experiments only; primary.json names
        │                                    #   its reference (baseline or experiment)
        ├── photo_index.csv
        ├── summary.json
        ├── diagnostics/             # photo diagnostic, CNN experiments (section 9)
        │   ├── image_stats.csv, group_summary.csv
        │   ├── correlations.csv, coverage.csv
        │   └── summary.json
        └── vote/                    # majority vote over seeds, CNN experiments (section 10)
            ├── votes_test.csv, votes_photos.csv
            ├── metrics.csv, comparisons.csv, gap.csv
            ├── review_counts.csv    # only if reviews/<experiment>_vote.csv exists
            ├── summary.json
            └── contact_sheets/FP_01.png, FN_01.png, TP_01.png, TN_01.png, ...
└── attribution/<run>/               # Grad-CAM (stage F3, section 9)
    ├── scores_test.csv              # per experiment, seed, test positive: scores
    ├── summary.csv                  # mean scores per seed and seed mean, per slice
    ├── scores_photos.csv            # per experiment and photo: edge_mass, peak, outcome
    ├── summary_photos.csv           # photo edge_mass per experiment and vote outcome
    ├── sanity.csv                   # model-parameter randomization check
    ├── primary.json, summary.json
    └── contact_sheets/<experiment>/test_positives_01.png, photos_FP_01.png, ...
└── robustness/<run>/                # test-time corruptions (stage F2, section 9)
    ├── conditions.csv               # each condition, F1 overlap, images kept/dropped
    ├── metrics.csv                  # per experiment, seed, condition
    ├── curves.csv                   # seed mean, SD, bootstrap CI per condition
    ├── robustness_summary.csv       # clean, per kind, unseen / f1_overlap / all
    ├── photo_relation.csv, photo_correlation.csv   # exploratory
    ├── primary.json, summary.json
    ├── logits.npz                   # every logit, labels, label-preservation masks
    └── examples/example_1.png, ...
└── learning_curves/<run>/           # learning curves (stage F4, section 9)
    ├── points.csv                   # per regime, size, dataset: seed mean, SD, CI
    ├── gap.csv                      # synthetic-to-real gap per regime and size
    ├── differences.csv              # regime pairs per size (exploratory, Holm)
    ├── training.csv                 # per point and seed: steps, passes, best epoch
    ├── primary.json, summary.json
    └── learning_curves.png
└── archive/photos_v1/               # photo-set v1 outputs, archived by the human (section 10)
```

Runs trained with the stage F4 settings also record `optimizer_steps` per epoch in
`metrics.csv`, and `train_molecules_per_class`, `train_molecules_by_label`,
`steps_per_pass`, `passes_per_epoch`, and `optimizer_steps` in `summary.json`.

The human's optional error-category files live outside `output/`, in `reviews/` at the
repository root (section 10). Grad-CAM overlays of the same photo selection are in
`attribution/<run>/contact_sheets/` (stage F3).

**Blog-post figures** are the one generated output that lives outside `output/`. They are
written to `figures_and_tables/`, which is committed so that readers can see the figures
next to the code. `aliciadata_vision.evaluation.blog_figures` (config
`configs/figures/blog.yaml`) reads the folders above and writes `fig00_*.png` to
`fig09_*.png`, `fig10_error_categories.png` and `ERROR_REVIEW.md` (from the human's
`reviews/photo_errors.csv`; section 10), plus `FIGURES.md`, which lists each figure's
source files. `fig00_benzene_notation.png` is the one figure not drawn from outputs: it
renders benzene in both notations with the render defaults (section 6), for readers who
are not chemists. The folder also holds `RESULTS_TABLE.md`, the frozen numbers with their
sources; `LIMITATIONS.md`, the caveats from this document and the decision log collected
for the post; and `BLOG_DRAFT.md`, the post's draft. All three are kept by hand. Synthetic
examples are drawn at random with a fixed seed from the training split, not picked by
hand. No figure shows a textbook photograph.

---

## 13. Reproducibility

- One seeding helper sets Python, NumPy, and torch seeds, including DataLoader workers.
- An optional `deterministic: true` setting enables `torch.use_deterministic_algorithms(True)`.
  Some operations are non-deterministic or unsupported on CUDA and MPS; fallbacks are
  documented in code.
- Every reported result was produced on CUDA or CPU. The MPS path is supported by the device
  helper but was not used for any reported run, so results on MPS are untested.
- Dependencies are pinned in `uv.lock`.

---

## 14. Extension points

None of these is planned (see the "what to try next" list in
`figures_and_tables/LIMITATIONS.md`); this is where each would go.

- **Add a backbone:** extend `aliciadata_vision.models.networks` (a new `arch` value with
  its torchvision weights in `_PRETRAINED_WEIGHTS`, and its frozen and partial layer sets),
  and check that the shared preprocessing matches its expected input size and
  normalization. For Grad-CAM, add its last convolutional stage to
  `aliciadata_vision.evaluation.attribution.gradcam_layer`.
- **Add a corruption:** add a kind, its severity limits (`_LIMITS`), and its branch in
  `corrupt` in `aliciadata_vision.evaluation.corruptions`, then list it with its
  severities in a robustness config.
- **Add an attribution method:** return a map on the image grid, as `grad_cam` does. The
  localization scores (`localization_scores`, `edge_mass`) take a generic mask, so they
  work unchanged, including on photo masks if those are ever drawn.

---

## 15. Known limitations

Limitations of the design. The limitations of each stage's results are recorded with the
results in [DECISION_LOG.md](DECISION_LOG.md), and a summary of both, written for the blog
post, is in [figures_and_tables/LIMITATIONS.md](../figures_and_tables/LIMITATIONS.md).

- **The photos test one depiction convention.** All photos use alternating double bonds, so
  photo-set results say nothing about how a model handles circle depictions; that is
  measured only on synthetic images.
- **Photo confounds cannot be measured statistically.** Captions, crop, shadows, viewing
  angle, focus, and residual paper tone are not recorded per photo. They are examined only
  through attribution overlays and the contact sheets of errors. All photos come from one
  textbook and its study guide (both 2003) and were taken with one camera. Book and era
  therefore cannot differ by class, but results describe that book's style. The photos were
  made grayscale and contrast-adjusted, which removes colour cast. Shadows and angles vary
  on purpose (section 6). Both classes were photographed in the same sessions, so lighting
  conditions do not differ by class.
- **Small photo set.** With about 400 photos, a 95% CI on accuracy is roughly ±3–5 percentage
  points, so small differences between models on photos are usually not meaningful.
- **Photo labels follow the human's reading** of each diagram using the definition in §3;
  they are not computed from structure. Exact labels therefore hold for the synthetic data
  only, and a photo error can be a disagreement with the label rather than a model failure
  (one such photo was moved; section 10, "Photo-set change log").
- **Possible depiction cues in the synthetic data.** Sampling matched size and ring count
  between the classes, but not the following. Each is recorded per image, summarized per
  class in `render_summary.json`, and should be used to break down results. The dev-render
  statistics behind each are in
  [Data version 2](DECISION_LOG.md#data-version-2-aromatic-negatives-and-dataset-size).
  - *Circles and aromatic rings.* In circle style every positive has at least one circle,
    but a negative has one only if it has an aromatic ring (e.g. pyridine, thiophene). Data
    version 2 takes 65% aromatic negatives (section 4, step 6), which weakens this cue
    (balanced accuracy about 0.67) without removing it, and introduces an equally weak
    opposite cue (heteroaromatic rings are more common in negatives). The aromatic share
    also varies between strata where some have too few aromatic negatives. Results are
    reported separately for negatives with and without an aromatic ring
    (`has_aromatic_ring`, `n_circles_drawn`).
  - *Stereo bonds.* Many negatives in ChEBI are sugars, steroids, or terpenes with many
    stereocentres. Render version 2 draws no stereo bonds (`stereo: strip`). Cost: textbook
    diagrams that do show wedges are slightly out of distribution, and the model cannot use
    stereo depiction at all, which the label never needs.
  - *Heteroatom labels.* Negatives carry more heteroatom labels (O, OH, N, S), so text
    density differs by class (`n_heteroatoms`); taking more heteroaromatic negatives made
    this larger. Not controlled: the shortcut-cue baselines showed that labels outside rings
    barely predict the class, and that the difference comes mainly from heteroatoms drawn
    in rings, so heteroatom matching was not adopted (section 4, step 6). Report results by
    heteroatom count, and positives with and without ring heteroatoms separately.
  - *Number of circles.* Even when both classes have aromatic rings, positives often have
    several benzene rings. Report results by `n_circles_drawn`.
  - *Drawing scale.* Molecules are scaled to fit the canvas, so bond length in pixels falls as
    molecules get larger. Size is matched between classes, so this is not a label cue, but
    line width and label size scale with it (`bond_length_px`).
- **Rendering details.** Aromatic circles are drawn smoothly even in comic mode. In circle
  style, each ring of a fused aromatic system gets its own circle (a common textbook
  convention, though not the only one). Kekulé style always uses RDKit's chosen Kekulé
  structure. Pixel output can differ slightly between operating systems (font
  anti-aliasing), so determinism is guaranteed on one machine and RDKit build, not across
  platforms.
