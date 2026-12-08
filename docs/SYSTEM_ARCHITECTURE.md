# System Architecture

How the parts of AliciaData Vision fit together. Every stage described here is implemented.
Section 9 records each stage's results with method notes and caveats; the frozen numbers
quoted in the blog post are in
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
  two models disagree is logged and counted. The default-model label is used. On the
  2026-11-05 ChEBI file, **1 of 22,138** kept molecules showed a disagreement; it is **kept**
  under its default-model label (decided 2026-12-03). The label definition is therefore
  essentially independent of the aromaticity model for this source.
- The query, the **data-version identifier**, and the RDKit version used are recorded with
  every generated dataset, because aromaticity perception can change between RDKit releases.
  Changing the labeling or splitting logic bumps the data version.

Decisions in this section and the edge-case table below formed **data version 1** and are
unchanged in **data version 2** (current). Version 2 changes only sampling (section 4,
step 6): it adds a minimum share of negatives with an aromatic ring. The label definition is
the same.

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

   On the 2026-11-05 ChEBI file, stage 1 keeps 22,138 of 52,971 records: 9,498 positives
   and 12,640 negatives. That is fewer than 10,000 positives, so the dataset is not sized
   to a fixed number (see step 6).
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
   of the classes. In data version 1, only 27% of the dev set's negatives had one.
   `sampling_summary.json` reports the achieved fraction and
   `aromatic_negative_fraction_max`, the most the strata can supply at this
   `molecules_per_class`. The run fails if the aromatic target exceeds that maximum, or if
   the hard-negative fraction is below its minimum. A setting of 0 reproduces data version 1
   exactly. Chosen to stay with ChEBI only: adding ChEMBL mainly for positives would make
   "source database" correlate with the label.

   **Chosen values (decided 2026-12-03): 65% aromatic negatives, 2,800 molecules per
   class.** The fraction *f* trades off two shortcuts. "Has an aromatic ring → positive"
   reaches a balanced accuracy of about 1 − *f*/2. But every aromatic negative is
   heteroaromatic, while only about 31% of positives have a heteroaromatic ring (v1 dev
   render), so "has a heteroaromatic ring → negative" reaches about (*f* + 0.69)/2. The two
   are equally weak, about 0.67 each, at *f* ≈ 0.65. Pushing *f* towards 1 would remove the
   first shortcut but create the second, and would leave few aliphatic negatives (sugars,
   terpenes, cyclohexanes), which textbook negatives probably include. Only about 2,100
   aromatic negatives sit in usable strata, so the strata allow about 0.32 at the full
   6,353 per class, about 0.63 at 3,000, and about 0.665 at 2,800 (estimated from
   `sampling_strata.csv`). Hence `molecules_per_class: 2800` in `default.yaml`, and the same
   *f* in `dev.yaml` so dev negatives look like the experiment's. Cost: about half the
   matched data; the largest training set is about 1,960 molecules per class.

   *Stage 2 is implemented in `aliciadata_vision.data.sample_molecules`.*
   Data version 1 on the 2026-11-05 ChEBI file (`default.yaml`, seed 20261203): matching
   allowed **6,353 molecules per class** (12,706 total) from 29 of 43 strata. Matching
   worked as intended: mean heavy atoms 22.75 (negatives) vs 22.81 (positives), mean rings
   2.65 vs 2.66. 79.6% of sampled negatives had a six-membered ring (minimum 30%), and 200
   were `quinone_like`. Because positives all contain a six-membered ring, the remaining 20%
   of negatives (no six-membered ring) are the one subgroup a "has a hexagon" shortcut would
   still classify correctly; results should be reported for that subgroup separately.
   Data version 2 (`default.yaml`, 2,800 per class): the strata allow at most 0.665
   aromatic negatives (as estimated). A first run, before the fraction was made exact,
   reached 0.653 aromatic and 0.804 hard negatives, with matched size (22.79 vs 22.84 heavy
   atoms) and rings (2.66 vs 2.67). Final values (`data/interim/chebi_v2/sampling_summary.json`,
   exact fraction): **2,800 molecules per class** (5,600 total) from 29 of 43 strata, out of
   22,138 molecules available. Aromatic negatives exactly 0.65 (1,820 of 2,800; the strata
   allow 0 to 0.665, from 2,112 aromatic negatives available), and 0.8046 hard negatives;
   62 negatives are `quinone_like`. Size and ring count stay matched: mean heavy atoms
   22.79 (negatives) vs 22.84 (positives), median 22 in both; mean rings 2.66 vs 2.67.
   Heteroatoms are not matched: mean 7.84 vs 5.92, median 7 vs 5 (section 15). Zero
   disagreements between the two aromaticity models. Capacity report (largest exact
   aromatic fraction the strata allow): 0.998 at 500 per class, 0.943 at 1,000, 0.880 at
   1,500, 0.816 at 2,000, 0.720 at 2,500, 0.665 at 2,800, 0.633 at 3,000, and 0.321 at the
   maximum of 6,353.

   **Heteroatom matching (evaluated, not adopted).** With
   `sampling.match_heteroatoms: true`, the strata gain a third key, the heteroatom count
   (non-carbon heavy atoms, each drawn as a text label) in bins of
   `sampling.heteroatom_bin_width`, with counts from `sampling.heteroatom_cap` up sharing
   one bin (e.g. `heavy_020-024|rings_2|het_04-05`). Then atom-label density cannot separate
   the classes either. It is off in the v2 configs. To decide whether the cost in data is
   worth it, every `sampling_summary.json` has a capacity report
   (`capacity_by_molecules_per_class`): for several values of `molecules_per_class`, the
   range of exact aromatic fractions the strata allow. The minimum is above 0 when some
   strata have too few negatives *without* an aromatic ring; the sampler then takes more
   aromatic negatives there and fewer elsewhere. Two probe configs
   (`configs/data/probe_heteroatoms_w2.yaml` and `_w3.yaml`, bin widths 2 and 3) produce
   these reports with matching on. **Decision (2026-12-04): not adopted.** The data stay at
   version 2 (`chebi_v2`: no heteroatom matching, 2,800 per class, aromatic fraction 0.65).
   The shortcut-cue baselines (section 9, runs 2 and 3) showed that the heteroatom signal
   comes from heteroatoms drawn inside rings, mostly in the heteroaromatic hard negatives,
   which is a fair cue. Labels outside rings, the cue that matching would remove, were close
   to chance. Matching on ring heteroatoms would remove the feature that makes the hard
   negatives hard. The option and the probe configs stay in the code for reference.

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
     learning-curve subset is balanced to within one image. The run fails if any split and class is
     further out of balance.
   - **Domain randomization** at render time: see section 6.
   - **Fixed choices:** black atom labels (`atom_palette: bw`), since colored labels would
     become lighter grays after grayscale conversion and textbook photos have black ink;
     **no stereo bonds** (`stereo: strip`, render version 2): stereochemistry is removed
     from the drawing copy only, so no wedge or hash bonds are drawn. In render version 1
     (`stereo: draw`), 64% of dev negatives had three or more stereo bonds against 16% of
     positives (many ChEBI negatives are sugars, steroids, and terpenes), so wedge count
     alone separated the classes noticeably. Labels and InChIKeys are unaffected; fonts from
     pinned files under `data/raw/fonts/` (their SHA-256 is checked once pinned and always
     recorded). With no fonts configured, RDKit's bundled FreeSans is used (as the tests
     do).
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

   **Data version 2 render (`chebi_v2`, render version 2).**
   - **Images:** 11,200 of 5,600 molecules: 7,840 train, 1,680 validation, 1,680 test.
     Every split and class has exactly as many Kekulé as circle images.
   - **Checks:** no render failures, and all split-inheritance checks are zero.
   - **Logged as expected:** 205 aromatic bonds in no fully aromatic ring were not circled,
     and 22 molecules' InChIKey stereo layers changed when stereo was stripped.
   - **The dataset is frozen:** any later change to sampling, splitting, or rendering gets
     a new version and config name.

   **Visual spot check (2026-12-04).** 13 images of 8 molecules, from train and validation
   only. The test split was not looked at. The images were chosen by a fixed rule, not by
   hand: the first non-test rows at lines 1,001, 3,001, 5,001, 7,001, 9,001, and 11,001
   of `image_metadata.csv`, plus each molecule's other render where it was the next row.
   - **No errors found:** each drawing matched its SMILES, and its depiction style
     matched the metadata. In circle style, aromatic rings (including heteroaromatic ones
     such as imidazole) had plain single bonds plus a circle, while exocyclic double bonds
     stayed. The randomization families (fonts, explicit methyls, comic mode, rotation and
     mirroring, line width, margins) were visible. Text stayed upright in rotated
     molecules, labels were black, and nothing was clipped.
   - **Two gaps from printed diagrams were noted (not errors):**
     - *Large molecules are drawn small.* With bonds of about 16–22 px, atom labels are
       only about 6–8 px tall and partly hard to read at 256 px. Bond length alone does
       not predict the class (section 9).
     - *Labels collide in crowded groups.* In a phosphate chain (ethyl-UTP), neighbouring
       `O` and `OH` labels touched. That is RDKit's layout, and printed diagrams are
       usually cleaner. It affects only densely substituted molecules.
   - **Limits:** 13 of 11,200 images, viewed at 256 px. In the smallest rings, circles
     could not be confirmed by eye; there the check relied on the drawing code and the
     per-image circle counts, which agree.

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
This was stated on 2026-12-03, before any model was evaluated on the photos, and is used
only to interpret the depiction-style conditions (section 8). No setting was tuned on photo
results.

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
  the bond length. The ranges span thinner and heavier print around those values.
- **Label size:** the ACS label font (10 pt Arial with a 14.4 pt bond) sets the scale;
  RDKit's own default label size is 0.6.
- **Fonts:** a sans-serif (Liberation Sans, metric-compatible with Arial), a serif
  (Liberation Serif) as in many older textbooks, DejaVu Sans, and a typewriter face
  (Courier Prime).
- **Rotation, mirror and margin:** none of these changes what a diagram shows, and photos
  are cropped with varying tightness.
- **Explicit carbons and comic mode:** these stand in for older books that write out carbon
  atoms and for hand-drawn diagrams.

**Sources and checks** (researched 2026-12-04):
- *ACS Document 1996:* fixed bond length 14.4 pt, line width 0.6 pt, bond spacing 18% of
  the bond length, bold width 2 pt, hash spacing 2.5 pt; atom labels in 10 pt Arial. These
  are the values of ChemDraw's "ACS Document 1996" style as reported by Revvity's ChemDraw
  support pages, the Wikipedia chemistry structure-drawing style guide, and ChemAxon's
  instructions for the ACS 1996 style. They agree with each other, but the ChemDraw style
  sheet itself was not consulted.
- *IUPAC:* J. Brecher, "Graphical representation standards for chemical structure diagrams
  (IUPAC Recommendations 2008)", *Pure Appl. Chem.* **80**(2), 277–410 (2008),
  doi:[10.1351/pac200880020277](https://doi.org/10.1351/pac200880020277). It gives ratios
  rather than one style:
  - double-bond separation above 33% of the bond length should be avoided (GR-1.6). The
    `bond_spacing` range (12–25%) is within that;
  - bond lines should be about as thick as the atom-label font's stroke, and never more
    than four times or less than a quarter of it (GR-1.2);
  - lines thinner than 0.5 pt should be avoided (GR-0.4). At the ACS bond length, the
    lower end of the `lines` range (0.03 × 14.4 pt ≈ 0.43 pt) is slightly thinner than
    that. This is deliberate, since the range is meant to cover thin print; it is outside
    the IUPAC recommendation and was kept by decision (2026-12-04);
  - bonds shorter than twice the atom-label height should be avoided (GR-1.1), and printed
    text is usually 8–14 pt (GR-0.3).

  Whether the label-size range keeps bonds at least twice the label height was not checked.


No "look but don't score" photo subset was used. Translation, blur, noise, and paper effects
belong to training-time degradation, not to rendering.

How the training-time degradation ranges were chosen, and the caveat that goes with them,
is in section 8, "Photo-like degradation".

---

## 7. Models

- **Baselines (decided 2026-12-04):**
  1. a dummy classifier that always predicts the majority class (a stratified,
     random-guess dummy was dropped on 2026-12-04; see section 9, "Baseline evaluation
     results");
  2. logistic regression on downsampled pixels;
  3. logistic regression on HOG features (scikit-image);
  4. scikit-learn's `HistGradientBoostingClassifier` on HOG features;
  5. a small CNN trained from scratch.

  Every baseline sees only the preprocessed image pixels, the same input as the CNNs. They
  have to be scorable on the photos, which have no metadata. The baselines are tuned on
  validation data only, then scored on the synthetic test set and the photos.
  XGBoost/LightGBM were not chosen: they would duplicate gradient boosting that is already
  installed and add a dependency.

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
    given the data. The seed is kept for models that use randomness (it affected only the
    stratified dummy, since dropped).
  - **Outputs** in `output/baselines/<experiment>/`:
    - `grid_scores.csv`;
    - `val_predictions.csv`;
    - `models/<baseline>.pkl` (the fitted model with its spec and preprocessing settings);
    - `summary.json` (the selections, resolved configs, metadata hash, seed, git commit, and
      environment).

  **First fit (`baselines_chebi_v2`, 2026-12-04): validation scores of the selected
  settings.** These are selection scores, which are slightly optimistic because each
  baseline's best grid point was picked on these same images. Final numbers come from the
  test-set and photo evaluation.

  | Baseline | Selected | Val balanced accuracy | Val ROC-AUC |
  |---|---|---|---|
  | dummy, majority class | — | 0.500 | 0.500 |
  | dummy, stratified (dropped afterwards) | — | 0.507 | 0.507 |
  | logistic regression, pixels | C = 0.001 | 0.544 | 0.549 |
  | logistic regression, HOG | C = 0.01 | 0.566 | 0.577 |
  | gradient boosting, HOG | learning rate 0.05, 31 leaves | 0.591 | 0.626 |

  All four are close to chance, as expected for features that depend on position and
  orientation. Every one picked one of the most regularized settings in its grid. The HOG
  models' 0.57–0.59 is about what the atom-label count alone scored in the cue baselines
  (0.577, section 9). So they may be picking up label text rather than the ring. This is an
  unconfirmed hypothesis. The test-split and photo results are in section 9 ("Baseline
  evaluation results").

- **Small CNN (baseline 5, implemented 2026-12-04):** `aliciadata_vision.models.networks`,
  config `configs/model/small_cnn.yaml`. Four stages of two 3 × 3 conv–BatchNorm–ReLU
  layers and a 2 × 2 max pool (widths 32, 64, 128, 256), then global average pooling,
  dropout 0.2, and a linear head with one logit. At 224 px the last feature map is 14 × 14.
  Global average pooling makes the prediction largely independent of where the ring is.
  Input: 1-channel grayscale at 224 px, values in [0, 1], no ImageNet normalization
  (`configs/preprocess/grayscale.yaml`, otherwise identical to the shared default). The
  same resolution as the pretrained backbones keeps the two comparable. Every network maps
  `(B, C, H, W)` to logits `(B,)`; stage D2 adds the torchvision backbones as further
  config kinds. The BatchNorm running statistics are recomputed before each validation
  pass (section 8, "Normalization changes"). `norm: group` builds the GroupNorm version
  tried in run 2.

- **Transfer learning:** ImageNet-pretrained backbones from `torchvision.models` (e.g.
  ResNet-18/50, EfficientNet, ConvNeXt-Tiny), each under four regimes: frozen feature
  extractor + linear head, partial fine-tuning, full fine-tuning, and random initialization.

  **Implementation, ResNet-18 first (stage D2, 2026-12-05).** `ResNetClassifier` in
  `aliciadata_vision.models.networks` (config kind `resnet`). torchvision's ResNet-18
  with its 1000-class layer removed. After global average pooling (512 features) come
  dropout 0.2 and a linear head with one logit, as in the small CNN. The four regimes are
  two config settings:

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
  - **Decided before any ResNet-18 was trained (2026-12-05):** partial fine-tuning trains
    `layer4` only, and the learning rates and shared settings below are kept as written.
  - **Learning rates (a design choice, not tuned):** the trained-from-scratch parts use the
    small CNN's 1e-3 (the head in (a), the whole network in (d)). Fine-tuning pretrained
    weights uses 1e-4, so the ImageNet features are adapted rather than overwritten
    early. Every other setting is the small CNN's: AdamW, weight decay 1e-4, batch 64,
    cosine schedule, 20–60 epochs, patience 10, 5 seeds. The learning rate therefore
    differs between regimes along with what is trained. That is the usual practice, but it
    means a regime difference cannot be credited to freezing alone.
  - **Status:** exploratory. The pre-declared primary comparison remains the small CNN's
    (section 8). All four regimes are trained on the "mixed" depiction-style condition,
    evaluated on the test split and the photos with the baselines alongside, and all are
    reported.

  **Training (2026-12-05): validation scores.** From the human's runs
  (`output/runs/resnet18_*_mixed/`). All 20 runs (4 regimes × 5 seeds) trained without
  the collapse seen in small-CNN run 1, and every run stopped early on a validation
  plateau. 7,840 training and 1,680 validation images. Mean ± SD over 5 seeds:

  | Regime | Trainable parameters | Val balanced accuracy | Best epoch | Minutes per seed |
  |---|---|---|---|---|
  | (a) frozen + linear head | 513 | 0.713 ± 0.002 | 14–35 | 2.3–3.8 |
  | (b) partial (layer4) | 8.4 M | 0.884 ± 0.003 | 8–32 | 2.7–4.7 |
  | (c) full fine-tuning | 11.2 M | 0.968 ± 0.003 | 17–42 | 3.8–6.5 |
  | (d) random initialization | 11.2 M | 0.965 ± 0.003 | 31–39 | 5.4–6.3 |
  | *small CNN, run 3 (reference)* | | *0.951 ± 0.007* | | |

  These are selection scores, slightly optimistic. What the curves show:
  - **(a) underfits.** Training and validation loss stay near 0.58 and 0.56. A linear head
    on globally pooled ImageNet features separates the classes only weakly.
  - **(b) overfits.** Training loss reaches about 0 by epoch 10–15 while validation loss
    rises (0.33 → 0.47) and accuracy stays flat. With layers 1–3 frozen, layer4 memorizes
    the training images. That (b) scores below (d) suggests ImageNet's mid-level features
    suit line drawings poorly, but the learning rate also differs (see above).
  - **(c) and (d) end at about the same score.** (c) reaches 0.94–0.95 by epoch 3–5, (d)
    after about 15 epochs. The final difference (0.003) is about one SD, so on synthetic
    validation data pretraining mainly speeds up convergence.
  - In (b), (c), and (d), training loss reaches 0.000 and validation loss creeps up late:
    the networks become very confident, the pattern that preceded the small CNN's
    saturated photo outputs.

  Test-split and photo results are in section 9 ("ResNet-18 evaluation results").

---

## 8. Training

A plain-PyTorch loop: per-epoch train and validate, early stopping on a validation metric,
LR scheduling, optional gradient clipping, and mixed precision where the device supports it.
Device selection goes through one helper that tries CUDA, then MPS, then CPU. The best and
last checkpoints store model and optimizer state, epoch, config hash, and metrics, and are
loaded with `weights_only=True`.

**Implementation (stage D1, 2026-12-04):** `aliciadata_vision.training.train`, driven by a
CNN experiment config (`CNNExperimentConfig`, e.g. `configs/experiment/small_cnn_mixed.yaml`):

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
  checkpoints contain the recomputed statistics, so later evaluation uses them too.
- **Mixed precision:** float16 autocast with gradient scaling on CUDA only. MPS and CPU run
  in float32, because MPS autocast coverage differs between ops and float16 on CPU is
  slow.
- **Determinism:** `training.deterministic: true` requests deterministic algorithms (off
  by default on the GPU for speed, so GPU runs with the same seed can differ slightly).
- **Not in stage D:** training-time augmentation. The renders already vary in rotation,
  mirroring, fonts, and line widths (section 6). The degradation augmentations are stage F1
  ("Photo-like degradation" below).
- **Evaluation:** `aliciadata_vision.evaluation.evaluate` scores each seed's best
  checkpoint once (section 9) and reports mean ± SD over seeds.

**Pre-declared primary comparison (2026-12-04, before any CNN was trained or scored):**
for the small CNN in the mixed condition, the seed-averaged photo balanced accuracy is
compared with gradient boosting on HOG, the classical baseline with the best validation
score. The test is a paired bootstrap over photos. Everything else is exploratory.

**Normalization changes (2026-12-04 and 2026-12-05, decided from validation curves only).**
Two training runs of `small_cnn_mixed` led to the current setup. All numbers come from the
human's runs.

**Run 1: plain BatchNorm.** Best validation balanced accuracies over seeds 0–4 were
0.931, 0.927, 0.911, 0.925, and 0.817 (best epochs 23, 17, 10, 17, 5).

- **What went wrong:** training loss fell smoothly, but validation jumped between about
  0.9 and exactly 0.5 from one epoch to the next.
  - On the 0.5 epochs, every validation image got the same class, and validation loss
    rose to 15–75. ROC-AUC often stayed high (for example 0.93 at a 0.5 epoch), so the
    images were still ranked well, but every score sat on one side of the threshold.
  - Seed 4 stopped at epoch 15 because of ten such epochs in a row after its best.
- **Most likely cause:** BatchNorm's train/eval mismatch. Training normalizes each batch
  with its own statistics, evaluation with running averages that lag behind fast-changing
  weights. The almost-uniform white inputs probably make it worse.
- **Why it mattered:** selecting the "best epoch" on such noisy validation scores picks
  lucky peaks.
- **Decision 1:** switch to GroupNorm (8 groups per layer), which has no running
  statistics.

**Run 2: GroupNorm.** Best validation balanced accuracies over seeds 0–4 were 0.577,
0.500, 0.500, 0.894, and 0.501 (best epochs 8, 1, 1, 54, 8).

- **What went wrong:** in seeds 0, 1, 2, and 4, training loss stayed at about 0.693 (the
  loss of a 50/50 guess) for every epoch, so the network never left its starting point,
  and early stopping ended each run after 10 epochs. Seed 3 was stuck the same way until
  about epoch 13, then learned steadily, with validation following training closely (no
  drops to 0.5). Validation reached 0.894, ROC-AUC 0.96, at epoch 54 of 60.
- **What it showed:** without running statistics the validation jumps disappeared, which
  supports the run-1 diagnosis.
- **Likely cause of the plateau:** GroupNorm standardizes each image separately. After the
  ReLU, global average pooling then gives nearly the same value per channel for every
  image, so at the start the head sees almost no difference between classes and gets
  almost no gradient.
- **Decision 2 (current setup):** return to BatchNorm, which learned quickly in run 1, and
  remove its train/eval mismatch directly: recompute the running statistics on a fixed
  sample of 2,000 training images before each validation pass. Also, early stopping
  cannot end a run before epoch 20.

**Clean changes:** both changes were decided from validation curves only. No CNN had been
scored on the test split or the photos, and neither the run-1 nor the run-2 checkpoints
were evaluated. All 5 seeds are retrained with the current config, and only those runs
are evaluated.

**Run 3: BatchNorm with recalibration (2026-12-05), the evaluated run.** Best validation
balanced accuracies over seeds 0–4 were 0.945, 0.957, 0.943, 0.959, and 0.948 (mean
0.951 ± 0.007 SD; best epochs 23, 35, 21, 36, 26; runs of 31–46 epochs). The numbers come
from the human's run. Every seed trained smoothly:

- no epoch fell below 0.6 validation balanced accuracy, and none dropped more than 0.05
  from the previous epoch;
- validation loss never exceeded 0.65 (in run 1 it reached 75);
- every seed was at 0.63–0.68 after epoch 1, so there was no starting plateau.

Validation curves level off near their best, so picking the best epoch adds only about
0.005 of optimism. Results are in section 9 ("Small CNN evaluation results").

**Learning curves** train on nested subsets of the training molecules (50, 100, 250, 500,
1,000, and all, about 1,960 per class in data version 2) with the same validation and test
sets.
A subset includes every image of each molecule in it.

Implemented in stage F4 (2026-12-06) by two optional experiment settings; both are unset
in every earlier config, which then trains, and resolves its config, exactly as before:
- `train_molecules_per_class: n` keeps the training molecules with `subset_rank < n` in
  each class (after the `train_styles` filter), so every smaller subset is inside every
  larger one. Validation is never subsampled. A class with fewer than `n` molecules is an
  error.
- `training.min_steps_per_epoch` makes each epoch at least that many optimizer steps, by
  running whole passes over a small training set before validating. Without it, 50
  molecules per class (200 images, 4 steps per pass) would get 240 steps in 60 epochs and
  early stopping after 40 steps of patience, against about 3,000–6,500 steps in the full-data
  runs. The learning-curve configs use 120, just below the 123 steps of one full-data pass
  at batch size 64, so:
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
data size with training length.

### Depiction-style conditions (pre-declared, 2026-12-03)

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
  only the Kekulé half of what a mixed model has learned.
- **Decided before any photo evaluation.** Early stopping and model selection use synthetic
  validation images of the training condition's own style(s). All three conditions are
  reported on the photos, whatever their results, so the primary condition cannot be
  swapped after the fact.
- **Synthetic test set:** results are reported as a training-style × test-style table. A
  model trained on circles only and tested on Kekulé images directly measures whether it
  learned "circle" rather than "six-carbon aromatic ring".
- **Comparing conditions:** mixed training sees two images per molecule and the single-style
  conditions see one. Comparisons report both the number of molecules and the number of
  images, and learning curves are indexed by molecules per class.

### Photo-like degradation (stage F1, pre-declared 2026-12-06)

**Question.** Does training on renders degraded the way printing and photography degrade
a page narrow the synthetic-to-real gap of ResNet-18 full fine-tuning? Without degradation
that gap was 0.16–0.19 for every pretrained regime, with many false positives and a logit
shift on the photos (section 9, section 10).

**Conditions.** `resnet18_full_mixed_degrade` (degradation on) vs `resnet18_full_mixed`
(off, the stage D2 runs). The two configs differ only in `degradation_config` and
`training.cache_images`, which is a speed-up that does not change the network input; a test
enforces this. Seeds 0–4, so the majority vote (section 10) also works.

**Pre-declared primary comparison (2026-12-06, before any degraded run):** photo balanced
accuracy, mean over the 5 seeds, degradation on minus off, with a paired bootstrap over the
same 396 photos (`primary_comparison.reference_experiment`). Everything else is
exploratory, including the majority vote, the synthetic test results, and any later
leave-one-family-out ablation.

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
  be shortcuts, so donors follow a random cycle through the batch (a derangement).
- **Randomness:** torch's default generators (Kornia's too), seeded per run. A seed
  reproduces a run on CPU; on CUDA, some kernels are not bitwise deterministic.

**How the settings were chosen (and the caveat).** Each range comes from the physics of
printing and photographing a page, given per family in the config file, not from
photo-set results. There is no "look but don't score" photo subset, because every photo had
already been evaluated. **Caveat to report with the results:** the photo diagnostics
(section 9) had already shown a grey-level shift, which made the paper, lighting, and shadow
families the obvious ones to include. Their ranges are physical, but the decision to
include them was made after seeing photo statistics.

**Image cache (`training.cache_images`).** During stage D2 the GPU was underused (spiky
utilization), most likely because the CPU decoded and resized every image in every epoch
(inferred from the code, not profiled). With the cache, every
training and validation image is prepared once (EXIF orientation, grayscale, contrast,
resize, pad), held in memory as uint8 (about 50 KB per image, about 0.5 GB for `chebi_v2`),
and finished on the device. Without degradation, the network input equals the standard
path's to within 1e-6 (unit test), so cached and uncached runs agree up to floating-point
rounding. DataLoader workers are used only for the caching pass.

**Results (2026-12-06, from the human's runs; photo set v1).** Sources:
`output/evaluation/resnet18_full_mixed_degrade/` (`primary.json`, `seed_summary.csv`,
`gap.csv`, `vote/`) and, for degradation off, `output/evaluation/resnet18_full_mixed/`.
These are the v1 outputs, now in `output/archive/photos_v1/`. On photo set v2 the primary
difference is +0.158 (0.137 to 0.180), and the vote has 35 false positives and 7 false
negatives (photo-set change log, section 10; `figures_and_tables/RESULTS_TABLE.md`).

**Primary comparison (pre-declared).** Photo balanced accuracy, mean over seeds 0–4:

| | Degradation off | Degradation on |
|---|---|---|
| Mean ± SD over seeds | 0.720 ± 0.134 | 0.873 ± 0.011 |
| Per seed (0–4) | 0.770, 0.616, 0.558, 0.894, 0.760 | 0.881, 0.869, 0.886, 0.861, 0.866 |

Difference (on − off) **+0.153, 95% CI 0.130 to 0.176**, paired bootstrap over the 396
photos: none of 2,000 resamples was at or below zero (p < 0.0005). The reference values are
the stage D2 checkpoints, re-scored by this evaluation, and they match the D2 results
(section 9).

**Exploratory results:**

| | Off | On |
|---|---|---|
| Synthetic test BA, seed mean ± SD | 0.965 ± 0.004 | 0.971 ± 0.002 |
| Photo ROC-AUC, seed mean ± SD | 0.857 ± 0.070 | 0.963 ± 0.014 |
| Synthetic-to-real gap, seed mean | 0.245 | 0.098 (per seed 0.083–0.109) |
| Vote: photo BA (95% CI) | 0.801 (0.766–0.834) | 0.891 (0.863–0.921) |
| Vote: photo ROC-AUC (95% CI) | 0.918 (0.892–0.942) | 0.973 (0.955–0.989) |
| Vote: false positives / false negatives | 74 / 5 | 35 / 8 |
| Vote: gap (95% CI) | 0.171 (0.135–0.206) | 0.087 (0.058–0.118) |
| Vote: unanimous photos / of which wrong | 149 / 9 | 301 / 11 |

What the results show:

- **Degradation raised photo balanced accuracy for every seed.** Without it, seeds ranged
  from 0.558 to 0.894; with it, from 0.861 to 0.886. The seed-to-seed spread fell about
  twelvefold (SD 0.134 → 0.011). Which seed was used no longer decides the photo result.
- **Synthetic test performance did not drop** (0.965 → 0.971). So the gap narrowed because
  the photo results improved, not because the test results fell.
- **Ranking improved as well as decisions** (seed-mean ROC-AUC 0.857 → 0.963). The model is
  better at telling the classes apart, not just shifted across the threshold.
- **False positives halved** in the vote (74 → 35), while false negatives rose slightly
  (5 → 8). The remaining errors still lean toward calling non-benzene photos "benzene
  ring"; the contact sheets in `vote/contact_sheets/` show them.
- **The seeds agree far more:** 301 of 396 photos got a unanimous vote, up from 149.
- **Vote vs single seeds** (exploratory, Holm-adjusted): the vote's photo BA is 0.005–0.030
  above each seed. Only the difference with seed 3 has an uncorrected 95% CI excluding
  zero, and none is significant after Holm adjustment. As in stage E, an ensemble against
  a single model is not a like-for-like comparison.

Limitations of this result:

- **The families were not ablated.** All nine were switched on together, so this does not
  show which ones help. Leave-one-family-out runs would be separate, exploratory
  experiments, each costing 5 more seeds.
- **The choice of the grey-level families was not blind** (the caveat above): the photo
  diagnostics had already shown a grey-level shift.
- **One photo set.** All 396 photos come from two companion volumes of one textbook
  (McMurry's *Organic Chemistry*, 6th edition, and its study guide, both 2003). The improvement may not carry over to other books, print
  processes, or cameras. With no per-photo source information, this cannot be checked
  within the set.
- **One network and regime.** Only ResNet-18 full fine-tuning was trained with
  degradation. Whether it helps the frozen, partial, or from-scratch regimes is untested.
- **Bleed-through can show a ring on a negative.** The bleed-through donor is another image
  of the batch, chosen regardless of class (so that faint rings are not tied to one class).
  A negative can therefore show a faint, mirrored benzene ring from a positive donor. The
  blog figure of degradation examples shows this in two draws (2026-12-07). Settings in
  `configs/augment/photo_degradation.yaml`: applied with probability 0.2, darkening
  0.05–0.2. The label stays that of the drawn molecule, as on a real page with show-through.
  How often this happens in training, and whether it affects the models, was not measured.
- **Selection of the base regime used the photos.** Full fine-tuning was chosen as the base
  for F1 after its photo results were known (section 10). The primary comparison is still
  paired and pre-declared, but the regime choice was not blind.

---

## 9. Evaluation

> **Photo-set version.** One photo was moved to the other class folder on 2026-12-06
> (v1, 198 / 198 → v2, 199 / 197). The photo results of stages B–E (this section and
> section 10) and of stage F1 (section 8) were recorded on v1 and are kept as they were.
> Stages F2 and F4 were recorded on v2, and the stage F3 photo table was updated to v2. The
> v2 re-scores of every model, and the comparison with v1, are in the photo-set change log
> in section 10; no conclusion changed. The numbers quoted in the blog post
> (`figures_and_tables/RESULTS_TABLE.md`) are all v2.

### Shortcut-cue baselines (implemented)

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
    heteroatom count into atoms inside a ring and atoms outside every ring (added after
    run 2). A heteroatom in a ring is drawn on the ring and is part of what tells pyridine
    or thiophene from benzene, so a model may fairly use it. A label outside every ring is
    the shortcut. The two counts come from each molecule's SMILES and must add up to the
    stage-1 heteroatom count, which checks that the SMILES is the molecule drawn;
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

**Decision rule for heteroatom matching (pre-declared 2026-12-03, before any result was
seen).** The primary result is the balanced accuracy of the single `n_heteroatoms` threshold
on all validation images of the v2 default dataset (`chebi_v2`). If its 95% CI lies at or
below 0.60, the cue is weak: heteroatom matching is not adopted, and results are reported
by heteroatom count. If the point estimate is 0.70 or above, matching is adopted (data
version 3). Between the two, the human decides, also weighing the `non_ring_cues` models.
Every other number is exploratory.

**Run 1 (chebi_v2, 2026-12-04).** Primary: balanced accuracy 0.577 (95% CI 0.547–0.609),
the middle zone, so the decision is the human's. Exploratory: gradient boosting on the
non-ring cues reached 0.716 (0.688–0.744), logistic regression 0.634; heavy atoms, ring
count, ink, bond length, and line width alone were near chance (0.45–0.52); "any aromatic
ring" 0.664 and "any heteroaromatic ring → negative" 0.707. Run 1 also had an `all_cues`
set that combined aromatic and heteroaromatic ring counts; it scored 1.0 because the pair
reconstructs the label (above). That set was replaced after run 1 by the four sets above;
the primary result is unaffected. The run-1 output is kept as
`output/cue_baselines/chebi_v2_run1/`.

**Run 2 (chebi_v2, 2026-12-04, all validation images).** Gradient boosting on
`heteroatoms_and_size` reached 0.712 (0.682–0.743), the same as on all non-ring cues (0.716,
0.688–0.744); logistic regression 0.642. On `scale_and_ink`, gradient boosting reached 0.530
(0.507–0.554) and logistic regression 0.552 (0.522–0.582). The non-ring signal comes from
heteroatom count relative to molecule size, not from rendering. Because the heteroatom
count alone (0.577) and the linear model score lower, the signal is non-linear (something
like label density). `shortcut_cues` reached 0.826 (gradient boosting) and 0.821 (logistic
regression).

Run 2 left one question open. By design, 65% of negatives have an aromatic ring and no
benzene ring; those rings are mostly heteroaromatic, so they carry a heteroatom drawn on the
ring. Part of the heteroatom signal may therefore be the fair cue that tells a heteroaromatic
ring from benzene, not label density elsewhere. Run 3 adds the in-ring / outside-ring split
to find out.

**Rule for run 3 (pre-declared 2026-12-04, before run 3).** The deciding result is gradient
boosting on `nonring_heteroatoms_and_size`, all validation images:

- point estimate 0.70 or above: label density outside rings is a real shortcut, and
  heteroatom matching is adopted (data version 3), matching on heteroatoms outside rings if
  that is feasible, otherwise on the total;
- 95% CI at or below 0.60: the shortcut is weak, matching is not adopted, and results are
  reported by heteroatom count;
- between the two: the human decides, also weighing `ring_heteroatoms_and_size`.

Run 2's output is kept as `output/cue_baselines/chebi_v2_run2/`.

**Run 3 (chebi_v2, 2026-12-04, all validation images).** Deciding result: gradient
boosting on `nonring_heteroatoms_and_size`, 0.573 (0.541–0.605); logistic regression 0.581
(0.548–0.615); the count outside rings alone 0.531 (0.513–0.550). On
`ring_heteroatoms_and_size`, gradient boosting reached 0.820 (0.794–0.845) and logistic
regression 0.700 (0.668–0.729); the in-ring count alone 0.656 (0.626–0.688). The deciding
point estimate is far below 0.70, but the CI's upper end (0.605) is just above 0.60, so
under the rule the decision fell to the human.

**Decision (2026-12-04): heteroatom matching is not adopted** (section 4, step 6). Labels
outside rings are a weak shortcut. The run-2 signal came from heteroatoms drawn in rings,
mostly the ring atom that tells a heteroaromatic hard negative from benzene, which a model
should use. At the molecule level, though, "a heteroatom in some ring" is coarser than "a
letter in this hexagon": a model could learn "any heterocycle → negative". That is checked
at evaluation by reporting positives with and without ring heteroatoms separately
(section 4, step 6, evaluation rules).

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
| `predictions_test.csv` | one row per model and test image: probability, prediction, correctness, and the slice columns (`aromatic_style`, `has_aromatic_ring`, ring/non-ring heteroatoms, `heavy_atoms`) for later slicing |
| `predictions_photos.csv` | one row per model and photo: `run_id`, `model`, `image_id`, `file_path`, true label, class name, probability, prediction, correctness (the input to the majority vote and error review, section 10) |
| `metrics.csv` | one row per model, dataset and slice |
| `comparisons.csv` | pairwise tests, raw and Holm-adjusted |
| `calibration.csv` | reliability-diagram rows (bin, count, mean confidence, accuracy) |
| `gap.csv` | the synthetic-to-real gap per model, with its CI |
| `photo_index.csv` | the photo index used (IDs, paths, labels, SHA-256) |
| `summary.json` | provenance: dataset and data version, metadata hash, photo sources and class balance, threshold, bootstrap settings, seed, git commit, environment, configs |

The scoring is split from the metrics: `evaluate_scores` takes per-image probabilities, so
the CNNs (stage D) reuse the same tables by supplying their own probabilities.

**CNN experiments (stage D1):** each seed's best checkpoint is one model in the tables
(`<experiment>_seed<n>`). Checkpoints are checked against the current image metadata
(SHA-256), like the baselines. With `--baselines`, the classical baselines are scored on
the same images, so all pairwise comparisons are paired. Two extra files:

- `seed_summary.csv`: mean and SD (ddof = 1) over seeds of every metric, per dataset and
  slice;
- `primary.json`: the pre-declared primary comparison (section 8): the mean over seeds
  of the photo balanced accuracy minus the named baseline's. Its 95% CI and p-value come
  from a paired bootstrap that resamples photos and recomputes every seed's score and the
  baseline's on each resample. It is one pre-declared test, so it is not corrected for
  multiple comparisons.

### Baseline evaluation results (`baselines_chebi_v2`, 2026-12-04)

The baselines selected in section 7 were scored once. There were 1,680 test images
(840 molecules, 840 per class) and 396 photos (198 per class). Threshold 0.5, 2,000 bootstrap
resamples, 95% CIs. The numbers come from the human's run
(`output/evaluation/baselines_chebi_v2/`).

| Baseline | Val BA | Test BA (CI) | Test ROC-AUC | Photo BA (CI) | Photo ROC-AUC (CI) | Gap (CI) |
|---|---|---|---|---|---|---|
| dummy, majority class | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.000 |
| dummy, stratified (dropped afterwards) | 0.507 | 0.455 (0.431–0.477) | 0.455 | 0.513 (0.462–0.560) | 0.513 | −0.058 (−0.112 to −0.001) |
| logistic regression, pixels | 0.544 | 0.539 (0.515–0.564) | 0.549 | 0.515 (0.505–0.529) | 0.537 (0.509–0.565) | 0.024 (−0.004 to 0.050) |
| logistic regression, HOG | 0.566 | 0.570 (0.546–0.594) | 0.599 | 0.508 (0.495–0.521) | 0.515 (0.458–0.571) | 0.063 (0.034–0.091) |
| gradient boosting, HOG | 0.591 | 0.588 (0.564–0.613) | 0.627 | 0.556 (0.509–0.597) | 0.560 (0.503–0.614) | 0.032 (−0.018 to 0.084) |

BA = balanced accuracy. Gap = test BA − photo BA.

What the results show:

- **Selection did not overfit validation.** Test scores are within 0.01 of the validation
  scores. On the test split, both HOG models beat the majority-class dummy (Holm-adjusted
  p < 0.001 by both tests). Logistic regression on pixels does by paired bootstrap
  (adjusted p = 0.005) but not by McNemar (adjusted p = 0.087). The two HOG models cannot
  be told apart (adjusted p = 0.22 by paired bootstrap, 0.24 by McNemar).
- **On the photos, no baseline is shown to beat chance after correction.** Gradient
  boosting on HOG has the only CIs that exclude 0.5, and only just. Against the
  majority-class dummy, its Holm-adjusted p-values are 0.21 (paired bootstrap) and 0.46
  (McNemar). It is suggestive at most.
- **Two models put almost every photo in one class.**
  - Logistic regression on pixels predicts "no benzene ring" for 390 of 396 photos (6 true
    positives, 0 false positives).
  - Logistic regression on HOG predicts "benzene ring" for 389 (196 true positives, 193
    false positives).

  The domain shift moves nearly all photos to one side of the decision boundary. This
  probably comes from overall grey level for pixels, and from edges caused by texture and
  lighting for HOG. These are hypotheses, not tested. Their photo ROC-AUCs (0.537, 0.515)
  show that the photos are barely ranked either. The threshold stays fixed at 0.5 (it may
  not be tuned on photos), so ROC-AUC is reported beside balanced accuracy as the
  threshold-free measure. The same collapse is a failure mode to check for in the CNNs.
- **The small gaps reflect a floor effect, not good transfer.** A model near chance on
  synthetic data has little to lose on photos. Only logistic regression on HOG has a gap
  whose CI excludes 0. The gap becomes informative for models well above chance on
  synthetic data.
- **The stratified dummy is not a usable chance reference.**
  - The bootstrap CIs resample molecules or photos but hold each model's predictions
    fixed. They do not include the dummy's own randomness, so one random draw can fall
    outside 0.5. Its test score (0.455) and its "significant" difference from the
    majority-class dummy (McNemar, adjusted p = 0.04) come from one draw.
  - **Explained (2026-12-04).** scikit-learn's stratified dummy reseeds its random
    generator from the fixed seed on every `predict_proba` call. The validation and test
    splits both have 1,680 images, so the dummy made **the same 1,680 guesses on both**,
    and only the labels differ. The guesses never depend on the image, and no label
    information can reach them. Those guesses happen to contain exactly 840 "benzene ring"
    predictions (about a 2% chance). With 840 true positives, that forces equal
    false-positive and false-negative counts, so the symmetry follows. The score itself is
    one chance draw: 764 of 1,680 correct, against an expected 840 ± 20.5. That is
    z ≈ −3.7, two-sided p ≈ 2 × 10⁻⁴, and it was noticed only after looking at many
    numbers. The validation score (0.507) and the test score (0.455) are the same guesses
    against different labels, not two independent draws. This is not a bug or leakage.
  - The majority-class dummy (exactly 0.5) is the chance reference. Random guessing has a
    known spread: balanced accuracy 0.5 ± 0.012 (one SD) on the 1,680 test images and
    ± 0.025 on the 396 photos. That band shows the spread better than the stratified
    dummy's single draw.
  - **Decision (2026-12-04):** the stratified dummy was removed from
    `configs/experiment/baselines.yaml`. The tables above are from the run that still
    included it and are kept as recorded. Its photo evaluation stays in
    `output/evaluation/photo_evaluations.csv`, as every photo evaluation does.

### Small CNN evaluation results (`small_cnn_mixed`, run 3, 2026-12-05)

The five run-3 checkpoints (section 8) were scored once on the synthetic test split and
the photos, alongside the classical baselines. The numbers come from the human's run
(`output/evaluation/small_cnn_mixed/`). Mean ± SD over the 5 seeds:

| Dataset and slice | Balanced accuracy | ROC-AUC | ECE |
|---|---|---|---|
| test, all | 0.938 ± 0.005 | 0.983 ± 0.003 | 0.025 |
| test, circle images | 0.947 ± 0.006 | 0.985 ± 0.001 | 0.025 |
| test, Kekulé images | 0.929 ± 0.005 | 0.980 ± 0.004 | 0.032 |
| test, negatives with an aromatic ring (recall) | 0.922 ± 0.008 | — | 0.039 |
| test, negatives without an aromatic ring (recall) | 0.979 ± 0.010 | — | 0.020 |
| test, positives with ring heteroatoms (recall) | 0.932 ± 0.010 | — | 0.038 |
| test, positives without ring heteroatoms (recall) | 0.949 ± 0.020 | — | 0.029 |
| **photos** | **0.499 ± 0.001** | 0.496 ± 0.039 (from logits) | 0.500 |

The photo ROC-AUC comes from the re-run that ranks by raw logits ("Logits and the photo
diagnostic" below). The first run, ranking by saturated probabilities, gave 0.498 ± 0.003.
The test-split values were checked against the re-run's `metrics.csv` (logit-ranked) and
are unchanged at the precision shown: the test probabilities were not saturated.

For comparison, gradient boosting on HOG scored 0.588 on the test split and 0.556 on the
photos (section 9, "Baseline evaluation results").

**Primary comparison (pre-declared in section 8).** Small CNN, mixed condition,
seed-averaged photo balanced accuracy 0.499, against gradient boosting on HOG at 0.556.
The difference is −0.056 (95% CI −0.100 to −0.011), paired bootstrap p = 0.016. **The
pre-declared primary result is that the small CNN did worse than the best classical
baseline on the photos.** It stands as the primary result. Later changes (for example
the stage F augmentations) are new, separately reported conditions, and every photo
evaluation is in `output/evaluation/photo_evaluations.csv`.

What the results show:

- **The CNN learned the task on synthetic data.** Test balanced accuracy is 0.93–0.95 per
  seed, against 0.59 for the best classical baseline, with good calibration (ECE 0.025).
  Test scores are about 0.01 below validation, as expected from picking the best epoch.
- **Circle images are slightly easier than Kekulé images** (0.947 vs 0.929). The textbook
  photos use alternating double bonds.
- **Errors fall on the hard cases:** negatives with an aromatic ring (such as pyridine) have
  the lowest recall (0.92); negatives without one are almost always right (0.98).
- **On the photos, every seed collapses to one class, at full confidence.**
  - Every seed predicts "benzene ring" for 196–198 of the 198 non-benzene photos.
  - In seeds 0, 2, 3, and 4, every photo gets a probability above 0.999, and most get
    exactly 1.0 (the logit is so large that the probability rounds to 1). Only seed 1
    gives any photo a probability below 0.5.
  - On the test split the same models spread their probabilities normally.
  - The synthetic-to-real gap is 0.43–0.45 per seed.
- **The CNN does not rank the photos either.** The first run's photo ROC-AUC of 0.50 could
  have been a tie artifact, because probabilities that round to exactly 1.0 lose their
  ranking. Ranked by raw logits, it is still 0.496 ± 0.039 (per seed 0.439–0.544; every
  seed's 95% CI contains or lies below 0.5). Gradient boosting on HOG reaches 0.560
  (0.502–0.617). The CNN's failure on the photos is real, not a measurement artifact.
- **First hypothesis (ink density), not supported.** The renders are black lines on pure
  white; the photos have grey paper, shadows, texture, and angled lighting. The first
  hypothesis was that, with global average pooling, features that respond to dark area
  fire across a whole photo and push the logit toward "benzene ring" through an
  ink-density cue. The photo diagnostic found the opposite direction: darker photos get
  *lower* logits (section 9, "Photo diagnostic results").

### Logits and the photo diagnostic (implemented, 2026-12-05)

Both changes re-score the **same frozen checkpoints**. Neither adds a model variant,
changes the threshold, or tunes anything on the photos.

**Raw logits in the evaluation.**
- For networks, the prediction tables now have a `logit` column (the network's raw
  output). Probabilities are `sigmoid(logit)`, computed in float64. Baselines have no
  logit, so the column is empty for them.
- ROC-AUC, PR-AUC, and the ROC-AUC CI use the logits when a model has them. The ranking is
  the same as with probabilities, except that logits keep apart images whose probabilities
  round to exactly 0 or 1. `metrics.csv` records which score was used (`rank_score`:
  `logit` or `probability`).
- Balanced accuracy and every thresholded metric still come from the probabilities at 0.5
  (logit ≥ 0).
- The human re-ran the `small_cnn_mixed` evaluation with `--overwrite` (2026-12-05). It
  reproduced the per-seed photo balanced accuracies (0.5, 0.497, 0.5, 0.5, 0.5) and the
  primary comparison exactly (−0.056, 95% CI −0.100 to −0.011, p = 0.016). Only the rank
  metrics changed. The re-run is in `photo_evaluations.csv` as a second evaluation of the
  same models.

**Photo diagnostic** (`aliciadata_vision.evaluation.photo_diagnostics`). It tests the
hypothesis above descriptively. For every test-split image and every photo, it measures a
few global statistics on the preprocessed image the network sees, scaled to [0, 1]:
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
- A positive within-label correlation between dark fraction and logit on the photos, with
  the photos outside the test range, would have supported the ink-density explanation.
- Even then it would not prove it: correlation is not cause, and the photos differ in many
  ways at once (CLAUDE.md, section 3).
- The causal test is an intervention: a declared stage F condition, such as degradation
  augmentation or binarization, chosen on synthetic validation data and then evaluated on
  the photos.
- The diagnostic reads the test split, which has already been used for final evaluation,
  for description only.

### Photo diagnostic results (`small_cnn_mixed`, 2026-12-05)

From the human's run (`output/evaluation/small_cnn_mixed/diagnostics/`), on 1,680 test
images and 396 photos. Almost nothing is padded (no renders, 3 photos), so the "content"
statistics equal the whole-image ones.

**Coverage: the photos lie entirely outside the renders in grey level.**

| Statistic | Test 1st–99th percentile | Photos below | Photos above | Photos inside |
|---|---|---|---|---|
| Mean grey level | 0.942–0.993 | 396 | 0 | 0% |
| Dark-pixel fraction | 0.006–0.058 | 0 | 346 | 13% |
| SD of grey level | 0.058–0.214 | 14 | 0 | 96% |

Every photo is darker overall than 99% of the renders, and most have more dark pixels.

**Spearman correlation with the seed-averaged logit, within each label:**

| Statistic | Photos, label 0 | Photos, label 1 | Test, label 0 | Test, label 1 |
|---|---|---|---|---|
| Mean grey level | +0.46 | +0.41 | +0.17 | +0.08 |
| Dark-pixel fraction | −0.24 | −0.13 | −0.17 | −0.09 |
| SD of grey level | −0.37 | +0.03 | −0.15 | −0.11 |

With 198 photos per label, |ρ| above about 0.14 is unlikely by chance. Mean grey level and
dark fraction overlap heavily, so they are not independent evidence.

What this shows:
- **The ink-density hypothesis is not supported.** Darker photos get *lower* logits, not
  higher. Brighter photos, nearer the renders in grey level, get higher logits.
- **The photos are off the training distribution in grey level, and the network calls all
  of them "benzene ring".** Within the photos, its logits follow brightness (ρ ≈ 0.4–0.46)
  while it does not separate the classes (ROC-AUC 0.496).
- On the renders, grey level barely tracks the logit (|ρ| ≤ 0.17 within labels).
- **Limits.** These are correlations. A confound such as the source book could drive both
  brightness and logit, and there is no per-photo information to check that (CLAUDE.md,
  section 3). Why off-distribution images land on the positive side is not established.
  The ResNet-18 trained from scratch puts every photo on the positive side in some seeds
  and on the negative side in others (below), so the side is not fixed by the task.

**Caution for stage F.** This diagnostic makes grey-level conditions (contrast
normalization, binarization, paper-tint and lighting augmentation) the obvious next step.
Choosing them after seeing photo statistics and photo logits lets the photos influence
which methods are tried, and the stage F write-up must say so. The choice can also be
justified without the photos: printed paper photographed under room light is not
pure white. Whatever is tried, settings are chosen on synthetic validation data only, and
every variant evaluated on the photos is reported (`photo_evaluations.csv`).

### ResNet-18 evaluation results (stage D2, 2026-12-05)

The best checkpoints of all 20 ResNet-18 runs (section 7) were scored once on the
synthetic test split and the photos, with the classical baselines alongside. All four
regimes are **exploratory**: the pre-declared primary comparison remains the small CNN's
(section 8, result above). From the human's runs (`output/evaluation/resnet18_*_mixed/`).
Mean ± SD over 5 seeds:

| Regime | Test balanced accuracy | Test ROC-AUC | **Photo balanced accuracy** | Photo ROC-AUC | Photo ECE | Gap (test − photo) |
|---|---|---|---|---|---|---|
| (a) frozen + linear head | 0.710 ± 0.001 | 0.785 ± 0.001 | 0.552 ± 0.012 | 0.710 ± 0.012 | 0.266 | 0.159 |
| (b) partial (layer4) | 0.877 ± 0.002 | 0.947 ± 0.002 | 0.684 ± 0.030 | 0.828 ± 0.026 | 0.245 | 0.193 |
| (c) full fine-tuning | 0.965 ± 0.004 | 0.993 ± 0.001 | 0.720 ± 0.134 | 0.857 ± 0.070 | 0.183 | 0.245 |
| (d) random initialization | 0.957 ± 0.003 | 0.989 ± 0.001 | 0.504 ± 0.008 | 0.592 ± 0.091 | 0.490 | 0.453 |
| *small CNN (reference)* | *0.938 ± 0.005* | *0.983 ± 0.003* | *0.499 ± 0.001* | *0.496 ± 0.039* | *0.500* | *0.44* |
| *gradient boosting, HOG* | *0.588* | *0.627* | *0.556* | *0.560* | *0.168* | *0.032* |

Photo ROC-AUC is ranked by logits for the networks.

Per seed, photo balanced accuracy:

| Regime | Seeds 0–4 |
|---|---|
| (a) frozen | 0.561, 0.556, 0.556, 0.530, 0.556 |
| (b) partial | 0.641, 0.687, 0.667, 0.710, 0.715 |
| (c) full | 0.770, 0.616, 0.558, 0.894, 0.760 |
| (d) scratch | 0.500, 0.500, 0.500, 0.500, 0.518 |

**Paired comparisons with gradient boosting on HOG on the photos** (exploratory; McNemar,
Holm-adjusted within each evaluation, not across the four):
- (b): better in seeds 1, 3, and 4 (adjusted p = 0.007, 0.0006, 0.0005); not in seeds 0
  and 2 (0.36, 0.053).
- (c): better in seeds 0, 3, and 4 (adjusted p < 1e-7); not in seeds 1 and 2 (both 1.0).
- (a) and (d): no seed differs (adjusted p ≥ 0.5).

What the results show:
- **ImageNet pretraining is what transfers to the photos.** The two regimes that start
  from ImageNet weights and adapt them, (b) and (c), are the first models in the project
  to rank the photos well above chance (ROC-AUC 0.83 and 0.86). The same architecture from
  random initialization, (d), fails on the photos like the small CNN (0.50), although on
  the synthetic test split (c) and (d) are almost equal (0.965 vs 0.957). The synthetic
  test score does not predict photo performance.
- **The frozen backbone transfers its ranking but not its decisions.** (a) ranks the
  photos better than chance (0.71) yet predicts "benzene ring" for 169–184 of the 198
  non-benzene photos: its photo logits are shifted toward the positive side.
- **Seeds matter enormously for full fine-tuning.** (c)'s photo balanced accuracy ranges
  from 0.558 to 0.894 across seeds that score 0.959–0.969 on the test split. Synthetic
  validation cannot tell these seeds apart, so no seed can be chosen for the photos without
  using the photos (CLAUDE.md, section 2). The result is the mean over seeds, 0.720 ±
  0.134, not the best seed. This is the underspecification problem: many models fit the
  synthetic data equally well but differ out of distribution.
- **Decisions still lag behind ranking.** In (b) and (c), photo ROC-AUC (0.83–0.86) is
  well above balanced accuracy (0.68–0.72), and most errors are false positives (e.g.
  (b): 102–135 non-benzene photos called "benzene"). The photo logits are shifted relative
  to the 0.5 threshold. Adjusting the threshold on the photos is not allowed (section 2); a
  threshold fixed on synthetic data, or a declared, cross-validated calibration experiment
  on the photos, would be separate conditions.
- **Random initialization puts the photos at an arbitrary extreme.** Seeds 0 and 3 of (d)
  call every photo "benzene ring", seeds 1 and 2 call every photo "no benzene ring", and
  seed 4 almost every photo "no benzene ring". The from-scratch networks agree on the
  renders and disagree completely on the photos.

### ResNet-18 photo diagnostic results (2026-12-05)

The photo diagnostic (section 9) was run on all four regimes. Coverage is the same as for
the small CNN (it depends only on the images): no photo lies inside the renders' range of
mean grey level, and 13% inside their range of dark-pixel fraction.

**Seed-averaged logit, mean (10th–90th percentile), by dataset and label:**

| Model | Test, no ring | Test, ring | Photos, no ring | Photos, ring |
|---|---|---|---|---|
| (a) frozen | −0.35 (−1.5 to 0.7) | 0.63 (−0.5 to 1.8) | 1.26 (−0.1 to 2.6) | 2.11 (0.7 to 3.3) |
| (b) partial | −6.1 (−11.3 to 0.2) | 6.7 (−0.7 to 14.0) | 1.07 (−4.0 to 6.4) | 6.81 (2.3 to 11.0) |
| (c) full | −9.1 (−12.7 to −4.6) | 10.6 (4.6 to 16.3) | −0.41 (−2.8 to 2.2) | 4.23 (0.9 to 7.8) |
| (d) scratch | −9.7 (−12.7 to −5.6) | 14.0 (6.0 to 22.5) | 11.4 (9.1 to 13.7) | 12.2 (10.0 to 15.1) |
| *small CNN* | *−5.8 (−9.2 to −1.7)* | *8.4 (2.0 to 17.3)* | *112 (99 to 125)* | *111 (99 to 123)* |

**Spearman correlation with the seed-averaged logit, within each label, on the photos**
(no ring / ring):

| Model | Mean grey level | Dark-pixel fraction |
|---|---|---|
| (a) frozen | −0.10 / −0.03 | +0.06 / +0.14 |
| (b) partial | +0.00 / +0.03 | −0.01 / −0.16 |
| (c) full | +0.02 / +0.14 | +0.03 / −0.11 |
| (d) scratch | −0.52 / −0.51 | +0.64 / +0.65 |
| *small CNN* | *+0.46 / +0.41* | *−0.24 / −0.13* |

On the test split, every model's within-label correlations are |ρ| ≤ 0.21.

What this shows:
- **The pretrained regimes keep the photos in a sensible logit range and separate the
  classes there.** In (c), the photo classes are about 4.6 logits apart (−0.4 vs 4.2),
  compressed relative to the renders (−9.1 vs 10.6) and shifted toward "benzene ring",
  which explains the false positives at the 0.5 threshold. The small CNN's photo logits
  (about 112) lie far beyond anything it produced on renders (90th percentile about 17).
- **Pretrained features barely track grey level on the photos** (|ρ| ≤ 0.16), while both
  from-scratch networks do, strongly and in **opposite directions**: darker photos get
  higher logits in ResNet-18 (d) (ρ ≈ +0.64 for dark fraction) and lower logits in the
  small CNN (ρ ≈ −0.24). A network trained from scratch on black-on-white renders appears
  to use global grey level on images far outside its training range, in a direction that
  depends on the architecture and the seed.
- **Caveats.** For (d), seed-averaging mixes seeds whose photo logits have opposite signs,
  so its mean logit summarizes the seeds poorly; the strong correlations may come mostly
  from the seeds with the largest logits. All of these are correlations, with the
  confounds noted for the small CNN's diagnostic.

**Implication for stage F.** Pretraining narrowed the gap that the grey-level shift
created, but did not close it. Grey-level conditions (contrast normalization,
binarization, tint and lighting augmentation) remain natural next conditions, now with a
from-scratch vs pretrained contrast to test them on. The caution above applies: these
conditions were suggested by photo statistics, and the write-up must say so.

### General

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
- **Ring regions** (implemented: `aliciadata_vision.utils.regions`). Stage 4 stores, for each
  image, every ring's polygon (its atoms' drawn positions, in ring order) and bounding box
  (grown by half a line width), in image pixels with the origin at the top-left:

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

### Interpretability: Grad-CAM (stage F3, implemented 2026-12-06)

`aliciadata_vision.evaluation.attribution`, driven by
`configs/attribution/gradcam_full_degradation.yaml`. The config explains ResNet-18 full
fine-tuning with degradation off (`resnet18_full_mixed`) and on
(`resnet18_full_mixed_degrade`), all 5 seeds' best checkpoints.

**Question.** Do the networks call "benzene ring" because of the ring? And did degradation
training (section 8) change *where* they look, or only how they decide?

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

**Pre-declared primary comparison (2026-12-06, before any attribution was computed):**
`ring_mass`, averaged over the 5 seeds per test positive and then over images, degradation
on minus off. Test: paired bootstrap over molecules, so each molecule's Kekulé and circle
images move together. Everything else is exploratory: the other scores, the per-style and
correct/incorrect slices, the photo maps, and the sanity check.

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

**Results (run 2026-12-06, `output/attribution/gradcam_full_degradation/`).** 840 test
positives (420 molecules, each in both styles), 5 seeds per experiment, every image with a
benzene region.

*Primary comparison (pre-declared).*

| | Off (`resnet18_full_mixed`) | On (`resnet18_full_mixed_degrade`) |
|---|---|---|
| `ring_mass`, seed-mean maps | 0.133 | 0.145 |
| `ring_mass` per seed, mean ± SD | 0.134 ± 0.002 | 0.145 ± 0.007 |

- **Difference (on − off):** +0.011, 95% CI 0.010 to 0.012 (paired bootstrap over
  molecules, 2,000 resamples, p < 0.0005).
- **Seed spread:** the lowest seed with degradation (0.137) is above the highest seed
  without (0.136).
- **Caveat on the interval:** the bootstrap resamples molecules only, so it leaves out
  seed-to-seed variation. The seed spread is the better guide to how stable the effect is.
- **Size of the effect:** real but modest, about 8% relative. Both models put about 3 times
  their area's share of the map on the ring (`ring_area` 0.046).

*Exploratory scores (seed-mean maps, all 840 test positives).*

| Score | Off | On |
|---|---|---|
| `pointing_hit` | 0.626 | 0.667 |
| `enrichment` | 3.12 | 3.43 |
| `iou` | 0.386 | 0.424 |
| `edge_mass` (band area ≈ 0.51) | 0.295 | 0.271 |

- **By depiction style:** the gain is the same for both styles (`ring_mass` +0.012 circle,
  +0.011 Kekulé). Pointing is lower for Kekulé than for circle in both experiments
  (off 0.60 vs 0.65; on 0.64 vs 0.70).
- **Missed test positives without degradation (22–31 per seed):**
  - the maps sit on the border: `edge_mass` 0.46–0.60, against 0.28–0.29 for correct images;
  - `ring_mass` is 0.07–0.10.
- **Missed test positives with degradation:** more mixed. Empty maps (no positive evidence
  for "benzene" anywhere) occur almost only here: 19 image-seed pairs with degradation,
  3 without.
- **Synthetic contact sheets:** the seed-mean maps of the two experiments look almost the
  same at this 7 × 7 resolution.

*Sanity check (seed 0, 200 test positives).*
- **Correlation:** the trained maps are essentially uncorrelated with the randomized
  network's. Spearman mean 0.014 without degradation and 0.013 with it; median 0.02 for both.
- **Empty random maps:** 85 of the randomized network's 200 maps are empty, so the
  correlation is undefined for them (85 and 86 images).
- **Ring mass:** randomized 0.034, against 0.127 (off) and 0.147 (on). The randomized
  network is below even `ring_area`.
- **Verdict:** the maps depend on the learned weights.

*Photos (qualitative).* This is Claude's reading of the contact sheets, not error
categories recorded by the human.
- **Correct positives:**
  - With degradation: compact maps centred on the ring, in nearly every sampled photo.
  - Without degradation: also on the ring for most confident photos. Lower-probability
    photos have diffuse maps, often on a substituent label or the top edge.
- **False positives with degradation (35):** the peak is usually on one of two things:
  - an atom-label group beside a ring (`CH3`, `OCH3`, `CH2OH`, `CHCl3`, `CH(CH3)2`);
  - a six-membered ring drawn with one or two C=C bonds (cyclohexenes, cyclohexadienes).

  A few peaks sit on caption text.
- **False positives without degradation (74):** the maps are broader, and often spread
  over text bands or the top of the photo.
- **Photo `edge_mass` by vote outcome** (photo set v2;
  `output/attribution/gradcam_full_degradation/summary_photos.csv`). Under v1 one photo
  sat in different cells (Off: TP 193, FP 74; On: FN 8, TN 163); moving it to the
  no-benzene folder changed only the FP mean without degradation (0.48 → 0.47).

  | Outcome | Off: n | Off: mean (median) | On: n | On: mean (median) |
  |---|---|---|---|---|
  | TP | 192 | 0.38 (0.40) | 190 | 0.28 (0.28) |
  | FP | 75 | 0.47 (0.47) | 35 | 0.40 (0.40) |
  | FN | 5 | 0.55 (0.56) | 7 | 0.31 (0.32) |
  | TN | 124 | 0.61 (0.61) | 164 | 0.59 (0.59) |
  | All | 396 | 0.47 (0.47) | 396 | 0.41 (0.38) |

  - **Chance level:** the border band covers 0.515 of the image.
  - **Empty maps:** none without degradation. With degradation, 11, all TN (under v1: 10 TN
    and 1 FN; the moved photo has an empty map).
  - **Paired comparison:** only the "All" row covers the same photos in both experiments.
    The outcome rows hold different photos per experiment, so read them as descriptions,
    not paired comparisons. No test was run on this table.
  - **Photos called benzene (TP, FP):** with degradation, the evidence for "benzene" sits
    further from the border. TP moves well below chance (0.38 → 0.28). FP moves from close
    to chance to below it (0.47 → 0.40), which matches the sheets: the FP peaks sit on
    interior labels or rings, not on captions.
  - **FN:** without degradation the maps lean to the border (0.55). With degradation they
    are central (0.31). Both cells are tiny (5 and 7 photos). Close-ups where the ring fills
    the frame would fit central maps, but the error review (below) found few of them.
  - **TN:** high in both experiments (about 0.6). The map explains the benzene output, so
    for a photo called negative it shows where the weak positive evidence lies, not what
    drove the "no" decision. TN `edge_mass` is therefore not a sign of a border shortcut.
  - **Reproducibility:** the re-run reproduced `primary.json` and `sanity.csv` exactly.
- **False negatives with degradation (7 in photo set v2; the sheets first reviewed, under
  v1, showed 8):**
  - First impression from the sheets: mostly close-up crops where the ring fills the frame,
    which suggested scale as the cause.
  - **The error review does not support this** (section 10; `figures_and_tables/ERROR_REVIEW.md`,
    photo set v2, 2026-12-08). The human categorized the vote's 7 false negatives as
    `poor_photo_quality` 5, `close_up_scale` 1, and `unusual_depiction` 1. Scale accounts
    for one false negative per model, not most of them.
  - Four of them (0088, 9786, 9831, 9843) are also missed without degradation.

**Limitations.**
- **Resolution:** a 7 × 7 grid at 224 px, about one ring per cell. The scores measure which
  region drove the decision, not which bonds.
- **Single method:** Grad-CAM only; no second attribution method to cross-check against.
- **No photo scores:** there are no photo ring masks, so the photo findings are qualitative.
- **Summary maps:** the photo maps are seed means.
- **Shortcut on photos:** the false-positive peaks on substituent labels suggest that
  "ring-adjacent atom label" is a partial shortcut. That is a hypothesis from the sheets,
  not a measured result. The error review is consistent with it: the human put
  `ring_adjacent_label` on 42 of 75 false positives without degradation and 25 of 35 with
  it (`figures_and_tables/ERROR_REVIEW.md`). Those categories are judgments made while
  looking at the errors, so they describe the errors; they do not test the shortcut.

### Robustness to test-time corruptions (stage F2, implemented 2026-12-06)

**Question.** How fast does each trained model's accuracy fall when the synthetic test
images are corrupted? And does F1's degradation training help against corruptions it was
**not** trained on?

**Method** (`aliciadata_vision.evaluation.robustness`, corruptions in
`aliciadata_vision.evaluation.corruptions`, config `configs/robustness/corruptions_v1.yaml`):
- **Scope:** no model is retrained, selected, or tuned, and the photos are not used. Their
  existing evaluation results are read only, for the exploratory comparison below.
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
  contact sheets of earlier stages had been seen, as for F1.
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

**Pre-declared primary comparison (2026-12-06, before any F2 result).**
- **Score:** `unseen` aggregate robustness, seed mean.
- **Comparison:** `resnet18_full_mixed_degrade` minus `resnet18_full_mixed`.
- **Test:** paired bootstrap over molecules.
- **It asks:** does F1's degradation training generalize beyond the effects it was trained
  on?
- **Everything else is exploratory:**
  - the `f1_overlap` and `all` scopes;
  - the per-kind curves;
  - the other four regimes;
  - the comparison with photo accuracy across experiments. With 6 experiments this is a
    6-point Spearman correlation, so it is descriptive only.

**Checks.**
- **Clean consistency:** the clean condition's logits are compared with each experiment's
  stage D/F evaluation (`summary.json`, `clean_check`, the largest absolute logit
  difference). It should be near 0.
- **Example figures:** they show two seeded random test positives under every condition,
  so the severities can be checked by eye.

**Results (run 2026-12-06, `output/robustness/corruptions_v1/`, CUDA).**

*Primary comparison (pre-declared).* `unseen` aggregate robustness, seed mean:

| | Off (`resnet18_full_mixed`) | On (`resnet18_full_mixed_degrade`) |
|---|---|---|
| `unseen` robustness | 0.878 ± 0.010 | 0.911 ± 0.003 |
| Clean test BA (context) | 0.965 | 0.971 |

- **Difference (on − off):** +0.033, 95% CI 0.030 to 0.036 (paired bootstrap over 840
  molecules, p < 0.0005).
- **Every unseen kind favours degradation on** (kind means):

  | Kind | Off | On | Difference |
  |---|---|---|---|
  | `salt_pepper` | 0.663 | 0.825 | +0.162 |
  | `zoom_out` | 0.880 | 0.908 | +0.028 |
  | `zoom_in` | 0.946 | 0.966 | +0.020 |
  | `rotation` | 0.939 | 0.957 | +0.018 |
  | `page_wave` | 0.942 | 0.957 | +0.016 |
  | `line_thicken` | 0.677 | 0.693 | +0.016 |
  | `translation` | 0.956 | 0.970 | +0.013 |
  | `hflip` | 0.942 | 0.955 | +0.013 |
  | `vflip` | 0.953 | 0.963 | +0.011 |

  The clean gap is +0.006, so part of each difference is just higher clean accuracy.
- **Concentration in one kind:** much of the effect comes from `salt_pepper`. It is the
  "unseen" kind closest to an F1 family (Gaussian noise). Leaving it out, as an
  exploratory check computed by hand from the kind means with no CI, the `unseen`
  difference is +0.017. Leaving out `line_thicken` instead gives +0.035.

*Caveat found in the example figures.* `line_thicken` at 3–5 px fills the rings into
solid blobs, so the drawing no longer shows a ring. Those severities test ink spread past
the point where the label can be read from the image, not robustness. At radius 3 all six
regimes sit at 0.53–0.65. This was not foreseen when the severities were set. The
pre-declared comparison keeps them, and excluding the kind changes little (above).

*Exploratory: all regimes* (seed mean; robustness relative to clean in brackets).

| Regime | Clean | Unseen | F1-overlap | Photos (v2) |
|---|---|---|---|---|
| Small CNN | 0.938 | 0.782 (0.83) | 0.566 (0.60) | 0.499 |
| ResNet-18 frozen | 0.710 | 0.651 (0.92) | 0.639 (0.90) | 0.554 |
| ResNet-18 partial | 0.877 | 0.779 (0.89) | 0.704 (0.80) | 0.688 |
| ResNet-18 full | 0.965 | 0.878 (0.91) | 0.782 (0.81) | 0.718 |
| ResNet-18 scratch | 0.957 | 0.842 (0.88) | 0.688 (0.72) | 0.504 |
| ResNet-18 full + degradation | 0.971 | 0.911 (0.94) | 0.904 (0.93) | 0.876 |

- **Collapse to one class:** the small CNN falls to 0.50 under contrast, Gaussian noise
  and salt-and-pepper. The scratch ResNet falls to 0.52 under contrast. Both are near
  0.50 on the photos.
- **Contrast for full fine-tuning without degradation:**
  - It collapses (0.67 at factor 0.4), with a very large seed spread (SD 0.12).
  - Its seeds also differ most on the photos (0.56–0.89).
  - Post hoc, read by hand from `metrics.csv`, so exploratory only: the two seeds weakest
    under contrast 0.4 (seeds 2 and 1, BA 0.51 and 0.57) are also its two weakest on the
    photos. The Spearman correlation is 0.70 over 5 seeds.
- **Degradation model under its trained effects:** nearly flat under contrast (0.958 at
  0.2), noise and JPEG, as expected from its training. Downsampling at factor 4 and above
  still breaks it (0.65 and 0.57).
- **Zoom out:** the hardest geometric kind for every regime. The drawing shrinks below the
  scales seen in training.

*Exploratory: robustness vs photo accuracy across the 6 regimes* (Spearman,
`photo_correlation.csv`).
- **Correlations:**
  - `f1_overlap` aggregate, `gaussian_blur` and `contrast`: ρ = 0.94;
  - `hflip` and `downsample`: 0.83;
  - `unseen` aggregate and clean accuracy: 0.54.
- **How far this goes:**
  - With 6 points and 18 measures, none of this is a test.
  - The F1-overlap kinds were chosen to imitate photos, so a high correlation is
    expected.
  - It rests mostly on the degradation model being best on both.
- **What it is consistent with:** photo accuracy tracks robustness to photometric
  degradation more than robustness to geometric change or clean accuracy.

*Checks.*
- **Clean check (largest logit difference from the stage D/F evaluations):** 0.002–0.020.
  - These are small differences, against typical logits of several units.
  - They are larger than float rounding. They are likely CUDA kernel differences between
    batch sizes (128 here, 64 in evaluation).
  - Clean seed-mean balanced accuracy matches the evaluation's closely (full fine-tuning:
    0.9650 here, 0.9649 in evaluation).
- **Example figures:** they show the intended corruptions. Zoom-in at 1.4–1.5 crops the
  drawing edge, and translation 0.25 moves it partly off the canvas.
- **Positives dropped:** up to 200 of 840 (zoom-in 1.5) and 112 (translation 0.25);
  details in `conditions.csv`.

**Limitations.**
- **No distribution-shift tests:** an unseen depiction style, a held-out scaffold family,
  and a different renderer are not tested. The first needs the style-only models, the
  second a scaffold split and retraining, and no second renderer is available.
- **Single shifts:** each corruption is applied alone. Photos combine several effects at
  once.

### Learning curves (stage F4, implemented 2026-12-06)

**Question.** How much does ImageNet pretraining help as the training set shrinks? And how
do the synthetic test score and the photo score, and the gap between them, change with
training-set size?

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

**Primary comparison** (pre-declared 2026-12-06, before any learning-curve run): on the
synthetic test split, seed-mean balanced accuracy of `pretrained_full` minus `scratch` at
each size, averaged over the six sizes (each size weighs the same); paired bootstrap over
test molecules; one test, no multiplicity correction. The test split rather than the
photos, because the question is about data efficiency on the task the networks were
trained for, and the test split's 840 molecules give much tighter intervals than 396
photos.

**Exploratory:** every photo result, the gap, the degradation regime, and the pairwise
regime differences at each size (Holm-adjusted within each dataset).

**Cost.** 15 new experiments x 5 seeds = 75 runs. With the step floor, each run costs
about as much as a full-data run of the same regime, plus validation once per epoch.

**Results** (`output/learning_curves/resnet18_v1/`, 75 new runs, 2026-12-07; photo set v2).

*Primary:* pretrained full fine-tuning minus scratch, synthetic test balanced accuracy
averaged over the six sizes: **+0.154** (95% CI 0.143–0.164, p < 0.001; 0.858 vs 0.704).

Seed-mean balanced accuracy (photo ROC-AUC from the logits in brackets):

| Molecules per class | 50 | 100 | 250 | 500 | 1,000 | 1,960 |
|---|---|---|---|---|---|---|
| Test: pretrained full | 0.742 | 0.782 | 0.824 | 0.900 | 0.933 | 0.965 |
| Test: scratch | 0.535 | 0.537 | 0.593 | 0.709 | 0.890 | 0.957 |
| Test: pretrained + degradation | 0.738 | 0.803 | 0.885 | 0.924 | 0.956 | 0.971 |
| Pretrained minus scratch (test) | +0.207 | +0.245 | +0.231 | +0.190 | +0.043 | +0.008 |
| Photos: pretrained full | 0.495 (0.52) | 0.574 (0.70) | 0.501 (0.67) | 0.539 (0.71) | 0.580 (0.77) | 0.718 (0.85) |
| Photos: scratch | 0.500 (0.56) | 0.500 (0.58) | 0.501 (0.55) | 0.500 (0.47) | 0.515 (0.59) | 0.504 (0.59) |
| Photos: pretrained + degradation | 0.562 (0.58) | 0.649 (0.72) | 0.789 (0.89) | 0.856 (0.96) | 0.834 (0.97) | 0.876 (0.97) |

*Reading (everything after the primary is exploratory):*
- **Pretraining matters most when data are scarce.** The advantage is +0.19 to +0.25 up
  to 500 molecules per class, then +0.04 at 1,000 and +0.008 at the full set (CI
  0.001–0.015). Scratch is near chance up to 250 per class (best epochs 1–20, validation
  balanced accuracy 0.53–0.62) and catches up between 500 and 1,000.
- **Degradation training also helps on the synthetic test** at 100–1,000 molecules per
  class (+0.02 to +0.06 over pretrained full, every CI excluding 0). It acts as a
  regularizer there, not only as photo realism. At 50 per class the two are equal.
- **Without degradation, the photos stay near chance at every size below the full set.**
  Most seeds call nearly every photo "benzene" (for example, at 250 per class four seeds
  predict class 1 for all 396 photos). Photo ROC-AUC (0.67–0.77) is well above balanced
  accuracy, so the ranking partly transfers but the 0.5 threshold does not. The
  threshold is not tuned on photos (section 2).
- **With degradation, 250 molecules per class already beat full-data training without
  it on the photos** (0.789 vs 0.718), and 500 per class reaches 0.856, close to the
  full-data 0.876. Photo ROC-AUC is 0.96–0.97 from 500 per class up.
- **The gap is not comparable across regimes where the test score is near chance.**
  Scratch's small gap at 50–250 per class (0.03–0.09) is a floor effect: both scores are
  near 0.5. Pretrained full's gap is 0.21–0.36 at every size; with degradation it falls
  from 0.18 at 50 per class to 0.07–0.12 from 250 up.

*Cautions.*
- **Photo results vary widely between seeds without degradation** (seed SD up to 0.13 at
  100–1,960 per class; for example 0.50 to 0.73 at 1,000). The image-bootstrap CIs cover
  photo sampling only, not this seed variation, so differences of a few points between
  sizes, such as the degradation curve's dip from 500 to 1,000 per class (0.856 to 0.834,
  seed SD 0.03–0.04), should not be read as real.
- **One hyperparameter setting for every size.** Every point reuses the full-data
  learning rate and schedule. Scratch at 50–250 per class may be partly an optimization
  failure that per-size tuning (on validation data) could reduce, so the primary
  difference is "with these settings". The pretrained regimes need no such tuning to
  learn at 50 per class.
- **Every run stopped early**, and the step floor worked as intended: 2,400–6,400
  optimizer steps per run at every size, against 3,200–6,400 for the full-data runs.

**Limitations.**
- **One subset per size:** the nested subsets are one seeded draw (`subset_rank`); seeds
  vary initialization and batch order, not which molecules are drawn. Variation between
  draws is not measured, so the CIs describe test-set sampling for these subsets.
- **Molecules, not images:** two renders per molecule throughout; "size" counts molecules.
- **Repeated passes:** small subsets get the same steps from many more passes, so the
  curves compare the same training budget, not the same number of passes.
- **Full validation set:** checkpoint selection uses 840 validation molecules at every
  size, more labelled data than a truly data-constrained project would have. This keeps
  selection noise equal across sizes, as decided before the runs.

---

## 10. Photo ground truth and error review

**Ground truth: the class folders (decided 2026-12-06).** Each photo's label is the class
folder it sits in (`0_non_benzene_ring/` or `1_benzene_ring/`, section 5). The human sorted
the photos into these folders, using the label definition of section 3, before any model was
trained. That sort is therefore an independent judgment, made blind to every model's output,
and it is the only label the photos need. There is **no manual labelling step**: no review
web page, no blinding option, and no second per-photo judgment. Evaluation compares every
prediction with the folder label automatically. No code changes a label. If the models
consistently disagree with a photo's folder label, the photo is listed among the errors, and
the human decides what, if anything, to do about it.

(This replaces an earlier plan, decided 2026-12-04, for a browsable review sheet with a
blinding option and a `your_label_judgment` column in the review file.)

### Photo-set change log

Every change to the class folders after models were evaluated on them is listed here. The
human makes these changes; no code does. Each evaluation's `photo_index.csv` records the
path, label and file hash of every photo it scored, so any run can be matched to its
version of the set.

| Version | Date | Photos (0 / 1) | Change |
|---|---|---|---|
| v1 | 2026-12-04 | 396 (198 / 198) | Initial sort, made before any model was trained. |
| v2 | 2026-12-06 | 396 (199 / 197) | One photo moved: `1_benzene_ring/benzene_ring.9896.jpg` → `0_non_benzene_ring/non_benzene_ring.9896.jpg`. |

**The v2 change in detail.**
- **The photo:** a steroid skeleton (the visible caption begins "Cholest…"). It has no benzene
  ring, so by the label definition (section 3) it is a negative. The human judged it to
  have been filed in the wrong folder.
- **How it was found:** in the error review. It appeared as a false negative on the stage
  E contact sheet of `resnet18_full_mixed_degrade`.
- **What was not done:**
  - No other photo was moved or deleted.
  - The classes were not re-balanced. Balanced accuracy, ROC-AUC and MCC work at
    199 / 197.

**Consequences.**
- **Every regime is re-scored on v2,** not only the one whose error led to the fix. The
  change does not affect all models the same way:
  - `resnet18_full_mixed_degrade` called the photo negative, so it gains a correct answer.
  - `resnet18_full_mixed` called it positive, so it loses one (a TP becomes an FP).

  The F1 primary comparison is between exactly these two models.
- **Bias from correcting only errors:** the mislabel was found because a model disagreed
  with it. Mislabels that the models happen to agree with are not looked for in an error
  review. So corrections found this way tend to raise the reported scores. Only the errors
  of the stage E sheets had been inspected when this change was made.
- **Results recorded before the move use v1.** This applies to the results of stages B–E
  and F1 (sections 8 and 9, and the stage E results in this section). They are kept as they were, and v2
  results are added beside them, labelled "photo set v2".

**Re-scored on photo set v2 (2026-12-06).**
- **What was re-run:** every photo evaluation, diagnostic, majority vote and attribution.
- **What was not re-run:** no model was retrained, because the photos are never used in
  training.
- **Where v1 outputs are kept:** archived by the human in `output/archive/photos_v1/`.
- **Photo evaluation log:** `photo_evaluations.csv` grew from 77 to 140 rows, so it holds
  both versions.

*How each model voted on the moved photo (seed-majority vote, or the single model for the
baselines):*
- **Called it "no benzene ring" (it gains a correct answer):**
  - ResNet-18 frozen, partial, scratch, and full with degradation;
  - with degradation, every seed's Grad-CAM map for it is empty: no evidence for
    "benzene" anywhere.
- **Called it "benzene ring" (it loses one):**
  - ResNet-18 full without degradation, unanimously;
  - its seed-mean map has its border share at 0.35, so the evidence it used is not mostly
    at the border.

*Pre-declared primary comparisons (photo balanced accuracy).*

| Comparison | v1 | v2 |
|---|---|---|
| F1: degradation on − off (seed mean) | +0.153 (0.130 to 0.176) | +0.158 (0.137 to 0.180) |
| D1: small CNN − `hgb_hog` | −0.056 (−0.100 to −0.011), p 0.016 | −0.058 (−0.103 to −0.015), p 0.009 |

Neither conclusion changes.

*Seed-mean photo balanced accuracy (± SD over 5 seeds).*

| Experiment | v1 | v2 |
|---|---|---|
| Small CNN (mixed) | 0.499 ± 0.001 | 0.499 ± 0.001 |
| ResNet-18 frozen | 0.552 ± 0.012 | 0.554 ± 0.014 |
| ResNet-18 partial | 0.684 ± 0.030 | 0.688 ± 0.030 |
| ResNet-18 full | 0.720 ± 0.134 | 0.718 ± 0.133 |
| ResNet-18 scratch | 0.504 ± 0.008 | 0.504 ± 0.008 |
| ResNet-18 full + degradation | 0.873 ± 0.011 | 0.876 ± 0.011 |

*Majority vote (photo balanced accuracy, 95% CI; FP / FN).*

| Regime | v1 | v2 |
|---|---|---|
| Frozen | 0.553 (0.529–0.579); 173 / 4 | 0.558 (0.534–0.584); 173 / 3 |
| Partial | 0.697 (0.661–0.734); 114 / 6 | 0.701 (0.665–0.738); 114 / 5 |
| Full | 0.801 (0.766–0.834); 74 / 5 | 0.799 (0.765–0.835); 75 / 5 |
| Scratch | 0.518 (0.495–0.541); 9 / 182 | 0.518 (0.495–0.542); 9 / 181 |
| Full + degradation | 0.891 (0.863–0.921); 35 / 8 | 0.894 (0.864–0.923); 35 / 7 |

*Other results.*
- **Baselines:** photo balanced accuracy moves by at most 0.002 (`hgb_hog` 0.556 → 0.557).
- **Size of the change:** every shift is far smaller than its confidence interval, as
  expected from one photo in 396.
- **F3 attribution:** the synthetic half (`primary.json`, `summary.csv`, `sanity.csv`) is
  identical to v1. In `summary_photos.csv`, only the cells of the moved photo change.
  - Without degradation: FP goes from 74 to 75, TP from 193 to 192.
  - With degradation: FN goes from 8 to 7, TN from 163 to 164. That model's one empty-map
    FN was this photo, and it is now a TN.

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

**Which experiments.** The human chose ResNet-18 full fine-tuning for the vote and the error
review. That regime was named after its photo results had been seen, so choosing it is a
choice made with the test set in view. The rule "highest mean synthetic validation balanced
accuracy" also picks it, but only narrowly (0.968 ± 0.003 vs 0.965 ± 0.003 for scratch,
section 7). To keep the ensemble result from being cherry-picked, compute the vote for all
four ResNet-18 regimes and report every one. The contact sheets and error analysis are
inspected for full fine-tuning. The vote was run for all four regimes (2026-12-06); every
result is below.

### Majority-vote results (ResNet-18, 2026-12-06)

From the human's runs (`output/evaluation/resnet18_<regime>_mixed/vote/`). Five seeds per
regime, the same 1,680 test images and 396 photos as in section 9, 2,000 bootstrap
resamples. All exploratory: no primary comparison was declared for these experiments.

| Regime | Test BA | Photo BA (95% CI) | Photo ROC-AUC (95% CI) | Photo FP / FN | Gap (95% CI) | Photo BA, single-seed mean ± SD (section 9) |
|---|---|---|---|---|---|---|
| (a) frozen + head | 0.713 | 0.553 (0.529–0.579) | 0.710 (0.661–0.759) | 173 / 4 | 0.160 (0.125–0.194) | 0.552 |
| (b) partial (`layer4`) | 0.885 | 0.697 (0.661–0.734) | 0.854 (0.818–0.891) | 114 / 6 | 0.188 (0.147–0.228) | 0.684 ± 0.030 |
| (c) full | 0.971 | 0.801 (0.766–0.834) | 0.918 (0.892–0.942) | 74 / 5 | 0.171 (0.135–0.206) | 0.720 ± 0.134 |
| (d) scratch | 0.970 | 0.518 (0.495–0.541) | 0.608 (0.555–0.660) | 9 / 182 | 0.453 (0.426–0.478) | 0.504 |

BA = balanced accuracy (from the vote); ROC-AUC from the mean logit. Gap = test BA minus
photo BA.

Seed agreement on the photos (all five seeds give the same answer):

| Regime | Unanimous photos | Of which wrong |
|---|---|---|
| (a) frozen + head | 373 | 168 |
| (b) partial | 293 | 79 |
| (c) full | 149 | 9 |
| (d) scratch | 0 | 0 |

Vote vs each seed on the photos (paired bootstrap of the BA difference, Holm-adjusted over
the nine comparisons of each regime: five seeds and four baselines):

- **(c) full:** the vote is better than seed 1 (+0.184, 95% CI 0.148–0.220) and seed 2
  (+0.242, 0.208–0.279), and **worse than seed 3** (−0.093, −0.125 to −0.063; Holm
  p < 0.001). Against seeds 0 and 4 the differences (+0.030, +0.040) are not significant
  after correction (Holm p = 0.118). The vote does not reach the best seed (0.894); it
  removes the worst ones.
- **(b) partial:** better than seed 0 (+0.056, 0.027–0.085; Holm p < 0.001). Against
  seed 2 (+0.030, 0.005–0.056) the difference is not significant after correction (Holm
  p = 0.052); no significant difference from seeds 1, 3, 4.
- **(a) frozen:** within ±0.023 of every seed; only seed 3 differs before correction
  (Holm p = 0.054).
- **(d) scratch:** no photo is unanimous. The seeds split into two that call nearly every
  photo positive (seeds 0 and 3) and three that call nearly every photo negative, so the
  vote equals the negative-leaning majority: identical to seed 4, and within ±0.018 of every
  seed (none significant).

Vote vs the strongest classical baseline (gradient boosting on HOG) on the photos: (c)
+0.245 (0.192–0.300), (b) +0.141 (0.088–0.192), (a) −0.003 (−0.052 to 0.045), (d) −0.038
(−0.085 to 0.009). (c) and (b) are significant after Holm correction; (a) and (d) are not.

What these results support:

- **Voting helps most where the seeds disagree.** Full fine-tuning had the largest seed
  spread on the photos; its vote is 0.08 above the single-seed mean and its photo ROC-AUC
  from the mean logit (0.918) is above the single-seed mean (0.857, section 9). It is still a 5-model ensemble, not a single model: it costs five times the
  inference, and the comparison with single models is not like for like.
- **The pretrained regimes' errors are almost all false positives** (74–173 FP vs 4–6 FN):
  non-benzene photos called "benzene ring". The ranking is much better than the decisions
  (ROC-AUC 0.918 vs BA 0.801 for full), consistent with the logit shift on photos seen in
  section 9. Fixing the threshold on photos would be selection on the test set; a shift
  must be addressed on synthetic data (stage F), not by tuning here.
- **The vote does not rescue scratch training.** Its seeds saturate the photos to
  arbitrary sides (section 9), and the vote inherits whichever side has the majority.
- **The synthetic-to-real gap stays at 0.16–0.19 for every pretrained regime**, vote or no
  vote, against 0.45 for scratch.
- **Caveat on the choice of regime.** Full fine-tuning was chosen for the error review after
  its photo results had been seen (see "Which experiments" above). The contact sheets of its
  74 false positives and 5 false negatives (photo set v1) were the input to the error
  review. The human's categories, for photo set v2 and covering degradation too, are
  tabulated under "Optional error categories" below and in
  `figures_and_tables/ERROR_REVIEW.md`.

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

Only the photos the human wants to annotate need a row. When the file exists, the vote
script validates it (fails on unknown IDs, duplicates, or categories) and writes
`review_counts.csv`: the number of photos per outcome and category, with unannotated photos
counted as `(none recorded)`. The file carries no label column, and nothing in it changes a
label. Error analysis is reported by outcome and category with counts, never with
hand-picked examples. Whether to commit the review files is the human's choice.

**Categories added on 2026-12-07,** before any photo was categorized, from the Grad-CAM
review (section 9, stage F3):
- `close_up_scale`: a close-up crop where the ring is larger than any ring in the training
  images. It was added as the suspected cause of the false negatives with degradation; the
  review put only one of them there (section 9, stage F3).
- `ring_adjacent_label`: atom labels next to a non-benzene ring, the suspected
  false-positive shortcut. The review put most false positives here, which describes the
  errors but does not test the shortcut.

**The error review for the blog post** uses one shared file, `reviews/photo_errors.csv`, for
the votes of full fine-tuning and full fine-tuning with degradation. With one file, a photo
that both models get wrong gets a single category. Claude created the file on 2026-12-07 as
a blank template: the 92 photos that are errors in either vote, with each vote's outcome in
`outcome_resnet18_full_mixed` and `outcome_resnet18_full_mixed_degrade`, and empty
`error_category` and `notes` columns. The human fills in the categories; no code writes to
the file. The outcome columns are a reading aid only. The tabulation checks them against
the current votes and stops if they differ, so a review is never applied to other votes.

`aliciadata_vision.evaluation.error_review`, run by the blog-figures script, tabulates
the file. It writes `figures_and_tables/fig10_error_categories.png` and
`figures_and_tables/ERROR_REVIEW.md`:
- errors per vote, outcome (FP, FN), and category;
- per category, the photos wrong in both votes, wrong only without degradation (`fixed`),
  and wrong only with degradation (`new`).

Outcomes always come from the votes. Errors without a category are counted as
`(none recorded)`. The per-experiment files `reviews/<experiment>_vote.csv` read by the vote
script still work, but the blog post uses the shared file.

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

**Data configs** (implemented: `aliciadata_vision.data.config.DataConfig`) have these
sections. Unknown keys are errors, and loaded configs are immutable.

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
`configs/figures/blog.yaml`) reads the folders above and writes `fig01_*.png` to
`fig09_*.png`, `fig10_error_categories.png` and `ERROR_REVIEW.md` (from the human's
`reviews/photo_errors.csv`; section 10), plus `FIGURES.md`, which lists each figure's
source files. The folder also holds `RESULTS_TABLE.md`, the frozen numbers with their
sources, and `LIMITATIONS.md`, the caveats from this document collected for the post; both
are kept by hand. Synthetic examples are drawn at
random with a fixed seed from the training split, not picked by hand. No figure shows a
textbook photograph.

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

A summary of these and of the per-stage limitations in section 9, written for the blog post,
is in [figures_and_tables/LIMITATIONS.md](../figures_and_tables/LIMITATIONS.md).

- **The photos test one depiction convention.** All photos use alternating double bonds, so
  photo-set results say nothing about how a model handles circle depictions; that is
  measured only on synthetic images.
- **Photo confounds cannot be measured statistically.** Captions, crop, shadows, viewing
  angle, focus, and residual paper tone are not recorded per photo. They are examined only
  through attribution overlays and the contact sheets of errors. All photos come from one textbook and
  its solutions manual (both 2003) and were taken with one camera. Book and era therefore
  cannot differ by class, but results describe that book's style. The photos were made
  grayscale and contrast-adjusted, which removes colour cast. Shadows and angles vary on
  purpose (section 6). Both classes were photographed in the same sessions, so lighting
  conditions do not differ by class.
- **Small photo set.** With about 400 photos, a 95% CI on accuracy is roughly ±3–5 percentage
  points, so small differences between models on photos are usually not meaningful.
- **Photo labels follow the human's reading** of each diagram using the definition in §3;
  they are not computed from structure. Exact labels therefore hold for the synthetic data
  only, and a photo error can be a disagreement with the label rather than a model failure
  (one such photo was moved; section 10, "Photo-set change log").
- **Possible depiction cues in the synthetic data.** Sampling matched size and ring count
  between the classes, but not the following. Each is recorded per image, summarized per
  class in `render_summary.json`, and should be used to break down results:
  - *Circles and aromatic rings.* In circle style every positive has at least one circle,
    but a negative has one only if it has an aromatic ring (e.g. pyridine, thiophene). In
    data version 1 only 27% of the dev set's negatives did, so "any circle" (or, in Kekulé style, "any
    alternating ring") alone would have separated the classes well. Data version 2 takes
    65% aromatic negatives (section 4, step 6), which weakens this cue (balanced accuracy
    about 0.67) without removing it, and introduces an equally weak opposite cue
    (heteroaromatic rings are more common in negatives). The aromatic share also varies
    between strata where some have too few aromatic negatives. Results are
    reported separately for negatives with and without an aromatic ring
    (`has_aromatic_ring`, `n_circles_drawn`).
  - *Stereo bonds.* Many negatives in ChEBI are sugars, steroids, or terpenes with many
    stereocentres, so in render version 1 wedge and hash bonds were far more common in
    negatives. Render version 2 draws no stereo bonds (`stereo: strip`). Cost: textbook
    diagrams that do show wedges are slightly out of distribution, and the model cannot use
    stereo depiction at all, which the label never needs.
  - *Heteroatom labels.* Negatives carry more heteroatom labels (O, OH, N, S), so text
    density differs by class (`n_heteroatoms`). Taking more heteroaromatic negatives made
    this larger: mean heteroatoms per molecule, negatives vs positives, were 6.6 vs 5.8 in
    the v1 dev render and 8.2 vs 5.8 in the first v2 dev render (2026-12-03, before the
    aromatic fraction was made exact; 76% aromatic negatives). Not controlled: the
    shortcut-cue baselines (section 9) showed that labels outside rings barely predict the
    class, and that the difference comes mainly from heteroatoms drawn in rings, so
    heteroatom matching was not adopted (section 4, step 6). Report results by heteroatom
    count, and positives with and without ring heteroatoms separately.
  - *Number of circles.* Even when both classes have aromatic rings, positives often have
    several benzene rings: in that v2 dev render, circle-style images averaged 1.95 circles
    (positives) vs 1.18 (negatives). Report results by `n_circles_drawn`.
  - *Drawing scale.* Molecules are scaled to fit the canvas, so bond length in pixels falls as
    molecules get larger. Size is matched between classes, so this is not a label cue, but
    line width and label size scale with it (`bond_length_px`).
- **Rendering details.** Aromatic circles are drawn smoothly even in comic mode. In circle
  style, each ring of a fused aromatic system gets its own circle (a common textbook
  convention, though not the only one). Kekulé style always uses RDKit's chosen Kekulé
  structure. Pixel output can differ slightly between operating systems (font
  anti-aliasing), so determinism is guaranteed on one machine and RDKit build, not across
  platforms.
