# Decision Log

The project's lab notebook: every experiment, its result, and the decision it led to, in
date order. [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) describes the design that these
decisions produced; this file explains why it looks that way. The frozen numbers quoted in
the blog post are in
[figures_and_tables/RESULTS_TABLE.md](../figures_and_tables/RESULTS_TABLE.md), and the
caveats collected for the post are in
[figures_and_tables/LIMITATIONS.md](../figures_and_tables/LIMITATIONS.md).

**How to read it.**
- Entries are recorded as they were at the time and are not revised when later work
  supersedes them; a later entry says what changed. Within a day, entries follow the order
  of the original notes where it is known.
- Every number comes from a run the human performed. Paths are relative to the repository
  root.
- **Photo-set version.** One photo was moved to the other class folder on 2026-12-06 (v1,
  198 / 198 → v2, 199 / 197). The photo results of stages B–E and F1 were recorded on v1
  and are kept as they were. Stages F2 and F4 were recorded on v2, and the stage F3 photo
  table was updated to v2. The v2 re-scores of every model are in
  [Photo set v2: every model re-scored](#photo-set-v2-every-model-re-scored); no conclusion
  changed. RESULTS_TABLE.md is all v2.
- Stages: B baselines, C/D1 small CNN, D2 ResNet-18, E majority vote, F1 photo-like
  degradation, F2 robustness, F3 Grad-CAM, F4 learning curves.

---

## 2026-12-03

### Aromaticity audit: one disagreement kept

**Procedure.** Each molecule is also labeled with RDKit's *simple* aromaticity model, which
judges each five- or six-membered ring on its own, and every molecule where it disagrees
with the default model is logged and counted
([architecture §3](SYSTEM_ARCHITECTURE.md#3-label-definition)).

**Results.** On the 2026-11-05 ChEBI file, **1 of 22,138** kept molecules showed a
disagreement.

**Decision.** It is **kept** under its default-model label. The label definition is
therefore essentially independent of the aromaticity model for this source. The edge case
"six-carbon rings aromatic only within a larger fused system" is decided the same way.

### Scaffold split: single-ring molecules split per molecule

The date of this decision was not recorded; it was made before data version 2 was frozen.

**Procedure.** Under a strict Bemis–Murcko scaffold split, molecules sharing a scaffold
form one group, and a one-ring scaffold is just the ring itself, which for benzene *is* the
label.

**Results.** With strict grouping, the benzene scaffold was the largest group (1,784
molecules, 40% of training positives) and all of it landed in training, leaving validation
and test with no simple substituted benzenes, the most common positive in textbooks.

**Decision.** Molecules with exactly one ring are each their own group
(`split.single_ring_scaffolds: per_molecule`, the default). The rule applies to both
classes, so it stays symmetric. Cost: close single-ring analogues (toluene, ethylbenzene)
can fall in different splits, which makes single-ring cases somewhat easier; results are
reported for single-ring and multi-ring molecules separately. The strict variant
(`single_ring_scaffolds: group`) is kept as an ablation.

### Render version 2: stereo bonds removed

The date of this decision was not recorded; it was made with the dev renders of this day,
before the 2026-12-04 spot check.

**Results.** In render version 1 (`stereo: draw`), 64% of dev negatives had three or more
stereo bonds against 16% of positives (many ChEBI negatives are sugars, steroids, and
terpenes with many stereocentres), so wedge count alone separated the classes noticeably.

**Decision.** Render version 2 draws no stereo bonds (`stereo: strip`): stereochemistry is
removed from the drawing copy only. Labels and InChIKeys are unaffected. Cost: textbook
diagrams that do show wedges are slightly out of distribution, and the model cannot use
stereo depiction at all, which the label never needs.

### Data version 2: aromatic negatives and dataset size

**Procedure.** Data version 1 matched heavy-atom count and ring count between the classes
but did not control aromatic rings. Every positive has an aromatic ring, and in circle
style every aromatic ring gets a circle, so "has an aromatic ring" (or "has a circle")
would separate most of the classes.

**Results: data version 1** on the 2026-11-05 ChEBI file (`default.yaml`, seed 20261203).
- Stage 1 keeps 22,138 of 52,971 records: 9,498 positives and 12,640 negatives. That is
  fewer than 10,000 positives, so the dataset is not sized to a fixed number.
- Matching allowed **6,353 molecules per class** (12,706 total) from 29 of 43 strata.
  Matching worked as intended: mean heavy atoms 22.75 (negatives) vs 22.81 (positives),
  mean rings 2.65 vs 2.66.
- 79.6% of sampled negatives had a six-membered ring (minimum 30%), and 200 were
  `quinone_like`. Because positives all contain a six-membered ring, the remaining 20% of
  negatives (no six-membered ring) are the one subgroup a "has a hexagon" shortcut would
  still classify correctly; results should be reported for that subgroup separately.
- Only 27% of the dev set's negatives had an aromatic ring, so "any circle" (or, in Kekulé
  style, "any alternating ring") alone would have separated the classes well.
- Mean heteroatoms per molecule, negatives vs positives: 6.6 vs 5.8 in the v1 dev render.

**Decision: data version 2, with 65% aromatic negatives and 2,800 molecules per class.**
A new sampling step takes exactly `sampling.aromatic_negative_fraction` of all negatives
from molecules with an aromatic ring that is not benzene. The fraction *f* trades off two
shortcuts. "Has an aromatic ring → positive" reaches a balanced accuracy of about
1 − *f*/2. But every aromatic negative is heteroaromatic, while only about 31% of positives
have a heteroaromatic ring (v1 dev render), so "has a heteroaromatic ring → negative"
reaches about (*f* + 0.69)/2. The two are equally weak, about 0.67 each, at *f* ≈ 0.65.
Pushing *f* towards 1 would remove the first shortcut but create the second, and would
leave few aliphatic negatives (sugars, terpenes, cyclohexanes), which textbook negatives
probably include. Only about 2,100 aromatic negatives sit in usable strata, so the strata
allow about 0.32 at the full 6,353 per class, about 0.63 at 3,000, and about 0.665 at
2,800 (estimated from `sampling_strata.csv`). Hence `molecules_per_class: 2800` in
`default.yaml`, and the same *f* in `dev.yaml` so dev negatives look like the
experiment's. Cost: about half the matched data; the largest training set is about 1,960
molecules per class. Chosen to stay with ChEBI only: adding ChEMBL mainly for positives
would make "source database" correlate with the label.

**Results: data version 2** (`default.yaml`, 2,800 per class).
- The strata allow at most 0.665 aromatic negatives (as estimated).
- The first v2 dev render (on this day, before the aromatic fraction was made exact; 76%
  aromatic negatives): mean heteroatoms per molecule 8.2 (negatives) vs 5.8 (positives),
  and circle-style images averaged 1.95 circles (positives) vs 1.18 (negatives).
- A first run of `default.yaml`, before the fraction was made exact, reached 0.653 aromatic
  and 0.804 hard negatives, with matched size (22.79 vs 22.84 heavy atoms) and rings (2.66
  vs 2.67).
- Final values (`data/interim/chebi_v2/sampling_summary.json`, exact fraction): **2,800
  molecules per class** (5,600 total) from 29 of 43 strata, out of 22,138 molecules
  available. Aromatic negatives exactly 0.65 (1,820 of 2,800; the strata allow 0 to 0.665,
  from 2,112 aromatic negatives available), and 0.8046 hard negatives; 62 negatives are
  `quinone_like`. Size and ring count stay matched: mean heavy atoms 22.79 (negatives) vs
  22.84 (positives), median 22 in both; mean rings 2.66 vs 2.67. Heteroatoms are not
  matched: mean 7.84 vs 5.92, median 7 vs 5. Zero disagreements between the two
  aromaticity models.
- Capacity report (largest exact aromatic fraction the strata allow): 0.998 at 500 per
  class, 0.943 at 1,000, 0.880 at 1,500, 0.816 at 2,000, 0.720 at 2,500, 0.665 at 2,800,
  0.633 at 3,000, and 0.321 at the maximum of 6,353.
- **Render (`chebi_v2`, render version 2).** 11,200 images of 5,600 molecules: 7,840 train,
  1,680 validation, 1,680 test. Every split and class has exactly as many Kekulé as circle
  images. No render failures, and all split-inheritance checks are zero. Logged as
  expected: 205 aromatic bonds in no fully aromatic ring were not circled, and 22
  molecules' InChIKey stereo layers changed when stereo was stripped.

The weaker "aromatic ring" cue (balanced accuracy about 0.67) is not removed, and data
version 2 introduces an equally weak opposite cue (heteroaromatic rings are more common in
negatives). Taking more heteroaromatic negatives also made the heteroatom-label difference
larger, which led to the shortcut-cue baselines below.

**Now:** [architecture §4, steps 6 and 8](SYSTEM_ARCHITECTURE.md#4-synthetic-data-pipeline).
The dataset is frozen: any later change to sampling, splitting, or rendering gets a new
version and config name.

### Depiction-style conditions pre-declared

**Decision.** Which rendered images are used for training is an experimental factor:
**mixed** (both images of every molecule; primary, the pre-declared condition for the
photo case study and the headline results), **Kekulé only**, and **circle only** (declared
ablations).
- Why mixed is primary: the aim is a benzene-ring recognizer that handles both common
  conventions. The textbook photos use alternating double bonds (next entry), so they test
  only the Kekulé half of what a mixed model has learned.
- Decided before any photo evaluation. All three conditions are reported on the photos,
  whatever their results, so the primary condition cannot be swapped after the fact.

**Now:** [architecture §8, "Depiction-style conditions"](SYSTEM_ARCHITECTURE.md#depiction-style-conditions).

### Photo depiction convention recorded

**Results.** According to the human who assembled the set, the photographed diagrams draw
benzene rings with alternating double bonds; none uses an inscribed circle.

**Decision.** Stated before any model was evaluated on the photos, and used only to
interpret the depiction-style conditions. No setting was tuned on photo results.

### Heteroatom-matching decision rule pre-declared

**Procedure.** Negatives carry more heteroatom labels (O, OH, N, S) than positives, so text
density differs by class. Before any shortcut-cue result was seen, the rule for deciding
whether to match heteroatom counts between the classes was fixed.

**Decision rule.** The primary result is the balanced accuracy of the single
`n_heteroatoms` threshold on all validation images of the v2 default dataset (`chebi_v2`).
If its 95% CI lies at or below 0.60, the cue is weak: heteroatom matching is not adopted,
and results are reported by heteroatom count. If the point estimate is 0.70 or above,
matching is adopted (data version 3). Between the two, the human decides, also weighing
the `non_ring_cues` models. Every other number is exploratory.

---

## 2026-12-04

### Photo set v1 sorted

**Procedure.** The human sorted the 396 photos into the two class folders, using the label
definition of [architecture §3](SYSTEM_ARCHITECTURE.md#3-label-definition), before any
model was trained: photo set v1, 198 / 198.

**Decision.** An error review was planned as a browsable review sheet with a blinding
option and a `your_label_judgment` column in the review file. This plan was replaced on
2026-12-06 ([Photo ground truth: the class folders](#photo-ground-truth-the-class-folders)).

### Shortcut-cue baselines and heteroatom matching

**Procedure.** `aliciadata_vision.evaluation.cue_baselines` measures how much of the label
can be predicted from drawing properties a model can see without recognizing a benzene
ring ([architecture §9, "Shortcut-cue baselines"](SYSTEM_ARCHITECTURE.md#shortcut-cue-baselines)).
Fitted on train, scored on validation; the test split is never read. The decision rule was
pre-declared on 2026-12-03 (above).

**Run 1 (chebi_v2).** Primary: balanced accuracy 0.577 (95% CI 0.547–0.609), the middle
zone, so the decision is the human's. Exploratory: gradient boosting on the non-ring cues
reached 0.716 (0.688–0.744), logistic regression 0.634; heavy atoms, ring count, ink, bond
length, and line width alone were near chance (0.45–0.52); "any aromatic ring" 0.664 and
"any heteroaromatic ring → negative" 0.707. Run 1 also had an `all_cues` set that combined
aromatic and heteroaromatic ring counts; it scored 1.0 because the pair reconstructs the
label. That set was replaced after run 1 by the current sets; the primary result is
unaffected. The run-1 output is kept as `output/cue_baselines/chebi_v2_run1/`.

**Run 2 (chebi_v2, all validation images).** Gradient boosting on `heteroatoms_and_size`
reached 0.712 (0.682–0.743), the same as on all non-ring cues (0.716, 0.688–0.744); logistic
regression 0.642. On `scale_and_ink`, gradient boosting reached 0.530 (0.507–0.554) and
logistic regression 0.552 (0.522–0.582). The non-ring signal comes from heteroatom count
relative to molecule size, not from rendering. Because the heteroatom count alone (0.577)
and the linear model score lower, the signal is non-linear (something like label density).
`shortcut_cues` reached 0.826 (gradient boosting) and 0.821 (logistic regression).

Run 2 left one question open. By design, 65% of negatives have an aromatic ring and no
benzene ring; those rings are mostly heteroaromatic, so they carry a heteroatom drawn on the
ring. Part of the heteroatom signal may therefore be the fair cue that tells a heteroaromatic
ring from benzene, not label density elsewhere. Run 3 adds the in-ring / outside-ring split
(`ring_heteroatoms_and_size`, `nonring_heteroatoms_and_size`) to find out. Run 2's output is
kept as `output/cue_baselines/chebi_v2_run2/`.

**Rule for run 3 (pre-declared before run 3).** The deciding result is gradient boosting on
`nonring_heteroatoms_and_size`, all validation images:
- point estimate 0.70 or above: label density outside rings is a real shortcut, and
  heteroatom matching is adopted (data version 3), matching on heteroatoms outside rings if
  that is feasible, otherwise on the total;
- 95% CI at or below 0.60: the shortcut is weak, matching is not adopted, and results are
  reported by heteroatom count;
- between the two: the human decides, also weighing `ring_heteroatoms_and_size`.

**Run 3 (chebi_v2, all validation images).** Deciding result: gradient boosting on
`nonring_heteroatoms_and_size`, 0.573 (0.541–0.605); logistic regression 0.581
(0.548–0.615); the count outside rings alone 0.531 (0.513–0.550). On
`ring_heteroatoms_and_size`, gradient boosting reached 0.820 (0.794–0.845) and logistic
regression 0.700 (0.668–0.729); the in-ring count alone 0.656 (0.626–0.688). The deciding
point estimate is far below 0.70, but the CI's upper end (0.605) is just above 0.60, so
under the rule the decision fell to the human.

**Capacity of matching.** With `sampling.match_heteroatoms: true`, the strata gain a third
key, the heteroatom count. Two probe configs (`configs/data/probe_heteroatoms_w2.yaml` and
`_w3.yaml`, bin widths 2 and 3) produce capacity reports with matching on, to show the
cost in data.

**Decision: heteroatom matching is not adopted.** The data stay at version 2 (`chebi_v2`:
no heteroatom matching, 2,800 per class, aromatic fraction 0.65). Labels outside rings, the
cue that matching would remove, are a weak shortcut. The run-2 signal came from heteroatoms
drawn in rings, mostly the ring atom that tells a heteroaromatic hard negative from
benzene, which a model should use. Matching on ring heteroatoms would remove the feature
that makes the hard negatives hard. At the molecule level, though, "a heteroatom in some
ring" is coarser than "a letter in this hexagon": a model could learn "any heterocycle →
negative". That is checked at evaluation by reporting positives with and without ring
heteroatoms separately. The option and the probe configs stay in the code for reference.

**Now:** [architecture §4, step 6](SYSTEM_ARCHITECTURE.md#4-synthetic-data-pipeline).

### Render randomization ranges: sources

**Procedure.** The ranges of the render-time randomization families
([architecture §6](SYSTEM_ARCHITECTURE.md#render-time-domain-randomization)) were checked
against published drawing conventions, without looking at photo-set performance or at the
photos.

**Sources.**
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
  - lines thinner than 0.5 pt should be avoided (GR-0.4);
  - bonds shorter than twice the atom-label height should be avoided (GR-1.1), and printed
    text is usually 8–14 pt (GR-0.3).

**Decision.** At the ACS bond length, the lower end of the `lines` range
(0.03 × 14.4 pt ≈ 0.43 pt) is slightly thinner than the IUPAC minimum. This is deliberate,
since the range is meant to cover thin print; it is outside the IUPAC recommendation and
was kept. Whether the label-size range keeps bonds at least twice the label height was not
checked.

### Visual spot check of the chebi_v2 renders

**Procedure.** 13 images of 8 molecules, from train and validation only. The test split was
not looked at. The images were chosen by a fixed rule, not by hand: the first non-test rows
at lines 1,001, 3,001, 5,001, 7,001, 9,001, and 11,001 of `image_metadata.csv`, plus each
molecule's other render where it was the next row.

**Results.**
- **No errors found:** each drawing matched its SMILES, and its depiction style matched the
  metadata. In circle style, aromatic rings (including heteroaromatic ones such as
  imidazole) had plain single bonds plus a circle, while exocyclic double bonds stayed. The
  randomization families (fonts, explicit methyls, comic mode, rotation and mirroring, line
  width, margins) were visible. Text stayed upright in rotated molecules, labels were
  black, and nothing was clipped.
- **Two gaps from printed diagrams were noted (not errors):**
  - *Large molecules are drawn small.* With bonds of about 16–22 px, atom labels are only
    about 6–8 px tall and partly hard to read at 256 px. Bond length alone does not predict
    the class (shortcut-cue baselines, above).
  - *Labels collide in crowded groups.* In a phosphate chain (ethyl-UTP), neighbouring `O`
    and `OH` labels touched. That is RDKit's layout, and printed diagrams are usually
    cleaner. It affects only densely substituted molecules.
- **Limits:** 13 of 11,200 images, viewed at 256 px. In the smallest rings, circles could
  not be confirmed by eye; there the check relied on the drawing code and the per-image
  circle counts, which agree.

**Decision.** No change to the renderer.

### Classical baselines chosen and fitted

**Decision.** Baselines: (1) dummy classifiers, (2) logistic regression on downsampled
pixels, (3) logistic regression on HOG features, (4) `HistGradientBoostingClassifier` on
HOG features, (5) a small CNN trained from scratch. XGBoost/LightGBM were not chosen: they
would duplicate gradient boosting that is already installed and add a dependency. The
first fit included both a majority-class and a stratified (random-guess) dummy.

**Results: first fit (`baselines_chebi_v2`), validation scores of the selected settings.**
These are selection scores, which are slightly optimistic because each baseline's best grid
point was picked on these same images.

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
(0.577). So they may be picking up label text rather than the ring. This is an unconfirmed
hypothesis.

**Now:** [architecture §7](SYSTEM_ARCHITECTURE.md#7-models).

### Baseline evaluation on the test split and photos

**Procedure.** The selected baselines were scored once. There were 1,680 test images (840
molecules, 840 per class) and 396 photos (photo set v1, 198 per class). Threshold 0.5,
2,000 bootstrap resamples, 95% CIs (`output/evaluation/baselines_chebi_v2/`).

**Results.**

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
  - The bootstrap CIs resample molecules or photos but hold each model's predictions fixed.
    They do not include the dummy's own randomness, so one random draw can fall outside
    0.5. Its test score (0.455) and its "significant" difference from the majority-class
    dummy (McNemar, adjusted p = 0.04) come from one draw.
  - **Explained.** scikit-learn's stratified dummy reseeds its random generator from the
    fixed seed on every `predict_proba` call. The validation and test splits both have
    1,680 images, so the dummy made **the same 1,680 guesses on both**, and only the labels
    differ. The guesses never depend on the image, and no label information can reach
    them. Those guesses happen to contain exactly 840 "benzene ring" predictions (about a
    2% chance). With 840 true positives, that forces equal false-positive and
    false-negative counts, so the symmetry follows. The score itself is one chance draw:
    764 of 1,680 correct, against an expected 840 ± 20.5. That is z ≈ −3.7, two-sided
    p ≈ 2 × 10⁻⁴, and it was noticed only after looking at many numbers. The validation
    score (0.507) and the test score (0.455) are the same guesses against different labels,
    not two independent draws. This is not a bug or leakage.
  - The majority-class dummy (exactly 0.5) is the chance reference. Random guessing has a
    known spread: balanced accuracy 0.5 ± 0.012 (one SD) on the 1,680 test images and
    ± 0.025 on the 396 photos. That band shows the spread better than the stratified
    dummy's single draw.

**Decision.** The stratified dummy was removed from `configs/experiment/baselines.yaml`.
The tables above are from the run that still included it and are kept as recorded. Its
photo evaluation stays in `output/evaluation/photo_evaluations.csv`, as every photo
evaluation does.

### Stage D1: training loop and primary comparison

**Procedure.** `aliciadata_vision.training.train` was implemented, driven by a CNN
experiment config (`configs/experiment/small_cnn_mixed.yaml`), together with the small CNN
(`configs/model/small_cnn.yaml`); see
[architecture §7](SYSTEM_ARCHITECTURE.md#7-models) and
[§8](SYSTEM_ARCHITECTURE.md#8-training).

**Decision: pre-declared primary comparison** (before any CNN was trained or scored): for
the small CNN in the mixed condition, the seed-averaged photo balanced accuracy is compared
with gradient boosting on HOG, the classical baseline with the best validation score. The
test is a paired bootstrap over photos. Everything else is exploratory.

### Small CNN normalization: runs 1 and 2

The original notes date the two normalization changes "2026-12-04 and 2026-12-05" without
saying which was made on which day. Both were decided from validation curves only, and
neither run's checkpoints were scored on the test split or the photos.

**Run 1: plain BatchNorm.** Best validation balanced accuracies over seeds 0–4 were 0.931,
0.927, 0.911, 0.925, and 0.817 (best epochs 23, 17, 10, 17, 5).
- **What went wrong:** training loss fell smoothly, but validation jumped between about 0.9
  and exactly 0.5 from one epoch to the next.
  - On the 0.5 epochs, every validation image got the same class, and validation loss rose
    to 15–75. ROC-AUC often stayed high (for example 0.93 at a 0.5 epoch), so the images
    were still ranked well, but every score sat on one side of the threshold.
  - Seed 4 stopped at epoch 15 because of ten such epochs in a row after its best.
- **Most likely cause:** BatchNorm's train/eval mismatch. Training normalizes each batch
  with its own statistics, evaluation with running averages that lag behind fast-changing
  weights. The almost-uniform white inputs probably make it worse.
- **Why it mattered:** selecting the "best epoch" on such noisy validation scores picks
  lucky peaks.
- **Decision 1:** switch to GroupNorm (8 groups per layer), which has no running
  statistics.

**Run 2: GroupNorm.** Best validation balanced accuracies over seeds 0–4 were 0.577, 0.500,
0.500, 0.894, and 0.501 (best epochs 8, 1, 1, 54, 8).
- **What went wrong:** in seeds 0, 1, 2, and 4, training loss stayed at about 0.693 (the
  loss of a 50/50 guess) for every epoch, so the network never left its starting point, and
  early stopping ended each run after 10 epochs. Seed 3 was stuck the same way until about
  epoch 13, then learned steadily, with validation following training closely (no drops to
  0.5). Validation reached 0.894, ROC-AUC 0.96, at epoch 54 of 60.
- **What it showed:** without running statistics the validation jumps disappeared, which
  supports the run-1 diagnosis.
- **Likely cause of the plateau:** GroupNorm standardizes each image separately. After the
  ReLU, global average pooling then gives nearly the same value per channel for every image,
  so at the start the head sees almost no difference between classes and gets almost no
  gradient.
- **Decision 2 (current setup):** return to BatchNorm, which learned quickly in run 1, and
  remove its train/eval mismatch directly: recompute the running statistics on a fixed
  sample of 2,000 training images before each validation pass. Also, early stopping cannot
  end a run before epoch 20. `norm: group` still builds the GroupNorm version tried in
  run 2.

**Clean changes:** no CNN had been scored on the test split or the photos, and neither the
run-1 nor the run-2 checkpoints were evaluated. All 5 seeds are retrained with the current
config, and only those runs are evaluated.

**Now:** [architecture §8](SYSTEM_ARCHITECTURE.md#8-training) (BatchNorm recalibration,
`min_epochs`).

---

## 2026-12-05

### Small CNN run 3: BatchNorm with recalibration

**Results.** Best validation balanced accuracies over seeds 0–4 were 0.945, 0.957, 0.943,
0.959, and 0.948 (mean 0.951 ± 0.007 SD; best epochs 23, 35, 21, 36, 26; runs of 31–46
epochs). Every seed trained smoothly:
- no epoch fell below 0.6 validation balanced accuracy, and none dropped more than 0.05
  from the previous epoch;
- validation loss never exceeded 0.65 (in run 1 it reached 75);
- every seed was at 0.63–0.68 after epoch 1, so there was no starting plateau.

Validation curves level off near their best, so picking the best epoch adds only about
0.005 of optimism.

**Decision.** Run 3 is the evaluated small CNN.

### Small CNN evaluation and the D1 primary result

**Procedure.** The five run-3 checkpoints were scored once on the synthetic test split and
the photos (photo set v1), alongside the classical baselines
(`output/evaluation/small_cnn_mixed/`). Mean ± SD over the 5 seeds:

**Results.**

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

The photo ROC-AUC comes from the re-run that ranks by raw logits (next entry). The first
run, ranking by saturated probabilities, gave 0.498 ± 0.003. The test-split values were
checked against the re-run's `metrics.csv` (logit-ranked) and are unchanged at the
precision shown: the test probabilities were not saturated.

For comparison, gradient boosting on HOG scored 0.588 on the test split and 0.556 on the
photos.

**Primary comparison (pre-declared 2026-12-04).** Small CNN, mixed condition,
seed-averaged photo balanced accuracy 0.499, against gradient boosting on HOG at 0.556. The
difference is −0.056 (95% CI −0.100 to −0.011), paired bootstrap p = 0.016. **The
pre-declared primary result is that the small CNN did worse than the best classical
baseline on the photos.**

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
    exactly 1.0 (the logit is so large that the probability rounds to 1). Only seed 1 gives
    any photo a probability below 0.5.
  - On the test split the same models spread their probabilities normally.
  - The synthetic-to-real gap is 0.43–0.45 per seed.
- **The CNN does not rank the photos either.** The first run's photo ROC-AUC of 0.50 could
  have been a tie artifact, because probabilities that round to exactly 1.0 lose their
  ranking. Ranked by raw logits, it is still 0.496 ± 0.039 (per seed 0.439–0.544; every
  seed's 95% CI contains or lies below 0.5). Gradient boosting on HOG reaches 0.560
  (0.502–0.617). The CNN's failure on the photos is real, not a measurement artifact.
- **First hypothesis (ink density), not supported.** The renders are black lines on pure
  white; the photos have grey paper, shadows, texture, and angled lighting. The first
  hypothesis was that, with global average pooling, features that respond to dark area fire
  across a whole photo and push the logit toward "benzene ring" through an ink-density cue.
  The photo diagnostic found the opposite direction: darker photos get *lower* logits
  ([Photo diagnostic results: small CNN](#photo-diagnostic-results-small-cnn)).

**Decision.** The primary result stands. Later changes (for example the stage F
augmentations) are new, separately reported conditions, and every photo evaluation is in
`output/evaluation/photo_evaluations.csv`.

### Raw logits and the photo diagnostic

**Procedure.** Two additions that re-score the **same frozen checkpoints**. Neither adds a
model variant, changes the threshold, or tunes anything on the photos.
- Raw logits in the evaluation: prediction tables get a `logit` column, and rank metrics use
  logits when a model has them, so images whose probabilities round to exactly 0 or 1 keep
  their ranking.
- The photo diagnostic (`aliciadata_vision.evaluation.photo_diagnostics`) tests the
  ink-density hypothesis descriptively, by setting global grey-level statistics beside each
  image's seed-averaged logit.

Both are described in
[architecture §9, "Logits and the photo diagnostic"](SYSTEM_ARCHITECTURE.md#logits-and-the-photo-diagnostic).

**Results.** The human re-ran the `small_cnn_mixed` evaluation with `--overwrite`. It
reproduced the per-seed photo balanced accuracies (0.5, 0.497, 0.5, 0.5, 0.5) and the
primary comparison exactly (−0.056, 95% CI −0.100 to −0.011, p = 0.016). Only the rank
metrics changed. The re-run is in `photo_evaluations.csv` as a second evaluation of the
same models.

### Photo diagnostic results: small CNN

**Procedure.** From the human's run (`output/evaluation/small_cnn_mixed/diagnostics/`), on
1,680 test images and 396 photos (photo set v1). Almost nothing is padded (no renders, 3
photos), so the "content" statistics equal the whole-image ones.

**Results. Coverage: the photos lie entirely outside the renders in grey level.**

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
  and on the negative side in others (stage D2, below), so the side is not fixed by the
  task.

**Decision: caution for stage F.** This diagnostic makes grey-level conditions (contrast
normalization, binarization, paper-tint and lighting augmentation) the obvious next step.
Choosing them after seeing photo statistics and photo logits lets the photos influence
which methods are tried, and the stage F write-up must say so. The choice can also be
justified without the photos: printed paper photographed under room light is not pure
white. Whatever is tried, settings are chosen on synthetic validation data only, and every
variant evaluated on the photos is reported (`photo_evaluations.csv`).

### Stage D2: ResNet-18 regimes decided and trained

**Decision (before any ResNet-18 was trained).** ResNet-18 first, under four regimes:
frozen + linear head, partial fine-tuning of `layer4` only, full fine-tuning, and random
initialization, with the learning rates and shared settings in
[architecture §7](SYSTEM_ARCHITECTURE.md#7-models) kept as written. All four are
exploratory: the pre-declared primary comparison remains the small CNN's. All four are
trained on the mixed condition, evaluated on the test split and the photos with the
baselines alongside, and all are reported.

**Results: validation scores** (`output/runs/resnet18_*_mixed/`). All 20 runs (4 regimes ×
5 seeds) trained without the collapse seen in small-CNN run 1, and every run stopped early
on a validation plateau. 7,840 training and 1,680 validation images. Mean ± SD over 5
seeds:

| Regime | Trainable parameters | Val balanced accuracy | Best epoch | Minutes per seed |
|---|---|---|---|---|
| (a) frozen + linear head | 513 | 0.713 ± 0.002 | 14–35 | 2.3–3.8 |
| (b) partial (layer4) | 8.4 M | 0.884 ± 0.003 | 8–32 | 2.7–4.7 |
| (c) full fine-tuning | 11.2 M | 0.968 ± 0.003 | 17–42 | 3.8–6.5 |
| (d) random initialization | 11.2 M | 0.965 ± 0.003 | 31–39 | 5.4–6.3 |
| *small CNN, run 3 (reference)* | | *0.951 ± 0.007* | | |

These are selection scores, slightly optimistic. What the curves show:
- **(a) underfits.** Training and validation loss stay near 0.58 and 0.56. A linear head on
  globally pooled ImageNet features separates the classes only weakly.
- **(b) overfits.** Training loss reaches about 0 by epoch 10–15 while validation loss
  rises (0.33 → 0.47) and accuracy stays flat. With layers 1–3 frozen, layer4 memorizes the
  training images. That (b) scores below (d) suggests ImageNet's mid-level features suit
  line drawings poorly, but the learning rate also differs.
- **(c) and (d) end at about the same score.** (c) reaches 0.94–0.95 by epoch 3–5, (d)
  after about 15 epochs. The final difference (0.003) is about one SD, so on synthetic
  validation data pretraining mainly speeds up convergence.
- In (b), (c), and (d), training loss reaches 0.000 and validation loss creeps up late: the
  networks become very confident, the pattern that preceded the small CNN's saturated photo
  outputs.

**Note.** During these runs the GPU was underused (spiky utilization), most likely because
the CPU decoded and resized every image in every epoch (inferred from the code, not
profiled). A preprocessed-image cache was deferred and built in stage F1.

### Stage D2: ResNet-18 evaluation

**Procedure.** The best checkpoints of all 20 ResNet-18 runs were scored once on the
synthetic test split and the photos (photo set v1), with the classical baselines alongside
(`output/evaluation/resnet18_*_mixed/`). Mean ± SD over 5 seeds.

**Results.**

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
- (b): better in seeds 1, 3, and 4 (adjusted p = 0.007, 0.0006, 0.0005); not in seeds 0 and
  2 (0.36, 0.053).
- (c): better in seeds 0, 3, and 4 (adjusted p < 1e-7); not in seeds 1 and 2 (both 1.0).
- (a) and (d): no seed differs (adjusted p ≥ 0.5).

What the results show:
- **ImageNet pretraining is what transfers to the photos.** The two regimes that start from
  ImageNet weights and adapt them, (b) and (c), are the first models in the project to rank
  the photos well above chance (ROC-AUC 0.83 and 0.86). The same architecture from random
  initialization, (d), fails on the photos like the small CNN (0.50), although on the
  synthetic test split (c) and (d) are almost equal (0.965 vs 0.957). The synthetic test
  score does not predict photo performance.
- **The frozen backbone transfers its ranking but not its decisions.** (a) ranks the photos
  better than chance (0.71) yet predicts "benzene ring" for 169–184 of the 198 non-benzene
  photos: its photo logits are shifted toward the positive side.
- **Seeds matter enormously for full fine-tuning.** (c)'s photo balanced accuracy ranges
  from 0.558 to 0.894 across seeds that score 0.959–0.969 on the test split. Synthetic
  validation cannot tell these seeds apart, so no seed can be chosen for the photos without
  using the photos (CLAUDE.md, section 2). The result is the mean over seeds, 0.720 ±
  0.134, not the best seed. This is the underspecification problem: many models fit the
  synthetic data equally well but differ out of distribution.
- **Decisions still lag behind ranking.** In (b) and (c), photo ROC-AUC (0.83–0.86) is well
  above balanced accuracy (0.68–0.72), and most errors are false positives (e.g. (b):
  102–135 non-benzene photos called "benzene"). The photo logits are shifted relative to the
  0.5 threshold. Adjusting the threshold on the photos is not allowed (CLAUDE.md,
  section 2); a threshold fixed on synthetic data, or a declared, cross-validated
  calibration experiment on the photos, would be separate conditions.
- **Random initialization puts the photos at an arbitrary extreme.** Seeds 0 and 3 of (d)
  call every photo "benzene ring", seeds 1 and 2 call every photo "no benzene ring", and
  seed 4 almost every photo "no benzene ring". The from-scratch networks agree on the
  renders and disagree completely on the photos.

### Stage D2: ResNet-18 photo diagnostic

**Procedure.** The photo diagnostic was run on all four regimes. Coverage is the same as for
the small CNN (it depends only on the images): no photo lies inside the renders' range of
mean grey level, and 13% inside their range of dark-pixel fraction.

**Results. Seed-averaged logit, mean (10th–90th percentile), by dataset and label:**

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

**Decision: implication for stage F.** Pretraining narrowed the gap that the grey-level
shift created, but did not close it. Grey-level conditions (contrast normalization,
binarization, tint and lighting augmentation) remain natural next conditions, now with a
from-scratch vs pretrained contrast to test them on. The caution above applies: these
conditions were suggested by photo statistics, and the write-up must say so.

---

## 2026-12-06

### Stage E: majority vote over seeds

**Procedure.** `aliciadata_vision.evaluation.majority_vote` combines the seeds of one
evaluated CNN experiment
([architecture §10, "Majority vote over seeds (stage E)"](SYSTEM_ARCHITECTURE.md#majority-vote-over-seeds-stage-e)).

**Which experiments.** The human chose ResNet-18 full fine-tuning for the vote and the error
review. That regime was named after its photo results had been seen, so choosing it is a
choice made with the test set in view. The rule "highest mean synthetic validation balanced
accuracy" also picks it, but only narrowly (0.968 ± 0.003 vs 0.965 ± 0.003 for scratch).
**Decision:** to keep the ensemble result from being cherry-picked, compute the vote for all
four ResNet-18 regimes and report every one. The contact sheets and error analysis are
inspected for full fine-tuning. The vote was run for all four regimes.

**Results** (photo set v1; `output/evaluation/resnet18_<regime>_mixed/vote/`). Five seeds per
regime, the same 1,680 test images and 396 photos as in stage D2, 2,000 bootstrap
resamples. All exploratory: no primary comparison was declared for these experiments.

| Regime | Test BA | Photo BA (95% CI) | Photo ROC-AUC (95% CI) | Photo FP / FN | Gap (95% CI) | Photo BA, single-seed mean ± SD (stage D2) |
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
- **(b) partial:** better than seed 0 (+0.056, 0.027–0.085; Holm p < 0.001). Against seed 2
  (+0.030, 0.005–0.056) the difference is not significant after correction (Holm
  p = 0.052); no significant difference from seeds 1, 3, 4.
- **(a) frozen:** within ±0.023 of every seed; only seed 3 differs before correction (Holm
  p = 0.054).
- **(d) scratch:** no photo is unanimous. The seeds split into two that call nearly every
  photo positive (seeds 0 and 3) and three that call nearly every photo negative, so the
  vote equals the negative-leaning majority: identical to seed 4, and within ±0.018 of
  every seed (none significant).

Vote vs the strongest classical baseline (gradient boosting on HOG) on the photos: (c)
+0.245 (0.192–0.300), (b) +0.141 (0.088–0.192), (a) −0.003 (−0.052 to 0.045), (d) −0.038
(−0.085 to 0.009). (c) and (b) are significant after Holm correction; (a) and (d) are not.

What these results support:
- **Voting helps most where the seeds disagree.** Full fine-tuning had the largest seed
  spread on the photos; its vote is 0.08 above the single-seed mean and its photo ROC-AUC
  from the mean logit (0.918) is above the single-seed mean (0.857). It is still a 5-model
  ensemble, not a single model: it costs five times the inference, and the comparison with
  single models is not like for like.
- **The pretrained regimes' errors are almost all false positives** (74–173 FP vs 4–6 FN):
  non-benzene photos called "benzene ring". The ranking is much better than the decisions
  (ROC-AUC 0.918 vs BA 0.801 for full), consistent with the logit shift on photos seen in
  stage D2. Fixing the threshold on photos would be selection on the test set; a shift must
  be addressed on synthetic data (stage F), not by tuning here.
- **The vote does not rescue scratch training.** Its seeds saturate the photos to arbitrary
  sides (stage D2), and the vote inherits whichever side has the majority.
- **The synthetic-to-real gap stays at 0.16–0.19 for every pretrained regime**, vote or no
  vote, against 0.45 for scratch.
- **Caveat on the choice of regime.** Full fine-tuning was chosen for the error review after
  its photo results had been seen. The contact sheets of its 74 false positives and 5 false
  negatives (photo set v1) were the input to the error review. The human's categories, for
  photo set v2 and covering degradation too, are in
  [Error review recorded](#error-review-recorded).

### Stage F1 pre-declared: photo-like degradation

**Question.** Does training on renders degraded the way printing and photography degrade a
page narrow the synthetic-to-real gap of ResNet-18 full fine-tuning? Without degradation
that gap was 0.16–0.19 for every pretrained regime, with many false positives and a logit
shift on the photos (stages D2 and E).

**Procedure.** `resnet18_full_mixed_degrade` (degradation on) vs `resnet18_full_mixed` (off,
the stage D2 runs). The two configs differ only in `degradation_config` and
`training.cache_images`, which is a speed-up that does not change the network input; a test
enforces this. Seeds 0–4, so the majority vote also works. The families, the pipeline and
the image cache are described in
[architecture §8, "Photo-like degradation (stage F1)"](SYSTEM_ARCHITECTURE.md#photo-like-degradation-stage-f1).

**Decision: pre-declared primary comparison** (before any degraded run): photo balanced
accuracy, mean over the 5 seeds, degradation on minus off, with a paired bootstrap over the
same 396 photos (`primary_comparison.reference_experiment`). Everything else is
exploratory, including the majority vote, the synthetic test results, and any later
leave-one-family-out ablation.

**How the settings were chosen (and the caveat).** Each range comes from the physics of
printing and photographing a page, given per family in the config file, not from photo-set
results. There is no "look but don't score" photo subset, because every photo had already
been evaluated. **Caveat to report with the results:** the photo diagnostics had already
shown a grey-level shift, which made the paper, lighting, and shadow families the obvious
ones to include. Their ranges are physical, but the decision to include them was made after
seeing photo statistics.

**Selection of the base regime used the photos.** Full fine-tuning was chosen as the base
for F1 after its photo results were known (stage E). The primary comparison is still paired
and pre-declared, but the regime choice was not blind.

### Stage F1 results: photo-like degradation

Photo set v1. Sources: `output/evaluation/resnet18_full_mixed_degrade/` (`primary.json`,
`seed_summary.csv`, `gap.csv`, `vote/`) and, for degradation off,
`output/evaluation/resnet18_full_mixed/`. These are the v1 outputs, now in
`output/archive/photos_v1/`. On photo set v2 the primary difference is +0.158 (0.137 to
0.180), and the vote has 35 false positives and 7 false negatives
([Photo set v2: every model re-scored](#photo-set-v2-every-model-re-scored)).

**Primary comparison (pre-declared).** Photo balanced accuracy, mean over seeds 0–4:

| | Degradation off | Degradation on |
|---|---|---|
| Mean ± SD over seeds | 0.720 ± 0.134 | 0.873 ± 0.011 |
| Per seed (0–4) | 0.770, 0.616, 0.558, 0.894, 0.760 | 0.881, 0.869, 0.886, 0.861, 0.866 |

Difference (on − off) **+0.153, 95% CI 0.130 to 0.176**, paired bootstrap over the 396
photos: none of 2,000 resamples was at or below zero (p < 0.0005). The reference values are
the stage D2 checkpoints, re-scored by this evaluation, and they match the D2 results.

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
  above each seed. Only the difference with seed 3 has an uncorrected 95% CI excluding zero,
  and none is significant after Holm adjustment. As in stage E, an ensemble against a single
  model is not a like-for-like comparison.

Limitations of this result:
- **The families were not ablated.** All nine were switched on together, so this does not
  show which ones help. Leave-one-family-out runs would be separate, exploratory
  experiments, each costing 5 more seeds.
- **The choice of the grey-level families was not blind** (the caveat in the pre-declaration
  above): the photo diagnostics had already shown a grey-level shift.
- **One photo set.** All 396 photos come from two companion volumes of one textbook
  (McMurry's *Organic Chemistry*, 6th edition, and its study guide, both 2003). The
  improvement may not carry over to other books, print processes, or cameras. With no
  per-photo source information, this cannot be checked within the set.
- **One network and regime.** Only ResNet-18 full fine-tuning was trained with degradation.
  Whether it helps the frozen, partial, or from-scratch regimes is untested.
- **Selection of the base regime used the photos** (see the pre-declaration above).

**Decision.** Degradation on and off (ResNet-18 full fine-tuning) are the two conditions
compared in stages F2–F4.

### Photo set v2: one photo moved

**Procedure.** The human moved one photo, `1_benzene_ring/benzene_ring.9896.jpg` →
`0_non_benzene_ring/non_benzene_ring.9896.jpg` (photo set v2, 199 / 197).
- **The photo:** a steroid skeleton (the visible caption begins "Cholest…"). It has no
  benzene ring, so by the label definition it is a negative. The human judged it to have
  been filed in the wrong folder.
- **How it was found:** in the error review. It appeared as a false negative on the stage E
  contact sheet of `resnet18_full_mixed_degrade`.
- **What was not done:**
  - No other photo was moved or deleted.
  - The classes were not re-balanced. Balanced accuracy, ROC-AUC and MCC work at 199 / 197.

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
  and F1. They are kept as they were, and v2 results are added beside them, labelled "photo
  set v2".

**Now:** [architecture §10, "Photo-set change log"](SYSTEM_ARCHITECTURE.md#photo-set-change-log).

### Photo set v2: every model re-scored

**Procedure.**
- **What was re-run:** every photo evaluation, diagnostic, majority vote and attribution.
- **What was not re-run:** no model was retrained, because the photos are never used in
  training.
- **Where v1 outputs are kept:** archived by the human in `output/archive/photos_v1/`.
- **Photo evaluation log:** `photo_evaluations.csv` grew from 77 to 140 rows, so it holds
  both versions.

**Results.** *How each model voted on the moved photo (seed-majority vote, or the single
model for the baselines):*
- **Called it "no benzene ring" (it gains a correct answer):**
  - ResNet-18 frozen, partial, scratch, and full with degradation;
  - with degradation, every seed's Grad-CAM map for it is empty: no evidence for "benzene"
    anywhere.
- **Called it "benzene ring" (it loses one):**
  - ResNet-18 full without degradation, unanimously;
  - its seed-mean map has its border share at 0.35, so the evidence it used is not mostly at
    the border.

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

**Decision.** Photo set v2 is the current set. The numbers quoted in the blog post
(RESULTS_TABLE.md) are all v2.

### Photo ground truth: the class folders

**Decision.** Each photo's label is the class folder it sits in. The human sorted the photos
into these folders, using the label definition, before any model was trained. That sort is
therefore an independent judgment, made blind to every model's output, and it is the only
label the photos need. There is **no manual labelling step**: no review web page, no
blinding option, and no second per-photo judgment. This replaces the review-sheet plan of
2026-12-04 ([Photo set v1 sorted](#photo-set-v1-sorted)).

**Now:** [architecture §10](SYSTEM_ARCHITECTURE.md#10-photo-ground-truth-and-error-review).

### Stage F3: Grad-CAM pre-declared and run

**Question.** Do the networks call "benzene ring" because of the ring? And did degradation
training change *where* they look, or only how they decide? Method and scores:
[architecture §9, "Interpretability: Grad-CAM (stage F3)"](SYSTEM_ARCHITECTURE.md#interpretability-grad-cam-stage-f3).

**Decision: pre-declared primary comparison** (before any attribution was computed):
`ring_mass`, averaged over the 5 seeds per test positive and then over images, degradation
on minus off. Test: paired bootstrap over molecules, so each molecule's Kekulé and circle
images move together. Everything else is exploratory: the other scores, the per-style and
correct/incorrect slices, the photo maps, and the sanity check.

**Results** (`output/attribution/gradcam_full_degradation/`). 840 test positives (420
molecules, each in both styles), 5 seeds per experiment, every image with a benzene region.

*Primary comparison (pre-declared).*

| | Off (`resnet18_full_mixed`) | On (`resnet18_full_mixed_degrade`) |
|---|---|---|
| `ring_mass`, seed-mean maps | 0.133 | 0.145 |
| `ring_mass` per seed, mean ± SD | 0.134 ± 0.002 | 0.145 ± 0.007 |

- **Difference (on − off):** +0.011, 95% CI 0.010 to 0.012 (paired bootstrap over molecules,
  2,000 resamples, p < 0.0005).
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
  +0.011 Kekulé). Pointing is lower for Kekulé than for circle in both experiments (off 0.60
  vs 0.65; on 0.64 vs 0.70).
- **Missed test positives without degradation (22–31 per seed):**
  - the maps sit on the border: `edge_mass` 0.46–0.60, against 0.28–0.29 for correct images;
  - `ring_mass` is 0.07–0.10.
- **Missed test positives with degradation:** more mixed. Empty maps (no positive evidence
  for "benzene" anywhere) occur almost only here: 19 image-seed pairs with degradation, 3
  without.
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

*Photos (qualitative).* This is Claude's reading of the contact sheets, not error categories
recorded by the human.
- **Correct positives:**
  - With degradation: compact maps centred on the ring, in nearly every sampled photo.
  - Without degradation: also on the ring for most confident photos. Lower-probability
    photos have diffuse maps, often on a substituent label or the top edge.
- **False positives with degradation (35):** the peak is usually on one of two things:
  - an atom-label group beside a ring (`CH3`, `OCH3`, `CH2OH`, `CHCl3`, `CH(CH3)2`);
  - a six-membered ring drawn with one or two C=C bonds (cyclohexenes, cyclohexadienes).

  A few peaks sit on caption text.
- **False positives without degradation (74):** the maps are broader, and often spread over
  text bands or the top of the photo.
- **False negatives with degradation (8 under photo set v1, 7 in v2):** first impression
  from the sheets: mostly close-up crops where the ring fills the frame, which suggested
  scale as the cause. The error review later did not support this
  ([Error review recorded](#error-review-recorded)). Four of them (0088, 9786, 9831, 9843)
  are also missed without degradation.
- **Photo `edge_mass` by vote outcome** (photo set v2;
  `output/attribution/gradcam_full_degradation/summary_photos.csv`). Under v1 one photo sat
  in different cells (Off: TP 193, FP 74; On: FN 8, TN 163); moving it to the no-benzene
  folder changed only the FP mean without degradation (0.48 → 0.47).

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
    the frame would fit central maps, but the error review found few of them.
  - **TN:** high in both experiments (about 0.6). The map explains the benzene output, so
    for a photo called negative it shows where the weak positive evidence lies, not what
    drove the "no" decision. TN `edge_mass` is therefore not a sign of a border shortcut.
  - **Reproducibility:** the re-run reproduced `primary.json` and `sanity.csv` exactly.

**Limitations.**
- **Resolution:** a 7 × 7 grid at 224 px, about one ring per cell. The scores measure which
  region drove the decision, not which bonds.
- **Single method:** Grad-CAM only; no second attribution method to cross-check against.
- **No photo scores:** there are no photo ring masks, so the photo findings are qualitative.
- **Summary maps:** the photo maps are seed means.
- **Shortcut on photos:** the false-positive peaks on substituent labels suggest that
  "ring-adjacent atom label" is a partial shortcut. That is a hypothesis from the sheets,
  not a measured result ([Error review recorded](#error-review-recorded)).

### Stage F2: robustness pre-declared and run

**Question.** How fast does each trained model's accuracy fall when the synthetic test
images are corrupted? And does F1's degradation training help against corruptions it was
**not** trained on? Method, corruptions and statistics:
[architecture §9, "Robustness to test-time corruptions (stage F2)"](SYSTEM_ARCHITECTURE.md#robustness-to-test-time-corruptions-stage-f2).
The severities were set from geometry and the physics of printing and photography before
any F2 result existed; the photo contact sheets of earlier stages had been seen, as for F1.

**Decision: pre-declared primary comparison** (before any F2 result).
- **Score:** `unseen` aggregate robustness, seed mean.
- **Comparison:** `resnet18_full_mixed_degrade` minus `resnet18_full_mixed`.
- **Test:** paired bootstrap over molecules.
- **It asks:** does F1's degradation training generalize beyond the effects it was trained
  on?
- **Everything else is exploratory:** the `f1_overlap` and `all` scopes; the per-kind
  curves; the other four regimes; the comparison with photo accuracy across experiments
  (with 6 experiments, a 6-point Spearman correlation, descriptive only).

**Results** (`output/robustness/corruptions_v1/`, CUDA).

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
  "unseen" kind closest to an F1 family (Gaussian noise). Leaving it out, as an exploratory
  check computed by hand from the kind means with no CI, the `unseen` difference is +0.017.
  Leaving out `line_thicken` instead gives +0.035.

*Caveat found in the example figures.* `line_thicken` at 3–5 px fills the rings into solid
blobs, so the drawing no longer shows a ring. Those severities test ink spread past the
point where the label can be read from the image, not robustness. At radius 3 all six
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

- **Collapse to one class:** the small CNN falls to 0.50 under contrast, Gaussian noise and
  salt-and-pepper. The scratch ResNet falls to 0.52 under contrast. Both are near 0.50 on
  the photos.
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
  - The F1-overlap kinds were chosen to imitate photos, so a high correlation is expected.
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
- **Positives dropped:** up to 200 of 840 (zoom-in 1.5) and 112 (translation 0.25); details
  in `conditions.csv`.

**Limitations.**
- **No distribution-shift tests:** an unseen depiction style, a held-out scaffold family,
  and a different renderer are not tested. The first needs the style-only models, the second
  a scaffold split and retraining, and no second renderer is available.
- **Single shifts:** each corruption is applied alone. Photos combine several effects at
  once.

### Stage F4 pre-declared: learning curves

**Question.** How much does ImageNet pretraining help as the training set shrinks? And how
do the synthetic test score and the photo score, and the gap between them, change with
training-set size? Design, settings and statistics:
[architecture §8](SYSTEM_ARCHITECTURE.md#8-training) (training settings) and
[§9, "Learning curves (stage F4)"](SYSTEM_ARCHITECTURE.md#learning-curves-stage-f4).

**Decision: implementation choices.**
- `train_molecules_per_class` keeps nested subsets by `subset_rank`; validation is never
  subsampled.
- `training.min_steps_per_epoch: 120` gives every size about the same number of optimizer
  steps. Without it, 50 molecules per class (200 images, 4 steps per pass) would get 240
  steps in 60 epochs and early stopping after 40 steps of patience, against about
  3,000–6,500 steps in the full-data runs. 120 is just below the 123 steps of one full-data
  pass at batch size 64, so the full-data point is the existing experiment, not retrained.
  A fixed-epoch design would confound data size with training length.
- Checkpoint selection uses the full validation set (840 molecules) at every size, to keep
  selection noise equal across sizes.

**Decision: pre-declared primary comparison** (before any learning-curve run): on the
synthetic test split, seed-mean balanced accuracy of `pretrained_full` minus `scratch` at
each size, averaged over the six sizes (each size weighs the same); paired bootstrap over
test molecules; one test, no multiplicity correction. The test split rather than the
photos, because the question is about data efficiency on the task the networks were
trained for, and the test split's 840 molecules give much tighter intervals than 396
photos. Exploratory: every photo result, the gap, the degradation regime, and the pairwise
regime differences at each size (Holm-adjusted within each dataset).

**Cost.** 15 new experiments x 5 seeds = 75 runs. With the step floor, each run costs about
as much as a full-data run of the same regime, plus validation once per epoch.

---

## 2026-12-07

### Stage F4 results: learning curves

**Results** (`output/learning_curves/resnet18_v1/`, 75 new runs; photo set v2).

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
- **Pretraining matters most when data are scarce.** The advantage is +0.19 to +0.25 up to
  500 molecules per class, then +0.04 at 1,000 and +0.008 at the full set (CI 0.001–0.015).
  Scratch is near chance up to 250 per class (best epochs 1–20, validation balanced
  accuracy 0.53–0.62) and catches up between 500 and 1,000.
- **Degradation training also helps on the synthetic test** at 100–1,000 molecules per
  class (+0.02 to +0.06 over pretrained full, every CI excluding 0). It acts as a
  regularizer there, not only as photo realism. At 50 per class the two are equal.
- **Without degradation, the photos stay near chance at every size below the full set.**
  Most seeds call nearly every photo "benzene" (for example, at 250 per class four seeds
  predict class 1 for all 396 photos). Photo ROC-AUC (0.67–0.77) is well above balanced
  accuracy, so the ranking partly transfers but the 0.5 threshold does not. The threshold is
  not tuned on photos (CLAUDE.md, section 2).
- **With degradation, 250 molecules per class already beat full-data training without it
  on the photos** (0.789 vs 0.718), and 500 per class reaches 0.856, close to the full-data
  0.876. Photo ROC-AUC is 0.96–0.97 from 500 per class up.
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
- **One hyperparameter setting for every size.** Every point reuses the full-data learning
  rate and schedule. Scratch at 50–250 per class may be partly an optimization failure that
  per-size tuning (on validation data) could reduce, so the primary difference is "with
  these settings". The pretrained regimes need no such tuning to learn at 50 per class.
- **Every run stopped early**, and the step floor worked as intended: 2,400–6,400 optimizer
  steps per run at every size, against 3,200–6,400 for the full-data runs.

**Limitations.**
- **One subset per size:** the nested subsets are one seeded draw (`subset_rank`); seeds vary
  initialization and batch order, not which molecules are drawn. Variation between draws is
  not measured, so the CIs describe test-set sampling for these subsets.
- **Molecules, not images:** two renders per molecule throughout; "size" counts molecules.
- **Repeated passes:** small subsets get the same steps from many more passes (about 30
  passes per epoch at 50 molecules per class), so the curves compare the same training
  budget, not the same number of passes, and small subsets can overfit more. Early stopping
  on the full validation set is the guard.
- **Full validation set:** checkpoint selection uses 840 validation molecules at every size,
  more labelled data than a truly data-constrained project would have. This keeps selection
  noise equal across sizes, as decided before the runs.

### Bleed-through seen on a negative

**Results.** The blog figure of degradation examples shows, in two draws, a negative with a
faint, mirrored benzene ring from a positive bleed-through donor. The donor is another
image of the batch, chosen regardless of class (so that faint rings are not tied to one
class). Settings in `configs/augment/photo_degradation.yaml`: applied with probability 0.2,
darkening 0.05–0.2.

**Decision.** No change. The label stays that of the drawn molecule, as on a real page with
show-through. How often this happens in training, and whether it affects the models, was
not measured; it is listed as a limitation.

### Error categories added

**Procedure.** Before any photo was categorized, two categories were added to the
optional error categories, from the Grad-CAM review (stage F3):
- `close_up_scale`: a close-up crop where the ring is larger than any ring in the training
  images, added as the suspected cause of the false negatives with degradation;
- `ring_adjacent_label`: atom labels next to a non-benzene ring, the suspected
  false-positive shortcut.

**Now:** [architecture §10, "Optional error categories"](SYSTEM_ARCHITECTURE.md#optional-error-categories).

### Error-review template created

**Procedure.** The error review for the blog post uses one shared file,
`reviews/photo_errors.csv`, for the votes of full fine-tuning and full fine-tuning with
degradation. Claude created the file as a blank template: the 92 photos that are errors in
either vote, with each vote's outcome in `outcome_resnet18_full_mixed` and
`outcome_resnet18_full_mixed_degrade`, and empty `error_category` and `notes` columns.

**Decision.** The human fills in the categories; no code writes to the file from then on.
With one file, a photo that both models get wrong gets a single category.

### Project scope narrowed

**Decision.** The project's end product is one "Methods and Results" blog post, and the
scope is what that post needs: keeping RESULTS_TABLE.md correct, the blog-figures script,
the error review, the limitations summary, and documentation cleanup. Further experiments
(per-family degradation ablation, a held-out scaffold family, other backbones, other
attribution methods, few-shot use of the photos) are out of scope unless the human reopens
them. The full statement is in CLAUDE.md, "Project scope".

---

## 2026-12-08

### Error review recorded

**Procedure.** The human recorded an error category for each of the 92 photos in
`reviews/photo_errors.csv` (photo set v2). `aliciadata_vision.evaluation.error_review`, run
by the blog-figures script, tabulates it in
[figures_and_tables/ERROR_REVIEW.md](../figures_and_tables/ERROR_REVIEW.md) and fig10;
the counts are frozen in RESULTS_TABLE.md §9.

**Results.**
- **False negatives with degradation:** the human categorized the vote's 7 false negatives
  as `poor_photo_quality` 5, `close_up_scale` 1, and `unusual_depiction` 1. Scale accounts
  for one false negative per model, not most of them, so the first impression from the
  Grad-CAM sheets (stage F3) is not supported.
- **False positives:** the human put `ring_adjacent_label` on 42 of 75 false positives
  without degradation and 25 of 35 with it.

**Decision.** The ring-adjacent-label shortcut stays a hypothesis. The categories are
judgments made while looking at the errors, so they describe the errors; they do not test
the shortcut.

**Limitations.**
- **Only errors were categorized:** correctly classified photos have no category, so a
  category count is not a rate and cannot say how many correct photos share a feature the
  errors show.
- **Counts only, no statistics:** the false negatives (5 and 7) are too few to compare
  categories between the votes.
- **One category per photo:** the two votes share one file, so a photo wrong under both gets
  a single category, even if the two models failed for different reasons.

---

## 2026-12-09

### `ring_adjacent_label`: the definition as applied

**Procedure.** The human described how the category was actually assigned when the 92
errors were categorized (2026-12-08): to any error, false positive or false negative, where
lines and/or letters sit close to a ring, whether the ring is a benzene ring or not. The
definition recorded on 2026-12-07 ([Error categories added](#error-categories-added)) was
narrower: atom labels next to a non-benzene ring, as the suspected false-positive shortcut.

**Results.** No category changed, so every count in
[Error review recorded](#error-review-recorded) and RESULTS_TABLE.md §9 stands. Under the
definition as applied, the one false negative in the category (`benzene_ring.9801`,
without degradation) fits it; under the 2026-12-07 wording it did not, which had been left
open.

**Decision.** The definition as applied is the category's definition. The category was
chosen because a human review suggested that lines and letters near a ring confuse the
networks. Architecture §10 and LIMITATIONS.md are updated to it.

**Limitations.**
- **Written down after the categories were assigned.** It records what was done, not a
  rule fixed beforehand.
- **Broader than the shortcut it was meant to flag.** It no longer separates labels next to
  a non-benzene ring (the suspected false-positive shortcut) from clutter near a benzene
  ring. The shortcut stays a hypothesis, and category counts are still not rates (only
  errors were categorized).

**Now:** [architecture §10, "Optional error categories"](SYSTEM_ARCHITECTURE.md#optional-error-categories).

### Blog post plan

**Decision.** The "Methods and Results" post is short and written in the first person (the
human), for a general data-science audience: results first, engineering second. It points
to this repository for every detail.
- **Outline:** introduction; methods (two short paragraphs and the dataset table of
  RESULTS_TABLE.md §1); results (the figures with captions); analysis (the error review);
  discussion, ending with a four-sentence caveats paragraph that links to LIMITATIONS.md.
- **No stage letters.** Each step is named by what it does (the classical baselines, the
  simple CNN, the ResNet-18 regimes, the majority vote, photo-like degradation, robustness,
  Grad-CAM, learning curves).
- **Headline number:** 89% is the 5-seed majority vote of ResNet-18 full fine-tuning with
  degradation (photo accuracy and balanced accuracy both 0.894). The same sentence gives
  the single-model figure (seed-mean balanced accuracy 0.876).
- **Earlier study.** The post compares with the human's 2025 study (VGG16, trained on
  photos, 0.7636 accuracy on 110 test photos) as a different setup, not a like-for-like
  comparison. The current 396 photos are a subset of that study's 410. Its numbers and
  source are in RESULTS_TABLE.md §10.
- **Figures:**
  - a new figure 0 shows benzene in both notations, drawn with the render defaults;
  - fig08 marks the corruptions that overlap the training degradation with an asterisk
    instead of "(in F1)";
  - fig09 (exploratory, six points) is left out of the post;
  - of fig07, only the panel with degradation is shown.
- **Draft:** `figures_and_tables/BLOG_DRAFT.md`. CLAUDE.md, "Project scope", records these
  rules.
