# Limitations

A summary for the "Methods and Results" post (linked from its Discussion). It collects caveats that are
already recorded in [docs/SYSTEM_ARCHITECTURE.md](../docs/SYSTEM_ARCHITECTURE.md) (the
design) and [docs/DECISION_LOG.md](../docs/DECISION_LOG.md) (each experiment and its
results), and adds no new results. The references in brackets point to the full
discussion: `§N` is a section of SYSTEM_ARCHITECTURE.md, and "Log:" is an entry of the
decision log. Numbers are in [RESULTS_TABLE.md](RESULTS_TABLE.md).

## 1. The photo set

- **One textbook, one camera.** All 396 photos come from McMurry's *Organic Chemistry*
  (6th edition, 2003) and its study guide, and were taken with one camera. Book and era
  cannot differ by class, but every photo result describes that book's drawing and print
  style. Whether the findings carry over to other books, print processes, or cameras is
  untested. [§15; Log: [Stage F1 results](../docs/DECISION_LOG.md#stage-f1-results-photo-like-degradation)]
- **One depiction convention.** Every photographed benzene ring is drawn with alternating
  double bonds. The photos test only the Kekulé half of what the mixed-style models learned;
  circle depictions are measured on synthetic images only. [§5, §15]
- **Small sample.** With about 400 photos, a 95% CI on accuracy is roughly ±3–5 percentage
  points. Small differences between models on the photos are usually not meaningful;
  comparisons are paired, with CIs. [§15]
- **Confounds can only be inspected, not measured.** Captions, crop, shadows, viewing angle,
  focus, and paper tone are not recorded per photo. They are examined through Grad-CAM
  overlays and contact sheets of the errors, not with statistics. [§15]
- **Labels are a human reading.** Each photo's label is the class folder it was sorted into
  before any model was trained, using the plain-language definition in §3. They are not
  computed from structure, so exact labels hold for the synthetic data only: a photo error
  can be a disagreement with the label rather than a model failure. [§3, §15]
- **One label correction, found through a model's error.** One photo (a steroid) was moved
  to the no-benzene folder after it appeared as a false negative in the error review
  (photo set v2). Mislabels that the models agree with are not looked for this way, so
  corrections found like this tend to raise the reported scores. Every regime was
  re-scored on v2. [§10, "Photo-set change log"; Log:
  [Photo set v2: one photo moved](../docs/DECISION_LOG.md#photo-set-v2-one-photo-moved)]

## 2. Where the photos influenced choices

The photos were never used for training, early stopping, or tuning settings, and every
photo evaluation is logged (`output/evaluation/photo_evaluations.csv`). Some choices about
*what to try* were still made after seeing photo results:

- **The degradation families were not chosen blind.** The photo diagnostics had already
  shown a grey-level shift, which made the paper, lighting, and shadow families the obvious
  ones to include. Their ranges come from the physics of printing and photography, but the
  decision to include them came after seeing photo statistics. There was no "look but don't
  score" photo subset. [§8; Log:
  [Photo diagnostic results: small CNN](../docs/DECISION_LOG.md#photo-diagnostic-results-small-cnn),
  [Stage F1 pre-declared](../docs/DECISION_LOG.md#stage-f1-pre-declared-photo-like-degradation)]
- **The regime for the error review was chosen after its photo results were seen**
  (ResNet-18 full fine-tuning). [Log:
  [Stage E: majority vote over seeds](../docs/DECISION_LOG.md#stage-e-majority-vote-over-seeds)]
- **Many variants were scored on the same photos.** Five stages (D1, F1–F4) each
  pre-declared one primary comparison; everything else, including all of stages D2 and E,
  is exploratory. [§9, "Pre-declared primary comparisons"]

## 3. The synthetic data

- **Some depiction cues remain.** Size and ring count are matched between classes; the
  following are not, and results are broken down by them [§15]:
  - *Circles:* in circle style, every positive has a circle, but a negative has one only if
    it has an aromatic ring. Data version 2 weakens this cue but does not remove it.
  - *Number of circles:* positives often have several benzene rings.
  - *Heteroatom labels:* negatives carry more O, N, and S labels, so text density differs by
    class.
- **Stereo bonds are not drawn.** This removes a class cue (stereocentre-rich negatives),
  but textbook diagrams with wedges are slightly out of distribution. [§15; Log:
  [Render version 2](../docs/DECISION_LOG.md#render-version-2-stereo-bonds-removed)]
- **One renderer, one drawing convention per style.** Images come from RDKit only; in circle
  style each ring of a fused system gets its own circle; Kekulé style uses RDKit's chosen
  Kekulé structure. [§15]
- **Single-ring molecules are split per molecule.** Under the scaffold split, molecules with
  exactly one ring are not grouped by scaffold (otherwise all simple substituted benzenes
  would land in training). Close analogues such as toluene and ethylbenzene can therefore
  fall in different splits, which makes single-ring cases somewhat easier. [§4; Log:
  [Scaffold split](../docs/DECISION_LOG.md#scaffold-split-single-ring-molecules-split-per-molecule)]

## 4. Experimental design

- **One backbone.** Only ResNet-18 (plus a small CNN) was compared. Degradation was tried
  with full fine-tuning only; whether it helps the frozen, partial, or from-scratch regimes
  is untested. [Log: [Stage F1 results](../docs/DECISION_LOG.md#stage-f1-results-photo-like-degradation)]
- **The degradation families were switched on together.** The experiment does not show
  which of the nine families help. [Log:
  [Stage F1 results](../docs/DECISION_LOG.md#stage-f1-results-photo-like-degradation)]
- **Bleed-through can put a faint ring on a negative.** The show-through image is another
  training image chosen regardless of class, so a no-benzene image can show a faint,
  mirrored benzene ring (visible in fig02). The label stays that of the drawn molecule, as
  on a real page. How often this happens, and whether it matters, was not measured.
  [§8; Log: [Bleed-through seen on a negative](../docs/DECISION_LOG.md#bleed-through-seen-on-a-negative)]
- **Seed variation is large without degradation.** Photo balanced accuracy varies widely
  between seeds (for example, full fine-tuning's seed SD in RESULTS_TABLE.md §3). Several
  bootstrap CIs (learning curves, Grad-CAM) resample images or molecules only, not seeds, so
  seed spread is the better guide to stability. The classical baselines are single fitted
  models, so their CIs contain no seed variation at all. [Log:
  [Stage D2: ResNet-18 evaluation](../docs/DECISION_LOG.md#stage-d2-resnet-18-evaluation),
  [Stage F3](../docs/DECISION_LOG.md#stage-f3-grad-cam-pre-declared-and-run),
  [Stage F4 results](../docs/DECISION_LOG.md#stage-f4-results-learning-curves)]
- **Learning curves, with these settings.** Every training-set size reuses the full-data
  learning rate and schedule; training from scratch at small sizes may partly be an
  optimization failure that per-size tuning could reduce. Each size is one seeded draw of
  molecules, so variation between draws is not measured. Checkpoint selection uses the full
  validation set at every size, more labelled data than a truly data-constrained project
  would have. [§8; Log: [Stage F4 results](../docs/DECISION_LOG.md#stage-f4-results-learning-curves)]
- **A fixed 0.5 threshold.** The threshold may not be tuned on photos, so several models
  rank photos far better (ROC-AUC) than they classify them (balanced accuracy). The gap is
  a calibration problem the project deliberately leaves unsolved. [§9; Log:
  [Stage D2: ResNet-18 evaluation](../docs/DECISION_LOG.md#stage-d2-resnet-18-evaluation),
  [Stage E](../docs/DECISION_LOG.md#stage-e-majority-vote-over-seeds)]
- **Small gaps can be a floor effect.** A model near chance on the synthetic test set has
  little to lose on the photos; the synthetic-to-real gap is informative only for models well
  above chance. [Log:
  [Baseline evaluation](../docs/DECISION_LOG.md#baseline-evaluation-on-the-test-split-and-photos),
  [Stage F4 results](../docs/DECISION_LOG.md#stage-f4-results-learning-curves)]

## 5. Interpretability

- **One method, coarse maps.** Grad-CAM only, on a 7 × 7 grid at 224 px (about one ring per
  cell): the scores show which region drove the decision, not which bonds. No second
  attribution method cross-checks it. [§9, "Interpretability"; Log:
  [Stage F3](../docs/DECISION_LOG.md#stage-f3-grad-cam-pre-declared-and-run)]
- **Photo findings are qualitative.** There are no ring masks for the photos, so ring-based
  scores exist for synthetic images only; the photo maps are seed means. [§9,
  "Interpretability"; Log: [Stage F3](../docs/DECISION_LOG.md#stage-f3-grad-cam-pre-declared-and-run)]
- **The "ring-adjacent label" shortcut is a hypothesis.** False-positive peaks on substituent
  labels suggest it, and the error review puts most false positives in the
  `ring_adjacent_label` category ([ERROR_REVIEW.md](ERROR_REVIEW.md)). But those categories
  are judgments made while looking at the errors, and the category as applied is broader
  than the shortcut (lines or letters near any ring, benzene or not); no experiment tested
  the shortcut. [§10, "Optional error categories"; Log:
  [Stage F3](../docs/DECISION_LOG.md#stage-f3-grad-cam-pre-declared-and-run),
  [Error review recorded](../docs/DECISION_LOG.md#error-review-recorded),
  [`ring_adjacent_label`: the definition as applied](../docs/DECISION_LOG.md#ring_adjacent_label-the-definition-as-applied)]
- **First impressions from the contact sheets can mislead.** The sheets suggested that most
  false negatives with degradation were close-ups (a scale problem). The categorized review
  put only one there; most were poor photo quality. [Log:
  [Error review recorded](../docs/DECISION_LOG.md#error-review-recorded)]

## 6. The error review

The 92 photos that either full fine-tuning vote gets wrong were sorted into error categories
by hand (RESULTS_TABLE.md §9, [ERROR_REVIEW.md](ERROR_REVIEW.md)). [§10, "Optional error
categories"; Log: [Error-review template created](../docs/DECISION_LOG.md#error-review-template-created),
[Error review recorded](../docs/DECISION_LOG.md#error-review-recorded)]

- **Only errors were categorized.** Correctly classified photos have no category, so a
  category count is not a rate: the review cannot say how many correct photos share a
  feature (for example, labels next to a non-benzene ring) that the errors show.
- **The categories are judgments, not measurements.** One person assigned them while
  looking at the errors, with each photo's outcome known. Two categories
  (`close_up_scale`, `ring_adjacent_label`) were added after the Grad-CAM review, before any
  photo was categorized; the definition of `ring_adjacent_label` as applied was written
  down only afterwards. See section 5 above for what the categories can and cannot show
  about the ring-adjacent shortcut.
- **One category per photo.** Both votes share one review file, so a photo wrong under both
  gets a single category, even if the two models failed for different reasons.
- **Small counts, no statistics.** The categories are reported as counts only; the false
  negatives (5 and 7) are too few to compare categories between the votes.
- **The regime was chosen after its photo results were seen** (see section 2 above).

## 7. Robustness

All four: [Log: [Stage F2](../docs/DECISION_LOG.md#stage-f2-robustness-pre-declared-and-run)].

- **Single corruptions.** Each corruption is applied alone, while photos combine several
  effects at once.
- **Some severities destroy the label.** Line thickening at 3–5 px fills the rings into
  solid blobs, so those levels test illegible drawings, not robustness. [also §9,
  "Robustness"]
- **No distribution-shift tests.** An unseen depiction style, a held-out scaffold family,
  and a second renderer were not tested.
- **Robustness vs photo accuracy rests on six models**, so that correlation is
  exploratory.

## 8. Reproducibility

- Pixel output of the renders can differ slightly between operating systems (font
  anti-aliasing), so determinism holds on one machine and RDKit build. Some CUDA kernels are
  not bitwise deterministic; a seed reproduces a run exactly on CPU. [§8, §15]
- Every reported result was produced on CUDA or CPU. The device helper also selects Apple
  MPS, but no reported run used it, so results on MPS are untested. [§13]
- The textbook photographs are copyrighted and not distributed; reproducing the photo
  results needs a comparable photo set (docs/INSTALLATION_AND_EXECUTION.md, §3.4).

## What to try next (one line each)

- Leave-one-family-out ablation of the degradation.
- A second photo set from other books, eras, and cameras, including circle depictions.
- Photo-domain adaptation as a declared experiment with its own photo split: few-shot
  fine-tuning or threshold calibration.
- Other backbones, and degradation with the frozen and partial regimes.
- Per-size hyperparameter tuning and several subset draws for the learning curves.
- A held-out scaffold family and a second renderer.
- A second attribution method, and ring boxes on the photos for quantitative photo scores.
- A direct test of the ring-adjacent-label shortcut, and categories for the correct photos
  too, so error categories can be compared with base rates.
