# Results table (frozen 2026-12-07; error review, section 9, added 2026-12-08; vote accuracy and the earlier study, section 10, added 2026-12-09)

Every number the "Methods and Results" blog post is expected to quote, with the file it
comes from. All numbers come from runs the human performed; none are estimated. Paths are
relative to `output/` unless they start with `data/`, `configs/`, or `reviews/` (the
repository root); section 10's source is a web page. Each stage's full
results, method notes, and caveats are in [docs/DECISION_LOG.md](../docs/DECISION_LOG.md)
(the v2 re-scores in "Photo set v2: every model re-scored"), the methods in
[docs/SYSTEM_ARCHITECTURE.md](../docs/SYSTEM_ARCHITECTURE.md), and the caveats for the post
in [LIMITATIONS.md](LIMITATIONS.md).

**Conventions.**
- BA = balanced accuracy at the fixed 0.5 threshold. AUC = ROC-AUC (from logits for the
  networks).
- "Seed mean ± SD" is over seeds 0–4.
- "Vote" is the majority vote of the 5 seeds (SYSTEM_ARCHITECTURE.md, section 10).
- 95% CIs are bootstrap intervals: over molecules on the synthetic test split, over single
  photos on the photo set.
- **Photo set v2** throughout (199 non-benzene, 197 benzene). Every `photo_index.csv` used
  below lists `0_non_benzene_ring/non_benzene_ring.9896.jpg`, the v2 location of the moved
  photo. The v1 outputs are archived in `archive/photos_v1/` and are not quoted.

---

## 1. Data

| Item | Value | Source |
|---|---|---|
| Dataset | `chebi_v2` (data version 2) | `configs/data/default.yaml` |
| Molecules | 5,600 (2,800 per class) | `data/processed/chebi_v2/split_summary.json` |
| Split | Bemis–Murcko scaffold split, single-ring scaffolds split per molecule; 70 / 15 / 15 | same |
| Train / val / test molecules | 3,920 / 840 / 840, each split 50% positive | same |
| Scaffold groups in more than one split | 0 (also 0 duplicate InChIKeys) | same, `leakage_checks` |
| Renders per molecule | 2 (one Kekulé, one aromatic circle) | `configs/data/default.yaml` |
| Test images | 1,680 | `evaluation/*/summary.json` |
| Photos | 396 (199 / 197); McMurry, *Organic Chemistry* 6th ed. (2003) and its study guide | `configs/photos/textbook.yaml`, `evaluation/*/photo_index.csv` |

## 2. Baselines (single fitted models)

| Model | Test BA (95% CI) | Photo BA (95% CI) | Source |
|---|---|---|---|
| Majority class | 0.500 | 0.500 | `evaluation/baselines_chebi_v2/metrics.csv` |
| Logistic regression, pixels | 0.539 (0.515–0.564) | 0.515 (0.505–0.528) | same |
| Logistic regression, HOG | 0.570 (0.546–0.594) | 0.507 (0.495–0.521) | same |
| Gradient boosting, HOG | 0.588 (0.564–0.613) | 0.557 (0.514–0.602) | same |

## 3. CNNs on the full training set (5 seeds)

| Experiment | Test BA, seed mean ± SD | Photo BA, seed mean ± SD | Photo AUC, seed mean | Photo ECE, seed mean | Source |
|---|---|---|---|---|---|
| Small CNN from scratch | 0.938 ± 0.005 | 0.499 ± 0.001 | 0.498 | 0.503 | `evaluation/small_cnn_mixed/seed_summary.csv` |
| ResNet-18, frozen backbone | 0.710 ± 0.001 | 0.554 ± 0.014 | 0.714 | 0.267 | `evaluation/resnet18_frozen_mixed/seed_summary.csv` |
| ResNet-18, partial fine-tuning | 0.877 ± 0.002 | 0.688 ± 0.030 | 0.832 | 0.243 | `evaluation/resnet18_partial_mixed/seed_summary.csv` |
| ResNet-18, full fine-tuning | 0.965 ± 0.004 | 0.718 ± 0.133 | 0.855 | 0.186 | `evaluation/resnet18_full_mixed/seed_summary.csv` |
| ResNet-18, from scratch | 0.957 ± 0.003 | 0.504 ± 0.008 | 0.592 | 0.490 | `evaluation/resnet18_scratch_mixed/seed_summary.csv` |
| ResNet-18, full fine-tuning + photo-like degradation | 0.971 ± 0.002 | 0.876 ± 0.011 | 0.967 | 0.067 | `evaluation/resnet18_full_mixed_degrade/seed_summary.csv` |

## 4. Majority vote over 5 seeds (ResNet-18)

| Regime | Test BA (95% CI) | Photo BA (95% CI) | Photo accuracy | Photo AUC | Photo TN / FP / FN / TP | Source |
|---|---|---|---|---|---|---|
| Frozen | 0.713 (0.690–0.736) | 0.558 (0.534–0.584) | 0.556 | 0.715 | 26 / 173 / 3 / 194 | `evaluation/resnet18_frozen_mixed/vote/metrics.csv` |
| Partial | 0.885 (0.868–0.901) | 0.701 (0.665–0.738) | 0.699 | 0.859 | 85 / 114 / 5 / 192 | `evaluation/resnet18_partial_mixed/vote/metrics.csv` |
| Full | 0.971 (0.962–0.980) | 0.799 (0.765–0.835) | 0.798 | 0.916 | 124 / 75 / 5 / 192 | `evaluation/resnet18_full_mixed/vote/metrics.csv` |
| Scratch | 0.970 (0.961–0.979) | 0.518 (0.495–0.542) | 0.520 | 0.607 | 190 / 9 / 181 / 16 | `evaluation/resnet18_scratch_mixed/vote/metrics.csv` |
| Full + degradation | 0.978 (0.970–0.986) | 0.894 (0.864–0.923) | 0.894 | 0.978 | 164 / 35 / 7 / 190 | `evaluation/resnet18_full_mixed_degrade/vote/metrics.csv` |

Photo accuracy is plain accuracy (correct / 396) at the 0.5 threshold, the `accuracy`
column of the same files, quoted for comparison with section 10.

Contact sheets of each vote's photo outcomes: `evaluation/<experiment>/vote/contact_sheets/`.

## 5. Pre-declared primary comparisons

One for each stage that declared one, in its config before the run. Stages D2 (ResNet-18
regimes) and E (majority vote) declared none and are exploratory.

| Stage | Comparison | Result (95% CI) | p | Source |
|---|---|---|---|---|
| D1 | Small CNN minus gradient boosting on HOG, photo BA | −0.058 (−0.103 to −0.015); 0.499 vs 0.557 | 0.009 | `evaluation/small_cnn_mixed/primary.json` |
| F1 | Degradation on minus off (ResNet-18 full), photo BA, seed mean | +0.158 (0.137 to 0.180); 0.876 vs 0.718 | < 0.001 | `evaluation/resnet18_full_mixed_degrade/primary.json` |
| F3 | Degradation on minus off, Grad-CAM ring mass on 840 test positives | +0.011 (0.010 to 0.012); 0.145 vs 0.133 | < 0.001 | `attribution/gradcam_full_degradation/primary.json` |
| F2 | Degradation on minus off, robustness to corruptions not used in training (test BA) | +0.033 (0.030 to 0.036); 0.911 vs 0.878 | < 0.001 | `robustness/corruptions_v1/primary.json` |
| F4 | Pretrained full fine-tuning minus scratch, test BA averaged over 6 training-set sizes | +0.154 (0.143 to 0.164); 0.858 vs 0.704 | < 0.001 | `learning_curves/resnet18_v1/primary.json` |

p < 0.001: no bootstrap replicate on the other side of zero (2,000 replicates).

## 6. Learning curves (stage F4, seed mean BA)

| Molecules per class | 50 | 100 | 250 | 500 | 1,000 | 1,960 |
|---|---|---|---|---|---|---|
| Test: pretrained full | 0.742 | 0.782 | 0.824 | 0.900 | 0.933 | 0.965 |
| Test: scratch | 0.535 | 0.537 | 0.593 | 0.709 | 0.890 | 0.957 |
| Test: pretrained + degradation | 0.738 | 0.803 | 0.885 | 0.924 | 0.956 | 0.971 |
| Photos: pretrained full | 0.495 | 0.574 | 0.501 | 0.539 | 0.580 | 0.718 |
| Photos: scratch | 0.500 | 0.500 | 0.501 | 0.500 | 0.515 | 0.504 |
| Photos: pretrained + degradation | 0.562 | 0.649 | 0.789 | 0.856 | 0.834 | 0.876 |
| Photo AUC: pretrained + degradation | 0.585 | 0.722 | 0.893 | 0.959 | 0.968 | 0.967 |

Sources: `learning_curves/resnet18_v1/points.csv` (CIs, SDs, per-seed values), `gap.csv`,
`differences.csv`, `training.csv`, and the figure `learning_curves.png`. The 1,960 column
is the full-data experiment of section 3.

## 7. Grad-CAM (stage F3, ResNet-18 layer 4, seed mean)

Synthetic test positives (840 images); the ring covers 4.6% of the image on average.

| Score | Full fine-tuning | Full + degradation | Source |
|---|---|---|---|
| Ring mass (share of attribution inside the ring) | 0.133 | 0.145 | `attribution/gradcam_full_degradation/summary.csv` |
| Enrichment (ring mass / ring area) | 3.12 | 3.43 | same |
| Pointing game (peak inside the ring) | 0.626 | 0.667 | same |
| Edge mass (share in the border band) | 0.295 | 0.271 | same |

Photos, edge mass by vote outcome (the border band covers 51.5% of the image):

| Outcome | Full fine-tuning (n) | Full + degradation (n) | Source |
|---|---|---|---|
| TP | 0.384 (192) | 0.277 (190) | `attribution/gradcam_full_degradation/summary_photos.csv` |
| FP | 0.473 (75) | 0.395 (35) | same |
| FN | 0.547 (5) | 0.308 (7) | same |
| TN | 0.607 (124) | 0.586 (164; 11 empty maps left out) | same |

Sanity check (all weights re-initialized, seed 0, 200 images): Spearman correlation between
trained and random maps 0.014 (full) and 0.013 (degradation); ring mass falls from 0.127 /
0.147 to 0.034. Source: `attribution/gradcam_full_degradation/sanity.csv`.

## 8. Robustness to test-time corruptions (stage F2, test BA, seed mean)

| Scope | Full fine-tuning | Full + degradation | Source |
|---|---|---|---|
| Clean | 0.965 | 0.971 | `robustness/corruptions_v1/robustness_summary.csv` |
| Corruptions not used in training (aggregate) | 0.878 | 0.911 | `robustness/corruptions_v1/primary.json` |
| Salt-and-pepper noise (mean over severities) | 0.663 | 0.825 | `robustness/corruptions_v1/robustness_summary.csv` |

Per-severity curves for all six regimes: `robustness/corruptions_v1/curves.csv`.

## 9. Error review (photo errors of the two full fine-tuning votes)

Categories are the human's, recorded in `reviews/photo_errors.csv`; outcomes come from the
votes in section 4. Every error has a category.

| Error category | Full: FP | Full: FN | Full + degradation: FP | Full + degradation: FN |
|---|---|---|---|---|
| `ring_adjacent_label` | 42 | 1 | 25 | 0 |
| `unusual_depiction` | 17 | 1 | 3 | 1 |
| `other` | 16 | 0 | 7 | 0 |
| `poor_photo_quality` | 0 | 2 | 0 | 5 |
| `close_up_scale` | 0 | 1 | 0 | 1 |
| **Total** | **75** | **5** | **35** | **7** |

Photos wrong under either vote: 92. Wrong under both: 30; wrong only without degradation
(fixed): 50; wrong only with degradation (new): 12.

| Error category | Wrong in both | Fixed | New | Total |
|---|---|---|---|---|
| `ring_adjacent_label` | 19 | 24 | 6 | 49 |
| `unusual_depiction` | 3 | 15 | 1 | 19 |
| `other` | 5 | 11 | 2 | 18 |
| `poor_photo_quality` | 2 | 0 | 3 | 5 |
| `close_up_scale` | 1 | 0 | 0 | 1 |

Sources: `reviews/photo_errors.csv`, `evaluation/resnet18_full_mixed/vote/votes_photos.csv`,
`evaluation/resnet18_full_mixed_degrade/vote/votes_photos.csv`; tabulated in
[ERROR_REVIEW.md](ERROR_REVIEW.md) and fig10.

## 10. Earlier study (2025), for comparison only

The human's earlier project on photos of the same two books, published as "PyTorch: Deep
Learning Organic Chemistry" (March 12, 2025). It is not a run of this repository, and its
setup differs (see the notes below the table).

| Item | Value | Source |
|---|---|---|
| Photos | 410: 300 for training, 110 for testing | https://akey7.github.io/posts/organicdl/ |
| Model | ImageNet-pretrained VGG16, frozen, with trained linear layers on top; one run (seed 42) | same |
| Test accuracy (110 photos) | 0.7636 | same |

- **Different setups.** The earlier model was trained on photos and tested on 110 held-out
  photos. Here, no model saw a photo during training, and every model is tested on all
  396 photos. The current set is a subset of the earlier 410 photos, as sorted into the
  current class folders (section 1).
- **Different metric.** The earlier figure is plain accuracy from one run; section 4's
  "Photo accuracy" is the comparable number here.
