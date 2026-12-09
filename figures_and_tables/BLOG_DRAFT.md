# Teaching a CNN to Spot Benzene Rings Using Only Synthetic Data

<!-- Draft of the "Methods and Results" post. Plan: docs/DECISION_LOG.md, "Blog post plan";
rules: CLAUDE.md, "Project scope". Every number traces to a section of
figures_and_tables/RESULTS_TABLE.md, noted in a comment beside it ("RT §N").
Images are referenced by file name, relative to figures_and_tables/; adjust the paths when
publishing. TODO(human): replace every "TODO-tag" (in the repository links and in
"Reproducing it") with the release tag once it exists. -->

## Introduction

This is a toy problem: can a convolutional neural network (CNN) learn to tell whether a
drawing of a molecule contains a benzene ring? By "benzene ring" I mean a six-membered
aromatic ring made only of carbon atoms, with no nitrogen, oxygen, or other heteroatom in
the ring. Chemists draw it in two ways: as a hexagon with alternating double bonds (the
Kekulé structure), or as a hexagon with a circle inside (Figure 0).

![Benzene drawn in Kekulé and aromatic-circle notation](fig00_benzene_notation.png)

*Figure 0. Benzene in the two notations used in this project, drawn by the same code that
made the training images.*

My goal was to classify 396 photographs of molecular diagrams that I took of printed pages
of an organic chemistry textbook (McMurry, *Organic Chemistry*, 6th edition, 2003) and its
study guide and solutions manual. <!-- RT §1 --> The models were trained only on larger,
synthetic datasets: no model saw a photo during training or tuning. The synthetic data are
exactly balanced between the two classes, and the photos nearly so (199 without a benzene
ring, 197 with one). <!-- RT §1 --> This is a follow-up to
[a project I published in March 2025](https://akey7.github.io/posts/organicdl/). There, I
trained a frozen, ImageNet-pretrained VGG16 with a small trained head on 300 photos and
reached 76% accuracy on 110 held-out photos. <!-- RT §10 --> This time I wanted to train on
synthetic data and to run a much more careful set of experiments. The best approach got
89% of the 396 photos right (a majority vote of five models; a single model averaged 88%
balanced accuracy). <!-- RT §4: 0.894; RT §3: 0.876 --> I generated the training images from molecules in
[ChEBI](https://www.ebi.ac.uk/chebi/) (Chemical Entities of Biological Interest), a free,
curated database of small molecules, and drew them with the cheminformatics toolkit
[RDKit](https://www.rdkit.org/). Every molecule was drawn twice, once in each notation, in
a clean, publication-quality style. During training, I could also degrade those images on
the fly to look like photos of printed pages, with a fresh random degradation each time an
image was used. I compared three kinds of models on the photos: a classical, non-CNN
baseline (gradient boosting on HOG edge features), a small CNN trained from scratch, and an
ImageNet-pretrained ResNet-18 fine-tuned on clean or on degraded images. The ResNet-18
fine-tuned on degraded images came out on top.

## Methods

My main score is balanced accuracy at a fixed 0.5 threshold: the average of the accuracy
on each class, so a model that calls everything "benzene" scores 0.5. I also report ROC-AUC,
which measures how well a model ranks photos regardless of the threshold, and I never tuned
the threshold on the photos. I trained each network with five random seeds and report the
mean, a five-model majority vote, and bootstrap 95% confidence intervals; I wrote down the
main comparisons before running them. To see where the networks look, I used Grad-CAM and
measured the share of its attention map inside the benzene ring, whose position is known
exactly in the synthetic images. To measure robustness, I scored the networks on synthetic
test images under 14 kinds of corruption (blur, noise, rotation, and so on) at increasing
severity.

Every experiment is defined by a YAML config that is validated when it loads, and each run
saves its resolved config, seed, git commit, and software environment, so any result can be
traced and rerun. The repository has a strict layout: input data, generated outputs, and
code live in separate folders, and generated files are never edited by hand. A dated
decision log serves as my lab notebook: every experiment, its results, and the decision it
led to, including the ones that went wrong. The stack is PyTorch with CUDA on an Nvidia GPU,
RDKit to draw the molecules, and Pillow for image handling, with dependencies managed by uv
and tests run in continuous integration.

| Item | Value |
|---|---|
| Dataset | `chebi_v2` (data version 2) |
| Molecules | 5,600 (2,800 per class) |
| Split | Bemis–Murcko scaffold split, single-ring scaffolds split per molecule; 70 / 15 / 15 |
| Train / val / test molecules | 3,920 / 840 / 840, each split 50% positive |
| Scaffold groups in more than one split | 0 (also 0 duplicate InChIKeys) |
| Renders per molecule | 2 (one Kekulé, one aromatic circle) |
| Test images | 1,680 |
| Photos | 396 (199 / 197); McMurry, *Organic Chemistry* 6th ed. (2003) and its study guide |

<!-- RT §1 -->

*The data. A scaffold split keeps molecules that share a ring system in the same split, so
the test molecules have ring systems the models never saw. Sources and further details are
in the repository's
[results table](https://github.com/akey7/aliciadata-vision/blob/TODO-tag/figures_and_tables/RESULTS_TABLE.md).*

## Results

![Synthetic training renders per class and notation](fig01_synthetic_examples.png)

*Figure 1. Synthetic training images, drawn at random: molecules with a benzene ring (top)
and without (bottom), in both notations. The renderer also varies fonts, line widths,
rotation, and margins.*

![Clean renders and three random draws of the photo-like degradation](fig02_degradation_examples.png)

*Figure 2. The photo-like degradation used during training: a clean image and three random
draws. Each draw applies a random subset of nine effects: grey paper and texture, uneven
lighting, shadows, perspective, blur, sensor noise, JPEG compression, show-through from the
back of the page, and stray text. Show-through can put a faint, mirrored benzene ring on an
image without one, as on a real page; the label stays that of the drawn molecule.*

![Balanced accuracy on the synthetic test set and the photos](fig03_photo_gap.png)

*Figure 3. Balanced accuracy on the synthetic test set and on the 396 photos. The classical
baselines barely beat chance (gradient boosting on HOG: 0.588 test, 0.557 photos). The small
CNN learns the synthetic task (0.938) but scores 0.499 on the photos. ImageNet pretraining
is what transfers: the fully fine-tuned ResNet-18 reaches 0.718 on the photos, while the
same network trained from scratch stays at 0.504. Without degradation its five seeds
disagree widely on the photos (SD 0.133); with degradation they agree (SD 0.011) and the
mean rises to 0.876, a gain of 0.158 (95% CI 0.137 to 0.180) in the comparison I declared in
advance. Baselines: one fitted model with a 95% CI. CNNs: mean of five seeds ± one SD.*
<!-- RT §2, §3, §5 (F1) -->

![Photo confusion matrices of the five-seed majority votes](fig04_photo_confusion.png)

*Figure 4. Photo confusion matrices of the five-seed majority votes. Most errors are false
positives: photos without a benzene ring called "benzene". Full fine-tuning makes 75 false
positives and 5 false negatives; with degradation, 35 and 7, and 89.4% of the photos are
right. The network trained from scratch calls nearly every photo "no ring" (181 false
negatives).* <!-- RT §4 -->

![Learning curves on the synthetic test set and the photos](fig05_learning_curves.png)

*Figure 5. Balanced accuracy against the number of training molecules per class (mean of
five seeds, 95% CI). Left, synthetic test set: averaged over the six sizes, pretraining
beats training from scratch by 0.154 (95% CI 0.143 to 0.164). The gap is largest with
little data (0.742 vs 0.535 at 50 molecules per class) and almost gone with the full set
(0.965 vs 0.957). Right, photos: without degradation, scores stay near chance below the full
set. With degradation, 250 molecules per class already reach 0.789, above full-data
training without degradation (0.718), and 500 reach 0.856.* <!-- RT §5 (F4), §6 -->

![Grad-CAM localization scores](fig06_gradcam_scores.png)

*Figure 6. Where the networks look (Grad-CAM). Left, 840 synthetic test images with a
benzene ring: the share of the attention map inside the ring is 0.133 without degradation
and 0.145 with it, about three times the ring's share of the image (4.6%). The gain,
0.011 (95% CI 0.010 to 0.012), is small but was the comparison I declared in advance. With
randomized
weights it falls to 0.034, so the maps depend on what the network learned. Right, photos:
the share of attention in the image's border band, which covers 51.5% of the image. For
correct "benzene" calls it is 0.384 without degradation and 0.277 with it, so the
degraded-trained model looks more at the middle of the photo and less at the edges.*
<!-- RT §5 (F3), §7 -->

![Grad-CAM overlays on synthetic test images, model trained with degradation](fig07_gradcam_examples_resnet18_full_mixed_degrade.png)

*Figure 7. Grad-CAM maps of the model trained with degradation, on randomly chosen
synthetic test images with a benzene ring (ring outlined). The maps are coarse, a 7 × 7
grid, so they show which region drove the decision, not which bond.*

![Balanced accuracy against corruption severity](fig08_robustness_curves.png)

*Figure 8. Robustness on the synthetic test set. Each panel is one corruption at increasing
severity; dashed lines are the clean scores (0.965 and 0.971). Corruptions marked * resemble
an effect in the training degradation. On the corruptions that do not, training with
degradation still helps: 0.911 vs 0.878 on average, a gain of 0.033 (95% CI 0.030 to 0.036)
in the comparison I declared in advance, much of it from salt-and-pepper noise (0.825 vs
0.663). Heavy line thickening fills the rings into solid blobs, so both models fail there.*
<!-- RT §5 (F2), §8 -->

## Analysis

![Photo errors by error category](fig10_error_categories.png)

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

<!-- RT §9 -->

I went through all 92 photos that either fully fine-tuned model got wrong and gave each one
error category. `ring_adjacent_label` is any error where lines and/or letters sit close to
a ring, benzene or not; my review suggested that this clutter confuses the CNNs. The other
categories are an unusual drawing style, a
close-up where the ring is larger than any ring in training, a poor-quality photo, and
other. Training with
degradation cut the errors in most categories: `ring_adjacent_label` false positives fell
from 42 to 25, `unusual_depiction` from 17 to 3, and `other` from 16 to 7. It also fixed
50 errors and introduced 12 new ones, and `poor_photo_quality` false negatives went from 2
to 5, although counts of false negatives this small (5 and 7) can't be compared. Most false
positives had text or lines near a ring (42 of 75, and 25 of 35), but I only categorized
the errors, so I can't say whether that feature is more common among errors than among
correct photos; the shortcut is a hypothesis, not a tested result.

## Discussion

Training on degraded synthetic data took me from 76% on these textbook photos in my 2025
project to 89% now. <!-- RT §10, §4 --> The two setups differ, so this is not a head-to-head
comparison. The earlier model trained on 300 photos and was tested once on 110 others; the
current models never saw a photo, were tested on all 396 photos (a subset of the earlier
410), and the 89% is a majority vote of five models (a single model averaged 88% balanced
accuracy). <!-- RT §10, §4, §3 --> The bigger lesson is what helped: ImageNet pretraining
was needed to transfer to the photos at all, and degradation during training made that
transfer large and stable across seeds.

Some caveats. I chose full fine-tuning as the main model after I had seen its photo results,
and I picked the degradation effects after a diagnostic had shown that the photos are much
greyer than the renders. All photos come from one textbook and its study guide, and every
benzene ring in them is drawn in Kekulé style, so I don't know how well this carries over to
other books or to circle notation. With about 400 photos, a 95% confidence interval on
accuracy is roughly ±3–5 percentage points, so small differences between models on the
photos are not meaningful. The full list of limitations, and ideas for what to try next, is
in the repository's
[limitations summary](https://github.com/akey7/aliciadata-vision/blob/TODO-tag/figures_and_tables/LIMITATIONS.md).

## Reproducing it

The code, configs, decision log, and figures for this post are in the
[aliciadata-vision repository](https://github.com/akey7/aliciadata-vision), at the tagged
release [`TODO-tag`](https://github.com/akey7/aliciadata-vision/releases/tag/TODO-tag).
<!-- TODO(human): replace TODO-tag with the release tag. --> The textbook photos are
copyrighted and not included; the installation guide explains how to assemble a comparable
set.
