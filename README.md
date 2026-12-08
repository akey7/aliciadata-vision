# AliciaData Vision

**Transfer Learning, Robustness, and Interpretability in Data-Constrained Scientific Image
Classification of Molecular Diagrams**

[![CI](https://github.com/akey7/aliciadata-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/akey7/aliciadata-vision/actions/workflows/ci.yml)

> **Status:** the experiments are complete. The abstract gives the headline result. The
> numbers quoted in the blog post are in
> [figures_and_tables/RESULTS_TABLE.md](figures_and_tables/RESULTS_TABLE.md), with their
> source files; full results and caveats for every stage are in
> [docs/DECISION_LOG.md](docs/DECISION_LOG.md).

## Abstract

Does a 2D molecular diagram contain a benzene ring? A chemist answers at a glance, and for a
known molecule the label can be computed exactly from its structure. With exact training
labels, failures point to the model or the data rather than to label noise. That makes the
task a clean testbed for scientific image classification with small, expensive datasets: how
much labeled data is needed, what pretraining buys, and whether a model attends to the right
evidence.

The project studies **synthetic-to-real transfer**. Models are trained only on diagrams
rendered with RDKit from ChEBI molecules, labeled by an explicit, versioned SMARTS
substructure query, with the position of every atom known. They are then evaluated, frozen,
on 396 photographs of diagrams from one organic chemistry textbook (2003) and its study
guide. The photos were sorted into class folders by hand before any model was trained; those
folders are the ground truth. The photos were never used for training, early stopping, or
tuning.

Three pillars organize the work. **Transfer learning:** an ImageNet-pretrained ResNet-18,
frozen, partially or fully fine-tuned, compared with random initialization across nested
training-set sizes, with and without photo-like degradation during training.
**Robustness:** balanced accuracy under controlled test-time corruptions.
**Interpretability:** Grad-CAM maps scored against known ring locations on synthetic
images, with a sanity check, plus a hand-categorized review of the photo errors.

**Headline result.** In the pre-declared learning-curve comparison (ResNet-18, five seeds, 50
to about 1,960 training molecules per class), ImageNet pretraining beat training from scratch
on the synthetic test split by 0.154 balanced accuracy, averaged over six training-set sizes
(95% CI 0.143–0.164). The advantage was 0.19–0.25 up to 500 molecules per class and only
0.008 with the full set. Results for every stage, including the photographs, are in
[docs/DECISION_LOG.md](docs/DECISION_LOG.md).

Rigor measures include Bemis–Murcko scaffold splits after deduplication; dummy, classical,
and small-CNN baselines; five seeds per network condition with bootstrap confidence intervals and
paired tests; and one pre-declared primary comparison for each of the five main stages. Caveats are collected in
[figures_and_tables/LIMITATIONS.md](figures_and_tables/LIMITATIONS.md). The code uses
PyTorch 2.14, is managed with `uv`, is driven by validated YAML configs, selects CUDA, Apple
MPS, or CPU automatically, and is checked in CI with Ruff, mypy, and pytest.

## Quick start

See [docs/INSTALLATION_AND_EXECUTION.md](docs/INSTALLATION_AND_EXECUTION.md) for obtaining
data, installing with `uv`, generating the synthetic dataset, running experiments, and running
tests. In short:

```bash
uv sync
uv run pytest -m "not slow"
```

## How it works

See [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md) for the pipeline from data
generation to evaluation, the label definition, the splitting strategy, and the error-review
workflow for the textbook photographs, and
[docs/DECISION_LOG.md](docs/DECISION_LOG.md) for each experiment, its results, and the
decision it led to, in date order.

## Methods and results

Methods and results will be published in a blog article:
[**Methods and Results**](https://akey7.github.io/posts/aliciadata-vision).

## License

Code is released under the [MIT License](LICENSE). The textbook photographs are not part of
this repository and are not covered by this license (see the installation guide).
