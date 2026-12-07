# AliciaData Vision

**Transfer Learning, Robustness, and Interpretability in Data-Constrained Scientific Image
Classification of Molecular Diagrams**

[![CI](https://github.com/akey7/aliciadata-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/akey7/aliciadata-vision/actions/workflows/ci.yml)

> **Status:** in development. Data generation, training, and evaluation are implemented.
> The abstract gives the headline result; full results for every stage are in
> [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md), section 9.

## Abstract

Does a 2D molecular diagram contain a benzene ring? A chemist answers at a glance, and the
label can be computed exactly from a molecule's structure. Because the ground truth is
unambiguous, every failure traces to the model or the data rather than to label noise. That
makes the task a clean testbed for scientific image classification with small, expensive
datasets: how much labeled data is needed, what pretraining buys, and whether a model attends
to the right evidence.

The project studies **synthetic-to-real transfer**. Models are trained only on diagrams
rendered with RDKit, labeled by an explicit, versioned SMARTS substructure query, with the
position of every atom known. They are then evaluated, frozen, on about 400 photographs of
diagrams in old textbooks. A person sorted the photos into class folders before any model was
trained; those folders are the ground truth.

Three pillars organize the work. **Transfer learning:** ImageNet-pretrained backbones under
frozen, partial, and full fine-tuning, compared with random initialization across nested
training-set sizes. **Robustness:** accuracy under controlled test-time corruptions.
**Interpretability:** attribution maps scored against known ring locations, with sanity
checks.

**Headline result.** In the pre-declared learning-curve comparison (ResNet-18, five seeds, 50
to about 1,960 training molecules per class), ImageNet pretraining beat training from scratch
on the synthetic test split by 0.154 balanced accuracy, averaged over six training-set sizes
(95% CI 0.143–0.164). The advantage was 0.19–0.25 up to 500 molecules per class and only
0.008 with the full set. Results for every stage, including the photographs, are in
[docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md), section 9.

Rigor measures include deduplicated Bemis–Murcko scaffold splits; dummy, classical, and
small-CNN baselines; multi-seed runs with confidence intervals and paired tests; and a photo
set never used for model selection. The PyTorch code is managed with `uv`, driven by
validated YAML configs, runs on CPU, CUDA, or Apple MPS, and is checked in CI with Ruff,
mypy, and pytest.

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
workflow for the textbook photographs.

## Methods and results

Methods and results will be published in a blog article:
[**Methods and Results**](https://akey7.github.io/posts/aliciadata-vision).

## License

Code is released under the [MIT License](LICENSE). The textbook photographs are not part of
this repository and are not covered by this license (see the installation guide).
