# AliciaData Vision

**Transfer Learning, Robustness, and Interpretability in Data-Constrained Scientific Image
Classification of Molecular Diagrams**

[![CI](https://github.com/akey7/aliciadata-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/akey7/aliciadata-vision/actions/workflows/ci.yml)

> **Status:** early development. The environment, tooling, and CI are in place; the data,
> model, training, and evaluation code is not written yet. No results are reported here.

## Abstract

Does a 2D molecular diagram contain a benzene ring? A chemist answers at a glance, and the
label can be computed exactly from a molecule's structure. That makes the task a useful
testbed for scientific image classification under data constraints: because ground truth is
unambiguous, any failure can be traced to the model and the data rather than to label noise,
and the questions it raises (how much labeled data is needed, what pretraining buys, whether
a model attends to the right evidence) apply to many scientific imaging problems with small,
expensive datasets.

The project studies **synthetic-to-real transfer**. Models are trained only on diagrams
rendered with RDKit, where labels come from an explicit, versioned SMARTS substructure query
and the exact position of every atom is known. They are then evaluated, frozen, on roughly
400 photographs of diagrams in old textbooks: printed, aged, and photographed under
uncontrolled conditions. A person sorted every photo into its class folder before any model was
trained; those folders are the ground truth, and every misclassified photo is laid out for
inspection.

Three pillars organize the work. **Transfer learning:** ImageNet-pretrained backbones under
frozen, partial, and full fine-tuning, compared with random initialization across learning
curves of nested training-set sizes. **Robustness:** degradation curves under controlled
geometric, photometric, and depiction-style shifts, related to the real shift in the
photographs. **Interpretability:** attribution maps scored quantitatively against known ring
locations on synthetic images, with sanity checks, and used qualitatively to inspect the photo
errors.

Rigor measures include molecule-level and Bemis–Murcko scaffold splits with deduplication,
dummy, classical, and small-CNN baselines, multi-seed runs with confidence intervals and
paired tests, and a photo set that is never used for model selection.

On the engineering side, the code uses PyTorch and torchvision, is managed with `uv`, runs
every experiment from a validated YAML config, runs on CPU, CUDA, and Apple MPS, and is
checked in CI with Ruff, mypy, and pytest.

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
