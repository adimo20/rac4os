# rac4os — Retrieval Augmented Classification for Official Statistics

[![PyPI](https://img.shields.io/pypi/v/rac4os)](https://pypi.org/project/rac4os/)
[![Python versions](https://img.shields.io/pypi/pyversions/rac4os)](https://pypi.org/project/rac4os/)
[![License: EUPL-1.2](https://img.shields.io/pypi/l/rac4os)](https://github.com/adimo20/rac4os/blob/master/LICENSE)

**📖 Documentation: <https://rac4os.com/>**

`rac4os` is an experimental package for applying Retrieval-Augmented Generation (RAG)
to classification tasks based on hierarchical statistical taxonomies. It is aimed at
practitioners in official statistics, the social sciences and economics who want to
classify free-text data against statistical taxonomies with RAG-based and agentic
approaches. The package provides modular, adaptable components for modelling each stage
of a RAG classification pipeline — you can use every component as it is, or adapt and
extend it for new use cases.

Three approaches to classification are available:

- **agentic hierarchy traversal** — walks your taxonomy top-down through four navigation
  tools; no retriever and no embeddings required.
- **linear RAG** — one retrieval call and one chain-of-thought generation per item. Comes
  in two variants: a naïve RAG implementation and a more advanced
  Rephrase-Retrieve-Respond RAG, which rewrites the query in the vocabulary of your
  labels before retrieving.
- **agentic RAG** — exposes the retriever to the model as a tool, so it can reformulate
  its query and search again when the candidates do not fit.

All three are built on two shared components you can adapt: a **classification system**
(the uniform interface to your taxonomy) and a **retriever** (semantic search over your
categories). Both are built around _your_ classification — you describe it once, and
every approach works on it. Worked entries for three official classifications (COICOP
2018, SEA 2021, ICATUS 2016) ship with the package as examples.

## Install

```bash
pip install "rac4os[local]"
```

Python ≥ 3.12. The core install covers parsing and navigating taxonomies only; the
retrieval-based approaches need one embedding backend — `[local]`
(sentence-transformers, in-process), `[ollama]` (a server you host), or `[openai]`,
`[huggingface]`, `[mistral]`, `[gemini]` (hosted APIs).

To install the current state of `master` instead of the latest release:

```bash
pip install "rac4os[local] @ git+https://github.com/adimo20/rac4os.git"
```

## A first look

```python
from rac4os.classification_system import get_classification_system

cs = get_classification_system("COICOP_2018")       # bundled with the package
cs.get_children("01.1")
# [Code(code='01.1.1', description='Cereals and cereal products (ND)', level=3, ...), ...]
cs.get_code_trace("01.1.1")
# [('01', 'Food and non-alcoholic beverages'), ('01.1', 'Food'), ('01.1.1', 'Cereals and cereal products (ND)')]
```

## Benchmark results

Measured on COICOP 2018 against a 1,000-example subsample (20%) of the public
[Palumbo et al. (2026) dataset](https://doi.org/10.5281/zenodo.18459651); for the work
behind it, see
[Palumbo & Nunes at UNECE (2025)](https://unece.org/sites/default/files/2025-05/GenAI2025_S3_Italy_Palumbo_P.pdf).
Candidates were retrieved with `qwen3-embedding:0.6b`; the models named in the figures
are the generators that chose among them. Predictions were made on COICOP level 4.

![F1 score by COICOP level](https://raw.githubusercontent.com/adimo20/rac4os/master/img/1_f1_by_level.png)


Accuracy is governed by how fine the target level is. Every model stays above 0.96 at
the two-digit division, where they are within 0.016 of each other, and the spread only
opens up further down: at the four-digit subclass it reaches 0.145, between 0.852 for
DeepSeek V4.1 Flash and 0.707 for Solar Mini 4.5. 

![Subclass-level F1: RAG agent vs. Rephrase-Retrieve-Respond pipeline](https://raw.githubusercontent.com/adimo20/rac4os/master/img/2_f1_agent_vs_pipeline_subclass.png)

At the most detailed level the agentic approach beats the linear
Rephrase-Retrieve-Respond pipeline for every model tested, by between 0.036 and 0.069
F1. Letting the model judge its candidates and search again recovers cases that a single
retrieval on the raw item misses — which is the bottleneck the linear pipeline cannot
work around, at the cost of more model calls per item.

One classification, one dataset, one subsample: read these as how the approaches compare
to each other here, not as a leaderboard. Also note the distribution of the coicop dataset; 
The dataset only consists out of products in the division `01` and `02`.

The experiments behind both figures are in [`examples/coicop`](https://github.com/adimo20/rac4os/tree/master/examples/coicop):
`sample.py` draws the subsample from the published dataset, `main.py` runs the RAG agent
and the Rephrase-Retrieve-Respond pipeline over it, and the per-model predictions and
scores are kept under `data/eval_results/`.

## Where to go next

|                                                                              |                                             |
| ---------------------------------------------------------------------------- | ------------------------------------------- |
| [Quickstart](https://rac4os.com/getting-started/quickstart/)   | each approach run once, end to end          |
| [Your Own Taxonomy](https://rac4os.com/taxonomy/overview/)     | describe your classification in three steps |
| [Linear RAG](https://rac4os.com/linear-rag/usage/)             | retrieve once, reason once                  |
| [Agentic RAG](https://rac4os.com/agentic-rag/usage/)           | the retriever as a tool                     |
| [Hierarchy Traversal](https://rac4os.com/traversal/usage/)     | classify by descending the hierarchy        |
| [Package Reference](https://rac4os.com/reference/classifiers/) | generated from the source                   |

## Disclaimer

`rac4os` is an independent research package. It is not affiliated with or endorsed by
any statistical office or other organisation whose classifications it works with.

## License

Copyright (c) 2026 Adrian Montag
Licensed under the EUPL v. 1.2

## Citation

```bibtex
@software{montag_rac4os,
  author  = {Montag, Adrian},
  title   = {{rac4os}: Retrieval Augmented Classification for Official Statistics},
  version = {0.2.18},
  year    = {2026},
  url     = {https://github.com/adimo20/rac4os},
  license = {EUPL-1.2}
}
```
