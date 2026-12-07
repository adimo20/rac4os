# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.18] - 2026-12-07

### Fixed
- Installing rac4os with dspy 3.5 left out `litellm`, so every model call failed
  with "litellm is required to use dspy.LM". rac4os now requires `dspy[litellm]`.

## [0.2.17] - 2026-12-07

### Added

- Three new embedding backends for `VectorStore`: `"huggingface"` (HF Inference API),
  `"mistral"` and `"gemini"`, each installed with the extra of the same name:
  `pip install "rac4os[huggingface]"`, `"rac4os[mistral]"` or `"rac4os[gemini]"`.
  `rac4os[huggingface]` installs only `chromadb`, because that backend needs no
  client library of its own.
- Documentation on which backends keep your data on your machine, and on the
  differing keyword arguments each backend takes (for example `model` instead of
  `model_name` for `"mistral"`).
- PyPI, Python version and licence badges in the README.
- A link to this changelog on the PyPI project page.

### Changed

- All embedding extras now require `chromadb>=1.5.5` (previously `>=1.0`).
  Installing or upgrading rac4os with an extra will upgrade an older chromadb.
- `dspy` 3.5 is now supported (the cap was raised from `<3.5` to `<3.6`).

### Fixed

- The README's first example now uses the bundled `COICOP_2018` instead of a
  taxonomy that doesn't ship with the package.
- The README benchmark section gave the wrong share for the subsample (now 20%).
- Typos in docstrings shown in the API reference.
- The source distribution now includes the test fixtures, so the test suite
  runs from the sdist.

## [0.2.16] - 2026-12-04

First release on PyPI.

[0.2.18]: https://github.com/adimo20/rac4os/compare/v0.2.17...v0.2.18
[0.2.17]: https://github.com/adimo20/rac4os/compare/v0.2.16...v0.2.17
[0.2.16]: https://github.com/adimo20/rac4os/releases/tag/v0.2.16
