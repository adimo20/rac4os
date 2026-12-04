# COICOP benchmark data

The data in this folder is **not** covered by the EUPL-1.2 licence of rac4os.

## Source

`eval_dataset.json` is a sample of:

Palumbo, L., Bacco, L., Laureti, T., Vollero, L., & Nunes, I. (2026).
*COICOP 2018 classification – manual and synthetic* [Dataset]. Zenodo.
https://doi.org/10.5281/zenodo.18459651

The original dataset is licensed under the
[Creative Commons Attribution-ShareAlike 4.0 International licence (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/).
The citation is also in `dataset.bib`.

## Changes made

- Drew a random sample of 1,000 rows (`random_state=42`) from `manual_labels_coicop2018.csv`
  with `examples/coicop/sample.py`.
- Converted it from CSV to JSON, keeping the columns `name`, `category` and `code`.
- The files in `eval_results/` contain these items together with model predictions
  produced by rac4os.

## Licence

This folder (`eval_dataset.json` and `eval_results/`) is shared under the same licence
as the original data, **CC BY-SA 4.0**. If you reuse or adapt it, credit the original
authors as above and share your version under CC BY-SA 4.0 as well.

The original authors do not endorse rac4os or these results.