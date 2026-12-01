"""
Draws a sample of n cases from the coicop benchmark dataset and saves it to the folder examples/coicop/data.
The coicop benchmark data that should be used here comes from the `Deutsche Bundesbank` and their classification at
scale project.

```bibtex
@misc{palumbo2026coicop,
  author       = {Palumbo, L. and Bacco, L. and Laureti, T. and Vollero, L. and Nunes, I.},
  title        = {{COICOP} 2018 classification - manual and synthetic},
  year         = {2026},
  publisher    = {Zenodo},
  howpublished = {Dataset},
  doi          = {10.5281/zenodo.18459651},
  url          = {https://doi.org/10.5281/zenodo.18459651}
}
```
Due to cost constraints only a subsample of 1000 cases will be drawn. The sampling uses a reproducable random state for reproduction pourposes.
"""

import json
import sys
from pathlib import Path

import pandas as pd

df = pd.read_csv(sys.argv[1], dtype=str)
sample = df.sample(int(sys.argv[2]), random_state=42).to_dict(orient="records")

with open(
    Path(__file__).resolve().parent.parent.parent
    / "examples"
    / "coicop"
    / "data"
    / "eval_dataset.json",
    "w",
    encoding="utf-8",
) as f:
    f.write(json.dumps(sample, indent=4, ensure_ascii=False))
