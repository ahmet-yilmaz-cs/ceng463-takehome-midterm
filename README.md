# CENG 463 – Machine Learning Take-Home Midterm

Fall 2026–27 take-home midterm project.

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                 # makes the shared `ceng463` package importable
python scripts/download_data.py  # downloads raw data into data/raw/ and verifies checksums
```

## Data

| Dataset | Task | Source |
|---|---|---|
| Adult (Census Income) | Binary classification (Q1, Q2, Q4, Q5) | UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/2/adult |
| Ames Housing | Regression (Q3) | De Cock (2011), Journal of Statistics Education 19(3), https://jse.amstat.org/v19n3/decock.pdf |

Raw files are not committed; `scripts/download_data.py` fetches them and checks their SHA-256 hashes.

## Reproducing results

_To be added._
