#!/usr/bin/env bash
# Re-runs every notebook from top to bottom, in place, in the required order.
#
# Usage (from the repository root, after the setup steps in README.md):
#     bash scripts/run_all.sh
#
# Order matters: Q2 and Q4 write the frozen hyperparameters to results/frozen/,
# which Q4 (reads Q2) and Q5 (reads Q2 and Q4) load. Q5 is the only notebook
# that loads the test part (Q5e).

set -euo pipefail
cd "$(dirname "$0")/.."

# Python of the project's virtual environment: .venv/bin/python on macOS / Linux,
# .venv/Scripts/python.exe on Windows (Git Bash). Override with PYTHON=/path/to/python.
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x .venv/Scripts/python.exe ]]; then
        PYTHON=.venv/Scripts/python.exe
    else
        PYTHON=.venv/bin/python
    fi
fi
NOTEBOOKS=(
    q1_data_leakage
    q2_classifiers
    q3_regression
    q4_trees_ensembles
    q5_model_selection
)

if [[ ! -x "$PYTHON" ]]; then
    echo "Python not found at $PYTHON; create the virtual environment first (see README.md)." >&2
    exit 1
fi
if [[ ! -f data/raw/adult/adult.data || ! -f data/raw/ames/AmesHousing.txt ]]; then
    echo "Raw data missing; run: $PYTHON scripts/download_data.py" >&2
    exit 1
fi

total_start=$SECONDS
for nb in "${NOTEBOOKS[@]}"; do
    echo "[$(date +%H:%M:%S)] running notebooks/$nb.ipynb"
    start=$SECONDS
    "$PYTHON" -m jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 \
        --ExecutePreprocessor.record_timing=False \
        --CoalesceStreamsPreprocessor.enabled=True \
        "notebooks/$nb.ipynb"
    echo "           finished in $(( (SECONDS - start) / 60 )) min $(( (SECONDS - start) % 60 )) s"
done
echo "All notebooks finished in $(( (SECONDS - total_start) / 60 )) min."
