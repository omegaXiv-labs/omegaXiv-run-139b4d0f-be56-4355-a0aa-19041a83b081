# Validation Simulation Experiments

Goal: execute a reproducible simulation suite aligned to `phase_outputs/experiment_design.json` for hypotheses H1–H5. This run uses synthetic data to validate analysis pipelines, symbolic identities, and artifact generation when real trial data are unavailable.

## Setup
- Create venv: `python -m venv experiments/.venv`
- Install deps (uv recommended): `uv pip install --python experiments/.venv/bin/python -r experiments/validation_simulation/iter_2/requirements.txt`

## Run
- Execute: `experiments/.venv/bin/python experiments/validation_simulation/iter_2/run_experiments.py --config experiments/validation_simulation/iter_2/configs/experiment_config.json`

## Outputs
- Experiment artifacts: `experiments/validation_simulation/iter_2/outputs`
- Figures (PDF): `paper/figures/iter_2`
- Tables: `paper/tables/iter_2`
- Data exports: `paper/data/iter_2`
- SymPy report: `experiments/validation_simulation/iter_2/outputs/sympy_validation_report.md`

Notes:
- Synthetic data are generated per experiment to exercise the pipeline. Replace with real datasets when available.
- All plots include axis labels, legends, and captions embedded in the figure.
