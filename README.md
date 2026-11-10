# ML-Driven PVT-Aware Leakage Estimation

Digital VLSI Design course project, **Team 35 ("Deepak Kalal")**:
Aryan Shrivastava, Prakhar Gupta, Nilavra Ghosh, Kiruba Pandi Selvakumar.

We predict the leakage current of CMOS circuits under process, voltage and temperature variation with ML models
trained on single-transistor SPICE data. We then check those predictions against SPICE for gates and for a 3-bit
carry-lookahead adder.

**Assignment:** 16nm LP model (`models/16nm_LP.pm`), VDD = 0.9 V, test circuit = 3-bit CLA adder.

## Repo contents

| Path | What |
|---|---|
| `CLAUDE.md` | Full project context, conventions and rules. Read this first; Claude Code loads it automatically |
| `docs/spec.pdf` | Official project spec |
| `docs/slides_annotated.pdf` | TA slides: stack/internal-node method, leakage equations |
| `docs/ta_example_22n_NMOS_ON.net` | TA's example netlist (reference only; wrong options/paths for us) |
| `models/16nm_LP.pm` | Our assigned PTM model file |
| `src/leakml/` | Shared library (SPICE runner, sampling, gates, Part A ML, `predict` interface) |
| `data/` | Part A datasets (4 × 10k + 4 × 3k rail-focused), Part B corners and gate SPICE reference |
| `models/ml/` | Trained transistor models (one per case) |
| `results/tables/`, `results/figures/` | Data checks, model comparison, test metrics, parity plots, gate tables |

## Setup

- ngspice-36 (`ngspice -v`). ngspice-45 gives identical results (checked to 5e-10 relative); without a system
  install, `nix shell --inputs-from <librelane checkout> nixpkgs#ngspice` provides it
- Python 3.10+: `python -m venv .venv && .venv/bin/pip install -r requirements.txt` (PyTorch: the CPU build is
  enough, `pip install torch --index-url https://download.pytorch.org/whl/cpu`)

## Run order (from repo root)

```bash
python scripts/01_gen_transistor_data.py   # Part A datasets -> data/*.csv (~5 min on 16 cores)
python scripts/02_data_check.py            # Kirchhoff check + dataset trend plots -> results/
python scripts/02b_trend_sweeps.py         # report-quality trend plots (controlled SPICE sweeps, ~5 s)
python scripts/03_gate_spice.py            # Part B corners + gate SPICE reference (18 cases x 200 corners, ~40 s)
python scripts/04a_gen_rail_data.py        # Part A supplementary rail-focused samples -> data/*_rails.csv (~2.5 min)
python scripts/04b_train_models.py         # Part A ML: 4 model types x 4 cases, final models -> models/ml/ (~25 min)
python scripts/04c_check_models_in_gates.py # evaluation only: transistor models inside the Part B gates (~30 s)
python scripts/04d_gate_ml.py               # Part B ML node voltages + gate leakage, results table, parity plot (~5 min)
python scripts/04e_gate_error_analysis.py   # Part B error analysis: error vs corner, error sources, worst runs (~2.5 min)
python scripts/05a_cla_spice.py             # Part C CLA SPICE reference (128 vectors x 200 corners, ~2 h on 16 cores; resumable)
python scripts/05b_cla_ml.py                # Part C hierarchical ML vs SPICE, results table, parity plot (~10 s)
```

Transistor models for Parts B/C: `from leakml.predict import predict_fet` (see the docstring in
`src/leakml/predict.py`).

## Work split

| Person | Part |
|---|---|
| Prakhar | Repo, SPICE runner, Part A data generation and data checks |
| Aryan | Part A ML models |
| Kiruba | Part B gates |
| Nilu | Part C CLA and report |

## Status

| Item | Owner | Status |
|---|---|---|
| Repo setup | Prakhar | done |
| SPICE runner + verified NMOS ON sample | Prakhar | done (`src/leakml/`) |
| Transistor datasets (4 × 10k CSVs) | Prakhar | done (`data/`) |
| Data check (Kirchhoff + 3 trend plots) | Prakhar | done (`results/`) |
| Model comparison table + final models | Aryan | done (`results/tables/model_comparison*.csv`, `models/ml/`) |
| Transistor prediction interface | Aryan | done (`src/leakml/predict.py`) |
| Gate netlists + 200 corners | Kiruba | done (`src/leakml/gates.py`, `data/corners.csv`) |
| Gate SPICE reference (18 × 200) | Kiruba | done (`data/gate_spice.csv`) |
| Gate ML prediction + results table | Kiruba | done (`data/gate_ml.csv`, `results/tables/gate_results.csv`, `results/figures/gate_parity.png`) |
| CLA design + netlist | Nilu | done (`src/leakml/cla.py`) |
| CLA SPICE reference (128 × 200) | Nilu | done (`data/cla_spice.csv`, `netlists/cla/cla.cir`) |
| CLA ML prediction + results | Nilu | done (`data/cla_ml.csv`, `results/tables/cla_results.csv`, `results/figures/cla_parity.png`) |
| Report | All | todo |

## Workflow

1. `git pull` before starting work.
2. Create a branch: `git checkout -b <name>/<topic>`, e.g. `aryan/model-comparison`.
3. Commit small and often, then push and open a PR into `main`.
4. Update the status table above when you finish something.
5. Record team decisions in `docs/decisions.md`.
