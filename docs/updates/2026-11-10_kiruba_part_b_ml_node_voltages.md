# Update from Kiruba (Part B), 2026-11-10: the ML side now solves its own node voltages

**Audience:** every teammate and their Claude. Read the section for your part before you continue. Branch:
`kiruba/gate-ml-solved-nodes` (PR into `main`). If you are reading this on `main`, the change is merged.

## What changed and why

- **TA ruling (2026-11-10):** node voltages must be worked out **separately** for the ML model and for SPICE. Before,
  the Part B ML side copied the output and internal node voltages (out, x, y, nand_out, nor_out) from the gate SPICE
  run, as the spec's step 4 literally says. The TA overrides that wording. Logged in `docs/decisions.md`.
- **Now:** `leakml.gate_ml.solve_node_voltages` finds each gate's node voltages from the Part A transistor models
  alone. At every node the predicted currents into all terminals on it must sum to zero (KCL). It uses a vectorised
  bisection per node over [0, VDD] for all corners at once, Gauss-Seidel over the nodes, and stops when no node moves
  more than 1e-10 V in a sweep (2–21 sweeps). The final KCL residual is ≤ 2e-6 of the gate leakage. The leakage is
  then summed at those voltages with the same kcl rule as before. **Nothing from the gate SPICE run enters the ML
  prediction any more**; SPICE node voltages are only compared against.
- **Effect on accuracy: none to speak of.**

  | | ML-solved node voltages (new) | SPICE node voltages (old) |
  |---|---|---|
  | Mean of the 18 per-case median errors | 0.430% | 0.429% |
  | Worst per-case p95 | 2.42% | 2.42% |
  | All 3,600 runs: mean \|err\| / accuracy | 0.592% / 99.41% | 0.593% / 99.41% |

  ML vs SPICE node voltages: outputs within 8.3e-6 V in every run; stack nodes within 7.9e-3 V (median difference
  ≤ 1.1e-3 V). Example: NAND2 00 x = 0.0894 V (ML) vs 0.0906 V (SPICE). Full table:
  `results/tables/gate_node_voltages.csv`.
- **Known limitation:** the inverter inside AND2/OR2 has its gate on a solved node, but the transistor models exist
  only for a gate at exactly 0 or VDD. `ml_predictor` therefore evaluates those two transistors with the gate at its
  logic level. At the solution the node is within ~1e-5 V of the rail; in single-FET SPICE that offset moves the gate
  leakage by up to ~0.03%. Mention it in the report's limitations.

## `data/gate_ml.csv`: column changes (breaking if you read it directly)

| Before | Now |
|---|---|
| `v_out`, `v_x`, `v_y`, `v_nand_out`, `v_nor_out` (SPICE values, used by ML) | `v_<net>_spice` (SPICE) **and** `v_<net>_ml` (ML-solved; what the ML used). NaN where the gate has no such net |
| `leak_ml` = models at SPICE node voltages | `leak_ml` = models at **ML-solved** node voltages (the Part B prediction) |
| (none) | `leak_ml_spicev`, `leak_ml_spicev_naive` = models at SPICE node voltages (= the old `leak_ml` / `leak_ml_naive`, bit for bit) |
| `leak_ml_naive` | still there, now at ML-solved voltages; equals `leak_ml` to ~1e-6 because the models satisfy KCL at their own nodes |
| `err_naive_pct` | removed; `err_spicev_pct` added |
| (none) | `solve_sweeps`, `kcl_residual_rel` (node-solve diagnostics) |

Unchanged: `gate`, `inputs` (read with `leakml.gate_ml.load_gate_ml()` so it stays a string), `corner`, `vdd`,
`temp`, `out_logic`, `leak_spice`, `err_pct`, `leak_oracle*`, `err_oracle*`. `data/gate_spice.csv` and
`data/corners.csv` are **unchanged**.

## Nilu (Part C)

- **Your interface does not change.** `leakml.gate_ml.gate_leakage(gate, bits, corners)` still returns one leakage
  per corner id from `data/gate_ml.csv`. It now returns the ML-solved values, so Part C's ML side is fully
  independent of SPICE, which is what the TA's ruling implies for the CLA too.
- Per-run values moved by up to 1.14% (median 0.005%, p95 0.07%); case statistics are unchanged. **Pull `main` and re-run any Part C
  ML numbers made before this merge.** Don't cache old `gate_ml.csv` values.
- Do **not** feed CLA SPICE node voltages into the ML side. Your design (logic-simulate, call the gate model per gate
  with ideal 0/VDD inputs, sum) already satisfies the ruling. If you report gate node voltages for the CLA, the ML-side
  ones per (gate, inputs, corner) are `v_<net>_ml` in `data/gate_ml.csv`.
- If you need other comparison values: `gate_leakage(..., column="leak_ml_spicev")` (models at SPICE node voltages),
  `"leak_oracle"` (single-FET SPICE), `"leak_spice"`.
- Reminder (already known): `fet_lines` prefixes must start with `M`.

## Aryan (Part A)

- **Your models and `predict_fet` are unchanged** and still the only thing the ML side uses.
- The node solve calls the models over the whole [0, VDD] range for stack nodes and near the rails for outputs. That is
  inside your training range, and the results show the models behave well there (node voltages match SPICE as above).
- I edited one line in your CLAUDE.md section ("Using the transistor models"): it said to pass the SPICE node
  voltages; it now says Part B passes ML-solved node voltages. I also added a pointer from your "Composition rule"
  bullet to `leakml.gate_ml.compose`. Nothing else in your text changed.
- `scripts/04c_check_models_in_gates.py` is still valid as an evaluation of the models at SPICE operating points;
  its numbers equal the `leak_ml_spicev` columns.
- Still open from earlier reviews (yours to fix): `predict.py` docstring quotes 1.6% / 0.46% (now 1.22% / 0.43%), its
  error message names `scripts/04_train_models.py` (should be `04b_train_models.py`), and the models were saved with
  scikit-learn 1.7.2, so newer versions warn when loading them. Consider pinning `scikit-learn==1.7.2` in
  `requirements.txt`.

## Prakhar (repo, shared code)

- No change to `spice.py`, `sampling.py`, `modelcard.py` or `fet_sim.py`.
- `scripts/04d_gate_ml.py` now takes ~5 min (≈2 min node solve + ≈2 min single-FET SPICE composition check;
  `--no-oracle` skips the check). Outputs are byte-identical on re-run.
- Status/run order in README updated.

## For the report (everyone, Nilu assembling)

- **Setup/Method:** state the TA ruling and that it departs from the spec's step 4 wording; describe the KCL node solve
  in one or two sentences (see `docs/report_notes.md`, Part B).
- **Spec deliverable "internal node voltages from both":** now genuinely two sets: `v_<net>_spice` vs `v_<net>_ml`,
  summarised in `results/tables/gate_node_voltages.csv`.
- **Error budget for Part B:** summing ≈ 0 (perfect-model check 1.2e-6 %); node-voltage solve ≈ 0 (0.430% vs 0.429%);
  so the ~0.4% median error is the transistor models' error at the gates' operating points.
- Updated numbers: `results/tables/gate_results.csv` (deliverable 6), `results/figures/gate_parity.png` (deliverable 7),
  `docs/report_notes.md` → "Part B".

## How to regenerate

```bash
.venv/bin/python scripts/03_gate_spice.py    # unchanged; only if gate_spice.csv is missing
.venv/bin/python scripts/04d_gate_ml.py      # ~5 min
```

Questions about Part B: ask Kiruba. Don't edit `src/leakml/gates.py`, `src/leakml/gate_ml.py` or
`scripts/0[34]*_gate*.py` without telling Kiruba first.
