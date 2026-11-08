# Report notes (numbers and observations to use in the report)

## Part A data check: trend plots

Figures: `results/figures/report_trend_*.png` (PDF versions alongside). These come from controlled SPICE sweeps
(`scripts/02b_trend_sweeps.py`): W = 2·Lmin = 32 nm, everything nominal except the swept variable, and |Vds| = VDD = 0.9 V
for the OFF plots. The dataset scatter versions are `results/figures/trend_*.png`, from `scripts/02_data_check.py`.

| Trend | NMOS | PMOS |
|---|---|---|
| OFF current, −40 → 125 °C (nominal vth0) | ×197 | ×10 |
| OFF current, vth0 −10% → +10% (27 °C) | ÷44.5 | ÷5.3 |
| Gate current, toxe −10% → +10% (ON, VDD 0.9 V, 27 °C) | ÷20.8 | ÷24.0 |

- **NMOS OFF** behaves like textbook subthreshold leakage. log|Id| is linear in vth0, the slope gets flatter
  as temperature rises (larger kT/q), and the current rises steeply with temperature.
- **PMOS OFF** flattens at about 2e-12 A at low temperature or high |vth0|. This floor is **gate-to-drain tunnelling**
  (Vg = VDD, Vd = 0): at −40 °C with vth0 +10%, |Ig| = 1.97e-12 A while the channel current |Is| is only 6.9e-15 A.
  It barely depends on temperature or vth0, so it hides the subthreshold trend there. NMOS OFF has negligible gate
  current, so its curves stay straight.
- **Gate current** is exponential in toxe (a straight line on the log axis) and rises with VDD, as expected for direct
  tunnelling.
- There is a junction/body leakage floor of about 1e-14 A (|Ib|) in both devices. It shows in NMOS OFF at −40 °C with
  high vth0.

## Part A data check: Kirchhoff

id+ig+is+ib = 0 to below 1e-9 relative (median about 1e-10) in all 4 × 10,000 samples. See
`results/tables/kirchhoff_check.csv`. This holds only after setting rgatemod=0 and rbodymod=0; see `docs/decisions.md`.

## Part A ML: transistor models (Aryan)

Code: `src/leakml/transistor_ml.py` (features, split, metrics, the four model types), `scripts/04a_gen_rail_data.py`,
`scripts/04b_train_models.py`, `scripts/04c_check_models_in_gates.py`; interface for Parts B/C: `src/leakml/predict.py`.
Tables: `results/tables/model_comparison*.csv`, `final_models_test.csv`, `partA_models_in_gates.csv`.
Figures: `results/figures/parity_<case>.png`. Models: `models/ml/<case>.joblib`.

### Data and split
- Spec data: the four 10k CSVs, split 70/15/15 (seed 35).
- Supplement: 3,000 rail-focused samples per case (`data/<case>_rails.csv`), split 70/15/15 the same way. Everything
  is drawn as in the spec except Vd and Vs: each 1/3 uniform, 1/3 at 0 + d, 1/3 at VDD − d, d log-uniform in
  [1e-7, 0.09] V. Reason: inside static CMOS gates terminals sit at a rail or within millivolts of one, and the
  uniform data has almost no samples there (only ~1% with both Vd and Vs within 10% of a rail).
- Models train on both training parts and early-stop on both validation parts. The comparison table and the model
  choice use the uniform (spec) validation set.

### Preprocessing
- Targets: ln|ig|, ln|ib| (each has one sign per case), asinh(I/s) for id and is (they cross zero).
- Inputs: the spec inputs plus Vds, tanh(Vds/vT), 1000/T, ln W, terminal differences, and ln|Vgs|, ln|Vgd|,
  ln(1−e^(−|Vbs|/vT)), ln(1−e^(−|Vbd|/vT)), ln|Vds| with |V| clipped at 1e-7 V. Gate-tunnelling and junction currents
  vanish linearly with their own voltage, so ln|I| is log-singular at the rails; without these inputs, adding the
  rail data made NMOS OFF ig worse (0.14% → 13% median).
- No drain/source swap: the 16nm LP card is not d/s symmetric (a flat 1e-14 A drain-junction floor below ~50 °C
  appears only for Vd > 0.1 V).

### Model types and hyperparameters
| Model | Details |
|---|---|
| Polynomial ridge | degree-3 polynomial features, standardized, ridge α = 1e-6; one per current on asinh targets |
| XGBoost | 3000 trees, depth 6, learning rate 0.02, subsample 0.8, colsample 0.8; one per current |
| Plain MLP | tanh, 2 × 128, 4 outputs (asinh targets); float64, full-batch L-BFGS, 30 rounds × 200 iterations, best validation weights kept |
| Physics-structured MLP | three tanh 2 × 64 networks: ln\|ig\| and ln\|ib\| each as log-sum-exp of 4 heads (leakage = sum of exponential mechanisms); channel current ich·sign(Vds)·(1−e^(−\|Vds\|/vT)) plus drain/source splits f1, f2 ∈ (0,1) of ig and ib. id = ich − f1·ig − f2·ib, is = −ich − (1−f1)·ig − (1−f2)·ib, so Kirchhoff holds exactly (max \|Σ\| ~ 1e-27 A). Stage 1 fits ig/ib nets, stage 2 the channel net on top of the frozen ones; same L-BFGS settings |

### Model comparison (uniform validation set, pooled over id/ig/is/ib; R² on signed log10, errors relative, %)
| Model | NMOS ON R² / med / p95 | NMOS OFF | PMOS ON | PMOS OFF |
|---|---|---|---|---|
| Poly | 0.987 / 25.4 / 112 | 0.958 / 22.6 / 287 | 0.979 / 27.5 / 136 | 0.946 / 19.5 / 167 |
| XGBoost | 0.996 / 9.45 / 56.8 | 0.953 / 5.06 / 99.3 | 0.990 / 10.0 / 77.0 | 0.939 / 3.45 / 68.0 |
| Plain MLP | 0.998 / 3.21 / 23.4 | 0.982 / 0.438 / 8.46 | 0.994 / 5.67 / 65.4 | 0.988 / 0.253 / 3.27 |
| **Physics MLP** | **1.000 / 0.578 / 6.37** | **0.999 / 0.104 / 6.17** | **0.999 / 0.423 / 3.35** | **1.000 / 0.067 / 0.576** |

Chosen: physics-structured MLP for all four cases (lowest validation median in every case, and Kirchhoff exact).
Why the others lose: trees produce piecewise-constant outputs, poor for smooth exponentials over 19 decades; the
polynomial cannot follow the near-rail log singularities; the plain MLP has to learn sign changes and
mechanism sums from scratch.

### Chosen models on the test sets (median / p95 relative error, %)
| Case | id | ig | is | ib | pooled (uniform) | pooled (rails) |
|---|---|---|---|---|---|---|
| NMOS ON | 1.78 / 8.29 | 0.17 / 0.68 | 1.86 / 9.09 | 0.25 / 1.59 | 0.53 / 5.97 | 0.74 / 7.09 |
| NMOS OFF | 0.11 / 2.50 | 0.11 / 0.43 | 1.01 / 29.9* | 0.03 / 0.11 | 0.097 / 7.12 | 0.27 / 5.39 |
| PMOS ON | 0.87 / 4.97 | 0.26 / 1.27 | 0.89 / 5.98 | 0.19 / 1.19 | 0.42 / 3.42 | 0.62 / 6.23 |
| PMOS OFF | 0.12 / 1.21 | 0.05 / 0.21 | 0.12 / 0.96 | 0.04 / 0.14 | 0.065 / 0.64 | 0.12 / 2.18 |

\* NMOS OFF is crosses zero (channel current vs drain-junction / GIDL current); near the crossing the plain relative
error is unbounded. Measured against max(\|is\|, 1e-3 × the largest current of the sample) its p95 is 3.8%.

### Transistor models inside the gates (evaluation only, `scripts/04c_check_models_in_gates.py`)
18 gate/input cases × 200 corners, SPICE node voltages → transistor models → gate leakage (TA definition):
- Naive terminal sum: 1.22% mean of per-case median errors, worst per-case p95 11.8%.
- With device KCL for transistors whose drain and source are both at VDD potential (id + is := −(ig + ib)):
  **0.43% mean median error (≈ 99.6% accuracy), worst per-case p95 2.4%, every per-case bias within ±0.34%.**
- Why: an ON transistor inside a gate has |Vds| ~ 1e-6…1e-4 V; its id/is are the tiny channel current carrying the
  OFF side's leakage, so a small relative error there is large in the gate sum. ig, ib are well conditioned.
- Check that composition itself is exact: single-FET SPICE at the exact INV terminal voltages reproduces the
  gate SPICE input-source current to 0.000% (all 200 corners).

### History worth reporting (error analysis)
- Uniform data only (first models): test medians 0.07–0.46%, but +2.3% gate-level bias, all from the exact
  Vd = Vs = 0 corner (NMOS ON ig there was 2.6% high). Fixed by the rail data plus the log-voltage inputs.
- Unclipped log inputs (log(0 + 1e-12) at exact rails) made gate predictions 20% low: inputs outside the training
  range. Fixed by clipping |V| at the smallest training offset (1e-7 V).
- Simulator: ngspice-45 reproduces the ngspice-36 dataset rows to 5e-10 relative.

## Part B: gate leakage (Kiruba)

Code: `src/leakml/gates.py` (gate definitions, netlists, SPICE), `src/leakml/gate_ml.py` (ML composition),
`scripts/03_gate_spice.py`, `scripts/04d_gate_ml.py`. Data: `data/corners.csv`, `data/gate_spice.csv`,
`data/gate_ml.csv`. Table: `results/tables/gate_results.csv` (deliverable 6). Figure: `results/figures/gate_parity.png`
(deliverable 7). Example netlists: `netlists/gates/`.

### Setup
- 5 gates (INV, NAND2, NOR2, AND2 = NAND2+INV, OR2 = NOR2+INV), 18 gate/input cases, 200 corners each (3,600 runs).
  Wn = 32 nm, Wp = 64 nm, L = 16 nm. Stack order: A drives the top transistor of each series stack.
- SPICE: each input on its own source; leakage = VDD rail + inputs at logic 1 (TA definition). All runs converge;
  outputs sit within 1e-4 V of their logic level.
- Simulator: the gate reference was run with ngspice-42, which reproduces the ngspice-36 Part A dataset rows to 5e-10
  relative (200 rows per case re-simulated). Say so in the report's Setup section.
- ML: each transistor gets its terminal voltages from the SPICE node voltages (spec step 4), the Part A model of its
  case predicts id/ig/is/ib, and the currents are summed with the kcl rule (`docs/decisions.md`, 2026-11-08).

### Results (all 3,600 runs)
- **Mean |error| 0.593% → mean accuracy 99.41%.** Median 0.42%, p95 1.88%, max 3.73%.
- Per case: median error 0.33–0.53%, p95 1.23–2.42%, bias −0.33% to −0.06% (every case slightly low).
- Most accurate: AND2 11 (median 0.33%, p95 1.23%), NAND2 11 (0.39%, 1.30%). Least accurate: NOR2 10 (0.53%,
  2.42%), NOR2 11 (0.53%, 2.08%), INV 0 (p95 2.14%).
- Naive terminal sum for comparison: 1.03% median overall, worst per-case p95 11.8% (INV 0, NAND2 00, NAND2 10: the
  cases where an ON PMOS at |Vds| ~ 1e-7 V carries the counted current).

### Composition is exact; the error is the transistor models'
- With single-FET SPICE as a perfect transistor model, the kcl sum reproduces the gate SPICE leakage to 1.2e-6 % in all
  3,600 runs (naive sum: 0.016%, limited by SPICE node-voltage precision at |Vds| ~ 1e-7 V).
- So every remaining error comes from the Part A models at the gates' operating points.

### Still to do
- Error analysis: error vs temperature, vth0, VDD and per mechanism; why the bias is consistently negative.
- "Internal node voltages from both": the ML side uses the SPICE node voltages, so they are recorded once; confirm
  with the TA (open decision in CLAUDE.md).
