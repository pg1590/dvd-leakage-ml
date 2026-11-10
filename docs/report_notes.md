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
- ML (TA ruling 2026-11-10: node voltages worked out separately for ML and SPICE): the ML side solves the output and
  internal node voltages itself, so that the currents the transistor models predict into every terminal on a node sum
  to zero (KCL; bisection per node over [0, VDD], Gauss-Seidel over the nodes, 2–21 sweeps, final KCL residual ≤ 2e-6
  of the gate leakage). Each transistor then gets its terminal voltages from those nodes, the Part A model of its case
  predicts id/ig/is/ib, and the currents are summed with the kcl rule (`docs/decisions.md`, 2026-11-08). Inputs are at
  exactly 0/VDD. Nothing from the gate SPICE run enters the ML prediction.
- Limitation: the inverter inside AND2/OR2 has its gate on a solved node, but the transistor models exist only for a
  gate at exactly 0 or VDD, so it is evaluated with the gate at its logic level (the node is within ~1e-5 V of the rail;
  in single-FET SPICE that offset moves the gate leakage by up to ~0.03%).

### Results (all 3,600 runs, ML-solved node voltages)
- **Mean |error| 0.592% → mean accuracy 99.41%.** Median 0.42%, p95 1.89%, max 3.73%.
- Per case: median error 0.33–0.53%, p95 1.27–2.42%, bias −0.33% to −0.05% (every case slightly low).
- Most accurate: AND2 11 (median 0.33%, p95 1.27%), NAND2 11 (0.39%, 1.38%). Least accurate: NOR2 10 (0.53%,
  2.42%), NOR2 11 (0.53%, 2.11%), INV 0 (p95 2.13%).
- Same models at the SPICE node voltages (the method before the TA ruling, column `leak_ml_spicev`): mean of the
  per-case median errors 0.429% vs 0.430%, worst p95 2.42% in both. Solving the node voltages costs no accuracy.
- Naive terminal sum at the SPICE node voltages, for comparison: 1.03% median overall, worst per-case p95 11.8%
  (INV 0, NAND2 00, NAND2 10: an ON PMOS at |Vds| ~ 1e-7 V carries the counted current). With ML-solved node voltages
  the naive and kcl sums agree (to ~1e-6), because the models satisfy KCL at those nodes by construction.

### Node voltages, ML vs SPICE (`results/tables/gate_node_voltages.csv`)
- Outputs and first-stage outputs: within 8.3e-6 V of SPICE in every run (median difference ~1e-7 V). The ML side
  even reproduces SPICE's µV offsets from the rails (e.g. INV A=1: out 1.91e-6 V ML vs 1.95e-6 V SPICE).
- Stack nodes: NAND2 00 x = 0.0894 V ML vs 0.0906 V SPICE (median), NAND2 10 x = 0.661 vs 0.662 V, NOR2 10
  y = 0.290 vs 0.289 V, NOR2 11 y = 0.812 vs 0.812 V; largest single difference 7.9e-3 V (NOR2 10).

### Composition is exact; the error is the transistor models'
- With single-FET SPICE as a perfect transistor model at the SPICE node voltages, the kcl sum reproduces the gate SPICE
  leakage to 1.2e-6 % in all 3,600 runs (naive sum: 0.016%, limited by SPICE node-voltage precision at |Vds| ~ 1e-7 V).
- Error budget: summing ≈ 0; solving the node voltages with the models ≈ 0 (0.430% vs 0.429%); so the ~0.4% median
  error is the Part A models' error at the gates' operating points.

### Error analysis (`scripts/04e_gate_error_analysis.py`)
Figures: `results/figures/gate_error_vs_corner.png`, `results/figures/gate_error_breakdown.png`. Tables:
`results/tables/gate_error_vs_corner.csv` (Spearman ρ), `gate_error_by_bin.csv`, `gate_error_breakdown.csv`,
`gate_worst_runs.csv`; per run: `data/gate_error_decomposition.csv`.

Method: at the gates' operating points, every transistor's currents are predicted twice: by the Part A models and by
single-transistor SPICE (exact, see the composition check). The kcl sum is linear in the currents, so each run's error
splits exactly into one term per (Part A case, current); the same weights on the SPICE currents give the leakage
mechanism shares (gate-oxide tunnelling = Ig terms, body/junction = Ib, channel/subthreshold = Id/Is). This is done at
the SPICE node voltages, whose error differs from the final one by 0.001 pp on average, so the attribution carries over.

**What the leakage is.** Gate-oxide tunnelling is 96.6–99.98% of the leakage (median over corners) in every case,
almost all of it through the ON transistors (86.9–99.97%). Subthreshold (channel) current is a median 1% overall, but 9.4% at T > 100 °C, 24% for INV 1 /
NAND2 11 at T > 100 °C, and up to 68% in single runs. Body/junction leakage is negligible (median 0.003%,
at most 2.1% in single runs). This matches the
Part A trends: Ig is almost temperature-independent, while subthreshold current rises ×197 (NMOS) from −40 to 125 °C.

**Where the error comes from.** Almost all of it is the ON transistors' gate-current models:

| Source | mean \|contribution\| (pp) | mean contribution (pp) |
|---|---|---|
| PMOS ON gate tunnelling | 0.313 | −0.199 |
| NMOS ON gate tunnelling | 0.299 | −0.075 |
| NMOS OFF channel (subthreshold) | 0.039 | +0.023 |
| PMOS OFF channel (subthreshold) | 0.024 | +0.006 |

At the gates' operating points the ON transistors' Ig models have a relative error of median −0.21% / |e| 0.48% /
p95 2.25% (NMOS ON) and −0.26% / 0.42% / 2.04% (PMOS ON). **That is why every gate case has a small negative bias
(−0.05% to −0.33%):** both ON-device Ig models read slightly low, and Ig is ~90% of every gate's leakage. The OFF
devices' subthreshold models are accurate: even at hot corners, where the channel share is largest, the gate error is
smallest.

**Where the errors are largest (corner conditions).**
- Temperature: the signed error rises with T (Spearman ρ = +0.45): median −0.46 to −0.56% below 26 °C, −0.08% at
  59–92 °C, +0.29% at 92–125 °C. |error| is larger when cold: median 0.55–0.57% and p95 2.1–2.3% below 26 °C vs
  0.31–0.37% and 1.1% above 59 °C. Physically gate tunnelling hardly depends on temperature, so this trend is a fitting
  residual of the Ig models, not physics.
- VDD: low VDD is worse: 0.81–0.87 V median |error| 0.53%, p95 2.36% vs 0.41% and 1.13% at 0.93–0.99 V. NMOS ON Ig
  error tracks VDD most (ρ with |e| −0.33; median |e| 0.73% at low VDD vs 0.30% at high VDD).
- vth0: high |vth0| is worse. Highest PMOS |vth0| bin: median |error| 0.62%, p95 2.33%, bias −0.39% (PMOS ON Ig bias
  −0.90% there). Highest NMOS vth0 bin: 0.54%, p95 2.25%.
- toxe, ndep, u0, xj: weak (|ρ| ≤ 0.11 with |error| overall).
- The 20 worst runs (max 3.73%, NOR2 11) all come from 6 corners, all at VDD ≤ 0.87 V and mostly with vth0 +5…+9%
  (e.g. corner 104: 95 °C, VDD 0.827 V, NMOS vth0 +9% → +2.9…+3.7% in every gate whose leakage is NMOS ON gate current; corner 41:
  5 °C, 0.847 V, both vth0 +9% → −3.5…−3.7% in every gate whose leakage is PMOS ON gate current). **The error is a property of the corner (the transistor
  model at that PVT point), not of the gate topology:** the same ON device at the same corner gives the same relative
  error in every gate that contains it. These corners lie near the low-VDD/high-vth0 edge of the sampled box, where
  training data are sparsest.

**Which gates and inputs.** Cases whose leakage is one device type's gate current (INV 0, NAND2 00/10: PMOS ON
≥ 98.7%; NOR2 10/11: NMOS ON ≥ 97%) have the largest p95 (2.05–2.42%). Cases where NMOS ON and PMOS ON gate currents
share the leakage (NAND2 01, NOR2 01, AND2, OR2) are lower (p95 1.27–1.99%; AND2 11 best at median 0.33%), because the
two models' errors partly cancel.

**Implication for Part C.** Errors of the same corner have the same sign in every gate, so they do not average out over
the CLA's 39 gates: expect the CLA error to be about the gate-level error (~0.4% median, a few % worst case) plus the
loading/non-ideal-input effects the spec mentions.

**Limitations and improvements.**
- Accuracy is limited by the ON transistors' Ig models at Vds ≈ 0 near the rails. Improvements: more training samples
  there at low VDD, high |vth0| and low temperature; or a dedicated Ig model for ON devices with Vd ≈ Vs at a rail.
- The inner inverter of AND2/OR2 is evaluated with its gate exactly at the rail (models exist only there).
- The report must say that, per the TA, node voltages are solved separately for ML and SPICE, which differs from the
  spec's step 4 wording.

## Part C: 3-bit CLA (Nilu)

Code: `src/leakml/cla.py` (gate list, logic simulator, netlist), `scripts/05a_cla_spice.py` (SPICE reference),
`scripts/05b_cla_ml.py` (hierarchical ML). Data: `data/cla_spice.csv`, `data/cla_ml.csv`. Table:
`results/tables/cla_results.csv` (deliverable 8, one row per vector plus "all"). Figure: `results/figures/cla_parity.png`.
Example netlist: `netlists/cla/cla.cir`.

### Circuit
- 39 gates (9 AND2, 6 OR2, 24 NAND2), 186 transistors. g = AND2, p = XOR (4 NAND2), every carry two-level from g, p,
  cin (shared terms p0·c0, p1·g0, p1·p0·c0), s = p XOR c. Adder checked for all 128 vectors in logic and in SPICE.
- SPICE: 128 vectors × the same 200 corners = 25,600 runs, ngspice-36 (Windows build; reproduces the team's gate SPICE
  to 4e-11 relative). All 39 gate outputs within 4.5e-4 V of their logic level (worst: corner 56, 112 °C).
- CLA leakage spans 1.3e-9 to 6.9e-8 A (median 1.2e-8 A); the VDD rail supplies ~92% (median), the primary inputs the rest.

### ML composition
Logic-simulate each vector → each gate's (gate, inputs) case → Part B gate model at the same corner (transistor models
at ML-solved node voltages, ideal 0/VDD inputs) → sum the 39 gates. Nothing from the CLA SPICE run is used.

### Results (25,600 runs)
| | median \|err\| | p95 | max | bias | mean accuracy |
|---|---|---|---|---|---|
| **ML vs CLA SPICE** | **0.396%** | **1.66%** | **2.60%** | −0.141% | **99.48%** |
| Sum of gate SPICE vs CLA SPICE (composition/loading only) | 0.0063% | | 0.099% | | |
| ML at SPICE gate node voltages | 0.395% | | | | |

- Per-vector median error 0.38–0.41%: every input vector is equally well predicted.
- Same accuracy as the gate level (Part B 0.43% mean per-case median), not lower as the spec expected: the hierarchical
  composition is almost exact (0.006%), so loading between gates is negligible and the error is the transistor models'.

### Error analysis
- The error depends on the PVT corner, not the vector: across the 128 vectors of one corner the error varies by
  0.08% (median), up to 0.72%. The vertical stripes in the right panel of the parity figure are single corners.
- Temperature trend of the bias: −0.52% below 20 °C, −0.17% at 20–80 °C, +0.26% above 80 °C. Worst corner: 19
  (−26.7 °C, VDD 0.85 V), −2.56% for all vectors. Gate errors at one corner are correlated (same transistor-model
  error in every gate), so summing 39 gates does not average them out.
