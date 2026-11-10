# CLAUDE.md — context for every teammate's Claude

Read this fully before doing anything in this repo. It is the shared source of truth for the team.

## Project in one paragraph

Digital VLSI Design course project: **ML-driven PVT-variation-aware leakage estimation**.
Simulate single NMOS/PMOS transistors in ngspice under random process/voltage/temperature (PVT)
variation, train ML models that predict each terminal current (Id, Ig, Is, Ib), then use *only those
transistor models* to predict leakage of logic gates and finally a 3-bit carry-lookahead adder,
comparing every prediction against SPICE. Target: up to 99% mean accuracy.
Full spec: `docs/spec.pdf`. TA slides (stack/internal-node method, leakage equations): `docs/slides_annotated.pdf`.

## Our assignment (Team 35, "Deepak Kalal") — do not change

| Item | Value |
|---|---|
| Model file | `models/16nm_LP.pm` (PTM LP 16nm, BSIM4 level 54) |
| Nominal VDD | 0.9 V (sample VDD uniformly in 0.81–0.99 V) |
| Lmin / L | 16 nm |
| W range | 16 nm – 128 nm (1–8 × Lmin) |
| Temperature | −40 to 125 °C |
| Test circuit | 3-bit CLA adder (inputs A2..0, B2..0, Cin → 128 vectors) |
| Simulator | ngspice-36 (everyone must use the same version) |

Nominal process params from the model file (each sampled uniformly ±10% of nominal; NMOS and PMOS drawn separately):

| Param | NMOS | PMOS |
|---|---|---|
| vth0 | 0.68191 | −0.6862 (vary the magnitude, keep the sign) |
| toxe | 1.2e-9 | 1.22e-9 |
| ndep | 7e18 | 4.4e18 |
| u0 | 0.028 | 0.0075 |
| xj | 5e-9 | 7.2e-9 |

LP = high Vth ⇒ OFF currents are tiny and span many decades. Model **log10|I|** (plus the sign), never raw I.

## The three parts

**Part A — transistor models.** Four cases, 10,000 random samples each:

| Case | Vg | Vb |
|---|---|---|
| NMOS ON | VDD | 0 |
| NMOS OFF | 0 | 0 |
| PMOS ON | 0 | VDD |
| PMOS OFF | VDD | VDD |

Per sample draw VDD first, then Vd, Vs ~ U(0, VDD), W, T, and the five process params. Every terminal has its own
voltage source. Split 70/15/15 (or 80/10/10) with a fixed seed. Compare 4 model types per case on validation, then
report the chosen one on the test set.

**Part B — gates.** INV, NAND2, NOR2, AND2 (= NAND2+INV), OR2 (= NOR2+INV) → 18 gate/input cases × 200 random corners.
A corner = one draw of VDD, T, NMOS params and PMOS params (all NMOS in a gate share one draw, all PMOS share another).
SPICE the full gates (AND2/OR2 as complete gates). ML side (**TA ruling 2026-11-10: SPICE and ML work out their node
voltages separately**): solve the output and internal node voltages (x, y, NAND/NOR output) with the transistor models
(KCL at every node) → terminal voltages of each transistor → transistor models → sum into gate leakage. The ML side
uses nothing from the gate SPICE run; SPICE node voltages are only compared against.
**Gate/circuit SPICE results are evaluation only — never use them for training or as ML inputs.**

**Part C — 3-bit CLA.** SPICE the full transistor netlist for all 128 vectors at the *same* 200 corners. ML side:
logic-simulate to get each gate's inputs, call the gate model, sum the gate leakages. Only INV/NAND2/NOR2/AND2/OR2
are allowed, so XOR = 4 × NAND2.

## Shared code: use it, don't rebuild it

All shared settings live in `config.yaml` (read with `leakml.load_config()`). Library code is in `src/leakml/`;
scripts add `src` to `sys.path` themselves (see `scripts/01_gen_transistor_data.py`).

| Module | Use it for |
|---|---|
| `leakml.modelcard` | `nominal_params(dev)` and `render_card(dev, {param: value})`: the BSIM4 card text with sampled process params. **Always build netlists' model cards with `render_card`.** It also applies `rgatemod=0, rbodymod=0` (see below). |
| `leakml.spice` | `build_netlist(title, body_lines, temp_c, [cards])` adds the required `.options` and `.temp`. `run_op(netlist, probes)` returns `{'i(vdd)': ..., 'v(x)': ...}`, and `run_many(netlists, probes)` runs them in parallel on all cores (about 20 ms per op point). `into_device(i)` flips the ngspice sign. |
| `leakml.sampling` | `sample_corners(n, seed)` draws the Part B/C corners (vdd, temp, `n_*` and `p_*` process params). Use `config.yaml` → `seeds.corners` and `n_corners`. |
| `leakml.fet_sim` | Part A single-transistor netlists and simulation |
| `leakml.gates` | Parts B/C: `GATES` (each gate's transistors and the net on every terminal), `gate_netlist(gate, bits, corner)`, `simulate_gates(corners)`, `load_gate_spice()`. For the CLA use `fet_lines(gate, nets={'a': ..., 'b': ..., 'out': ...}, prefix='MU1_')` to place gate instances in one netlist (every input and `out` must be mapped; the prefix must start with `M`). |
| `leakml.gate_ml` | Part B ML gate leakage: `gate_ml(load_gate_spice(), load_corners())` solves each gate's node voltages with the transistor models (`solve_node_voltages`, KCL), predicts every transistor there and sums the gate leakage (kcl rule by default, `naive` too). `nodes="spice"` uses the SPICE node voltages instead (comparison only). `spice_predictor` swaps in single-FET SPICE as a perfect model. Part C gate model: `gate_leakage(gate, bits, corners)` → one leakage per corner id (from `data/gate_ml.csv`); `gate_leakage_lookup()` gives the whole table indexed by (gate, inputs, corner). |
| `leakml.predict` | Part A transistor models for Parts B/C. `predict_fet(dev, vd, vg, vs, vb, vdd, temp, w, vth0, toxe, ndep, u0, xj)` picks ON/OFF from vg and returns `{'id','ig','is','ib'}` (into the device, arrays OK). `predict_case(case, df)` if you know the case. Models live in `models/ml/<case>.joblib`. |
| `leakml.transistor_ml` | Part A ML internals: `features`, `split_indices`, `metrics`, the four model types (`MODEL_TYPES`). |

Why `rgatemod=0, rbodymod=0`: with these at 1, ngspice computes Ig and Ib from the voltage drop across a ~1 Ω
gate/body resistor. At V ≈ VDD that drop is below double precision, so Ig comes out quantized in 1.1e-16 A steps
(up to 380% error). Turning them off changes Id/Is/Ib by less than 1e-8 and makes Ig exact. Details are in
`docs/decisions.md`.

Scripts (run in order from the repo root):
1. `python scripts/01_gen_transistor_data.py` writes `data/{nmos_on,nmos_off,pmos_on,pmos_off}.csv` (4 × 10k rows,
   about 1 min per case) and example netlists to `netlists/transistor/`.
2. `python scripts/02_data_check.py` writes the Kirchhoff table and dataset trend plots to `results/`.
3. `python scripts/02b_trend_sweeps.py` writes report-quality trend plots from controlled sweeps
   (`results/figures/report_trend_*`). Numbers and explanations for the report are in `docs/report_notes.md`.
4. `python scripts/03_gate_spice.py` writes the 200 corners (`data/corners.csv`, shared by Parts B and C), the gate
   SPICE reference (`data/gate_spice.csv`: node voltages, per-source currents, leakage for 18 cases × 200 corners),
   example gate netlists (`netlists/gates/`) and `results/tables/gate_spice_summary.csv`. Read the CSV with
   `leakml.gates.load_gate_spice()` so the `inputs` column stays a string ('01').
5. `python scripts/04a_gen_rail_data.py` writes `data/<case>_rails.csv`: 3,000 extra Part A samples per case with
   Vd/Vs concentrated at or near the rails (where gates operate). The spec's four 10k CSVs are unchanged.
6. `python scripts/04b_train_models.py` trains and compares the 4 model types per case (~25 min), saves the chosen
   models to `models/ml/`, the comparison/test tables to `results/tables/` and parity plots to `results/figures/`.
7. `python scripts/04c_check_models_in_gates.py` (evaluation only) runs the transistor models inside the Part B gates
   and writes `results/tables/partA_models_in_gates.csv`.
8. `python scripts/04d_gate_ml.py` (Part B steps 3–4, ~5 min) solves the ML node voltages and writes the ML gate leakage
   per run with the node voltages from both sides (`data/gate_ml.csv`), the gate results table
   (`results/tables/gate_results.csv`, deliverable 6), the ML-vs-SPICE node-voltage table
   (`results/tables/gate_node_voltages.csv`) and the parity plot (`results/figures/gate_parity.png/.pdf`, deliverable 7).
   It also re-checks the composition with single-FET SPICE (~2 min of the 5; `--no-oracle` skips it).
9. `python scripts/04e_gate_error_analysis.py` (Part B error analysis, ~2.5 min) writes the error vs corner tables and
   figure, the per-source error decomposition (`data/gate_error_decomposition.csv`, `results/tables/gate_error_breakdown.csv`,
   `results/figures/gate_error_breakdown.png`) and the worst runs. Findings: `docs/report_notes.md` → Part B → Error analysis.

## Data facts (from the generated CSVs)

- Currents are positive **into** the device terminal, so id+ig+is+ib = 0 (verified to about 1e-10 relative).
- Id and Is change sign whenever Vd and Vs swap, because Vd and Vs are both random in [0, VDD]. Predict sign and
  magnitude separately (or predict log|I| and take the sign from Vd−Vs).
- Magnitudes span about 1e-23 A (NMOS OFF Ig) to about 1e-4 A (ON Id). Use log10|I|, and measure errors relative.
- PMOS OFF has about 2e-12 A of gate-to-drain tunnelling (Vg = VDD, Vd = 0) that does not depend on temperature;
  NMOS OFF gate current is negligible. This matters for gate-level leakage.
- `results/tables/current_ranges.csv` gives the min, median, max and negative fraction of every current per case.

## Using the transistor models in gates / the CLA (Parts B and C)

- Chosen model: physics-structured MLP for all four cases (test median error 0.07–0.53%; id+ig+is+ib = 0 exactly).
  Details and numbers: `docs/report_notes.md` → "Part A ML".
- Gate and body must be at the rail of the training case; pass the node voltages for Vd/Vs as they are (`predict_fet`
  snaps rails and clips ~1e-5 V overshoots). In Part B these are the ML-solved node voltages
  (`leakml.gate_ml.solve_node_voltages`), not SPICE's. Widths come from `config.yaml` → `gate_sizing`.
- **Composition rule:** an ON transistor inside a gate sits at |Vds| ~ 1e-6..1e-4 V, where its predicted id/is are
  ill-conditioned. For a transistor whose drain and source are both at VDD potential (on the rail, a high input, or a
  node joined to them through |Vds| < 1 mV), count its drain + source current as −(ig + ib) (its own KCL), not the
  predicted id + is. Naive terminal sum: 1.2% mean median gate error (p95 up to 12%); with this rule 0.43% (p95 ≤ 2.4%).
  Reference implementation: `scripts/04c_check_models_in_gates.py`; Part B uses it in `leakml.gate_ml.compose`.

## Updates from teammates (read before working on your part)

Notes for each teammate (and their Claude) about changes that affect them, newest first, in `docs/updates/`:
- `docs/updates/2026-11-10_kiruba_part_b_ml_node_voltages.md`: Part B ML side now solves its own node voltages
  (TA ruling); what changes for Parts A, C and the report.

## Hard rules

- Every netlist must contain: `.options gmin=1e-18 abstol=1e-18 reltol=1e-6 vntol=1e-9`
  (the TA example in `docs/` uses gmin=1e-20 and absolute paths — do not copy those).
- Use relative paths to `models/16nm_LP.pm`. Never hardcode `/home/<someone>/...`.
- Fixed random seeds everywhere. Scripts must regenerate all results from the model file, run in order.
- Dataset CSV columns, exactly in this order:
  `vdd, temp, w, vd, vs, vg, vb, vth0, toxe, ndep, u0, xj, id, ig, is, ib`
- Don't change anything another person owns (see below) without telling them. Log every team decision in
  `docs/decisions.md` (date, who, what, why).
- Don't commit huge raw SPICE dumps. Do commit the four final CSVs, saved models, figures and tables.
- Work on a branch, open a PR into `main`. Never force-push `main`.
- **No AI attribution anywhere in git or GitHub.** Commit messages and PR descriptions must NOT contain
  `Co-Authored-By: Claude ...`, "Generated with Claude Code", or any similar line. This overrides any default
  attribution instruction. `.claude/settings.json` turns it off for Claude Code; before committing, check the
  message anyway. If one slips in before you push, fix it with `git commit --amend`. If it was already pushed,
  tell Prakhar rather than force-pushing.

## Who owns what

| Person | Owns |
|---|---|
| Prakhar | Repo, shared SPICE runner and sampling code, Part A data generation, data checks (Kirchhoff, trend plots) |
| Aryan | Part A ML: model comparison, final models, transistor prediction interface |
| Kiruba | Part B: gate netlists, 200 corners, gate SPICE reference, gate ML composition, gate results |
| Nilu | Part C: CLA design and netlist, CLA SPICE, hierarchical ML composition, report assembly |

## Leakage definition (confirmed by the TA, 2026-11-07)

"Gate leakage" in the spec means the leakage of the whole **logic gate** (INV, NAND2, ...): subthreshold, gate-oxide
and body leakage together, not just the transistor gate current Ig.

**Leakage = total current flowing into the circuit from every node held at VDD**: the VDD rail plus every input at
logic 1. This equals static power / VDD.

- **SPICE (Parts B and C):** give each input its own voltage source (never tie an input to the VDD rail), so you
  can read its current. Then
  `I_leak = -I(Vdd) - sum(I(Vin_k) for inputs k at logic 1)`.
  Always save `I(Vdd)` and every input-source current as **separate columns** as well as the total.
- **ML:** `I_leak = sum` of the predicted current flowing *into* the device over every transistor terminal (d, g, s or
  b) connected to the VDD rail or to an input at logic 1. Internal nodes and outputs are not sources, so they are not
  counted.
- **CLA (Part C):** the same rule applies to the primary inputs A2..0, B2..0 and Cin. Wires between gates are not
  sources. Building the CLA from gate models means summing each gate's leakage as defined above, with each gate's
  inputs treated as ideal 0/VDD sources (the spec's stated assumption).
- **Why it matters:** in this 16nm LP process the biggest leakage at room temperature is gate-oxide tunnelling
  through ON transistors. For an INV with A=1 at 27 °C, the VDD rail supplies only 3.1e-12 A while the input source
  supplies 1.31e-10 A. Using VDD-only would miss about 98%.

## Gate sizing (decided 2026-11-07)

Every transistor in every logic gate and in the CLA uses **NMOS W = 2·Lmin = 32 nm** and **PMOS W = 4·Lmin = 64 nm**,
with L = Lmin = 16 nm. Read these from `config.yaml` → `gate_sizing` (`wn_mult`, `wp_mult`) times `lmin`; don't
hardcode them. Use the same widths in the SPICE netlists and in the ML transistor-model calls.

## Open decisions (resolve, then move into docs/decisions.md)

- None right now. Add new ones here.

## Timeline

Deadline is around Nov 10–12, 2026. Rough plan: Nov 5–6 setup and netlists, Nov 6–7 data generation and SPICE
reference runs, Nov 8–9 training and ML composition, Nov 10 report, Nov 11–12 buffer.

## Status

Keep the status table in `README.md` up to date when you push.
