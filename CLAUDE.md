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
SPICE the full gates (AND2/OR2 as complete gates). ML side: take the SPICE internal node voltages (x, y, NAND/NOR
output) and output voltage → terminal voltages of each transistor → transistor models → sum into gate leakage.
**Gate/circuit SPICE results are evaluation only — never use them for training.**

**Part C — 3-bit CLA.** SPICE the full transistor netlist for all 128 vectors at the *same* 200 corners. ML side:
logic-simulate to get each gate's inputs, call the gate model, sum the gate leakages. Only INV/NAND2/NOR2/AND2/OR2
are allowed, so XOR = 4 × NAND2.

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

## Who owns what

| Person | Owns |
|---|---|
| Prakhar | Repo, shared SPICE runner and sampling code, Part A data generation, data checks (Kirchhoff, trend plots) |
| Aryan | Part A ML: model comparison, final models, transistor prediction interface |
| Kiruba | Part B: gate netlists, 200 corners, gate SPICE reference, gate ML composition, gate results |
| Nilu | Part C: CLA design and netlist, CLA SPICE, hierarchical ML composition, report assembly |

## Open decisions (resolve, then move into docs/decisions.md)

- Definition of "gate leakage": VDD-source current only, or total including input-source gate currents. Ask the TA.
  SPICE and ML must use the same definition.
- Transistor widths used inside gates and the CLA (must be within 1–8 × Lmin).
- Current sign convention (proposal: positive = current flowing *into* the device terminal; note ngspice's
  `I(Vx)` is positive flowing into the source's + node, so it may need a sign flip).

## Timeline

Deadline is around Nov 10–12, 2026. Rough plan: Nov 5–6 setup and netlists, Nov 6–7 data generation and SPICE
reference runs, Nov 8–9 training and ML composition, Nov 10 report, Nov 11–12 buffer.

## Status

Keep the status table in `README.md` up to date when you push.
