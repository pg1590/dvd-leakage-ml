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
