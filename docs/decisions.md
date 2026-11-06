# Decisions log

Record every team decision here: date, who, decision, reason.

| Date | Who | Decision | Reason |
|---|---|---|---|
| 2026-11-05 | Prakhar | Use `models/16nm_LP.pm` from the Oct 2026 `models.zip`; ignore the 2011 `model.tar` | `models.zip` matches the spec's list of model files |
| 2026-11-05 | Prakhar | All rendered model cards set `rgatemod=0`, `rbodymod=0` (via `config.yaml` → `model_numeric_overrides`, applied in `leakml.modelcard.render_card`) | With these =1, ngspice gets Ig/Ib from the drop across a ~1 Ω gate / body resistor; at V≈VDD that drop is below double precision, so I(Vg) comes out in steps of 1.11e-16 A (up to 380% error on small Ig, 7% on PMOS Ib). Turning them off changes Id/Is/Ib by <1e-8 relative and makes Ig match BSIM4's internal gate current to 1e-9. Use `render_card` for gate and CLA netlists too so SPICE and ML see the same model |
| 2026-11-05 | Prakhar | Current sign convention: positive = flowing INTO the device terminal (`= -I(Vsource)` for a source from terminal to ground) | Then id+ig+is+ib = 0 (Kirchhoff check) |
| 2026-11-07 | Prakhar (confirmed by the TA) | Logic-gate leakage = total current flowing into the circuit from every node at VDD (the VDD rail plus inputs at logic 1) = static power / VDD. SPICE: `-I(Vdd) - Σ I(Vin_k)` over high inputs, with each input on its own source and the per-source currents saved separately. ML: sum of predicted into-device currents at every transistor terminal on the VDD rail or a high input | The TA said "all the current flowing into the circuit, from every transistor terminal that is at Vdd". This matters because ON-transistor gate tunnelling dominates in 16nm LP: for an INV with A=1 at 27 °C, VDD-only gives 3.1e-12 A while the true total is 1.34e-10 A |
| 2026-11-07 | Team | Gate and CLA transistor widths: NMOS W = 2·Lmin = 32 nm, PMOS W = 4·Lmin = 64 nm, L = 16 nm for every transistor (`config.yaml` → `gate_sizing`) | Common textbook sizing: PMOS about 2× wider to roughly balance its lower mobility. Both are inside the 1–8 × Lmin range covered by the training data |
