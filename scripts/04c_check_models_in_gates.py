"""Part A model check inside the Part B gates (Aryan). EVALUATION ONLY: nothing here feeds training or model choice.

    python scripts/04c_check_models_in_gates.py

For every gate / input / corner in data/gate_spice.csv, feed each transistor's terminal voltages (from the SPICE
node voltages, as the spec's Part B step 4 prescribes) to the saved transistor models and sum the gate leakage two
ways (TA definition: current flowing into the circuit from every node held at VDD):

    naive  sum the predicted into-device current at every terminal on the VDD rail or on an input at logic 1.
    kcl    nodes joined to VDD by a transistor with |Vds| < 1 mV count as VDD potential too, and a transistor with
           BOTH drain and source at VDD potential contributes -(ig + ib) for its drain + source (its own Kirchhoff
           law) instead of the predicted id + is.

Both are identical in exact arithmetic. They differ numerically because an ON transistor inside a gate sits at
|Vds| ~ 1e-6..1e-4 V, where its id and is are the tiny channel current carrying the OFF side's leakage; a relative
error of the model there becomes a large error in the gate sum. ig and ib do not have that problem.
This is a reference implementation for the Part B ML composition (Kiruba owns Part B).

Writes results/tables/partA_models_in_gates.csv (median / p95 / bias of both methods per gate and input).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakml import REPO_ROOT  # noqa: E402
from leakml.gates import GATES, load_gate_spice, widths  # noqa: E402
from leakml.predict import predict_fet  # noqa: E402

PROCESS = ("vth0", "toxe", "ndep", "u0", "xj")
SMALL_VDS = 1e-3  # V: below this a transistor is treated as shorting its drain and source nodes together


def gate_leakage(gname: str, inputs: str, grp: pd.DataFrame, corners: pd.DataFrame) -> dict:
    g = GATES[gname]
    c = corners.loc[grp["corner"].to_numpy()]
    vdd, temp = grp["vdd"].to_numpy(), grp["temp"].to_numpy()
    n = len(grp)
    V = {"vdd": vdd, "0": np.zeros(n)}
    high = {"vdd"}
    for k, inp in enumerate(g.inputs):
        V[inp] = vdd * int(inputs[k])
        if inputs[k] == "1":
            high.add(inp)
    for net in g.nets:
        V[net] = grp[f"v_{net}"].to_numpy()

    w = widths()
    pred = {}
    for f in g.fets:
        p = "n_" if f.dev == "nmos" else "p_"
        pred[f.name] = predict_fet(f.dev, V[f.d], V[f.g], V[f.s], V[f.b], vdd, temp, w[f.dev],
                                   *[c[p + k].to_numpy() for k in PROCESS])

    naive = np.zeros(n)
    for f in g.fets:
        for t, net in (("d", f.d), ("g", f.g), ("s", f.s), ("b", f.b)):
            if net in high:
                naive += pred[f.name]["i" + t]

    # nodes at VDD potential, per corner: sources at VDD, plus nodes reached through |Vds| < SMALL_VDS transistors
    at_vdd = {net: np.full(n, net in high) for net in V}
    for _ in range(len(g.fets)):
        for f in g.fets:
            short = np.abs(V[f.d] - V[f.s]) < SMALL_VDS
            at_vdd[f.s] = at_vdd[f.s] | (short & at_vdd[f.d])
            at_vdd[f.d] = at_vdd[f.d] | (short & at_vdd[f.s])
    kcl = np.zeros(n)
    for f in g.fets:
        P = pred[f.name]
        both = at_vdd[f.d] & at_vdd[f.s]
        ds = np.where(both, -(P["ig"] + P["ib"]),
                      np.where(at_vdd[f.d], P["id"], 0.0) + np.where(at_vdd[f.s], P["is"], 0.0))
        kcl += ds + np.where(at_vdd[f.g], P["ig"], 0.0) + np.where(at_vdd[f.b], P["ib"], 0.0)
    return {"naive": naive, "kcl": kcl}


def main():
    spice = load_gate_spice()
    corners = pd.read_csv(REPO_ROOT / "data" / "corners.csv").set_index("corner")
    rows = []
    for (gname, inputs), grp in spice.groupby(["gate", "inputs"], sort=False):
        grp = grp.sort_values("corner")
        ref = grp["leak_spice"].to_numpy()
        for method, est in gate_leakage(gname, inputs, grp, corners).items():
            e = (est - ref) / ref * 100
            rows.append({"gate": gname, "inputs": inputs, "method": method, "n": len(ref),
                         "spice_median": np.median(ref), "ml_median": np.median(est), "bias_pct": np.median(e),
                         "med_err_pct": np.median(np.abs(e)), "p95_err_pct": np.percentile(np.abs(e), 95)})
    out = pd.DataFrame(rows)
    path = REPO_ROOT / "results" / "tables" / "partA_models_in_gates.csv"
    out.to_csv(path, index=False, float_format="%.5g")
    wide = out.pivot_table(index=["gate", "inputs"], columns="method",
                           values=["med_err_pct", "p95_err_pct", "bias_pct"], sort=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(wide.to_string())
    for m in ("naive", "kcl"):
        s = out[out.method == m]
        print(f"{m:5s}: mean of the 18 per-case median errors {s['med_err_pct'].mean():.3f}%, "
              f"worst per-case p95 {s['p95_err_pct'].max():.2f}%")
    print(f"wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
