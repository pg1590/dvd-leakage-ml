"""Part B steps 3-4: ML gate leakage from the transistor models, gate results table and parity plot.

    python scripts/04d_gate_ml.py                # needs data/gate_spice.csv (03) and models/ml/ (04b); ~5 min
    python scripts/04d_gate_ml.py --no-oracle    # skip the single-transistor SPICE composition check (~2 min)

For every (gate, inputs, corner) of data/gate_spice.csv (18 cases x 200 corners) the ML side solves its own output and
internal node voltages with the transistor models (KCL at every node; TA ruling 2026-11-10), predicts every
transistor's terminal currents there, and sums them into the gate leakage (TA definition, kcl rule). The ML side uses
nothing from the gate SPICE run; SPICE is only compared against.

Writes
    data/gate_ml.csv                         one row per run: node voltages from both sides (v_<net>_spice,
                                             v_<net>_ml), leak_spice, leak_ml, comparison sums, errors in %
    results/tables/gate_results.csv          deliverable 6: per case SPICE median, ML median, bias, median error,
                                             p95 error (+ mean / max, the SPICE-node-voltage and oracle columns);
                                             last row = all runs
    results/tables/gate_node_voltages.csv    ML vs SPICE node voltages per case and net (median, |diff| median/max)
    results/figures/gate_parity.png/.pdf     deliverable 7: ML vs SPICE leakage, log axes, all runs + one panel per gate

Errors are relative, in %: err = (ML - SPICE) / SPICE * 100. bias = median of the signed error, med/p95/mean/max of
|err|. "Accuracy" = 100 - mean |err| over all runs.

Comparison columns (they split the error into its sources):
    leak_ml_spicev  the same models and kcl sum at the SPICE node voltages (the method before the TA ruling): the
                    difference to leak_ml is the effect of solving the node voltages with the models.
    leak_oracle     kcl sum with a 'perfect' transistor model (single-transistor SPICE) at the SPICE node voltages.
                    It must match the gate SPICE leakage (it does, to ~1e-6 %): the summing itself adds no error, so
                    the ML error is the transistor models' (at their own or at SPICE's operating points).
    leak_oracle_naive  naive sum with the perfect model: off by up to ~0.02 % when the output is high, because the ON
                    PMOS sits at |Vds| ~ 1e-7 V, below the precision of the SPICE node voltage.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakml import REPO_ROOT  # noqa: E402
from leakml.gate_ml import ALL_NETS, gate_ml, load_corners, spice_predictor  # noqa: E402
from leakml.gates import GATE_ORDER, bits_str, cases, load_gate_spice  # noqa: E402

# Oracle composition must reproduce the gate SPICE leakage; anything above this means a composition bug.
ORACLE_TOL_PCT = 1e-3
# Solved node voltages must satisfy KCL: largest |residual| relative to the gate leakage.
KCL_RESIDUAL_TOL = 1e-4

POINT = "#2a78d6"     # single series: categorical slot 1
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d9d8d3"
GATE_LABEL = {"inv": "INV", "nand2": "NAND2", "nor2": "NOR2", "and2": "AND2", "or2": "OR2"}


def rel_err_pct(est: pd.Series, ref: pd.Series) -> pd.Series:
    return (est - ref) / ref * 100.0


def stats(g: pd.DataFrame) -> dict:
    e = g["err_pct"]
    out = {"n": len(g),
           "spice_median": g["leak_spice"].median(),
           "ml_median": g["leak_ml"].median(),
           "bias_pct": e.median(),
           "med_err_pct": e.abs().median(),
           "p95_err_pct": np.percentile(e.abs(), 95),
           "mean_err_pct": e.abs().mean(),
           "max_err_pct": e.abs().max(),
           "spicev_med_err_pct": g["err_spicev_pct"].abs().median(),
           "spicev_p95_err_pct": np.percentile(g["err_spicev_pct"].abs(), 95)}
    if "err_oracle_pct" in g:
        out["oracle_max_err_pct"] = g["err_oracle_pct"].abs().max()
        out["oracle_naive_max_err_pct"] = g["err_oracle_naive_pct"].abs().max()
    return out


def results_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gname, bits in cases():
        g = df[(df["gate"] == gname) & (df["inputs"] == bits_str(bits))]
        rows.append({"gate": gname, "inputs": bits_str(bits), **stats(g)})
    rows.append({"gate": "all", "inputs": "all", **stats(df)})
    return pd.DataFrame(rows)


def node_voltage_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gname, bits in cases():
        g = df[(df["gate"] == gname) & (df["inputs"] == bits_str(bits))]
        for net in ALL_NETS:
            if g[f"v_{net}_ml"].isna().all():
                continue
            d = (g[f"v_{net}_ml"] - g[f"v_{net}_spice"]).abs()
            rows.append({"gate": gname, "inputs": bits_str(bits), "net": net,
                         "spice_median": g[f"v_{net}_spice"].median(), "ml_median": g[f"v_{net}_ml"].median(),
                         "absdiff_median": d.median(), "absdiff_max": d.max()})
    return pd.DataFrame(rows)


def parity_plot(df: pd.DataFrame, path: Path) -> None:
    lo = 10 ** np.floor(np.log10(min(df["leak_spice"].min(), df["leak_ml"].min())))
    hi = 10 ** np.ceil(np.log10(max(df["leak_spice"].max(), df["leak_ml"].max())))
    panels = [("All 18 gate/input cases", df)] + [(GATE_LABEL[g], df[df["gate"] == g]) for g in GATE_ORDER]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.6), sharex=True, sharey=True)
    for ax, (title, d) in zip(axes.flat, panels):
        ax.plot([lo, hi], [lo, hi], color=INK_2, lw=1.0, zorder=1)
        ax.scatter(d["leak_spice"], d["leak_ml"], s=7, color=POINT, alpha=0.35, linewidths=0,
                   rasterized=True, zorder=2)
        e = d["err_pct"].abs()
        ax.text(0.04, 0.96, f"n = {len(d)}\nmedian |err| {e.median():.2f}%\np95 |err| {np.percentile(e, 95):.2f}%",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.5, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.grid(color=GRID, lw=0.5, which="major")
        ax.tick_params(colors=INK_2, labelsize=8)
        for s in ax.spines.values():
            s.set_color(GRID)
    for ax in axes[-1]:
        ax.set_xlabel("SPICE gate leakage (A)", fontsize=9, color=INK_2)
    for ax in axes[:, 0]:
        ax.set_ylabel("ML gate leakage (A)", fontsize=9, color=INK_2)
    fig.suptitle("Part B: ML vs SPICE gate leakage (ML-solved node voltages), 200 PVT corners per case "
                 "(line: ML = SPICE)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})  # no timestamp: reruns are identical
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-oracle", action="store_true", help="skip the single-transistor SPICE composition check")
    args = ap.parse_args()

    spice = load_gate_spice()
    corners = load_corners()
    t0 = time.time()
    df = gate_ml(spice, corners)  # ML-solved node voltages
    worst_res = df["kcl_residual_rel"].max()
    print(f"ML node solve + composition of {len(df)} gate runs: {time.time() - t0:.1f}s, "
          f"sweeps {df['solve_sweeps'].min()}-{df['solve_sweeps'].max()}, max KCL residual {worst_res:.1e} x leakage")
    if not worst_res < KCL_RESIDUAL_TOL:
        raise RuntimeError(f"solved node voltages leave a KCL residual of {worst_res:.3g} x the leakage")
    sv = gate_ml(spice, corners, nodes="spice")  # same models at the SPICE node voltages, for the comparison
    df["leak_ml_spicev"], df["leak_ml_spicev_naive"] = sv["leak_ml"], sv["leak_ml_naive"]
    df["err_pct"] = rel_err_pct(df["leak_ml"], df["leak_spice"])
    df["err_spicev_pct"] = rel_err_pct(df["leak_ml_spicev"], df["leak_spice"])

    if not args.no_oracle:
        t0 = time.time()
        orc = gate_ml(spice, corners, predictor=spice_predictor, nodes="spice")
        df["leak_oracle"], df["leak_oracle_naive"] = orc["leak_ml"], orc["leak_ml_naive"]
        df["err_oracle_pct"] = rel_err_pct(df["leak_oracle"], df["leak_spice"])
        df["err_oracle_naive_pct"] = rel_err_pct(df["leak_oracle_naive"], df["leak_spice"])
        worst = df["err_oracle_pct"].abs().max()
        print(f"oracle composition check: max |err| {worst:.2e}% with the kcl sum, "
              f"{df['err_oracle_naive_pct'].abs().max():.2e}% with the naive sum ({time.time() - t0:.1f}s)")
        if not worst < ORACLE_TOL_PCT:
            raise RuntimeError(f"composition with single-FET SPICE is off by {worst:.3g}% (> {ORACLE_TOL_PCT}%): "
                               "a gate definition or the leakage bookkeeping is wrong")

    if df[["leak_ml", "leak_ml_naive", "leak_ml_spicev"]].isna().any().any():
        raise RuntimeError("NaN in ML leakage")
    df.to_csv(REPO_ROOT / "data" / "gate_ml.csv", index=False, float_format="%.12g")

    table = results_table(df)
    tab_dir, fig_dir = REPO_ROOT / "results" / "tables", REPO_ROOT / "results" / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(tab_dir / "gate_results.csv", index=False, float_format="%.5g")
    nodes = node_voltage_table(df)
    nodes.to_csv(tab_dir / "gate_node_voltages.csv", index=False, float_format="%.6g")
    parity_plot(df, fig_dir / "gate_parity")

    with pd.option_context("display.width", 220, "display.float_format", "{:.3g}".format):
        print(table.to_string(index=False))
    per_case = table[table["gate"] != "all"]
    e = df["err_pct"].abs()
    print(f"\nall {len(df)} runs: mean |err| {e.mean():.3f}% -> accuracy {100 - e.mean():.2f}%, "
          f"median {e.median():.3f}%, p95 {np.percentile(e, 95):.2f}%, max {e.max():.2f}%")
    print(f"mean of the 18 per-case median errors {per_case['med_err_pct'].mean():.3f}%, "
          f"worst per-case p95 {per_case['p95_err_pct'].max():.2f}% "
          f"(at SPICE node voltages: {per_case['spicev_med_err_pct'].mean():.3f}%, "
          f"{per_case['spicev_p95_err_pct'].max():.2f}%)")
    print(f"node voltages ML vs SPICE: outputs max |diff| "
          f"{nodes[nodes.net.isin(['out', 'nand_out', 'nor_out'])]['absdiff_max'].max():.1e} V, "
          f"stack nodes x/y max |diff| {nodes[nodes.net.isin(['x', 'y'])]['absdiff_max'].max():.1e} V")


if __name__ == "__main__":
    main()
