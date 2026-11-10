"""Part C: hierarchical ML leakage of the 3-bit CLA vs the CLA SPICE reference (deliverable 8).

    python scripts/05b_cla_ml.py

ML side: logic-simulate each vector, look up every gate's ML leakage (Part B gate model, leakml.gate_ml.gate_leakage
values: transistor models at ML-solved node voltages, ideal 0/VDD inputs) at the same corner, and sum the 39 gates.
Nothing from the CLA SPICE run enters the prediction.

Error breakdown (evaluation only): the same sum with the gate SPICE leakages isolates the hierarchical-composition
(loading) error; the sum with leak_ml_spicev shows the effect of the ML node-voltage solve.

Errors are relative, in %: err = (ML - SPICE) / SPICE * 100; bias = median signed error.

Writes data/cla_ml.csv, results/tables/cla_results.csv, results/figures/cla_parity.png/.pdf.
"""
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakml import REPO_ROOT  # noqa: E402
from leakml.cla import INPUTS, check_adder, gate_inputs, vector_bits, vectors  # noqa: E402
from leakml.gate_ml import gate_leakage_lookup, load_gate_ml  # noqa: E402

POINT = "#2a78d6"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d9d8d3"

SUMS = {"leak_ml": "leak_ml", "leak_gatesum_spice": "leak_spice", "leak_ml_spicev": "leak_ml_spicev"}


def case_counts() -> tuple[pd.DataFrame, list]:
    """(vectors x gate cases) matrix: how many gates of each (gate, inputs) case the CLA has for each vector."""
    counts = {v: Counter((g, "".join(map(str, b))) for _, g, b in gate_inputs(v)) for v in vectors()}
    keys = sorted({k for c in counts.values() for k in c})
    return pd.DataFrame([[counts[v][k] for k in keys] for v in vectors()], index=vectors(), columns=keys), keys


def compose(spice: pd.DataFrame) -> pd.DataFrame:
    gml = load_gate_ml()
    counts, keys = case_counts()
    corners = np.sort(spice["corner"].unique())
    df = spice[["vector", *INPUTS, "corner", "vdd", "temp", "leak_spice"]].sort_values(["vector", "corner"])
    df = df.reset_index(drop=True)
    for out_col, src_col in SUMS.items():
        table = gate_leakage_lookup(gml, src_col).unstack("corner")
        per_case = table.loc[keys, corners].to_numpy()
        df[out_col] = (counts.to_numpy() @ per_case).ravel()
    for col in SUMS:
        df[f"err_{col.removeprefix('leak_')}_pct"] = (df[col] - df["leak_spice"]) / df["leak_spice"] * 100
    return df


def stats(g: pd.DataFrame) -> dict:
    e = g["err_ml_pct"]
    return {"n": len(g), "spice_median": g["leak_spice"].median(), "ml_median": g["leak_ml"].median(),
            "bias_pct": e.median(), "med_err_pct": e.abs().median(), "p95_err_pct": np.percentile(e.abs(), 95),
            "mean_err_pct": e.abs().mean(), "max_err_pct": e.abs().max(),
            "gatesum_med_err_pct": g["err_gatesum_spice_pct"].abs().median(),
            "gatesum_max_err_pct": g["err_gatesum_spice_pct"].abs().max(),
            "spicev_med_err_pct": g["err_ml_spicev_pct"].abs().median()}


def results_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = [{"vector": v, "inputs": "".join(str(vector_bits(v)[n]) for n in INPUTS), **stats(g)}
            for v, g in df.groupby("vector", sort=True)]
    rows.append({"vector": "all", "inputs": "all", **stats(df)})
    return pd.DataFrame(rows)


def parity_plot(df: pd.DataFrame, path: Path) -> None:
    lo = 10 ** np.floor(np.log10(min(df["leak_spice"].min(), df["leak_ml"].min())))
    hi = 10 ** np.ceil(np.log10(max(df["leak_spice"].max(), df["leak_ml"].max())))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    e = df["err_ml_pct"]

    ax.plot([lo, hi], [lo, hi], color=INK_2, lw=1.0, zorder=1)
    ax.scatter(df["leak_spice"], df["leak_ml"], s=5, color=POINT, alpha=0.25, linewidths=0, rasterized=True, zorder=2)
    ax.text(0.04, 0.96, f"n = {len(df)} (128 vectors x 200 corners)\nmedian |err| {e.abs().median():.2f}%\n"
                        f"p95 |err| {np.percentile(e.abs(), 95):.2f}%\nmax |err| {e.abs().max():.2f}%",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("SPICE CLA leakage (A)", fontsize=9, color=INK_2)
    ax.set_ylabel("ML CLA leakage (A)", fontsize=9, color=INK_2)
    ax.set_title("ML vs SPICE (line: ML = SPICE)", fontsize=10, color=INK, loc="left")

    bx.axhline(0, color=INK_2, lw=1.0, zorder=1)
    bx.scatter(df["temp"], e, s=5, color=POINT, alpha=0.25, linewidths=0, rasterized=True, zorder=2)
    bx.set_xlabel("Temperature (°C)", fontsize=9, color=INK_2)
    bx.set_ylabel("ML error (%)", fontsize=9, color=INK_2)
    bx.set_title("Signed error vs temperature", fontsize=10, color=INK, loc="left")

    for a in (ax, bx):
        a.grid(color=GRID, lw=0.5, which="major")
        a.tick_params(colors=INK_2, labelsize=8)
        for s in a.spines.values():
            s.set_color(GRID)
    fig.suptitle("Part C: 3-bit CLA leakage, hierarchical ML (39 gate models) vs full-netlist SPICE",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def main():
    check_adder()
    spice = pd.read_csv(REPO_ROOT / "data" / "cla_spice.csv")
    expected = len(vectors()) * spice["corner"].nunique()
    if len(spice) != expected or spice["leak_spice"].isna().any():
        raise RuntimeError(f"data/cla_spice.csv: expected {expected} complete rows (run scripts/05a_cla_spice.py)")

    df = compose(spice)
    if df[list(SUMS)].isna().any().any():
        raise RuntimeError("missing gate leakage for some (gate, inputs, corner); run scripts/04d_gate_ml.py")
    df.to_csv(REPO_ROOT / "data" / "cla_ml.csv", index=False, float_format="%.12g")

    tab_dir, fig_dir = REPO_ROOT / "results" / "tables", REPO_ROOT / "results" / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table = results_table(df)
    table.to_csv(tab_dir / "cla_results.csv", index=False, float_format="%.5g")
    parity_plot(df, fig_dir / "cla_parity")

    a = table.iloc[-1]
    print(f"CLA ML vs SPICE ({int(a['n'])} runs): median |err| {a['med_err_pct']:.3f}%, p95 {a['p95_err_pct']:.2f}%, "
          f"max {a['max_err_pct']:.2f}%, bias {a['bias_pct']:+.3f}%, mean accuracy {100 - a['mean_err_pct']:.2f}%")
    print(f"composition/loading only (sum of gate SPICE): median {a['gatesum_med_err_pct']:.4f}%, "
          f"max {a['gatesum_max_err_pct']:.3f}%")
    print(f"ML at SPICE gate node voltages: median {a['spicev_med_err_pct']:.3f}%")
    worst = table.iloc[:-1].sort_values("med_err_pct")
    print(f"per-vector median error: best {worst.iloc[0]['med_err_pct']:.3f}% (vector {worst.iloc[0]['vector']}), "
          f"worst {worst.iloc[-1]['med_err_pct']:.3f}% (vector {worst.iloc[-1]['vector']})")


if __name__ == "__main__":
    main()
