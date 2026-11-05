"""Part A data check (deliverable 3): Kirchhoff check per case + three trend plots.

    python scripts/02_data_check.py [--data data]

Writes results/tables/kirchhoff_check.csv and results/figures/trend_*.png.
Trend plots use the subset with |Vd - Vs| > 0.6*VDD (a transistor blocking most of the supply, the usual
leakage condition), so the random terminal voltages do not hide the trend. The line is the binned median.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakml import REPO_ROOT, load_config  # noqa: E402

CURRENTS = ["id", "ig", "is", "ib"]


def kirchhoff(df: pd.DataFrame) -> dict:
    s = df[CURRENTS].sum(axis=1)
    rel = s.abs() / df[CURRENTS].abs().max(axis=1)
    return {"rows": len(df), "abs_sum_median": s.abs().median(), "abs_sum_max": s.abs().max(),
            "rel_sum_median": rel.median(), "rel_sum_max": rel.max()}


def binned_median(x, y, bins=15):
    edges = np.linspace(x.min(), x.max(), bins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    med = [np.median(y[idx == b]) if np.any(idx == b) else np.nan for b in range(bins)]
    return centers, np.array(med)


def trend(ax, x, y, xlabel, ylabel, title, color):
    ax.scatter(x, y, s=3, alpha=0.25, color=color, rasterized=True)
    cx, my = binned_median(np.asarray(x), np.asarray(y))
    ax.plot(cx, my, color="black", lw=2, label="binned median")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="best", fontsize=8)


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(REPO_ROOT / "data"))
    args = ap.parse_args()
    data = Path(args.data)
    fig_dir, tab_dir = REPO_ROOT / "results" / "figures", REPO_ROOT / "results" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    dfs = {c: pd.read_csv(data / f"{c}.csv") for c in cfg["transistor_data"]["cases"]}

    kc = pd.DataFrame({c: kirchhoff(df) for c, df in dfs.items()}).T
    kc.index.name = "case"
    kc.to_csv(tab_dir / "kirchhoff_check.csv", float_format="%.3e")
    print("Kirchhoff check (id+ig+is+ib):\n", kc.to_string(float_format=lambda v: f"{v:.2e}"))

    colors = {"nmos": "tab:blue", "pmos": "tab:red"}

    def blocking(df):
        return df[(df.vd - df.vs).abs() > 0.6 * df.vdd]

    # 1) OFF current vs temperature, 2) OFF current vs vth0
    for name, xcol, xlabel, scale in (("temp", "temp", "Temperature (°C)", 1.0),
                                      ("vth0", "vth0", "|vth0| (V)", None)):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, case in zip(axes, ("nmos_off", "pmos_off")):
            d = blocking(dfs[case])
            x = d[xcol] if scale else d[xcol].abs()
            trend(ax, x, d["id"].abs(), xlabel, "|Id| (A)",
                  f"{case.upper()}: OFF current vs {name}", colors[case[:4]])
        fig.tight_layout()
        fig.savefig(fig_dir / f"trend_off_current_vs_{name}.png", dpi=150)
        plt.close(fig)

    # 3) gate current vs toxe (ON cases, where gate tunnelling is largest)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, case in zip(axes, ("nmos_on", "pmos_on")):
        d = dfs[case]
        trend(ax, d["toxe"] * 1e9, d["ig"].abs(), "toxe (nm)", "|Ig| (A)",
              f"{case.upper()}: gate current vs toxe", colors[case[:4]])
    fig.tight_layout()
    fig.savefig(fig_dir / "trend_gate_current_vs_toxe.png", dpi=150)
    plt.close(fig)

    # Summary of current ranges, handy for choosing ML preprocessing
    rows = []
    for c, df in dfs.items():
        for k in CURRENTS:
            a = df[k].abs()
            rows.append({"case": c, "current": k, "abs_min": a.min(), "abs_median": a.median(),
                         "abs_max": a.max(), "frac_negative": (df[k] < 0).mean()})
    pd.DataFrame(rows).to_csv(tab_dir / "current_ranges.csv", index=False, float_format="%.3e")
    print(f"figures -> {fig_dir}, tables -> {tab_dir}")


if __name__ == "__main__":
    main()
