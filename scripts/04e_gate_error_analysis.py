"""Part B error analysis: where the gate-leakage errors are largest, and why.

    python scripts/04e_gate_error_analysis.py      # needs data/gate_ml.csv (04d); ~2.5 min (single-FET SPICE)

Two questions (report section "Error analysis"):

1. WHERE: how the final ML error (err_pct of data/gate_ml.csv, ML-solved node voltages) depends on the gate, the input
   combination and the corner (temperature, VDD, NMOS/PMOS vth0, toxe, ...): rank correlations, binned medians, and the
   worst runs.

2. WHY: which transistor model and which current the error comes from. At the SPICE node voltages every transistor's
   currents are predicted twice, by the Part A models and by single-transistor SPICE (exact: the composition check
   shows single-FET SPICE reproduces the gate SPICE leakage to 1e-6 %). The kcl sum is linear in the currents
   (`leakml.gate_ml.kcl_coefficients`), so the gate error splits exactly into one term per (Part A case, current):
       err = sum over fets, k of coef * (I_ml - I_spice) / leak_spice
   The same weights applied to the SPICE currents give the leakage mechanism shares (gate-oxide tunnelling = ig terms,
   body/junction = ib, channel = id/is). This decomposes the error at SPICE node voltages (leak_ml_spicev); that error
   differs from the final one by 0.001 percentage points on average (04d), so the attribution carries over.

Writes
    data/gate_error_decomposition.csv          per run: leakage share and error contribution (% of leak_spice) of every
                                               (Part A case, mechanism)
    results/tables/gate_error_vs_corner.csv    Spearman rho of signed and |error| with each corner parameter, for all
                                               runs, per gate, and for the ON transistors' gate current (relative Ig
                                               error of NMOS ON / PMOS ON at the gates' operating points)
    results/tables/gate_error_by_bin.csv       median / p95 error in bins of temperature, VDD, NMOS and PMOS vth0
    results/tables/gate_error_breakdown.csv    per case and overall: leakage share and error contribution by
                                               (Part A case, mechanism)
    results/tables/gate_worst_runs.csv         the 20 largest |errors| with their corner and dominant error source
    results/figures/gate_error_vs_corner.png/.pdf
    results/figures/gate_error_breakdown.png/.pdf
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakml import REPO_ROOT  # noqa: E402
from leakml.gate_ml import (compose, fet_cases, fet_currents, kcl_coefficients, load_corners,  # noqa: E402
                            load_gate_ml, ml_predictor, spice_predictor, spice_voltages)
from leakml.gates import GATE_ORDER, GATES, bits_str, cases, load_gate_spice  # noqa: E402

CORNER_PARAMS = ["temp", "vdd", "n_vth0", "p_vth0", "n_toxe", "p_toxe", "n_ndep", "p_ndep", "n_u0", "p_u0",
                 "n_xj", "p_xj"]
MECH = {"ig": "gate", "ib": "body", "id": "channel", "is": "channel"}
MECH_LABEL = {"gate": "gate-oxide tunnelling (Ig)", "body": "body / junction (Ib)",
              "channel": "channel: subthreshold (Id, Is)"}
CASE_LABEL = {"nmos_on": "NMOS ON", "nmos_off": "NMOS OFF", "pmos_on": "PMOS ON", "pmos_off": "PMOS OFF"}
SOURCES = [(c, m) for c in CASE_LABEL for m in MECH_LABEL]

POINT = "#2a78d6"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d9d8d3"
MECH_COLOR = {"gate": "#2a78d6", "body": "#eb6834", "channel": "#1baf7a"}  # categorical slots 1-3


def decompose(spice: pd.DataFrame, corners: pd.DataFrame) -> pd.DataFrame:
    """Per run: leakage share and error contribution (both / leak_spice, in %) of every (Part A case, mechanism)."""
    parts = []
    for (gname, inputs), runs in spice.groupby(["gate", "inputs"], sort=False):
        gate, bits = GATES[gname], tuple(int(ch) for ch in inputs)
        V = spice_voltages(gate, bits, runs)
        I_ml = fet_currents(gate, V, runs, corners, ml_predictor)
        I_sp = fet_currents(gate, V, runs, corners, spice_predictor)
        coef = kcl_coefficients(gate, bits, V)
        case_of = fet_cases(gate, bits)
        ref = runs["leak_spice"].to_numpy()
        out = {f"share_{c}_{m}": np.zeros(len(runs)) for c, m in SOURCES}
        out.update({f"err_{c}_{m}": np.zeros(len(runs)) for c, m in SOURCES})
        for f in gate.fets:
            c = case_of[f.name]
            for k in ("id", "ig", "is", "ib"):
                w = coef[f.name][k]
                out[f"share_{c}_{MECH[k]}"] += w * I_sp[f.name][k] / ref * 100
                out[f"err_{c}_{MECH[k]}"] += w * (I_ml[f.name][k] - I_sp[f.name][k]) / ref * 100
        # the decomposition must add up to the two sums it splits
        ml_sum = compose(gate, bits, V, I_ml, "kcl")
        sp_sum = compose(gate, bits, V, I_sp, "kcl")
        tot_err = sum(out[f"err_{c}_{m}"] for c, m in SOURCES)
        tot_share = sum(out[f"share_{c}_{m}"] for c, m in SOURCES)
        if not (np.allclose(tot_err, (ml_sum - sp_sum) / ref * 100, atol=1e-9)
                and np.allclose(tot_share, sp_sum / ref * 100, atol=1e-6)):
            raise RuntimeError(f"{gname} {inputs}: decomposition does not add up")
        part = runs[["gate", "inputs", "corner"]].copy()
        for key, val in out.items():
            part[key] = val
        parts.append(part)
    return pd.concat(parts).loc[spice.index]


def on_ig_errors(df: pd.DataFrame, dec: pd.DataFrame) -> dict:
    """Relative gate-current error (%) of the ON transistors' models at the gates' operating points, per run where that
    current is part of the leakage: error contribution / leakage share of (case, 'gate')."""
    out = {}
    for case in ("nmos_on", "pmos_on"):
        share, err = dec[f"share_{case}_gate"], dec[f"err_{case}_gate"]
        m = share.abs() > 1.0  # the ON device's gate current is at least 1% of the gate leakage
        d = df.loc[m].copy()
        d["err_pct"] = err[m] / share[m] * 100
        out[f"{case}_ig"] = d
    return out


def corner_correlations(df: pd.DataFrame, ig: dict) -> pd.DataFrame:
    rows = []
    groups = [("all", df)] + [(g, df[df["gate"] == g]) for g in GATE_ORDER] + list(ig.items())
    for name, d in groups:
        for p in CORNER_PARAMS:
            rho_s = spearmanr(d[p], d["err_pct"]).statistic
            rho_a = spearmanr(d[p], d["err_pct"].abs()).statistic
            rows.append({"group": name, "param": p, "rho_signed_err": rho_s, "rho_abs_err": rho_a, "n": len(d)})
    return pd.DataFrame(rows)


def binned(df: pd.DataFrame, group: str = "all") -> pd.DataFrame:
    specs = {"temp": np.linspace(-40, 125, 6), "vdd": np.linspace(0.81, 0.99, 4),
             "n_vth0": np.linspace(0.9, 1.1, 5) * 0.68191, "p_vth0": -np.linspace(0.9, 1.1, 5) * 0.6862}
    rows = []
    for p, edges in specs.items():
        edges = np.sort(edges)
        idx = np.clip(np.digitize(df[p], edges) - 1, 0, len(edges) - 2)
        for b in range(len(edges) - 1):
            e = df.loc[idx == b, "err_pct"]
            rows.append({"group": group, "param": p, "lo": edges[b], "hi": edges[b + 1], "n": len(e),
                         "median_err_pct": e.median(), "median_abs_err_pct": e.abs().median(),
                         "p95_abs_err_pct": np.percentile(e.abs(), 95)})
    return pd.DataFrame(rows)


def breakdown_table(dec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [(g, bits_str(b)) for g, b in cases()] + [("all", "all")]
    for g, i in groups:
        d = dec if g == "all" else dec[(dec["gate"] == g) & (dec["inputs"] == i)]
        for c, m in SOURCES:
            share, err = d[f"share_{c}_{m}"], d[f"err_{c}_{m}"]
            if (share.abs().max() == 0) and (err.abs().max() == 0):
                continue
            rows.append({"gate": g, "inputs": i, "case": c, "mechanism": m,
                         "leak_share_median_pct": share.median(),
                         "err_contrib_median_pct": err.median(), "err_contrib_mean_abs_pct": err.abs().mean()})
    return pd.DataFrame(rows)


def worst_runs(df: pd.DataFrame, dec: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    w = df.reindex(df["err_pct"].abs().sort_values(ascending=False).index[:n])
    errs = dec.loc[w.index, [f"err_{c}_{m}" for c, m in SOURCES]]
    dom = errs.abs().idxmax(axis=1).str.replace("err_", "", n=1)
    out = w[["gate", "inputs", "corner", "temp", "vdd", "n_vth0", "p_vth0", "leak_spice", "leak_ml", "err_pct",
             "err_spicev_pct"]].copy()
    out["dominant_error_source"] = dom.values
    out["dominant_error_pct"] = [errs.loc[i, f"err_{s}"] for i, s in zip(errs.index, dom)]
    return out


def _style(ax):
    ax.grid(color=GRID, lw=0.5)
    ax.tick_params(colors=INK_2, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)


def plot_vs_corner(df: pd.DataFrame, path: Path) -> None:
    specs = [("temp", "Temperature (°C)"), ("vdd", "VDD (V)"), ("n_vth0", "NMOS vth0 (V)"),
             ("p_vth0", "PMOS vth0 (V)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for ax, (p, label) in zip(axes.flat, specs):
        x, y = df[p].to_numpy(), df["err_pct"].to_numpy()
        ax.axhline(0, color=INK_2, lw=0.8, zorder=1)
        ax.scatter(x, y, s=5, color=POINT, alpha=0.25, linewidths=0, rasterized=True, zorder=2)
        edges = np.quantile(x, np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(x, edges) - 1, 0, 9)
        cx = [x[idx == b].mean() for b in range(10)]
        ax.plot(cx, [np.median(y[idx == b]) for b in range(10)], color=INK, lw=2, zorder=3, label="median")
        ax.plot(cx, [np.percentile(y[idx == b], 95) for b in range(10)], color=INK_2, lw=1, ls="--", zorder=3,
                label="5th / 95th percentile")
        ax.plot(cx, [np.percentile(y[idx == b], 5) for b in range(10)], color=INK_2, lw=1, ls="--", zorder=3)
        rho = spearmanr(x, np.abs(y)).statistic
        ax.set_title(f"{label}   (Spearman ρ with |error|: {rho:+.2f})", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel(label, fontsize=9, color=INK_2)
        _style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("ML − SPICE gate leakage (%)", fontsize=9, color=INK_2)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Part B: gate-leakage error vs corner, all 3,600 runs (binned in deciles)", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def plot_breakdown(dec: pd.DataFrame, path: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [1.15, 1]})
    # left: leakage mechanism share per case (median over corners, by mechanism summed over Part A cases)
    labels, shares = [], {m: [] for m in MECH_LABEL}
    for g, b in cases():
        d = dec[(dec["gate"] == g) & (dec["inputs"] == bits_str(b))]
        labels.append(f"{g.upper()} {bits_str(b)}")
        tot = {m: sum(d[f"share_{c}_{m}"] for c in CASE_LABEL) for m in MECH_LABEL}
        s = sum(tot.values())
        for m in MECH_LABEL:
            shares[m].append((tot[m] / s * 100).median())
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    for m in MECH_LABEL:
        a1.barh(y, shares[m], left=left, color=MECH_COLOR[m], height=0.72, label=MECH_LABEL[m],
                edgecolor="white", linewidth=1)
        left += np.array(shares[m])
    a1.set_yticks(y, labels, fontsize=8, color=INK)
    a1.set_xlim(0, 100)
    a1.set_xlabel("share of the gate leakage (%, median over 200 corners)", fontsize=9, color=INK_2)
    a1.set_title("What the leakage is made of", fontsize=10, color=INK, loc="left")
    a1.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    _style(a1)
    a1.grid(False)
    # right: size (mean |contribution|) and bias (mean contribution) of every non-negligible error source
    stats = {f"{CASE_LABEL[c]} · {MECH_LABEL[m].split(' (')[0]}": (dec[f"err_{c}_{m}"].abs().mean(),
                                                                  dec[f"err_{c}_{m}"].mean())
             for c, m in SOURCES}
    items = sorted([(k, v) for k, v in stats.items() if v[0] >= 0.005], key=lambda kv: kv[1][0])
    yy = np.arange(len(items))
    a2.barh(yy, [v[0] for _, v in items], color=POINT, height=0.55)
    a2.set_yticks(yy, [k for k, _ in items], fontsize=8, color=INK)
    for yi, (_, (size, bias)) in zip(yy, items):
        a2.text(size, yi, f"  {size:.3f}  (mean {bias:+.3f})", va="center", ha="left", fontsize=8, color=INK)
    a2.set_xlim(0, max(v[0] for _, v in items) * 1.9)
    a2.set_xlabel("mean |contribution| to the gate error (percentage points)\n"
                  "in brackets: signed mean, i.e. the bias it adds", fontsize=8.5, color=INK_2)
    a2.set_title("Where the error comes from (all runs)", fontsize=10, color=INK, loc="left")
    _style(a2)
    fig.suptitle("Part B: leakage mechanisms and error sources (transistor models vs single-FET SPICE at the gates' "
                 "operating points)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def main():
    spice, corners, ml = load_gate_spice(), load_corners(), load_gate_ml()
    key = ["gate", "inputs", "corner"]
    if not (ml[key].equals(spice[key])):
        raise RuntimeError("data/gate_ml.csv does not match data/gate_spice.csv row for row: re-run 04d")
    df = ml.join(corners[CORNER_PARAMS[2:]], on="corner")

    t0 = time.time()
    dec = decompose(spice, corners)
    print(f"error decomposition (models vs single-FET SPICE at SPICE node voltages): {time.time() - t0:.1f}s")

    tab_dir, fig_dir = REPO_ROOT / "results" / "tables", REPO_ROOT / "results" / "figures"
    dec.to_csv(REPO_ROOT / "data" / "gate_error_decomposition.csv", index=False, float_format="%.6g")
    ig = on_ig_errors(df, dec)
    corr = corner_correlations(df, ig)
    bins = pd.concat([binned(df)] + [binned(d, name) for name, d in ig.items()], ignore_index=True)
    brk = breakdown_table(dec)
    worst = worst_runs(df, dec)
    corr.to_csv(tab_dir / "gate_error_vs_corner.csv", index=False, float_format="%.4g")
    bins.to_csv(tab_dir / "gate_error_by_bin.csv", index=False, float_format="%.4g")
    brk.to_csv(tab_dir / "gate_error_breakdown.csv", index=False, float_format="%.4g")
    worst.to_csv(tab_dir / "gate_worst_runs.csv", index=False, float_format="%.5g")
    plot_vs_corner(df, fig_dir / "gate_error_vs_corner")
    plot_breakdown(dec, fig_dir / "gate_error_breakdown")

    pd.set_option("display.width", 220)
    fmt = "{:.3g}".format
    for grp in ("all", "nmos_on_ig", "pmos_on_ig"):
        print(f"\nSpearman rho, {grp} (top 6 by |rho| with |error|):")
        print(corr[corr.group == grp].sort_values("rho_abs_err", key=abs, ascending=False).head(6)
              .to_string(index=False, float_format=fmt))
    for name, d in ig.items():
        e = d["err_pct"]
        print(f"{name}: n={len(d)} median {e.median():+.3f}%  median|e| {e.abs().median():.3f}%  "
              f"p95|e| {np.percentile(e.abs(), 95):.2f}%")
    print("\nby bin:")
    print(bins.to_string(index=False, float_format=fmt))
    print("\noverall error sources (all runs):")
    print(brk[brk.gate == "all"].sort_values("err_contrib_mean_abs_pct", ascending=False)
          .to_string(index=False, float_format=fmt))
    print("\nworst runs:")
    print(worst.to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
