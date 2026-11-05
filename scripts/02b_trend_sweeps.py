"""Report-quality trend plots from controlled single-transistor SPICE sweeps.

    python scripts/02b_trend_sweeps.py

02_data_check.py plots the random dataset itself, where W, VDD, Vd, Vs and every other process parameter vary
at once and blur each trend. Here everything is held at nominal except the swept variable, with three curves
for a second variable:

  1. OFF current vs temperature, curves = vth0 at -10% / nominal / +10%
  2. OFF current vs |vth0|,      curves = temperature -40 / 27 / 125 degC
  3. Gate current vs toxe,       curves = VDD 0.81 / 0.90 / 0.99 V

Bias: OFF = full VDD across drain-source (NMOS Vd=VDD, Vs=0; PMOS Vs=VDD, Vd=0), gate off, body at its rail.
Gate current uses the ON bias with Vd=Vs at the opposite rail to the gate (largest gate-oxide field).
W = 2*Lmin. Writes results/figures/report_trend_*.png and .pdf, and results/tables/trend_sweeps.csv.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakml import REPO_ROOT, load_config  # noqa: E402
from leakml.fet_sim import PROBES, fet_netlist  # noqa: E402
from leakml.modelcard import nominal_params  # noqa: E402
from leakml.spice import into_device, run_many  # noqa: E402

# Ordinal blue ramp (light -> dark = low -> high value of the curve parameter); ink and chrome colours.
RAMP = ["#6da7ec", "#2a78d6", "#104281"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 11,
    "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.bbox": "tight",
})


def bias(case: str, vdd: float) -> dict:
    """Terminal voltages for each sweep bias."""
    return {
        "nmos_off": dict(vd=vdd, vs=0.0, vg=0.0, vb=0.0),
        "pmos_off": dict(vd=0.0, vs=vdd, vg=vdd, vb=vdd),
        "nmos_on": dict(vd=0.0, vs=0.0, vg=vdd, vb=0.0),
        "pmos_on": dict(vd=vdd, vs=vdd, vg=0.0, vb=vdd),
    }[case]


def simulate(rows: list[dict]) -> pd.DataFrame:
    res = run_many([fet_netlist(r["case"], r) for r in rows], PROBES)
    df = pd.DataFrame(rows)
    for col, p in zip(("id", "ig", "is", "ib"), PROBES):
        df[col] = [into_device(r[p]) if r else np.nan for r in res]
    return df


def build_rows(cfg: dict) -> list[dict]:
    vdd0, lmin = cfg["vdd_nominal"], cfg["lmin"]
    w = 2 * lmin
    scale = np.array([0.9, 1.0, 1.1])
    rows = []
    for dev in ("nmos", "pmos"):
        nom = nominal_params(dev)
        off, on = f"{dev}_off", f"{dev}_on"
        # 1) OFF current vs temperature, curves = vth0 scale
        for k in scale:
            for t in np.linspace(-40, 125, 34):
                rows.append(dict(sweep="off_vs_temp", case=off, curve=k, x=t, temp=t, vdd=vdd0, w=w,
                                 **bias(off, vdd0), **{**nom, "vth0": nom["vth0"] * k}))
        # 2) OFF current vs vth0, curves = temperature
        for t in (-40.0, 27.0, 125.0):
            for k in np.linspace(0.9, 1.1, 21):
                rows.append(dict(sweep="off_vs_vth0", case=off, curve=t, x=abs(nom["vth0"]) * k, temp=t,
                                 vdd=vdd0, w=w, **bias(off, vdd0), **{**nom, "vth0": nom["vth0"] * k}))
        # 3) Gate current vs toxe, curves = VDD
        for v in (0.81, 0.90, 0.99):
            for k in np.linspace(0.9, 1.1, 21):
                rows.append(dict(sweep="ig_vs_toxe", case=on, curve=v, x=nom["toxe"] * k * 1e9, temp=27.0,
                                 vdd=v, w=w, **bias(on, v), **{**nom, "toxe": nom["toxe"] * k}))
    return rows


def end_labels(ax, ends: list[tuple[float, float, str]], min_gap: float = 0.07):
    """Direct labels at line ends, pushed apart vertically (in log10 units, as a fraction of the axis
    range) so they never overlap."""
    lo, hi = np.log10(ax.get_ylim())
    gap = min_gap * (hi - lo)
    ends = sorted(ends, key=lambda e: e[1])
    pos = [np.log10(e[1]) for e in ends]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    for (x, _, text), p in zip(ends, pos):
        ax.annotate(text, (x, 10 ** p), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK2, annotation_clip=False)


def panel(ax, d: pd.DataFrame, ycol: str, labels: dict, xlabel: str, ylabel: str, title: str):
    ends = []
    for color, (curve, g) in zip(RAMP, d.groupby("curve", sort=True)):
        g = g.sort_values("x")
        y = g[ycol].abs()
        ax.plot(g.x, y, color=color, lw=2, label=labels[curve])
        ends.append((g.x.iloc[-1], y.iloc[-1], labels[curve]))
    ax.set_yscale("log")
    end_labels(ax, ends)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(which="minor", alpha=0.35)
    ax.margins(x=0.02)


def figure(df, sweep, ycol, labels, xlabel, ylabel, title_fmt, legend_title, name, note):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"wspace": 0.42})
    for ax, dev in zip(axes, ("nmos", "pmos")):
        d = df[(df.sweep == sweep) & (df.case.str.startswith(dev))]
        panel(ax, d, ycol, labels, xlabel, ylabel, title_fmt.format(dev=dev.upper()))
        ax.set_xlim(right=d.x.max() + 0.17 * (d.x.max() - d.x.min()))  # room for end labels
    axes[1].legend(title=legend_title, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5,
                   title_fontsize=8.5)
    fig.text(0.0, -0.03, note, fontsize=8, color=MUTED, ha="left")
    out = REPO_ROOT / "results" / "figures"
    fig.savefig(out / f"{name}.png", dpi=200)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def main():
    cfg = load_config()
    (REPO_ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    df = simulate(build_rows(cfg))
    if df[["id", "ig", "is", "ib"]].isna().any().any():
        raise RuntimeError("some sweep points failed to simulate")
    df.to_csv(REPO_ROOT / "results" / "tables" / "trend_sweeps.csv", index=False, float_format="%.6g")

    common = f"W = 2·Lmin = {2 * cfg['lmin'] * 1e9:.0f} nm, other process parameters nominal"
    figure(df, "off_vs_temp", "id", {0.9: "vth0 −10%", 1.0: "vth0 nominal", 1.1: "vth0 +10%"},
           "Temperature (°C)", "OFF drain current |Id| (A)", "{dev} OFF: leakage vs temperature",
           "Threshold", "report_trend_off_current_vs_temp",
           f"Vgs = 0, |Vds| = VDD = {cfg['vdd_nominal']} V, {common}.")
    figure(df, "off_vs_vth0", "id", {-40.0: "−40 °C", 27.0: "27 °C", 125.0: "125 °C"},
           "|vth0| (V)", "OFF drain current |Id| (A)", "{dev} OFF: leakage vs threshold voltage",
           "Temperature", "report_trend_off_current_vs_vth0",
           f"Vgs = 0, |Vds| = VDD = {cfg['vdd_nominal']} V, {common}. vth0 swept ±10% of nominal.")
    figure(df, "ig_vs_toxe", "ig", {0.81: "VDD 0.81 V", 0.90: "VDD 0.90 V", 0.99: "VDD 0.99 V"},
           "Oxide thickness toxe (nm)", "Gate current |Ig| (A)", "{dev} ON: gate leakage vs oxide thickness",
           "Supply", "report_trend_gate_current_vs_toxe",
           f"|Vgs| = |Vgd| = VDD, 27 °C, {common}. toxe swept ±10% of nominal.")

    # Headline numbers for the report text
    for dev in ("nmos", "pmos"):
        t = df[(df.sweep == "off_vs_temp") & (df.case == f"{dev}_off") & (df.curve == 1.0)].sort_values("x")
        v = df[(df.sweep == "off_vs_vth0") & (df.case == f"{dev}_off") & (df.curve == 27.0)].sort_values("x")
        g = df[(df.sweep == "ig_vs_toxe") & (df.case == f"{dev}_on") & (df.curve == 0.90)].sort_values("x")
        print(f"{dev}: Ioff x{t.id.abs().iloc[-1] / t.id.abs().iloc[0]:.0f} from -40 to 125 C; "
              f"Ioff x{v.id.abs().iloc[0] / v.id.abs().iloc[-1]:.1f} for vth0 -10% -> +10% at 27 C; "
              f"Ig x{g.ig.abs().iloc[0] / g.ig.abs().iloc[-1]:.1f} for toxe -10% -> +10%")


if __name__ == "__main__":
    main()
