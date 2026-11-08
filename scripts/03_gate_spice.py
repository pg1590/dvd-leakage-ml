"""Part B steps 1-2: the 200 corners and the gate-level SPICE reference (18 gate/input cases x 200 corners).

    python scripts/03_gate_spice.py                       # 200 corners from config.yaml
    python scripts/03_gate_spice.py --n-corners 5 --out data/debug

Writes
    <out>/corners.csv        the Part B/C corners (also used by Part C: same corners everywhere)
    <out>/gate_spice.csv     one row per (gate, inputs, corner): node voltages, source currents, SPICE leakage
    netlists/gates/<gate>.cir                 example netlist per gate (corner 0, all inputs 0)
    results/tables/gate_spice_summary.csv     per-case summary of the SPICE reference

These results are for evaluation only. Never use them for training.

gate_spice.csv columns:
    gate, inputs ('01' = A=0, B=1), a, b, corner, vdd, temp, out_logic (expected output bit)
    v_out, v_x, v_y, v_nand_out, v_nor_out   SPICE node voltages (NaN where the gate has no such node)
    isrc_vdd, isrc_a, isrc_b   current each source pushes INTO the circuit (= -I(V) as ngspice reports it)
    leak_spice                 isrc_vdd + isrc of every input at logic 1 (TA definition, docs/decisions.md)
    v_out_err                  v_out - out_logic * vdd
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakml import REPO_ROOT, load_config  # noqa: E402
from leakml.gates import GATE_ORDER, GATES, bits_str, cases, gate_netlist, gate_probes, simulate_gates  # noqa: E402
from leakml.sampling import sample_corners  # noqa: E402

# A gate output must sit at its logic level. Gate outputs here settle within ~1e-4 V of 0 or VDD; anything
# further off means a wrong netlist.
V_OUT_TOL = 1e-3


def retry_failures(df: pd.DataFrame, corners: pd.DataFrame) -> pd.DataFrame:
    """Re-run failed rows once (one at a time). Corners are fixed, so failures cannot be replaced by new samples."""
    bad = df["leak_spice"].isna()
    if not bad.any():
        return df
    print(f"retrying {bad.sum()} failed runs")
    for i in df.index[bad]:
        r = df.loc[i]
        bits = tuple(int(r[k]) for k in GATES[r["gate"]].inputs)
        redo = simulate_gates(corners[corners["corner"] == r["corner"]], [(r["gate"], bits)], n_jobs=1)
        df.loc[i] = redo.iloc[0]
    if df["leak_spice"].isna().any():
        raise RuntimeError(f"ngspice still failed for:\n{df[df['leak_spice'].isna()][['gate', 'inputs', 'corner']]}")
    return df


def check(df: pd.DataFrame, n_corners: int) -> None:
    """Sanity checks on the SPICE reference. Raises (not assert, so they also run under python -O)."""
    expected = len(cases()) * n_corners
    if len(df) != expected:
        raise RuntimeError(f"expected {expected} gate runs, got {len(df)}")
    bad = df[~(df["leak_spice"] > 0)]
    if len(bad):
        raise RuntimeError(f"non-positive or missing leakage in {len(bad)} runs:\n{bad[['gate', 'inputs', 'corner']]}")
    worst = df["v_out_err"].abs().max()
    if not worst < V_OUT_TOL:
        raise RuntimeError(f"an output is {worst:.3g} V away from its logic level (limit {V_OUT_TOL} V)")


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (gate, inputs), in the spec's case order. Plain loop: works on every pandas >= 2.0."""
    rows = []
    for gname, bits in cases():
        g = df[(df["gate"] == gname) & (df["inputs"] == bits_str(bits))]
        stack = g["v_x"].where(g["v_x"].notna(), g["v_y"])  # stack node x (NAND) or y (NOR); none in INV
        rows.append({
            "gate": gname,
            "inputs": bits_str(bits),
            "n": len(g),
            "leak_median": g["leak_spice"].median(),
            "leak_min": g["leak_spice"].min(),
            "leak_max": g["leak_spice"].max(),
            "vdd_rail_share_median": (g["isrc_vdd"] / g["leak_spice"]).median(),
            "v_stack_node_median": stack.median() if stack.notna().any() else float("nan"),
            "v_out_err_absmax": g["v_out_err"].abs().max(),
        })
    return pd.DataFrame(rows)


def write_example_netlists(corners: pd.DataFrame) -> None:
    nl_dir = REPO_ROOT / "netlists" / "gates"
    nl_dir.mkdir(parents=True, exist_ok=True)
    c0 = corners.iloc[0].to_dict()
    for name in GATE_ORDER:
        gate = GATES[name]
        bits = (0,) * len(gate.inputs)
        header = (f"* Example: corner 0, all inputs 0. Probes read by scripts/03_gate_spice.py: "
                  f"{' '.join(gate_probes(gate))}\n"
                  f"* Leakage = -I(Vdd) - sum(I(Vin) for inputs at logic 1)\n")
        (nl_dir / f"{name}.cir").write_text(header + gate_netlist(gate, bits, c0))


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-corners", type=int, default=cfg["n_corners"])
    ap.add_argument("--out", default=str(REPO_ROOT / "data"))
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    corners = pd.DataFrame(sample_corners(args.n_corners, cfg["seeds"]["corners"], cfg))
    corners.to_csv(out / "corners.csv", index=False, float_format="%.12g")

    t0 = time.time()
    df = simulate_gates(corners, n_jobs=args.jobs)
    df = retry_failures(df, corners)
    check(df, args.n_corners)
    df.to_csv(out / "gate_spice.csv", index=False, float_format="%.12g")
    print(f"{len(df)} gate runs ({len(cases())} cases x {args.n_corners} corners) in {time.time() - t0:.1f}s")

    summ = summary(df)
    # Debug runs (--out elsewhere) must not overwrite the committed netlists and tables.
    if out.resolve() == (REPO_ROOT / "data").resolve():
        write_example_netlists(corners)
        tab_dir = REPO_ROOT / "results" / "tables"
        tab_dir.mkdir(parents=True, exist_ok=True)
        summ.to_csv(tab_dir / "gate_spice_summary.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
