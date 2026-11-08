"""Part C: CLA SPICE reference, 128 vectors x the 200 Part B corners (evaluation only, never for training).

    python scripts/05a_cla_spice.py                                  # full run, ~2 h on 16 cores
    python scripts/05a_cla_spice.py --n-corners 2 --out data/debug   # quick check

Corners are read from data/corners.csv, never re-sampled. Progress is saved to <out>/cla_spice_partial.csv after
every chunk; re-running the same command resumes.

Writes <out>/cla_spice.csv, netlists/cla/cla.cir, results/tables/cla_spice_summary.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakml import REPO_ROOT, load_config  # noqa: E402
from leakml.cla import INPUTS, OUTPUTS, check_adder, cla_netlist, cla_probes, logic, simulate_cla, vectors  # noqa: E402

V_NET_TOL = 1e-3
CHUNK = 10


def retry_failures(df: pd.DataFrame, corners: pd.DataFrame) -> pd.DataFrame:
    bad = df["leak_spice"].isna()
    if not bad.any():
        return df
    print(f"retrying {bad.sum()} failed runs", flush=True)
    for i in df.index[bad]:
        r = df.loc[i]
        df.loc[i] = simulate_cla(corners[corners["corner"] == r["corner"]], [int(r["vector"])], n_jobs=1).iloc[0]
    if df["leak_spice"].isna().any():
        raise RuntimeError(f"ngspice still failed for:\n{df[df['leak_spice'].isna()][['vector', 'corner']]}")
    return df


def check(df: pd.DataFrame, n_corners: int) -> None:
    expected = len(vectors()) * n_corners
    if len(df) != expected or df.duplicated(["vector", "corner"]).any():
        raise RuntimeError(f"expected {expected} unique (vector, corner) runs, got {len(df)}")
    bad = df[~(df["leak_spice"] > 0)]
    if len(bad):
        raise RuntimeError(f"non-positive or missing leakage in {len(bad)} runs:\n{bad[['vector', 'corner']]}")
    worst = df["v_net_err_absmax"].max()
    if not worst < V_NET_TOL:
        raise RuntimeError(f"a gate output is {worst:.3g} V away from its logic level (limit {V_NET_TOL} V)")
    for v, g in df.groupby("vector"):
        val = logic(int(v))
        for n in OUTPUTS:
            if ((g[f"v_{n}"] - g["vdd"] * val[n]).abs() > V_NET_TOL).any():
                raise RuntimeError(f"vector {v}: output {n} wrong in SPICE")


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v, g in df.groupby("vector", sort=True):
        rows.append({"vector": int(v), "inputs": "".join(str(int(g.iloc[0][n])) for n in INPUTS), "n": len(g),
                     "leak_median": g["leak_spice"].median(), "leak_min": g["leak_spice"].min(),
                     "leak_max": g["leak_spice"].max(),
                     "vdd_rail_share_median": (g["isrc_vdd"] / g["leak_spice"]).median(),
                     "v_net_err_absmax": g["v_net_err_absmax"].max()})
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-corners", type=int, default=cfg["n_corners"])
    ap.add_argument("--out", default=str(REPO_ROOT / "data"))
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    official = out.resolve() == (REPO_ROOT / "data").resolve()

    check_adder()
    corners = pd.read_csv(REPO_ROOT / "data" / "corners.csv")
    if len(corners) < args.n_corners:
        raise RuntimeError(f"data/corners.csv has {len(corners)} corners, asked for {args.n_corners}")
    corners = corners.iloc[:args.n_corners]

    partial = out / "cla_spice_partial.csv"
    done = pd.read_csv(partial) if partial.exists() else pd.DataFrame()
    if len(done):
        done = done[done["corner"].isin(corners["corner"])]
    done_corners = set(done["corner"]) if len(done) else set()
    todo = corners[~corners["corner"].isin(done_corners)]
    if done_corners:
        print(f"resuming: {len(done_corners)} corners already done, {len(todo)} to go", flush=True)

    t0 = time.time()
    parts = [done] if len(done) else []
    for k in range(0, len(todo), CHUNK):
        chunk = todo.iloc[k:k + CHUNK]
        parts.append(retry_failures(simulate_cla(chunk, n_jobs=args.jobs), chunk))
        pd.concat(parts, ignore_index=True).to_csv(partial, index=False, float_format="%.12g")
        el = time.time() - t0
        eta = el / (k + len(chunk)) * (len(todo) - k - len(chunk))
        print(f"{len(done_corners) + k + len(chunk)}/{len(corners)} corners done "
              f"({el / 60:.1f} min elapsed, ~{eta / 60:.0f} min left)", flush=True)

    df = pd.concat(parts, ignore_index=True).sort_values(["corner", "vector"]).reset_index(drop=True)
    check(df, len(corners))
    df.to_csv(out / "cla_spice.csv", index=False, float_format="%.12g")
    partial.unlink(missing_ok=True)
    print(f"{len(df)} CLA runs ({len(vectors())} vectors x {len(corners)} corners) -> {out / 'cla_spice.csv'}")

    summ = summary(df)
    if official:
        nl_dir = REPO_ROOT / "netlists" / "cla"
        nl_dir.mkdir(parents=True, exist_ok=True)
        header = (f"* Example: 3-bit CLA, vector 0 (all inputs 0), corner 0. Probes: {' '.join(cla_probes())}\n"
                  f"* Leakage = -I(Vdd) - sum(I(Vin) for primary inputs at logic 1)\n")
        (nl_dir / "cla.cir").write_text(header + cla_netlist(0, corners.iloc[0].to_dict()))
        tab_dir = REPO_ROOT / "results" / "tables"
        tab_dir.mkdir(parents=True, exist_ok=True)
        summ.to_csv(tab_dir / "cla_spice_summary.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(summ.describe().to_string())


if __name__ == "__main__":
    main()
