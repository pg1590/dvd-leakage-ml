"""Part A, supplementary training data: rail-focused single-transistor samples (Aryan).

    python scripts/04a_gen_rail_data.py                     # n from config.yaml -> rail_data
    python scripts/04a_gen_rail_data.py --n 200 --cases nmos_on --out data/debug

Why: in a static CMOS gate every transistor terminal sits at a rail (0 or VDD) or within millivolts of one. With
Vd, Vs ~ U(0, VDD) the 10k datasets have only ~1% of samples within 10% of a rail on both terminals, and almost none
with both terminals within 1 mV of the same rail. Models then extrapolate exactly where Parts B and C use them
(we measured +2.6% bias of NMOS ON Ig at Vd = Vs = 0 before adding this data).

Same sampling as scripts/01_gen_transistor_data.py (leakml.sampling) except Vd and Vs: each is drawn independently
1/3 uniform in [0, VDD], 1/3 at 0 + d and 1/3 at VDD - d, with d log-uniform in [d_min, d_max] (config.yaml).
The spec allows more samples than the initial 10,000; the spec's four 10k CSVs are unchanged.

Writes <out>/<case>_rails.csv (same columns as data/<case>.csv). Failed runs are replaced by fresh samples.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakml import REPO_ROOT, load_config  # noqa: E402
from leakml.fet_sim import simulate_case  # noqa: E402
from leakml.sampling import sample_transistor_case  # noqa: E402


def rail_voltage(rng: np.random.Generator, vdd: np.ndarray, d_min: float, d_max: float) -> np.ndarray:
    n = len(vdd)
    kind = rng.integers(0, 3, n)                       # 0: uniform, 1: near 0, 2: near VDD
    d = 10 ** rng.uniform(np.log10(d_min), np.log10(d_max), n)
    u = rng.uniform(0.0, vdd)
    return np.where(kind == 0, u, np.where(kind == 1, d, vdd - d))


def sample_rail_case(case: str, n: int, rng: np.random.Generator, cfg: dict) -> dict:
    s = sample_transistor_case(case, n, rng, cfg)
    rc = cfg["rail_data"]
    s["vd"] = rail_voltage(rng, s["vdd"], rc["d_min"], rc["d_max"])
    s["vs"] = rail_voltage(rng, s["vdd"], rc["d_min"], rc["d_max"])
    return s


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=cfg["rail_data"]["n_samples"])
    ap.add_argument("--cases", nargs="+", default=cfg["transistor_data"]["cases"])
    ap.add_argument("--out", default=str(REPO_ROOT / "data"))
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for i, case in enumerate(cfg["transistor_data"]["cases"]):
        if case not in args.cases:
            continue
        rng = np.random.default_rng(cfg["seeds"]["rail_data"] + i)
        t0 = time.time()
        parts, have, failed = [], 0, 0
        while have < args.n:
            df = simulate_case(case, sample_rail_case(case, args.n - have, rng, cfg), args.jobs)
            ok = df.dropna()
            failed += len(df) - len(ok)
            parts.append(ok)
            have += len(ok)
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(out / f"{case}_rails.csv", index=False, float_format="%.10g")
        print(f"{case}_rails: {len(df)} rows, {failed} failed runs replaced, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
