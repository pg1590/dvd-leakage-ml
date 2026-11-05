"""Part A step 1: generate the four single-transistor datasets.

    python scripts/01_gen_transistor_data.py                 # all 4 cases, n from config.yaml
    python scripts/01_gen_transistor_data.py --n 200 --cases nmos_on --out data/debug

Writes <out>/<case>.csv with the spec's columns and one example netlist per case to netlists/transistor/.
Failed ngspice runs are replaced by fresh samples, so each CSV always has exactly n rows.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakml import REPO_ROOT, load_config  # noqa: E402
from leakml.fet_sim import fet_netlist, simulate_case  # noqa: E402
from leakml.sampling import sample_transistor_case  # noqa: E402


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=cfg["transistor_data"]["n_samples"])
    ap.add_argument("--cases", nargs="+", default=cfg["transistor_data"]["cases"])
    ap.add_argument("--out", default=str(REPO_ROOT / "data"))
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nl_dir = REPO_ROOT / "netlists" / "transistor"
    nl_dir.mkdir(parents=True, exist_ok=True)

    for i, case in enumerate(cfg["transistor_data"]["cases"]):
        if case not in args.cases:
            continue
        rng = np.random.default_rng(cfg["seeds"]["transistor_data"] + i)
        t0 = time.time()
        parts, have, failed = [], 0, 0
        while have < args.n:
            need = args.n - have
            df = simulate_case(case, sample_transistor_case(case, need, rng, cfg), args.jobs)
            ok = df.dropna()
            failed += len(df) - len(ok)
            parts.append(ok)
            have += len(ok)
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(out / f"{case}.csv", index=False, float_format="%.10g")
        (nl_dir / f"{case}.cir").write_text(fet_netlist(case, df.iloc[0].to_dict()))
        print(f"{case}: {len(df)} rows, {failed} failed runs replaced, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
