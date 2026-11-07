"""Part A step 2: train and compare 4 model types per case, pick the best on validation, report it on test.

    python scripts/04b_train_models.py                          # all 4 cases x 4 model types (~25 min, 16 cores)
    python scripts/04b_train_models.py --cases nmos_off --models pinn --rounds 3 --out-tag debug   # quick check
    python scripts/04b_train_models.py --no-rails               # uniform 10k data only (ablation)

Data: the spec's uniform dataset data/<case>.csv (10k) plus the rail-focused supplement data/<case>_rails.csv
(scripts/04a_gen_rail_data.py). Each is split 70/15/15 with config.yaml -> seeds.split; models train on both
training parts and early-stop on both validation parts.

Selection (per case): lowest median relative error pooled over id, ig, is, ib on the UNIFORM validation set (the
spec's data), ties broken by the 95th percentile. Rail-set metrics are reported alongside.

Writes
    results/tables/model_comparison.csv          case x model x current x set (uniform/rails): R^2, median, p95 (val)
    results/tables/model_comparison_summary.csv  the spec's 4 x 4 table: uniform validation set, pooled currents
    results/tables/final_models_test.csv         chosen model per case: test metrics per current, both sets
    results/figures/parity_<case>.png            predicted vs SPICE on the test sets, one panel per current
    models/ml/<case>.joblib                       the four saved models (load with leakml.predict)
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

THREADS_PER_CASE = 4
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS_PER_CASE))  # 4 cases in parallel x 4 threads; avoids oversubscription

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from leakml import REPO_ROOT, load_config  # noqa: E402
from leakml.transistor_ml import CASES, CURRENTS, MODEL_TYPES, metrics, split_indices  # noqa: E402

MODEL_ORDER = ["poly", "xgb", "mlp", "pinn"]
MODEL_LABEL = {"poly": "Polynomial ridge (deg 3)", "xgb": "XGBoost", "mlp": "Plain MLP",
               "pinn": "Physics-structured MLP"}


def build(name: str, rounds: int | None):
    if name in ("mlp", "pinn") and rounds:
        return MODEL_TYPES[name](rounds=rounds)
    return MODEL_TYPES[name]()


def load_splits(case: str, rails: bool) -> dict:
    """{'uniform': (train, val, test) DataFrames, 'rails': (...)} with the fixed-seed 70/15/15 split each."""
    out = {}
    sets = [("uniform", f"{case}.csv")] + ([("rails", f"{case}_rails.csv")] if rails else [])
    for tag, fname in sets:
        path = REPO_ROOT / "data" / fname
        if not path.exists():
            raise FileNotFoundError(f"{path} missing (run scripts/04a_gen_rail_data.py, or use --no-rails)")
        df = pd.read_csv(path)
        out[tag] = tuple(df.iloc[i].reset_index(drop=True) for i in split_indices(len(df)))
    return out


def run_case(case: str, models: list, rounds: int | None, rails: bool) -> dict:
    torch.set_num_threads(THREADS_PER_CASE)
    sp = load_splits(case, rails)
    d_tr = pd.concat([s[0] for s in sp.values()], ignore_index=True)
    d_va = pd.concat([s[1] for s in sp.values()], ignore_index=True)
    rows, fitted = [], {}
    for name in models:
        t0 = time.time()
        m = build(name, rounds).fit(d_tr, d_va)
        secs = time.time() - t0
        msg = []
        for tag, (_, va, _) in sp.items():
            met = metrics(m.predict(va), va[CURRENTS].to_numpy())
            for cur, v in met.items():
                rows.append({"case": case, "model": name, "set": tag, "current": cur, **v, "train_s": secs})
            msg.append(f"{tag} median {met['all']['med']:.3f}% p95 {met['all']['p95']:.2f}%")
        fitted[name] = m
        print(f"{case:9s} {name:5s} val: {' | '.join(msg)}  ({secs:.0f}s)", flush=True)
    return {"case": case, "rows": rows, "fitted": fitted}


def parity_plot(case: str, model_name: str, sets: dict, path: Path):
    """sets: {tag: (pred, true)}. Log-log |ML| vs |SPICE| per current; red = predicted sign wrong."""
    colors = {"uniform": "#1f6fb4", "rails": "#e08a1e"}
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    for j, (ax, cur) in enumerate(zip(axes, CURRENTS)):
        lo, hi, title = np.inf, 0.0, []
        for tag, (pred, true) in sets.items():
            t, p = np.abs(true[:, j]), np.abs(pred[:, j])
            flip = np.sign(true[:, j]) != np.sign(pred[:, j])
            ax.scatter(t[~flip], p[~flip], s=4, alpha=0.35, color=colors[tag], rasterized=True,
                       label=f"{tag} test (n={len(t)})")
            if flip.any():
                ax.scatter(t[flip], p[flip], s=12, color="#d1495b", marker="x", label=f"{tag}: sign wrong ({flip.sum()})")
            lo, hi = min(lo, t.min(), p[p > 0].min()), max(hi, t.max(), p.max())
            e = np.abs(pred[:, j] - true[:, j]) / np.abs(true[:, j]) * 100
            title.append(f"{tag} {np.median(e):.2f}% / {np.percentile(e, 95):.1f}%")
        ax.plot([lo, hi], [lo, hi], color="black", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{cur}  (median / p95 error)\n" + ", ".join(title), fontsize=9)
        ax.set_xlabel(f"|{cur}| SPICE (A)")
        ax.set_ylabel(f"|{cur}| ML (A)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(f"{case.upper().replace('_', ' ')}: {MODEL_LABEL[model_name]}, predicted vs SPICE on the test sets")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=CASES)
    ap.add_argument("--models", nargs="+", default=MODEL_ORDER)
    ap.add_argument("--rounds", type=int, default=None, help="override neural-network L-BFGS rounds (quick runs)")
    ap.add_argument("--no-rails", action="store_true", help="train on the uniform 10k data only")
    ap.add_argument("--out-tag", default="", help="non-empty: write to results/debug_<tag>/, models not saved")
    args = ap.parse_args()
    cfg = load_config()
    rails = not args.no_rails

    if args.out_tag:
        tab_dir = fig_dir = REPO_ROOT / "results" / f"debug_{args.out_tag}"
        model_dir = None
    else:
        tab_dir, fig_dir = REPO_ROOT / "results" / "tables", REPO_ROOT / "results" / "figures"
        model_dir = REPO_ROOT / "models" / "ml"
    for p in (tab_dir, fig_dir, model_dir):
        if p:
            p.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n = len(args.cases)
    with ProcessPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(run_case, args.cases, [args.models] * n, [args.rounds] * n, [rails] * n))

    comp = pd.DataFrame([r for res in results for r in res["rows"]])
    comp.to_csv(tab_dir / "model_comparison.csv", index=False, float_format="%.6g")
    pooled = comp[(comp.current == "all") & (comp.set == "uniform")]
    summary = pooled.pivot(index="model", columns="case", values=["r2", "med", "p95"])
    summary = summary.reindex([m for m in MODEL_ORDER if m in args.models])
    summary.columns = [f"{case}_{stat}" for stat, case in summary.columns]
    summary = summary[[f"{c}_{s}" for c in args.cases for s in ("r2", "med", "p95")]]
    summary.to_csv(tab_dir / "model_comparison_summary.csv", float_format="%.6g")

    final_rows = []
    for res in results:
        case = res["case"]
        cand = pooled[pooled.case == case].sort_values(["med", "p95"])
        best = cand.iloc[0]["model"]
        model = res["fitted"][best]
        sets, test_met = {}, {}
        for tag, (_, _, te) in load_splits(case, rails).items():
            pred, true = model.predict(te), te[CURRENTS].to_numpy()
            sets[tag] = (pred, true)
            test_met[tag] = met = metrics(pred, true)
            for cur, v in met.items():
                final_rows.append({"case": case, "model": best, "set": tag, "current": cur, **v})
            print(f"{case:9s} chosen {best}: {tag} test median {met['all']['med']:.3f}%  p95 {met['all']['p95']:.2f}%")
        parity_plot(case, best, sets, fig_dir / f"parity_{case}.png")
        if model_dir:
            joblib.dump({"case": case, "model_type": best, "model": model, "trained_on_rails": rails,
                         "split_seed": cfg["seeds"]["split"], "test_metrics": test_met},
                        model_dir / f"{case}.joblib", compress=3)
    pd.DataFrame(final_rows).to_csv(tab_dir / "final_models_test.csv", index=False, float_format="%.6g")

    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        print("\nUniform validation set, pooled over id/ig/is/ib (R^2 on signed log10; median, p95 rel. error in %):")
        print(summary.to_string())
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
