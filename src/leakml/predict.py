"""Transistor prediction interface for Parts B and C (Aryan).

Two ways to call it:

1. You already know the case:
       from leakml.predict import predict_case
       I = predict_case("nmos_off", df)     # df has the spec input columns; returns DataFrame id, ig, is, ib

2. You have a transistor in a circuit (terminal voltages + corner); the case is picked from the gate voltage:
       from leakml.predict import predict_fet
       I = predict_fet(dev="nmos", vd=..., vg=..., vs=..., vb=..., vdd=..., temp=..., w=...,
                       vth0=..., toxe=..., ndep=..., u0=..., xj=...)
   Every argument may be a scalar or an array (broadcast together); it returns a dict of numpy arrays
   {'id', 'ig', 'is', 'ib'}.

Conventions (same as data/*.csv): currents in A, positive flowing INTO the device terminal, so
id + ig + is + ib = 0 (the physics-structured model enforces this exactly). Process params are the raw model-card
values: PMOS vth0 is negative, e.g. -0.6862.

Valid input range = the training range: VDD 0.81-0.99 V, T -40..125 degC, W 1-8 x Lmin, 0 <= Vd, Vs <= VDD,
process params within +-10% of nominal, gate and body at a rail (NMOS ON: Vg=VDD, Vb=0; NMOS OFF: Vg=0, Vb=0;
PMOS ON: Vg=0, Vb=VDD; PMOS OFF: Vg=VDD, Vb=VDD). predict_fet raises if the gate or body is not at the rail it
must be at, and clips Vd, Vs that are a hair outside [0, VDD] (SPICE node voltages can be off by ~1e-5 V).

Accuracy note for gate composition (measured in scripts/04c_check_models_in_gates.py): inside a gate an ON
transistor usually has |Vds| ~ 1e-6..1e-4 V. Its id and is there are the tiny channel current that carries the OFF
side's leakage, so a small relative model error becomes a large error in the gate sum (naive terminal sum: 1.6%
mean median error over the 18 gate cases). Its ig and ib are accurate. For a transistor whose drain and source
are both at VDD potential, use id + is = -(ig + ib) (its own Kirchhoff law) instead of the predicted id + is; that
gives 0.46% mean median error. `scripts/04c_check_models_in_gates.py` has a reference implementation.
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import REPO_ROOT
from .transistor_ml import CURRENTS, INPUTS

MODEL_DIR = REPO_ROOT / "models" / "ml"
PROCESS = ("vth0", "toxe", "ndep", "u0", "xj")


@lru_cache(maxsize=None)
def load_model(case: str):
    """The saved bundle for a case: {'model', 'model_type', 'test_metrics', ...}."""
    path = MODEL_DIR / f"{case}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/04_train_models.py first")
    return joblib.load(path)


def predict_case(case: str, df: pd.DataFrame) -> pd.DataFrame:
    """Predict id, ig, is, ib for rows of `df` (needs the spec input columns) with the model of `case`."""
    missing = [c for c in INPUTS if c not in df]
    if missing:
        raise KeyError(f"missing input columns {missing}")
    pred = load_model(case)["model"].predict(df[INPUTS])
    return pd.DataFrame(pred, columns=CURRENTS, index=df.index)


def fet_case(dev: str, vg, vdd) -> np.ndarray:
    """'nmos_on' / 'nmos_off' / 'pmos_on' / 'pmos_off' per element, from the gate voltage."""
    vg, vdd = np.asarray(vg, float), np.asarray(vdd, float)
    high = vg > 0.5 * vdd
    if dev == "nmos":
        return np.where(high, "nmos_on", "nmos_off")
    if dev == "pmos":
        return np.where(high, "pmos_off", "pmos_on")
    raise ValueError(f"dev must be 'nmos' or 'pmos', got {dev!r}")


def predict_fet(dev: str, vd, vg, vs, vb, vdd, temp, w, vth0, toxe, ndep, u0, xj,
                rail_tol: float = 1e-3) -> dict:
    """Terminal currents of one or many transistors; the case (ON/OFF) is chosen from vg. See module docstring."""
    cols = dict(vdd=vdd, temp=temp, w=w, vd=vd, vs=vs, vg=vg, vb=vb,
                vth0=vth0, toxe=toxe, ndep=ndep, u0=u0, xj=xj)
    b = np.broadcast_arrays(*[np.atleast_1d(np.asarray(v, float)) for v in cols.values()])
    df = pd.DataFrame(dict(zip(cols, b)))
    v = df["vdd"].to_numpy()
    # gate and body must sit on the rail the training case used
    on_rail = lambda x: (np.abs(x) < rail_tol) | (np.abs(x - v) < rail_tol)  # noqa: E731
    if not on_rail(df["vg"].to_numpy()).all():
        raise ValueError("vg must be 0 or VDD (the models were trained only there)")
    want_vb = 0.0 if dev == "nmos" else 1.0
    if (np.abs(df["vb"].to_numpy() - want_vb * v) > rail_tol).any():
        raise ValueError(f"{dev} body must be at {'0' if dev == 'nmos' else 'VDD'}")
    # snap rails exactly and clip tiny SPICE overshoots of vd / vs
    df["vg"] = np.where(df["vg"] > 0.5 * v, v, 0.0)
    df["vb"] = want_vb * v
    for k in ("vd", "vs"):
        x = df[k].to_numpy()
        if ((x < -rail_tol) | (x > v + rail_tol)).any():
            raise ValueError(f"{k} outside [0, VDD] by more than {rail_tol} V")
        df[k] = np.clip(x, 0.0, v)

    cases = fet_case(dev, df["vg"], v)
    out = np.empty((len(df), 4))
    for case in np.unique(cases):
        m = cases == case
        out[m] = predict_case(str(case), df.loc[m]).to_numpy()
    return {k: out[:, j] for j, k in enumerate(CURRENTS)}
