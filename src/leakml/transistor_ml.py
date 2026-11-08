"""Part A ML: features, data split, error metrics and the four model types compared per case.

Every model maps the spec's input columns (vdd, temp, w, vd, vs, vg, vb, vth0, toxe, ndep, u0, xj) to the four
terminal currents (id, ig, is, ib), positive INTO the device, exactly as in data/<case>.csv.

Why the targets are transformed
    Currents span ~1e-23 A to ~1e-4 A, and id/is change sign (Vd and Vs are both random in [0, VDD], and in OFF
    devices junction / gate currents compete with the channel current). Every model therefore learns
    asinh(I / s), a signed log that is smooth through zero, or log10|I| for currents whose sign never changes in
    a case (ig and ib; see results/tables/current_ranges.csv). An error of 0.01 in asinh / ln units is ~1% relative.

Why there is no drain/source swap
    BSIM4 here is not symmetric in drain and source: below ~50 degC NMOS OFF has a flat 1e-14 A junction floor that
    appears only when Vd > 0.1 V, never for Vs. Relabelling samples so that Vd >= Vs mixes two behaviours under one
    label (XGBoost error went from 2% to 92% on NMOS OFF id when we tried it). The models see Vd and Vs as given.

The four model types
    poly   cubic polynomial features + ridge regression, one per current (linear-model baseline)
    xgb    gradient-boosted trees (XGBoost), one per current
    mlp    plain neural network, 4 outputs = the four transformed currents (no physics)
    pinn   physics-structured neural network (see PhysMLP)
Both networks are tanh MLPs trained with full-batch L-BFGS (float64).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from . import REPO_ROOT, load_config

CASES = ["nmos_on", "nmos_off", "pmos_on", "pmos_off"]
INPUTS = ["vdd", "temp", "w", "vd", "vs", "vg", "vb", "vth0", "toxe", "ndep", "u0", "xj"]
CURRENTS = ["id", "ig", "is", "ib"]
K_B_OVER_Q = 8.617333262e-5  # V/K
LN10 = np.log(10.0)
V_FLOOR = 1e-7  # V, = config rail_data.d_min; see features()

torch.set_default_dtype(torch.float64)  # currents go down to 1e-23 A; float32 is not enough


# ----------------------------------------------------------------------------------------------- data
def load_case(case: str, data_dir=None) -> pd.DataFrame:
    return pd.read_csv((data_dir or REPO_ROOT / "data") / f"{case}.csv")


def split_indices(n: int, seed: int | None = None, val: float = 0.15, test: float = 0.15):
    """Fixed-seed random split into train / validation / test index arrays (70/15/15 by default)."""
    seed = load_config()["seeds"]["split"] if seed is None else seed
    idx = np.arange(n)
    tr, rest = train_test_split(idx, test_size=val + test, random_state=seed)
    va, te = train_test_split(rest, test_size=test / (val + test), random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


def features(df) -> np.ndarray:
    """Model inputs: raw spec inputs plus physics-motivated combinations (all models get the same set).

    vg and vb are fixed by the case (functions of VDD), so they enter only through the terminal differences.
    """
    g = lambda k: np.asarray(df[k], dtype=float)  # noqa: E731
    T = g("temp") + 273.15
    vt = K_B_OVER_Q * T
    vd, vs, vg, vb = g("vd"), g("vs"), g("vg"), g("vb")
    vds = vd - vs
    # Gate tunnelling and junction currents vanish linearly as their own voltage -> 0 (I_gd ~ Vgd * f(...),
    # I_junction ~ 1 - exp(-|Vb.|/vT)), so ln|I| has a log singularity when a terminal sits at the gate's or body's
    # rail -- exactly where gates operate. These inputs make each component linear in a feature there.
    # |V| is clipped at V_FLOOR (the smallest rail offset in the training data): terminals sit at exactly 0 V or VDD
    # inside gates, and an unclipped log would hand the network values far outside anything it was trained on.
    lnv = lambda v: np.log(np.maximum(np.abs(v), V_FLOOR))  # noqa: E731
    lnj = lambda v: np.log(-np.expm1(-np.maximum(np.abs(v), V_FLOOR) / vt))  # noqa: E731
    return np.column_stack([
        g("vdd"), 1000.0 / T, np.log(g("w")), vd, vs, vds, np.tanh(vds / vt),
        g("vth0"), g("toxe"), g("ndep"), g("u0"), g("xj"),
        vg - vs, vg - vd, vb - vs, vb - vd,
        lnv(vg - vs), lnv(vg - vd), lnj(vb - vs), lnj(vb - vd), lnv(vds),
    ])


# -------------------------------------------------------------------------------------------- metrics
def rel_err(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.abs(pred - true) / np.abs(true)


def signed_log(i: np.ndarray, floor: float = 1e-30) -> np.ndarray:
    """log10 magnitude with sign, used for R^2 (R^2 on raw currents would be decided by the few largest ones)."""
    return np.sign(i) * (np.log10(np.abs(i) + floor) + 30.0)


def r2(pred: np.ndarray, true: np.ndarray) -> float:
    p, t = signed_log(pred), signed_log(true)
    return float(1.0 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2))


def metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """Per-current and pooled (all four currents) R^2 (on signed log10), median and 95th-percentile relative
    error in %."""
    # Secondary metric: error relative to max(|I|, 1e-3 x the largest current of the same sample). Where id or is
    # crosses zero (OFF devices: channel vs junction / gate current), plain relative error is unbounded and says
    # nothing about the model; this one measures such points against the currents that cancel there.
    floor = 1e-3 * np.abs(true).max(axis=1, keepdims=True)
    es_all = np.abs(pred - true) / np.maximum(np.abs(true), floor)
    out = {}
    for j, k in enumerate(CURRENTS):
        e = rel_err(pred[:, j], true[:, j])
        out[k] = {"r2": r2(pred[:, j], true[:, j]), "med": 100 * np.median(e), "p95": 100 * np.percentile(e, 95),
                  "p95_floored": 100 * np.percentile(es_all[:, j], 95)}
    e = rel_err(pred, true).ravel()
    out["all"] = {"r2": float(np.mean([out[k]["r2"] for k in CURRENTS])),
                  "med": 100 * np.median(e), "p95": 100 * np.percentile(e, 95),
                  "p95_floored": 100 * np.percentile(es_all, 95)}
    return out


# --------------------------------------------------------------------------------- target transforms
class AsinhTarget:
    """t = asinh(I / s) per current, then standardized. s = 1% of the 1st percentile of |I| on the training set,
    so almost every current is in the log-like part of asinh (relative error ~ error in t)."""

    def fit(self, Y: np.ndarray):
        self.s = 1e-2 * np.percentile(np.abs(Y), 1, axis=0)
        t = np.arcsinh(Y / self.s)
        self.mu, self.sd = t.mean(0), t.std(0)
        return self

    def forward(self, Y):
        return (np.arcsinh(Y / self.s) - self.mu) / self.sd

    def inverse(self, T):
        return np.sinh(T * self.sd + self.mu) * self.s


# ------------------------------------------------------------------------------------------- models
class _Base:
    name = "base"

    def fit(self, df_tr: pd.DataFrame, df_va: pd.DataFrame | None = None, verbose: bool = False):
        raise NotImplementedError

    def predict(self, df) -> np.ndarray:
        """(n, 4) array of id, ig, is, ib in A, positive into the device."""
        raise NotImplementedError


class PerCurrentRegressor(_Base):
    """One scikit-learn-style regressor per current on standardized asinh targets."""

    def __init__(self, make, name):
        self.make, self.name = make, name

    def fit(self, df_tr, df_va=None, verbose=False):
        X = features(df_tr)
        self.xs = StandardScaler().fit(X)
        Y = df_tr[CURRENTS].to_numpy()
        self.tt = AsinhTarget().fit(Y)
        T = self.tt.forward(Y)
        self.models = [self.make().fit(self.xs.transform(X), T[:, j]) for j in range(4)]
        self.make = None  # lambdas do not pickle
        return self

    def predict(self, df):
        Xs = self.xs.transform(features(df))
        return self.tt.inverse(np.column_stack([m.predict(Xs) for m in self.models]))


def make_poly(degree: int = 3, alpha: float = 1e-6) -> PerCurrentRegressor:
    return PerCurrentRegressor(lambda: make_pipeline(PolynomialFeatures(degree), StandardScaler(),
                                                     Ridge(alpha=alpha)), f"poly{degree}")


def make_xgb(seed: int = 0, **kw) -> PerCurrentRegressor:
    import xgboost as xgb
    params = dict(n_estimators=3000, max_depth=6, learning_rate=0.02, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=2, n_jobs=4, random_state=seed)
    params.update(kw)
    return PerCurrentRegressor(lambda: xgb.XGBRegressor(**params), "xgb")


class LSENet(torch.nn.Module):
    """tanh MLP. With `lse_heads` = K > 1, the first output is logsumexp of K heads: a sum of K positive
    exponential components in linear space, which is how leakage is built (several tunnelling / junction /
    subthreshold paths adding up). Remaining `extra` outputs are plain."""

    def __init__(self, n_in: int, width: int, depth: int, lse_heads: int = 1, extra: int = 0):
        super().__init__()
        layers, k = [], n_in
        for _ in range(depth):
            layers += [torch.nn.Linear(k, width), torch.nn.Tanh()]
            k = width
        self.body = torch.nn.Sequential(*layers)
        self.head = torch.nn.Linear(k, lse_heads + extra)
        self.k = lse_heads

    def forward(self, x):
        o = self.head(self.body(x))
        main = torch.logsumexp(o[:, :self.k], 1, keepdim=True) - np.log(self.k) if self.k > 1 else o[:, :1]
        return torch.cat([main, o[:, self.k:]], 1)


def train_lbfgs(net: torch.nn.Module, loss_tr, loss_va=None, rounds: int = 30, max_iter: int = 200,
                tag: str = "", verbose: bool = False) -> torch.nn.Module:
    """Full-batch L-BFGS (the data set is small and the targets smooth, so this beats mini-batch Adam by a wide
    margin here). Rounds of `max_iter` iterations; the weights with the lowest validation loss are kept."""
    opt = torch.optim.LBFGS(net.parameters(), lr=1, max_iter=max_iter, history_size=100,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-15)

    def closure():
        opt.zero_grad()
        loss = loss_tr()
        loss.backward()
        return loss

    best, best_state, t0 = np.inf, None, time.time()
    for r in range(rounds):
        opt.step(closure)
        with torch.no_grad():
            v = float(loss_va() if loss_va else loss_tr())
        if not np.isfinite(v):
            break
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
        if verbose and r % 10 == 9:
            print(f"  [{tag}] round {r + 1}: val loss {v:.3e} ({time.time() - t0:.0f}s)", flush=True)
    if best_state is not None:
        net.load_state_dict(best_state)
    return net.eval()


class _TorchBase(_Base):
    def __init__(self, width: int = 64, depth: int = 2, rounds: int = 30, seed: int = 0):
        self.width, self.depth, self.rounds, self.seed = width, depth, rounds, seed

    def _x(self, df) -> torch.Tensor:
        return torch.tensor(self.xs.transform(features(df)))


class PlainMLP(_TorchBase):
    """Plain neural network: 4 outputs = standardized asinh(I / s) of id, ig, is, ib. No physics."""
    name = "mlp"

    def fit(self, df_tr, df_va=None, verbose=False):
        torch.manual_seed(self.seed)
        self.xs = StandardScaler().fit(features(df_tr))
        self.tt = AsinhTarget().fit(df_tr[CURRENTS].to_numpy())
        Xt, Tt = self._x(df_tr), torch.tensor(self.tt.forward(df_tr[CURRENTS].to_numpy()))
        self.net = LSENet(Xt.shape[1], 2 * self.width, self.depth, 1, 3)  # wider: one net for all four
        lv = None
        if df_va is not None:
            Xv, Tv = self._x(df_va), torch.tensor(self.tt.forward(df_va[CURRENTS].to_numpy()))
            lv = lambda: ((self.net(Xv) - Tv) ** 2).mean()  # noqa: E731
        train_lbfgs(self.net, lambda: ((self.net(Xt) - Tt) ** 2).mean(), lv, self.rounds, tag="mlp",
                    verbose=verbose)
        return self

    def predict(self, df):
        with torch.no_grad():
            return self.tt.inverse(self.net(self._x(df)).numpy())


class PhysMLP(_TorchBase):
    """Physics-structured neural network (final model type). Three small networks:

        ig  = sign_g * exp(Gnet(x))     gate current (one sign per case), Gnet = sum of 4 exponential heads
        ib  = sign_b * exp(Bnet(x))     body current (one sign per case), same structure
        ich = exp(Cnet_0(x)) * sign(vds) * (1 - exp(-|vds| / vT))       channel current, into the drain
        id  =  ich - f1 * ig - f2 * ib
        is  = -ich - (1 - f1) * ig - (1 - f2) * ib,     f1, f2 = sigmoid(Cnet_1, Cnet_2) in (0, 1)

    Properties built in: id + ig + is + ib = 0 exactly (Kirchhoff); the channel current flows from the higher to
    the lower terminal and vanishes linearly at vds = 0; f1 / f2 split the gate-tunnelling and junction currents
    between drain and source. That split is physically exact here: gate and body sit at a rail and Vd, Vs lie
    between the rails, so the gate-drain and gate-source tunnelling currents share a sign, as do the two junctions.

    Training (full-batch L-BFGS): stage 1 fits Gnet and Bnet on ln|ig| and ln|ib|. Stage 2 freezes them and fits
    Cnet on asinh(I / s) of id and is, with the per-sample floor s = 1e-3 * (|ig| + |ib|) (relative error, except
    where id / is cross zero, where the error is measured against the gate / body currents causing the crossing).
    """
    name = "pinn"

    def __init__(self, width: int = 64, depth: int = 2, rounds: int = 30, seed: int = 0, heads: int = 4):
        super().__init__(width, depth, rounds, seed)
        self.heads = heads

    @staticmethod
    def _fac(df) -> torch.Tensor:
        vds = torch.tensor(np.asarray(df["vd"], float) - np.asarray(df["vs"], float))
        vt = torch.tensor(K_B_OVER_Q * (np.asarray(df["temp"], float) + 273.15))
        return torch.sign(vds) * (-torch.expm1(-vds.abs() / vt))

    def _ln(self, net, mu, sd, X):
        return net(X)[:, 0] * sd + mu

    def _assemble(self, X, fac):
        ig = self.sign_g * torch.exp(self._ln(self.gnet, *self.g_scale, X))
        ib = self.sign_b * torch.exp(self._ln(self.bnet, *self.b_scale, X))
        o = self.cnet(X)
        ich = torch.exp(o[:, 0] * self.c_scale[1] + self.c_scale[0]) * fac
        f1, f2 = torch.sigmoid(o[:, 1]), torch.sigmoid(o[:, 2])
        return torch.stack([ich - f1 * ig - f2 * ib, ig, -ich - (1 - f1) * ig - (1 - f2) * ib, ib], 1)

    def fit(self, df_tr, df_va=None, verbose=False):
        torch.manual_seed(self.seed)
        self.xs = StandardScaler().fit(features(df_tr))
        Ytr = df_tr[CURRENTS].to_numpy()
        self.sign_g = float(np.sign(np.median(Ytr[:, 1])))
        self.sign_b = float(np.sign(np.median(Ytr[:, 3])))
        Xt, Yt, Ft = self._x(df_tr), torch.tensor(Ytr), self._fac(df_tr)
        has_va = df_va is not None
        if has_va:
            Xv, Yv, Fv = self._x(df_va), torch.tensor(df_va[CURRENTS].to_numpy()), self._fac(df_va)
        n_in = Xt.shape[1]

        # stage 1: gate and body current magnitudes
        for col, attr in ((1, "g"), (3, "b")):
            ln = np.log(np.abs(Ytr[:, col]))
            scale = (float(ln.mean()), float(ln.std()))
            setattr(self, f"{attr}_scale", scale)
            net = LSENet(n_in, self.width, self.depth, self.heads)
            setattr(self, f"{attr}net", net)
            lt = lambda net=net, col=col, sc=scale: ((self._ln(net, *sc, Xt) - torch.log(Yt[:, col].abs())) ** 2).mean()  # noqa: E731
            lv = (lambda net=net, col=col, sc=scale: ((self._ln(net, *sc, Xv) - torch.log(Yv[:, col].abs())) ** 2).mean()) if has_va else None  # noqa: E731
            train_lbfgs(net, lt, lv, self.rounds, tag=f"pinn i{'g' if attr == 'g' else 'b'}", verbose=verbose)
            for p in net.parameters():
                p.requires_grad_(False)

        # stage 2: channel current and the drain/source split, on top of the frozen ig / ib networks
        lc = np.log(np.abs(Ytr[:, 0] - Ytr[:, 2]) / 2 + 1e-30)
        self.c_scale = (float(lc.mean()), float(lc.std()))
        self.cnet = LSENet(n_in, self.width, self.depth, self.heads, extra=2)

        def ds_loss(X, Y, F):
            P = self._assemble(X, F)
            s = 1e-3 * (Y[:, 1].abs() + Y[:, 3].abs())
            ed = torch.asinh(P[:, 0] / s) - torch.asinh(Y[:, 0] / s)
            es = torch.asinh(P[:, 2] / s) - torch.asinh(Y[:, 2] / s)
            return (ed ** 2 + es ** 2).mean()

        train_lbfgs(self.cnet, lambda: ds_loss(Xt, Yt, Ft), (lambda: ds_loss(Xv, Yv, Fv)) if has_va else None,
                    self.rounds, tag="pinn ich", verbose=verbose)
        return self

    def predict(self, df):
        with torch.no_grad():
            return self._assemble(self._x(df), self._fac(df)).numpy()


MODEL_TYPES = {
    "poly": make_poly,
    "xgb": make_xgb,
    "mlp": PlainMLP,
    "pinn": PhysMLP,
}
