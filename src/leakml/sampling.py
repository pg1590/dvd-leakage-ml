"""Random sampling of PVT parameters (Section 4 of the spec)."""
import numpy as np

from . import load_config
from .modelcard import nominal_params

# Gate and body voltage for each Part A case, as a function of VDD.
CASES = {
    "nmos_on": ("nmos", lambda vdd: vdd, lambda vdd: 0.0),
    "nmos_off": ("nmos", lambda vdd: 0.0, lambda vdd: 0.0),
    "pmos_on": ("pmos", lambda vdd: 0.0, lambda vdd: vdd),
    "pmos_off": ("pmos", lambda vdd: vdd, lambda vdd: vdd),
}


def sample_process(rng: np.random.Generator, dev: str, n: int, cfg: dict | None = None) -> dict:
    """n draws of each process param, U(nominal*(1-v), nominal*(1+v)). Negative PMOS vth0 keeps its sign."""
    cfg = cfg or load_config()
    v = cfg["process_variation"]
    nom = nominal_params(dev, cfg["process_params"])
    return {p: nom[p] * rng.uniform(1 - v, 1 + v, n) for p in cfg["process_params"]}


def sample_vdd(rng: np.random.Generator, n: int, cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or load_config()
    v0, dv = cfg["vdd_nominal"], cfg["vdd_variation"]
    return rng.uniform(v0 * (1 - dv), v0 * (1 + dv), n)


def sample_temp(rng: np.random.Generator, n: int, cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or load_config()
    lo, hi = cfg["temp_range"]
    return rng.uniform(lo, hi, n)


def sample_transistor_case(case: str, n: int, rng: np.random.Generator, cfg: dict | None = None) -> dict:
    """Draw n independent Part A samples for one case. VDD is drawn first; Vd and Vs ~ U(0, VDD)."""
    cfg = cfg or load_config()
    dev, vg_fn, vb_fn = CASES[case]
    lmin = cfg["lmin"]
    vdd = sample_vdd(rng, n, cfg)
    temp = sample_temp(rng, n, cfg)
    w = rng.uniform(cfg["w_min_mult"] * lmin, cfg["w_max_mult"] * lmin, n)
    vd = rng.uniform(0.0, vdd)
    vs = rng.uniform(0.0, vdd)
    out = {"vdd": vdd, "temp": temp, "w": w, "vd": vd, "vs": vs,
           "vg": vg_fn(vdd) * np.ones(n), "vb": vb_fn(vdd) * np.ones(n)}
    out.update(sample_process(rng, dev, n, cfg))
    return out


def sample_corners(n: int, seed: int, cfg: dict | None = None) -> dict:
    """Part B/C corners: one draw of VDD, T, NMOS params and PMOS params per corner."""
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)
    out = {"corner": np.arange(n), "vdd": sample_vdd(rng, n, cfg), "temp": sample_temp(rng, n, cfg)}
    for dev, prefix in (("nmos", "n_"), ("pmos", "p_")):
        for k, v in sample_process(rng, dev, n, cfg).items():
            out[prefix + k] = v
    return out
