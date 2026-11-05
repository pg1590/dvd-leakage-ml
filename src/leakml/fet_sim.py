"""Part A: single-transistor SPICE netlists and simulation."""
import numpy as np
import pandas as pd

from . import load_config
from .modelcard import render_card
from .sampling import CASES
from .spice import build_netlist, into_device, run_many

PROBES = ["i(vd)", "i(vg)", "i(vs)", "i(vb)"]
COLUMNS = ["vdd", "temp", "w", "vd", "vs", "vg", "vb", "vth0", "toxe", "ndep", "u0", "xj",
           "id", "ig", "is", "ib"]


def fet_netlist(case: str, s: dict, lmin: float | None = None) -> str:
    """Netlist for one sample. Every terminal has its own voltage source to ground."""
    dev = CASES[case][0]
    lmin = lmin or load_config()["lmin"]
    card = render_card(dev, {k: s[k] for k in ("vth0", "toxe", "ndep", "u0", "xj")})
    body = [
        f"M1 d g s b {dev} W={s['w']:.10g} L={lmin:.10g}",
        f"Vd d 0 {s['vd']:.10g}",
        f"Vg g 0 {s['vg']:.10g}",
        f"Vs s 0 {s['vs']:.10g}",
        f"Vb b 0 {s['vb']:.10g}",
    ]
    return build_netlist(f"{case} single FET", body, s["temp"], [card])


def simulate_case(case: str, samples: dict, n_jobs: int | None = None) -> pd.DataFrame:
    """Simulate all samples of one case. Currents are positive INTO the device terminal.

    Rows where ngspice failed have NaN currents.
    """
    df = pd.DataFrame(samples)
    netlists = [fet_netlist(case, row) for row in df.to_dict("records")]
    res = run_many(netlists, PROBES, n_jobs)
    for col, probe in zip(("id", "ig", "is", "ib"), PROBES):
        df[col] = [into_device(r[probe]) if r else np.nan for r in res]
    return df[COLUMNS]
