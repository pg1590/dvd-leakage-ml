"""Part B step 3: gate leakage from the Part A transistor models (the "gate model" Part C sums).

Spec Part B step 4: for each gate / input combination / corner, take the SPICE node voltages (output and internal
nodes), give every transistor its terminal voltages, predict its terminal currents with the transistor models, and
sum them into the gate leakage. Gate SPICE *currents* are never used, only the node voltages.

Leakage definition (TA, docs/decisions.md): total current flowing into the circuit from every node held at VDD, i.e.
the VDD rail plus every input at logic 1. Two ways to sum it, identical in exact arithmetic:

    naive  sum the predicted into-device current at every transistor terminal on the VDD rail or a high input.
    kcl    (default; Aryan's composition rule, CLAUDE.md) also treat as "at VDD" every node joined to a VDD node by a
           transistor with |Vds| < 1 mV, count every terminal on those nodes, and for a transistor whose drain AND
           source are both at VDD count its drain + source current as -(ig + ib) (its own Kirchhoff law) instead of the
           predicted id + is.

Why kcl: an ON transistor inside a gate sits at |Vds| ~ 1e-6..1e-4 V. Its id/is there are the tiny channel current
carrying the OFF side's leakage, so a small relative model error becomes a large error in the gate sum. Adding a node
that is not a source changes nothing exactly (the currents into an internal node sum to zero), but it lets the sum
use the well-conditioned currents (the OFF device's channel current, ig, ib) instead.

Usage:
    from leakml.gate_ml import gate_ml, load_corners
    from leakml.gates import load_gate_spice
    df = gate_ml(load_gate_spice(), load_corners())       # adds leak_ml (kcl) and leak_ml_naive per run

For Part C: every gate instance in the CLA is one of the 18 (gate, inputs) cases at one of the 200 corners, with
ideal 0/VDD inputs (the spec's assumption), so its gate leakage is the leak_ml of that row of data/gate_ml.csv:
    from leakml.gate_ml import gate_leakage
    gate_leakage("nand2", (0, 1), corners)      # array, one value per corner id
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

import numpy as np
import pandas as pd

from . import REPO_ROOT
from .gates import GATES, PROCESS_PARAMS, Gate, widths

SMALL_VDS = 1e-3  # V: below this an ON transistor is treated as joining its drain and source nodes
METHODS = ("kcl", "naive")
CURRENTS = ("id", "ig", "is", "ib")

# predictor(dev, vd=, vg=, vs=, vb=, vdd=, temp=, w=, vth0=, toxe=, ndep=, u0=, xj=) -> {'id','ig','is','ib'} arrays,
# currents in A, positive INTO the device terminal.
Predictor = Callable[..., dict]


def load_corners(path=None) -> pd.DataFrame:
    """data/corners.csv indexed by corner id."""
    return pd.read_csv(path or REPO_ROOT / "data" / "corners.csv").set_index("corner")


def ml_predictor(dev: str, **kw) -> dict:
    """The Part A transistor models (leakml.predict.predict_fet). Imported lazily: it needs torch."""
    from .predict import predict_fet
    return predict_fet(dev, **kw)


def spice_predictor(dev: str, **kw) -> dict:
    """A 'perfect' transistor model: single-transistor SPICE at exactly these terminal voltages.

    For checking the composition itself: with this predictor the gate sum must reproduce the gate SPICE leakage
    (up to SPICE's own convergence tolerance), so any remaining error of the ML sum comes from the models.
    """
    from .fet_sim import fet_netlist
    from .spice import into_device, run_many

    b = np.broadcast_arrays(*[np.atleast_1d(np.asarray(v, float)) for v in kw.values()])
    rows = [dict(zip(kw, vals)) for vals in zip(*b)]
    nets = []
    for r in rows:
        high = r["vg"] > 0.5 * r["vdd"]
        on = high if dev == "nmos" else not high
        nets.append(fet_netlist(f"{dev}_{'on' if on else 'off'}", r))
    res = run_many(nets, ["i(vd)", "i(vg)", "i(vs)", "i(vb)"])
    if any(r is None for r in res):
        raise RuntimeError("single-transistor SPICE failed in spice_predictor")
    return {c: np.array([into_device(r[f"i(v{c[1]})"]) for r in res]) for c in CURRENTS}


def net_voltages(gate: Gate, bits: tuple, runs: pd.DataFrame) -> dict:
    """Voltage of every net of the gate, per run: rails, inputs at exactly 0/VDD, SPICE output and internal nodes."""
    vdd = runs["vdd"].to_numpy(float)
    V = {"vdd": vdd, "0": np.zeros(len(runs))}
    for inp, v in zip(gate.inputs, bits):
        V[inp] = vdd * v
    for net in gate.nets:
        V[net] = runs[f"v_{net}"].to_numpy(float)
    return V


def fet_currents(gate: Gate, V: dict, runs: pd.DataFrame, corners: pd.DataFrame,
                 predictor: Predictor = ml_predictor) -> dict:
    """{transistor name: {'id','ig','is','ib'}} for every transistor of the gate, per run."""
    c = corners.loc[runs["corner"].to_numpy()]
    w = widths()
    out = {}
    for f in gate.fets:
        p = "n_" if f.dev == "nmos" else "p_"
        out[f.name] = predictor(f.dev, vd=V[f.d], vg=V[f.g], vs=V[f.s], vb=V[f.b],
                                vdd=runs["vdd"].to_numpy(float), temp=runs["temp"].to_numpy(float), w=w[f.dev],
                                **{k: c[p + k].to_numpy(float) for k in PROCESS_PARAMS})
    return out


def source_nets(gate: Gate, bits: tuple) -> set:
    """Nets held at VDD by a source: the rail and every input at logic 1."""
    return {"vdd"} | {inp for inp, v in zip(gate.inputs, bits) if v}


def vdd_potential_nets(gate: Gate, bits: tuple, V: dict, small_vds: float = SMALL_VDS) -> dict:
    """Per run, which nets count as 'at VDD' for the kcl sum: source nets plus nets joined to them by |Vds| < small_vds."""
    n = len(V["vdd"])
    src = source_nets(gate, bits)
    at = {net: np.full(n, net in src) for net in V}
    for _ in range(len(gate.fets)):  # enough passes to propagate through any chain of transistors
        for f in gate.fets:
            short = np.abs(V[f.d] - V[f.s]) < small_vds
            at[f.d] = at[f.d] | (short & at[f.s])
            at[f.s] = at[f.s] | (short & at[f.d])
    return at


def compose(gate: Gate, bits: tuple, V: dict, I: dict, method: str = "kcl") -> np.ndarray:
    """Gate leakage per run from the transistor currents `I` (see the module docstring for the two methods)."""
    n = len(V["vdd"])
    total = np.zeros(n)
    if method == "naive":
        src = source_nets(gate, bits)
        for f in gate.fets:
            for t, net in f.terminals.items():
                if net in src:
                    total += I[f.name]["i" + t]
        return total
    if method != "kcl":
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    at = vdd_potential_nets(gate, bits, V)
    for f in gate.fets:
        P = I[f.name]
        both = at[f.d] & at[f.s]
        ds = np.where(both, -(P["ig"] + P["ib"]),
                      np.where(at[f.d], P["id"], 0.0) + np.where(at[f.s], P["is"], 0.0))
        total += ds + np.where(at[f.g], P["ig"], 0.0) + np.where(at[f.b], P["ib"], 0.0)
    return total


def gate_ml(spice: pd.DataFrame, corners: pd.DataFrame, methods=METHODS,
            predictor: Predictor = ml_predictor) -> pd.DataFrame:
    """ML gate leakage for every row of the gate SPICE table (only its node voltages are used).

    Returns one row per input row with the run keys, vdd, temp, the node voltages the ML used, leak_spice, and
    leak_ml (kcl) / leak_ml_naive for the requested methods.
    """
    keep = ["gate", "inputs", "corner", "vdd", "temp", "out_logic",
            "v_out", "v_x", "v_y", "v_nand_out", "v_nor_out", "leak_spice"]
    parts = []
    for (gname, inputs), runs in spice.groupby(["gate", "inputs"], sort=False):
        gate = GATES[gname]
        bits = tuple(int(ch) for ch in inputs)
        V = net_voltages(gate, bits, runs)
        I = fet_currents(gate, V, runs, corners, predictor)
        part = runs[keep].copy()
        for m in methods:
            part["leak_ml" if m == "kcl" else f"leak_ml_{m}"] = compose(gate, bits, V, I, m)
        parts.append(part)
    return pd.concat(parts).loc[spice.index]


def load_gate_ml(path=None) -> pd.DataFrame:
    """Read data/gate_ml.csv ('inputs' kept as a string)."""
    return pd.read_csv(path or REPO_ROOT / "data" / "gate_ml.csv", dtype={"inputs": str})


def gate_leakage_lookup(gate_ml_df: pd.DataFrame | None = None, column: str = "leak_ml") -> pd.Series:
    """For Part C: gate leakage indexed by (gate, inputs, corner), e.g. lookup[('nand2', '01', 17)]."""
    df = load_gate_ml() if gate_ml_df is None else gate_ml_df
    return df.set_index(["gate", "inputs", "corner"])[column].sort_index()


@lru_cache(maxsize=None)
def _cached_lookup(column: str) -> pd.Series:
    return gate_leakage_lookup(column=column)


def gate_leakage(gate: str, bits, corners, column: str = "leak_ml") -> np.ndarray:
    """The Part B gate model for Part C: leakage of one gate with ideal 0/VDD inputs, at the given corners.

        gate     'inv', 'nand2', 'nor2', 'and2' or 'or2'
        bits     input values in (a, b) order: a tuple/list like (0, 1) or a string like '01'
        corners  corner ids: an int, a sequence of ints, or a DataFrame/Series with a 'corner' column/values
        column   'leak_ml' (default, kcl sum), 'leak_ml_naive', 'leak_oracle' or 'leak_spice' (for comparisons)

    Returns a float array with one leakage (A) per requested corner, in the order given. The values come from
    data/gate_ml.csv (scripts/04d_gate_ml.py): the transistor models evaluated at that gate's SPICE node voltages at
    the same corner, i.e. exactly the Part B prediction. Reads the CSV once per column and caches it.
    """
    if gate not in GATES:
        raise KeyError(f"unknown gate {gate!r}; one of {sorted(GATES)}")
    key = bits if isinstance(bits, str) else "".join(str(int(v)) for v in bits)
    if len(key) != len(GATES[gate].inputs) or set(key) - {"0", "1"}:
        raise ValueError(f"{gate} needs {len(GATES[gate].inputs)} input bits, got {bits!r}")
    if isinstance(corners, pd.DataFrame):
        corners = corners["corner"] if "corner" in corners else corners.index
    ids = np.atleast_1d(np.asarray(corners, dtype=int))
    table = _cached_lookup(column)
    try:
        return table.loc[[(gate, key, int(c)) for c in ids]].to_numpy(float)
    except KeyError as e:
        raise KeyError(f"no {column} for {gate} inputs={key} at some of corners {ids.tolist()}; "
                       f"run scripts/04d_gate_ml.py") from e
