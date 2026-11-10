"""Part B step 3: gate leakage from the Part A transistor models (the "gate model" Part C sums).

For each gate / input combination / corner the ML side works out its OWN node voltages (TA ruling 2026-11-10,
docs/decisions.md): the output and internal nodes (x, y, nand_out, nor_out) are solved so that the currents the
transistor models predict into every terminal on each node sum to zero (Kirchhoff's current law). Inputs sit at exactly
0 or VDD. Then every transistor gets its terminal voltages, the models predict its currents, and they are summed into
the gate leakage. Nothing from the gate SPICE run is used by the ML side; SPICE node voltages are only compared
against (`nodes="spice"` reproduces the earlier method that took them from SPICE, kept for the comparison).

Node solve (`solve_node_voltages`): Gauss-Seidel over the gate's nodes; each node is a vectorised bisection on [0, VDD]
over all corners (the current flowing from a node into its devices rises monotonically with the node voltage).
Starting guess: outputs at their logic level, stack nodes at the rail they are joined to by an ON transistor.
The inverter inside AND2/OR2 has its gate on a solved node; the models exist only for a gate at exactly 0 or VDD, so
`ml_predictor` evaluates those two transistors with the gate at its logic level (at the solution that node is within
~1e-5 V of the rail). This is a limit of the transistor models, not of the solve.

Leakage definition (TA, docs/decisions.md): total current flowing into the circuit from every node held at VDD, i.e.
the VDD rail plus every input at logic 1. Two ways to sum it, identical in exact arithmetic:

    naive  sum the predicted into-device current at every transistor terminal on the VDD rail or a high input.
    kcl    (default; Aryan's composition rule, CLAUDE.md) also treat as "at VDD" every node joined to a VDD node by a
           transistor with |Vds| < 1 mV, count every terminal on those nodes, and for a transistor whose drain AND
           source are both at VDD count its drain + source current as -(ig + ib) (its own Kirchhoff law) instead of the
           predicted id + is.

Why kcl: an ON transistor inside a gate sits at |Vds| ~ 1e-7..1e-4 V. Its id/is there are the tiny channel current
carrying the OFF side's leakage, so a small relative model error becomes a large error in the gate sum. Adding a node
that is not a source changes nothing exactly (the currents into an internal node sum to zero), but it lets the sum
use the well-conditioned currents (the OFF device's channel current, ig, ib) instead. With ML-solved node voltages
the models satisfy KCL at every node by construction, so the two sums agree; with SPICE node voltages they do not.

Usage:
    from leakml.gate_ml import gate_ml, load_corners
    from leakml.gates import load_gate_spice
    df = gate_ml(load_gate_spice(), load_corners())       # ML-solved nodes: v_<net>_ml, leak_ml, leak_ml_naive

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
ALL_NETS = ("out", "x", "y", "nand_out", "nor_out")  # every solved net any gate has (gate_spice.csv: v_<net>)
SOLVE_TOL = 1e-10      # V: node solve stops when no node moves more than this in a sweep
SOLVE_MAX_SWEEPS = 200
SOLVE_ITERS = 60       # bisection steps per node per sweep (VDD / 2^60 is below float64 resolution)
METHODS = ("kcl", "naive")
CURRENTS = ("id", "ig", "is", "ib")

# predictor(dev, vd=, vg=, vs=, vb=, vdd=, temp=, w=, vth0=, toxe=, ndep=, u0=, xj=) -> {'id','ig','is','ib'} arrays,
# currents in A, positive INTO the device terminal.
Predictor = Callable[..., dict]


def load_corners(path=None) -> pd.DataFrame:
    """data/corners.csv indexed by corner id."""
    return pd.read_csv(path or REPO_ROOT / "data" / "corners.csv").set_index("corner")


def ml_predictor(dev: str, **kw) -> dict:
    """The Part A transistor models (leakml.predict.predict_fet). Imported lazily: it needs torch.

    The models exist only for a gate at exactly 0 or VDD, so the gate is taken at its logic level. This matters only
    for the inverter inside AND2/OR2, whose gate is a solved node (within ~1e-5 V of the rail at the solution; during
    the node solve it is probed anywhere in [0, VDD]).
    """
    from .predict import predict_fet
    kw = dict(kw)
    vdd = np.asarray(kw["vdd"], float)
    kw["vg"] = np.where(np.asarray(kw["vg"], float) > 0.5 * vdd, vdd, 0.0)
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


def fixed_voltages(gate: Gate, bits: tuple, runs: pd.DataFrame) -> dict:
    """Rails and inputs (exactly 0 or VDD), per run."""
    vdd = runs["vdd"].to_numpy(float)
    V = {"vdd": vdd, "0": np.zeros(len(runs))}
    for inp, v in zip(gate.inputs, bits):
        V[inp] = vdd * v
    return V


def spice_voltages(gate: Gate, bits: tuple, runs: pd.DataFrame) -> dict:
    """Rails, inputs, and the gate SPICE output/internal node voltages (for the comparison only)."""
    V = fixed_voltages(gate, bits, runs)
    for net in gate.nets:
        V[net] = runs[f"v_{net}"].to_numpy(float)
    return V


def _logic_values(gate: Gate, bits: tuple) -> dict:
    """Logic value of every net that has one (inputs, out, nand_out, nor_out)."""
    val = dict(zip(gate.inputs, bits))
    val["out"] = gate.logic(*bits)
    a, b = (bits + (0,))[:2]
    if "nand_out" in gate.nets:
        val["nand_out"] = 1 - (a & b)
    if "nor_out" in gate.nets:
        val["nor_out"] = 1 - (a | b)
    return val


def _is_on(f, val: dict) -> bool:
    """ON/OFF from the logic value of the transistor's gate net (always an input or a first-stage output)."""
    g = val[f.g]
    return bool(g) if f.dev == "nmos" else not g


def fet_cases(gate: Gate, bits: tuple) -> dict:
    """{transistor name: Part A case ('nmos_on', 'pmos_off', ...)} for one input combination."""
    val = _logic_values(gate, bits)
    return {f.name: f"{f.dev}_{'on' if _is_on(f, val) else 'off'}" for f in gate.fets}


def initial_guess(gate: Gate, bits: tuple, V: dict) -> dict:
    """Starting node voltages: logic levels for outputs; a stack node takes the voltage of the node an ON transistor
    joins it to; anything else starts at VDD/2."""
    vdd = V["vdd"]
    val = _logic_values(gate, bits)
    V = dict(V)
    for net in gate.nets:
        if net in val:
            V[net] = vdd * val[net]
    unknown = [n for n in gate.nets if n not in V]
    for _ in range(len(gate.fets)):
        for f in gate.fets:
            if _is_on(f, val):
                if f.s in unknown and f.d in V:
                    V[f.s] = V[f.d]
                    unknown.remove(f.s)
                elif f.d in unknown and f.s in V:
                    V[f.d] = V[f.s]
                    unknown.remove(f.d)
    for net in unknown:
        V[net] = 0.5 * vdd
    return V


def _context(runs: pd.DataFrame, corners: pd.DataFrame) -> dict:
    c = corners.loc[runs["corner"].to_numpy()]
    ctx = {"vdd": runs["vdd"].to_numpy(float), "temp": runs["temp"].to_numpy(float), "w": widths()}
    for dev, p in (("nmos", "n_"), ("pmos", "p_")):
        ctx[dev] = {k: c[p + k].to_numpy(float) for k in PROCESS_PARAMS}
    return ctx


def _fet(f, V: dict, ctx: dict, predictor: Predictor) -> dict:
    return predictor(f.dev, vd=V[f.d], vg=V[f.g], vs=V[f.s], vb=V[f.b], vdd=ctx["vdd"], temp=ctx["temp"],
                     w=ctx["w"][f.dev], **ctx[f.dev])


def fet_currents(gate: Gate, V: dict, runs: pd.DataFrame, corners: pd.DataFrame,
                 predictor: Predictor = ml_predictor) -> dict:
    """{transistor name: {'id','ig','is','ib'}} for every transistor of the gate, per run."""
    ctx = _context(runs, corners)
    return {f.name: _fet(f, V, ctx, predictor) for f in gate.fets}


def node_residual(gate: Gate, node: str, V: dict, ctx: dict, predictor: Predictor = ml_predictor) -> np.ndarray:
    """Current flowing from `node` into all device terminals on it. KCL: zero at the solution; rises with V[node]."""
    r = np.zeros(len(ctx["vdd"]))
    for f in gate.fets:
        terms = [t for t, n in f.terminals.items() if n == node]
        if terms:
            I = _fet(f, V, ctx, predictor)
            r = r + sum(I["i" + t] for t in terms)
    return r


def solve_node_voltages(gate: Gate, bits: tuple, runs: pd.DataFrame, corners: pd.DataFrame,
                        predictor: Predictor = ml_predictor, tol: float = SOLVE_TOL,
                        max_sweeps: int = SOLVE_MAX_SWEEPS, iters: int = SOLVE_ITERS) -> tuple[dict, dict]:
    """ML-side node voltages: every output/internal node solved so the predicted currents satisfy KCL.

    Returns (V, info). V has the rails, inputs and solved nets; info has 'sweeps', 'converged' (bool) and
    'residual' (per run, the largest |KCL residual| over the solved nodes, in A).
    """
    ctx = _context(runs, corners)
    vdd = ctx["vdd"]
    V = initial_guess(gate, bits, fixed_voltages(gate, bits, runs))
    order = list(gate.internal) + ["out"]  # follow the signal: stack/first-stage nodes, then the output
    converged = False
    for sweep in range(1, max_sweeps + 1):
        change = 0.0
        for node in order:
            lo, hi = np.zeros_like(vdd), vdd.copy()
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                up = node_residual(gate, node, {**V, node: mid}, ctx, predictor) > 0
                hi = np.where(up, mid, hi)
                lo = np.where(up, lo, mid)
            new = 0.5 * (lo + hi)
            change = max(change, float(np.abs(new - V[node]).max()))
            V[node] = new
        if change < tol:
            converged = True
            break
    residual = np.max([np.abs(node_residual(gate, n, V, ctx, predictor)) for n in order], axis=0)
    return V, {"sweeps": sweep, "converged": converged, "residual": residual}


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


def kcl_coefficients(gate: Gate, bits: tuple, V: dict) -> dict:
    """The kcl sum written as weights on each transistor current: leak = sum over fets and k of coef[fet][k] * I[fet][k].

    Returns {fet name: {'id','ig','is','ib': per-run array of 0/+1/-1}}. Same rule as `compose(..., "kcl")`; used by
    the error analysis to say which transistor and which current a gate's leakage (and its error) comes from. In this
    form an ON device whose drain and source are both at VDD contributes -(ig + ib): its gate-oxide and junction
    current, which is physically what leaks through it.
    """
    n = len(V["vdd"])
    at = vdd_potential_nets(gate, bits, V)
    out = {}
    for f in gate.fets:
        both = at[f.d] & at[f.s]
        c = {k: np.zeros(n) for k in CURRENTS}
        c["id"] += np.where(both, 0.0, at[f.d])
        c["is"] += np.where(both, 0.0, at[f.s])
        c["ig"] += np.where(both, -1.0, 0.0) + at[f.g]
        c["ib"] += np.where(both, -1.0, 0.0) + at[f.b]
        out[f.name] = c
    return out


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
            predictor: Predictor = ml_predictor, nodes: str = "ml") -> pd.DataFrame:
    """ML gate leakage for every (gate, inputs, corner) row of the gate SPICE table.

    nodes="ml" (default, TA ruling): node voltages solved with `predictor` (KCL). nodes="spice": node voltages taken
    from the SPICE table (the earlier method; for comparisons). Either way the gate SPICE currents are never used.

    Returns one row per input row: run keys, vdd, temp, out_logic, leak_spice, v_<net>_spice for every net,
    v_<net>_ml (nodes="ml"; NaN where the gate has no such net), leak_ml (kcl) / leak_ml_naive for the requested
    methods, and for nodes="ml" solve_sweeps and kcl_residual_rel (largest |KCL residual| / leak_ml).
    """
    if nodes not in ("ml", "spice"):
        raise ValueError(f"nodes must be 'ml' or 'spice', got {nodes!r}")
    parts = []
    for (gname, inputs), runs in spice.groupby(["gate", "inputs"], sort=False):
        gate = GATES[gname]
        bits = tuple(int(ch) for ch in inputs)
        part = runs[["gate", "inputs", "corner", "vdd", "temp", "out_logic", "leak_spice"]].copy()
        for net in ALL_NETS:
            part[f"v_{net}_spice"] = runs[f"v_{net}"]
        if nodes == "ml":
            V, info = solve_node_voltages(gate, bits, runs, corners, predictor)
            if not info["converged"]:
                raise RuntimeError(f"{gname} {inputs}: node solve did not converge in {info['sweeps']} sweeps")
            for net in ALL_NETS:
                part[f"v_{net}_ml"] = V[net] if net in gate.nets else np.nan
        else:
            V = spice_voltages(gate, bits, runs)
        I = fet_currents(gate, V, runs, corners, predictor)
        for m in methods:
            part["leak_ml" if m == "kcl" else f"leak_ml_{m}"] = compose(gate, bits, V, I, m)
        if nodes == "ml":
            part["solve_sweeps"] = info["sweeps"]
            ref = part["leak_ml"] if "leak_ml" in part else part[f"leak_ml_{methods[0]}"]
            part["kcl_residual_rel"] = info["residual"] / np.abs(ref.to_numpy())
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
        column   'leak_ml' (default) or a comparison column, see below

    Returns a float array with one leakage (A) per requested corner, in the order given. The values come from
    data/gate_ml.csv (scripts/04d_gate_ml.py): the transistor models at node voltages the ML side solved itself
    (KCL), at the same corner, i.e. exactly the Part B prediction. No SPICE result goes into 'leak_ml'.
    Other columns: 'leak_ml_spicev' (models at the SPICE node voltages), 'leak_oracle' (single-FET SPICE at the
    SPICE node voltages), 'leak_spice'. Reads the CSV once per column and caches it.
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
