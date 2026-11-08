"""Parts B and C: static CMOS gate definitions, gate netlists and gate-level SPICE leakage.

Each gate is described once, as data (`GATES`). The SPICE netlists (here) and the ML composition (Part B step 3)
both read the same description, so they cannot disagree about which transistor sits on which net.

Net names inside a gate:
    vdd       supply rail                 0         ground
    a, b      inputs (INV has only a)     out       gate output
    x         node between the two series NMOS of a NAND2 (also inside AND2)
    y         node between the two series PMOS of a NOR2 (also inside OR2)
    nand_out  NAND2 output inside AND2    nor_out   NOR2 output inside OR2

Stack order (it matters for AB=01 vs 10, see docs/decisions.md):
    NAND2: MNA (gate a) is the top NMOS, drain on out, source on x; MNB (gate b) is the bottom NMOS, x to ground.
    NOR2:  MPA (gate a) is the top PMOS, source on vdd, drain on y; MPB (gate b) is the bottom PMOS, y to out.
Every NMOS body is on ground and every PMOS body on vdd, as in the Part A cases.

Leakage (TA definition, docs/decisions.md): total current flowing into the circuit from every node held at VDD,
i.e. the VDD rail plus every input at logic 1. Each input has its own voltage source so its current can be read.
"""
import itertools
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import REPO_ROOT, load_config
from .modelcard import render_card
from .spice import build_netlist, run_many

RAILS = ("vdd", "0")
PROCESS_PARAMS = ("vth0", "toxe", "ndep", "u0", "xj")


@dataclass(frozen=True)
class Fet:
    name: str
    dev: str  # 'nmos' or 'pmos'
    d: str
    g: str
    s: str
    b: str

    @property
    def terminals(self) -> dict:
        return {"d": self.d, "g": self.g, "s": self.s, "b": self.b}


@dataclass(frozen=True)
class Gate:
    name: str
    inputs: tuple            # input net names, in the order of the input bit string ('ab' -> A first)
    internal: tuple          # internal nets other than 'out' (recorded from SPICE for the ML step)
    fets: tuple
    logic: Callable[..., int]

    def patterns(self) -> list[tuple]:
        """All input combinations as bit tuples, e.g. (0, 1) means A=0, B=1."""
        return list(itertools.product((0, 1), repeat=len(self.inputs)))

    @property
    def nets(self) -> tuple:
        """Every net whose voltage SPICE solves for (output first)."""
        return ("out",) + self.internal


def _inv(inp: str, out: str, suffix: str) -> tuple:
    return (Fet(f"MP{suffix}", "pmos", out, inp, "vdd", "vdd"),
            Fet(f"MN{suffix}", "nmos", out, inp, "0", "0"))


def _nand2(out: str) -> tuple:
    return (Fet("MPA", "pmos", out, "a", "vdd", "vdd"),
            Fet("MPB", "pmos", out, "b", "vdd", "vdd"),
            Fet("MNA", "nmos", out, "a", "x", "0"),
            Fet("MNB", "nmos", "x", "b", "0", "0"))


def _nor2(out: str) -> tuple:
    return (Fet("MPA", "pmos", "y", "a", "vdd", "vdd"),
            Fet("MPB", "pmos", out, "b", "y", "vdd"),
            Fet("MNA", "nmos", out, "a", "0", "0"),
            Fet("MNB", "nmos", out, "b", "0", "0"))


GATES = {
    "inv": Gate("inv", ("a",), (), _inv("a", "out", "A"), lambda a: 1 - a),
    "nand2": Gate("nand2", ("a", "b"), ("x",), _nand2("out"), lambda a, b: 1 - (a & b)),
    "nor2": Gate("nor2", ("a", "b"), ("y",), _nor2("out"), lambda a, b: 1 - (a | b)),
    "and2": Gate("and2", ("a", "b"), ("x", "nand_out"), _nand2("nand_out") + _inv("nand_out", "out", "I"),
                 lambda a, b: a & b),
    "or2": Gate("or2", ("a", "b"), ("y", "nor_out"), _nor2("nor_out") + _inv("nor_out", "out", "I"),
                lambda a, b: a | b),
}
GATE_ORDER = ["inv", "nand2", "nor2", "and2", "or2"]


def cases() -> list[tuple[str, tuple]]:
    """The spec's 18 gate/input cases as (gate name, bit tuple)."""
    return [(g, bits) for g in GATE_ORDER for bits in GATES[g].patterns()]


def bits_str(bits: tuple) -> str:
    return "".join(str(int(v)) for v in bits)


def widths(cfg: dict | None = None) -> dict:
    """Transistor widths inside gates (config.yaml -> gate_sizing), in metres."""
    cfg = cfg or load_config()
    gs, lmin = cfg["gate_sizing"], cfg["lmin"]
    return {"nmos": gs["wn_mult"] * lmin, "pmos": gs["wp_mult"] * lmin}


def device_params(corner: dict, dev: str) -> dict:
    """The corner's process params for 'nmos' or 'pmos', without the n_/p_ prefix."""
    prefix = "n_" if dev == "nmos" else "p_"
    return {p: float(corner[prefix + p]) for p in PROCESS_PARAMS}


def corner_cards(corner: dict) -> list[str]:
    """NMOS and PMOS model cards for one corner (all NMOS share one draw, all PMOS another)."""
    return [render_card(dev, device_params(corner, dev)) for dev in ("nmos", "pmos")]


def fet_lines(gate: Gate, nets: dict | None = None, prefix: str = "", cfg: dict | None = None) -> list[str]:
    """Transistor lines of one gate.

    Standalone gate (Part B, `gate_netlist`): call with no `nets` and no `prefix`; nets keep the gate's own names.

    Gate instance inside a bigger circuit (Part C): give BOTH `nets` and `prefix`.
      - `nets` must map every input and 'out' to circuit nets, e.g. {'a': 'A0', 'b': 'B0', 'out': 'G0'}.
        A missing entry raises: otherwise the instance would silently keep the bare name ('a', 'out') and be
        shorted to every other instance that did the same.
      - `prefix` (e.g. 'MU1_') is added to the transistor names and to internal nets (x, y, nand_out, nor_out)
        that are not mapped, so instances never share internal nodes. It must start with 'M': SPICE reads the
        element type from the first letter, so 'U1_MPA' would be a URC line, not a transistor (found by Nilu).
      - Rails ('vdd', '0') stay as they are unless mapped. Internal nets may be mapped too.
    """
    nets = dict(nets or {})
    instance = bool(nets) or bool(prefix)
    allowed = set(gate.inputs) | {"out"} | set(gate.internal) | set(RAILS)
    unknown = sorted(set(nets) - allowed)
    if unknown:
        raise ValueError(f"{gate.name}: nets has unknown keys {unknown}; allowed: {sorted(allowed)}")
    if instance:
        if not prefix:
            raise ValueError(f"{gate.name}: a gate instance needs a prefix (e.g. 'MU1_') so its transistor names "
                             f"and internal nets are unique")
        if prefix[0] not in "Mm":
            raise ValueError(f"{gate.name}: prefix {prefix!r} must start with 'M' (SPICE takes the element type from "
                             f"the first letter of the transistor name)")
        missing = [n for n in (*gate.inputs, "out") if n not in nets]
        if missing:
            raise ValueError(f"{gate.name} instance '{prefix}': nets must map {missing} to circuit nets")
    w = widths(cfg)
    lmin = (cfg or load_config())["lmin"]

    def net(n: str) -> str:
        if n in nets:
            return nets[n]
        if n in RAILS or n in gate.inputs or n == "out":
            return n
        return prefix + n

    return [f"{prefix}{f.name} {net(f.d)} {net(f.g)} {net(f.s)} {net(f.b)} {f.dev} "
            f"W={w[f.dev]:.10g} L={lmin:.10g}" for f in gate.fets]


def gate_netlist(gate: Gate, bits: tuple, corner: dict, cfg: dict | None = None) -> str:
    """Complete SPICE netlist of one gate, one input combination, one corner.

    The VDD rail and each input have their own source to ground; inputs sit at exactly 0 or VDD.
    """
    vdd = float(corner["vdd"])
    body = [f"Vdd vdd 0 {vdd:.10g}"]
    body += [f"V{inp} {inp} 0 {vdd * v:.10g}" for inp, v in zip(gate.inputs, bits)]
    body += fet_lines(gate, cfg=cfg)
    title = f"{gate.name.upper()} inputs={bits_str(bits)} corner={int(corner.get('corner', -1))}"
    return build_netlist(title, body, float(corner["temp"]), corner_cards(corner))


def gate_probes(gate: Gate) -> list[str]:
    return ["i(vdd)"] + [f"i(v{inp})" for inp in gate.inputs] + [f"v({n})" for n in gate.nets]


def spice_leakage(isrc_vdd: float, isrc_inputs: list, bits: tuple) -> float:
    """Leakage = current pushed INTO the circuit by the VDD rail plus by every input at logic 1.

    `isrc_inputs` is in the same order as `bits`. Inputs at 0 are not counted: current flowing out of the circuit
    into a grounded input already entered through the VDD rail.
    """
    return isrc_vdd + sum(i for i, v in zip(isrc_inputs, bits) if v)


def _row(gate: Gate, bits: tuple, corner: dict, res: dict | None) -> dict:
    vdd = float(corner["vdd"])
    row = {"gate": gate.name, "inputs": bits_str(bits),
           "a": bits[0], "b": bits[1] if len(bits) > 1 else np.nan,
           "corner": int(corner["corner"]), "vdd": vdd, "temp": float(corner["temp"]),
           "out_logic": gate.logic(*bits)}
    for n in ("out", "x", "y", "nand_out", "nor_out"):
        row[f"v_{n}"] = res[f"v({n})"] if (res and n in gate.nets) else np.nan
    # ngspice I(V) is positive flowing from the circuit into the source's + node, so the current a source
    # pushes INTO the circuit is -I(V).
    row["isrc_vdd"] = -res["i(vdd)"] if res else np.nan
    for inp in ("a", "b"):
        row[f"isrc_{inp}"] = -res[f"i(v{inp})"] if (res and inp in gate.inputs) else np.nan
    row["leak_spice"] = (spice_leakage(row["isrc_vdd"], [row[f"isrc_{inp}"] for inp in gate.inputs], bits)
                         if res else np.nan)
    row["v_out_err"] = row["v_out"] - vdd * row["out_logic"]
    return row


GATE_SPICE_COLUMNS = ["gate", "inputs", "a", "b", "corner", "vdd", "temp", "out_logic",
                      "v_out", "v_x", "v_y", "v_nand_out", "v_nor_out",
                      "isrc_vdd", "isrc_a", "isrc_b", "leak_spice", "v_out_err"]


def load_gate_spice(path=None) -> pd.DataFrame:
    """Read data/gate_spice.csv. Use this rather than a bare read_csv: 'inputs' must stay a string ('01', not 1)."""
    return pd.read_csv(path or REPO_ROOT / "data" / "gate_spice.csv", dtype={"inputs": str})


def simulate_gates(corners: pd.DataFrame, which: list | None = None, n_jobs: int | None = None) -> pd.DataFrame:
    """SPICE every (gate, inputs) case in `which` (default: all 18) at every corner. One row per run.

    Failed ngspice runs give NaN voltages/currents; the caller decides what to do with them.
    """
    which = which or cases()
    corner_rows = corners.to_dict("records")
    jobs = [(GATES[g], bits, c) for g, bits in which for c in corner_rows]
    rows = []
    # Group by gate so every batch shares one probe list.
    for gname in dict.fromkeys(g for g, _ in which):
        gjobs = [j for j in jobs if j[0].name == gname]
        res = run_many([gate_netlist(g, bits, c) for g, bits, c in gjobs], gate_probes(GATES[gname]), n_jobs)
        rows += [_row(g, bits, c, r) for (g, bits, c), r in zip(gjobs, res)]
    return pd.DataFrame(rows, columns=GATE_SPICE_COLUMNS)
