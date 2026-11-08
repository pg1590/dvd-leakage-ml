"""Part C: 3-bit carry-lookahead adder built from the Part B gates. Design: docs/decisions.md (2026-11-08, Nilu).

Inputs a0..a2, b0..b2, cin (128 vectors); outputs s0..s2, cout. 39 gates: 9 AND2, 6 OR2, 24 NAND2 (XOR = 4 NAND2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .gates import GATES, corner_cards, fet_lines
from .spice import build_netlist, run_many

INPUTS = ("a0", "a1", "a2", "b0", "b1", "b2", "cin")
OUTPUTS = ("s0", "s1", "s2", "cout")


@dataclass(frozen=True)
class Inst:
    name: str   # SPICE prefix; must start with 'M' (a 'U' prefix turns the transistor into a URC line)
    gate: str
    ins: tuple  # nets on the gate inputs, in (a, b) order
    out: str


def _xor(tag: str, a: str, b: str, out: str) -> list[Inst]:
    t = tag.lower()
    n1, n2, n3 = f"{t}_n1", f"{t}_n2", f"{t}_n3"
    return [Inst(f"M{tag}_1", "nand2", (a, b), n1),
            Inst(f"M{tag}_2", "nand2", (a, n1), n2),
            Inst(f"M{tag}_3", "nand2", (b, n1), n3),
            Inst(f"M{tag}_4", "nand2", (n2, n3), out)]


def _build() -> tuple:
    i = [Inst(f"MG{k}", "and2", (f"a{k}", f"b{k}"), f"g{k}") for k in range(3)]
    for k in range(3):
        i += _xor(f"XP{k}", f"a{k}", f"b{k}", f"p{k}")
    i += [Inst("MT_p0c0", "and2", ("p0", "cin"), "p0c0"),
          Inst("MC1", "or2", ("g0", "p0c0"), "c1"),
          Inst("MT_p1g0", "and2", ("p1", "g0"), "p1g0"),
          Inst("MT_p1p0c0", "and2", ("p1", "p0c0"), "p1p0c0"),
          Inst("MC2_t", "or2", ("p1g0", "p1p0c0"), "c2_t"),
          Inst("MC2", "or2", ("g1", "c2_t"), "c2"),
          Inst("MT_p2g1", "and2", ("p2", "g1"), "p2g1"),
          Inst("MT_p2p1g0", "and2", ("p2", "p1g0"), "p2p1g0"),
          Inst("MT_p2p1p0c0", "and2", ("p2", "p1p0c0"), "p2p1p0c0"),
          Inst("MC3_t1", "or2", ("g2", "p2g1"), "c3_t1"),
          Inst("MC3_t2", "or2", ("p2p1g0", "p2p1p0c0"), "c3_t2"),
          Inst("MC3", "or2", ("c3_t1", "c3_t2"), "cout")]
    for k, c in enumerate(("cin", "c1", "c2")):
        i += _xor(f"XS{k}", f"p{k}", c, f"s{k}")
    return tuple(i)


INSTANCES = _build()
NETS = tuple(x.out for x in INSTANCES)


def _check_structure() -> None:
    names = [x.name for x in INSTANCES]
    if len(set(names)) != len(names) or not all(n[0] in "Mm" for n in names):
        raise ValueError("instance names must be unique and start with 'M'")
    if any(n != n.lower() for x in INSTANCES for n in (*x.ins, x.out)):
        raise ValueError("net names must be lower case (ngspice reports them in lower case)")
    known = set(INPUTS)
    for x in INSTANCES:
        if x.gate not in GATES or len(x.ins) != len(GATES[x.gate].inputs):
            raise ValueError(f"{x.name}: bad gate {x.gate} / inputs {x.ins}")
        missing = [n for n in x.ins if n not in known]
        if missing:
            raise ValueError(f"{x.name}: inputs {missing} are not driven before this gate")
        if x.out in known:
            raise ValueError(f"{x.name}: net {x.out} has two drivers")
        known.add(x.out)


_check_structure()


def vector_bits(v: int) -> dict:
    """Vector 0..127 -> input bits. A = v & 7, B = (v >> 3) & 7, cin = v >> 6."""
    a, b, c = v & 7, (v >> 3) & 7, (v >> 6) & 1
    bits = {f"a{k}": (a >> k) & 1 for k in range(3)}
    bits |= {f"b{k}": (b >> k) & 1 for k in range(3)}
    bits["cin"] = c
    return bits


def vectors() -> list[int]:
    return list(range(2 ** len(INPUTS)))


def logic(v: int) -> dict:
    val = vector_bits(v)
    for x in INSTANCES:
        val[x.out] = GATES[x.gate].logic(*(val[n] for n in x.ins))
    return val


def gate_inputs(v: int) -> list[tuple[str, str, tuple]]:
    """(instance, gate, input bits in (a, b) order) of every gate for vector v."""
    val = logic(v)
    return [(x.name, x.gate, tuple(val[n] for n in x.ins)) for x in INSTANCES]


def check_adder() -> None:
    for v in vectors():
        val = logic(v)
        a, b, c = v & 7, (v >> 3) & 7, (v >> 6) & 1
        got = val["s0"] + 2 * val["s1"] + 4 * val["s2"] + 8 * val["cout"]
        if got != a + b + c:
            raise AssertionError(f"vector {v}: A={a} B={b} cin={c} gives {got}, expected {a + b + c}")


def cla_netlist(v: int, corner: dict, cfg: dict | None = None) -> str:
    vdd = float(corner["vdd"])
    bits = vector_bits(v)
    body = [f"Vdd vdd 0 {vdd:.10g}"]
    body += [f"V{n} {n} 0 {vdd * bits[n]:.10g}" for n in INPUTS]
    for x in INSTANCES:
        g = GATES[x.gate]
        body += fet_lines(g, nets=dict(zip(g.inputs, x.ins)) | {"out": x.out}, prefix=f"{x.name}_", cfg=cfg)
    title = f"3-bit CLA vector={v} ({''.join(str(bits[n]) for n in INPUTS)}) corner={int(corner.get('corner', -1))}"
    return build_netlist(title, body, float(corner["temp"]), corner_cards(corner))


def cla_probes() -> list[str]:
    return ["i(vdd)"] + [f"i(v{n})" for n in INPUTS] + [f"v({n})" for n in NETS]


def _row(v: int, corner: dict, res: dict | None) -> dict:
    vdd = float(corner["vdd"])
    bits = vector_bits(v)
    val = logic(v)
    row = {"vector": v, **bits, "corner": int(corner["corner"]), "vdd": vdd, "temp": float(corner["temp"])}
    # ngspice I(V) is positive flowing from the circuit into the source, so the current pushed IN is -I(V)
    row["isrc_vdd"] = -res["i(vdd)"] if res else np.nan
    for n in INPUTS:
        row[f"isrc_{n}"] = -res[f"i(v{n})"] if res else np.nan
    row["leak_spice"] = (row["isrc_vdd"] + sum(row[f"isrc_{n}"] for n in INPUTS if bits[n])) if res else np.nan
    row["v_net_err_absmax"] = max(abs(res[f"v({n})"] - vdd * val[n]) for n in NETS) if res else np.nan
    for n in OUTPUTS:
        row[f"v_{n}"] = res[f"v({n})"] if res else np.nan
    return row


CLA_SPICE_COLUMNS = ["vector", *INPUTS, "corner", "vdd", "temp", "isrc_vdd", *[f"isrc_{n}" for n in INPUTS],
                     "leak_spice", "v_net_err_absmax", *[f"v_{n}" for n in OUTPUTS]]


def simulate_cla(corners: pd.DataFrame, vecs: list[int] | None = None, n_jobs: int | None = None) -> pd.DataFrame:
    """SPICE every vector in `vecs` (default all 128) at every corner. Failed runs give NaN."""
    vecs = vectors() if vecs is None else vecs
    jobs = [(v, c) for c in corners.to_dict("records") for v in vecs]
    res = run_many([cla_netlist(v, c) for v, c in jobs], cla_probes(), n_jobs)
    return pd.DataFrame([_row(v, c, r) for (v, c), r in zip(jobs, res)], columns=CLA_SPICE_COLUMNS)
