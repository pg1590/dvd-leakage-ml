"""ngspice runner shared by Parts A, B and C.

Usage pattern:
    text = build_netlist(title, body_lines, temp_c, model_cards)   # or write your own netlist text
    result = run_op(text, ["i(vd)", "v(x)"])                        # {'i(vd)': -1.2e-12, 'v(x)': 0.03}
    results = run_many([text1, text2, ...], probes)                 # parallel; failed runs -> None

Sign convention: ngspice reports I(Vx) as the current flowing from the source's + node, through the
source, to its - node. With a source wired from a device terminal (+) to ground (-), the current
flowing INTO the device terminal is -I(Vx). Use `into_device()` for that conversion.
"""
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from . import load_config

_LINE = re.compile(r"^\s*(\S+)\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$")


def spice_options() -> str:
    return load_config()["spice_options"]


def build_netlist(title: str, body: list[str], temp_c: float, model_cards: list[str]) -> str:
    """Wrap circuit lines with the required options, the temperature and inline model cards."""
    return "\n".join(
        [f"* {title}", spice_options(), f".temp {temp_c:.10g}", *model_cards, *body, ".end", ""]
    )


def _control_block(probes: list[str]) -> str:
    return "\n".join([".control", "set numdgt=12", "op", "print " + " ".join(probes), "quit", ".endc"])


def run_op(netlist: str, probes: list[str], timeout: float = 60.0) -> dict | None:
    """Run a DC operating point and return {probe: value}. Returns None if ngspice fails.

    `netlist` must end with '.end'; the control block is inserted just before it.
    `probes` are ngspice expressions such as 'i(vd)' or 'v(x)' (lower case).
    """
    probes = [p.lower() for p in probes]
    head, sep, tail = netlist.rpartition(".end")
    if not sep:
        raise ValueError("netlist must contain a final '.end'")
    text = head + _control_block(probes) + "\n.end\n"
    with tempfile.NamedTemporaryFile("w", suffix=".cir", delete=False) as f:
        f.write(text)
        path = f.name
    try:
        proc = subprocess.run(
            ["ngspice", "-b", path], capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return None
    finally:
        os.unlink(path)
    values = {}
    for line in proc.stdout.splitlines():
        m = _LINE.match(line)
        if m and m.group(1).lower() in probes:
            values[m.group(1).lower()] = float(m.group(2))
    if set(values) != set(probes):
        return None
    return values


def run_many(netlists: list[str], probes: list[str], n_jobs: int | None = None) -> list[dict | None]:
    """Run many operating points in parallel (threads drive separate ngspice processes)."""
    n_jobs = n_jobs or os.cpu_count() or 4
    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        return list(ex.map(lambda t: run_op(t, probes), netlists))


def into_device(i_source: float) -> float:
    """Convert ngspice I(Vx) of a terminal source to the current flowing into the device terminal."""
    return -i_source
