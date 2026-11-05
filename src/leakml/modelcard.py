"""Read the PTM .pm file and render BSIM4 model cards with overridden process parameters."""
import re
from functools import lru_cache
from pathlib import Path

from . import REPO_ROOT, load_config

_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


@lru_cache(maxsize=None)
def _cards(model_path: str) -> dict:
    """Split the .pm file into {'nmos': text, 'pmos': text}, each starting at its '.model' line."""
    text = Path(model_path).read_text()
    parts = re.split(r"(?im)^(?=\.model\s)", text)
    cards = {}
    for p in parts:
        m = re.match(r"(?i)\.model\s+(\w+)\s+(nmos|pmos)", p)
        if m:
            cards[m.group(2).lower()] = p.strip() + "\n"
    if set(cards) != {"nmos", "pmos"}:
        raise ValueError(f"expected one nmos and one pmos card in {model_path}, got {list(cards)}")
    return cards


def _param_regex(name: str) -> re.Pattern:
    # \b before the name and '=' after it, so 'xj' does not match 'xjbvs' and 'u0' does not match 'ua'.
    return re.compile(rf"(?i)(\b{name}\s*=\s*)({_NUM})")


def default_model_path() -> str:
    return str(REPO_ROOT / load_config()["model_file"])


def nominal_params(dev: str, params=None, model_path: str | None = None) -> dict:
    """Nominal values of the process params for 'nmos' or 'pmos', read from the model file."""
    params = params or load_config()["process_params"]
    card = _cards(model_path or default_model_path())[dev]
    out = {}
    for p in params:
        hits = _param_regex(p).findall(card)
        if len(hits) != 1:
            raise ValueError(f"{dev}: expected exactly one '{p}' in model card, found {len(hits)}")
        out[p] = float(hits[0][1])
    return out


def render_card(dev: str, overrides: dict, model_path: str | None = None) -> str:
    """Model card text for 'nmos'/'pmos' with the given params replaced. Model name stays 'nmos'/'pmos'.

    The config's `model_numeric_overrides` (rgatemod=0, rbodymod=0) are always applied. Always build
    netlists through this function so every part of the project simulates the same model.
    """
    card = _cards(model_path or default_model_path())[dev]
    overrides = {**load_config().get("model_numeric_overrides", {}), **overrides}
    for name, val in overrides.items():
        card, n = _param_regex(name).subn(lambda m: f"{m.group(1)}{val:.10g}", card)
        if n != 1:
            raise ValueError(f"{dev}: '{name}' replaced {n} times, expected 1")
    return card
