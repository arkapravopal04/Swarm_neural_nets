"""The drill notebook must stop, with a clear message, in a session whose libraries are mixed (26 Dec 2026)."""
import importlib.metadata
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cache_logger"))
import fire_drill as drill  # noqa: E402

PINS = {"transformers": "5.22.2", "peft": "0.21.3", "accelerate": "1.15.0"}
DECORATORS = {"torch._dynamo.decorators": SimpleNamespace()}


def check(monkeypatch, loaded, installed=PINS):
    cell = next(src for kind, src in drill.CELLS if kind == "code" and src.startswith("!pip"))
    pip, code = cell.split("\n", 1)
    assert all(f"{name}=={v}" in pip for name, v in PINS.items())
    monkeypatch.setattr(importlib.metadata, "version", lambda name: installed[name])
    mods = {k: v for k, v in sys.modules.items()
            if k.split(".")[0] not in PINS and not k.startswith("torch._dynamo")}
    monkeypatch.setattr(sys, "modules", {**mods, **loaded})
    exec(code, {})


@pytest.mark.parametrize("loaded", [
    {}, {"transformers": SimpleNamespace(__version__="5.22.2"),
         "torch._dynamo": SimpleNamespace(decorators=1), **DECORATORS}])
def test_a_clean_session_and_a_rerun_go_on(monkeypatch, loaded):
    check(monkeypatch, loaded)


@pytest.mark.parametrize("loaded, says", [
    ({"transformers": SimpleNamespace(__version__="5.20.0")}, "already loaded transformers 5.20.0"),
    (DECORATORS, "stopped half-way"),
    ({"torch._dynamo": SimpleNamespace(), **DECORATORS}, "stopped half-way")])
def test_a_mixed_session_stops(monkeypatch, loaded, says):
    with pytest.raises(AssertionError, match=says):
        check(monkeypatch, loaded)


def test_a_failed_install_stops(monkeypatch):
    with pytest.raises(AssertionError, match="the install failed"):
        check(monkeypatch, {}, {**PINS, "transformers": "5.20.0"})


def test_no_cell_hides_an_import_error():
    assert not any("except (ImportError" in src or "except ImportError" in src for _, src in drill.CELLS)
