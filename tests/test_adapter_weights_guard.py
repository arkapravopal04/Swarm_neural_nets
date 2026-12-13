"""main._require_adapter_weights: an adapter folder without weights fails fast
(adapter/ in git keeps config only; the weights come from the Kaggle dataset)."""
import ast
import json
import os
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def main():
    """Just main._require_adapter_weights and its constant, lifted from the
    source: importing main.py pulls torch/faiss/sentence_transformers and
    caches modules other tests depend on."""
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    keep = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name == "_require_adapter_weights")
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "ADAPTER_WEIGHT_FILES" for t in n.targets))]
    assert len(keep) == 2, "main.py lost _require_adapter_weights or ADAPTER_WEIGHT_FILES"
    ns = {"os": os}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "main.py", "exec"), ns)
    return types.SimpleNamespace(**ns)


def test_folder_without_weights_raises(main, tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="no adapter weights"):
        main._require_adapter_weights(str(tmp_path))


def test_folder_with_weights_passes(main, tmp_path):
    (tmp_path / "adapter_model.safetensors").write_bytes(b"x")
    main._require_adapter_weights(str(tmp_path))


def test_none_means_base_model(main):
    main._require_adapter_weights("none")
    main._require_adapter_weights("NONE")


def test_notebook_code_cells_compile():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    for name in ("hive_kaggle.ipynb", "colony_gates_kaggle.ipynb"):
        nb = json.loads((root / name).read_text(encoding="utf-8"))
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] != "code":
                continue
            src = "".join(c["source"])
            src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))
            compile(src, f"{name}[{i}]", "exec")


def test_hive_notebook_wires_s0_and_thinker():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    nb = json.loads((root / "hive_kaggle.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "v2.1-lora-full-lr0.0002-s0/best" in src
    assert "thinker=Thinker(model, tokeniser, n=THINK_N, settle=THINK_SETTLE) if THINK_FIRST else None" in src
