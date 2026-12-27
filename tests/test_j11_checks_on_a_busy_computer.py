"""J-11: a typed check that ran out of time says nothing about the answer."""
import sys
import time

import pytest

from test_h1246_root_causes import ROOT

sys.path.insert(0, ROOT)
from cache_logger import typed_checks_test as t  # noqa: E402


def forever(q):
    q.put(time.process_time())
    while True:
        pass


def asleep(q):
    q.put(time.process_time())
    time.sleep(300)


def answers(by_kind, monkeypatch):
    monkeypatch.setattr(t, "_run_one", lambda kind, spec, answer: by_kind[kind])
    return t.run_checks([{"type": k} for k in by_kind], 5)[0]


@pytest.mark.parametrize("got, want", [
    ({"ledger": (True, ""), "plug_back": (t.TIMEOUT, "")}, t.TIMEOUT),      # not "accepted"
    ({"plug_back": (t.TIMEOUT, "")}, t.TIMEOUT),                             # not "broken"
    ({"plug_back": (t.TIMEOUT, ""), "ledger": (False, "")}, False),          # a failed check settles it
    ({"ledger": (True, "")}, True), ({"ledger": (None, "")}, None)])
def test_a_time_out_leaves_the_answer_unknown(got, want, monkeypatch):
    assert answers(got, monkeypatch) is want or answers(got, monkeypatch) == want


def test_a_real_check_still_answers():
    ok, _ = t._run_one("sanity_bound", {"op": ">=", "value": 0}, 5)
    assert ok is True


def test_the_limit_counts_processor_time_not_waiting(monkeypatch):
    """A child that waits is not charged; one that computes for ever is stopped."""
    import multiprocessing as mp
    child = {}
    real = mp.get_context("spawn")
    monkeypatch.setattr(mp, "get_context", lambda kind: type("C", (), {
        "Queue": staticmethod(real.Queue),
        "Process": staticmethod(lambda target, args: real.Process(target=child["fn"], args=args[-1:]))}))
    monkeypatch.setattr(t, "CHECK_CPU_S", 3)
    child["fn"] = forever
    got, why = t._run_one("ledger", {}, 1)
    assert got == t.TIMEOUT and "of processor time" in why
    monkeypatch.setattr(t, "CHECK_WALL_S", 6)
    child["fn"] = asleep
    got, why = t._run_one("ledger", {}, 1)
    assert got == t.TIMEOUT and "on the processor" in why


def test_the_hash_changes_with_the_checker(tmp_path, monkeypatch):
    one = t.checker_hash()
    assert one == t.checker_hash()
    copy = tmp_path / "x.py"
    copy.write_bytes(open(t.__file__, "rb").read().replace(b"\r\n", b"\n") + b"\n# a new rule\n")
    monkeypatch.setattr(t, "__file__", str(copy))
    assert t.checker_hash() != one


def test_typed_checks_notebook_has_cell_ids_and_no_swallowed_imports(tmp_path):
    import json
    arm = dict(t.ARMS[False], nb=tmp_path / "tc.ipynb")
    t.write_notebook([{"id": "T3-01", "item": "T3-01", "prompt_sha": "a", "prompt": "p"}], arm)
    nb = json.loads(arm["nb"].read_text(encoding="utf-8"))
    assert len({c.get("id") for c in nb["cells"]}) == len(nb["cells"]) and all(c.get("id") for c in nb["cells"])
    whole = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "is_torchao_available" not in whole and "except (ImportError" not in whole


def test_score_replies_hash_does_not_depend_on_jsonl_row_order(tmp_path, monkeypatch, capsys):
    import json
    from types import SimpleNamespace
    two = t.items()[:2]
    rows = [{"item": it, "reply": '[{"type": "sanity_bound", "op": ">=", "value": 0}]'} for it in two]
    p1, p2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    p1.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    p2.write_text("\n".join(json.dumps(r) for r in reversed(rows)) + "\n", encoding="utf-8")
    monkeypatch.setattr(t, "run_checks", lambda specs, ans, task_text=None: (True, [("pass", "ok")]))
    t.score(SimpleNamespace(results=p1, report=tmp_path / "r1.md"))
    h1 = capsys.readouterr().out.splitlines()[0]
    t.score(SimpleNamespace(results=p2, report=tmp_path / "r2.md"))
    h2 = capsys.readouterr().out.splitlines()[0]
    assert h1 == h2 and "replies " in h1

