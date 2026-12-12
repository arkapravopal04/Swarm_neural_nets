import pytest


@pytest.fixture(autouse=True)
def _isolate_hive_serving_env(monkeypatch):
    """Default every test to legacy serving unless it explicitly opts into v2."""
    monkeypatch.delenv("HIVE_SERVING", raising=False)
