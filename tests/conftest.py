"""No test may reach a network: urlopen is replaced by a function that fails loudly."""
import urllib.request

import pytest


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _blocked(*a, **k):
        raise AssertionError("network access attempted in a test")
    monkeypatch.setattr(urllib.request, "urlopen", _blocked)
