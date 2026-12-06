import pytest


@pytest.fixture
def tmp(tmp_path):
    """Scratch directory as a str; the script-style tests (python tests/test_x.py) receive one the same way."""
    return str(tmp_path)


@pytest.fixture(autouse=True)
def _tiny_backbone(request, monkeypatch):
    """test_score.py uses a tiny random VideoMAE instead of downloading the real one (its __main__ block does the same)."""
    if request.module.__name__ == "test_score":
        monkeypatch.setattr(request.module.features, "load_backbone", request.module.tiny_backbone)
