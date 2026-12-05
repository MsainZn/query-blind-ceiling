import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before any CUDA call (determinism tests)
os.environ.setdefault("QBC_STRICT", "1")  # tests see every error; test_robust checks the keep-going mode
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))


@pytest.fixture()
def work(tmp_path, monkeypatch):
    w = tmp_path / "work"
    w.mkdir()
    monkeypatch.setenv("QBC_WORK", str(w))
    monkeypatch.setenv("TORCH_HOME", str(w / "weights" / "torch"))
    monkeypatch.setenv("HF_HOME", str(w / "weights" / "hf"))
    from qbc.experiments import common
    common._GRAPHS.clear()
    return w
