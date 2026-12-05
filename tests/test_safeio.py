import json

import numpy as np
import pytest

from qbc import safeio


def test_write_once_and_refuse_overwrite(tmp_path):
    p = tmp_path / "a" / "x.json"
    safeio.write_json_new(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    with pytest.raises(FileExistsError):
        safeio.write_json_new(p, {"a": 2})
    assert json.loads(p.read_text()) == {"a": 1}
    assert not list(p.parent.glob(".inflight.*"))


def test_npz_npy_torch_and_versioned(tmp_path):
    safeio.save_npz_new(tmp_path / "a.npz", x=np.arange(3))
    safeio.save_npy_new(tmp_path / "b.npy", np.ones(2))
    with pytest.raises(FileExistsError):
        safeio.save_npy_new(tmp_path / "b.npy", np.zeros(2))
    assert np.load(tmp_path / "b.npy").sum() == 2
    p = tmp_path / "r.csv"
    p.write_text("x")
    assert safeio.versioned_path(p).name == "r__v2.csv"


def test_append_log_keeps_everything(tmp_path):
    a = safeio.AppendLog(tmp_path, "log", "att1", flush_every=1)
    a.log("iter", {"loss": 1.0, "nested": {"m": 2}}, epoch=0, step=0)
    b = safeio.AppendLog(tmp_path, "log", "att2", flush_every=1)
    b.log("iter", {"loss": 0.5}, epoch=0, step=0)
    rows = safeio.read_jsonl(tmp_path / "log.jsonl")
    assert [r["attempt"] for r in rows] == ["att1", "att2"]
    lines = (tmp_path / "log.long.csv").read_text().strip().splitlines()
    assert lines[0].startswith("time,attempt") and len(lines) == 4  # header + loss, nested.m + loss


def test_unit_config_and_done(tmp_path):
    u = safeio.Unit("exp", "unit", {"a": 1}, root=tmp_path)
    assert not u.done
    with u.attempt_ctx():
        u.mark_done()
    u2 = safeio.Unit("exp", "unit", {"a": 1}, root=tmp_path)
    assert u2.done and u2.dir == u.dir
    u3 = safeio.Unit("exp", "unit", {"a": 2}, root=tmp_path)
    assert u3.dir != u.dir
    assert (u.dir / "attempts").exists()
