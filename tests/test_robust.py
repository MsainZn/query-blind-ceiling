"""A full run must not stop on one bad unit, and every step must work on every dataset.

test_every_step_on_every_dataset: the real configs (datasets, rules, samplers, protocols) with tiny sizes, on
fake versions of all six image datasets, through every step of run_all in order, with QBC_STRICT=1 so any
error fails the test.
test_one_failure_does_not_stop_the_rest: the failure of 25 Nov (E3 head on a dataset whose features were never
extracted) is recorded and skipped, and the other datasets finish.
"""
import copy

import pytest

from fakes import fake_breakhis, fake_cbis, fake_chexpert, fake_isic, fake_rfmid, fake_vindr, fake_xrv_labels
from qbc import safeio
from qbc.config import datasets_config, load_yaml
from qbc.data.prepare import prepare

IMAGE_SETS = ["isic2019", "breakhis", "cbis_ddsm", "rfmid", "vindr_cxr", "chexpert"]
EVAL = {"ks": [1, 5, 10], "lk_Ks": [4, 8], "lk_laws": ["uniform", "balanced", "pop"], "draws": 2, "chunk": 32,
        "seed": 0, "n_boot": 20, "delta": 0.05}
TINY = ["tiny_cnn", "tiny_cnn1"]


@pytest.fixture()
def all_prepared(work):
    raw = work / "raw"
    fake_isic(raw / "isic2019", n=160)
    fake_breakhis(raw / "breakhis")
    fake_cbis(raw / "cbis_ddsm")
    fake_rfmid(raw / "rfmid")
    ids = fake_xrv_labels(raw)
    fake_vindr(raw / "vindr_cxr", ids)
    fake_chexpert(raw / "chexpert")
    dsets = datasets_config()
    for n in IMAGE_SETS:
        dsets[n]["cache"] = {**dsets[n].get("cache", {}), "max_side": 48}
        if n == "chexpert":
            dsets[n]["options"]["n_images"] = 60
        prepare(n, dsets[n], work, workers=1)
    return dsets


def _cfg(name, **kw):
    c = load_yaml(f"{name}.yaml")
    c.update({"device": "cpu"})
    if "eval" in c:
        c["eval"] = {**c["eval"], **EVAL}
    c.update(kw)
    return c


def _e3(base, **kw):
    return _cfg(base, backbone="tiny_cnn", head_features="tiny_cnn", proj_dim=8, hidden_dim=16, batch_size=8, n_neg=7,
                epochs=1, image_size=32, amp="off", num_workers=0, n_train_queries=30, eval_loss_queries=16,
                seeds=[0], print_every=1000, beta_cf_n_boot=10, ckpt_every_epochs=1, **kw)


def test_every_step_on_every_dataset(all_prepared, work, monkeypatch):
    monkeypatch.setenv("QBC_STRICT", "1")
    dsets = all_prepared
    from qbc.experiments import (beta_cf, e0_ceilings, e1_query_blind, e2_evaluate, e2_extract, e2b_debias,
                                 e3_analyze, e3_train, e4_regret, e5_pibisa)
    # e0, on every configured dataset (label-only ones are simply not prepared here)
    rows = e0_ceilings.run(_cfg("e0"), dsets)
    assert {r["dataset"] for r in rows} == set(IMAGE_SETS)
    # e2x
    e2_extract.run(_cfg("e2", encoders=TINY, image_size=32, batch_size=16, num_workers=0, shard_size=64, amp="off"), dsets)
    assert len(list((work / "runs" / "e2_extract").glob("*/DONE.json"))) == 2 * len(IMAGE_SETS)
    # e1, e2, e2b
    e1_query_blind.run(_cfg("e1", head_encoders=["tiny_cnn"], folds=3, n_train_queries=30, convergence_Ks=[4, 64],
                            convergence_draws=1), dsets)
    e2_evaluate.run(_cfg("e2", encoders=TINY, n_train_queries=30), dsets)
    assert {safeio.read_json(p.parent / "config.json")["dataset"]
            for p in (work / "runs" / "e2_eval").glob("*/DONE.json")} == set(IMAGE_SETS)
    e2b_debias.run(_cfg("e2b", encoders=["tiny_cnn"], alphas=[0, 1.0], qbnorm_betas=[10],
                        nnn={"ks": [4], "alphas": [0.5]}, querybank_size=30, n_train_queries=30,
                        eval={**EVAL, "lk_Ks": [8], "lk_laws": ["uniform", "balanced"]}), dsets)
    # e3head, e3headpair, e3, e3pair with the real dataset lists, rules and samplers
    e3_train.run(_e3("e3_head"), dsets)
    e3_train.run(_e3("e3_head", anchor_law="pair"), dsets)
    ft = _e3("e3", samplers=["uniform", "inbatch"])
    e3_train.run(ft, dsets)
    e3_train.run({**copy.deepcopy(ft), "anchor_law": "pair", "datasets": ["cbis_ddsm", "rfmid"]}, dsets)
    heads = {safeio.read_json(p.parent / "config.json")["dataset"]
             for p in (work / "runs" / "e3").glob("*__head__*/final.json")}
    assert heads == set(load_yaml("e3_head.yaml")["datasets"])
    e3_analyze.run({"eval": EVAL, "mode": "head"}, dsets)
    e3_analyze.run({"eval": EVAL, "mode": "finetune"}, dsets)
    # beta, e4, e5
    assert beta_cf.run(_cfg("beta_cf", n_boot=20), dsets) is not None
    protos = [{**p, "K": 8} if p.get("metric") == "LK" else p for p in load_yaml("e4.yaml")["protocols"]]
    out = e4_regret.run(_cfg("e4", n_boot=10, protocols=protos), dsets)
    assert len(safeio.read_json(out / "e4_regret.json")) >= len(IMAGE_SETS)
    e5_pibisa.run(_cfg("e5", encoder="tiny_cnn", image_size=32, n_images=4, n_figure=2, mask_res=4, steps=3,
                       n_inits=1, blur_sigma=2.0), dsets)
    assert len(list((work / "runs" / "e5").glob("*/DONE.json"))) == len(load_yaml("e5.yaml")["datasets"])
    assert safeio.failures() == []


def test_one_failure_does_not_stop_the_rest(all_prepared, work, monkeypatch, capsys):
    monkeypatch.setenv("QBC_STRICT", "0")
    safeio.reset_failures()
    dsets = all_prepared
    from qbc import cli
    from qbc.experiments import e2_extract, e3_train
    # features for ISIC only, as on 25 Nov (the other sets were prepared after extraction ran)
    e2_extract.run({"datasets": ["isic2019"], "encoders": ["tiny_cnn"], "image_size": 32, "batch_size": 16,
                    "num_workers": 0, "shard_size": 64, "amp": "off", "device": "cpu"}, dsets)
    e3_train.run(_e3("e3_head", datasets=["breakhis", "isic2019"], samplers=["uniform", "pop"]), dsets)
    fails = safeio.failures()
    assert len(fails) == 1 and fails[0]["dataset"] == "breakhis" and "not extracted" in fails[0]["error"]
    done = list((work / "runs" / "e3").glob("isic2019__head__*/final.json"))
    assert len(done) == 2  # ISIC still trained, after the BreakHis failure
    assert cli.report_failures("e3") == 3
    rec = safeio.read_jsonl(work / "logs" / "failures.jsonl")
    assert rec and rec[-1]["dataset"] == "breakhis"
    assert cli.failures_report(work, "20000101T000000Z") == 3
    assert "breakhis" in capsys.readouterr().out
    safeio.reset_failures()
    # Ctrl+C is never swallowed
    with pytest.raises(KeyboardInterrupt):
        with safeio.keep_going("x"):
            raise KeyboardInterrupt


def test_preflight_reports_plan_and_blocks_on_disk(all_prepared, work, monkeypatch, capsys):
    import shutil
    from collections import namedtuple
    from qbc import preflight
    monkeypatch.setenv("QBC_ALLOW_CPU", "1")
    du = namedtuple("du", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: du(10**12, 0, 50 * 10**9))
    assert preflight.run(work, all_prepared, IMAGE_SETS + ["padchest"]) == 4
    out = capsys.readouterr().out
    assert "not enough disk" in out and "ckpt_every_epochs" in out and "padchest" in out and "NOT PREPARED" in out
    assert "TO DO" in out  # features not extracted yet
    monkeypatch.setattr(shutil, "disk_usage", lambda p: du(10**13, 0, 5 * 10**12))
    assert preflight.run(work, all_prepared, IMAGE_SETS) == 0


def test_smoke_subset_reads_raw_elsewhere(tmp_path, monkeypatch):
    """scripts/smoke.sh: QBC_SMOKE_N shrinks every split, QBC_RAW reads the real downloads, all in a new work dir."""
    from qbc.data.prepare import load_prepared, prepared_dir as prepare_dir_for_test
    real, smoke = tmp_path / "real", tmp_path / "smoke"
    fake_isic(real / "raw" / "isic2019", n=240)
    monkeypatch.setenv("QBC_WORK", str(smoke))
    monkeypatch.setenv("QBC_RAW", str(real / "raw"))
    monkeypatch.setenv("QBC_SMOKE_N", "60")
    cfg = datasets_config()["isic2019"]
    assert cfg["smoke_n"] == 60
    d = prepare("isic2019", cfg, smoke, workers=1)
    p = load_prepared("isic2019", cfg, smoke)
    assert 50 <= len(p.manifest) <= 70 and set(p.manifest["split"]) == {"train", "val", "test"}
    assert len(p.labels) == len(p.manifest) and d.is_relative_to(smoke)
    assert not (real / "prepared").exists()  # the real work dir is only read
    monkeypatch.delenv("QBC_SMOKE_N")
    assert "smoke_n" not in datasets_config()["isic2019"]
    assert prepare_dir_for_test("isic2019", datasets_config()["isic2019"], smoke) != d  # normal hashes unchanged


def test_kaggle_credentials_from_files(tmp_path, monkeypatch):
    from qbc.data.download import MissingCredentials, kaggle_auth
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    (tmp_path / "kaggle.json").write_bytes(b'\xef\xbb\xbf {"username":"u1","key":"abc123"}\r\n')  # Notepad BOM + CRLF
    assert kaggle_auth() == ("u1", "abc123")
    (tmp_path / "kaggle.json").write_text('{"username":"u1","key":"KGAT_xyz"}')
    with pytest.raises(MissingCredentials, match="legacy"):
        kaggle_auth()
    (tmp_path / "kaggle.json").write_text('{"username": u1}')
    with pytest.raises(MissingCredentials, match="not a valid kaggle.json"):
        kaggle_auth()
    monkeypatch.setenv("KAGGLE_USERNAME", " u2 ")
    monkeypatch.setenv("KAGGLE_KEY", "k2\r")
    assert kaggle_auth() == ("u2", "k2")
