"""End to end on tiny fake data: prepare -> E0 -> E2 extract -> E1 -> E2 eval -> E2b -> E3 -> E4 -> E5."""
import copy
import math

import numpy as np
import pytest
import torch

from fakes import fake_isic, fake_rfmid
from qbc import safeio
from qbc.config import datasets_config
from qbc.data.prepare import prepare

EVAL = {"ks": [1, 5, 10], "lk_Ks": [4, 8], "lk_laws": ["uniform", "balanced", "pop"], "taus": [0.05, 0.1, 0.5, 1.0],
        "draws": 2, "chunk": 32, "seed": 0, "n_boot": 30, "delta": 0.05, "knn_ks": [1, 5], "exposure_ks": [5, 10],
        "top_save": 10}


@pytest.fixture()
def prepared(work):
    raw = work / "raw"
    fake_isic(raw / "isic2019", n=200)
    fake_rfmid(raw / "rfmid")
    dsets = datasets_config()
    for n in ("isic2019", "rfmid"):
        dsets[n]["cache"]["max_side"] = 64
        prepare(n, dsets[n], work, workers=1)
    return dsets


def _e3_cfg(**kw):
    c = {"datasets": ["isic2019"], "rules": {"isic2019": "class", "rfmid": "share"}, "samplers": ["uniform"],
         "seeds": [0], "mode": "head", "backbone": "tiny_cnn", "head_features": "tiny_cnn", "proj_dim": 8,
         "hidden_dim": 16, "tau": 0.1, "batch_size": 16, "n_neg": 15, "epochs": 2, "lr": 1e-3, "head_lr": 1e-2,
         "weight_decay": 1e-4, "warmup_epochs": 0.5, "grad_clip": 5.0, "image_size": 32, "amp": "off",
         "num_workers": 0, "ckpt_every_iters": 2, "n_train_queries": 40, "eval_loss_queries": 32,
         "select_metric": "micro.mAP", "device": "cpu", "eval": EVAL, "print_every": 1000}
    c.update(kw)
    return c


def test_full_pipeline(prepared, work):
    dsets = prepared
    from qbc.experiments import (e0_ceilings, e1_query_blind, e2_evaluate, e2_extract, e2b_debias, e3_analyze,
                                 e3_train, e4_regret, e5_pibisa)
    rows = e0_ceilings.run({"datasets": ["isic2019", "rfmid"], "scopes": ["all", "test_vs_train"]}, dsets)
    isic_all = [r for r in rows if r["dataset"] == "isic2019" and r["scope"] == "all"][0]
    assert abs(isic_all["Lambda.micro.uniform"]) < 1e-9  # Theorem 1 on real code path
    xcfg = {"datasets": ["isic2019", "rfmid"], "encoders": ["tiny_cnn", "tiny_cnn1"], "image_size": 32,
            "batch_size": 32, "num_workers": 0, "shard_size": 50, "amp": "off", "device": "cpu"}
    e2_extract.run(xcfg, dsets)
    assert len(list((work / "runs" / "e2_extract").glob("*/DONE.json"))) == 4
    e1cfg = {"datasets": ["isic2019", "rfmid"], "head_encoders": ["tiny_cnn"], "head_targets": ["pair", "macro"],
             "folds": 3, "n_train_queries": 40, "seed": 0, "device": "cpu", "convergence_Ks": [4, 64],
             "convergence_draws": 1, "eval": EVAL}
    e1_query_blind.run(e1cfg, dsets)
    e2cfg = {"datasets": ["isic2019", "rfmid"], "encoders": ["tiny_cnn", "tiny_cnn1"], "n_train_queries": 40,
             "seed": 0, "device": "cpu", "eval": EVAL}
    e2_evaluate.run(e2cfg, dsets)
    m = list((work / "runs" / "e2_eval").glob("isic2019__tiny_cnn__class__*/margins_vs_blind_test.json"))
    assert m, "paired margins over the blind oracle were not written"
    mm = safeio.read_json(m[0])
    assert mm["vs_degreepop_oracle.micro"]["paired_candidates"] is True
    assert list((work / "results" / "e2").glob("summary_*/e2_headline.csv"))
    e2bcfg = {"datasets": ["isic2019"], "encoders": ["tiny_cnn"], "rules": None,
              "priors": ["degree", "micro_q", "implied", "learned"], "learned_head_encoder": None,
              "targets": ["uniform", "balanced"], "alphas": [0, 0.5, 1.0], "qbnorm_betas": [10], "nnn": {"ks": [4], "alphas": [0.5]},
              "querybank_size": 50, "objectives": ["macro.R@10", "rare.macro.R@10", "micro.mAP", "knn@5.balanced_accuracy"],
              "also_report": ["micro.R@10"], "splits": ["val", "test"], "n_train_queries": 40, "seed": 0, "device": "cpu",
              "eval": {**EVAL, "lk_Ks": [8], "lk_laws": ["uniform"]}}
    e2b_debias.run(e2bcfg, dsets)
    ch = safeio.read_json(next((work / "runs" / "e2b").glob("isic2019__*/chosen_on_val.json")))
    assert "macro.R@10" in ch
    # E3: head mode, several samplers, plus finetune mode with a tiny CNN on images
    e3_train.run(_e3_cfg(samplers=["uniform", "inbatch", "inbatch_logq", "pop", "balanced"]), dsets)
    e3_train.run(_e3_cfg(datasets=["rfmid"], samplers=["uniform", "inbatch", "inbatch_logq", "pop"]), dsets)
    e3_train.run(_e3_cfg(mode="finetune", epochs=1, samplers=["uniform", "inbatch"]), dsets)
    e3_train.run(_e3_cfg(datasets=["rfmid"], samplers=["uniform", "inbatch", "inbatch_logq"], anchor_law="pair"), dsets)
    runs = list((work / "runs" / "e3").glob("*/final.json"))
    assert len(runs) == 14
    pair_runs = [p.parent for p in runs if "__pairanchors__" in p.parent.name]
    assert len(pair_runs) == 3
    assert all(safeio.read_json(p / "config.json")["anchor_law"] == "pair" for p in pair_runs)
    assert all("anchor_law" not in safeio.read_json(p.parent / "config.json") for p in runs
               if "__pairanchors__" not in p.parent.name)  # default runs keep their old config hashes
    one = next(p.parent for p in runs if "finetune__uniform" in str(p))
    it = safeio.read_jsonl(one / "iter_log.jsonl")
    assert sum(r["kind"] == "iter" for r in it) > 0
    ep = safeio.read_jsonl(one / "epoch_log.jsonl")
    assert {r["epoch"] for r in ep} == {-1, 0}
    assert all("test.micro.R@10" in r and "loss.test.uniform" in r for r in ep)
    assert all(f"{sp}.beta_cf.{pr}" in r for r in ep for sp in ("val", "test", "train") for pr in ("pair", "micro"))
    assert all(not any(k.endswith(".error") for k in r) for r in ep)
    assert any(math.isfinite(r["test.beta_cf.pair"]) for r in ep)
    e3_analyze.run({"eval": EVAL}, dsets)
    an = next((work / "results" / "e3").glob("analysis_*"))
    checks = safeio.read_json(an / "theorem3_checks.json")
    assert {c["anchor_law"] for c in checks} == {"micro", "pair"}
    assert any(c["check"].startswith("T3b-1cf") and c["anchor_law"] == "pair" for c in checks)
    assert any(c["check"].startswith("T3b-3") and "pair" in c["check"] for c in checks)
    tab = (an / "e3_table.csv").read_text()
    assert "beta_cf.pair" in tab and "anchor_law" in tab
    from qbc.experiments import beta_cf
    bout = beta_cf.run({"include": ["e1", "e2", "e2b", "e3"], "protocols": ["pair", "micro"], "n_boot": 20}, dsets)
    brows = safeio.read_json(bout / "beta_cf.json")
    assert {r["experiment"] for r in brows} == {"e1", "e2", "e2b", "e3"}
    assert any(r["experiment"] == "e3" and r["protocol"] == "pair" and r["defined"] for r in brows)
    assert all(not r["defined"] for r in brows if r["experiment"] == "e2b")  # E2b evaluated one law only
    e4cfg = {"datasets": ["isic2019", "rfmid"], "include": ["e1", "e2", "e2b", "e3"], "n_boot": 20, "seed": 0,
             "protocols": [{"metric": "R@10", "weighting": "micro"}, {"metric": "R@10", "weighting": "macro"},
                           {"metric": "R@10", "weighting": "rare"}, {"metric": "P@10", "weighting": "pair"},
                           {"metric": "AP", "weighting": "macro_label"},
                           {"metric": "LK", "weighting": "micro", "law": "uniform", "K": 8}]}
    out = e4_regret.run(e4cfg, dsets)
    res = safeio.read_json(out / "e4_regret.json")
    assert "isic2019__class" in res and res["isic2019__class"]["voi"] >= 0
    assert any(".pairanchors." in m for m in res["rfmid__share"]["models"])
    e5cfg = {"datasets": ["isic2019"], "rules": {"isic2019": "class"}, "encoder": "tiny_cnn", "image_size": 32,
             "n_images": 6, "n_figure": 3, "mask_res": 4, "steps": 5, "lr": 0.1, "beta": 1.0, "phi": 1.0,
             "n_inits": 2, "init_std": 1.0, "blur_sigma": 2.0, "seed": 0, "device": "cpu"}
    e5_pibisa.run(e5cfg, dsets)
    assert list((work / "runs" / "e5").glob("*/figure_masks.png"))
    # rerunning everything is a no-op (all units done) and never overwrites
    e0_ceilings.run({"datasets": ["isic2019"], "scopes": ["all"]}, dsets)
    e2_evaluate.run(e2cfg, dsets)
    e3_train.run(_e3_cfg(), dsets)


@pytest.mark.parametrize("mode", ["head", "finetune"])
def test_e3_resume_is_exact(prepared, work, mode):
    dsets = prepared
    from qbc.experiments import e2_extract, e3_train
    e2_extract.run({"datasets": ["isic2019"], "encoders": ["tiny_cnn"], "image_size": 32, "batch_size": 32,
                    "num_workers": 0, "shard_size": 100, "amp": "off", "device": "cpu"}, dsets)
    epochs = 2 if mode == "head" else 1
    base = _e3_cfg(mode=mode, epochs=epochs, samplers=["uniform"], eval_loss_queries=32)
    e3_train.run(base, dsets)  # uninterrupted reference
    crash = _e3_cfg(mode=mode, epochs=epochs, samplers=["uniform"], eval_loss_queries=33, _test_crash_at=5)
    with pytest.raises(KeyboardInterrupt):
        e3_train.run(crash, dsets)
    resume = copy.deepcopy(crash)
    resume.pop("_test_crash_at")
    e3_train.run(resume, dsets)  # resumes from the step-4 checkpoint
    d_ref = next(p for p in (work / "runs" / "e3").glob(f"isic2019__{mode}__uniform__s0__*")
                 if safeio.read_json(p / "config.json")["eval_loss_queries"] == 32)
    d_res = next(p for p in (work / "runs" / "e3").glob(f"isic2019__{mode}__uniform__s0__*")
                 if safeio.read_json(p / "config.json")["eval_loss_queries"] == 33)
    last = f"ep{epochs - 1:03d}_end.pt"
    a = torch.load(d_ref / "checkpoints" / last, weights_only=False)["model"]
    b = torch.load(d_res / "checkpoints" / last, weights_only=False)["model"]
    for k in a:
        assert torch.allclose(a[k].float(), b[k].float(), atol=1e-5), k
    att = list((d_res / "attempts").iterdir())
    assert len(att) == 2
    resumes = [r for r in safeio.read_jsonl(d_res / "iter_log.jsonl") if r["kind"] == "resume"]
    assert resumes and resumes[0]["from"].startswith("ep")
