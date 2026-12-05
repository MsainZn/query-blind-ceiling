"""E7 review checks on tiny fake data: every stage runs and agrees with E0 / E1 where they overlap."""
import csv

import numpy as np
import pytest

from fakes import fake_isic, fake_rfmid
from qbc import safeio
from qbc.config import datasets_config
from qbc.data.prepare import prepare

EVAL = {"ks": [1, 5, 10, 20, 50, 100], "lk_Ks": [4, 8], "lk_laws": ["uniform", "balanced", "pop"],
        "taus": [0.05, 0.1, 0.5, 1.0], "draws": 1, "chunk": 32, "seed": 0, "n_boot": 10, "delta": 0.05,
        "knn_ks": [1, 5], "exposure_ks": [5, 10], "top_save": 100}


@pytest.fixture()
def prepared(work):
    raw = work / "raw"
    fake_isic(raw / "isic2019", n=600)
    fake_rfmid(raw / "rfmid")
    dsets = datasets_config()
    for n in ("isic2019", "rfmid"):
        dsets[n]["cache"]["max_side"] = 64
        prepare(n, dsets[n], work, workers=1)
    return dsets


def _read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def test_e7_review(prepared, work):
    dsets = prepared
    from qbc.experiments import e1_query_blind, e2_extract, e7_review
    e2_extract.run({"datasets": ["isic2019", "rfmid"], "encoders": ["tiny_cnn", "tiny_cnn1"], "image_size": 32,
                    "batch_size": 32, "num_workers": 0, "shard_size": 100, "amp": "off", "device": "cpu"}, dsets)
    e1_query_blind.run({"datasets": ["isic2019", "rfmid"], "head_encoders": [], "head_targets": ["pair", "macro"],
                        "folds": 3, "n_train_queries": 40, "seed": 0, "device": "cpu", "convergence_Ks": [4],
                        "convergence_draws": 1, "eval": EVAL}, dsets)
    cfg = {"stages": ["labels", "random_exact", "perm_oracle", "label_aware", "resplit"], "label_datasets": ["isic2019", "rfmid"],
           "datasets": ["isic2019", "rfmid"], "encoders": ["tiny_cnn", "tiny_cnn1"], "xrv_datasets": [],
           "priors": ["pair", "macro"], "lams": [0.01, 0.1, 1.0], "objectives": ["micro.P@10", "micro.mAP", "macro.mAP"],
           "resplit_seeds": [1, 2], "fractions": [0.7, 0.1, 0.2], "n_perm": 3, "seed": 0, "chunk": 64,
           "perm_chunk": 64, "mc_draws": 50, "mc_queries": 16, "device": "cpu"}
    out = e7_review.run(cfg, dsets)
    for f in ("labels.csv", "perm_oracle.csv", "label_aware.csv", "label_aware_grid.csv", "resplit.csv",
              "resplit_summary.csv", "random_exact.csv", "random_exact_check.csv", "info.json"):
        assert (out / f).exists(), f
    assert not safeio.failures()

    # labels: the training-label lazy list reproduces E1's scorer on the test split, every rule is covered,
    # and the best fixed list for the test labels is at least as good under P@10
    labels = _read(out / "labels.csv")
    assert {(r["dataset"], r["rule"]) for r in labels} == {("isic2019", "class"), ("rfmid", "share"),
                                                          ("rfmid", "jaccard0.5"), ("rfmid", "exact")}
    for r in labels:
        e1 = next((work / "runs" / "e1").glob(f"{r['dataset']}__{r['rule']}__*"))
        s = safeio.read_json(e1 / "scorers" / "degreepop_train.pair" / "eval_test" / "summary.json")
        assert abs(float(r["P@10.lazy_train"]) - s["rank"]["micro"]["P@10"]["mean"]) < 1e-9
        assert abs(float(r["mAP.lazy_train"]) - s["rank"]["micro"]["AP"]["mean"]) < 1e-9
        sr = safeio.read_json(e1 / "scorers" / "degreepop_train.macro" / "eval_test" / "summary.json")
        assert abs(float(r["macro.mAP.lazy_rare"]) - sr["rank"]["macro"]["AP"]["mean"]) < 1e-9
        assert float(r["P@10.best_fixed_test"]) >= float(r["P@10.lazy_train"]) - 1e-12
        assert 0 <= int(r["excluded"]) <= int(r["n_test"])
        assert int(r["rare_excluded"]) <= int(r["excluded"])
        assert np.isfinite(float(r["beta_perfect_matcher"])) or r["beta_perfect_matcher"] in ("nan", "")

    # perm_oracle: a perfect matcher is exact on its own lists (P@10 = 1 wherever 10 relevant images exist)
    po = [r for r in _read(out / "perm_oracle.csv") if r["protocol"] == "micro"]
    p10 = {r["dataset"]: r for r in po if r["metric"] == "P@10"}
    assert set(p10) == {"isic2019", "rfmid"}
    assert float(p10["isic2019"]["true"]) > 0.99
    for r in po:
        assert float(r["perm_mean"]) <= float(r["true"]) + 1e-9

    # label_aware: the variant chosen on validation is a plain encoder or a prior variant; plain reproduces cosine
    la = _read(out / "label_aware.csv")
    assert {r["objective"] for r in la} == set(cfg["objectives"])
    assert all(r["chosen_on_val"] == "plain" or r["chosen_on_val"].split(".")[0] in ("pair", "macro") for r in la)
    grid = _read(out / "label_aware_grid.csv")
    assert len(grid) == 2 * 2 * (1 + 2 * 3)

    # resplit: the original split agrees with the labels stage; new splits keep whole groups apart
    rs = _read(out / "resplit.csv")
    orig = {r["dataset"]: r for r in rs if r["split"] == "original" and r["ranker"] == "lazy_common"}
    for r in labels:
        if r["primary"] == "True":
            assert abs(float(orig[r["dataset"]]["micro.P@10"]) - float(r["P@10.lazy_train"])) < 1e-9
    assert {r["split"] for r in rs} == {"original", "seed1", "seed2"}
    summ = _read(out / "resplit_summary.csv")
    assert {(r["dataset"], r["scope"]) for r in summ} == {(d, s) for d in ("isic2019", "rfmid") for s in ("original", "new")}
    assert all(int(r["n_splits"]) == (1 if r["scope"] == "original" else 2) for r in summ)

    # random_exact: the exact P@10 equals the labels stage, the seeded list and the lazy list reproduce the labels stage,
    # the expected mAP is never below the expected P@10, and the Monte Carlo check agrees with the closed forms
    rx = _read(out / "random_exact.csv")
    cell = {(r["dataset"], r["rule"], r["protocol"], r["metric"]): r for r in rx}
    for r in labels:
        p10 = cell[(r["dataset"], r["rule"], "micro", "P@10")]
        mp = cell[(r["dataset"], r["rule"], "micro", "mAP")]
        assert abs(float(p10["random_expected"]) - float(r["P@10.random_expected"])) < 1e-12
        assert abs(float(mp["random_seeded_list"]) - float(r["mAP.random_list"])) < 1e-9
        assert abs(float(p10["lazy_common"]) - float(r["P@10.lazy_train"])) < 1e-9
        assert float(mp["random_expected"]) >= float(p10["random_expected"]) - 1e-12
    for r in _read(out / "random_exact_check.csv"):
        assert float(r["max_z_query"]) < 6 and float(r["max_z_mean"]) < 6, r


def test_expected_random_metrics_exhaustive():
    """The closed forms equal the average over every ordering of a small database."""
    import itertools

    import torch

    from qbc.experiments.e7_review import RANDOM_KS, expected_random_metrics
    from qbc.metrics import ranking_metrics_from_sorted
    G = 7
    dq = np.arange(G + 1)  # every number of relevant images, 0 included
    rel = torch.as_tensor(np.arange(G)[None, :] < dq[:, None])  # query i: the first i images are relevant
    exact = expected_random_metrics(dq, G)
    sums: dict = {}
    perms = list(itertools.permutations(range(G)))
    for perm in perms:
        met = ranking_metrics_from_sorted(rel[:, list(perm)], rel.sum(1), RANDOM_KS)
        for k, v in met.items():
            sums[k] = sums.get(k, 0.0) + v.double().numpy()
    assert set(exact) <= set(sums)
    for k, v in exact.items():
        avg = sums[k] / len(perms)
        assert np.isnan(v[0]) and np.isnan(avg[0]), k
        assert np.allclose(v[1:], avg[1:], atol=1e-12), (k, v, avg)
