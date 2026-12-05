import math

import numpy as np
import torch

from qbc.metrics import contrastive_scores, ranking_metrics_from_sorted
from qbc.relevance import RelevanceGraph
from qbc.stats import aggregate, hoeffding_halfwidth


def brute(rel, k):
    n = rel.sum()
    hits = rel[:k].sum()
    ap_k = sum(rel[:i + 1].sum() / (i + 1) for i in range(k) if rel[i]) / max(min(k, n), 1)
    dcg = sum(1 / math.log2(i + 2) for i in range(k) if rel[i])
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, n)))
    ap = sum(rel[:i + 1].sum() / (i + 1) for i in range(len(rel)) if rel[i]) / n
    return hits / k, hits / n, ap_k, dcg / idcg, ap


def test_ranking_metrics_vs_brute_force_and_sklearn():
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(0)
    B, G = 20, 60
    rel = rng.random((B, G)) < 0.2
    rel[:, 0] |= ~rel.any(1)
    scores = rng.random((B, G))
    order = np.argsort(-scores, 1)
    rs = np.take_along_axis(rel, order, 1)
    out = ranking_metrics_from_sorted(torch.as_tensor(rs), torch.as_tensor(rel.sum(1)), ks=(5, 10))
    for b in range(B):
        for k in (5, 10):
            p, r, apk, nd, ap = brute(rs[b], k)
            assert math.isclose(out[f"P@{k}"][b].item(), p, abs_tol=1e-12)
            assert math.isclose(out[f"R@{k}"][b].item(), r, abs_tol=1e-12)
            assert math.isclose(out[f"AP@{k}"][b].item(), apk, abs_tol=1e-12)
            assert math.isclose(out[f"NDCG@{k}"][b].item(), nd, abs_tol=1e-12)
        assert math.isclose(out["AP"][b].item(), average_precision_score(rel[b], scores[b]), abs_tol=1e-9)


def test_blind_LK_approaches_Lambda():
    rng = np.random.default_rng(1)
    y = rng.choice(4, 400, p=[0.55, 0.25, 0.15, 0.05])
    g = RelevanceGraph(y[:150], y[150:], "single", "class")
    law = torch.as_tensor(g.R["balanced"])
    lam = g.ceilings()["Lambda.micro.balanced"]
    sv = torch.as_tensor(np.log(g.q["micro"]) - np.log(g.R["balanced"])).float()
    A = g.block(0, 150)
    S = torch.zeros(150, 250)
    out = contrastive_scores(S, A, {"balanced": law}, (16, 4096), (1.0,), 8, torch.Generator().manual_seed(0),
                             lk_override={"balanced": sv})["balanced"]
    lk = np.nanmean(out[:, 1, 0].numpy())
    assert out[:, 0, 0].nanmean() < lk + 1e-3
    assert abs(lk - lam) < 0.05 * max(lam, 0.05) + 0.01


def test_hoeffding_and_bootstrap_shapes():
    x = np.random.default_rng(0).random(500)
    M = np.eye(2)[np.random.default_rng(1).integers(0, 2, 500)]
    agg = aggregate({"x": x}, ["micro", "macro"], M, np.ones(500, bool), np.ones(500), n_boot=50)
    assert math.isclose(agg["micro"]["x"]["hoeffding_hw"], hoeffding_halfwidth(np.ones(500), 1.0))
    assert agg["micro"]["x"]["boot_lo"] < agg["micro"]["x"]["mean"] < agg["micro"]["x"]["boot_hi"]
