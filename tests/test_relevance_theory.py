import math

import numpy as np
import torch

from qbc.relevance import RelevanceGraph, kl, theorem2_closed_forms


def test_theorem1_partition_any_imbalance():
    rng = np.random.default_rng(0)
    y = rng.choice(6, 3000, p=[0.6, 0.2, 0.1, 0.05, 0.03, 0.02])
    g = RelevanceGraph(y, y, "single", "class", self_index=np.arange(len(y)))
    assert abs(g.ceilings()["Lambda.micro.uniform"]) < 1e-10


def test_theorem1_regular_nonpartition_graph_is_zero_and_irregular_is_positive():
    L = 12
    sets = np.array([[1 if j in (i, (i + 1) % L) else 0 for j in range(L)] for i in range(L)])
    Y = np.repeat(sets, 30, axis=0)  # every set equally often -> 'share' graph is regular
    g = RelevanceGraph(Y, Y, "multi", "share", self_index=np.arange(len(Y)))
    assert abs(g.ceilings()["Lambda.micro.uniform"]) < 1e-10
    assert np.ptp(g.dq) == 0
    rng = np.random.default_rng(1)
    Y2 = (rng.random((800, 6)) < np.array([0.4, 0.2, 0.1, 0.05, 0.05, 0.02])).astype(np.int8)
    g2 = RelevanceGraph(Y2, Y2, "multi", "share", self_index=np.arange(len(Y2)))
    assert g2.ceilings()["Lambda.micro.uniform"] > 1e-4


def test_theorem2_closed_forms_match_graph():
    rng = np.random.default_rng(2)
    y = rng.choice(5, 2000, p=[0.5, 0.25, 0.15, 0.07, 0.03])
    g = RelevanceGraph(y, y, "single", "class", self_index=np.arange(len(y)))
    c = g.ceilings()
    t = theorem2_closed_forms(np.bincount(y))
    assert math.isclose(c["Lambda.macro.uniform"], t["macro_uniform"], rel_tol=1e-9)
    assert math.isclose(c["Lambda.micro.balanced"], t["micro_balanced"], rel_tol=1e-9)
    assert math.isclose(c["Lambda.pair.uniform"], t["pair_uniform"], rel_tol=1e-9)
    f = g.fixed_list_closed_form((10,))
    assert math.isclose(f["P@10.micro.fixed_best"] - f["P@10.micro.random"], t["P@k_gap_fixed_minus_random"], rel_tol=1e-9)


def test_marginal_sums_to_one_bipartite_and_brute_force():
    rng = np.random.default_rng(3)
    Yq = (rng.random((50, 4)) < 0.3).astype(np.int8)
    Yg = (rng.random((70, 4)) < 0.3).astype(np.int8)
    g = RelevanceGraph(Yq, Yg, "multi", "jaccard0.5", chunk=7)
    inter = Yq @ Yg.T
    union = Yq.sum(1)[:, None] + Yg.sum(1)[None, :] - inter
    A = ((inter >= 0.5 * np.maximum(union, 1)) & (union > 0)) | ((Yq.sum(1)[:, None] == 0) & (Yg.sum(1)[None, :] == 0))
    d = A.sum(1)
    v = d > 0
    q = ((v / v.sum() / np.maximum(d, 1))[:, None] * A).sum(0)
    assert np.allclose(g.q["micro"], q / q.sum())
    assert np.allclose(g.dq, d)
