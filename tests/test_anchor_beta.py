"""Pair-weighted anchors for E3 and the CF paper's popularity sensitivity beta_CF."""
import math

import numpy as np
import pytest

from qbc import safeio
from qbc.experiments.e3_train import Planner, _rng
from qbc.relevance import RelevanceGraph
from qbc.sensitivity import beta_cf, beta_cf_difference


def _multilabel_graph(n=600, seed=0):
    rng = np.random.default_rng(seed)
    Y = (rng.random((n, 5)) < np.array([0.45, 0.25, 0.1, 0.05, 0.03])).astype(np.int8)
    return RelevanceGraph(Y, Y, "multi", "share", self_index=np.arange(n))


def test_pair_lemma_q_pair_is_degree():
    g = _multilabel_graph()
    v = g.valid
    assert np.allclose(g.q["pair"][v], g.dq[v] / g.dq[v].sum(), atol=1e-12)


def test_micro_plan_unchanged_and_pair_anchors_follow_degree():
    g = _multilabel_graph()
    cfg = {"batch_size": 16, "n_neg": 15}
    pm = Planner(g, cfg, "inbatch", seed=3)
    plan = pm.plan_epoch(0)
    ref = _rng(3, 0, 11).permutation(pm.anchors)[: pm.steps * 16].reshape(pm.steps, 16)
    assert np.array_equal(plan["anchors"], ref)  # the default path is bit-identical to before
    assert np.allclose(pm.logq_in, np.log(np.maximum(g.q["micro"], 1e-300)))
    pp = Planner(g, {**cfg, "anchor_law": "pair"}, "inbatch_logq", seed=3)
    assert pp.steps == pm.steps
    assert np.allclose(pp.logq_in, np.log(np.maximum(g.q["pair"], 1e-300)))
    counts = np.zeros(len(g.dq))
    for ep in range(60):
        a = pp.plan_epoch(ep)["anchors"].ravel()
        np.add.at(counts, a, 1)
    emp = counts / counts.sum()
    target = np.where(g.valid, g.dq, 0) / g.dq[g.valid].sum()
    assert 0.5 * np.abs(emp - target).sum() < 0.08  # total variation
    assert np.array_equal(pp.plan_epoch(5)["anchors"], pp.plan_epoch(5)["anchors"])  # deterministic
    with pytest.raises(ValueError):
        Planner(g, {**cfg, "anchor_law": "macro"}, "uniform", seed=0)
    with pytest.raises(ValueError):  # unequal candidates per anchor across samplers
        Planner(g, {"batch_size": 16, "n_neg": 10}, "uniform", seed=0)


def _fake_eval(d, nq, num, lam0, lam1, noise_seed=0):
    """An eval folder whose L_K(uniform) - L_K(pop) equals `num` for every query."""
    ec = {"lk_Ks": [8, 16], "lk_laws": ["uniform", "balanced", "pop"], "taus": [0.05, 0.1], "draws": 1,
          "chunk": 8, "seed": 0}
    rng = np.random.default_rng(noise_seed)
    LK = np.zeros((nq, 2, 3, 2), dtype=np.float32)
    base = rng.normal(0.3, 0.1, size=nq)
    LK[:, :, 2, :] = base[:, None, None]
    LK[:, :, 0, :] = (base + num)[:, None, None]
    LK[:, :, 1, :] = base[:, None, None] + 0.01
    safeio.save_npz_new(d / "per_query.npz", LK=LK)
    lam = {"uniform": lam0, "balanced": 0.5 * (lam0 + lam1), "pop": lam1}
    summ = {"tau_star": {p: {law: {str(K): 0.1 for K in ec["lk_Ks"]} for law in ec["lk_laws"]} for p in ("pair", "micro")},
            "LK": {p: {law: {str(K): {"mean": float(LK[:, 0, i, 0].mean()), "Lambda": lam[law]} for K in ec["lk_Ks"]}
                       for i, law in enumerate(ec["lk_laws"])} for p in ("pair", "micro")}}
    safeio.write_json_new(d / "summary.json", summ)
    safeio.write_json_new(d / "info.json", {"eval_config": ec})


def test_beta_cf_exact_on_constant_numerator(tmp_path):
    y = np.random.default_rng(0).choice(3, 300, p=[0.6, 0.3, 0.1])
    g = RelevanceGraph(y, y, "single", "class", self_index=np.arange(300))
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for p in (a, b, c):
        p.mkdir()
    _fake_eval(a, 300, num=0.30, lam0=0.20, lam1=0.0)
    _fake_eval(b, 300, num=0.10, lam0=0.20, lam1=0.0, noise_seed=1)
    _fake_eval(c, 300, num=-0.05, lam0=0.0, lam1=0.10)  # negative denominator: the ratio keeps its sign
    ra = beta_cf(a, g, "pair", None, n_boot=50)
    assert ra["defined"] and math.isclose(ra["beta"], 1.5, rel_tol=1e-5)
    assert math.isclose(ra["beta_boot_lo"], 1.5, rel_tol=1e-4) and math.isclose(ra["beta_boot_hi"], 1.5, rel_tol=1e-4)
    assert ra["K"] == 16 and ra["direction"] == "uniform->pop"
    rc = beta_cf(c, g, "pair", 8, n_boot=50)
    assert rc["defined"] and math.isclose(rc["beta"], 0.5, rel_tol=1e-5) and rc["direction"] == "pop->uniform"
    small = beta_cf(a, g, "pair", None, min_denominator=0.5, n_boot=10)
    assert small["defined"] is False and math.isnan(small["beta"])
    d = beta_cf_difference(a, b, g, "pair", None, n_boot=50)
    assert d["defined"] and math.isclose(d["diff"], 1.0, rel_tol=1e-5) and d["resolved_bootstrap"]
    assert d["paired_candidates"] is True
