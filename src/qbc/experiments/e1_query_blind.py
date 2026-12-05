"""E1: can a ranker that ignores the query reach the ceilings?

Query-blind scorers (score depends on the gallery item only), per dataset x rule:
  random                 seeded random scores
  degreepop_train.<p>    rank by q_p estimated on the train split alone (leave-one-out); no test labels
  degreepop_oracle.<p>   rank by q_p of the evaluated split itself (uses its labels: an upper bound)
  head.<enc>.<target>    ridge head on frozen gallery features predicting log q_target (cross-fitted
                         over groups, so no gallery item's own label is used for its prediction)
For L_K the blind scorer for law R is s(v) - log R(v) (the optimum when s = log q).
Also a convergence run at large K showing L_K -> Lambda for the oracle scorer.
"""
from __future__ import annotations

import logging
import math

import numpy as np
import torch

from .. import safeio
from ..config import datasets_config
from ..evaluation import EvalConfig, run_eval
from .common import (available_datasets, eval_splits, get_prepared, graph_for, label_kwargs, load_features,
                     pick_device)

LOG = logging.getLogger("qbc.e1")


def fixed_score_fn(vec: np.ndarray, seed: int, jitter=1e-6):
    rng = np.random.default_rng(seed)
    v = np.asarray(vec, dtype=np.float64)
    v = v + jitter * rng.random(len(v)) * max(np.ptp(v[np.isfinite(v)]) if np.isfinite(v).any() else 1.0, 1e-12)
    t = torch.as_tensor(v, dtype=torch.float32)
    return lambda s, e: t[None, :].expand(e - s, -1)


def blind_override(vec_log: np.ndarray, graph, laws):
    v = torch.as_tensor(np.asarray(vec_log, dtype=np.float64))
    return {law: (v - torch.log(torch.as_tensor(graph.R[law]))).float() for law in laws}


def safe_log(x):
    x = np.asarray(x, dtype=np.float64)
    pos = x[x > 0]
    floor = pos.min() * 1e-3 if len(pos) else 1e-12
    return np.log(np.maximum(x, floor))


def crossfit_head(F: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int, seed: int) -> tuple[np.ndarray, dict]:
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr
    pred = np.zeros(len(y))
    alphas = []
    gkf = GroupKFold(n_splits=folds)
    for tr, te in gkf.split(F, y, groups):
        sc = StandardScaler().fit(F[tr])
        m = RidgeCV(alphas=np.logspace(-2, 5, 15)).fit(sc.transform(F[tr]), y[tr])
        pred[te] = m.predict(sc.transform(F[te]))
        alphas.append(float(m.alpha_))
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return pred, {"r2_crossfit": float(1 - ss_res / max(ss_tot, 1e-12)), "spearman": float(spearmanr(y, pred).statistic),
                  "alphas": alphas}


def run_dataset_rule(prep, rule: str, cfg: dict, device: str):
    ecfg = EvalConfig.from_dict(cfg.get("eval"))
    ntq = cfg.get("n_train_queries", 5000)
    seed = int(cfg.get("seed", 0))
    ucfg = {"dataset": prep.name, "prepared": prep.dir.name, "rule": rule, "eval": ecfg.to_dict(),
            "encoders": cfg.get("head_encoders", []), "n_train_queries": ntq, "seed": seed,
            "head_targets": cfg.get("head_targets"), "folds": cfg.get("folds", 5)}
    unit = safeio.Unit("e1", f"{prep.name}__{rule}", ucfg)
    if unit.done:
        return unit.dir
    with unit.attempt_ctx():
        log = safeio.AppendLog(unit.dir, "e1_log", unit.attempt, flush_every=1)
        gtrain = graph_for(prep, rule, "train", None, seed)  # all train images as queries (leave-one-out)
        q_train = {p: gtrain.q[p] for p in gtrain.protocols}
        if not unit.path("train_graph_summary.json").exists():
            safeio.write_json_new(unit.path("train_graph_summary.json"), gtrain.summary())
        scorers = {"random": ("fixed", np.random.default_rng(seed).random(len(gtrain.dg)))}
        for p in gtrain.protocols:
            scorers[f"degreepop_train.{p}"] = ("fixed_log", safe_log(q_train[p]))
            scorers[f"degreepop_oracle.{p}"] = ("oracle", p)
        # learned query-blind heads on frozen features
        for enc in cfg.get("head_encoders", []):
            try:
                F = load_features(prep, enc)
            except FileNotFoundError as e:
                LOG.warning("E1 head %s skipped: %s", enc, e)
                continue
            Fg = F[gtrain.g_idx]
            groups = prep.manifest["group_id"].astype(str).values[gtrain.g_idx]
            for tgt in cfg.get("head_targets", ["pair", "macro"]):
                if tgt not in q_train:
                    continue
                y = safe_log(q_train[tgt])
                if np.ptp(y) == 0:
                    LOG.info("head target %s is constant (Theorem 1); skipped", tgt)
                    continue
                hp = unit.path("heads", f"{enc}__{tgt}.npz")
                if hp.exists():
                    pred = np.load(hp)["pred"]
                else:
                    pred, stats = crossfit_head(Fg, y, groups, int(cfg.get("folds", 5)), seed)
                    safeio.save_npz_new(hp, pred=pred, target=y, g_idx=gtrain.g_idx)
                    safeio.write_json_new(unit.path("heads", f"{enc}__{tgt}.json"), stats)
                    log.log("head", {"encoder": enc, "target": tgt, **{k: v for k, v in stats.items() if k != "alphas"}})
                scorers[f"head.{enc}.{tgt}"] = ("fixed_log", pred)
        results = {}
        for sname, (kind, val) in scorers.items():
            if kind == "oracle":
                p = val

                def make_score(q_idx, g_idx, p=p):
                    g = graph_for(prep, rule, _split_of(prep, q_idx), ntq, seed)
                    return fixed_score_fn(safe_log(g.q[p]), seed)

                def make_lk(graph, p=p):
                    return blind_override(safe_log(graph.q[p]), graph, ecfg.lk_laws)
            else:
                vec = val

                def make_score(q_idx, g_idx, vec=vec):
                    return fixed_score_fn(vec, seed)

                def make_lk(graph, vec=vec):
                    return blind_override(vec, graph, ecfg.lk_laws)
            res = eval_splits(unit.dir / "scorers" / sname, make_score, prep, rule, ecfg,
                              {"experiment": "e1", "dataset": prep.name, "model": f"blind.{sname}"}, device,
                              n_train_queries=ntq, seed=seed, make_lk_override=make_lk, logger=log)
            results[sname] = {s: _short(r) for s, r in res.items()}
            LOG.info("E1 %s %s %s: test %s", prep.name, rule, sname, results[sname].get("test"))
        # convergence of L_K to Lambda for the oracle (micro and macro) at large K
        conv = {}
        Kc = tuple(cfg.get("convergence_Ks", [16, 64, 256, 1024, 4096, 16384]))
        ccfg = EvalConfig.from_dict({**(cfg.get("eval") or {}), "lk_Ks": Kc, "taus": [1.0], "n_boot": 0,
                                     "draws": int(cfg.get("convergence_draws", 2))})
        graph = graph_for(prep, rule, "test", ntq, seed)
        for p in graph.protocols:
            summ = run_eval(unit.dir / "convergence" / p, fixed_score_fn(safe_log(graph.q[p]), seed), graph, ccfg,
                            {"experiment": "e1", "dataset": prep.name, "model": f"blind.oracle.{p}", "split": "test"},
                            device, tau_star={pp: {law: {str(K): 1.0 for K in Kc} for law in ccfg.lk_laws}
                                              for pp in graph.protocols},
                            lk_override=blind_override(safe_log(graph.q[p]), graph, ccfg.lk_laws),
                            **label_kwargs(prep, graph))
            conv[p] = {law: {K: {"LK": summ["LK"][p][law][K]["mean"], "Lambda": summ["LK"][p][law][K]["Lambda"]}
                             for K in summ["LK"][p][law]} for law in ccfg.lk_laws}
        if not unit.path("convergence.json").exists():
            safeio.write_json_new(unit.path("convergence.json"), conv)
        if not unit.path("results.json").exists():
            safeio.write_json_new(unit.path("results.json"), results)
        log.close()
        unit.mark_done()
    return unit.dir


def _split_of(prep, q_idx) -> str:
    s = prep.manifest["split"].values[np.asarray(q_idx)]
    vals = set(s)
    if len(vals) != 1:
        raise RuntimeError(f"queries span several splits: {vals}")
    return vals.pop()


def _short(summ: dict) -> dict:
    out = {}
    for p, d in summ["rank"].items():
        for m in ("R@10", "P@10", "AP@10", "NDCG@10", "AP"):
            if m in d:
                out[f"{p}.{m}"] = d[m]["mean"]
    for p, laws in summ["LK"].items():
        for law, byK in laws.items():
            for K, a in byK.items():
                out[f"LK.{p}.{law}.K{K}"] = a["mean"]
                out[f"Lambda.{p}.{law}"] = a["Lambda"]
    return out


def run(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    device = pick_device(cfg.get("device", "auto"))
    for name in available_datasets(cfg["datasets"], dsets, need_images=False):
        with safeio.keep_going(f"E1 {name}", experiment="e1", dataset=name):
            prep = get_prepared(name, dsets)
            for rule in dsets[name]["rules"]:
                with safeio.keep_going(f"E1 {name} {rule}", experiment="e1", dataset=name, rule=rule):
                    run_dataset_rule(prep, rule, cfg, device)
