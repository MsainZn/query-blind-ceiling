"""E7: checks requested in review (nothing is trained; a GPU helps but is not needed).

Every stage uses the prepared datasets, the training labels and, where named, the cached E2 features.

labels       Every dataset and rule, test queries searched against the training images:
             - queries without a relevant training image (left out of every average), in total, per class or
               normal/abnormal group, and among the queries that carry a rare finding;
             - P@10 of the lazy list built from the training labels (the list of Table 1) next to the best fixed list
               for the test labels (the list of Table 2 and of E0) and a random ranking, with their ratios;
             - micro mAP of the training-label lazy list and of a random list;
             - the popularity slope beta of a perfect matcher, i.e. the slope of log q_micro(v) against log d_g(v):
               the implied marginal of a model that puts all its mass on the relevant images of each query. It is 0
               when the test and training sets share class proportions and absorbs the split term otherwise.
label_aware  Frozen encoders given the same label information as the lazy list:
               s(u, v) = cos(u, v) + lam * log prior(v),
             prior = pair credit (common first) or class-balanced credit (rare first) from the training labels
             (leave-one-out, exactly as the lazy lists of E1), lam from a grid chosen on validation for each objective
             (micro P@10, micro mAP, class-balanced mAP), reported on test next to the plain encoder and the lazy lists.
resplit      The audit and the frozen encoders on new random 70/10/20 splits by group (patient, lesion on ISIC 2019,
             image where a dataset has no patient identifier, as in the E6 bootstrap), plus the prepared split as
             "original": ceilings, queries left out, lazy lists, random ranking and every frozen encoder.
perm_oracle  The E6 permutation test for a perfect matcher, whose list for a query is its own relevant training images
             in random order followed by random others. It is the reference for how much of a gain survives without
             the query under each metric: about none under P@k, but a part under AP@k, which credits a list whose
             images agree with each other even when the list belongs to another query.
random_exact Labels only (CPU, a few minutes). Every dataset and rule, test queries searched against the training images:
             the exact expected score of a uniformly random ranking of the database under every metric of
             qbc.metrics (P@k, R@k, Hit@k, AP@k, NDCG@k for k in 1..100, full-ranking mAP, R-precision, MRR) and
             every query weighting, in closed form from the number of relevant images of each query (see
             expected_random_metrics). Next to it, the seeded random list of E1 and the two lazy lists from the training
             labels, scored on the same queries, and a Monte Carlo check of the closed forms on random rankings.

-> <work>/results/e7/review_<stamp>/{labels, label_aware, label_aware_grid, resplit, resplit_summary,
   perm_oracle, random_exact, random_exact_check}.csv and info.json. Each stage writes its file as soon as it finishes.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import torch

from .. import safeio
from ..config import datasets_config
from ..data.prepare import group_splits
from ..evaluation import rare_groups
from ..metrics import ranking_metrics_from_sorted
from ..relevance import RelevanceGraph
from ..stats import ols_slope
from .common import get_prepared, graph_for, load_features, pick_device
from .e1_query_blind import safe_log
from .e6_checks import (KS, PERM_METRICS, derangement, find_rankers, load_arrays, metrics_from_top,
                        protocol_weights)

LOG = logging.getLogger("qbc.e7")
METRIC_KS = (10, 100)


# ----------------------------------------------------------------------------- shared helpers
def jittered(vec: np.ndarray, seed: int, jitter: float = 1e-6) -> np.ndarray:
    """The tie-breaking of E1's fixed lists (qbc.experiments.e1_query_blind.fixed_score_fn)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(vec, dtype=np.float64)
    fin = np.isfinite(v)
    return v + jitter * rng.random(len(v)) * max(np.ptp(v[fin]) if fin.any() else 1.0, 1e-12)


def make_graph(prep, rule: str, q_idx: np.ndarray, g_idx: np.ndarray, leave_one_out: bool = False) -> RelevanceGraph:
    """Relevance graph for any (queries, gallery) split; leave_one_out when the queries are the gallery."""
    q_idx, g_idx = np.asarray(q_idx), np.asarray(g_idx)
    gq = prep.macro_groups[q_idx] if prep.macro_groups is not None else None
    gg = prep.macro_groups[g_idx] if prep.macro_groups is not None else None
    self_index = np.arange(len(q_idx)) if leave_one_out else None
    g = RelevanceGraph(prep.labels[q_idx], prep.labels[g_idx], prep.task, rule, self_index, device="cpu",
                       groups_q=gq, groups_g=gg, group_names=prep.macro_group_names)
    g.q_idx, g.g_idx = q_idx, g_idx
    return g


def wmean(x: np.ndarray, w: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    m = np.isfinite(x) & (w > 0)
    return float((w[m] * x[m]).sum() / w[m].sum()) if m.any() else float("nan")


def aggregate(per_query: dict, graph: RelevanceGraph) -> dict:
    """micro / pair / macro means of every per-query metric (mAP = mean of the full-ranking AP)."""
    out = {}
    for p in ("micro", "pair", "macro"):
        if p not in graph.mu:
            continue
        for k, v in per_query.items():
            out[f"{p}.{'mAP' if k == 'AP' else k}"] = wmean(v, graph.mu[p])
    return out


@torch.no_grad()
def eval_fixed(vec: np.ndarray, graph: RelevanceGraph, device: str, chunk: int) -> dict:
    """Per-query P@k, AP@k, NDCG@k (k in METRIC_KS) and full-ranking AP of one fixed list (scores vec)."""
    # float32 and a row-wise sort, as E1 scores its fixed lists, so that ties are broken identically
    order = torch.argsort(torch.as_tensor(np.asarray(vec), dtype=torch.float32)[None, :], dim=1,
                          descending=True)[0].to(device)
    nq = len(graph.dq)
    out: dict = {}
    for s in range(0, nq, chunk):
        e = min(s + chunk, nq)
        A = graph.block(s, e).to(device)
        met = ranking_metrics_from_sorted(A[:, order], A.sum(1), METRIC_KS)
        for k in _keep(met):
            out.setdefault(k, np.full(nq, np.nan))[s:e] = met[k].cpu().numpy()
    return out


def _keep(met: dict) -> list[str]:
    return [k for k in met if k == "AP" or k.split("@")[0] in ("P", "AP", "NDCG")]


@torch.no_grad()
def eval_variants(Q: torch.Tensor, Gm: torch.Tensor, shifts: dict, graph: RelevanceGraph, chunk: int) -> dict:
    """Per-query metrics of cos(u, v) + shift(v) for every named shift (None = plain cosine).
    The cosine block of each chunk is computed once and reused by every variant."""
    nq = len(graph.dq)
    out = {name: {} for name in shifts}
    for s in range(0, nq, chunk):
        e = min(s + chunk, nq)
        S = Q[s:e] @ Gm.T
        A = graph.block(s, e).to(S.device)
        n_rel = A.sum(1)
        for name, sh in shifts.items():
            order = torch.argsort(S if sh is None else S + sh[None, :], dim=1, descending=True)
            met = ranking_metrics_from_sorted(A.gather(1, order), n_rel, METRIC_KS)
            for k in _keep(met):
                out[name].setdefault(k, np.full(nq, np.nan))[s:e] = met[k].cpu().numpy()
    return out


def encoder_list(cfg: dict, ds: str) -> list[str]:
    xrv_ok = cfg.get("xrv_datasets", ["vindr_cxr", "chexpert", "padchest"])
    return [e for e in cfg["encoders"] if e != "xrv_densenet" or ds in xrv_ok]


def normalized_features(prep, enc: str, device: str) -> torch.Tensor:
    F = load_features(prep, enc)
    return torch.nn.functional.normalize(torch.as_tensor(F, dtype=torch.float32), dim=1).to(device)


def lazy_vectors(gtrain: RelevanceGraph, seed: int) -> dict:
    """The fixed lists of E1 from the training labels: common first (pair credit), rare first (class-balanced
    credit) and the seeded random list."""
    return {"lazy_common": jittered(safe_log(gtrain.q["pair"]), seed),
            "lazy_rare": jittered(safe_log(gtrain.q["macro"]), seed),
            "random": jittered(np.random.default_rng(seed).random(len(gtrain.dg)), seed)}


def expected_random_p(graph: RelevanceGraph, protocol: str = "micro") -> float:
    """Exact expected P@k of a random ranking (the same for every k)."""
    return wmean(np.where(graph.valid, graph.dq / len(graph.dg), np.nan), graph.mu[protocol])


def primary_rule(dsets: dict, ds: str) -> str:
    return dsets[ds]["rules"][0]


# ----------------------------------------------------------------------------- stage: labels
def stage_labels(cfg: dict, dsets: dict, device: str) -> list[dict]:
    rows = []
    seed = int(cfg.get("seed", 0))
    chunk = int(cfg.get("chunk", 256))
    for ds in cfg.get("label_datasets", cfg["datasets"]):
        for rule in dsets[ds]["rules"]:
            with safeio.keep_going(f"E7 labels {ds} {rule}", experiment="e7", dataset=ds, rule=rule):
                t0 = time.time()
                prep = get_prepared(ds, dsets)
                gte = graph_for(prep, rule, "test", None, seed)
                gtr = graph_for(prep, rule, "train", None, seed)
                nq, G = len(gte.dq), len(gte.dg)
                excl = ~gte.valid
                row = {"dataset": ds, "rule": rule, "primary": rule == primary_rule(dsets, ds), "n_test": nq,
                       "n_train": G, "excluded": int(excl.sum()), "excluded_share": float(excl.mean())}
                # where the excluded queries are: per class (single label) or normal / abnormal (multi label)
                M, names = gte.Mq["macro"], gte.group_names["macro"]
                if prep.task == "single" and gte.Mq["macro"].shape[1] <= len(prep.label_names):
                    names = list(prep.label_names)[:M.shape[1]]
                per = {n: int(((M[:, j] > 0) & excl).sum()) for j, n in enumerate(names) if ((M[:, j] > 0) & excl).any()}
                row["excluded_by_group"] = ";".join(f"{k}:{v}" for k, v in per.items())
                rare_proto = "macro_label" if "macro_label" in gte.Mq else "macro"
                rmask = rare_groups(gte, rare_proto)
                has_rare = (gte.Mq[rare_proto][:, rmask] > 0).any(1) if rmask.any() else np.zeros(nq, bool)
                row.update({"rare_queries": int(has_rare.sum()), "rare_excluded": int((has_rare & excl).sum()),
                            "rare_excluded_share": float((has_rare & excl).sum() / max(has_rare.sum(), 1))})
                # fixed lists from the training labels, scored on the test queries
                vecs = lazy_vectors(gtr, seed)
                lc = aggregate(eval_fixed(vecs["lazy_common"], gte, device, chunk), gte)
                lr = aggregate(eval_fixed(vecs["lazy_rare"], gte, device, chunk), gte)
                rd = aggregate(eval_fixed(vecs["random"], gte, device, chunk), gte)
                cf = gte.fixed_list_closed_form((10,))
                p_rand = expected_random_p(gte)
                row.update({"P@10.lazy_train": lc["micro.P@10"], "P@10.best_fixed_test": cf["P@10.micro.fixed_best"],
                            "P@10.random_expected": p_rand,
                            "ratio.lazy_train": lc["micro.P@10"] / p_rand,
                            "ratio.best_fixed_test": cf["P@10.micro.fixed_best"] / cf["P@10.micro.random"],
                            "mAP.lazy_train": lc["micro.mAP"], "mAP.random_list": rd["micro.mAP"],
                            "macro.mAP.lazy_rare": lr.get("macro.mAP", float("nan")),
                            "macro.mAP.random_list": rd.get("macro.mAP", float("nan"))})
                pos = (gte.dg > 0) & (gte.q["micro"] > 0)
                row["beta_perfect_matcher"] = ols_slope(np.log(gte.dg[pos]), np.log(gte.q["micro"][pos]))
                ceil = gte.ceilings()
                for k in ("Lambda.micro.uniform", "Lambda.pair.uniform", "Lambda.macro.uniform"):
                    row[k] = ceil[k]
                row["seconds"] = round(time.time() - t0, 1)
                rows.append(row)
                LOG.info("E7 labels %-14s %-10s excluded %d/%d (%.2f%%), rare %d/%d | P@10 lazy(train) %.3f "
                         "best fixed(test) %.3f random %.3f | ratios %.2f / %.2f | beta perfect matcher %.3f",
                         ds, rule, row["excluded"], nq, 100 * row["excluded_share"], row["rare_excluded"],
                         row["rare_queries"], lc["micro.P@10"], cf["P@10.micro.fixed_best"], p_rand,
                         row["ratio.lazy_train"], row["ratio.best_fixed_test"], row["beta_perfect_matcher"])
    return rows


# ----------------------------------------------------------------------------- stage: label-aware encoders
def stage_label_aware(cfg: dict, dsets: dict, device: str) -> tuple[list[dict], list[dict]]:
    grid_rows, chosen_rows = [], []
    seed = int(cfg.get("seed", 0))
    chunk = int(cfg.get("chunk", 256))
    lams = [float(x) for x in cfg["lams"]]
    objectives = list(cfg["objectives"])
    for ds in cfg["datasets"]:
        rule = primary_rule(dsets, ds)
        with safeio.keep_going(f"E7 label-aware {ds}", experiment="e7", dataset=ds, rule=rule):
            prep = get_prepared(ds, dsets)
            gtr = graph_for(prep, rule, "train", None, seed)
            graphs = {sp: graph_for(prep, rule, sp, None, seed) for sp in ("val", "test")}
            logp = {p: torch.as_tensor(safe_log(gtr.q[p]), dtype=torch.float32, device=device)
                    for p in cfg.get("priors", ["pair", "macro"])}
            shifts = {"plain": None}
            for p, lp in logp.items():
                for lam in lams:
                    shifts[f"{p}.lam{lam:g}"] = lam * (lp - lp.max())
            vecs = lazy_vectors(gtr, seed)
            ref = {sp: {n: aggregate(eval_fixed(vecs[n], g, device, chunk), g) for n in ("lazy_common", "lazy_rare")}
                   for sp, g in graphs.items()}
            for enc in encoder_list(cfg, ds):
                with safeio.keep_going(f"E7 label-aware {ds} {enc}", experiment="e7", dataset=ds, encoder=enc):
                    t0 = time.time()
                    E = normalized_features(prep, enc, device)
                    res = {}
                    for sp, g in graphs.items():
                        Q = E[torch.as_tensor(np.array(g.q_idx), device=device)]
                        Gm = E[torch.as_tensor(np.array(g.g_idx), device=device)]
                        per = eval_variants(Q, Gm, shifts, g, chunk)
                        res[sp] = {name: aggregate(pq, g) for name, pq in per.items()}
                    for name in shifts:
                        grid_rows.append({"dataset": ds, "rule": rule, "encoder": enc, "variant": name,
                                          **{f"{sp}.{k}": v for sp in res for k, v in res[sp][name].items()}})
                    for obj in objectives:
                        best = max(shifts, key=lambda n: np.nan_to_num(res["val"][n].get(obj, np.nan), nan=-np.inf))
                        lazy_name = "lazy_rare" if obj.startswith("macro") else "lazy_common"
                        chosen_rows.append({"dataset": ds, "rule": rule, "encoder": enc, "objective": obj,
                                            "chosen_on_val": best, "test.plain": res["test"]["plain"].get(obj),
                                            "test.label_aware": res["test"][best].get(obj),
                                            "gain": res["test"][best].get(obj) - res["test"]["plain"].get(obj),
                                            "lazy_list": lazy_name, "test.lazy": ref["test"][lazy_name].get(obj),
                                            "label_aware_minus_lazy": res["test"][best].get(obj)
                                            - ref["test"][lazy_name].get(obj),
                                            "val.plain": res["val"]["plain"].get(obj), "val.chosen": res["val"][best].get(obj)})
                        LOG.info("E7 label-aware %-10s %-14s %-12s plain %.3f -> %.3f (%s) | lazy %.3f",
                                 ds, enc, obj, res["test"]["plain"].get(obj), res["test"][best].get(obj), best,
                                 ref["test"][lazy_name].get(obj))
                    LOG.info("E7 label-aware %s %s done in %.0fs", ds, enc, time.time() - t0)
                    del E
    return grid_rows, chosen_rows


# ----------------------------------------------------------------------------- stage: re-splits
def stage_resplit(cfg: dict, dsets: dict, device: str) -> tuple[list[dict], list[dict]]:
    rows = []
    seed = int(cfg.get("seed", 0))
    chunk = int(cfg.get("chunk", 256))
    fractions = tuple(float(x) for x in cfg.get("fractions", (0.7, 0.1, 0.2)))
    for ds in cfg["datasets"]:
        rule = primary_rule(dsets, ds)
        with safeio.keep_going(f"E7 resplit {ds}", experiment="e7", dataset=ds, rule=rule):
            prep = get_prepared(ds, dsets)
            groups = prep.manifest["group_id"].astype(str).values
            feats = {}
            for enc in encoder_list(cfg, ds):
                try:
                    feats[enc] = normalized_features(prep, enc, device)
                except FileNotFoundError as e:
                    LOG.warning("E7 resplit %s: %s skipped (%s)", ds, enc, e)
            splits = [("original", prep.split_idx("train"), prep.split_idx("test"))]
            for s in cfg.get("resplit_seeds", [1, 2, 3, 4, 5]):
                lab = group_splits(groups, fractions, int(s))
                splits.append((f"seed{s}", np.flatnonzero(lab == "train"), np.flatnonzero(lab == "test")))
            for name, tr, te in splits:
                t0 = time.time()
                gte = make_graph(prep, rule, te, tr)
                gtr = make_graph(prep, rule, tr, tr, leave_one_out=True)
                ceil = gte.ceilings()
                base = {"dataset": ds, "rule": rule, "split": name, "n_train": len(tr), "n_test": len(te),
                        "n_test_groups": int(len(np.unique(groups[te]))), "excluded": int((~gte.valid).sum()),
                        "Lambda.micro.uniform": ceil["Lambda.micro.uniform"],
                        "Lambda.pair.uniform": ceil["Lambda.pair.uniform"],
                        "Lambda.macro.uniform": ceil["Lambda.macro.uniform"],
                        "P@10.random_expected": expected_random_p(gte)}
                for lname, vec in lazy_vectors(gtr, seed).items():
                    rows.append({**base, "ranker": lname, **aggregate(eval_fixed(vec, gte, device, chunk), gte)})
                for enc, E in feats.items():
                    Q = E[torch.as_tensor(np.array(te), device=device)]
                    Gm = E[torch.as_tensor(np.array(tr), device=device)]
                    pq = eval_variants(Q, Gm, {"plain": None}, gte, chunk)["plain"]
                    rows.append({**base, "ranker": f"encoder.{enc}", **aggregate(pq, gte)})
                LOG.info("E7 resplit %-10s %-9s train %d test %d (%d groups) excluded %d | Lambda pair %.3f macro %.3f "
                         "micro %.3f | %.0fs", ds, name, len(tr), len(te), base["n_test_groups"], base["excluded"],
                         base["Lambda.pair.uniform"], base["Lambda.macro.uniform"], base["Lambda.micro.uniform"],
                         time.time() - t0)
            del feats
    return rows, resplit_summary(rows)


def resplit_summary(rows: list[dict]) -> list[dict]:
    """Per dataset over the new splits (the original split is listed separately): the free part of P@10, the
    ceilings, and how often the lazy lists stay ahead of the best frozen encoder."""
    out = []
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        by_split: dict = {}
        for r in rows:
            if r["dataset"] == ds:
                by_split.setdefault(r["split"], {})[r["ranker"]] = r
        for scope in ("original", "new"):
            names = [s for s in by_split if (s == "original") == (scope == "original")]
            if not names:
                continue
            rec: dict = {"dataset": ds, "scope": scope, "n_splits": len(names)}
            vals: dict = {k: [] for k in ("gain_P@10", "ratio_P@10", "lazy_P@10", "lazy_mAP", "best_enc_P@10",
                                          "best_enc_mAP", "rare_macro_mAP", "best_enc_macro_mAP", "Lambda.pair.uniform",
                                          "Lambda.macro.uniform", "Lambda.micro.uniform", "excluded")}
            wins = {"lazy_mAP_above_best_encoder": 0, "lazy_P@10_above_best_encoder": 0,
                    "rare_macro_mAP_above_best_encoder": 0}
            for s in names:
                rk = by_split[s]
                lc, lr = rk["lazy_common"], rk["lazy_rare"]
                encs = [v for k, v in rk.items() if k.startswith("encoder.")]
                if not encs:
                    continue
                be_p = max(e["micro.P@10"] for e in encs)
                be_m = max(e["micro.mAP"] for e in encs)
                be_b = max(e["macro.mAP"] for e in encs)
                vals["gain_P@10"].append(lc["micro.P@10"] - lc["P@10.random_expected"])
                vals["ratio_P@10"].append(lc["micro.P@10"] / lc["P@10.random_expected"])
                vals["lazy_P@10"].append(lc["micro.P@10"])
                vals["lazy_mAP"].append(lc["micro.mAP"])
                vals["best_enc_P@10"].append(be_p)
                vals["best_enc_mAP"].append(be_m)
                vals["rare_macro_mAP"].append(lr["macro.mAP"])
                vals["best_enc_macro_mAP"].append(be_b)
                for k in ("Lambda.pair.uniform", "Lambda.macro.uniform", "Lambda.micro.uniform", "excluded"):
                    vals[k].append(lc[k])
                wins["lazy_mAP_above_best_encoder"] += int(lc["micro.mAP"] > be_m)
                wins["lazy_P@10_above_best_encoder"] += int(lc["micro.P@10"] > be_p)
                wins["rare_macro_mAP_above_best_encoder"] += int(lr["macro.mAP"] > be_b)
            for k, v in vals.items():
                if v:
                    rec[f"{k}.mean"] = float(np.mean(v))
                    rec[f"{k}.min"] = float(np.min(v))
                    rec[f"{k}.max"] = float(np.max(v))
            rec.update(wins)
            out.append(rec)
            if scope == "new" and vals["gain_P@10"]:
                LOG.info("E7 resplit %-10s %d new splits: P@10 gain %.3f-%.3f, ratio %.2f-%.2f, lazy mAP above best "
                         "encoder in %d, rare-first macro mAP above in %d", ds, len(names), min(vals["gain_P@10"]),
                         max(vals["gain_P@10"]), min(vals["ratio_P@10"]), max(vals["ratio_P@10"]),
                         wins["lazy_mAP_above_best_encoder"], wins["rare_macro_mAP_above_best_encoder"])
    return out


# ----------------------------------------------------------------------------- stage: permutation of a perfect matcher
@torch.no_grad()
def stage_perm_oracle(cfg: dict, dsets: dict, device: str) -> list[dict]:
    rows = []
    seed = int(cfg.get("seed", 0))
    n_perm = int(cfg.get("n_perm", 20))
    chunk = int(cfg.get("perm_chunk", 1024))
    for ds in cfg["datasets"]:
        rule = primary_rule(dsets, ds)
        with safeio.keep_going(f"E7 perm_oracle {ds}", experiment="e7", dataset=ds, rule=rule):
            t0 = time.time()
            prep = get_prepared(ds, dsets)
            graph = graph_for(prep, rule, "test", None, 0)
            nq, G = len(graph.dq), len(graph.dg)
            L = min(100, G)
            gen = torch.Generator().manual_seed(seed)
            perfect = torch.empty(nq, L, dtype=torch.int64)
            for s in range(0, nq, chunk):
                e = min(s + chunk, nq)
                A = graph.block(s, e).cpu()
                keys = torch.rand(A.shape, generator=gen, dtype=torch.float32) + 2.0 * A.float()
                perfect[s:e] = keys.topk(L, dim=1).indices
            lists = {"perfect_matcher": perfect}
            rk = {r["name"]: r for r in find_rankers(ds, rule) if r["kind"] in ("random", "lazy")}
            if "random" in rk:  # the E1 random list, so that "random" equals the E6 reference
                lists["random"] = torch.as_tensor(np.asarray(load_arrays(rk["random"]["dir"], ["top"])["top"])[:, :L]
                                                  .astype(np.int64))
            rng = np.random.default_rng(seed)  # the same derangements as E6
            perms = [torch.as_tensor(derangement(nq, rng)) for _ in range(n_perm)]
            W = protocol_weights(graph)
            P = list(graph.protocols)
            Wt = torch.as_tensor(np.stack([W[p] for p in P], 0))
            num = {n: np.zeros((n_perm + 1, len(P), len(PERM_METRICS))) for n in lists}
            den = {n: np.zeros_like(v) for n, v in num.items()}
            for s in range(0, nq, chunk):
                e = min(s + chunk, nq)
                A = graph.block(s, e).cpu()
                n_rel = A.sum(1)
                w = Wt[:, s:e]
                for n, top in lists.items():
                    for pi in range(n_perm + 1):
                        X = metrics_from_top(A, top[s:e] if pi == 0 else top[perms[pi - 1][s:e]], n_rel)
                        num[n][pi] += (w @ torch.nan_to_num(X, nan=0.0)).numpy()
                        den[n][pi] += (w @ torch.isfinite(X).double()).numpy()
            mean = {n: num[n] / np.where(den[n] > 0, den[n], np.nan) for n in lists}
            rand = mean["random"][0] if "random" in mean else np.full((len(P), len(PERM_METRICS)), np.nan)
            for k in KS:  # exact expectation for P@k and R@k, as in E6
                for pj, p in enumerate(P):
                    rand[pj, PERM_METRICS.index(f"P@{k}")] = expected_random_p(graph, p)
                    rand[pj, PERM_METRICS.index(f"R@{k}")] = min(k, G) / G
            m = mean["perfect_matcher"]
            for pj, p in enumerate(P):
                for mj, met in enumerate(PERM_METRICS):
                    true, perm = m[0, pj, mj], float(np.mean(m[1:, pj, mj]))
                    gain = true - rand[pj, mj]
                    rows.append({"dataset": ds, "rule": rule, "ranker": "perfect_matcher", "protocol": p, "metric": met,
                                 "true": float(true), "perm_mean": perm, "random": float(rand[pj, mj]),
                                 "survives": float((perm - rand[pj, mj]) / gain) if gain > 0 else float("nan")})
            sel = {r["metric"]: r for r in rows if r["dataset"] == ds and r["protocol"] == "micro"}
            LOG.info("E7 perm_oracle %-10s perfect matcher survives: P@10 %.3f, AP@100 %.3f, NDCG@100 %.3f (%.0fs)",
                     ds, sel["P@10"]["survives"], sel["AP@100"]["survives"], sel["NDCG@100"]["survives"],
                     time.time() - t0)
    return rows


# ----------------------------------------------------------------------------- stage: exact random ranking
RANDOM_KS = (1, 5, 10, 20, 50, 100)


def _lgamma(x: np.ndarray) -> np.ndarray:
    return torch.lgamma(torch.as_tensor(np.asarray(x, dtype=np.float64))).numpy()


def _log_comb(n: np.ndarray, k: np.ndarray) -> np.ndarray:
    """log C(n, k) elementwise; -inf where k > n or k < 0."""
    n, k = np.broadcast_arrays(np.asarray(n, dtype=np.float64), np.asarray(k, dtype=np.float64))
    ok = (k >= 0) & (k <= n)
    out = np.full(n.shape, -np.inf)
    out[ok] = _lgamma(n[ok] + 1) - _lgamma(k[ok] + 1) - _lgamma(n[ok] - k[ok] + 1)
    return out


def expected_rr(d: int, G: int) -> float:
    """Exact E[1 / rank of the first relevant image] for d relevant images among G in a random order."""
    if d <= 0:
        return float("nan")
    r = np.arange(1, G - d + 2, dtype=np.float64)
    logp = _log_comb(G - r, d - 1) - _log_comb(G, d)  # P(first relevant image at rank r)
    return float((np.exp(logp) / r).sum())


def expected_random_metrics(dq: np.ndarray, G: int, ks=RANDOM_KS) -> dict:
    """Exact expectation of every per-query metric of qbc.metrics.ranking_metrics_from_sorted over a uniformly random
    ranking of the G database images, for queries with dq relevant images (NaN where dq == 0, as in the metrics).

    With d relevant images, k' = min(k, G), H_n the n-th harmonic number and c_n = sum_{i<=n} 1/log2(i+1):
      P@k = d/G               R@k = k'/G               Hit@k = 1 - C(G-d, k')/C(G, k')
      AP@k = [d/G H_k' + d(d-1)/(G(G-1)) (k' - H_k')] / min(k', d)
      NDCG@k = d/G c_k' / c_min(k', d)
      AP (full ranking, mAP) = (d-1)/(G-1) + H_G (G-d)/(G(G-1)),  i.e. AP@G
      RP = d/G                RR = sum_r 1/r C(G-r, d-1)/C(G, d)
    AP@k follows from E[rel_i] = d/G and E[rel_i rel_j] = d(d-1)/(G(G-1)) for i != j, since AP@k sums P@i rel_i.
    Note that the expected AP is never below the expected P@k, by (G-d)(H_G-1)/(G(G-1)) >= 0."""
    dq = np.asarray(dq, dtype=np.float64)
    ud, inv = np.unique(dq, return_inverse=True)
    d = np.maximum(ud, 1.0)  # the value for d = 0 is replaced by NaN below
    H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, G + 1))])
    c = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(2, G + 2)))])
    both = d * (d - 1) / (G * (G - 1)) if G > 1 else np.zeros_like(d)
    vals = {}
    for k in ks:
        kk = min(k, G)
        m = np.minimum(d, kk)
        vals[f"P@{k}"] = d / G
        vals[f"R@{k}"] = np.full_like(d, kk / G)
        vals[f"Hit@{k}"] = 1.0 - np.exp(_log_comb(G - d, kk) - _log_comb(G, kk))
        vals[f"AP@{k}"] = (d / G * H[kk] + both * (kk - H[kk])) / m
        vals[f"NDCG@{k}"] = d / G * c[kk] / c[m.astype(np.int64)]
    vals["AP"] = (d / G * H[G] + both * (G - H[G])) / d
    vals["RP"] = d / G
    vals["RR"] = np.array([expected_rr(int(x), G) for x in d])
    return {name: np.where(dq > 0, v[inv], np.nan) for name, v in vals.items()}


@torch.no_grad()
def check_random_mc(graph: RelevanceGraph, exact: dict, n_queries: int, draws: int, seed: int) -> dict:
    """Monte Carlo check of the closed forms: `draws` uniformly random rankings of the database, scored with
    qbc.metrics on up to n_queries valid queries. Returns, over every metric, the largest |z| of a query's mean
    against its exact value and of the mean over these queries against the mean of the exact values."""
    valid = np.flatnonzero(graph.valid)
    if not len(valid):
        return {}
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(valid, size=min(n_queries, len(valid)), replace=False))
    A = torch.cat([graph.block(int(i), int(i) + 1).cpu() for i in pick])
    n_rel = A.sum(1)
    gen = torch.Generator().manual_seed(seed)
    s1: dict = {}
    s2: dict = {}
    for _ in range(draws):
        met = ranking_metrics_from_sorted(A[:, torch.randperm(A.shape[1], generator=gen)], n_rel, RANDOM_KS)
        for k, v in met.items():
            if k in exact:
                v = v.double().numpy()
                s1[k] = s1.get(k, 0.0) + v
                s2[k] = s2.get(k, 0.0) + v * v
    worst = {"mc_queries": len(pick), "mc_draws": draws, "max_z_query": 0.0, "max_z_mean": 0.0,
             "max_abs_dev_mean": 0.0, "worst_metric": ""}
    for k in s1:
        m = s1[k] / draws
        var = np.maximum(s2[k] / draws - m * m, 0.0) * draws / max(draws - 1, 1)
        ex = exact[k][pick]
        # every metric lies in [0, 1]; a standard error below 1/draws is not trusted, since a rare value that no
        # draw happened to hit (e.g. Hit@k = 0 when almost every list has a relevant image) leaves zero spread
        se_q = np.maximum(np.sqrt(var / draws), 1.0 / draws)
        z_q = np.abs(m - ex) / se_q
        # the draws are shared by the queries; this ignores the (positive) covariance between queries, so it is
        # conservative only in the sense of flagging too often
        dev_m = abs(m.mean() - ex.mean())
        z_m = dev_m / max(float(np.sqrt(var.mean() / draws)), 1.0 / draws)
        if z_q.max() > worst["max_z_query"]:
            worst["max_z_query"], worst["worst_metric"] = float(z_q.max()), k
        worst["max_z_mean"] = max(worst["max_z_mean"], float(z_m))
        worst["max_abs_dev_mean"] = max(worst["max_abs_dev_mean"], float(dev_m))
    return worst


def stage_random_exact(cfg: dict, dsets: dict, device: str) -> tuple[list[dict], list[dict]]:
    rows, checks = [], []
    seed = int(cfg.get("seed", 0))
    chunk = int(cfg.get("chunk", 256))
    mc_draws, mc_queries = int(cfg.get("mc_draws", 100)), int(cfg.get("mc_queries", 64))
    for ds in cfg.get("label_datasets", cfg["datasets"]):
        for rule in dsets[ds]["rules"]:
            with safeio.keep_going(f"E7 random_exact {ds} {rule}", experiment="e7", dataset=ds, rule=rule):
                t0 = time.time()
                prep = get_prepared(ds, dsets)
                gte = graph_for(prep, rule, "test", None, seed)
                gtr = graph_for(prep, rule, "train", None, seed)
                G = len(gte.dg)
                exact = expected_random_metrics(gte.dq, G)
                vecs = lazy_vectors(gtr, seed)
                listed = {n: eval_fixed(vecs[n], gte, device, chunk) for n in ("random", "lazy_common", "lazy_rare")}
                base = {"dataset": ds, "rule": rule, "primary": rule == primary_rule(dsets, ds),
                        "n_test": len(gte.dq), "n_valid": int(gte.valid.sum()), "n_train": G}
                for p in gte.protocols:
                    for name, v in exact.items():
                        rec = {**base, "protocol": p, "metric": "mAP" if name == "AP" else name,
                               "random_expected": wmean(v, gte.mu[p])}
                        for n, short in (("random", "random_seeded_list"), ("lazy_common", "lazy_common"),
                                         ("lazy_rare", "lazy_rare")):
                            rec[short] = wmean(listed[n][name], gte.mu[p]) if name in listed[n] else float("nan")
                        rows.append(rec)
                chk = check_random_mc(gte, exact, mc_queries, mc_draws, seed)
                checks.append({**base, **chk, "seconds": round(time.time() - t0, 1)})
                if chk and max(chk["max_z_query"], chk["max_z_mean"]) > 6:
                    LOG.warning("E7 random_exact %s %s: Monte Carlo disagrees with the closed form (%s, |z| %.1f)",
                                ds, rule, chk["worst_metric"], chk["max_z_query"])
                sel = {(r["protocol"], r["metric"]): r for r in rows if r["dataset"] == ds and r["rule"] == rule}
                LOG.info("E7 random_exact %-14s %-10s random ranking, exact (seeded list): P@10 %.3f (%.3f), "
                         "mAP %.3f (%.3f), macro mAP %.3f (%.3f) | MC max |z| %.1f | %.0fs", ds, rule,
                         sel[("micro", "P@10")]["random_expected"], sel[("micro", "P@10")]["random_seeded_list"],
                         sel[("micro", "mAP")]["random_expected"], sel[("micro", "mAP")]["random_seeded_list"],
                         sel[("macro", "mAP")]["random_expected"], sel[("macro", "mAP")]["random_seeded_list"],
                         chk.get("max_z_query", float("nan")), time.time() - t0)
    return rows, checks


# ----------------------------------------------------------------------------- entry point
STAGES = ("labels", "random_exact", "perm_oracle", "label_aware", "resplit")


def run(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    device = pick_device(cfg.get("device", "auto"))
    stages = cfg.get("stages") or list(STAGES)
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise ValueError(f"unknown E7 stage(s) {bad}; choose from {STAGES}")
    out = safeio.ensure_dir(safeio.work_root() / "results" / "e7" / f"review_{safeio.stamp()}")
    LOG.info("E7 stages %s on %s -> %s", stages, device, out)
    info = {"config": cfg, "device": device, "stages": {}}
    for st in stages:
        t0 = time.time()
        with safeio.keep_going(f"E7 stage {st}", experiment="e7"):
            if st == "labels":
                rows = stage_labels(cfg, dsets, device)
                if rows:
                    safeio.write_csv_new(out / "labels.csv", rows)
            elif st == "label_aware":
                grid, chosen = stage_label_aware(cfg, dsets, device)
                if grid:
                    safeio.write_csv_new(out / "label_aware_grid.csv", grid)
                if chosen:
                    safeio.write_csv_new(out / "label_aware.csv", chosen)
            elif st == "resplit":
                rows, summ = stage_resplit(cfg, dsets, device)
                if rows:
                    safeio.write_csv_new(out / "resplit.csv", rows)
                if summ:
                    safeio.write_csv_new(out / "resplit_summary.csv", summ)
            elif st == "perm_oracle":
                rows = stage_perm_oracle(cfg, dsets, device)
                if rows:
                    safeio.write_csv_new(out / "perm_oracle.csv", rows)
            elif st == "random_exact":
                rows, chk = stage_random_exact(cfg, dsets, device)
                if rows:
                    safeio.write_csv_new(out / "random_exact.csv", rows)
                if chk:
                    safeio.write_csv_new(out / "random_exact_check.csv", chk)
        info["stages"][st] = {"seconds": round(time.time() - t0, 1)}
        LOG.info("E7 stage %s finished in %.0fs", st, time.time() - t0)
    safeio.write_json_new(out / "info.json", info)
    LOG.info("E7 -> %s (copy this folder to the code folder's results/e7/)", out)
    return out
