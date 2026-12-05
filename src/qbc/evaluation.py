"""One evaluation pass: any scorer x one RelevanceGraph -> per-query arrays + summary.

A scorer is a function score_fn(s, e) -> (e - s, G) tensor of scores for queries s:e.
Used by E1 (fixed lists), E2 (frozen encoders), E2b (debiased scores), E3 (every epoch).

Outputs of `run_eval` (all written once, into out_dir):
  per_query.npz  valid, dq, every ranking metric, LK (n, |K|, |laws|, |taus|), top-100 ids, kNN outputs
  gallery.npz    dg, q per protocol, R per law, exposure counts N_k, implied marginals (|taus|, G)
  summary.json   micro / pair / macro aggregates with Hoeffding, Bernstein and bootstrap intervals,
                 per-group (class or finding) metrics, rare-group metrics, kNN classification,
                 L_K at the calibrated tau, ceilings Lambda, margins, hubness and popularity slopes
  summary.long.csv  the same summary flattened, one row per number
  info.json      what was evaluated
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import safeio
from .metrics import RANK_KS, contrastive_scores, implied_marginal, ranking_metrics_from_sorted
from .relevance import RelevanceGraph
from .stats import aggregate, gini, ols_slope, skewness

LOG = logging.getLogger("qbc.eval")

DEFAULT_TAUS = tuple(float(t) for t in np.round(np.logspace(-3, 0, 13), 6)) + (2.0, 5.0)


@dataclass
class EvalConfig:
    ks: tuple = RANK_KS
    lk_Ks: tuple = (16, 64, 256, 1024)
    lk_laws: tuple = ("uniform", "balanced", "pop")
    taus: tuple = DEFAULT_TAUS
    draws: int = 4
    knn_ks: tuple = (1, 5, 10, 20)
    exposure_ks: tuple = (10, 100)
    top_save: int = 100
    chunk: int = 256
    seed: int = 0
    n_boot: int = 1000
    delta: float = 0.05
    rare_rule: str = "below_uniform"  # single: share < 1/C; multi: prevalence below median

    @classmethod
    def from_dict(cls, d: dict | None):
        d = dict(d or {})
        for k in ("ks", "lk_Ks", "lk_laws", "taus", "knn_ks", "exposure_ks"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def to_dict(self):
        return asdict(self)


def _gen(seed: int, chunk_idx: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) * 1_000_003 + int(chunk_idx))
    return g


@torch.no_grad()
def compute(score_fn, graph: RelevanceGraph, cfg: EvalConfig, device="cpu", lk_override=None,
            gallery_labels_single: np.ndarray | None = None, gallery_labels_multi: np.ndarray | None = None):
    """Run the scorer over all queries. Returns (per_query dict, gallery dict)."""
    nq, G = len(graph.dq), len(graph.dg)
    ks = tuple(k for k in cfg.ks)
    kmax_top = min(max(max(cfg.knn_ks), max(cfg.exposure_ks), cfg.top_save), G)
    laws = {law: torch.as_tensor(graph.R[law]) for law in cfg.lk_laws}
    Ks = tuple(k for k in cfg.lk_Ks)
    pq = {}
    LK = np.full((nq, len(Ks), len(laws), len(cfg.taus)), np.nan, dtype=np.float32)
    top = np.full((nq, kmax_top), -1, dtype=np.int32)
    exposure = {k: np.zeros(G, dtype=np.int64) for k in cfg.exposure_ks}
    imp = torch.zeros(len(cfg.taus), G, dtype=torch.float64, device=device)
    knn_single = {k: np.full(nq, -1, dtype=np.int64) for k in cfg.knn_ks} if gallery_labels_single is not None else None
    knn_multi = ({k: np.zeros((nq, gallery_labels_multi.shape[1]), dtype=np.float32) for k in cfg.knn_ks}
                 if gallery_labels_multi is not None else None)
    yg_s = torch.as_tensor(gallery_labels_single, device=device) if gallery_labels_single is not None else None
    yg_m = torch.as_tensor(gallery_labels_multi, dtype=torch.float32, device=device) if gallery_labels_multi is not None else None
    t0 = time.time()
    for ci, s in enumerate(range(0, nq, cfg.chunk)):
        e = min(s + cfg.chunk, nq)
        S = score_fn(s, e).to(device).float()
        A = graph.block(s, e).to(device)
        n_rel = A.sum(1)
        self_cols = None
        if graph.self_index is not None:
            self_cols = torch.as_tensor(graph.self_index[s:e], device=device).long()
        S_rank = S.clone()
        if self_cols is not None:
            r = torch.nonzero(self_cols >= 0).flatten()
            S_rank[r, self_cols[r]] = float("-inf")
        order = torch.argsort(S_rank, dim=1, descending=True)
        rel_sorted = A.gather(1, order)
        met = ranking_metrics_from_sorted(rel_sorted, n_rel, ks)
        for k, v in met.items():
            pq.setdefault(k, np.full(nq, np.nan))[s:e] = v.cpu().numpy()
        tk = order[:, :kmax_top]
        top[s:e] = tk.cpu().numpy().astype(np.int32)
        valid = n_rel > 0
        for k in cfg.exposure_ks:
            kk = min(k, G)
            exposure[k] += np.bincount(tk[valid, :kk].flatten().cpu().numpy(), minlength=G)
        if yg_s is not None:
            for k in cfg.knn_ks:
                nb = yg_s[tk[:, :min(k, G)]]
                C = int(yg_s.max().item()) + 1
                votes = torch.nn.functional.one_hot(nb, C).sum(1)  # exact integer counts, no atomics
                knn_single[k][s:e] = votes.argmax(1).cpu().numpy()
        if yg_m is not None:
            for k in cfg.knn_ks:
                knn_multi[k][s:e] = yg_m[tk[:, :min(k, G)]].mean(1).cpu().numpy()
        lk = contrastive_scores(S, A, laws, Ks, cfg.taus, cfg.draws, _gen(cfg.seed, ci), lk_override, self_cols)
        for li, law in enumerate(laws):
            LK[s:e, :, li, :] = lk[law].cpu().numpy()
        imp += implied_marginal(S, valid, cfg.taus, self_cols)
        if ci % 20 == 0:
            LOG.info("eval chunk %d (%d/%d queries) %.1fs", ci, e, nq, time.time() - t0)
    pq["LK"] = LK
    pq["top"] = top[:, :min(cfg.top_save, top.shape[1])]
    pq["valid"] = graph.valid
    pq["dq"] = graph.dq
    if knn_single is not None:
        for k, v in knn_single.items():
            pq[f"knn_pred@{k}"] = v
    if knn_multi is not None:
        for k, v in knn_multi.items():
            pq[f"knn_score@{k}"] = v
    nvalid = max(int(graph.valid.sum()), 1)
    gal = {"dg": graph.dg, "implied": (imp / nvalid).cpu().numpy()}
    for p in graph.protocols:
        gal[f"q.{p}"] = graph.q[p]
    for law in graph.LAWS:
        gal[f"R.{law}"] = graph.R[law]
    for k, v in exposure.items():
        gal[f"exposure@{k}"] = v
    return pq, gal


def rare_groups(graph: RelevanceGraph, protocol="macro") -> np.ndarray:
    """Boolean mask over the groups of `protocol` that count as rare (gallery prevalence)."""
    Mg = graph.Mg[protocol]
    prev = Mg.sum(0) / Mg.shape[0]
    names = graph.group_names[protocol]
    if graph.task == "single":
        return prev < 1.0 / len(prev)
    # multi-label: findings below the median finding prevalence; the normal/abnormal groups are not rare
    mask = np.zeros(len(names), dtype=bool)
    fidx = [i for i, n in enumerate(names) if n.startswith("label")]
    if fidx:
        med = np.median(prev[fidx])
        for i in fidx:
            mask[i] = prev[i] < med
    return mask


def choose_tau(LK: np.ndarray, graph: RelevanceGraph, cfg: EvalConfig) -> dict:
    """tau maximising the weighted mean L_K, per protocol, law and K (use on the validation split)."""
    out = {}
    for p in graph.protocols:
        w = graph.mu[p]
        out[p] = {}
        for li, law in enumerate(cfg.lk_laws):
            out[p][law] = {}
            for ki, K in enumerate(cfg.lk_Ks):
                vals = []
                for ti in range(len(cfg.taus)):
                    x = LK[:, ki, li, ti].astype(np.float64)
                    m = np.isfinite(x) & (w > 0)
                    vals.append((x[m] * w[m]).sum() / max(w[m].sum(), 1e-300) if m.any() else -np.inf)
                out[p][law][str(K)] = float(cfg.taus[int(np.argmax(vals))])
    return out


def summarize(pq: dict, gal: dict, graph: RelevanceGraph, cfg: EvalConfig, tau_star: dict | None = None,
              class_names: list[str] | None = None, label_names: list[str] | None = None,
              yq_single: np.ndarray | None = None, yq_multi: np.ndarray | None = None) -> dict:
    valid = graph.valid
    dq = graph.dq
    rank_names = [k for k in pq if "@" in k and not k.startswith("knn") or k in ("AP", "RP", "RR")]
    rank_names = [k for k in rank_names if isinstance(pq[k], np.ndarray) and pq[k].ndim == 1]
    summ = {"graph": graph.summary(), "n_valid": int(valid.sum())}
    # ranking metrics, every protocol, with intervals
    first = graph.protocols[0]
    agg = {}
    for p in graph.protocols:
        a = aggregate({k: pq[k] for k in rank_names}, [p], graph.Mq.get(p, graph.Mq["macro"]), valid, dq,
                      cfg.delta, None, cfg.n_boot, cfg.seed)
        agg[p] = a[p]
    summ["rank"] = agg
    # pooled recall (sum of hits / sum of n_rel), the pair-pooled reading of Recall@k
    pooled = {}
    for k in cfg.ks:
        hits = np.nan_to_num(pq[f"R@{k}"]) * dq
        pooled[f"R@{k}"] = float(hits[valid].sum() / max(dq[valid].sum(), 1))
    summ["pooled_recall"] = pooled
    # per-group metrics and rare groups
    pg = {}
    for p in graph.Mq:
        M = graph.Mq[p]
        names = graph.group_names[p]
        if p == "macro" and class_names is not None and graph.task == "single":
            names = list(class_names) + names[len(class_names):]
        if p == "macro_label" and label_names is not None:
            names = list(label_names) + ["normal"]
        rare = rare_groups(graph, p)
        per = {}
        for gi, gname in enumerate(names[:M.shape[1]]):  # a small subset can miss the last classes
            m = (M[:, gi] > 0) & valid
            if not m.any():
                continue
            per[gname] = {"n_queries": int(m.sum()), "rare": bool(rare[gi]),
                          "gallery_share": float(graph.Mg[p][:, gi].mean()),
                          **{k: float(np.nanmean(pq[k][m])) for k in rank_names}}
        rare_names = [n for n in per if per[n]["rare"]]
        common_names = [n for n in per if not per[n]["rare"]]
        def gm(ns):
            return {k: float(np.mean([per[n][k] for n in ns])) for k in rank_names} if ns else {}
        pg[p] = {"groups": per, "rare_groups": rare_names, "rare_mean": gm(rare_names),
                 "common_mean": gm(common_names), "all_groups_mean": gm(list(per))}
    summ["per_group"] = pg
    # kNN classification
    knn = {}
    if yq_single is not None and any(k.startswith("knn_pred@") for k in pq):
        from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
        for k in cfg.knn_ks:
            pred = pq[f"knn_pred@{k}"]
            knn[f"@{k}"] = {"accuracy": float((pred == yq_single).mean()),
                            "balanced_accuracy": float(balanced_accuracy_score(yq_single, pred)),
                            "macro_f1": float(f1_score(yq_single, pred, average="macro", zero_division=0)),
                            "per_class_recall": recall_score(yq_single, pred, average=None, zero_division=0).tolist()}
    if yq_multi is not None and any(k.startswith("knn_score@") for k in pq):
        from sklearn.metrics import roc_auc_score
        for k in cfg.knn_ks:
            sc = pq[f"knn_score@{k}"]
            aucs = []
            for j in range(yq_multi.shape[1]):
                yj = yq_multi[:, j]
                aucs.append(float(roc_auc_score(yj, sc[:, j])) if 0 < yj.sum() < len(yj) else float("nan"))
            knn[f"@{k}"] = {"macro_auroc": float(np.nanmean(aucs)) if np.isfinite(aucs).any() else float("nan"),
                            "per_label_auroc": aucs}
    summ["knn"] = knn
    # contrastive score at the calibrated tau
    if tau_star is None:
        tau_star = choose_tau(pq["LK"], graph, cfg)
        summ["tau_source"] = "this split"
    else:
        summ["tau_source"] = "given (validation split)"
    summ["tau_star"] = tau_star
    ceil = graph.ceilings()
    lk = {}
    for p in graph.protocols:
        lk[p] = {}
        for li, law in enumerate(cfg.lk_laws):
            lk[p][law] = {}
            for ki, K in enumerate(cfg.lk_Ks):
                t = tau_star[p][law][str(K)]
                ti = int(np.argmin(np.abs(np.asarray(cfg.taus) - t)))
                x = pq["LK"][:, ki, li, ti].astype(np.float64)
                fin = x[np.isfinite(x)]
                rng = float(fin.max() - fin.min()) if len(fin) else 1.0
                a = aggregate({"LK": x}, [p], graph.Mq.get(p, graph.Mq["macro"]), valid, dq, cfg.delta,
                              {"LK": max(rng, 1e-9)}, cfg.n_boot, cfg.seed)[p]["LK"]
                lam = ceil[f"Lambda.{p}.{law}"]
                a.update({"tau": t, "Lambda": lam, "margin_vs_Lambda": a["mean"] - lam, "log_K": math.log(K),
                          "range_used_for_bernstein": rng})
                a["certified_above_Lambda_bernstein"] = bool(a["mean"] - a.get("bernstein_hw", np.inf) > lam)
                a["certified_above_Lambda_bootstrap"] = bool(a.get("boot_lo", -np.inf) > lam)
                lk[p][law][str(K)] = a
    summ["LK"] = lk
    # hubness and popularity slopes
    dg = graph.dg
    pos = dg > 0
    hub = {}
    for k in cfg.exposure_ks:
        n_k = gal[f"exposure@{k}"]
        hub[f"@{k}"] = {"skewness": skewness(n_k), "gini": gini(n_k), "frac_never_retrieved": float((n_k == 0).mean()),
                        "max_over_mean": float(n_k.max() / max(n_k.mean(), 1e-12)),
                        "beta_exposure": ols_slope(np.log(dg[pos]), np.log(n_k[pos] + 0.5))}
    taus = np.asarray(cfg.taus)
    beta_imp = {}
    for ti, t in enumerate(taus):
        beta_imp[f"{t:g}"] = ols_slope(np.log(dg[pos]), np.log(np.maximum(gal["implied"][ti][pos], 1e-300)))
    ref = {p: ols_slope(np.log(dg[pos]), np.log(np.maximum(graph.q[p][pos], 1e-300))) for p in graph.protocols}
    t_main = tau_star["micro"][cfg.lk_laws[0]][str(cfg.lk_Ks[-1])]
    summ["popularity"] = {"hubness": hub, "beta_implied_by_tau": beta_imp, "beta_reference_by_protocol": ref,
                          "beta_implied_at_tau_star": beta_imp[f"{taus[int(np.argmin(np.abs(taus - t_main)))]:g}"],
                          "tau_star_used": t_main}
    return summ


def run_eval(out_dir: str | Path, score_fn, graph: RelevanceGraph, cfg: EvalConfig, info: dict,
             device="cpu", tau_star=None, lk_override=None, class_names=None, label_names=None,
             yq_single=None, yq_multi=None, yg_single=None, yg_multi=None) -> dict:
    """Compute + summarise + write. Skips (and returns the stored summary) if already complete."""
    out = Path(out_dir)
    done = out / "EVAL_DONE.json"
    if done.exists():
        return safeio.read_json(out / "summary.json")
    safeio.ensure_dir(out)
    t0 = time.time()
    if (out / "per_query.npz").exists() and (out / "gallery.npz").exists():
        z = np.load(out / "per_query.npz")
        pq = {k: z[k] for k in z.files}
        z = np.load(out / "gallery.npz")
        gal = {k.replace("__", "."): z[k] for k in z.files}
    else:
        pq, gal = compute(score_fn, graph, cfg, device, lk_override, yg_single, yg_multi)
        safeio.save_npz_new(out / "per_query.npz", **pq)
        safeio.save_npz_new(out / "gallery.npz", **{k.replace(".", "__"): v for k, v in gal.items()})
    summ = summarize(pq, gal, graph, cfg, tau_star, class_names, label_names, yq_single, yq_multi)
    summ["seconds"] = time.time() - t0
    if not (out / "summary.json").exists():
        safeio.write_json_new(out / "summary.json", summ)
    if not (out / "summary.long.csv").exists():
        flat = safeio._flatten(summ)
        rows = [{"key": k, "value": v} for k, v in flat.items() if not isinstance(v, (list, dict))]
        safeio.write_csv_new(out / "summary.long.csv", rows, ["key", "value"])
    if not (out / "info.json").exists():
        safeio.write_json_new(out / "info.json", {**info, "eval_config": cfg.to_dict(), "protocols": graph.protocols,
                                                  "laws": list(cfg.lk_laws)})
    safeio.write_json_new(done, {"time": time.time()})
    return summ


def headline(summ: dict, ks=(10,)) -> dict:
    """A compact dict of the numbers printed to the console and logged per epoch."""
    h = {}
    for p, d in summ["rank"].items():
        for k in ks:
            for m in (f"P@{k}", f"R@{k}", f"AP@{k}", f"NDCG@{k}"):
                if m in d:
                    h[f"{p}.{m}"] = d[m]["mean"]
        if "AP" in d:
            h[f"{p}.mAP"] = d["AP"]["mean"]
    for p, pg in summ.get("per_group", {}).items():
        for k in ks:
            if pg.get("rare_mean"):
                h[f"rare.{p}.R@{k}"] = pg["rare_mean"].get(f"R@{k}", float("nan"))
    for p, laws in summ.get("LK", {}).items():
        for law, byK in laws.items():
            for K, a in byK.items():
                h[f"LK.{p}.{law}.K{K}"] = a["mean"]
                h[f"margin.{p}.{law}.K{K}"] = a["margin_vs_Lambda"]
    for k, v in summ.get("knn", {}).items():
        for m in ("balanced_accuracy", "accuracy", "macro_auroc"):
            if m in v:
                h[f"knn{k}.{m}"] = v[m]
    h["beta_implied"] = summ.get("popularity", {}).get("beta_implied_at_tau_star", float("nan"))
    return h
