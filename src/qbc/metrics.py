"""Per-query ranking metrics from a full ranking, and the contrastive score L_K.

All functions work on torch tensors (CPU or GPU) and return per-query values; aggregation
(micro / macro / pair-pooled) and intervals live in stats.py.

Definitions (binary relevance, n_rel = number of relevant gallery items of the query):
  P@k     = hits@k / k
  R@k     = hits@k / n_rel
  Hit@k   = 1[hits@k > 0]
  AP@k    = sum_{i<=k} P@i * rel_i / min(k, n_rel)
  NDCG@k  = sum_{i<=k} rel_i / log2(i+1)  /  sum_{i<=min(k, n_rel)} 1 / log2(i+1)
  AP      = full-ranking average precision (mAP when averaged)
  RP      = R-precision = P@n_rel
  RR      = 1 / rank of the first relevant item (MRR when averaged)
Queries with n_rel == 0 get NaN and are excluded from every average.

Contrastive score (CF paper; InfoNCE estimate). For query u, draw a positive v+ uniformly from
Rel(u) and K-1 candidates i.i.d. from a law R over the gallery (relevant or not, as in the
theory), then
  L_K(u) = log K + s(u, v+)/tau - logsumexp_j s(u, v_j)/tau        (j over the K candidates)
Monte Carlo over `draws` repetitions; nested K values reuse prefixes of the same draw, and the
random numbers depend only on (seed, chunk), so two scorers evaluated with the same seed see
identical positives and candidates (paired comparisons).
"""
from __future__ import annotations

import math

import torch

RANK_KS = (1, 5, 10, 20, 50, 100)


def metric_names(ks=RANK_KS) -> list[str]:
    names = []
    for k in ks:
        names += [f"P@{k}", f"R@{k}", f"Hit@{k}", f"AP@{k}", f"NDCG@{k}"]
    return names + ["AP", "RP", "RR"]


def ranking_metrics_from_sorted(rel_sorted: torch.Tensor, n_rel: torch.Tensor, ks=RANK_KS) -> dict:
    """rel_sorted: (B, G) bool relevance in rank order (full ranking). n_rel: (B,)."""
    B, G = rel_sorted.shape
    rel = rel_sorted.to(torch.float64)
    n = n_rel.to(torch.float64)
    cum = rel.cumsum(1)
    ranks = torch.arange(1, G + 1, device=rel.device, dtype=torch.float64)
    prec = cum / ranks
    disc = 1.0 / torch.log2(ranks + 1)
    ap_terms = (prec * rel).cumsum(1)
    dcg = (rel * disc).cumsum(1)
    idcg_full = disc.cumsum(0)
    invalid = n <= 0
    nanv = torch.full_like(n, float("nan"))
    out = {}
    for k in ks:
        kk = min(k, G)
        hits = cum[:, kk - 1]
        denom_ap = torch.clamp(torch.minimum(n, torch.full_like(n, kk)), min=1)
        idcg = idcg_full[(torch.clamp(torch.minimum(n, torch.full_like(n, kk)), min=1) - 1).long()]
        vals = {f"P@{k}": hits / kk, f"R@{k}": hits / torch.clamp(n, min=1), f"Hit@{k}": (hits > 0).double(),
                f"AP@{k}": ap_terms[:, kk - 1] / denom_ap, f"NDCG@{k}": dcg[:, kk - 1] / idcg}
        for name, v in vals.items():
            out[name] = torch.where(invalid, nanv, v)
    out["AP"] = torch.where(invalid, nanv, ap_terms[:, -1] / torch.clamp(n, min=1))
    idx = (torch.clamp(n, min=1) - 1).long()
    out["RP"] = torch.where(invalid, nanv, cum.gather(1, idx[:, None]).squeeze(1) / torch.clamp(n, min=1))
    first = torch.where(rel.any(1), rel.argmax(1).double() + 1, torch.full_like(n, float("inf")))
    out["RR"] = torch.where(invalid, nanv, 1.0 / first)
    return out


def contrastive_scores(S: torch.Tensor, rel: torch.Tensor, laws: dict, Ks, taus, draws: int,
                       gen: torch.Generator, lk_override: dict | None = None,
                       self_cols: torch.Tensor | None = None) -> dict:
    """Per-query L_K for every law, K and tau.

    S: (B, G) scores. rel: (B, G) bool. laws: name -> (G,) probability tensor.
    lk_override: optional law -> (G,) query-blind score vector replacing S for that law.
    self_cols: (B,) gallery index of each query itself or -1 (its score is set to -inf).
    Returns law -> tensor (B, len(Ks), len(taus)); NaN where the query has no relevant item.
    """
    B, G = S.shape
    dev = S.device
    Kmax = max(Ks)
    taus_t = torch.as_tensor(taus, dtype=torch.float32, device=dev)
    valid = rel.any(1)
    relf = rel.float().clone()
    relf[~valid] = 1.0  # dummy row; masked to NaN at the end
    # sampling always on the CPU generator so CPU and GPU runs draw identical candidates
    pos = torch.multinomial(relf.cpu(), draws, replacement=True, generator=gen).to(dev)  # (B, draws)
    out = {}
    for law, p in laws.items():
        p = torch.as_tensor(p, dtype=torch.float64).cpu()
        neg = torch.multinomial(p, B * draws * (Kmax - 1), replacement=True, generator=gen)
        neg = neg.view(B, draws, Kmax - 1).to(dev)
        if lk_override is not None and law in lk_override:
            sv = lk_override[law].to(dev, torch.float32)
            s_pos, s_neg = sv[pos], sv[neg]
        else:
            Sm = S.float()
            if self_cols is not None:
                Sm = Sm.clone()
                r = torch.nonzero(self_cols >= 0).flatten()
                Sm[r, self_cols[r]] = float("-inf")
            s_pos = Sm.gather(1, pos)
            s_neg = Sm.gather(1, neg.view(B, -1)).view(B, draws, Kmax - 1)
        res = torch.empty(B, len(Ks), len(taus), device=dev)
        for ki, K in enumerate(Ks):
            logits = torch.cat([s_pos[:, :, None], s_neg[:, :, :K - 1]], 2)  # (B, draws, K)
            z = logits[..., None] / taus_t  # (B, draws, K, T)
            lse = torch.logsumexp(z, dim=2)  # (B, draws, T)
            lk = math.log(K) + z[:, :, 0, :] - lse
            res[:, ki, :] = lk.mean(1)
        res[~valid] = float("nan")
        out[law] = res
    return out


def implied_marginal(S: torch.Tensor, valid: torch.Tensor, taus, self_cols=None) -> torch.Tensor:
    """Sum over valid queries of softmax(S/tau) over the gallery: (T, G). Divide by #valid later."""
    Sm = S.float()
    if self_cols is not None:
        Sm = Sm.clone()
        r = torch.nonzero(self_cols >= 0).flatten()
        Sm[r, self_cols[r]] = float("-inf")
    Sm = Sm[valid]
    out = []
    for t in taus:
        out.append(torch.softmax(Sm / t, dim=1).sum(0).double())
    return torch.stack(out) if out else torch.zeros(0, S.shape[1], dtype=torch.float64, device=S.device)
