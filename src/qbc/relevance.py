"""Relevance graphs, query-blind marginals q and ceilings Lambda = KL(q || R).

Labels
  single-label: integer class ids, shape (N,)
  multi-label : 0/1 matrix, shape (N, L); a row of zeros is a "normal" image

Rules (string): "class" | "exact" | "share" | "jaccard<tau>" (e.g. "jaccard0.5").
Two normal images (no findings) are relevant to each other under every multi-label rule.

Bipartite setting: queries Yq vs gallery Yg. When the query set *is* the gallery
(leave-one-out), pass self_index[i] = gallery index of query i (or -1) and the pair (i, self) is
never relevant.

Protocol (query weights mu over queries with d(u) > 0):
  micro : uniform over queries                         (Theorem 1)
  pair  : mu(u) proportional to d(u) (pair-pooled)     (metrics like P@k)
  macro : equal mass per query group                   (Theorem 2)
Candidate laws R over the gallery: uniform | balanced (equal mass per gallery group) | pop (~ d_g).
q(v) = sum_u mu(u) A_uv / d(u). Lambda(mu, R) = KL(q || R).
"""
from __future__ import annotations

import math
import re

import numpy as np
import torch

RULE_RE = re.compile(r"^(class|exact|share|jaccard(?P<tau>[0-9.]+))$")


def parse_rule(rule: str):
    m = RULE_RE.match(rule)
    if not m:
        raise ValueError(f"unknown relevance rule {rule!r}; use class|exact|share|jaccard<tau>")
    if rule.startswith("jaccard"):
        return "jaccard", float(m.group("tau"))
    return rule, None


def as_tensor_labels(Y, task: str, device="cpu") -> torch.Tensor:
    t = torch.as_tensor(np.asarray(Y))
    if task == "single":
        return t.long().to(device)
    return t.to(torch.float32).to(device)


def to_multihot(y_single: np.ndarray, n_classes: int) -> np.ndarray:
    Y = np.zeros((len(y_single), n_classes), dtype=np.int8)
    Y[np.arange(len(y_single)), y_single] = 1
    return Y


def rel_block(yq: torch.Tensor, yg: torch.Tensor, rule: str) -> torch.Tensor:
    """Boolean relevance matrix (len(yq), len(yg))."""
    kind, tau = parse_rule(rule)
    if yq.dim() == 1:  # single-label: every rule reduces to same class
        return yq[:, None] == yg[None, :]
    if kind == "class":
        raise ValueError("rule 'class' needs single-label labels")
    inter = yq @ yg.T
    na = yq.sum(1, keepdim=True)
    nb = yg.sum(1)[None, :]
    both_normal = (na == 0) & (nb == 0)
    if kind == "exact":
        return (inter == na) & (inter == nb)
    if kind == "share":
        return (inter > 0) | both_normal
    union = na + nb - inter
    return ((inter >= tau * torch.clamp(union, min=1)) & (union > 0)) | both_normal


def _mask_self(A: torch.Tensor, self_index, s: int):
    if self_index is None:
        return A
    si = torch.as_tensor(np.asarray(self_index[s:s + A.shape[0]]), device=A.device)
    rows = torch.nonzero(si >= 0).flatten()
    if len(rows):
        A[rows, si[rows]] = False
    return A


def degrees(yq, yg, rule, self_index=None, chunk=2048):
    """d_q[u] = #relevant gallery items of query u; d_g[v] = #queries relevant to gallery item v."""
    dq = torch.zeros(len(yq), dtype=torch.float64, device=yq.device)
    dg = torch.zeros(len(yg), dtype=torch.float64, device=yq.device)
    for s in range(0, len(yq), chunk):
        A = _mask_self(rel_block(yq[s:s + chunk], yg, rule), self_index, s)
        dq[s:s + chunk] = A.sum(1).double()
        dg += A.sum(0).double()
    return dq, dg


def query_marginal(yq, yg, rule, mu: torch.Tensor, dq: torch.Tensor, self_index=None, chunk=2048):
    """q(v) = sum_u mu(u) A_uv / d(u), normalised to sum 1 (mu should be 0 where d(u) == 0)."""
    w = torch.where(dq > 0, mu / torch.clamp(dq, min=1), torch.zeros_like(mu)).double()
    q = torch.zeros(len(yg), dtype=torch.float64, device=yq.device)
    for s in range(0, len(yq), chunk):
        A = _mask_self(rel_block(yq[s:s + chunk], yg, rule), self_index, s)
        q += w[s:s + chunk] @ A.double()
    return q / q.sum()


def group_membership(Y: np.ndarray, task: str, mode: str = "auto") -> tuple[np.ndarray, list[str]]:
    """Binary membership matrix (N, G) used for macro query weights and balanced candidates.

    single-label: one group per class.
    multi-label : mode "na" = {normal, abnormal}; mode "label" = one group per label + normal.
    """
    Y = np.asarray(Y)
    if task == "single":
        C = int(Y.max()) + 1
        return to_multihot(Y, C).astype(np.float64), [f"class{c}" for c in range(C)]
    normal = (Y.sum(1) == 0).astype(np.float64)
    if mode in ("auto", "na"):
        return np.stack([normal, 1 - normal], 1), ["normal", "abnormal"]
    if mode == "label":
        return np.concatenate([Y.astype(np.float64), normal[:, None]], 1), [f"label{i}" for i in range(Y.shape[1])] + ["normal"]
    raise ValueError(mode)


def balanced_weights(M: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """mu(u) = sum_g M_ug / (G' n_g) over the G' non-empty groups (restricted to valid rows)."""
    M = np.asarray(M, dtype=np.float64).copy()
    if valid is not None:
        M[~valid] = 0
    n_g = M.sum(0)
    keep = n_g > 0
    w = (M[:, keep] / n_g[keep]).sum(1) / keep.sum()
    return w / w.sum()


def protocol_weights(kind: str, dq: np.ndarray, M: np.ndarray | None = None) -> np.ndarray:
    dq = np.asarray(dq, dtype=np.float64)
    valid = dq > 0
    if kind == "micro":
        w = valid.astype(np.float64)
    elif kind == "pair":
        w = dq * valid
    elif kind.startswith("macro"):
        if M is None:
            raise ValueError("macro weights need a group membership matrix")
        return balanced_weights(M, valid)
    else:
        raise ValueError(kind)
    return w / w.sum()


def candidate_law(kind: str, dg: np.ndarray, Mg: np.ndarray | None = None) -> np.ndarray:
    G = len(dg)
    if kind == "uniform":
        return np.full(G, 1.0 / G)
    if kind == "pop":
        w = np.asarray(dg, dtype=np.float64) + 1e-12
        return w / w.sum()
    if kind == "balanced":
        return balanced_weights(Mg)
    raise ValueError(kind)


def kl(q: np.ndarray, r: np.ndarray) -> float:
    q = np.asarray(q, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    m = q > 0
    if np.any(r[m] <= 0):
        return math.inf
    return float(np.sum(q[m] * np.log(q[m] / r[m])))


def entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


class RelevanceGraph:
    """Everything label-only about a (queries, gallery, rule) triple, computed once.

    Protocols: micro, pair, macro (+ macro_label for multi-label: one group per finding + normal).
    "macro" groups are classes (single-label) or {normal, abnormal} (multi-label), as in E0.
    The "balanced" candidate law gives equal mass to the "macro" groups of the gallery.
    """

    LAWS = ("uniform", "balanced", "pop")

    def __init__(self, Yq, Yg, task: str, rule: str, self_index=None, device="cpu", chunk=2048,
                 groups_q=None, groups_g=None, group_names=None):
        """groups_q / groups_g: optional integer group ids replacing the default "macro" groups."""
        self.task, self.rule = task, rule
        self.self_index = None if self_index is None else np.asarray(self_index)
        Yq, Yg = np.asarray(Yq), np.asarray(Yg)
        if task == "single":
            C = int(max(Yq.max(), Yg.max())) + 1
            self.n_classes = C
            self.Mq = {"macro": to_multihot(Yq, C).astype(np.float64)}
            self.Mg = {"macro": to_multihot(Yg, C).astype(np.float64)}
            self.group_names = {"macro": [f"class{c}" for c in range(C)]}
            if rule != "class":
                Yq_e, Yg_e, task_eff = to_multihot(Yq, C), to_multihot(Yg, C), "multi"
            else:
                Yq_e, Yg_e, task_eff = Yq, Yg, "single"
        else:
            self.n_classes = None
            self.Mq, self.Mg, self.group_names = {}, {}, {}
            for kind, mode in (("macro", "na"), ("macro_label", "label")):
                self.Mq[kind], self.group_names[kind] = group_membership(Yq, "multi", mode)
                self.Mg[kind], _ = group_membership(Yg, "multi", mode)
            Yq_e, Yg_e, task_eff = Yq, Yg, "multi"
        if groups_q is not None:
            G = int(max(np.max(groups_q), np.max(groups_g))) + 1
            self.Mq["macro"] = to_multihot(np.asarray(groups_q), G).astype(np.float64)
            self.Mg["macro"] = to_multihot(np.asarray(groups_g), G).astype(np.float64)
            self.group_names["macro"] = list(group_names) if group_names is not None else [f"group{g}" for g in range(G)]
        self.task_eff = task_eff
        self.Yq_np, self.Yg_np = Yq, Yg
        self.yq = as_tensor_labels(Yq_e, task_eff, device)
        self.yg = as_tensor_labels(Yg_e, task_eff, device)
        dq, dg = degrees(self.yq, self.yg, rule, self.self_index, chunk)
        self.dq, self.dg = dq.cpu().numpy(), dg.cpu().numpy()
        self.valid = self.dq > 0
        self.protocols = ["micro", "pair"] + list(self.Mq)
        self.mu = {}
        for p in self.protocols:
            self.mu[p] = protocol_weights(p, self.dq, self.Mq.get(p))
        self.q = {}
        for p in self.protocols:
            mu_t = torch.as_tensor(self.mu[p], device=self.yq.device)
            self.q[p] = query_marginal(self.yq, self.yg, rule, mu_t, dq, self.self_index, chunk).cpu().numpy()
        self.R = {law: candidate_law(law, self.dg, self.Mg["macro"]) for law in self.LAWS}
        self.device = device
        self.chunk = chunk

    def membership(self, protocol: str):
        return self.Mq.get(protocol)

    def ceilings(self) -> dict:
        out = {}
        for p in self.protocols:
            for law in self.LAWS:
                out[f"Lambda.{p}.{law}"] = kl(self.q[p], self.R[law])
        return out

    def fixed_list_closed_form(self, ks=(1, 5, 10, 20, 50, 100)) -> dict:
        """Best query-blind list in closed form, micro queries (ties do not change these values)."""
        out = {}
        nq = self.valid.sum()
        qs = np.sort(self.q["micro"])[::-1]
        ds = np.sort(self.dg)[::-1] / nq
        G = len(self.dg)
        for k in ks:
            k2 = min(k, G)
            out[f"R@{k}.micro.fixed_best"] = float(qs[:k2].sum())
            out[f"R@{k}.micro.random"] = k2 / G
            out[f"P@{k}.micro.fixed_best"] = float(ds[:k2].mean())
            out[f"P@{k}.micro.random"] = float(self.dg.mean() / nq)
        return out

    def summary(self) -> dict:
        d = self.dq[self.valid]
        return {"n_queries": int(len(self.dq)), "n_valid_queries": int(self.valid.sum()),
                "n_gallery": int(len(self.dg)), "gallery_with_zero_degree": int((self.dg == 0).sum()),
                "mean_dq": float(d.mean()) if len(d) else float("nan"),
                "cv_dq": float(d.std() / d.mean()) if len(d) else float("nan"),
                "mean_dg": float(self.dg.mean()), "cv_dg": float(self.dg.std() / max(self.dg.mean(), 1e-12)),
                **{f"n_groups.{k}": int(v.shape[1]) for k, v in self.Mq.items()},
                **self.ceilings(), **self.fixed_list_closed_form()}

    def block(self, s: int, e: int) -> torch.Tensor:
        """Relevance rows for queries s:e against the full gallery, self pairs removed."""
        return _mask_self(rel_block(self.yq[s:e], self.yg, self.rule), self.self_index, s)


def theorem2_closed_forms(class_counts) -> dict:
    """Theorem 2 for a partition with class counts N_c (leave-one-out, all classes N_c >= 2)."""
    n = np.asarray(class_counts, dtype=np.float64)
    N, C = n.sum(), len(n)
    pi = n / N
    rho = n * (n - 1)
    rho = rho / rho.sum()
    u = np.full(C, 1.0 / C)
    return {"macro_uniform": kl(u, pi), "micro_balanced": float(math.log(C) - entropy(pi)),
            "pair_uniform": kl(rho, pi),
            "P@k_gap_fixed_minus_random": float((n.max() - 1) / N - (pi * (n - 1)).sum() / N)}
