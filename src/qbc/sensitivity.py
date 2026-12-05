"""Popularity sensitivity beta of the CF paper (Eq. 7), computed from saved evaluations. No re-run needed.

    beta = [L_K(g; R0) - L_K(g; R1)] / [Lambda(R0) - Lambda(R1)]

R0 = uniform candidates and R1 = popularity candidates (proportional to degree), under one query
weighting (protocol) and one K. beta is the contrastive score lost per nat of ceiling removed:
  beta = 1 for a score that follows the ceiling, beta = 0 for flat scores; the CF paper's
  Proposition 2 puts the matched optimum above 1 under uniform training and below 1 under
  popularity (in-batch) training.
Both L_K values use the same scores: the temperature tau* calibrated on val under R0 for this
protocol and K. Only the candidates change between the two terms.

Which protocol to use:
  pair   q = d / sum d, so Lambda(pair, pop) = 0 and the denominator is the pair ceiling
         Lambda(pair, uniform), the P2 column of E0 (0.04 to 0.79 nats). This is the clean case.
  micro  on a partition q is uniform and popularity candidates raise the ceiling, so the
         denominator is negative. The ratio keeps its meaning (both terms flip sign), and the
         output records the direction. On multi-label graphs it can be close to 0, so beta is
         reported as undefined when |denominator| < min_denominator nats.
Intervals: the numerator is a paired per-query difference (same queries, same candidate draws),
with Hoeffding, empirical-Bernstein and bootstrap intervals. The denominator is fixed by the
labels, so dividing gives the interval for beta.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import safeio
from .stats import paired_difference


def load_eval(d: Path):
    z = np.load(Path(d) / "per_query.npz")
    return {k: z[k] for k in z.files}, safeio.read_json(Path(d) / "summary.json"), safeio.read_json(Path(d) / "info.json")


def lk_column(pq: dict, info: dict, law: str, K: int, tau: float) -> np.ndarray:
    """Per-query L_K at candidate law `law`, K candidates and the grid temperature closest to tau."""
    ec = info["eval_config"]
    ti = int(np.argmin(np.abs(np.asarray(ec["taus"], dtype=np.float64) - float(tau))))
    ki = list(ec["lk_Ks"]).index(int(K))
    li = list(ec["lk_laws"]).index(law)
    return pq["LK"][:, ki, li, ti].astype(np.float64)


def available(info: dict, r0: str = "uniform", r1: str = "pop") -> bool:
    laws = info.get("eval_config", {}).get("lk_laws", [])
    return r0 in laws and r1 in laws


def pick_K(info: dict, K: int | None) -> int:
    Ks = [int(k) for k in info["eval_config"]["lk_Ks"]]
    return max(Ks) if K is None else int(K)


def numerator(pq: dict, summ: dict, info: dict, protocol: str, K: int, r0: str = "uniform", r1: str = "pop"):
    """Per-query L_K(R0) - L_K(R1) with the scores of one temperature (tau* of protocol, R0, K)."""
    tau = float(summ["tau_star"][protocol][r0][str(K)])
    a0 = lk_column(pq, info, r0, K, tau)
    a1 = lk_column(pq, info, r1, K, tau)
    return a0, a1, tau


def denominator(summ: dict, protocol: str, K: int, r0: str = "uniform", r1: str = "pop") -> tuple[float, float]:
    lk = summ["LK"][protocol]
    return float(lk[r0][str(K)]["Lambda"]), float(lk[r1][str(K)]["Lambda"])


def _range(*xs) -> float:
    v = np.concatenate([x[np.isfinite(x)] for x in xs]) if xs else np.zeros(1)
    return max(float(np.ptp(v)) if len(v) else 1.0, 1e-9)


def _scale(d: dict, den: float) -> dict:
    """Divide a paired-difference result by the fixed denominator (swapping bounds if it is negative)."""
    out = {"mean": d["mean"] / den}
    for hw in ("hoeffding_hw", "bernstein_hw"):
        if hw in d and np.isfinite(d[hw]):
            out[hw] = d[hw] / abs(den)
    lo, hi = d.get("boot_lo", np.nan), d.get("boot_hi", np.nan)
    if np.isfinite(lo) and np.isfinite(hi):
        lo, hi = lo / den, hi / den
        out["boot_lo"], out["boot_hi"] = (min(lo, hi), max(lo, hi))
    return out


def beta_cf(eval_dir: Path, graph, protocol: str = "pair", K: int | None = None, r0: str = "uniform",
            r1: str = "pop", min_denominator: float = 0.01, delta: float = 0.05, n_boot: int = 500,
            seed: int = 0) -> dict:
    """beta of one evaluated scorer (eval_<split> folder) on the queries of `graph`."""
    pq, summ, info = load_eval(eval_dir)
    rec = {"protocol": protocol, "R0": r0, "R1": r1}
    if not available(info, r0, r1):
        return {**rec, "defined": False, "reason": f"laws {r0}/{r1} not evaluated"}
    K = pick_K(info, K)
    lam0, lam1 = denominator(summ, protocol, K, r0, r1)
    den = lam0 - lam1
    a0, a1, tau = numerator(pq, summ, info, protocol, K, r0, r1)
    M = graph.Mq.get(protocol, graph.Mq["macro"])
    num = paired_difference(a0, a1, protocol, M, graph.valid, graph.dq, _range(a0, a1), delta, n_boot, seed)
    rec.update({"K": K, "tau": tau, "Lambda_R0": lam0, "Lambda_R1": lam1, "denominator": den,
                "direction": f"{r0}->{r1}" if den > 0 else f"{r1}->{r0}",
                "LK_R0": float(summ["LK"][protocol][r0][str(K)]["mean"]),
                "LK_R1": float(summ["LK"][protocol][r1][str(K)]["mean"]),
                "numerator": num["mean"], "numerator_boot_lo": num.get("boot_lo"), "numerator_boot_hi": num.get("boot_hi"),
                "numerator_bernstein_hw": num.get("bernstein_hw")})
    if not np.isfinite(den) or abs(den) < min_denominator:
        rec.update({"defined": False, "reason": f"|Lambda(R0) - Lambda(R1)| = {abs(den):.4g} < {min_denominator} nats",
                    "beta": float("nan")})
        return rec
    b = _scale(num, den)
    rec.update({"defined": True, "beta": b["mean"], "beta_boot_lo": b.get("boot_lo"), "beta_boot_hi": b.get("boot_hi"),
                "beta_bernstein_hw": b.get("bernstein_hw"), "beta_hoeffding_hw": b.get("hoeffding_hw")})
    return rec


def beta_cf_difference(dir_a: Path, dir_b: Path, graph, protocol: str = "pair", K: int | None = None,
                       r0: str = "uniform", r1: str = "pop", min_denominator: float = 0.01, delta: float = 0.05,
                       n_boot: int = 500, seed: int = 0) -> dict:
    """beta(a) - beta(b) for two scorers evaluated on the same queries: a paired interval.

    Each scorer keeps its own tau*. The denominator is the same for both (it depends on labels only).
    """
    pa, sa, ia = load_eval(dir_a)
    pb, sb, ib = load_eval(dir_b)
    rec = {"protocol": protocol}
    if not (available(ia, r0, r1) and available(ib, r0, r1)):
        return {**rec, "defined": False, "reason": "laws not evaluated"}
    K = pick_K(ia, K)
    lam0, lam1 = denominator(sa, protocol, K, r0, r1)
    den = lam0 - lam1
    a0, a1, _ = numerator(pa, sa, ia, protocol, K, r0, r1)
    b0, b1, _ = numerator(pb, sb, ib, protocol, K, r0, r1)
    na, nb = a0 - a1, b0 - b1
    same = all(ia["eval_config"].get(k) == ib["eval_config"].get(k)
               for k in ("lk_Ks", "lk_laws", "taus", "draws", "chunk", "seed"))
    rec.update({"K": K, "denominator": den, "paired_candidates": bool(same)})
    if not np.isfinite(den) or abs(den) < min_denominator:
        return {**rec, "defined": False, "reason": f"|denominator| = {abs(den):.4g} < {min_denominator} nats"}
    M = graph.Mq.get(protocol, graph.Mq["macro"])
    d = paired_difference(na, nb, protocol, M, graph.valid, graph.dq, _range(na, nb), delta, n_boot, seed)
    s = _scale(d, den)
    lo, hi = s.get("boot_lo", np.nan), s.get("boot_hi", np.nan)
    rec.update({"defined": True, "diff": s["mean"], "boot_lo": lo, "boot_hi": hi,
                "bernstein_hw": s.get("bernstein_hw"),
                "resolved_bootstrap": bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0)),
                "resolved_bernstein": bool(d.get("resolved_bernstein", False))})
    return rec
