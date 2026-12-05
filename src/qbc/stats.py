"""Weighted aggregation of per-query values and finite-sample intervals.

  hoeffding     : two-sided, values in [a, a + b]; weighted mean with weights w (sum 1):
                  half-width = b * sqrt(ln(2/delta) * sum w^2 / 2)
  bernstein     : empirical Bernstein (Maurer & Pontil 2009), uniform weights, range b:
                  half-width = sqrt(2 V ln(4/delta) / n) + 7 b ln(4/delta) / (3 (n - 1))
                  (for weighted means n is replaced by the effective size 1 / sum w^2)
  bootstrap     : percentile interval over resampled queries; the aggregation (including macro
                  group weights) is recomputed on every resample.
"""
from __future__ import annotations

import math

import numpy as np


def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    m = np.isfinite(x) & (w > 0)
    if not m.any():
        return float("nan")
    return float((x[m] * w[m]).sum() / w[m].sum())


def hoeffding_halfwidth(w: np.ndarray, value_range: float, delta: float = 0.05) -> float:
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    return float(value_range * math.sqrt(math.log(2 / delta) * (w ** 2).sum() / 2))


def bernstein_halfwidth(x: np.ndarray, w: np.ndarray, value_range: float, delta: float = 0.05) -> float:
    x = np.asarray(x, dtype=np.float64)
    m = np.isfinite(x) & (w > 0)
    x, w = x[m], w[m] / w[m].sum()
    n_eff = 1.0 / (w ** 2).sum()
    if n_eff < 2:
        return float("inf")
    mean = (w * x).sum()
    var = (w * (x - mean) ** 2).sum() * n_eff / (n_eff - 1)
    L = math.log(4 / delta)
    return float(math.sqrt(2 * var * L / n_eff) + 7 * value_range * L / (3 * (n_eff - 1)))


def weights_from_counts(counts: np.ndarray, kind: str, M: np.ndarray | None, valid: np.ndarray,
                        dq: np.ndarray | None = None) -> np.ndarray:
    """Protocol weights for (possibly resampled) query multiplicities counts (n,) or (B, n)."""
    c = np.asarray(counts, dtype=np.float64) * valid
    if kind == "micro":
        w = c
    elif kind == "pair":
        w = c * dq
    elif kind.startswith("macro"):
        Mv = M * valid[:, None]
        n_g = c @ Mv  # (..., G)
        keep = n_g > 0
        inv = np.where(keep, 1.0 / np.where(keep, n_g, 1), 0.0)
        w = c * (inv @ Mv.T if c.ndim == 1 else inv @ Mv.T)
        w = w / np.maximum(keep.sum(-1, keepdims=True) if c.ndim > 1 else keep.sum(), 1)
    else:
        raise ValueError(kind)
    s = w.sum(-1, keepdims=True) if w.ndim > 1 else w.sum()
    return w / s


def aggregate(values: dict, kinds, M, valid, dq, delta=0.05, ranges: dict | None = None,
              n_boot=1000, seed=0, boot_chunk=100) -> dict:
    """values: name -> (n,) per-query array. Returns {kind: {name: {mean, hoeff, bern, lo, hi}}}."""
    names = list(values)
    X = np.stack([np.asarray(values[k], dtype=np.float64) for k in names], 1)  # (n, m)
    finite = np.isfinite(X)
    Xz = np.where(finite, X, 0.0)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    out = {}
    ones = np.ones(n)
    for kind in kinds:
        w = weights_from_counts(ones, kind, M, valid, dq)
        res = {}
        for j, name in enumerate(names):
            wj = w * finite[:, j]
            r = (ranges or {}).get(name, 1.0)
            if wj.sum() <= 0:
                res[name] = {"mean": float("nan")}
                continue
            res[name] = {"mean": weighted_mean(X[:, j], w), "hoeffding_hw": hoeffding_halfwidth(wj[wj > 0], r, delta),
                         "bernstein_hw": bernstein_halfwidth(X[:, j], w, r, delta)}
        if n_boot:
            boots = []
            for b0 in range(0, n_boot, boot_chunk):
                bsz = min(boot_chunk, n_boot - b0)
                idx = rng.integers(0, n, size=(bsz, n))
                counts = np.zeros((bsz, n))
                np.add.at(counts, (np.repeat(np.arange(bsz), n), idx.ravel()), 1.0)
                wb = weights_from_counts(counts, kind, M, valid, dq)  # (bsz, n)
                num = wb @ Xz
                den = wb @ finite.astype(np.float64)
                boots.append(num / np.where(den > 0, den, np.nan))
            boots = np.concatenate(boots, 0)
            lo = np.nanpercentile(boots, 100 * delta / 2, axis=0)
            hi = np.nanpercentile(boots, 100 * (1 - delta / 2), axis=0)
            for j, name in enumerate(names):
                if name in res and "hoeffding_hw" in res[name]:
                    res[name]["boot_lo"] = float(lo[j])
                    res[name]["boot_hi"] = float(hi[j])
        out[kind] = res
    return out


def paired_difference(a: np.ndarray, b: np.ndarray, kind, M, valid, dq, value_range=1.0, delta=0.05,
                      n_boot=1000, seed=0) -> dict:
    """Interval for weighted mean of (a - b) over the same queries (paired)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    agg = aggregate({"diff": d}, [kind], M, valid, dq, delta, {"diff": 2 * value_range}, n_boot, seed)
    r = agg[kind]["diff"]
    r["resolved_hoeffding"] = bool(abs(r["mean"]) > r.get("hoeffding_hw", np.inf))
    r["resolved_bernstein"] = bool(abs(r["mean"]) > r.get("bernstein_hw", np.inf))
    r["resolved_bootstrap"] = bool(r.get("boot_lo", -np.inf) > 0 or r.get("boot_hi", np.inf) < 0)
    return r


def ols_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    if w is not None:
        m &= w > 0
    x, y = x[m], y[m]
    if len(x) < 3 or np.ptp(x) == 0:
        return float("nan")
    ww = np.ones_like(x) if w is None else np.asarray(w, dtype=np.float64)[m]
    xm, ym = (ww * x).sum() / ww.sum(), (ww * y).sum() / ww.sum()
    return float((ww * (x - xm) * (y - ym)).sum() / (ww * (x - xm) ** 2).sum())


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def skewness(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    return float(((x - x.mean()) ** 3).mean() / s ** 3) if s > 0 else 0.0


def kendall_tau(a, b) -> float:
    from scipy.stats import kendalltau
    t = kendalltau(a, b).statistic
    return float(t)
