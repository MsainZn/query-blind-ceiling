"""E6: checks of the main comparisons from saved per-query test results (CPU only; nothing is trained or re-scored).

Rankers per dataset (primary rule, test queries searched against the training images), as in Table 1 of the paper:
  random        E1 scorer "random"                     (a random fixed list)
  lazy_common   E1 scorer "degreepop_train.pair"        (common-first lazy list, training labels)
  lazy_rare     E1 scorer "degreepop_train.macro"       (rare-first lazy list, training labels)
  encoder.<e>   E2 frozen encoder e
  head          E3 projection head, uniform negatives, micro anchors, one entry per seed
  finetune      E3 end-to-end ResNet-50, same settings, one entry per seed
For E3 the epoch selected on validation (final.json -> best_eval_dir) is used.

permutation  Each test query receives the saved top-100 list that a ranker returned for another query (n_perm random
             derangements) and the list is scored against the images relevant to the query. A ranker that ignores the
             query keeps its score (the lazy lists are the check), whereas the part that comes from matching the query
             disappears, so survives = (perm - random) / (true - random) is the share of the gain over a random ranking
             that a model keeps without its query, next to lazy_share = (lazy - random) / (true - random), the Free
             ratio of the paper. Metrics at k <= 100 only, since only the top 100 of each ranking is saved.
             -> results/e6/permutation_<stamp>/permutation.csv, permutation_models.csv (seeds averaged), info.json
bootstrap    The test queries are resampled by patient (manifest group_id: patient, lesion on ISIC 2019, image where a
             dataset has no patient identifier), every protocol weight is recomputed on each resample, and the same
             resamples are used for every ranker, so differences and ratios are paired; a query-level bootstrap is
             reported alongside. -> results/e6/bootstrap_<stamp>/cells.csv (every score with its interval),
             differences.csv (each lazy list against each encoder, the best encoder, the head and the fine-tuned
             network), free_share.csv (the Free ratio with its interval), info.json
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch

from .. import safeio
from ..config import datasets_config
from ..stats import weights_from_counts
from .common import get_prepared, graph_for

LOG = logging.getLogger("qbc.e6")

# ----------------------------------------------------------------------------- finished runs
E1_SCORERS = {"random": "random", "lazy_common": "degreepop_train.pair", "lazy_rare": "degreepop_train.macro"}


def _mtime(p: Path) -> float:
    return p.stat().st_mtime


def find_rankers(ds: str, rule: str) -> list[dict]:
    """[{name, kind, seed, dir}] with dir = the eval_test folder that holds per_query.npz."""
    runs = safeio.work_root() / "runs"
    out: list[dict] = []
    # E1: random and the two lazy lists
    e1 = [p for p in (runs / "e1").glob(f"{ds}__{rule}__*") if (p / "DONE.json").exists()] if (runs / "e1").exists() else []
    if not e1:
        LOG.warning("%s/%s: no finished E1 run, so no random ranking or lazy list", ds, rule)
    else:
        e1d = max(e1, key=lambda p: _mtime(p / "DONE.json"))
        for name, sname in E1_SCORERS.items():
            d = e1d / "scorers" / sname / "eval_test"
            if (d / "per_query.npz").exists():
                out.append({"name": name, "kind": "random" if name == "random" else "lazy", "seed": 0, "dir": d})
            else:
                LOG.warning("%s/%s: E1 scorer %s has no test evaluation (%s)", ds, rule, sname, d)
    # E2: frozen encoders (latest finished unit per encoder)
    encs: dict[str, Path] = {}
    for u in sorted((runs / "e2_eval").glob(f"{ds}__*")) if (runs / "e2_eval").exists() else []:
        if not (u / "DONE.json").exists() or not (u / "config.json").exists():
            continue
        c = safeio.read_json(u / "config.json")
        if c.get("dataset") != ds or c.get("rule") != rule:
            continue
        prev = encs.get(c["encoder"])
        if prev is None or _mtime(u / "DONE.json") > _mtime(prev / "DONE.json"):
            encs[c["encoder"]] = u
    for enc, u in sorted(encs.items()):
        d = u / "eval_test"
        if (d / "per_query.npz").exists():
            out.append({"name": f"encoder.{enc}", "kind": "encoder", "seed": 0, "dir": d})
    # E3: trained heads and fine-tuned networks (uniform negatives, micro anchors), latest run per (mode, seed)
    e3: dict[tuple, tuple] = {}
    for u in sorted((runs / "e3").glob(f"{ds}__*")) if (runs / "e3").exists() else []:
        if not (u / "final.json").exists() or not (u / "config.json").exists():
            continue
        c = safeio.read_json(u / "config.json")
        if c.get("dataset") != ds or c.get("sampler") != "uniform" or (c.get("anchor_law") or "micro") != "micro":
            continue
        if c.get("rule") != rule:
            LOG.warning("%s: E3 run %s was trained under rule %s, not %s; skipped", ds, u.name, c.get("rule"), rule)
            continue
        f = safeio.read_json(u / "final.json")
        best = Path(f["best_eval_dir"])
        if not best.exists():  # the work folder was moved since training
            best = u / "epochs" / best.name
        d = best / "eval_test"
        if not (d / "per_query.npz").exists():
            LOG.warning("%s: E3 run %s has no test evaluation at its selected epoch (%s)", ds, u.name, d)
            continue
        key = (c["mode"], int(c["seed"]))
        if key in e3:
            LOG.warning("%s: two finished E3 runs for %s seed %d; using the newer one", ds, c["mode"], key[1])
            if _mtime(u / "final.json") < e3[key][0]:
                continue
        e3[key] = (_mtime(u / "final.json"), d)
    for (mode, seed), (_, d) in sorted(e3.items()):
        out.append({"name": mode, "kind": mode, "seed": seed, "dir": d})
    return out


def load_arrays(d: Path, keys) -> dict:
    z = np.load(d / "per_query.npz")
    missing = [k for k in keys if k not in z.files]
    if missing:
        raise KeyError(f"{d / 'per_query.npz'} lacks {missing}")
    return {k: z[k] for k in keys}


def check_aligned(arr: dict, graph, d: Path):
    """Every ranker must have been evaluated on the same test queries in the same order."""
    if len(arr["dq"]) != len(graph.dq) or not np.array_equal(np.asarray(arr["dq"]), np.asarray(graph.dq)):
        raise RuntimeError(f"{d}: its test queries differ from the current test split (dq mismatch); "
                           "was the dataset prepared again after this run?")


# ----------------------------------------------------------------------------- query permutation
KS = (1, 5, 10, 20, 50, 100)
FAMILIES = ("P", "R", "Hit", "AP", "NDCG")
PERM_METRICS = [f"{f}@{k}" for k in KS for f in FAMILIES]


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """perm[u] = the query whose list u receives; a random cycle through all queries, so perm[u] != u."""
    order = rng.permutation(n)
    perm = np.empty(n, dtype=np.int64)
    perm[order] = np.roll(order, -1)
    return perm


def protocol_weights(graph) -> dict:
    ones = np.ones(len(graph.dq))
    return {p: weights_from_counts(ones, p, graph.Mq.get(p, graph.Mq["macro"]), graph.valid, graph.dq)
            for p in graph.protocols}


def metrics_from_top(A: torch.Tensor, top: torch.Tensor, n_rel: torch.Tensor) -> torch.Tensor:
    """(B, |PERM_METRICS|) metrics of the lists `top` (B, L <= 100) against relevance rows A (B, G).

    Same definitions as qbc.metrics.ranking_metrics_from_sorted (checked against the saved scores), restricted
    to k <= L, since that function also computes full-ranking AP and R-precision, which need every rank."""
    rel = A.gather(1, top.long()).to(torch.float64)
    n = n_rel.to(torch.float64)
    L = rel.shape[1]
    cum = rel.cumsum(1)
    ranks = torch.arange(1, L + 1, dtype=torch.float64)
    disc = 1.0 / torch.log2(ranks + 1)
    ap_terms = (cum / ranks * rel).cumsum(1)
    dcg = (rel * disc).cumsum(1)
    idcg_full = disc.cumsum(0)
    out = {}
    for k in KS:
        kk = min(k, L)
        hits = cum[:, kk - 1]
        m = torch.clamp(torch.minimum(n, torch.full_like(n, kk)), min=1)
        out[f"P@{k}"] = hits / kk
        out[f"R@{k}"] = hits / torch.clamp(n, min=1)
        out[f"Hit@{k}"] = (hits > 0).double()
        out[f"AP@{k}"] = ap_terms[:, kk - 1] / m
        out[f"NDCG@{k}"] = dcg[:, kk - 1] / idcg_full[(m - 1).long()]
    X = torch.stack([out[k] for k in PERM_METRICS], 1)
    X[n <= 0] = float("nan")
    return X


def permutation_dataset(ds: str, rule: str, dsets: dict, n_perm: int, seed: int, chunk: int):
    """Permutation test on one dataset; returns (rows, info)."""
    t0 = time.time()
    prep = get_prepared(ds, dsets)
    graph = graph_for(prep, rule, "test", None, 0)
    nq, G = len(graph.dq), len(graph.dg)
    rankers = find_rankers(ds, rule)
    if not rankers:
        raise RuntimeError(f"{ds}: no finished runs found under {safeio.work_root() / 'runs'}")
    tops, saved = [], []
    for r in rankers:
        a = load_arrays(r["dir"], ["top", "dq", "P@10", "AP@10", "NDCG@10"])
        check_aligned(a, graph, r["dir"])
        top = np.asarray(a["top"])[:, :100]
        if top.shape[1] < 100 or (top < 0).any():
            raise RuntimeError(f"{r['dir']}: fewer than 100 saved ranks per query")
        tops.append(torch.as_tensor(top.astype(np.int64)))
        saved.append(a)
    rng = np.random.default_rng(seed)
    perms = [torch.as_tensor(derangement(nq, rng)) for _ in range(n_perm)]
    W = protocol_weights(graph)
    P = list(graph.protocols)
    # weighted sums accumulated over query chunks: [ranker][0 = true, 1.. = permutations] -> (|P|, |M|)
    num = np.zeros((len(rankers), n_perm + 1, len(P), len(PERM_METRICS)))
    den = np.zeros_like(num)
    Wt = torch.as_tensor(np.stack([W[p] for p in P], 0))  # (|P|, nq)
    max_dev = 0.0
    for s in range(0, nq, chunk):
        e = min(s + chunk, nq)
        A = graph.block(s, e).cpu()
        n_rel = A.sum(1)
        w = Wt[:, s:e]
        for ri, top in enumerate(tops):
            for pi in range(n_perm + 1):
                lists = top[s:e] if pi == 0 else top[perms[pi - 1][s:e]]
                X = metrics_from_top(A, lists, n_rel)  # (B, |M|), NaN for queries without a relevant image
                fin = torch.isfinite(X).double()
                num[ri, pi] += (w @ torch.nan_to_num(X, nan=0.0)).numpy()
                den[ri, pi] += (w @ fin).numpy()
                if pi == 0:  # recomputed true scores must equal the saved ones
                    for name in ("P@10", "AP@10", "NDCG@10"):
                        ref = torch.as_tensor(np.asarray(saved[ri][name][s:e], dtype=np.float64))
                        got = X[:, PERM_METRICS.index(name)]
                        both = torch.isfinite(ref) & torch.isfinite(got)
                        if both.any():
                            max_dev = max(max_dev, float((ref[both] - got[both]).abs().max()))
                        if not torch.equal(torch.isfinite(ref), torch.isfinite(got)):
                            raise RuntimeError(f"{rankers[ri]['dir']}: valid queries differ from the saved ones")
    if max_dev > 1e-6:
        raise RuntimeError(f"{ds}: scores recomputed from the saved lists differ from the saved scores by {max_dev}")
    mean = num / np.where(den > 0, den, np.nan)  # (R, 1 + n_perm, |P|, |M|)
    # random ranking: exact expectation for P@k and R@k, the E1 random list otherwise
    rid = {r["name"]: i for i, r in enumerate(rankers) if r["kind"] in ("random", "lazy")}
    rand = np.full((len(P), len(PERM_METRICS)), np.nan)
    if "random" in rid:
        rand[:] = mean[rid["random"], 0]
    for k in KS:
        kk = min(k, G)
        for pj, p in enumerate(P):
            v = np.where(graph.valid, graph.dq / G, np.nan)
            rand[pj, PERM_METRICS.index(f"P@{k}")] = np.nansum(W[p] * v) / W[p][graph.valid].sum()
            rand[pj, PERM_METRICS.index(f"R@{k}")] = kk / G
    lazy = mean[rid["lazy_common"], 0] if "lazy_common" in rid else np.full_like(rand, np.nan)
    rows = []
    for ri, r in enumerate(rankers):
        for pj, p in enumerate(P):
            for mj, m in enumerate(PERM_METRICS):
                true = mean[ri, 0, pj, mj]
                pv = mean[ri, 1:, pj, mj]
                gain = true - rand[pj, mj]
                rows.append({"dataset": ds, "rule": rule, "ranker": r["name"], "kind": r["kind"], "seed": r["seed"],
                             "protocol": p, "metric": m, "true": float(true), "perm_mean": float(np.mean(pv)),
                             "perm_sd": float(np.std(pv, ddof=1)) if n_perm > 1 else float("nan"),
                             "perm_lo": float(np.percentile(pv, 2.5)), "perm_hi": float(np.percentile(pv, 97.5)),
                             "random": float(rand[pj, mj]), "lazy_common": float(lazy[pj, mj]),
                             "survives": float((np.mean(pv) - rand[pj, mj]) / gain) if gain > 0 else float("nan"),
                             "lazy_share": float((lazy[pj, mj] - rand[pj, mj]) / gain) if gain > 0 else float("nan"),
                             "eval_dir": str(r["dir"])})
    info = {"dataset": ds, "rule": rule, "n_queries": int(nq), "n_valid": int(graph.valid.sum()), "n_gallery": int(G),
            "rankers": [{k: str(v) for k, v in r.items()} for r in rankers],
            "max_abs_dev_recomputed_vs_saved": max_dev, "seconds": round(time.time() - t0, 1)}
    # sanity: a list that ignores the query keeps its score under any permutation
    for name in ("lazy_common", "lazy_rare", "random"):
        if name in rid:
            dev = float(np.nanmax(np.abs(mean[rid[name], 1:] - mean[rid[name], 0])))
            info[f"perm_change_{name}"] = dev
            if dev > 1e-9:
                LOG.warning("%s: %s changed by %.2e under permutation although it ignores the query", ds, name, dev)
    LOG.info("%s/%s: %d rankers, %d permutations, %d test queries, %.0fs", ds, rule, len(rankers), n_perm, nq,
             info["seconds"])
    return rows, info


def average_seeds(rows: list[dict]) -> list[dict]:
    """Trained models: mean over seeds of true, perm_mean, survives and lazy_share (Table 1 averages seeds)."""
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["rule"], r["ranker"], r["kind"], r["protocol"], r["metric"]), []).append(r)
    out = []
    for key, rs in groups.items():
        true = float(np.mean([r["true"] for r in rs]))
        perm = float(np.mean([r["perm_mean"] for r in rs]))
        rand, lazy = float(rs[0]["random"]), float(rs[0]["lazy_common"])
        gain = true - rand
        out.append({"dataset": key[0], "rule": key[1], "ranker": key[2], "kind": key[3], "protocol": key[4],
                    "metric": key[5], "n_seeds": len(rs), "true": true, "perm_mean": perm,
                    "perm_seed_min": float(np.min([r["perm_mean"] for r in rs])),
                    "perm_seed_max": float(np.max([r["perm_mean"] for r in rs])),
                    "random": rand, "lazy_common": lazy,
                    "survives": (perm - rand) / gain if gain > 0 else float("nan"),
                    "lazy_share": (lazy - rand) / gain if gain > 0 else float("nan")})
    return out


# ----------------------------------------------------------------------------- patient-level bootstrap
BOOT_METRICS = ("P@10", "R@10", "AP@10", "NDCG@10", "AP", "P@5", "P@20")   # "AP" over the full ranking = mAP
BOOT_PROTOCOLS = ("micro", "macro", "pair")
FREE_METRICS = ("P@10", "P@5", "P@20")


def unit_counts(codes: np.ndarray, n_units: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """(B, n_queries) multiplicity of each query when n_units units are drawn with replacement B times."""
    draw = rng.integers(0, n_units, size=(B, n_units))
    cnt = np.zeros((B, n_units))
    np.add.at(cnt, (np.repeat(np.arange(B), n_units), draw.ravel()), 1.0)
    return cnt[:, codes]


def bootstrap_dataset(ds: str, rule: str, dsets: dict, n_boot: int, seed: int, boot_chunk: int, delta: float):
    """Patient-level bootstrap on one dataset; returns (cells, differences, free_share, info)."""
    t0 = time.time()
    prep = get_prepared(ds, dsets)
    graph = graph_for(prep, rule, "test", None, 0)
    nq, G = len(graph.dq), len(graph.dg)
    gid = prep.manifest["group_id"].astype(str).values[np.asarray(graph.q_idx)]
    _, pat_codes = np.unique(gid, return_inverse=True)
    pat_codes = pat_codes.ravel()
    n_pat = int(pat_codes.max()) + 1
    rankers = find_rankers(ds, rule)
    # per-query vectors; trained models averaged over seeds per query (Table 1 averages seeds)
    vec: dict[str, dict[str, np.ndarray]] = {}
    seeds: dict[str, int] = {}
    for r in rankers:
        a = load_arrays(r["dir"], ["dq", *BOOT_METRICS])
        check_aligned(a, graph, r["dir"])
        cur = vec.setdefault(r["name"], {m: np.zeros(nq) for m in BOOT_METRICS})
        for m in BOOT_METRICS:
            cur[m] = cur[m] + np.asarray(a[m], dtype=np.float64)
        seeds[r["name"]] = seeds.get(r["name"], 0) + 1
    for name, n in seeds.items():
        for m in BOOT_METRICS:
            vec[name][m] = vec[name][m] / n
    exp_rand = np.where(graph.valid, graph.dq / G, np.nan)  # expected P@k of a random ranking, for every k
    vec["random_expected"] = {m: (exp_rand if m.startswith("P@") else np.full(nq, np.nan)) for m in BOOT_METRICS}
    names = list(vec)
    cols = [(n, m) for n in names for m in BOOT_METRICS]
    X = np.stack([vec[n][m] for n, m in cols], 1)  # (nq, C)
    fin = np.isfinite(X)
    Xz = np.where(fin, X, 0.0)
    finf = fin.astype(np.float64)
    protos = [p for p in BOOT_PROTOCOLS if p in graph.protocols]
    Ms = {p: graph.Mq.get(p, graph.Mq["macro"]) for p in protos}
    point = {}
    for p in protos:
        w = weights_from_counts(np.ones(nq), p, Ms[p], graph.valid, graph.dq)
        point[p] = (w @ Xz) / np.where(w @ finf > 0, w @ finf, np.nan)
    units = {"patient": (pat_codes, n_pat), "query": (np.arange(nq), nq)}
    boots = {}
    for uname, (codes, n_units) in units.items():
        rng = np.random.default_rng(seed)
        res = {p: [] for p in protos}
        for b0 in range(0, n_boot, boot_chunk):
            B = min(boot_chunk, n_boot - b0)
            cnt = unit_counts(codes, n_units, B, rng)
            for p in protos:
                w = weights_from_counts(cnt, p, Ms[p], graph.valid, graph.dq)  # (B, nq)
                den = w @ finf
                res[p].append((w @ Xz) / np.where(den > 0, den, np.nan))
        boots[uname] = {p: np.concatenate(v, 0) for p, v in res.items()}  # (n_boot, C)
    ci = lambda a: (float(np.nanpercentile(a, 100 * delta / 2)), float(np.nanpercentile(a, 100 * (1 - delta / 2))))  # noqa: E731
    col = {c: j for j, c in enumerate(cols)}
    base = {"dataset": ds, "rule": rule}
    cells, diffs, free = [], [], []
    for p in protos:
        for n in names:
            for m in BOOT_METRICS:
                j = col[(n, m)]
                if not np.isfinite(point[p][j]):
                    continue
                row = {**base, "ranker": n, "n_seeds": seeds.get(n, 0), "protocol": p, "metric": m,
                       "mean": float(point[p][j])}
                for u in units:
                    lo, hi = ci(boots[u][p][:, j])
                    row.update({f"{u}_lo": lo, f"{u}_hi": hi, f"{u}_halfwidth": (hi - lo) / 2})
                cells.append(row)
    encoders = [n for n in names if n.startswith("encoder.")]
    lazies = [n for n in ("lazy_common", "lazy_rare") if n in names]
    models = [n for n in ("head", "finetune") if n in names]
    for p in protos:
        for m in BOOT_METRICS:
            enc_means = {e: point[p][col[(e, m)]] for e in encoders if np.isfinite(point[p][col[(e, m)]])}
            best = max(enc_means, key=enc_means.get) if enc_means else None
            for lz in lazies:
                targets = [(e, e) for e in encoders] + ([("best_encoder", best)] if best else []) + [(t, t) for t in models]
                for label, other in targets:
                    ja, jb = col[(lz, m)], col[(other, m)]
                    d0 = point[p][ja] - point[p][jb]
                    if not np.isfinite(d0):
                        continue
                    row = {**base, "protocol": p, "metric": m, "lazy": lz, "versus": label, "versus_ranker": other,
                           "lazy_mean": float(point[p][ja]), "versus_mean": float(point[p][jb]), "difference": float(d0)}
                    for u in units:
                        lo, hi = ci(boots[u][p][:, ja] - boots[u][p][:, jb])
                        row.update({f"{u}_lo": lo, f"{u}_hi": hi, f"{u}_excludes_0": bool(lo > 0 or hi < 0)})
                    diffs.append(row)
        for m in FREE_METRICS:
            jr = col[("random_expected", m)]
            for lz in lazies:
                for t in models + (["best_encoder"] if encoders else []):
                    other = t
                    if t == "best_encoder":
                        enc_means = {e: point[p][col[(e, m)]] for e in encoders}
                        other = max(enc_means, key=enc_means.get)
                    ja, jm = col[(lz, m)], col[(other, m)]
                    gain_l = point[p][ja] - point[p][jr]
                    gain_m = point[p][jm] - point[p][jr]
                    row = {**base, "protocol": p, "metric": m, "lazy": lz, "model": t, "model_ranker": other,
                           "random": float(point[p][jr]), "lazy_mean": float(point[p][ja]),
                           "model_mean": float(point[p][jm]),
                           "free_share": float(gain_l / gain_m) if gain_m > 0 else float("nan")}
                    for u in units:
                        bl = boots[u][p][:, ja] - boots[u][p][:, jr]
                        bm = boots[u][p][:, jm] - boots[u][p][:, jr]
                        ratio = np.where(bm > 0, bl / np.where(bm > 0, bm, 1.0), np.nan)
                        lo, hi = ci(ratio)
                        row.update({f"{u}_lo": lo, f"{u}_hi": hi, f"{u}_share_of_resamples_model_gain_le_0": float(np.mean(bm <= 0))})
                    free.append(row)
    sizes = np.bincount(pat_codes)
    info = {**base, "n_queries": int(nq), "n_valid": int(graph.valid.sum()), "n_patients": n_pat,
            "images_per_patient_max": int(sizes.max()), "images_per_patient_mean": float(sizes.mean()),
            "patient_level_equals_image_level": bool(n_pat == nq),
            "rankers": [{k: str(v) for k, v in r.items()} for r in rankers], "seconds": round(time.time() - t0, 1)}
    LOG.info("%s/%s: %d test queries from %d patients (max %d images each), %d rankers, %.0fs", ds, rule, nq, n_pat,
             info["images_per_patient_max"], len(rankers), info["seconds"])
    return cells, diffs, free, info


# ----------------------------------------------------------------------------- entry points
def _datasets(cfg: dict):
    rules = cfg.get("rules") or {}
    for ds in cfg["datasets"]:
        if ds not in rules:
            LOG.warning("E6: no primary rule for %s in configs/e6.yaml; skipped", ds)
            continue
        yield ds, rules[ds]


def run_permutation(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    torch.set_grad_enabled(False)
    out = safeio.ensure_dir(safeio.work_root() / "results" / "e6" / f"permutation_{safeio.stamp()}")
    rows, infos = [], []
    for ds, rule in _datasets(cfg):
        with safeio.keep_going(f"E6 permutation {ds}", experiment="e6_permutation", dataset=ds):
            r, i = permutation_dataset(ds, rule, dsets, int(cfg.get("n_perm", 20)), int(cfg.get("seed", 0)),
                                       int(cfg.get("chunk", 1024)))
            rows += r
            infos.append(i)
    if rows:
        safeio.write_csv_new(out / "permutation.csv", rows)
        safeio.write_csv_new(out / "permutation_models.csv", average_seeds(rows))
    safeio.write_json_new(out / "info.json", {"config": cfg, "metrics": PERM_METRICS, "datasets": infos})
    for r in average_seeds(rows):
        if r["metric"] == "P@10" and r["protocol"] == "micro":
            LOG.info("%-10s %-24s P@10 true %.3f  permuted %.3f  random %.3f  lazy %.3f  survives %.2f  lazy share %.2f",
                     r["dataset"], r["ranker"], r["true"], r["perm_mean"], r["random"], r["lazy_common"],
                     r["survives"], r["lazy_share"])
    LOG.info("E6 permutation -> %s", out)
    return out


def run_bootstrap(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    out = safeio.ensure_dir(safeio.work_root() / "results" / "e6" / f"bootstrap_{safeio.stamp()}")
    cells, diffs, free, infos = [], [], [], []
    for ds, rule in _datasets(cfg):
        with safeio.keep_going(f"E6 bootstrap {ds}", experiment="e6_bootstrap", dataset=ds):
            c, d, f, i = bootstrap_dataset(ds, rule, dsets, int(cfg.get("n_boot", 2000)), int(cfg.get("seed", 0)),
                                           int(cfg.get("boot_chunk", 200)), float(cfg.get("delta", 0.05)))
            cells += c
            diffs += d
            free += f
            infos.append(i)
    if cells:
        safeio.write_csv_new(out / "cells.csv", cells)
    if diffs:
        safeio.write_csv_new(out / "differences.csv", diffs)
    if free:
        safeio.write_csv_new(out / "free_share.csv", free)
    safeio.write_json_new(out / "info.json", {"config": cfg, "datasets": infos})
    for r in diffs:
        if r["protocol"] == "micro" and r["metric"] in ("P@10", "AP") and r["lazy"] == "lazy_common" \
                and r["versus"] in ("best_encoder", "head", "finetune"):
            LOG.info("%-10s %-4s lazy %.3f vs %-12s %.3f  diff %+.3f  patient CI [%+.3f, %+.3f]  query CI [%+.3f, %+.3f]",
                     r["dataset"], r["metric"], r["lazy_mean"], r["versus"], r["versus_mean"], r["difference"],
                     r["patient_lo"], r["patient_hi"], r["query_lo"], r["query_hi"])
    for r in free:
        if r["protocol"] == "micro" and r["metric"] == "P@10" and r["lazy"] == "lazy_common":
            LOG.info("%-10s Free P@10 vs %-12s %.2f  patient CI [%.2f, %.2f]", r["dataset"], r["model"],
                     r["free_share"], r["patient_lo"], r["patient_hi"])
    LOG.info("E6 bootstrap -> %s", out)
    return out


def run(cfg: dict, dsets=None):
    run_permutation(cfg, dsets)
    run_bootstrap(cfg, dsets)
