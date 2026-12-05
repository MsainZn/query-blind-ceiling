"""E3 analysis: mark each Theorem 3 prediction as held / failed / unresolved.

Uses, for every finished E3 run, the epoch selected on validation (final.json) and its test
evaluation (per-query arrays, so differences are paired over the same test queries).

  partition datasets (single-label):
    T3a  no sampler differs from uniform on any matched-protocol metric (paired bootstrap per seed;
         'held' if no difference is resolved, 'failed' if one is)
  graph datasets (multi-label):
    T3b-1  beta(uniform) > beta(inbatch)            (popularity slope of the implied marginal)
    T3b-2  beta(inbatch_logq) closer to beta(uniform) than beta(inbatch) is
    T3b-3  reversal: the sampler with the best L_K under uniform candidates differs from the
           sampler with the best L_K under popularity-weighted candidates (micro and pair weighting)
  the same predictions with the CF paper's sensitivity beta_CF (Eq. 7, see qbc.sensitivity), under
  pair weighting, where Lambda(pair, pop) = 0 and the denominator is the pair ceiling:
    T3b-1cf  beta_CF(uniform) > beta_CF(inbatch), paired over the same test queries, per seed
    T3b-2cf  beta_CF(inbatch_logq) closer to beta_CF(uniform) than beta_CF(inbatch) is
    CF-thresholds  beta_CF(uniform) > 1 and beta_CF(inbatch) < 1 (Proposition 2 of the CF paper; it
           assumes the training popularity equals the evaluation popularity, which holds for
           anchor_law: pair under pair weighting, so it is reported for information under micro anchors)
Runs with different anchor laws (micro, pair) are analysed separately; every check row says which.
beta_CF is also added to e3_table.csv for every run (pair and micro weighting, with intervals).
"""
from __future__ import annotations

import itertools
import logging
from pathlib import Path

import numpy as np

from .. import safeio
from ..config import datasets_config
from ..evaluation import EvalConfig
from ..sensitivity import beta_cf, beta_cf_difference
from ..stats import paired_difference
from .common import get_prepared, graph_for
from .e2_evaluate import lk_at_tau, load_eval

LOG = logging.getLogger("qbc.e3a")
MATCHED = ("R@10", "P@10", "AP@10", "NDCG@10", "AP")
BETA_PROTOCOLS = ("pair", "micro")


def anchor_law(c: dict) -> str:
    return c.get("anchor_law") or "micro"


def collect(mode: str | None = None) -> list[dict]:
    base = safeio.work_root() / "runs" / "e3"
    runs = []
    for u in sorted(base.glob("*__*")) if base.exists() else []:
        if not (u / "final.json").exists():
            continue
        c = safeio.read_json(u / "config.json")
        if mode and c["mode"] != mode:
            continue
        f = safeio.read_json(u / "final.json")
        runs.append({"dir": u, "cfg": c, "final": f, "eval_test": Path(f["best_eval_dir"]) / "eval_test",
                     "eval_test_last": Path(f["last_eval_dir"]) / "eval_test"})
    return runs


def run(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    ecfg = EvalConfig.from_dict(cfg.get("eval"))
    runs = collect(cfg.get("mode"))
    if not runs:
        LOG.warning("no finished E3 runs")
        return None
    out = safeio.ensure_dir(safeio.work_root() / "results" / "e3" / f"analysis_{safeio.stamp()}")
    table, checks = [], []
    by_ds: dict = {}
    for r in runs:
        with safeio.keep_going(f"E3 analysis row {r['dir']}", experiment="e3_analyze", dataset=r["cfg"]["dataset"]):
            c = r["cfg"]
            s = safeio.read_json(r["eval_test"] / "summary.json")
            row = {"dataset": c["dataset"], "mode": c["mode"], "anchor_law": anchor_law(c), "sampler": c["sampler"],
                   "seed": c["seed"], "best_epoch": r["final"]["best_epoch"],
                   "beta_implied": s["popularity"]["beta_implied_at_tau_star"]}
            graph = graph_for(get_prepared(c["dataset"], dsets), c["rule"], "test", None, 0)
            for bp in BETA_PROTOCOLS:
                if bp not in graph.protocols:
                    continue
                b = beta_cf(r["eval_test"], graph, bp, None, delta=ecfg.delta, n_boot=ecfg.n_boot, seed=ecfg.seed,
                            min_denominator=float(cfg.get("beta_min_denominator", 0.01)))
                r.setdefault("beta_cf", {})[bp] = b
                row[f"beta_cf.{bp}"] = b.get("beta", float("nan"))
                row[f"beta_cf.{bp}.lo"] = b.get("beta_boot_lo")
                row[f"beta_cf.{bp}.hi"] = b.get("beta_boot_hi")
                row[f"beta_cf.{bp}.denominator"] = b.get("denominator")
            for p, d in s["rank"].items():
                for m in MATCHED:
                    row[f"{p}.{m}"] = d[m]["mean"]
            for p, laws in s["LK"].items():
                for law, byK in laws.items():
                    for K, a in byK.items():
                        row[f"LK.{p}.{law}.K{K}"] = a["mean"]
            table.append(row)
            by_ds.setdefault((c["dataset"], c["mode"], c["rule"], anchor_law(c)), []).append(r)
    safeio.write_csv_new(out / "e3_table.csv", table)
    for (ds, mode, rule, alaw), rs in by_ds.items():
        with safeio.keep_going(f"E3 analysis {ds} {mode} ({alaw} anchors)", experiment="e3_analyze", dataset=ds):
            prep = get_prepared(ds, dsets)
            graph = graph_for(prep, rule, "test", None, 0)
            seeds = sorted({r["cfg"]["seed"] for r in rs})
            smp = {(r["cfg"]["sampler"], r["cfg"]["seed"]): r for r in rs}
            if prep.task == "single":
                resolved = []
                for seed in seeds:
                    if ("uniform", seed) not in smp:
                        continue
                    pa, _, _ = load_eval(smp[("uniform", seed)]["eval_test"])
                    for (name, sd), r in smp.items():
                        if sd != seed or name == "uniform":
                            continue
                        pb, _, _ = load_eval(r["eval_test"])
                        for p in graph.protocols:
                            for m in MATCHED:
                                d = paired_difference(pb[m], pa[m], p, graph.Mq.get(p, graph.Mq["macro"]), graph.valid,
                                                      graph.dq, 1.0, ecfg.delta, ecfg.n_boot, ecfg.seed)
                                if d["resolved_bootstrap"]:
                                    resolved.append({"sampler": name, "seed": seed, "protocol": p, "metric": m,
                                                     "diff": d["mean"], "lo": d.get("boot_lo"), "hi": d.get("boot_hi")})
                checks.append({"dataset": ds, "mode": mode, "anchor_law": alaw, "check": "T3a no resolved sampler effect (partition)",
                               "status": "held" if not resolved else "failed", "n_resolved": len(resolved),
                               "detail": resolved[:50]})
            else:
                beta = {}
                for (name, sd), r in smp.items():
                    s = safeio.read_json(r["eval_test"] / "summary.json")
                    beta.setdefault(name, []).append(s["popularity"]["beta_implied_at_tau_star"])
                bm = {k: float(np.mean(v)) for k, v in beta.items()}
                if "uniform" in bm and "inbatch" in bm:
                    held = all(bu > bi for bu, bi in zip(beta["uniform"], beta["inbatch"]))
                    fail = all(bu < bi for bu, bi in zip(beta["uniform"], beta["inbatch"]))
                    checks.append({"dataset": ds, "mode": mode, "anchor_law": alaw, "check": "T3b-1 beta(uniform) > beta(inbatch)",
                                   "status": "held" if held else ("failed" if fail else "unresolved"), "betas": beta})
                if {"uniform", "inbatch", "inbatch_logq"} <= set(bm):
                    ok = abs(bm["inbatch_logq"] - bm["uniform"]) < abs(bm["inbatch"] - bm["uniform"])
                    checks.append({"dataset": ds, "mode": mode, "anchor_law": alaw, "check": "T3b-2 logQ correction moves beta back to uniform",
                                   "status": "held" if ok else "failed", "betas": bm})
                Kmax = str(max(ecfg.lk_Ks))
                for p in ("micro", "pair"):
                    best = {}
                    for law in ("uniform", "pop"):
                        vals = {}
                        for (name, sd), r in smp.items():
                            s = safeio.read_json(r["eval_test"] / "summary.json")
                            vals.setdefault(name, []).append(s["LK"][p][law][Kmax]["mean"])
                        best[law] = max(vals, key=lambda n: np.mean(vals[n])) if vals else None
                        best[f"values_{law}"] = {k: float(np.mean(v)) for k, v in vals.items()}
                    checks.append({"dataset": ds, "mode": mode, "anchor_law": alaw, "check": f"T3b-3 preferred sampler reverses ({p}, K={Kmax})",
                                   "status": "held" if best["uniform"] != best["pop"] else "failed", **best})
                checks.extend(cf_checks(ds, mode, alaw, smp, graph, ecfg, cfg))
    safeio.write_json_new(out / "theorem3_checks.json", checks)
    safeio.write_json_new(out / "beta_cf_by_run.json",
                          [{"dir": str(r["dir"]), "dataset": r["cfg"]["dataset"], "mode": r["cfg"]["mode"],
                            "anchor_law": anchor_law(r["cfg"]), "sampler": r["cfg"]["sampler"], "seed": r["cfg"]["seed"],
                            "beta_cf": r.get("beta_cf", {})} for r in runs])
    safeio.write_csv_new(out / "theorem3_checks.csv", [{k: v for k, v in c.items() if not isinstance(v, (list, dict))}
                                                       for c in checks])
    LOG.info("E3 analysis -> %s: %s", out, [(c["dataset"], c["check"], c["status"]) for c in checks])
    return out


def cf_checks(ds, mode, alaw, smp, graph, ecfg, cfg, protocol="pair") -> list[dict]:
    """Theorem 3b with the CF paper's beta (pair weighting): paired per seed, then over seeds."""
    out = []
    kw = {"delta": ecfg.delta, "n_boot": ecfg.n_boot, "seed": ecfg.seed,
          "min_denominator": float(cfg.get("beta_min_denominator", 0.01))}
    seeds = sorted({sd for (_, sd) in smp})
    betas = {}
    for (name, sd), r in smp.items():
        b = r.get("beta_cf", {}).get(protocol) or beta_cf(r["eval_test"], graph, protocol, None, **kw)
        if b.get("defined"):
            betas.setdefault(name, {})[sd] = b["beta"]
    if not betas:
        return [{"dataset": ds, "mode": mode, "anchor_law": alaw, "check": f"beta_CF ({protocol})",
                 "status": "unresolved", "reason": "beta_CF undefined (denominator too small or laws missing)"}]
    if ("uniform" in betas) and ("inbatch" in betas):
        per_seed = []
        for sd in seeds:
            if ("uniform", sd) in smp and ("inbatch", sd) in smp:
                d = beta_cf_difference(smp[("uniform", sd)]["eval_test"], smp[("inbatch", sd)]["eval_test"], graph,
                                       protocol, None, **kw)
                per_seed.append({"seed": sd, **d})
        res = [d for d in per_seed if d.get("defined")]
        held = bool(res) and all(d["resolved_bootstrap"] and d["diff"] > 0 for d in res)
        failed = any(d["resolved_bootstrap"] and d["diff"] < 0 for d in res)
        out.append({"dataset": ds, "mode": mode, "anchor_law": alaw,
                    "check": f"T3b-1cf beta_CF(uniform) > beta_CF(inbatch) ({protocol}, paired per seed)",
                    "status": "held" if held else ("failed" if failed else "unresolved"), "per_seed": per_seed,
                    "betas": betas})
    bm = {k: float(np.mean(list(v.values()))) for k, v in betas.items()}
    if {"uniform", "inbatch", "inbatch_logq"} <= set(bm):
        ok = abs(bm["inbatch_logq"] - bm["uniform"]) < abs(bm["inbatch"] - bm["uniform"])
        out.append({"dataset": ds, "mode": mode, "anchor_law": alaw,
                    "check": f"T3b-2cf logQ moves beta_CF back to uniform ({protocol})",
                    "status": "held" if ok else "failed", "betas": bm})
    if "uniform" in bm and "inbatch" in bm:
        ok = bm["uniform"] > 1 and bm["inbatch"] < 1
        out.append({"dataset": ds, "mode": mode, "anchor_law": alaw,
                    "check": f"CF-thresholds beta_CF(uniform) > 1 > beta_CF(inbatch) ({protocol})",
                    "status": "held" if ok else "failed", "betas": bm,
                    "note": "matched setting (CF Proposition 2)" if alaw == "pair" else
                            "for information: with micro anchors the training popularity differs from q_pair"})
    return out
