"""E2 (part 2): how much of published encoders' scores is query-blind?

Per dataset x encoder x rule: cosine retrieval, test/val queries vs the train gallery (and
train leave-one-out), every metric under every protocol, L_K for K x law with tau calibrated on
val, margins over Lambda, and paired margins over the E1 query-blind oracle.
`summarize` then builds the cross-encoder tables and the micro-vs-macro flip analysis.
"""
from __future__ import annotations

import itertools
import logging
from pathlib import Path

import numpy as np

from .. import safeio
from ..config import datasets_config
from ..evaluation import EvalConfig, headline
from ..stats import kendall_tau, paired_difference
from .common import (available_datasets, cosine_score_fn, eval_splits, get_prepared, graph_for, load_features,
                     pick_device)

LOG = logging.getLogger("qbc.e2")
RANK_FOR_MARGIN = ("R@10", "P@10", "AP@10", "NDCG@10", "AP")


def latest_done(experiment: str, prefix: str) -> Path | None:
    base = safeio.work_root() / "runs" / experiment
    hits = [p for p in base.glob(f"{prefix}__*") if (p / "DONE.json").exists()] if base.exists() else []
    return max(hits, key=lambda p: (p / "DONE.json").stat().st_mtime) if hits else None


def load_eval(d: Path):
    z = np.load(d / "per_query.npz")
    return {k: z[k] for k in z.files}, safeio.read_json(d / "summary.json"), safeio.read_json(d / "info.json")


def lk_at_tau(pq, summ, info, protocol, law, K):
    ec = info["eval_config"]
    t = summ["tau_star"][protocol][law][str(K)]
    ti = int(np.argmin(np.abs(np.asarray(ec["taus"]) - t)))
    ki = list(ec["lk_Ks"]).index(int(K))
    li = list(ec["lk_laws"]).index(law)
    return pq["LK"][:, ki, li, ti].astype(np.float64)


def paired_vs(d_model: Path, d_ref: Path, graph, ecfg: EvalConfig) -> dict:
    pa, sa, ia = load_eval(d_model)
    pb, sb, ib = load_eval(d_ref)
    same = all(ia["eval_config"][k] == ib["eval_config"][k] for k in ("lk_Ks", "lk_laws", "taus", "draws", "chunk", "seed"))
    out = {"paired_candidates": same}
    for p in graph.protocols:
        M = graph.Mq.get(p, graph.Mq["macro"])
        for m in RANK_FOR_MARGIN:
            out[f"{p}.{m}"] = paired_difference(pa[m], pb[m], p, M, graph.valid, graph.dq, 1.0, ecfg.delta,
                                                ecfg.n_boot, ecfg.seed)
        if same:
            for law in ecfg.lk_laws:
                for K in ecfg.lk_Ks:
                    a = lk_at_tau(pa, sa, ia, p, law, K)
                    b = lk_at_tau(pb, sb, ib, p, law, K)
                    both = np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]])
                    rng = float(np.ptp(both)) if len(both) else 1.0
                    out[f"{p}.LK.{law}.K{K}"] = paired_difference(a, b, p, M, graph.valid, graph.dq, rng, ecfg.delta,
                                                                  ecfg.n_boot, ecfg.seed)
    return out


def run_one(prep, enc: str, rule: str, cfg: dict, device: str):
    ecfg = EvalConfig.from_dict(cfg.get("eval"))
    ntq = cfg.get("n_train_queries", 5000)
    seed = int(cfg.get("seed", 0))
    ucfg = {"dataset": prep.name, "prepared": prep.dir.name, "encoder": enc, "rule": rule, "eval": ecfg.to_dict(),
            "n_train_queries": ntq, "seed": seed}
    unit = safeio.Unit("e2_eval", f"{prep.name}__{enc}__{rule}", ucfg)
    if unit.done:
        return unit.dir
    F = load_features(prep, enc)
    with unit.attempt_ctx():
        log = safeio.AppendLog(unit.dir, "e2_log", unit.attempt, flush_every=1)
        res = eval_splits(unit.dir, cosine_score_fn(F, device), prep, rule, ecfg,
                          {"experiment": "e2", "dataset": prep.name, "model": f"encoder.{enc}"}, device,
                          n_train_queries=ntq, seed=seed, logger=log)
        for split, summ in res.items():
            LOG.info("E2 %s %s %s %s: %s", prep.name, enc, rule, split,
                     {k: round(v, 3) for k, v in headline(summ).items() if k.startswith(("micro.", "macro.")) and "@10" in k})
        e1 = latest_done("e1", f"{prep.name}__{rule}")
        if e1 is None:
            LOG.warning("E1 not done for %s/%s: paired margins over the blind oracle skipped", prep.name, rule)
        else:
            for split in ("test", "val"):
                graph = graph_for(prep, rule, split, ntq, seed)
                out = {}
                for p in graph.protocols:
                    ref = e1 / "scorers" / f"degreepop_oracle.{p}" / f"eval_{split}"
                    if (ref / "EVAL_DONE.json").exists():
                        out[f"vs_degreepop_oracle.{p}"] = paired_vs(unit.dir / f"eval_{split}", ref, graph, ecfg)
                ref = e1 / "scorers" / "degreepop_train.micro" / f"eval_{split}"
                if (ref / "EVAL_DONE.json").exists():
                    out["vs_degreepop_train.micro"] = paired_vs(unit.dir / f"eval_{split}", ref, graph, ecfg)
                p_out = unit.path(f"margins_vs_blind_{split}.json")
                if not p_out.exists():
                    safeio.write_json_new(p_out, {"e1_dir": str(e1), **out})
        log.close()
        unit.mark_done()
    return unit.dir


def run(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    device = pick_device(cfg.get("device", "auto"))
    xrv_ok = cfg.get("xrv_datasets", ["vindr_cxr", "chexpert", "padchest"])
    for name in available_datasets(cfg["datasets"], dsets):
        with safeio.keep_going(f"E2 eval {name}", experiment="e2_eval", dataset=name):
            prep = get_prepared(name, dsets)
            for enc in cfg["encoders"]:
                if enc == "xrv_densenet" and name not in xrv_ok:
                    continue  # by design: the chest X-ray encoder runs on chest X-ray sets only
                with safeio.keep_going(f"E2 eval {name} {enc}", experiment="e2_eval", dataset=name, encoder=enc):
                    load_features(prep, enc)  # missing features = extraction failed earlier: recorded, not skipped
                    for rule in dsets[name]["rules"]:
                        with safeio.keep_going(f"E2 eval {name} {enc} {rule}", experiment="e2_eval", dataset=name,
                                               encoder=enc, rule=rule):
                            run_one(prep, enc, rule, cfg, device)
    with safeio.keep_going("E2 summary", experiment="e2_summary"):
        summarize(cfg, dsets)


# ----------------------------------------------------------------------------- cross-encoder summary
def _metric_vec(d: Path, spec: dict):
    pq, summ, info = load_eval(d)
    if spec["metric"].startswith("LK"):
        return lk_at_tau(pq, summ, info, spec["protocol"], spec["law"], spec["K"])
    return pq[spec["metric"]].astype(np.float64)


def summarize(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    base = safeio.work_root() / "runs" / "e2_eval"
    units = sorted(p for p in base.glob("*__*") if (p / "DONE.json").exists()) if base.exists() else []
    if not units:
        LOG.warning("no finished E2 units to summarise")
        return None
    out = safeio.ensure_dir(safeio.work_root() / "results" / "e2" / f"summary_{safeio.stamp()}")
    rows = []
    by_dr: dict = {}
    for u in units:
        c = safeio.read_json(u / "config.json")
        for split in ("val", "test", "train"):
            sp = u / f"eval_{split}" / "summary.json"
            if not sp.exists():
                continue
            h = headline(safeio.read_json(sp))
            rows.append({"dataset": c["dataset"], "rule": c["rule"], "encoder": c["encoder"], "split": split, **h})
        by_dr.setdefault((c["dataset"], c["rule"]), []).append((c["encoder"], u))
    safeio.write_csv_new(out / "e2_headline.csv", rows)
    # flips between protocols
    ecfg = EvalConfig.from_dict(cfg.get("eval"))
    Km = max(ecfg.lk_Ks)
    pairs = cfg.get("flip_pairs") or [
        [{"metric": "R@10", "protocol": "micro"}, {"metric": "R@10", "protocol": "macro"}],
        [{"metric": "P@10", "protocol": "micro"}, {"metric": "P@10", "protocol": "macro"}],
        [{"metric": "AP", "protocol": "micro"}, {"metric": "AP", "protocol": "macro"}],
        [{"metric": "P@10", "protocol": "pair"}, {"metric": "R@10", "protocol": "macro"}],
        [{"metric": "LK", "protocol": "micro", "law": "uniform", "K": Km},
         {"metric": "LK", "protocol": "macro", "law": "uniform", "K": Km}],
        [{"metric": "LK", "protocol": "micro", "law": "uniform", "K": Km},
         {"metric": "LK", "protocol": "micro", "law": "balanced", "K": Km}],
    ]
    flips, orders = [], []
    for (ds, rule), encs in by_dr.items():
        if len(encs) < 2:
            continue
        prep = get_prepared(ds, dsets)
        graph = graph_for(prep, rule, "test", cfg.get("n_train_queries", 5000), int(cfg.get("seed", 0)))
        for A, B in pairs:
            if A["protocol"] not in graph.protocols or B["protocol"] not in graph.protocols:
                continue
            vals = {}
            for enc, u in encs:
                d = u / "eval_test"
                vA, vB = _metric_vec(d, A), _metric_vec(d, B)
                wA, wB = graph.mu[A["protocol"]], graph.mu[B["protocol"]]
                mA = np.nansum(vA * wA) / np.sum(wA[np.isfinite(vA)])
                mB = np.nansum(vB * wB) / np.sum(wB[np.isfinite(vB)])
                vals[enc] = (mA, mB, vA, vB)
            names = sorted(vals)
            tau = kendall_tau([vals[n][0] for n in names], [vals[n][1] for n in names]) if len(names) > 2 else float("nan")
            orders.append({"dataset": ds, "rule": rule, "A": str(A), "B": str(B), "kendall_tau": tau,
                           "order_A": sorted(names, key=lambda n: -vals[n][0]), "order_B": sorted(names, key=lambda n: -vals[n][1])})
            for i, j in itertools.combinations(names, 2):
                dA = vals[i][0] - vals[j][0]
                dB = vals[i][1] - vals[j][1]
                if np.sign(dA) == np.sign(dB):
                    continue
                MA = graph.Mq.get(A["protocol"], graph.Mq["macro"])
                MB = graph.Mq.get(B["protocol"], graph.Mq["macro"])
                rA = float(np.nanmax(np.abs(np.concatenate([vals[i][2], vals[j][2]])))) if A["metric"] == "LK" else 1.0
                rB = float(np.nanmax(np.abs(np.concatenate([vals[i][3], vals[j][3]])))) if B["metric"] == "LK" else 1.0
                pA = paired_difference(vals[i][2], vals[j][2], A["protocol"], MA, graph.valid, graph.dq, rA,
                                       ecfg.delta, ecfg.n_boot, ecfg.seed)
                pB = paired_difference(vals[i][3], vals[j][3], B["protocol"], MB, graph.valid, graph.dq, rB,
                                       ecfg.delta, ecfg.n_boot, ecfg.seed)
                flips.append({"dataset": ds, "rule": rule, "A": str(A), "B": str(B), "enc_i": i, "enc_j": j,
                              "diff_A": dA, "diff_B": dB, "A_boot": [pA.get("boot_lo"), pA.get("boot_hi")],
                              "B_boot": [pB.get("boot_lo"), pB.get("boot_hi")],
                              "resolved_bootstrap": pA["resolved_bootstrap"] and pB["resolved_bootstrap"],
                              "resolved_bernstein": pA["resolved_bernstein"] and pB["resolved_bernstein"],
                              "resolved_hoeffding": pA["resolved_hoeffding"] and pB["resolved_hoeffding"]})
    if orders:
        safeio.write_csv_new(out / "e2_orders.csv", orders)
    if flips:
        safeio.write_csv_new(out / "e2_flips.csv", flips)
    safeio.write_json_new(out / "summary_info.json", {"units": [str(u) for u in units], "n_flips": len(flips),
                                                      "n_resolved_bootstrap": sum(f["resolved_bootstrap"] for f in flips)})
    LOG.info("E2 summary -> %s (%d flips, %d resolved by bootstrap)", out, len(flips),
             sum(f["resolved_bootstrap"] for f in flips))
    return out
