"""beta_CF: the CF paper's popularity sensitivity (Eq. 7) for every finished evaluation. No re-run.

    beta = [L_K(R0) - L_K(R1)] / [Lambda(R0) - Lambda(R1)],   R0 = uniform, R1 = pop

Read from the saved per-query arrays of E1 (query-blind scorers), E2 (frozen encoders), E2b (if its
evaluation included both laws) and E3 (the val-selected epoch of every training run), on the test
split. See qbc.sensitivity for the definition, the choice of temperature and the intervals.
Note for E1: the blind scorers are evaluated with law-specific scores s(v) - log R(v) (the optimum
for each law), so their beta measures the ceiling itself and should be close to 1 at large K.
Output: results/beta_cf/beta_cf_<stamp>/beta_cf.{csv,json} (a new folder every time).
"""
from __future__ import annotations

import logging
from pathlib import Path

from .. import safeio
from ..config import datasets_config
from ..sensitivity import beta_cf
from .common import get_prepared, graph_for

LOG = logging.getLogger("qbc.beta_cf")


def collect(include, datasets=None, split="test") -> list[dict]:
    root = safeio.work_root() / "runs"
    ev = f"eval_{split}"
    out = []

    def keep(ds):
        return datasets is None or ds in datasets

    if "e1" in include:
        for u in sorted(root.glob("e1/*__*")):
            if not (u / "DONE.json").exists():
                continue
            c = safeio.read_json(u / "config.json")
            if not keep(c["dataset"]):
                continue
            for s in sorted((u / "scorers").glob("*")):
                if (s / ev / "EVAL_DONE.json").exists():
                    out.append({"experiment": "e1", "dataset": c["dataset"], "rule": c["rule"], "model": f"blind.{s.name}",
                                "scores_depend_on_law": True, "eval_dir": s / ev})
    if "e2" in include:
        for u in sorted(root.glob("e2_eval/*__*")):
            if not (u / "DONE.json").exists():
                continue
            c = safeio.read_json(u / "config.json")
            if keep(c["dataset"]) and (u / ev / "EVAL_DONE.json").exists():
                out.append({"experiment": "e2", "dataset": c["dataset"], "rule": c["rule"], "model": f"enc.{c['encoder']}",
                            "scores_depend_on_law": False, "eval_dir": u / ev})
    if "e2b" in include:
        for u in sorted(root.glob("e2b/*__*")):
            if not (u / "DONE.json").exists():
                continue
            c = safeio.read_json(u / "config.json")
            if not keep(c["dataset"]):
                continue
            for v in sorted((u / "variants").glob("*")):
                if (v / ev / "EVAL_DONE.json").exists():
                    out.append({"experiment": "e2b", "dataset": c["dataset"], "rule": c["rule"],
                                "model": f"e2b.{c['encoder']}.{v.name}", "scores_depend_on_law": False, "eval_dir": v / ev})
    if "e3" in include:
        for u in sorted(root.glob("e3/*__*")):
            if not (u / "final.json").exists():
                continue
            c = safeio.read_json(u / "config.json")
            if not keep(c["dataset"]):
                continue
            f = safeio.read_json(u / "final.json")
            alaw = c.get("anchor_law") or "micro"
            tag = "" if alaw == "micro" else f".{alaw}anchors"
            d = Path(f["best_eval_dir"]) / ev
            if (d / "EVAL_DONE.json").exists():
                out.append({"experiment": "e3", "dataset": c["dataset"], "rule": c["rule"],
                            "model": f"e3.{c['mode']}{tag}.{c['sampler']}.s{c['seed']}", "anchor_law": alaw,
                            "scores_depend_on_law": False, "eval_dir": d})
    return out


def run(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    split = cfg.get("split", "test")
    items = collect(cfg.get("include", ["e1", "e2", "e3"]), cfg.get("datasets"), split)
    if not items:
        LOG.warning("beta_CF: no finished evaluations found")
        return None
    rows = []
    for it in items:
        with safeio.keep_going(f"beta_CF {it['model']} {it['dataset']} {it['rule']}", experiment="beta_cf",
                               dataset=it["dataset"], eval_dir=str(it["eval_dir"])):
            prep = get_prepared(it["dataset"], dsets)
            graph = graph_for(prep, it["rule"], split, None, 0)
            for p in cfg.get("protocols", ["pair", "micro"]):
                if p not in graph.protocols:
                    continue
                b = beta_cf(it["eval_dir"], graph, p, cfg.get("K"), cfg.get("R0", "uniform"), cfg.get("R1", "pop"),
                            float(cfg.get("min_denominator", 0.01)), float(cfg.get("delta", 0.05)),
                            int(cfg.get("n_boot", 500)), int(cfg.get("seed", 0)))
                rows.append({**{k: (str(v) if isinstance(v, Path) else v) for k, v in it.items()}, **b})
    out = safeio.ensure_dir(safeio.work_root() / "results" / "beta_cf" / f"beta_cf_{safeio.stamp()}")
    safeio.write_json_new(out / "beta_cf.json", rows)
    keys = sorted({k for r in rows for k in r})
    safeio.write_csv_new(out / "beta_cf.csv", [{k: r.get(k) for k in keys} for r in rows])
    LOG.info("beta_CF for %d evaluations -> %s", len(items), out)
    return out
