"""E0: query-blind ceilings from labels only (no images, CPU, minutes).

For every prepared dataset (including label-only ones) and relevance rule:
  scope "all"          : every image is a query, gallery = all other images (leave-one-out)
  scope "test_vs_train": test queries against the train gallery (the protocol of E1 to E3)
Reports Lambda for every protocol (micro, pair, macro[, macro_label]) x candidate law
(uniform, balanced, pop), degree statistics, the closed-form best fixed list vs random for
R@k and P@k, and Theorem 2 closed forms for single-label data as a check.
"""
from __future__ import annotations

import logging

import numpy as np

from .. import safeio
from ..config import datasets_config
from ..relevance import RelevanceGraph, theorem2_closed_forms
from .common import get_prepared

LOG = logging.getLogger("qbc.e0")


def run(cfg: dict, dsets: dict | None = None):
    dsets = dsets or datasets_config()
    rows = []
    for name in cfg["datasets"]:
        with safeio.keep_going(f"E0 {name}", experiment="e0", dataset=name):
            try:
                prep = get_prepared(name, dsets)
            except FileNotFoundError as e:
                LOG.warning("E0 skips %s: %s", name, e)
                continue
            for rule in dsets[name]["rules"]:
                for scope in cfg.get("scopes", ["all", "test_vs_train"]):
                    with safeio.keep_going(f"E0 {name} {rule} {scope}", experiment="e0", dataset=name):
                        ucfg = {"dataset": name, "prepared": prep.dir.name, "rule": rule, "scope": scope}
                        unit = safeio.Unit("e0", f"{name}__{rule}__{scope}", ucfg)
                        if unit.done:
                            rows.append(safeio.read_json(unit.dir / "result.json"))
                            continue
                        with unit.attempt_ctx():
                            if scope == "all":
                                q = g = np.arange(len(prep.labels))
                                self_index = q
                            else:
                                q, g, self_index = prep.split_idx("test"), prep.split_idx("train"), None
                            gq = prep.macro_groups[q] if prep.macro_groups is not None else None
                            gg = prep.macro_groups[g] if prep.macro_groups is not None else None
                            graph = RelevanceGraph(prep.labels[q], prep.labels[g], prep.task, rule, self_index,
                                                   chunk=cfg.get("chunk", 2048), groups_q=gq, groups_g=gg,
                                                   group_names=prep.macro_group_names)
                            res = {"dataset": name, "rule": rule, "scope": scope, "task": prep.task,
                                   "n_labels": len(prep.label_names), **graph.summary()}
                            if prep.task == "single" and scope == "all":
                                res.update({f"theorem2.{k}": v for k, v in theorem2_closed_forms(np.bincount(prep.labels)).items()})
                            if prep.task == "multi":
                                res["normal_share"] = float((prep.labels[q].sum(1) == 0).mean())
                            safeio.save_npz_new(unit.path("degrees.npz"), dq=graph.dq, dg=graph.dg,
                                                **{f"q_{p}": graph.q[p] for p in graph.protocols})
                            safeio.write_json_new(unit.path("result.json"), res)
                            LOG.info("E0 %s %s %s: %s", name, rule, scope,
                                     {k: round(v, 4) for k, v in res.items() if k.startswith("Lambda.") and isinstance(v, float)})
                            unit.mark_done()
                        rows.append(res)
    if rows:
        out = safeio.ensure_dir(safeio.work_root() / "results" / "e0")
        path = safeio.versioned_path(out / "e0_results.csv")
        safeio.write_csv_new(path, rows)
        LOG.info("E0 table: %s (%d rows)", path, len(rows))
    return rows
