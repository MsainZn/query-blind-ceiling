"""E4: what does choosing a model under one protocol cost under another? (regret framework)

Payoff table U(a, p): models a (E1 blind lists, E2 encoders, E2b chosen variants, E3 trained models
at the val-selected epoch) x protocols p (metric x query weighting [x candidate law, K]) on the
same test queries. Reported per dataset x rule:
  best model per protocol, regret r(a, p) = max_a' U(a', p) - U(a, p) (raw and range-normalised)
  minimax-regret choice, maximin choice (on normalised utility), Bayes choice under uniform prior
  cost matrix C[p0, p] = regret under p of the model chosen under p0
  value of knowing the protocol VOI = E_p max_a U'(a,p) - max_a E_p U'(a,p)
with paired bootstrap intervals over test queries (the whole table is recomputed per resample).
Weighting "rare" = equal mass per rare group (rare classes or findings), zero elsewhere.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .. import safeio
from ..config import datasets_config
from ..evaluation import rare_groups
from ..stats import weights_from_counts
from .common import get_prepared, graph_for
from .e2_evaluate import lk_at_tau, load_eval

LOG = logging.getLogger("qbc.e4")


def collect_models(ds: str, rule: str, include: list[str]) -> dict[str, Path]:
    root = safeio.work_root() / "runs"
    models = {}
    if "e1" in include:
        for u in root.glob(f"e1/{ds}__{rule}__*"):
            if (u / "DONE.json").exists():
                for s in (u / "scorers").glob("*"):
                    if (s / "eval_test" / "EVAL_DONE.json").exists():
                        models[f"blind.{s.name}"] = s / "eval_test"
    if "e2" in include:
        for u in root.glob(f"e2_eval/{ds}__*"):
            c = safeio.read_json(u / "config.json")
            if c["rule"] == rule and (u / "DONE.json").exists():
                models[f"enc.{c['encoder']}"] = u / "eval_test"
    if "e2b" in include:
        for u in root.glob(f"e2b/{ds}__*"):
            c = safeio.read_json(u / "config.json")
            if c["rule"] == rule and (u / "DONE.json").exists():
                ch = safeio.read_json(u / "chosen_on_val.json")
                for obj, v in ch.items():
                    if isinstance(v, dict) and "variant" in v:
                        models[f"e2b.{c['encoder']}.{v['variant']}"] = u / "variants" / v["variant"] / "eval_test"
    if "e3" in include:
        for u in root.glob(f"e3/{ds}__*"):
            c = safeio.read_json(u / "config.json")
            if c["rule"] == rule and (u / "final.json").exists():
                f = safeio.read_json(u / "final.json")
                alaw = c.get("anchor_law") or "micro"
                tag = "" if alaw == "micro" else f".{alaw}anchors"
                models[f"e3.{c['mode']}{tag}.{c['sampler']}.s{c['seed']}"] = Path(f["best_eval_dir"]) / "eval_test"
    return models


def protocol_values(d: Path, protos: list[dict]) -> np.ndarray:
    pq, summ, info = load_eval(d)
    rows = []
    for p in protos:
        if p["metric"] == "LK":
            w = "micro" if p["weighting"] == "rare" else p["weighting"]
            rows.append(lk_at_tau(pq, summ, info, w, p["law"], p["K"]))
        else:
            rows.append(pq[p["metric"]].astype(np.float64))
    return np.stack(rows)  # (P, n)


def proto_name(p: dict) -> str:
    s = f"{p['metric']}|{p['weighting']}"
    if p["metric"] == "LK":
        s += f"|{p['law']}|K{p['K']}"
    return s


def weights_for(p: dict, graph, counts: np.ndarray) -> np.ndarray:
    w = p["weighting"]
    if w == "rare":
        M = graph.Mq["macro"] if graph.task == "single" else graph.Mq["macro_label"]
        mask = rare_groups(graph, "macro" if graph.task == "single" else "macro_label")
        Mr = M * mask[None, :]
        valid = graph.valid & (Mr.sum(1) > 0)
        return weights_from_counts(counts, "macro", Mr, valid, graph.dq)
    return weights_from_counts(counts, w, graph.Mq.get(w, graph.Mq["macro"]), graph.valid, graph.dq)


def decision_stats(U: np.ndarray) -> dict:
    """U: (A, P). Returns choices and VOI on range-normalised utilities."""
    best = U.max(0)
    reg = best[None, :] - U
    rng = U.max(0) - U.min(0)
    Un = (U - U.min(0)[None, :]) / np.where(rng > 0, rng, 1)[None, :]
    regn = 1 - Un
    out = {"minimax_regret": int(np.argmin(regn.max(1))), "maximin": int(np.argmax(Un.min(1))),
           "bayes_uniform": int(np.argmax(Un.mean(1))), "best_per_protocol": U.argmax(0).tolist(),
           "voi": float(Un.max(0).mean() - Un.mean(1).max()), "max_regret_norm": regn.max(1).tolist()}
    C = np.zeros((U.shape[1], U.shape[1]))
    for p0 in range(U.shape[1]):
        a0 = U[:, p0].argmax()
        C[p0] = regn[a0]
    out["cost_matrix_norm"] = C.tolist()
    out["regret_raw"] = reg.tolist()
    return out


def run(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    out = safeio.ensure_dir(safeio.work_root() / "results" / "e4" / f"regret_{safeio.stamp()}")
    protos = cfg["protocols"]
    allres = {}
    for ds in cfg["datasets"]:
        try:
            prep = get_prepared(ds, dsets)
        except FileNotFoundError:
            continue
        for rule in dsets[ds]["rules"]:
            with safeio.keep_going(f"E4 {ds} {rule}", experiment="e4", dataset=ds, rule=rule):
                models = collect_models(ds, rule, cfg.get("include", ["e1", "e2", "e2b", "e3"]))
                models = {k: v for k, v in models.items() if (v / "per_query.npz").exists()}
                if len(models) < 2:
                    continue
                graph = graph_for(prep, rule, "test", None, 0)
                P = [p for p in protos if p["weighting"] in graph.protocols or p["weighting"] == "rare"]
                names = sorted(models)
                V = np.stack([protocol_values(models[n], P) for n in names])  # (A, P, n)
                finite = np.isfinite(V)
                Vz = np.where(finite, V, 0.0)
                n = V.shape[2]

                def table(counts):
                    U = np.zeros((len(names), len(P)))
                    for j, p in enumerate(P):
                        w = weights_for(p, graph, counts)
                        num = Vz[:, j, :] @ w
                        den = finite[:, j, :].astype(float) @ w
                        U[:, j] = num / np.where(den > 0, den, np.nan)
                    return U
                U = table(np.ones(n))
                st = decision_stats(U)
                rng = np.random.default_rng(int(cfg.get("seed", 0)))
                boots = {"voi": [], "minimax_regret": [], "max_regret_norm": []}
                for b in range(int(cfg.get("n_boot", 500))):
                    c = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
                    sb = decision_stats(table(c))
                    boots["voi"].append(sb["voi"])
                    boots["minimax_regret"].append(sb["minimax_regret"])
                    boots["max_regret_norm"].append(sb["max_regret_norm"])
                mr = np.array(boots["max_regret_norm"])
                res = {"models": names, "protocols": [proto_name(p) for p in P], "U": U.tolist(), **st,
                       "minimax_regret_model": names[st["minimax_regret"]], "maximin_model": names[st["maximin"]],
                       "bayes_model": names[st["bayes_uniform"]],
                       "best_model_per_protocol": [names[i] for i in st["best_per_protocol"]],
                       "voi_boot_ci": [float(np.percentile(boots["voi"], 2.5)), float(np.percentile(boots["voi"], 97.5))],
                       "minimax_choice_frequency": {names[i]: float(np.mean(np.array(boots["minimax_regret"]) == i))
                                                    for i in set(boots["minimax_regret"])},
                       "max_regret_norm_ci": [[float(np.percentile(mr[:, a], 2.5)), float(np.percentile(mr[:, a], 97.5))]
                                              for a in range(len(names))]}
                key = f"{ds}__{rule}"
                allres[key] = res
                rows = [{"model": nm, **{proto_name(p): U[a, j] for j, p in enumerate(P)},
                         "max_regret_norm": st["max_regret_norm"][a]} for a, nm in enumerate(names)]
                safeio.write_csv_new(out / f"payoff_{key}.csv", rows)
                LOG.info("E4 %s: minimax-regret %s, VOI %.3f", key, res["minimax_regret_model"], res["voi"])
    safeio.write_json_new(out / "e4_regret.json", allres)
    return out
