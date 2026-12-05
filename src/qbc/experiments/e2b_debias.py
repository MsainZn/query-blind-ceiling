"""E2b: the inference-time fix. Subtract the query-blind part of the score.

  s'(u, v) = cos(u, v) / tau*  -  alpha * [ log prior(v) - log R_target(v) ]

prior (over the train gallery):
  degree   d(v) from train labels (leave-one-out): the pair-pooled q, what P@k rewards
  micro_q  q under micro queries from train labels (uniform on partitions: Theorem 1)
  implied  the encoder's own implied marginal: mean over train queries of softmax(cos/tau*) (label-free)
  learned  exp of the E1 head prediction of log degree from gallery pixels (label-free at test time)
R_target: uniform | balanced (equal mass per gallery group: aims at macro / rare-class recall)
alpha: grid; alpha = 0 is the plain encoder.
Baselines: QB-Norm inverted softmax (IS) and its dynamic variant (DIS) with the train querybank,
and NNN (subtract alpha x mean top-k querybank similarity of v).
Every variant is evaluated on val and test; the variant chosen on val for each objective is
reported on test with per-class and rare-class recall.
"""
from __future__ import annotations

import logging

import numpy as np
import torch

from .. import safeio
from ..config import datasets_config
from ..evaluation import EvalConfig, headline
from .common import (available_datasets, eval_splits, get_prepared, graph_for, load_features, pick_device)
from .e2_evaluate import latest_done

LOG = logging.getLogger("qbc.e2b")


def _get(summ: dict, key: str) -> float:
    """Objective lookup: 'macro.R@10' (rank), 'rare.macro.R@10', 'knn@10.balanced_accuracy', ..."""
    h = headline(summ, ks=(1, 5, 10, 20, 50, 100))
    return h.get(key, float("nan"))


def run_one(prep, enc: str, rule: str, cfg: dict, device: str):
    ecfg = EvalConfig.from_dict(cfg.get("eval"))
    ntq = cfg.get("n_train_queries", 5000)
    nbank = cfg.get("querybank_size", 5000)
    seed = int(cfg.get("seed", 0))
    ucfg = {"dataset": prep.name, "prepared": prep.dir.name, "encoder": enc, "rule": rule, "eval": ecfg.to_dict(),
            "alphas": cfg["alphas"], "priors": cfg["priors"], "targets": cfg["targets"], "qbnorm_betas": cfg["qbnorm_betas"],
            "nnn": cfg["nnn"], "objectives": cfg["objectives"], "n_train_queries": ntq, "querybank_size": nbank, "seed": seed}
    unit = safeio.Unit("e2b", f"{prep.name}__{enc}__{rule}", ucfg)
    if unit.done:
        return unit.dir
    F = load_features(prep, enc)
    E = torch.nn.functional.normalize(torch.as_tensor(F, dtype=torch.float32), dim=1).to(device)
    with unit.attempt_ctx():
        log = safeio.AppendLog(unit.dir, "e2b_log", unit.attempt, flush_every=1)
        e2 = latest_done("e2_eval", f"{prep.name}__{enc}__{rule}")
        if e2 is not None:
            tau = safeio.read_json(e2 / "eval_val" / "summary.json")["tau_star"]["micro"]["uniform"][str(max(ecfg.lk_Ks))]
        else:
            tau = float(cfg.get("default_tau", 0.05))
            LOG.warning("E2 not found for %s/%s/%s; using tau=%g", prep.name, enc, rule, tau)
        gtr = graph_for(prep, rule, "train", None, seed)
        g_idx = gtr.g_idx
        Gm = E[torch.as_tensor(g_idx, device=device)]
        bank = np.sort(np.random.default_rng(seed + 1).choice(len(g_idx), size=min(nbank, len(g_idx)), replace=False))
        Bq = Gm[torch.as_tensor(bank, device=device)]
        with torch.no_grad():
            Sb = Bq @ Gm.T  # (bank, G) querybank similarities
            Sb[torch.arange(len(bank), device=device), torch.as_tensor(bank, device=device)] = float("-inf")
        priors = {}
        if "degree" in cfg["priors"]:
            priors["degree"] = gtr.dg / gtr.dg.sum()
        if "micro_q" in cfg["priors"]:
            priors["micro_q"] = gtr.q["micro"]
        if "implied" in cfg["priors"]:
            with torch.no_grad():
                priors["implied"] = torch.softmax(Sb / tau, dim=1).mean(0).double().cpu().numpy()
        if "learned" in cfg["priors"]:
            e1 = latest_done("e1", f"{prep.name}__{rule}")
            hp = e1 / "heads" / f"{cfg.get('learned_head_encoder') or enc}__pair.npz" if e1 else None
            if hp is not None and hp.exists():
                z = np.load(hp)
                lp = z["pred"] - z["pred"].max()
                priors["learned"] = np.exp(lp) / np.exp(lp).sum()
            else:
                LOG.warning("learned prior unavailable (E1 head missing) for %s/%s", prep.name, enc)
        if not unit.path("priors.npz").exists():
            safeio.save_npz_new(unit.path("priors.npz"), g_idx=g_idx, **priors)
        variants = {"plain": ("plain", None)}
        for pname in priors:
            for tgt in cfg["targets"]:
                for a in cfg["alphas"]:
                    if a == 0:
                        continue
                    variants[f"prior.{pname}.{tgt}.a{a:g}"] = ("prior", (pname, tgt, float(a)))
        for b in cfg["qbnorm_betas"]:
            variants[f"qbnorm.IS.b{b:g}"] = ("is", float(b))
            variants[f"qbnorm.DIS.b{b:g}"] = ("dis", float(b))
        for k in cfg["nnn"]["ks"]:
            for a in cfg["nnn"]["alphas"]:
                variants[f"nnn.k{k}.a{a:g}"] = ("nnn", (int(k), float(a)))
        with torch.no_grad():
            lse_cache = {b: torch.logsumexp(b * Sb, dim=0) for b in cfg["qbnorm_betas"]}
            hub_set = torch.zeros(len(g_idx), dtype=torch.bool, device=device)
            hub_set[Sb.argmax(1)] = True
            nnn_cache = {k: Sb.topk(min(int(k), Sb.shape[0]), dim=0).values.mean(0) for k in cfg["nnn"]["ks"]}
        logR = {"uniform": np.full(len(g_idx), -np.log(len(g_idx))), "balanced": np.log(gtr.R["balanced"])}

        def make_variant(kind, par):
            def make(q_idx, gi):
                assert np.array_equal(gi, g_idx)
                Q = E[torch.as_tensor(q_idx, device=device)]
                if kind == "plain":
                    return lambda s, e: Q[s:e] @ Gm.T / tau
                if kind == "prior":
                    pname, tgt, a = par
                    shift = torch.as_tensor(a * (np.log(np.maximum(priors[pname], 1e-300)) - logR[tgt]),
                                            dtype=torch.float32, device=device)
                    return lambda s, e: Q[s:e] @ Gm.T / tau - shift[None, :]
                if kind == "is":
                    lse = lse_cache[par]
                    return lambda s, e: par * (Q[s:e] @ Gm.T) - lse[None, :]
                if kind == "dis":
                    lse = lse_cache[par]

                    def f(s, e):
                        S = Q[s:e] @ Gm.T
                        use = hub_set[S.argmax(1)]
                        return torch.where(use[:, None], par * S - lse[None, :], par * S)
                    return f
                if kind == "nnn":
                    k, a = par
                    r = nnn_cache[k]
                    return lambda s, e: (Q[s:e] @ Gm.T - a * r[None, :]) / tau
                raise ValueError(kind)
            return make

        table = []
        for vname, (kind, par) in variants.items():
            res = eval_splits(unit.dir / "variants" / vname, make_variant(kind, par), prep, rule, ecfg,
                              {"experiment": "e2b", "dataset": prep.name, "model": f"{enc}.{vname}"}, device,
                              splits=tuple(cfg.get("splits", ["val", "test"])), n_train_queries=ntq, seed=seed, logger=log)
            row = {"variant": vname}
            for split, summ in res.items():
                for obj in cfg["objectives"] + cfg.get("also_report", []):
                    row[f"{split}.{obj}"] = _get(summ, obj)
            table.append(row)
        chosen = {}
        for obj in cfg["objectives"]:
            best = max(table, key=lambda r: (np.nan_to_num(r.get(f"val.{obj}", np.nan), nan=-np.inf)))
            plain = next(r for r in table if r["variant"] == "plain")
            chosen[obj] = {"variant": best["variant"], "val": best.get(f"val.{obj}"), "test": best.get(f"test.{obj}"),
                           "plain_test": plain.get(f"test.{obj}"),
                           "test_all_objectives": {k: v for k, v in best.items() if k.startswith("test.")}}
        if not unit.path("variants_table.csv").exists():
            safeio.write_csv_new(unit.path("variants_table.csv"), table)
        if not unit.path("chosen_on_val.json").exists():
            safeio.write_json_new(unit.path("chosen_on_val.json"), {"tau": tau, **chosen})
        LOG.info("E2b %s %s %s chosen: %s", prep.name, enc, rule, {k: (v["variant"], v["test"], v["plain_test"]) for k, v in chosen.items()})
        log.close()
        unit.mark_done()
    return unit.dir


def run(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    device = pick_device(cfg.get("device", "auto"))
    xrv_ok = cfg.get("xrv_datasets", ["vindr_cxr", "chexpert", "padchest"])
    for name in available_datasets(cfg["datasets"], dsets):
        with safeio.keep_going(f"E2b {name}", experiment="e2b", dataset=name):
            prep = get_prepared(name, dsets)
            for enc in cfg["encoders"]:
                if enc == "xrv_densenet" and name not in xrv_ok:
                    continue  # by design: the chest X-ray encoder runs on chest X-ray sets only
                with safeio.keep_going(f"E2b {name} {enc}", experiment="e2b", dataset=name, encoder=enc):
                    load_features(prep, enc)  # missing features = extraction failed earlier: recorded, not skipped
                    sel = cfg.get("rules") or "primary"
                    rules = (dsets[name]["rules"][:1] if sel == "primary" else dsets[name]["rules"] if sel == "all"
                             else [r for r in sel if r in dsets[name]["rules"]])
                    for rule in rules:
                        with safeio.keep_going(f"E2b {name} {enc} {rule}", experiment="e2b", dataset=name,
                                               encoder=enc, rule=rule):
                            run_one(prep, enc, rule, cfg, device)
