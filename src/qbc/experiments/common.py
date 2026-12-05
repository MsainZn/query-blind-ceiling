"""Shared plumbing for the experiments: datasets, graphs, features, the val -> test -> train protocol."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from .. import safeio
from ..config import datasets_config, load_yaml, apply_overrides
from ..data.prepare import Prepared, load_prepared
from ..evaluation import EvalConfig, run_eval
from ..relevance import RelevanceGraph

LOG = logging.getLogger("qbc.exp")
_GRAPHS: dict = {}


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def amp_dtype(device: str, pref: str = "auto"):
    if pref == "off" or device == "cpu":
        return None
    if pref == "fp16":
        return torch.float16
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def exp_config(name: str, sets=None) -> dict:
    return apply_overrides(load_yaml(f"{name}.yaml"), sets)


def get_prepared(name: str, dsets: dict | None = None) -> Prepared:
    dsets = dsets or datasets_config()
    return load_prepared(name, dsets[name], safeio.work_root())


def available_datasets(names, dsets, need_images=True) -> list[str]:
    out = []
    for n in names:
        try:
            p = get_prepared(n, dsets)
        except FileNotFoundError as e:
            LOG.warning("skipping %s: %s", n, e)
            continue
        if need_images and not p.meta.get("has_images", False):
            LOG.warning("skipping %s: prepared label-only (no images)", n)
            continue
        out.append(n)
    return out


def subsample(idx: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    if n is None or n >= len(idx):
        return np.asarray(idx)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=n, replace=False))


def split_queries(prep: Prepared, split: str, n_train_queries: int | None, seed: int):
    """Query indices and self_index (positions inside the train gallery) for a split."""
    g_idx = prep.split_idx("train")
    if split == "train":
        q_idx = subsample(g_idx, n_train_queries, seed)
        pos = {v: i for i, v in enumerate(g_idx)}
        self_index = np.array([pos[v] for v in q_idx])
    else:
        q_idx = prep.split_idx(split)
        self_index = None
    return q_idx, g_idx, self_index


def graph_for(prep: Prepared, rule: str, split: str, n_train_queries=None, seed=0, device="cpu") -> RelevanceGraph:
    key = (str(prep.dir), rule, split, n_train_queries, seed, device)
    if key in _GRAPHS:
        return _GRAPHS[key]
    q_idx, g_idx, self_index = split_queries(prep, split, n_train_queries, seed)
    gq = prep.macro_groups[q_idx] if prep.macro_groups is not None else None
    gg = prep.macro_groups[g_idx] if prep.macro_groups is not None else None
    g = RelevanceGraph(prep.labels[q_idx], prep.labels[g_idx], prep.task, rule, self_index, device=device,
                       groups_q=gq, groups_g=gg, group_names=prep.macro_group_names)
    g.q_idx, g.g_idx = q_idx, g_idx
    _GRAPHS[key] = g
    return g


def label_kwargs(prep: Prepared, graph: RelevanceGraph) -> dict:
    if prep.task == "single":
        return {"yg_single": prep.labels[graph.g_idx], "yq_single": prep.labels[graph.q_idx],
                "class_names": prep.label_names}
    return {"yg_multi": prep.labels[graph.g_idx], "yq_multi": prep.labels[graph.q_idx], "label_names": prep.label_names}


def eval_splits(out_dir: Path, make_score_fn, prep: Prepared, rule: str, ecfg: EvalConfig, info: dict,
                device="cpu", splits=("val", "test", "train"), n_train_queries=5000, seed=0,
                make_lk_override=None, tau_star=None, logger: safeio.AppendLog | None = None) -> dict:
    """Evaluate one scorer on val (calibrates tau), then test and train with that tau."""
    res = {}
    for split in splits:
        graph = graph_for(prep, rule, split, n_train_queries, seed, "cpu")
        score_fn = make_score_fn(graph.q_idx, graph.g_idx)
        lko = make_lk_override(graph) if make_lk_override else None
        ts = tau_star if (split != "val" or tau_star is not None) else None
        summ = run_eval(Path(out_dir) / f"eval_{split}", score_fn, graph, ecfg, {**info, "split": split, "rule": rule},
                        device, tau_star=ts, lk_override=lko, **label_kwargs(prep, graph))
        if split == "val" and tau_star is None:
            tau_star = summ["tau_star"]
        res[split] = summ
        if logger is not None:
            from ..evaluation import headline
            logger.log("eval", headline(summ), split=split)
            logger.flush()
    return res


# ----------------------------------------------------------------------------- features (E2 extract)
def extract_unit_cfg(prep: Prepared, encoder: str, image_size: int) -> dict:
    return {"dataset": prep.name, "prepared": prep.dir.name, "encoder": encoder, "image_size": image_size}


def features_dir(prep: Prepared, encoder: str, image_size: int | None = None) -> Path:
    """The finished extraction unit for (prepared dataset, encoder). With image_size None, the unit
    whose config matches this prepared version is used (224 preferred if several sizes exist)."""
    base = safeio.work_root() / "runs" / "e2_extract"
    if image_size is not None:
        cfg = extract_unit_cfg(prep, encoder, image_size)
        return base / f"{prep.name}__{encoder}__{safeio.config_hash(cfg)}"
    hits = []
    for d in base.glob(f"{prep.name}__{encoder}__*") if base.exists() else []:
        c = d / "config.json"
        if (d / "DONE.json").exists() and c.exists():
            cc = safeio.read_json(c)
            if cc.get("encoder") == encoder and cc.get("prepared") == prep.dir.name:
                hits.append((cc.get("image_size"), d))
    if not hits:
        return base / f"{prep.name}__{encoder}__missing"
    hits.sort(key=lambda t: (t[0] != 224, t[0]))
    return hits[0][1]


def load_features(prep: Prepared, encoder: str, image_size: int | None = None) -> np.ndarray:
    d = features_dir(prep, encoder, image_size)
    if not (d / "DONE.json").exists():
        raise FileNotFoundError(f"features for {prep.name}/{encoder} not extracted ({d}); run scripts/e2.sh extract")
    shards = sorted((d / "shards").glob("shard_*.npz"))
    parts, idx = [], []
    for s in shards:
        z = np.load(s)
        parts.append(z["feats"])
        idx.append(z["idx"])
    idx = np.concatenate(idx)
    F = np.concatenate(parts)
    if not np.array_equal(idx, np.arange(len(prep.manifest))):
        raise RuntimeError(f"feature shards in {d} do not cover the manifest in order")
    return F


def cosine_score_fn(F: np.ndarray, device: str):
    E = torch.nn.functional.normalize(torch.as_tensor(F, dtype=torch.float32), dim=1).to(device)

    def make(q_idx, g_idx):
        Q = E[torch.as_tensor(np.array(q_idx), device=device)]
        Gm = E[torch.as_tensor(np.array(g_idx), device=device)]
        return lambda s, e: Q[s:e] @ Gm.T
    return make
