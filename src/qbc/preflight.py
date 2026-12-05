"""Preflight: what the full run will cover, and the problems that would stop it hours later.

Checks, before anything is written:
  * a CUDA GPU is visible (else every step would silently run on the CPU),
  * which datasets are prepared (with images, label-only, or missing),
  * which encoder weights loaded at the last weights download,
  * which (dataset, encoder) features exist and which step e2x will extract,
  * the disk space the E3 runs still to do will write (checkpoints + embeddings) against the free space.
Returns 0 when nothing blocks the run, 4 otherwise. Reads only; writes nothing.
"""
from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

from . import safeio
from .config import load_yaml

GB = 1e9
RESNET50_BACKBONE_PARAMS = 23_508_032  # torchvision resnet50 without the fc layer
FEATURE_DIMS = {"resnet50_in": 2048, "resnet50_random": 2048, "dinov2_vitb14": 768, "clip_vitb16": 512,
                "biomedclip": 512, "xrv_densenet": 1024}


def _prepared(names, dsets):
    from .experiments.common import get_prepared
    out = {}
    for n in names:
        try:
            p = get_prepared(n, dsets)
            out[n] = p
        except FileNotFoundError:
            out[n] = None
    return out


def _weights_status(work: Path) -> dict | None:
    mans = sorted((work / "weights").glob("weights_manifest_*.json"))
    if not mans:
        return None
    return safeio.read_json(mans[-1]).get("encoders", {})


def _proj_params(d_in: int, hidden: int, proj: int) -> int:
    return d_in * hidden + hidden + 2 * hidden + hidden * proj + proj  # Linear, BatchNorm1d, Linear


def e3_plan(work: Path, prep: dict) -> list[dict]:
    """Every E3 run run_all will do (steps e3head, e3headpair, e3, e3pair), with what is already on disk."""
    head, ft = load_yaml("e3_head.yaml"), load_yaml("e3.yaml")
    steps = [("e3head", head, "micro", head["datasets"]), ("e3headpair", head, "pair", head["datasets"]),
             ("e3", ft, "micro", ft["datasets"]), ("e3pair", ft, "pair", ["cbis_ddsm", "rfmid"])]
    runs = []
    for step, cfg, alaw, names in steps:
        mode = cfg["mode"]
        E = int(cfg["epochs"])
        n_ck = math.ceil(E / int(cfg.get("ckpt_every_epochs", 1) or 1)) + 1
        n_ev = math.ceil(E / int(cfg.get("eval_every_epochs", 1) or 1)) + 1
        hidden, proj = int(cfg["hidden_dim"]), int(cfg["proj_dim"])
        d_in = FEATURE_DIMS.get(cfg.get("head_features", "resnet50_in"), 2048)
        params = _proj_params(d_in, hidden, proj) + (RESNET50_BACKBONE_PARAMS if mode == "finetune" else 0)
        per_ck = 3 * 4 * params + 1_000_000  # fp32 weights + two AdamW moments + metadata
        tag = "" if alaw == "micro" else f"{alaw}anchors__"
        for ds in names:
            p = prep.get(ds)
            if p is None or not p.meta.get("has_images", False):
                continue
            n_img = len(p.manifest)
            per_ev = (n_img * proj * 2 if cfg.get("save_embeddings", True) else 0) + 10_000_000
            for sampler in cfg["samplers"]:
                for seed in cfg["seeds"]:
                    dirs = list((work / "runs" / "e3").glob(f"{ds}__{mode}__{tag}{sampler}__s{seed}__*"))
                    done = any((d / "final.json").exists() for d in dirs)
                    have_ck = sum(len(list((d / "checkpoints").glob("*.pt"))) for d in dirs)
                    have_ev = sum(len(list((d / "epochs").glob("ep*/EPOCH_DONE.json"))) for d in dirs)
                    need = 0 if done else max(n_ck - have_ck, 0) * per_ck + max(n_ev - have_ev, 0) * per_ev
                    runs.append({"step": step, "dataset": ds, "sampler": sampler, "seed": seed, "done": done,
                                 "need_bytes": need, "per_ckpt_bytes": per_ck, "n_ckpt": n_ck})
    return runs


def run(work: Path, dsets: dict, all_datasets: list[str]) -> int:
    problems, notes = [], []
    print(f"== preflight | work dir: {work}")

    # GPU
    import torch
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        print(f"GPU: {pr.name}, {pr.total_memory / 2**30:.1f} GiB | torch {torch.__version__} | CUDA {torch.version.cuda}")
    elif os.environ.get("QBC_ALLOW_CPU") == "1":
        notes.append("no CUDA GPU visible; running on the CPU because QBC_ALLOW_CPU=1")
    else:
        problems.append("PyTorch sees no CUDA GPU, so every step would run on the CPU. Check `nvidia-smi`, and that "
                        "`uv run python -c \"import torch; print(torch.cuda.is_available())\"` prints True. "
                        "(QBC_ALLOW_CPU=1 overrides this.)")
    print(f"determinism: {'on' if safeio.deterministic_requested() else 'off'} (QBC_DETERMINISTIC)")

    # datasets
    prep = _prepared(all_datasets, dsets)
    print("\ndatasets:")
    image_sets = []
    for n, p in prep.items():
        if p is None:
            print(f"  {n:16s} NOT PREPARED (skipped by every step)")
            continue
        sp = p.manifest["split"].value_counts().to_dict()
        kind = "images" if p.meta.get("has_images", False) else "labels only (E0 only)"
        if p.meta.get("has_images", False):
            image_sets.append(n)
        print(f"  {n:16s} {len(p.manifest):6d}  {kind:22s} train {sp.get('train', 0)} / val {sp.get('val', 0)} / test {sp.get('test', 0)}")
    if not image_sets:
        problems.append("no dataset with images is prepared")

    # weights
    e2 = load_yaml("e2.yaml")
    ws = _weights_status(work)
    print("\nencoder weights (last download):")
    if ws is None:
        notes.append("no weights manifest found; step 'weights' will download them")
        print("  none recorded yet")
    else:
        for enc in e2["encoders"]:
            st = ws.get(enc)
            ok = st is not None and st.get("ok")
            print(f"  {enc:16s} {'OK' if ok else 'NOT READY: ' + str((st or {}).get('error', 'not downloaded'))[:160]}")
            if not ok:
                notes.append(f"weights for {enc} not ready: its features, and E1/E2/E2b on it, will be recorded as failed")

    # features
    from .experiments.common import features_dir
    xrv = e2.get("xrv_datasets", ["vindr_cxr", "chexpert", "padchest"])
    todo, feat_bytes = [], 0
    print("\nfeatures (step e2x):")
    for n in image_sets:
        p = prep[n]
        row = []
        for enc in e2["encoders"]:
            if enc == "xrv_densenet" and n not in xrv:
                continue
            ok = (features_dir(p, enc) / "DONE.json").exists()
            row.append(f"{enc}={'done' if ok else 'TO DO'}")
            if not ok:
                todo.append((n, enc))
                feat_bytes += len(p.manifest) * FEATURE_DIMS.get(enc, 2048) * 4
        print(f"  {n:16s} " + "  ".join(row))
    if todo:
        notes.append(f"step e2x will extract {len(todo)} (dataset, encoder) feature sets before any step that needs them")

    # disk
    runs = e3_plan(work, prep)
    free = shutil.disk_usage(work).free
    need = sum(r["need_bytes"] for r in runs) + feat_bytes
    print("\nE3 runs (steps e3head, e3headpair, e3, e3pair):")
    for step in ("e3head", "e3headpair", "e3", "e3pair"):
        rs = [r for r in runs if r["step"] == step]
        if not rs:
            continue
        nd = sum(r["done"] for r in rs)
        b = sum(r["need_bytes"] for r in rs)
        dsn = sorted({r["dataset"] for r in rs})
        print(f"  {step:11s} {nd:3d} of {len(rs):3d} runs done | still to write ~{b / GB:6.1f} GB "
              f"({rs[0]['n_ckpt']} checkpoints x {rs[0]['per_ckpt_bytes'] / 1e6:.0f} MB per run) | {', '.join(dsn)}")
    margin = 20 * GB
    print(f"\ndisk: the remaining steps will write about {need / GB:.0f} GB; free on the work drive: {free / GB:.0f} GB")
    if need + margin > free:
        ft = load_yaml("e3.yaml")
        problems.append(
            f"not enough disk: about {need / GB:.0f} GB still to write (+20 GB margin), {free / GB:.0f} GB free. Nothing "
            f"is ever deleted by this code. Fine-tuning checkpoints are most of it: in configs/e3.yaml raise "
            f"ckpt_every_epochs (now {ft.get('ckpt_every_epochs', 1)}; 5 writes about a fifth as much and only changes how "
            f"far back a crash resumes from; it is not part of the run hash), or free space / point QBC_WORK at a bigger drive.")

    for n in notes:
        print(f"note: {n}")
    for p in problems:
        print(f"PROBLEM: {p}")
    print("preflight: " + ("OK" if not problems else f"{len(problems)} problem(s); fix them, or run with --no-preflight"))
    return 4 if problems else 0
