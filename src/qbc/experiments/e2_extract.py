"""E2 (part 1): frozen features for every (dataset, encoder), cached in shards.

Resumable at shard granularity: finished shards are skipped, a crashed shard is recomputed
(its in-flight file never reaches its final name). AMP autocast, channels_last, pinned memory,
persistent DataLoader workers, optional torch.compile.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import safeio
from ..config import datasets_config
from ..data.images import CachedImages, IndexedImageDataset
from ..models.encoders import build_encoder
from .common import amp_dtype, available_datasets, extract_unit_cfg, get_prepared, pick_device

LOG = logging.getLogger("qbc.e2x")


def extract_one(prep, encoder: str, cfg: dict, device: str):
    image_size = int(cfg.get("image_size", 224))
    ucfg = extract_unit_cfg(prep, encoder, image_size)
    unit = safeio.Unit("e2_extract", f"{prep.name}__{encoder}", ucfg)
    if unit.done:
        LOG.info("features exist: %s", unit.dir)
        return unit.dir
    with unit.attempt_ctx():
        log = safeio.AppendLog(unit.dir, "extract_log", unit.attempt, flush_every=1)
        model, tf, info = build_encoder(encoder, image_size)
        if not (unit.dir / "encoder_info.json").exists():
            safeio.write_json_new(unit.dir / "encoder_info.json", info)
        model = model.to(device)
        if device == "cuda":
            model = model.to(memory_format=torch.channels_last)
            torch.backends.cudnn.benchmark = not safeio.is_deterministic()  # autotuning breaks bitwise reproducibility
        if cfg.get("compile", False):
            model = torch.compile(model)
        dt = amp_dtype(device, cfg.get("amp", "auto"))
        images = CachedImages(prep.dir, prep.manifest)
        N = len(images)
        S = int(cfg.get("shard_size", 4096))
        nw = int(cfg.get("num_workers", 8))
        for sid, s in enumerate(range(0, N, S)):
            out = unit.path("shards", f"shard_{sid:05d}.npz")
            if out.exists():
                continue
            idx = np.arange(s, min(s + S, N))
            dl = DataLoader(IndexedImageDataset(images, idx, tf), batch_size=int(cfg.get("batch_size", 256)),
                            shuffle=False, num_workers=nw, pin_memory=(device == "cuda"),
                            persistent_workers=False, prefetch_factor=4 if nw > 0 else None)
            feats, got = [], []
            t0 = time.time()
            with torch.inference_mode():
                for x, i in dl:
                    x = x.to(device, non_blocking=True)
                    if device == "cuda":
                        x = x.contiguous(memory_format=torch.channels_last)
                    try:
                        if dt is not None:
                            with torch.autocast(device_type=device, dtype=dt):
                                f = model(x)
                        else:
                            f = model(x)
                    except torch.cuda.OutOfMemoryError as e:
                        bs = int(cfg.get("batch_size", 256))
                        raise RuntimeError(f"GPU out of memory extracting {encoder} at batch_size={bs}; re-run with "
                                           f"--set batch_size={max(bs // 2, 1)} (finished shards are kept)") from e
                    feats.append(f.float().cpu().numpy())
                    got.append(i.numpy())
            got = np.concatenate(got)
            if not np.array_equal(got, idx):
                raise RuntimeError("DataLoader returned images out of order")
            F = np.concatenate(feats).astype(np.float32)
            if not np.isfinite(F).all():
                raise RuntimeError(f"non-finite features in shard {sid}")
            safeio.save_npz_new(out, _compress=False, idx=idx, feats=F)
            sec = time.time() - t0
            log.log("shard", {"shard": sid, "n": len(idx), "seconds": sec, "img_per_s": len(idx) / max(sec, 1e-9),
                              "feat_norm_mean": float(np.linalg.norm(F, axis=1).mean()), "dim": F.shape[1]}, step=sid)
            LOG.info("%s/%s shard %d: %d images in %.1fs", prep.name, encoder, sid, len(idx), sec)
        log.close()
        unit.mark_done({"n": N, "encoder": info})
    return unit.dir


def run(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    device = pick_device(cfg.get("device", "auto"))
    safeio.apply_determinism()
    for name in available_datasets(cfg["datasets"], dsets):
        with safeio.keep_going(f"E2 extract {name}", experiment="e2_extract", dataset=name):
            prep = get_prepared(name, dsets)
            for enc in cfg["encoders"]:
                if enc == "xrv_densenet" and name not in cfg.get("xrv_datasets", ["vindr_cxr", "chexpert", "padchest"]):
                    continue
                with safeio.keep_going(f"E2 extract {name} {enc}", experiment="e2_extract", dataset=name, encoder=enc):
                    extract_one(prep, enc, cfg, device)
