"""Download (by instantiating once) and record every encoder's weights with sha256 checksums."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from .. import safeio
from .encoders import build_backbone_trainable, build_encoder, set_weight_dirs

LOG = logging.getLogger("qbc.weights")


def download_weights(names: list[str], work: Path | None = None) -> dict:
    wdir = set_weight_dirs(work)
    report = {}
    for n in names:
        try:
            if n == "xrv_densenet":
                try:
                    import torchxrayvision  # noqa: F401
                except ImportError:
                    report[n] = {"ok": False, "error": "torchxrayvision not installed (uv sync --extra xrv)"}
                    LOG.warning("%s skipped: %s", n, report[n]["error"])
                    continue
            m, tf, info = build_encoder(n)
            report[n] = {"ok": True, **info}
            LOG.info("weights ready: %s (%s, %d params)", n, info["source"], info["n_params"])
            del m
        except Exception as e:
            report[n] = {"ok": False, "error": repr(e)}
            LOG.exception("weights FAILED for %s", n)
    files = []
    for root in (os.environ["TORCH_HOME"], os.environ["HF_HOME"]):
        for p in Path(root).rglob("*"):
            if p.is_file() and p.stat().st_size > 1_000_000 and not p.is_symlink():
                files.append({"path": str(p), "bytes": p.stat().st_size, "sha256": safeio.sha256_file(p)})
    out = {"encoders": report, "files": files, "torch_home": os.environ["TORCH_HOME"], "hf_home": os.environ["HF_HOME"]}
    safeio.write_json_new(wdir / f"weights_manifest_{safeio.stamp()}.json", out)
    return out
