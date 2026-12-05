"""Per-dataset download plans (what to fetch, from where, with which credentials)."""
from __future__ import annotations

import logging
import os
import zipfile
from pathlib import Path

from .. import safeio
from .download import (MissingCredentials, extract, http_download, kaggle_download, physionet_download,
                       pypi_wheel)

LOG = logging.getLogger("qbc.registry")

MANUAL_HELP = {
    "padchest": (
        "PadChest images are distributed by BIMCV after registration: https://bimcv.cipf.es/bimcv-projects/padchest/\n"
        "Download any subset of the image zips, unzip them into one folder, then\n"
        "  export PADCHEST_IMAGE_DIR=/path/to/padchest/pngs\n"
        "and re-run scripts/03_prepare_data.sh padchest. Without images PadChest is used label-only (E0)."),
    "nih14": "label-only (E0); labels come from the torchxrayvision wheel.",
    "nih_google2019": "label-only (E0); labels come from the torchxrayvision wheel.",
}


def fetch_xrv_labels(work: Path, dcfg: dict) -> Path:
    """Label files shipped in the torchxrayvision wheel (VinDr-CXR, CheXpert, PadChest, NIH)."""
    xw = dcfg.get("xrv_wheel", {"package": "torchxrayvision", "version": "1.5.7"})
    out = safeio.ensure_dir(work / "raw" / "_xrv_labels")
    marker = out / "DONE.json"
    if marker.exists():
        return out
    whl = pypi_wheel(xw["package"], str(xw["version"]), work / "raw" / "_wheels")
    n = 0
    with zipfile.ZipFile(whl) as z:
        for info in z.infolist():
            if "/data/" in info.filename and info.filename.endswith((".csv", ".csv.gz")):
                dst = out / Path(info.filename).name
                if not dst.exists():
                    safeio.write_bytes_new(dst, z.read(info))
                    n += 1
    safeio.write_json_new(marker, {"wheel": str(whl), "files": sorted(p.name for p in out.glob("*.csv*"))})
    LOG.info("torchxrayvision label files: %d new in %s", n, out)
    return out


def download(name: str, dcfg: dict, work: Path) -> dict:
    cfg = dcfg[name]
    src = cfg.get("source") or {}
    raw = safeio.ensure_dir(work / "raw" / name)
    status = {"dataset": name, "raw": str(raw)}
    if src.get("labels") == "xrv":
        fetch_xrv_labels(work, dcfg)
        status["labels"] = "ok"
    kind = src.get("kind")
    url_env = src.get("url_env")
    if url_env and os.environ.get(url_env):
        url = os.environ[url_env]
        fname = Path(url.split("?")[0]).name or f"{name}.archive"
        f = http_download(url, raw / fname)
        extract(f, raw / "extracted")
        status["images"] = f"ok (from ${url_env})"
        return status
    if kind == "http":
        for spec in src["files"]:
            fname = spec.get("name") or Path(spec["url"].split("?")[0]).name
            f = http_download(spec["url"], raw / fname, spec.get("size"))
            if spec.get("extract"):
                extract(f, raw / "extracted")
        status["images"] = "ok"
    elif kind == "kaggle":
        f = kaggle_download(src["slug"], raw)
        extract(f, raw / "extracted")
        status["images"] = "ok"
    elif kind == "physionet":
        physionet_download(src["physionet"], raw / "physionet", src.get("include"))
        status["images"] = "ok"
    elif kind == "manual":
        status["images"] = "manual"
        LOG.warning("%s: %s", name, MANUAL_HELP.get(name, "manual download; see README"))
    else:
        raise ValueError(f"{name}: unknown source kind {kind!r}")
    return status


def download_many(names: list[str], dcfg: dict, work: Path) -> list[dict]:
    results = []
    for n in names:
        try:
            r = download(n, dcfg, work)
            r["ok"] = True
        except MissingCredentials as e:
            LOG.error("%s: SKIPPED, credentials needed:\n%s", n, e)
            r = {"dataset": n, "ok": False, "error": str(e)}
        except Exception as e:
            LOG.exception("%s: FAILED: %s", n, e)
            r = {"dataset": n, "ok": False, "error": repr(e)}
        results.append(r)
    safeio.write_json_new(work / "logs" / f"download_status_{safeio.stamp()}.json", results)
    return results
