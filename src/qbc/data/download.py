"""Resumable, never-overwriting downloads and archive extraction.

  http      : HTTP(S) with Range resume into <name>.part, size check, then a no-overwrite finalise.
  kaggle    : Kaggle REST API (KAGGLE_USERNAME + KAGGLE_KEY env vars, or ~/.kaggle/kaggle.json),
              same resumable transfer. Set QBC_KAGGLE_CLI=1 to use the `kaggle` CLI instead.
  physionet : wget -c -r with PHYSIONET_USERNAME / PHYSIONET_PASSWORD (continues partial files,
              skips complete ones, never re-downloads over existing files).
  pypi      : a wheel from PyPI (used for the label files shipped inside torchxrayvision).
Extraction is member by member; existing members of the right size are skipped, so an
interrupted extraction resumes. Paths escaping the target directory are refused.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path

from .. import safeio

LOG = logging.getLogger("qbc.download")
CHUNK = 1 << 20


class MissingCredentials(RuntimeError):
    pass


def _session():
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = "qbc-dataset-downloader/0.1"
    return s


def http_download(url: str, dest: str | Path, expected_size: int | None = None, auth=None, headers=None,
                  url_refresher=None, retries: int = 8) -> Path:
    """Download url to dest, resuming dest.part. Skips if dest exists. Never overwrites."""
    dest = Path(dest)
    if dest.exists():
        LOG.info("exists, skipping: %s", dest)
        return dest
    safeio.ensure_dir(dest.parent)
    part = dest.with_name(dest.name + ".part")
    sess = _session()
    attempt = 0
    while True:
        attempt += 1
        have = part.stat().st_size if part.exists() else 0
        h = dict(headers or {})
        if have:
            h["Range"] = f"bytes={have}-"
        try:
            cur_url = url_refresher() if url_refresher else url
            with sess.get(cur_url, stream=True, auth=auth, headers=h, timeout=60, allow_redirects=True) as r:
                if r.status_code == 416 and have:  # already complete
                    break
                if r.status_code in (401, 403):
                    raise MissingCredentials(f"HTTP {r.status_code} for {url}: check credentials / access")
                r.raise_for_status()
                if have and r.status_code == 200:
                    # server ignored Range: keep the old partial file, start a fresh numbered one
                    k = 2
                    while dest.with_name(dest.name + f".part{k}").exists():
                        k += 1
                    LOG.warning("server ignored Range; keeping %s and starting %s", part, f"{dest.name}.part{k}")
                    part = dest.with_name(dest.name + f".part{k}")
                    have = 0
                total = None
                if "Content-Range" in r.headers:
                    total = int(r.headers["Content-Range"].split("/")[-1])
                elif "Content-Length" in r.headers:
                    total = have + int(r.headers["Content-Length"])
                t0, got = time.time(), 0
                with open(part, "ab") as f:
                    for b in r.iter_content(CHUNK):
                        if b:
                            f.write(b)
                            got += len(b)
                            if got % (256 * CHUNK) < CHUNK:
                                rate = got / max(time.time() - t0, 1e-6) / 1e6
                                LOG.info("%s: %.1f / %s MB (%.1f MB/s)", dest.name, (have + got) / 1e6,
                                         f"{total / 1e6:.1f}" if total else "?", rate)
                size = part.stat().st_size
                if total is not None and size < total:
                    raise IOError(f"short read {size} < {total}")
                break
        except MissingCredentials:
            raise
        except Exception as e:  # network errors: back off and resume
            if attempt >= retries:
                raise
            wait = min(60, 2 ** attempt)
            LOG.warning("download error (%s); retry %d/%d in %ds", e, attempt, retries, wait)
            time.sleep(wait)
    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        raise IOError(f"{dest}: size {size} != expected {expected_size}; partial kept at {part}")
    _finalise(part, dest)
    return dest


def _finalise(part: Path, dest: Path):
    if dest.exists():
        raise safeio.OverwriteRefused(f"refusing to overwrite {dest}")
    try:
        os.link(part, dest)
        os.unlink(part)  # second name of the same inode; data stays at dest
    except OSError:
        if dest.exists():
            raise safeio.OverwriteRefused(f"refusing to overwrite {dest}")
        os.rename(part, dest)


# ----------------------------------------------------------------------------- kaggle
def _check_kaggle_key(user: str, key: str, where: str):
    if key.startswith("KGAT_"):
        raise MissingCredentials(
            f"the Kaggle key in {where} is a new-style API token (KGAT_...), which this downloader cannot use. "
            "Create a legacy key instead: kaggle.com/settings -> API -> Create Legacy API Key.")
    return user, key


def kaggle_auth():
    u, k = (os.environ.get("KAGGLE_USERNAME") or "").strip(), (os.environ.get("KAGGLE_KEY") or "").strip()
    if u and k:
        return _check_kaggle_key(u, k, "KAGGLE_KEY")
    dirs = [os.environ["KAGGLE_CONFIG_DIR"]] if os.environ.get("KAGGLE_CONFIG_DIR") else []
    dirs += [Path(__file__).resolve().parents[3], Path.home() / ".kaggle"]  # the code folder, then ~/.kaggle
    for dd in dirs:
        p = Path(dd) / "kaggle.json"
        if not p.exists():
            continue
        try:  # utf-8-sig: Notepad's byte-order mark is fine
            d = json.loads(p.read_text(encoding="utf-8-sig").strip())
            return _check_kaggle_key(str(d["username"]).strip(), str(d["key"]).strip(), str(p))
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            raise MissingCredentials(f"{p} is not a valid kaggle.json ({e}). It must look exactly like "
                                     '{"username":"your_name","key":"your_legacy_key"}') from None
    raise MissingCredentials(
        "Kaggle credentials not found. Put KAGGLE_USERNAME and KAGGLE_KEY in local.env (next to the code), or\n"
        "kaggle.json next to the code or in ~/.kaggle. Use a legacy key: kaggle.com/settings -> API -> Create Legacy API Key.\n"
        "Some datasets also need you to accept their terms once on the dataset's Kaggle page.")


def kaggle_download(slug: str, dest_dir: str | Path) -> Path:
    dest_dir = safeio.ensure_dir(dest_dir)
    name = slug.replace("/", "__") + ".zip"
    dest = dest_dir / name
    if dest.exists():
        LOG.info("exists, skipping: %s", dest)
        return dest
    if os.environ.get("QBC_KAGGLE_CLI") == "1":
        out = safeio.ensure_dir(dest_dir / f"kaggle_cli_{safeio.stamp()}")
        subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", str(out)], check=True)
        zips = list(out.glob("*.zip"))
        if len(zips) != 1:
            raise RuntimeError(f"expected one zip in {out}, found {zips}")
        safeio.copy_file_new(zips[0], dest)
        return dest
    user, key = kaggle_auth()
    owner, ds = slug.split("/")
    api = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{ds}"

    def refresh():
        s = _session()
        r = s.get(api, auth=(user, key), allow_redirects=False, timeout=60)
        if r.status_code in (301, 302, 303, 307, 308):
            return r.headers["Location"]
        if r.status_code in (401, 403):
            raise MissingCredentials(f"Kaggle refused {slug} (HTTP {r.status_code}). Check the token, and accept the "
                                     f"dataset's terms at https://www.kaggle.com/datasets/{slug}")
        if r.status_code == 404:
            raise RuntimeError(f"Kaggle dataset {slug} not found; set the slug in configs/datasets.yaml")
        r.raise_for_status()
        return api
    # the redirect target is a signed storage URL that supports Range; it is refreshed on every retry
    return http_download(api, dest, url_refresher=refresh)


# ----------------------------------------------------------------------------- physionet
def physionet_download(project_path: str, dest_dir: str | Path, include: list[str] | None = None) -> Path:
    u, p = os.environ.get("PHYSIONET_USERNAME"), os.environ.get("PHYSIONET_PASSWORD")
    if not (u and p):
        raise MissingCredentials(
            "PhysioNet credentials not found. You need a credentialed PhysioNet account that has signed the\n"
            f"data use agreement for https://physionet.org/content/{project_path}. Then\n"
            "  export PHYSIONET_USERNAME=<user> PHYSIONET_PASSWORD=<password>")
    if shutil.which("wget") is None:
        raise RuntimeError("wget is required for PhysioNet downloads")
    dest_dir = safeio.ensure_dir(dest_dir)
    base = f"https://physionet.org/files/{project_path}/"
    targets = [base + x for x in include] if include else [base]
    for t in targets:
        cmd = ["wget", "-c", "-r", "-np", "-nH", "--user", u, "--password", p, "-P", str(dest_dir), t]
        LOG.info("wget -c -r -np %s -> %s", t, dest_dir)
        subprocess.run(cmd, check=True)
    return dest_dir


# ----------------------------------------------------------------------------- pypi wheel
def pypi_wheel(package: str, version: str, dest_dir: str | Path) -> Path:
    import requests
    dest_dir = safeio.ensure_dir(dest_dir)
    meta = requests.get(f"https://pypi.org/pypi/{package}/{version}/json", timeout=60).json()
    for f in meta["urls"]:
        if f["packagetype"] == "bdist_wheel":
            dest = dest_dir / f["filename"]
            http_download(f["url"], dest, expected_size=f["size"])
            got = safeio.sha256_file(dest)
            if got != f["digests"]["sha256"]:
                raise IOError(f"sha256 mismatch for {dest}: {got}")
            return dest
    raise RuntimeError(f"no wheel for {package}=={version}")


# ----------------------------------------------------------------------------- extraction
def _safe_target(root: Path, name: str) -> Path:
    t = (root / name).resolve()
    if not str(t).startswith(str(root.resolve()) + os.sep) and t != root.resolve():
        raise RuntimeError(f"archive member escapes target dir: {name}")
    return t


def extract(archive: str | Path, out_dir: str | Path, members_prefix: str | None = None) -> Path:
    """Extract member by member; skip members already present with the right size."""
    archive, out_dir = Path(archive), safeio.ensure_dir(out_dir)
    marker = out_dir / f".extracted__{archive.name}.json"
    if marker.exists():
        LOG.info("already extracted: %s", archive.name)
        return out_dir
    n_new = n_skip = 0
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if members_prefix and not info.filename.startswith(members_prefix):
                    continue
                t = _safe_target(out_dir, info.filename)
                if info.is_dir():
                    t.mkdir(parents=True, exist_ok=True)
                    continue
                if t.exists() and t.stat().st_size == info.file_size:
                    n_skip += 1
                    continue
                if t.exists():
                    raise safeio.OverwriteRefused(f"{t} exists with a different size than in {archive}; not touching it")
                with z.open(info) as src:
                    safeio._atomic_exclusive(t, lambda f: shutil.copyfileobj(src, f, CHUNK))
                n_new += 1
                if n_new % 2000 == 0:
                    LOG.info("extracted %d files from %s", n_new, archive.name)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            for m in tf:
                if members_prefix and not m.name.startswith(members_prefix):
                    continue
                t = _safe_target(out_dir, m.name)
                if m.isdir():
                    t.mkdir(parents=True, exist_ok=True)
                    continue
                if not m.isfile():
                    continue
                if t.exists() and t.stat().st_size == m.size:
                    n_skip += 1
                    continue
                if t.exists():
                    raise safeio.OverwriteRefused(f"{t} exists with a different size than in {archive}; not touching it")
                src = tf.extractfile(m)
                safeio._atomic_exclusive(t, lambda f: shutil.copyfileobj(src, f, CHUNK))
                n_new += 1
                if n_new % 2000 == 0:
                    LOG.info("extracted %d files from %s", n_new, archive.name)
    else:
        raise RuntimeError(f"not a zip or tar archive: {archive}")
    safeio.write_json_new(marker, {"archive": str(archive), "new": n_new, "skipped": n_skip, "time": time.time()})
    LOG.info("extracted %s: %d new, %d already present", archive.name, n_new, n_skip)
    return out_dir
