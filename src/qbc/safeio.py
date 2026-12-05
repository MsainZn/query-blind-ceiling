"""Write-once file IO, append-only logs, run directories and resume markers.

Rules enforced here (every module writes through these helpers):
  * A file is written exactly once. Writing to an existing path raises FileExistsError.
  * Writes are atomic: data goes to a hidden in-flight file which is then hard-linked to its
    final name, so a crash never leaves a half-written file under a final name.
    The in-flight name is then unlinked; the data itself stays under the final name.
    If the filesystem has no hard links, the file is renamed only if the target is absent.
  * Logs are append-only (JSONL and long-format CSV). Nothing is truncated or rewritten.
  * Every run unit lives in its own directory keyed by a hash of its config, so a changed
    config never lands on top of old results. A DONE.json marker makes finished units skip.
  * Every invocation of a unit gets a new attempts/<stamp>/ folder with argv, environment
    snapshot and a log file.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import platform
import random
import socket
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

QBC_VERSION = "0.1.0"
_LOG = logging.getLogger("qbc")


# ----------------------------------------------------------------------------- basics
def stamp() -> str:
    """UTC timestamp plus a short random suffix, unique per call."""
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:6]


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _jsonable(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, set):
        return sorted(o)
    if hasattr(o, "item"):
        try:
            return o.item()
        except Exception:
            pass
    return str(o)


def dumps(obj: Any, indent: int | None = 2) -> str:
    return json.dumps(obj, indent=indent, sort_keys=True, default=_jsonable, allow_nan=True)


def config_hash(cfg: Any, n: int = 12) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=_jsonable, separators=(",", ":"))
    return hashlib.sha256((QBC_VERSION + blob).encode()).hexdigest()[:n]


def sha256_file(path: str | Path, bufsize: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- write-once
class OverwriteRefused(FileExistsError):
    pass


def _atomic_exclusive(path: str | Path, writer: Callable[[io.BufferedWriter], None]) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    if path.exists() or path.is_symlink():
        raise OverwriteRefused(f"refusing to overwrite existing file: {path}")
    tmp = path.with_name(f".inflight.{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    with open(tmp, "xb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError:
        raise OverwriteRefused(f"refusing to overwrite {path}: it appeared during the write; "
                               f"the new copy is kept at {tmp}")
    except OSError:
        if path.exists():
            raise OverwriteRefused(f"refusing to overwrite {path}; new copy kept at {tmp}")
        os.rename(tmp, path)
        return path
    os.unlink(tmp)  # removes only the second name of the same inode; data stays at `path`
    return path


def write_bytes_new(path, data: bytes) -> Path:
    return _atomic_exclusive(path, lambda f: f.write(data))


def write_text_new(path, text: str) -> Path:
    return write_bytes_new(path, text.encode("utf-8"))


def write_json_new(path, obj: Any) -> Path:
    return write_text_new(path, dumps(obj) + "\n")


def save_npy_new(path, arr: np.ndarray) -> Path:
    return _atomic_exclusive(path, lambda f: np.save(f, arr, allow_pickle=False))


def save_npz_new(path, _compress: bool = True, **arrays) -> Path:
    if _compress:
        return _atomic_exclusive(path, lambda f: np.savez_compressed(f, **arrays))
    return _atomic_exclusive(path, lambda f: np.savez(f, **arrays))


def torch_save_new(path, obj: Any) -> Path:
    import torch
    return _atomic_exclusive(path, lambda f: torch.save(obj, f))


def copy_file_new(src, dst) -> Path:
    def w(f):
        with open(src, "rb") as s:
            while True:
                b = s.read(1 << 22)
                if not b:
                    break
                f.write(b)
    return _atomic_exclusive(dst, w)


def write_csv_new(path, rows: list[dict], fieldnames: list[str] | None = None) -> Path:
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: _csv_val(r.get(k)) for k in fieldnames})
    return write_text_new(path, buf.getvalue())


def _csv_val(v):
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, default=_jsonable)
    return v


def versioned_path(path: str | Path) -> Path:
    """First free path among path, path__v2, path__v3, ... (suffix before the extension)."""
    path = Path(path)
    if not path.exists():
        return path
    stem, suf = path.name, ""
    if "." in path.name:
        stem, suf = path.name.split(".", 1)
        suf = "." + suf
    k = 2
    while True:
        cand = path.with_name(f"{stem}__v{k}{suf}")
        if not cand.exists():
            return cand
        k += 1


def read_json(path) -> Any:
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- append-only logs
class AppendLog:
    """Append-only JSONL (wide) + CSV (long: one metric per row) logger.

    Every row is tagged with the attempt id, so rows written by an attempt that later
    crashed are kept and can be told apart from the rows of the attempt that resumed.
    """

    CSV_FIELDS = ["time", "attempt", "kind", "epoch", "step", "split", "metric", "value"]

    def __init__(self, directory: str | Path, name: str, attempt: str, flush_every: int = 50):
        d = ensure_dir(directory)
        self.jsonl = d / f"{name}.jsonl"
        self.csv = d / f"{name}.long.csv"
        self.attempt = attempt
        self.flush_every = flush_every
        self._buf_j: list[str] = []
        self._buf_c: list[list] = []
        if not self.csv.exists():
            with open(self.csv, "a", newline="") as f:
                csv.writer(f).writerow(self.CSV_FIELDS)

    def log(self, kind: str, record: dict, epoch=None, step=None, split=None):
        rec = {"time": time.time(), "attempt": self.attempt, "kind": kind,
               "epoch": epoch, "step": step, "split": split, **record}
        self._buf_j.append(json.dumps(rec, default=_jsonable, allow_nan=True))
        for k, v in _flatten(record).items():
            if isinstance(v, (int, float, np.integer, np.floating, bool)) and not isinstance(v, str):
                self._buf_c.append([rec["time"], self.attempt, kind, epoch, step, split, k, float(v)])
        if len(self._buf_j) >= self.flush_every:
            self.flush()

    def flush(self):
        if self._buf_j:
            with open(self.jsonl, "a") as f:
                f.write("\n".join(self._buf_j) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self._buf_j = []
        if self._buf_c:
            with open(self.csv, "a", newline="") as f:
                w = csv.writer(f)
                w.writerows(self._buf_c)
                f.flush()
                os.fsync(f.fileno())
            self._buf_c = []

    def close(self):
        self.flush()


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def read_jsonl(path) -> list[dict]:
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a torn last line from a crash; kept on disk, skipped here
    return rows


# ----------------------------------------------------------------------------- environment, seeds
def env_snapshot() -> dict:
    snap = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "argv": sys.argv,
            "python": sys.version, "platform": platform.platform(), "host": socket.gethostname(),
            "cwd": os.getcwd(), "qbc_version": QBC_VERSION,
            "env": {k: os.environ.get(k) for k in ["CUDA_VISIBLE_DEVICES", "QBC_WORK", "OMP_NUM_THREADS",
                                                   "HF_HOME", "TORCH_HOME", "UV_PROJECT_ENVIRONMENT"]},
            "determinism": determinism_state()}
    try:
        import torch
        snap["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                         "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                         "cuda_available": torch.cuda.is_available(),
                         "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    except Exception as e:  # torch missing is fine for label-only steps
        snap["torch"] = {"error": repr(e)}
    try:
        from importlib.metadata import distributions
        snap["packages"] = sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())
    except Exception as e:
        snap["packages"] = repr(e)
    return snap


def deterministic_requested() -> bool:
    """Bitwise-reproducible GPU kernels unless QBC_DETERMINISTIC=0 (the default is on)."""
    return os.environ.get("QBC_DETERMINISTIC", "1").strip().lower() not in ("0", "false", "no", "off")


def apply_determinism(on: bool | None = None) -> dict:
    """Same machine + same driver/CUDA/cuDNN/package versions -> bit-identical results.

    Turns off cuDNN autotuning (benchmark picks kernels by timing, which varies run to run), forces
    deterministic cuDNN and cuBLAS kernels (CUBLAS_WORKSPACE_CONFIG must be set before the first CUDA
    call; scripts/common.sh and the CLI both set it), and enables torch's deterministic mode. Any op
    without a deterministic GPU kernel then warns (warn_only), and the warning goes to the run log.
    The model code avoids those ops (see models.encoders.GlobalAvgPool and e5_pibisa.upsample_matrix).
    """
    on = deterministic_requested() if on is None else bool(on)
    if on:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
        torch.backends.cudnn.benchmark = not on
        torch.backends.cudnn.deterministic = on
        torch.use_deterministic_algorithms(on, warn_only=True)
    except ImportError:
        pass
    return determinism_state()


def is_deterministic() -> bool:
    try:
        import torch
        return bool(torch.are_deterministic_algorithms_enabled())
    except ImportError:
        return False


def determinism_state() -> dict:
    st = {"QBC_DETERMINISTIC": os.environ.get("QBC_DETERMINISTIC"),
          "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
          "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")}
    try:
        import torch
        st.update({"deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
                   "deterministic_warn_only": bool(torch.is_deterministic_algorithms_warn_only_enabled()),
                   "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                   "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                   "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                   "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)})
    except ImportError:
        pass
    return st


def seed_everything(seed: int, deterministic: bool | None = None):
    """Seed python, numpy and torch (CPU and every GPU); deterministic=None follows QBC_DETERMINISTIC."""
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    apply_determinism(deterministic)


def rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state()}
    try:
        import torch
        st["torch"] = torch.get_rng_state()
        st["cuda"] = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    except ImportError:
        pass
    return st


def set_rng_state(st: dict):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    try:
        import torch
        if "torch" in st:
            torch.set_rng_state(st["torch"])
        if st.get("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda"])
    except ImportError:
        pass


# ----------------------------------------------------------------------------- run units
def work_root() -> Path:
    root = os.environ.get("QBC_WORK")
    if not root:
        root = str(Path(__file__).resolve().parents[2] / "work")
    return ensure_dir(root)


class Unit:
    """One resumable unit of work: runs/<experiment>/<name>__<hash>/.

    config.json is written once. DONE.json marks completion. attempts/<stamp>/ holds the
    argv, environment and log of each invocation.
    """

    def __init__(self, experiment: str, name: str, cfg: dict, root: str | Path | None = None):
        self.cfg = cfg
        self.hash = config_hash(cfg)
        base = Path(root) if root else work_root() / "runs"
        self.dir = ensure_dir(base / experiment / f"{name}__{self.hash}")
        cpath = self.dir / "config.json"
        if cpath.exists():
            old = read_json(cpath)
            if json.loads(dumps(cfg)) != old:
                raise RuntimeError(f"config.json in {self.dir} differs from the requested config "
                                   f"although the hash matches; refusing to continue")
        else:
            write_json_new(cpath, cfg)
        self.attempt = None
        self.attempt_dir = None

    @property
    def done(self) -> bool:
        return (self.dir / "DONE.json").exists()

    def mark_done(self, info: dict | None = None):
        write_json_new(self.dir / "DONE.json", {"time": time.time(), "attempt": self.attempt, **(info or {})})

    @contextmanager
    def attempt_ctx(self):
        self.attempt = stamp()
        self.attempt_dir = ensure_dir(self.dir / "attempts" / self.attempt)
        write_json_new(self.attempt_dir / "env.json", env_snapshot())
        handler = logging.FileHandler(self.attempt_dir / "log.txt", mode="a")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root = logging.getLogger()
        root.addHandler(handler)
        t0 = time.time()
        status = "crashed"
        try:
            yield self
            status = "finished"
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        finally:
            with open(self.attempt_dir / "status.jsonl", "a") as f:
                f.write(json.dumps({"status": status, "seconds": time.time() - t0, "end": time.time()}) + "\n")
            root.removeHandler(handler)
            handler.close()

    def path(self, *parts) -> Path:
        p = self.dir.joinpath(*parts)
        ensure_dir(p.parent)
        return p


# ----------------------------------------------------------------------------- keep going past one failure
_FAILURES: list[dict] = []


def strict() -> bool:
    """QBC_STRICT=1 makes keep_going re-raise (tests and debugging)."""
    return os.environ.get("QBC_STRICT", "0") == "1"


@contextmanager
def keep_going(what: str, **info):
    """Run one unit of work (a dataset, an encoder, a training run). If it raises, log the error with its
    traceback, record it, free GPU memory and carry on with the next unit, so one bad unit never stops
    an overnight run. Ctrl+C still stops everything. Each failure is also appended to
    <work>/logs/failures.jsonl; `qbc failures` lists them and the command returns non-zero."""
    try:
        yield
    except KeyboardInterrupt:
        raise
    except Exception as e:  # noqa: BLE001
        if strict():
            raise
        _LOG.exception("FAILED: %s. Recorded; continuing with the rest. Re-running the same command retries "
                       "it (finished work is skipped).", what)
        rec = {"time": stamp(), "unix": time.time(), "what": what, "error_type": type(e).__name__,
               "error": str(e)[:2000], "argv": sys.argv, **info}
        _FAILURES.append(rec)
        try:
            p = ensure_dir(work_root() / "logs") / "failures.jsonl"
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except OSError:
            pass
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def failures() -> list[dict]:
    """Failures recorded by keep_going in this process."""
    return list(_FAILURES)


def reset_failures():
    _FAILURES.clear()


def setup_logging(level=logging.INFO):
    root = logging.getLogger()
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in root.handlers):
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(h)
    root.setLevel(level)
    logging.captureWarnings(True)  # warnings (e.g. a non-deterministic GPU op) reach the console and run logs


def iter_done_units(experiment: str, root: str | Path | None = None) -> Iterable[Path]:
    base = Path(root) if root else work_root() / "runs"
    d = base / experiment
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if (p / "DONE.json").exists())
