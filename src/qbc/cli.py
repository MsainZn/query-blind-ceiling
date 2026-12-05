"""Command line: uv run qbc <command> [--config X.yaml] [--set key=value ...] [--datasets a b]."""
from __future__ import annotations

import argparse
import json
import logging
import sys

from . import safeio
from .config import apply_overrides, datasets_config, load_yaml

LOG = logging.getLogger("qbc")
ALL_DATASETS = ["isic2019", "breakhis", "cbis_ddsm", "rfmid", "vindr_cxr", "chexpert", "padchest"]


def _exp_cfg(args, default_name):
    cfg = load_yaml(args.config or f"{default_name}.yaml")
    cfg = apply_overrides(cfg, args.set)
    if getattr(args, "datasets", None):
        cfg["datasets"] = args.datasets
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qbc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download-data", "prepare", "download-weights", "e0", "e1", "e2-extract", "e2-eval", "e2-summary",
                 "e2b", "e3", "e3-analyze", "beta-cf", "e4", "e5", "e6", "e6-permutation", "e6-bootstrap", "e7",
                 "status", "env", "preflight", "failures"):
        p = sub.add_parser(name)
        p.add_argument("--config", default=None)
        p.add_argument("--set", action="append", default=[], help="override, e.g. --set epochs=5")
        p.add_argument("--dset", action="append", default=[], help="override in datasets.yaml, e.g. --dset chexpert.options.n_images=5000")
        p.add_argument("--datasets", nargs="*", default=None)
        p.add_argument("--encoders", nargs="*", default=None)
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--since", default=None, help="failures: only those recorded at or after this UTC stamp")
    args = ap.parse_args(argv)
    safeio.setup_logging()
    det = safeio.apply_determinism()  # before any CUDA call; QBC_DETERMINISTIC=0 turns it off
    LOG.info("determinism: %s", det)
    work = safeio.work_root()
    dsets = datasets_config(args.dset)
    cmd = args.cmd
    if cmd == "env":
        print(json.dumps(safeio.env_snapshot(), indent=2, default=str))
        return 0
    if cmd == "download-data":
        from .data.registry import download_many
        names = args.datasets or ALL_DATASETS + ["nih14", "nih_google2019"]
        res = download_many(names, dsets, work)
        bad = [r for r in res if not r.get("ok")]
        for r in res:
            print(f"{r['dataset']:16s} {'OK' if r.get('ok') else 'NOT DONE: ' + r.get('error', '')[:300]}")
        return 0 if not bad else 3
    if cmd == "prepare":
        from .data.prepare import prepare
        names = args.datasets or ALL_DATASETS + ["nih14", "nih_google2019"]
        status = 0
        for n in names:
            try:
                prepare(n, dsets[n], work, args.workers)
                print(f"{n:16s} prepared")
            except Exception as e:
                LOG.exception("prepare %s failed", n)
                print(f"{n:16s} NOT PREPARED: {e}")
                status = 3
        return status
    if cmd == "download-weights":
        from .models.weights import download_weights
        from .models.encoders import ENCODERS
        rep = download_weights(args.encoders or ENCODERS, work)
        for k, v in rep["encoders"].items():
            print(f"{k:16s} {'OK' if v.get('ok') else 'FAILED: ' + v.get('error', '')[:300]}")
        return 0 if all(v.get("ok") for k, v in rep["encoders"].items() if k != "xrv_densenet") else 3
    if cmd == "status":
        return status_report(work)
    if cmd == "preflight":
        from .preflight import run as preflight
        return preflight(work, dsets, ALL_DATASETS + ["nih14", "nih_google2019"])
    if cmd == "failures":
        return failures_report(work, args.since)
    mod = {"e0": ("e0_ceilings", "e0", "run"), "e1": ("e1_query_blind", "e1", "run"),
           "e2-extract": ("e2_extract", "e2", "run"), "e2-eval": ("e2_evaluate", "e2", "run"),
           "e2-summary": ("e2_evaluate", "e2", "summarize"), "e2b": ("e2b_debias", "e2b", "run"),
           "e3": ("e3_train", "e3", "run"), "e3-analyze": ("e3_analyze", "e3", "run"),
           "beta-cf": ("beta_cf", "beta_cf", "run"),
           "e4": ("e4_regret", "e4", "run"), "e5": ("e5_pibisa", "e5", "run"),
           "e6": ("e6_checks", "e6", "run"), "e6-permutation": ("e6_checks", "e6", "run_permutation"),
           "e6-bootstrap": ("e6_checks", "e6", "run_bootstrap"), "e7": ("e7_review", "e7", "run")}[cmd]
    import importlib
    m = importlib.import_module(f"qbc.experiments.{mod[0]}")
    cfg = _exp_cfg(args, mod[1])
    if args.encoders:
        cfg["encoders"] = args.encoders
    getattr(m, mod[2])(cfg, dsets)
    return report_failures(cmd)


def report_failures(cmd: str) -> int:
    """Units that failed in this command were logged and skipped; list them and return 3 (0 if none)."""
    fails = safeio.failures()
    if not fails:
        return 0
    print(f"\n######## {cmd}: {len(fails)} unit(s) FAILED and were skipped; everything else finished:")
    for f in fails:
        print(f"   - {f['what']}: {f['error_type']}: {f['error'][:300]}")
    print("   Full tracebacks are in this log. Fix the cause and re-run the same command: finished work is skipped.")
    return 3


def failures_report(work, since: str | None) -> int:
    p = work / "logs" / "failures.jsonl"
    rows = safeio.read_jsonl(p) if p.exists() else []
    rows = [r for r in rows if since is None or r.get("time", "") >= since]
    if not rows:
        print("no failures recorded" + (f" since {since}" if since else ""))
        return 0
    print(f"{len(rows)} failure(s) recorded" + (f" since {since}" if since else "") + f" ({p}):")
    for r in rows:
        print(f"   {r.get('time', '')[:16]}  {r.get('what')}: {r.get('error_type')}: {str(r.get('error'))[:300]}")
    return 3


def status_report(work) -> int:
    runs = work / "runs"
    print(f"work dir: {work}")
    for exp in sorted(p.name for p in runs.iterdir()) if runs.exists() else []:
        units = [u for u in (runs / exp).iterdir() if u.is_dir()]
        done = sum((u / "DONE.json").exists() for u in units)
        print(f"{exp:12s} {done:4d} done / {len(units):4d} started")
        for u in sorted(units):
            if not (u / "DONE.json").exists():
                print(f"    unfinished: {u.name}")
    prep = work / "prepared"
    for d in sorted(prep.glob("*/*")) if prep.exists() else []:
        print(f"prepared {d.parent.name:14s} {'DONE' if (d / 'DONE.json').exists() else 'partial'}  {d.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
