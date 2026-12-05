"""YAML configs with dotted command-line overrides (--set a.b=value, value parsed as YAML)."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

CODE_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = CODE_ROOT / "configs"


def load_yaml(path) -> dict:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = CONFIG_DIR / p
    with open(p) as f:
        return yaml.safe_load(f) or {}


def apply_overrides(cfg: dict, sets: list[str] | None) -> dict:
    cfg = copy.deepcopy(cfg)
    for s in sets or []:
        if "=" not in s:
            raise ValueError(f"--set expects key=value, got {s!r}")
        key, val = s.split("=", 1)
        node = cfg
        parts = key.split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def datasets_config(sets=None) -> dict:
    cfg = apply_overrides(load_yaml(CONFIG_DIR / "datasets.yaml"), sets)
    n = os.environ.get("QBC_SMOKE_N")  # scripts/smoke.sh: every dataset becomes a small random subset
    if n:
        for d in cfg.values():
            if isinstance(d, dict) and "rules" in d:  # datasets only
                d["smoke_n"] = int(n)
    return cfg
