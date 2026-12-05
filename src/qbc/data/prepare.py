"""Turn raw downloads into a versioned prepared dataset.

prepared/<name>/<name>__<hash>/
  manifest.csv          idx, image_id, split, group_id, cache_relpath, src_path, metadata columns
  labels.npy            (N,) int64 class ids (single) or (N, L) int8 findings (multi)
  label_names.json
  macro_groups.npy      (N,) int64 group id used for macro query weights (optional)
  macro_group_names.json
  meta.json             task, counts, prevalences, options, layout checks
  images/               resized JPEG cache (skipped when label-only)
  cache_failures.json   images that could not be decoded (excluded from the manifest)
  DONE.json
Re-running is safe: finished versions are skipped; the image cache resumes file by file.
"""
from __future__ import annotations

import ast
import gzip
import logging
import os
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .. import safeio
from .images import build_cache

LOG = logging.getLogger("qbc.prepare")


@dataclass
class Built:
    task: str
    df: pd.DataFrame                    # image_id, src_path, group_id, split (or None), meta...
    labels: np.ndarray
    label_names: list
    macro_group: np.ndarray | None = None
    macro_group_names: list | None = None
    has_images: bool = True
    notes: dict = field(default_factory=dict)


class LayoutError(RuntimeError):
    pass


def _rglob(root: Path, pattern: str) -> list[Path]:
    return sorted(p for p in root.rglob(pattern) if not p.name.startswith(".inflight."))


def _find_one(root: Path, pattern: str, what: str) -> Path:
    hits = _rglob(root, pattern)
    if not hits:
        raise LayoutError(f"{what}: no file matching {pattern!r} under {root}. "
                          f"Check the download, or point the loader at the right folder.")
    hits.sort(key=lambda p: (len(p.parts), str(p)))
    if len(hits) > 1:
        LOG.warning("%s: %d files match %s; using %s", what, len(hits), pattern, hits[0])
    return hits[0]


def xrv_label_file(raw_root: Path, name: str) -> Path:
    d = raw_root / "_xrv_labels"
    hits = _rglob(d, name) if d.exists() else []
    if not hits:
        raise LayoutError(f"label file {name} not found under {d}; run scripts/02_download_data.sh first")
    return hits[0]


# ----------------------------------------------------------------------------- splits
def group_splits(groups: np.ndarray, fractions=(0.7, 0.1, 0.2), seed=0) -> np.ndarray:
    """Assign whole groups (patients / lesions) to train/val/test by image count."""
    groups = np.asarray(groups).astype(str)
    uniq, counts = np.unique(groups, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    total = counts.sum()
    cuts = np.cumsum(fractions)[:-1] * total
    split_of = {}
    acc = 0
    for j in order:
        s = "train" if acc < cuts[0] else ("val" if acc < cuts[1] else "test")
        split_of[uniq[j]] = s
        acc += counts[j]
    return np.array([split_of[g] for g in groups])


def carve_val(df: pd.DataFrame, frac: float, seed: int) -> pd.Series:
    """Move a group-level fraction of the official train split to val."""
    split = df["split"].copy()
    tr = df.index[split == "train"]
    g = df.loc[tr, "group_id"].astype(str).values
    uniq = np.unique(g)
    rng = np.random.default_rng(seed)
    pick = set(rng.choice(uniq, size=max(1, int(round(frac * len(uniq)))), replace=False))
    split.loc[tr[np.isin(g, list(pick))]] = "val"
    return split


# ----------------------------------------------------------------------------- builders
ISIC_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def build_isic2019(raw: Path, cfg: dict) -> Built:
    gt = pd.read_csv(_find_one(raw, "ISIC_2019_Training_GroundTruth.csv", "ISIC ground truth"))
    md = pd.read_csv(_find_one(raw, "ISIC_2019_Training_Metadata.csv", "ISIC metadata"))
    img_dir = _find_one(raw, "ISIC_2019_Training_Input", "ISIC image folder")
    df = gt.merge(md, on="image", how="left")
    y = df[ISIC_CLASSES].values.argmax(1)
    if "UNK" in df and df["UNK"].sum() > 0:
        LOG.warning("ISIC: %d rows marked UNK are dropped", int(df["UNK"].sum()))
    keep = df[ISIC_CLASSES].values.sum(1) == 1
    df, y = df[keep].reset_index(drop=True), y[keep]
    out = pd.DataFrame({"image_id": df["image"], "src_path": [str(img_dir / f"{i}.jpg") for i in df["image"]],
                        "group_id": df["lesion_id"].fillna(df["image"]).astype(str), "split": None,
                        "age_approx": df.get("age_approx"), "site": df.get("anatom_site_general"),
                        "sex": df.get("sex")})
    return Built("single", out, y.astype(np.int64), ISIC_CLASSES)


BREAKHIS_RE = re.compile(r"SOB_(?P<bm>[BM])_(?P<type>[A-Z]+)-(?P<year>\d+)-(?P<pid>[0-9A-Za-z]+)-(?P<mag>\d+)-(?P<seq>\d+)\.png$")
BREAKHIS_TYPES = {"A": "adenosis", "F": "fibroadenoma", "PT": "phyllodes_tumor", "TA": "tubular_adenoma",
                  "DC": "ductal_carcinoma", "LC": "lobular_carcinoma", "MC": "mucinous_carcinoma",
                  "PC": "papillary_carcinoma"}


def build_breakhis(raw: Path, cfg: dict) -> Built:
    files = _rglob(raw, "SOB_*.png")
    rows, seen, dup = [], set(), 0
    for p in files:
        m = BREAKHIS_RE.search(p.name)
        if not m:
            continue
        if p.name in seen:  # some mirrors contain the tree twice
            dup += 1
            continue
        seen.add(p.name)
        rows.append({"image_id": p.stem, "src_path": str(p), "group_id": f"{m['year']}-{m['pid']}",
                     "type": m["type"], "malignant": int(m["bm"] == "M"), "magnification": int(m["mag"])})
    if not rows:
        raise LayoutError(f"BreakHis: no files named SOB_*.png under {raw}")
    df = pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)
    mag = str((cfg.get("options") or {}).get("magnification", "all"))
    if mag != "all":
        df = df[df.magnification == int(mag)].reset_index(drop=True)
    names = list(BREAKHIS_TYPES)
    unknown = set(df["type"]) - set(names)
    if unknown:
        raise LayoutError(f"BreakHis: unknown tumour codes {unknown}")
    y = df["type"].map({k: i for i, k in enumerate(names)}).values
    if mag == "all" and len(df) != 7909:
        LOG.warning("BreakHis: found %d images (paper: 7,909)", len(df))
    df["split"] = None
    return Built("single", df, y.astype(np.int64), [BREAKHIS_TYPES[k] for k in names],
                 notes={"duplicates_skipped": dup})


def _tokens(v) -> list[str]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    s = str(v).strip()
    if not s or s.upper() in ("N/A", "NAN", "NONE"):
        return []
    return [t for t in s.split("-") if t]


def build_cbis_ddsm(raw: Path, cfg: dict) -> Built:
    info_path = _find_one(raw, "dicom_info.csv", "CBIS-DDSM dicom_info.csv")
    csv_dir = info_path.parent
    info = pd.read_csv(info_path)
    if "image_path" not in info or "SeriesDescription" not in info:
        raise LayoutError(f"{info_path} lacks image_path / SeriesDescription columns: {list(info.columns)[:20]}")
    jpeg_root = _find_one(raw, "jpeg", "CBIS-DDSM jpeg folder")
    by_uid: dict[str, dict[str, str]] = {}
    for ipath, desc in zip(info["image_path"], info["SeriesDescription"]):
        parts = str(ipath).split("/")
        if len(parts) < 2:
            continue
        uid, fname = parts[-2], parts[-1]
        by_uid.setdefault(uid, {})[str(desc).strip().lower()] = str(jpeg_root / uid / fname)
    unit = (cfg.get("options") or {}).get("unit", "crop")
    want = "cropped images" if unit == "crop" else "full mammogram images"
    col = "cropped image file path" if unit == "crop" else "image file path"
    rows, missing = [], 0
    for csv_name in sorted(os.listdir(csv_dir)):
        if not (csv_name.endswith(".csv") and "case_description" in csv_name):
            continue
        d = pd.read_csv(csv_dir / csv_name)
        abn = "mass" if csv_name.startswith("mass") else "calc"
        split = "test" if "_test_" in csv_name else "train"
        for _, r in d.iterrows():
            parts = str(r[col]).strip().split("/")
            uid = parts[2] if len(parts) >= 4 else parts[-2]
            path = by_uid.get(uid, {}).get(want)
            if path is None:
                missing += 1
                continue
            toks = [f"type:{abn}", f"pathology:{str(r['pathology']).strip()}"]
            if abn == "mass":
                toks += [f"shape:{t}" for t in _tokens(r.get("mass shape"))]
                toks += [f"margins:{t}" for t in _tokens(r.get("mass margins"))]
            else:
                toks += [f"calc_type:{t}" for t in _tokens(r.get("calc type"))]
                toks += [f"calc_dist:{t}" for t in _tokens(r.get("calc distribution"))]
            case = f"{r['patient_id']}_{r['left or right breast']}_{r['image view']}"
            rows.append({"image_id": f"{abn}_{split}_{case}_{r['abnormality id']}" if unit == "crop" else f"{case}",
                         "src_path": path, "group_id": str(r["patient_id"]), "split": split, "tokens": toks,
                         "abnormality": abn, "pathology": str(r["pathology"]).strip(),
                         "assessment": r.get("assessment"), "subtlety": r.get("subtlety"),
                         "density": r.get("breast density", r.get("breast_density")), "view": r["image view"],
                         "side": r["left or right breast"]})
    total = len(rows) + missing
    if total == 0:
        raise LayoutError(f"CBIS-DDSM: no *case_description*.csv files in {csv_dir}")
    if missing / total > 0.02:
        raise LayoutError(f"CBIS-DDSM: {missing} of {total} rows have no '{want}' JPEG in dicom_info.csv; "
                          f"the layout differs from the expected awsaf49 Kaggle version")
    df = pd.DataFrame(rows)
    if unit == "full":  # several abnormalities per mammogram: union of their tokens
        agg = df.groupby("image_id").agg({"src_path": "first", "group_id": "first", "split": "first",
                                          "tokens": lambda s: sorted(set(t for x in s for t in x)),
                                          "abnormality": lambda s: "|".join(sorted(set(s))),
                                          "pathology": lambda s: "MALIGNANT" if "MALIGNANT" in set(s) else sorted(set(s))[0],
                                          "view": "first", "side": "first"}).reset_index()
        df = agg
    df = df.drop_duplicates("image_id").sort_values("image_id").reset_index(drop=True)
    vocab = sorted({t for ts in df["tokens"] for t in ts})
    idx = {t: i for i, t in enumerate(vocab)}
    Y = np.zeros((len(df), len(vocab)), dtype=np.int8)
    for i, ts in enumerate(df["tokens"]):
        for t in ts:
            Y[i, idx[t]] = 1
    grp = (df["abnormality"].astype(str) + "|" + df["pathology"].astype(str)).values
    gnames = sorted(set(grp))
    g = np.array([gnames.index(x) for x in grp], dtype=np.int64)
    df["tokens"] = df["tokens"].apply(lambda ts: "|".join(ts))
    sc = cfg.get("split") or {}
    if sc.get("kind", "official") == "official":
        df["split"] = carve_val(df, sc.get("val_fraction", 0.125), sc.get("seed", 0)).values
        tr_p = set(df.group_id[df.split != "test"])
        te_p = set(df.group_id[df.split == "test"])
        overlap = len(tr_p & te_p)
    else:
        df["split"] = None
        overlap = 0
    return Built("multi", df, Y, vocab, g, gnames,
                 notes={"rows_without_image": missing, "patients_in_both_train_and_test": overlap, "unit": unit})


def build_rfmid(raw: Path, cfg: dict) -> Built:
    label_files = _rglob(raw, "*Labels*.csv")
    if not label_files:
        raise LayoutError(f"RFMiD: no *Labels*.csv under {raw}")
    split_words = {"train": "train", "valid": "val", "test": "test"}
    frames = []
    for lf in label_files:
        low = lf.name.lower()
        split = next((v for k, v in split_words.items() if k in low), None)
        if split is None:
            continue
        d = pd.read_csv(lf)
        d["split"] = split
        d["_csv"] = str(lf)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    label_cols = [c for c in df.columns if c not in ("ID", "Disease_Risk", "split", "_csv")]
    df[label_cols] = df[label_cols].fillna(0)
    # locate the image folder of each split: the folder holding the most <ID>.png files of that split
    pngs = _rglob(raw, "*.png") + _rglob(raw, "*.jpg") + _rglob(raw, "*.tif")
    by_dir: dict[Path, set] = {}
    for p in pngs:
        by_dir.setdefault(p.parent, set()).add(p.stem)
    paths = []
    for split, d in df.groupby("split", sort=False):
        ids = set(d["ID"].astype(str))
        names = {"train": "train", "val": "valid", "test": "test"}[split]
        rel = {k: str(k.relative_to(raw)).lower().replace("evaluation", "valid") for k in by_dir}
        cands = [(len(ids & s), str(k), k) for k, s in by_dir.items() if names in rel[k]]
        if not cands:
            cands = [(len(ids & s), str(k), k) for k, s in by_dir.items()]
        best = max(cands, key=lambda t: (t[0], t[1]))[2]
        ext = {p.stem: p for p in pngs if p.parent == best}
        for i in d.index:
            pid = str(df.at[i, "ID"])
            paths.append((i, str(ext[pid]) if pid in ext else None))
    pmap = dict(paths)
    df["src_path"] = [pmap.get(i) for i in df.index]
    miss = df["src_path"].isna().sum()
    if miss / len(df) > 0.01:
        raise LayoutError(f"RFMiD: {miss} of {len(df)} labelled images not found next to their label files")
    df = df[df["src_path"].notna()].reset_index(drop=True)
    out = pd.DataFrame({"image_id": df["split"] + "_" + df["ID"].astype(str), "src_path": df["src_path"],
                        "group_id": df["split"] + "_" + df["ID"].astype(str), "split": df["split"],
                        "disease_risk": df.get("Disease_Risk")})
    Y = (df[label_cols].values > 0).astype(np.int8)
    return Built("multi", out, Y, label_cols, notes={"missing_images": int(miss)})


def _vindr_votes(label_csv: Path, min_votes: int):
    v = pd.read_csv(label_csv)
    names = (v[v.class_id != 14].drop_duplicates("class_id").sort_values("class_id")[["class_id", "class_name"]])
    ids = v.image_id.unique()
    f = v[v.class_id != 14].drop_duplicates(["image_id", "class_id", "rad_id"])
    votes = f.groupby(["image_id", "class_id"]).rad_id.nunique().unstack(fill_value=0)
    votes = votes.reindex(index=ids, columns=names.class_id.values, fill_value=0)
    return ids, (votes.values >= min_votes).astype(np.int8), list(names.class_name.values), votes.values


def build_vindr_cxr(raw: Path, cfg: dict) -> Built:
    opts = cfg.get("options") or {}
    lab = xrv_label_file(raw.parent, "vinbigdata-train.csv*")
    ids, Y, names, votes = _vindr_votes(lab, int(opts.get("min_votes", 2)))
    imgs = {p.stem: p for p in _rglob(raw, "*.png")}
    if not imgs:
        imgs = {p.stem: p for p in _rglob(raw, "*.dicom") + _rglob(raw, "*.dcm")}
    found = np.array([i in imgs for i in ids])
    if found.mean() < 0.99:
        raise LayoutError(f"VinDr-CXR: only {found.sum()} of {len(ids)} labelled images found under {raw}")
    ids, Y = ids[found], Y[found]
    df = pd.DataFrame({"image_id": ids, "src_path": [str(imgs[i]) for i in ids], "group_id": ids, "split": None})
    return Built("multi", df, Y, names, notes={"label_file": str(lab), "min_votes": opts.get("min_votes", 2)})


CHEXPERT_OBS = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema",
                "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
                "Fracture", "Support Devices"]


def _sample_by_patient(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pats = df["group_id"].unique()
    pats = pats[rng.permutation(len(pats))]
    cnt = df.groupby("group_id").size()
    acc, keep = 0, []
    for p in pats:
        if acc >= n:
            break
        keep.append(p)
        acc += cnt[p]
    return df[df["group_id"].isin(set(keep))].reset_index(drop=True)


def build_chexpert(raw: Path, cfg: dict) -> Built:
    opts = cfg.get("options") or {}
    tr = _find_one(raw, "train.csv", "CheXpert train.csv")
    d = pd.read_csv(tr)
    if "Path" not in d:
        raise LayoutError(f"{tr} has no Path column")
    if opts.get("frontal_only", True):
        d = d[d["Frontal/Lateral"] == "Frontal"]
    d = d.copy()
    d["group_id"] = d["Path"].str.extract(r"(patient\d+)")[0]
    d["image_id"] = d["Path"].str.replace("/", "__").str.replace(".jpg", "", regex=False)
    # Path values start with CheXpert-v1.0-small/. The Stanford zip keeps that folder (train.csv sits inside
    # it); some Kaggle mirrors unpack train.csv and train/ at the top level. Probe both layouts.
    flat = d["Path"].str.replace(r"^CheXpert-v1\.0(-small)?/", "", regex=True)
    layouts = {"nested": (tr.parent.parent, d["Path"]), "flat": (tr.parent, flat)}
    probe = d.index[:50]
    hits = {k: sum((b / p).exists() for p in s.loc[probe]) for k, (b, s) in layouts.items()}
    best = max(hits, key=hits.get)
    if hits[best] == 0:
        raise LayoutError(f"CheXpert: none of the first {len(probe)} images of {tr} exist under {tr.parent.parent} "
                          f"or {tr.parent}")
    base, rel = layouts[best]
    LOG.info("CheXpert: %s layout (%d of %d probe images found under %s)", best, hits[best], len(probe), base)
    d["src_path"] = [str(base / p) for p in rel]
    d = _sample_by_patient(d.sort_values("Path"), int(opts.get("n_images", 20000)), int(opts.get("seed", 0)))
    vals = d[CHEXPERT_OBS].fillna(0).values
    unc = opts.get("uncertain", "zero")
    Y = ((vals == 1) | ((vals == -1) & (unc == "one"))).astype(np.int8)
    out = pd.DataFrame({"image_id": d["image_id"], "src_path": d["src_path"], "group_id": d["group_id"],
                        "split": None, "sex": d.get("Sex"), "age": d.get("Age"), "ap_pa": d.get("AP/PA")})
    return Built("multi", out, Y, CHEXPERT_OBS, notes={"label_file": str(tr), "uncertain": unc})


PADCHEST_DROP = {"normal", "exclude", "suboptimal study", "unchanged", ""}


def build_padchest(raw: Path, cfg: dict) -> Built:
    opts = cfg.get("options") or {}
    lab = xrv_label_file(raw.parent, "PADCHEST_chest_x_ray_images_labels_160K*.csv*")
    pc = pd.read_csv(lab, low_memory=False)
    pc = pc[pc.Projection.isin(opts.get("projections", ["PA", "AP", "AP_horizontal"])) & pc.Labels.notna()].copy()
    img_dir = os.environ.get((cfg.get("source") or {}).get("image_dir_env", "PADCHEST_IMAGE_DIR"))
    has_images = bool(img_dir) and Path(img_dir).exists()
    if has_images:
        files = {p.name: p for p in _rglob(Path(img_dir), "*.png")}
        pc = pc[pc.ImageID.isin(files)].copy()
        LOG.info("PadChest: %d labelled images found in %s", len(pc), img_dir)
    pc["group_id"] = pc["PatientID"].astype(str)
    pc["image_id"] = pc["ImageID"].str.replace(".png", "", regex=False)
    pc["src_path"] = [str(files[i]) for i in pc.ImageID] if has_images else None
    pc = _sample_by_patient(pc.sort_values("ImageID"), int(opts.get("n_images", 20000)), int(opts.get("seed", 0)))
    sets = [{t.strip().lower() for t in ast.literal_eval(s)} - PADCHEST_DROP for s in pc.Labels]
    cnt = pd.Series([t for s in sets for t in s]).value_counts()
    vocab = sorted(cnt[cnt >= int(opts.get("min_term_count", 1))].index)
    idx = {t: i for i, t in enumerate(vocab)}
    Y = np.zeros((len(sets), len(vocab)), dtype=np.int8)
    for i, s in enumerate(sets):
        for t in s:
            if t in idx:
                Y[i, idx[t]] = 1
    out = pd.DataFrame({"image_id": pc["image_id"], "src_path": pc["src_path"], "group_id": pc["group_id"],
                        "split": None, "projection": pc["Projection"]})
    return Built("multi", out, Y, vocab, has_images=has_images, notes={"label_file": str(lab)})


def build_nih14(raw: Path, cfg: dict) -> Built:
    opts = cfg.get("options") or {}
    lab = xrv_label_file(raw.parent, "Data_Entry_2017_v2020.csv*")
    d = pd.read_csv(lab)
    d["group_id"] = d["Patient ID"].astype(str)
    d["image_id"] = d["Image Index"]
    d["src_path"] = None
    d = _sample_by_patient(d.sort_values("image_id"), int(opts.get("n_images", 20000)), int(opts.get("seed", 0)))
    labs = sorted({l for s in d["Finding Labels"] for l in s.split("|")} - {"No Finding"})
    Y = np.array([[l in s.split("|") for l in labs] for s in d["Finding Labels"]], dtype=np.int8)
    return Built("multi", d[["image_id", "src_path", "group_id"]].assign(split=None), Y, labs, has_images=False)


def build_nih_google2019(raw: Path, cfg: dict) -> Built:
    lab = xrv_label_file(raw.parent, "google2019_nih-chest-xray-labels.csv*")
    g = pd.read_csv(lab)
    cols = ["Fracture", "Pneumothorax", "Airspace opacity", "Nodule or mass"]
    Y = (g[cols] == "YES").values.astype(np.int8)
    pid = g["Patient ID"].astype(str) if "Patient ID" in g else g["Image Index"]
    df = pd.DataFrame({"image_id": g["Image Index"], "src_path": None, "group_id": pid, "split": None})
    return Built("multi", df, Y, cols, has_images=False)


BUILDERS = {"isic2019": build_isic2019, "breakhis": build_breakhis, "cbis_ddsm": build_cbis_ddsm,
            "rfmid": build_rfmid, "vindr_cxr": build_vindr_cxr, "chexpert": build_chexpert,
            "padchest": build_padchest, "nih14": build_nih14, "nih_google2019": build_nih_google2019}


# ----------------------------------------------------------------------------- driver
def prepared_dir(name: str, cfg: dict, work: Path) -> Path:
    keys = {k: cfg.get(k) for k in ("task", "options", "split", "cache", "macro_group", "label_only")}
    keys["source_kind"] = (cfg.get("source") or {}).get("kind")
    keys["padchest_images"] = bool(os.environ.get("PADCHEST_IMAGE_DIR")) if name == "padchest" else None
    if cfg.get("smoke_n"):  # only set by the smoke test, so normal hashes are unchanged
        keys["smoke_n"] = int(cfg["smoke_n"])
    return work / "prepared" / name / f"{name}__{safeio.config_hash(keys)}"


def prepare(name: str, cfg: dict, work: Path, workers: int = 8) -> Path:
    out = prepared_dir(name, cfg, work)
    if (out / "DONE.json").exists():
        LOG.info("%s: prepared version exists: %s", name, out)
        return out
    raw = Path(os.environ.get("QBC_RAW") or work / "raw") / name  # QBC_RAW: read downloads from another work dir
    if name not in BUILDERS:
        raise KeyError(name)
    if not raw.exists() and not cfg.get("label_only") and (cfg.get("source") or {}).get("kind") != "manual":
        raise LayoutError(f"{name}: raw folder {raw} missing; run scripts/02_download_data.sh {name}")
    safeio.ensure_dir(raw)
    b = BUILDERS[name](raw, cfg)
    df = b.df.reset_index(drop=True)
    sc = cfg.get("split") or {}
    if df["split"].isna().any():
        df["split"] = group_splits(df["group_id"].values, tuple(sc.get("fractions", (0.7, 0.1, 0.2))), int(sc.get("seed", 0)))
    labels_all, mg_all = b.labels, b.macro_group
    n_smoke = int(cfg.get("smoke_n") or 0)
    if n_smoke and len(df) > n_smoke:  # smoke test: a seeded random subset, each split shrunk by the same factor
        rng = np.random.default_rng(0)
        keep = np.zeros(len(df), dtype=bool)
        for _, idx in sorted(df.groupby("split").indices.items()):
            k = min(len(idx), max(8, round(n_smoke * len(idx) / len(df))))
            keep[rng.choice(idx, size=k, replace=False)] = True
        df = df[keep].reset_index(drop=True)
        labels_all = labels_all[keep]
        mg_all = mg_all[keep] if mg_all is not None else None
        LOG.info("%s: smoke subset of %d images", name, len(df))
    has_images = b.has_images and not cfg.get("label_only", False)
    safeio.ensure_dir(out)
    failures = {}
    if has_images:
        missing = [p for p in df["src_path"] if p is None or not Path(p).exists()]
        if missing:
            raise LayoutError(f"{name}: {len(missing)} source images do not exist, e.g. {missing[:3]}")
        cc = cfg.get("cache") or {}
        rel = [f"images/{re.sub(r'[^A-Za-z0-9_.-]', '_', str(i))}.jpg" for i in df["image_id"]]
        if len(set(rel)) != len(rel):
            raise LayoutError(f"{name}: image ids are not unique after sanitising")
        jobs = [(src, str(out / r), int(cc.get("max_side", 512)), bool(cc.get("gray", False)), int(cc.get("quality", 95)))
                for src, r in zip(df["src_path"], rel)]
        failures = build_cache(jobs, workers)
        df["cache_relpath"] = rel
        if failures:
            LOG.error("%s: %d images failed to decode; they are excluded (see cache_failures.json)", name, len(failures))
            if not (out / "cache_failures.json").exists():
                safeio.write_json_new(out / "cache_failures.json", failures)
            bad = {str(Path(k).relative_to(out)) for k in failures}
            keep = ~df["cache_relpath"].isin(bad)
            df, labels = df[keep].reset_index(drop=True), labels_all[keep.values]
            mg = mg_all[keep.values] if mg_all is not None else None
        else:
            labels, mg = labels_all, mg_all
    else:
        df["cache_relpath"] = ""
        labels, mg = labels_all, mg_all
    df.insert(0, "idx", np.arange(len(df)))
    if not (out / "manifest.csv").exists():
        safeio.write_text_new(out / "manifest.csv", df.to_csv(index=False))
        safeio.save_npy_new(out / "labels.npy", labels)
        safeio.write_json_new(out / "label_names.json", list(b.label_names))
        if mg is not None:
            safeio.save_npy_new(out / "macro_groups.npy", mg)
            safeio.write_json_new(out / "macro_group_names.json", list(b.macro_group_names))
    counts = df["split"].value_counts().to_dict()
    prev = (np.bincount(labels, minlength=len(b.label_names)) / len(labels)).tolist() if b.task == "single" \
        else labels.mean(0).tolist()
    meta = {"name": name, "task": b.task, "n": len(df), "split_counts": counts, "has_images": has_images,
            "label_names": list(b.label_names), "prevalence": prev, "config": cfg, "notes": b.notes,
            "n_groups": int(df["group_id"].nunique()), "cache_failures": len(failures),
            "normal_share": float((labels.sum(1) == 0).mean()) if b.task == "multi" else None}
    if not (out / "meta.json").exists():
        safeio.write_json_new(out / "meta.json", meta)
    safeio.write_json_new(out / "DONE.json", {"n": len(df)})
    LOG.info("%s: prepared %d images -> %s (%s)", name, len(df), out, counts)
    return out


@dataclass
class Prepared:
    name: str
    dir: Path
    task: str
    manifest: pd.DataFrame
    labels: np.ndarray
    label_names: list
    macro_groups: np.ndarray | None
    macro_group_names: list | None
    meta: dict

    def split_idx(self, split: str) -> np.ndarray:
        return self.manifest.index[self.manifest["split"] == split].values

    def labels_of(self, idx) -> np.ndarray:
        return self.labels[np.asarray(idx)]


def load_prepared(name: str, cfg: dict, work: Path) -> Prepared:
    d = prepared_dir(name, cfg, work)
    if not (d / "DONE.json").exists():
        raise FileNotFoundError(f"{name} is not prepared ({d}); run scripts/03_prepare_data.sh {name}")
    man = pd.read_csv(d / "manifest.csv", keep_default_na=False, na_values=[""], low_memory=False)
    mg = np.load(d / "macro_groups.npy") if (d / "macro_groups.npy").exists() else None
    mgn = safeio.read_json(d / "macro_group_names.json") if (d / "macro_group_names.json").exists() else None
    meta = safeio.read_json(d / "meta.json")
    return Prepared(name, d, meta["task"], man, np.load(d / "labels.npy"), safeio.read_json(d / "label_names.json"),
                    mg, mgn, meta)
