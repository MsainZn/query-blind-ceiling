"""Tiny fake raw downloads that mimic each dataset's expected layout (for tests only)."""
from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PALETTE = np.array([[200, 40, 40], [40, 200, 40], [40, 40, 200], [200, 200, 40], [200, 40, 200],
                    [40, 200, 200], [120, 120, 120], [250, 150, 50]], dtype=np.float32)


def img(path: Path, color_id: int, rng, size=48, mode="RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    base = PALETTE[color_id % len(PALETTE)]
    a = np.clip(base[None, None, :] + rng.normal(0, 25, (size, size, 3)), 0, 255).astype(np.uint8)
    im = Image.fromarray(a, "RGB")
    if mode == "L":
        im = im.convert("L")
    im.save(path)


def fake_isic(raw: Path, n=240, seed=0):
    rng = np.random.default_rng(seed)
    classes = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
    p = np.array([0.18, 0.5, 0.13, 0.04, 0.1, 0.01, 0.01, 0.03])
    p = np.maximum(p, 0.03)
    p /= p.sum()
    y = rng.choice(8, n, p=p)
    ids = [f"ISIC_{i:07d}" for i in range(n)]
    gt = pd.DataFrame(0.0, index=range(n), columns=classes)
    gt[classes] = np.eye(8)[y]
    gt.insert(0, "image", ids)
    gt["UNK"] = 0.0
    raw.mkdir(parents=True, exist_ok=True)
    gt.to_csv(raw / "ISIC_2019_Training_GroundTruth.csv", index=False)
    md = pd.DataFrame({"image": ids, "age_approx": rng.integers(20, 80, n), "anatom_site_general": "torso",
                       "lesion_id": [f"L{i // 2}" if i % 3 else None for i in range(n)], "sex": "male"})
    md.to_csv(raw / "ISIC_2019_Training_Metadata.csv", index=False)
    for i, c in zip(ids, y):
        img(raw / "extracted" / "ISIC_2019_Training_Input" / f"{i}.jpg", c, rng)
    return y


def fake_breakhis(raw: Path, seed=0):
    rng = np.random.default_rng(seed)
    codes = [("B", "A", "adenosis"), ("B", "F", "fibroadenoma"), ("B", "PT", "phyllodes_tumor"),
             ("B", "TA", "tubular_adenoma"), ("M", "DC", "ductal_carcinoma"), ("M", "LC", "lobular_carcinoma"),
             ("M", "MC", "mucinous_carcinoma"), ("M", "PC", "papillary_carcinoma")]
    k = 0
    for ci, (bm, code, folder) in enumerate(codes):
        for pat in range(3 if code != "DC" else 6):
            pid = f"{1000 + 10 * ci + pat}{'AB' if pat % 2 else ''}"
            for mag in (40, 100):
                for seq in range(2):
                    name = f"SOB_{bm}_{code}-14-{pid}-{mag}-{seq + 1:03d}.png"
                    tum = "benign" if bm == "B" else "malignant"
                    p = (raw / "extracted" / "BreaKHis_v1" / "histology_slides" / "breast" / tum / "SOB" / folder /
                         f"SOB_{bm}_{code}_14-{pid}" / f"{mag}X" / name)
                    img(p, ci, rng)
                    k += 1
    return k


def fake_cbis(raw: Path, seed=0):
    rng = np.random.default_rng(seed)
    root = raw / "extracted"
    rows_info = []
    for kind in ("mass", "calc"):
        for split in ("train", "test"):
            n = 30 if split == "train" else 12
            recs = []
            for i in range(n):
                pid = f"P_{rng.integers(0, 40):05d}"
                side, view = rng.choice(["LEFT", "RIGHT"]), rng.choice(["CC", "MLO"])
                path_ = rng.choice(["MALIGNANT", "BENIGN", "BENIGN_WITHOUT_CALLBACK"])
                study, s_full, s_crop = (f"1.3.6.{kind}.{split}.{i}.{t}" for t in ("st", "full", "crop"))
                case = f"{'Mass' if kind == 'mass' else 'Calc'}-{'Training' if split == 'train' else 'Test'}_{pid}_{side}_{view}"
                full_img = f"{case}/{study}/{s_full}/000000.dcm"
                crop_img = f"{case}_1/{study}/{s_crop}/000001.dcm"
                rec = {"patient_id": pid, "left or right breast": side, "image view": view, "abnormality id": 1,
                       "abnormality type": kind, "assessment": 4, "pathology": path_, "subtlety": 3,
                       "image file path": full_img, "cropped image file path": crop_img,
                       "ROI mask file path": crop_img}
                if kind == "mass":
                    rec.update({"breast_density": 2, "mass shape": rng.choice(["OVAL", "IRREGULAR", "LOBULATED-IRREGULAR"]),
                                "mass margins": rng.choice(["CIRCUMSCRIBED", "SPICULATED", "ILL_DEFINED"])})
                else:
                    rec.update({"breast density": 2, "calc type": rng.choice(["PLEOMORPHIC", "AMORPHOUS", "PUNCTATE-PLEOMORPHIC"]),
                                "calc distribution": rng.choice(["CLUSTERED", "SEGMENTAL", "N/A"])})
                recs.append(rec)
                cid = int(path_ == "MALIGNANT") + 2 * int(kind == "calc")
                for uid, desc, fname in ((s_full, "full mammogram images", "1-1.jpg"),
                                         (s_crop, "cropped images", "1-2.jpg"), (s_crop, "ROI mask images", "1-3.jpg")):
                    img(root / "jpeg" / uid / fname, cid, rng, mode="L")
                    rows_info.append({"image_path": f"CBIS-DDSM/jpeg/{uid}/{fname}", "SeriesDescription": desc,
                                      "SeriesInstanceUID": uid, "PatientID": case})
            (root / "csv").mkdir(parents=True, exist_ok=True)
            pd.DataFrame(recs).to_csv(root / "csv" / f"{kind}_case_description_{split}_set.csv", index=False)
    pd.DataFrame(rows_info).to_csv(root / "csv" / "dicom_info.csv", index=False)


def fake_rfmid(raw: Path, seed=0):
    rng = np.random.default_rng(seed)
    labels = ["DR", "ARMD", "MH", "DN", "MYA", "BRVO"]
    layout = {"train": ("Training_Set/Training_Set", "Training", "RFMiD_Training_Labels.csv", 60),
              "val": ("Evaluation_Set/Evaluation_Set", "Validation", "RFMiD_Validation_Labels.csv", 20),
              "test": ("Test_Set/Test_Set", "Test", "RFMiD_Testing_Labels.csv", 20)}
    for split, (base, imgdir, csv, n) in layout.items():
        Y = (rng.random((n, len(labels))) < 0.2).astype(int)
        df = pd.DataFrame(Y, columns=labels)
        df.insert(0, "Disease_Risk", (Y.sum(1) > 0).astype(int))
        df.insert(0, "ID", np.arange(1, n + 1))
        d = raw / "extracted" / base
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / csv, index=False)
        for i, yrow in zip(df.ID, Y):
            img(d / imgdir / f"{i}.png", int(np.argmax(yrow)) if yrow.any() else 7, rng)


def fake_xrv_labels(raw_root: Path, seed=0):
    rng = np.random.default_rng(seed)
    d = raw_root / "_xrv_labels"
    d.mkdir(parents=True, exist_ok=True)
    names = ["Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "ILD",
             "Infiltration", "Lung Opacity", "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening",
             "Pneumothorax", "Pulmonary fibrosis"]
    rows = []
    ids = [f"img{i:04d}" for i in range(80)]
    for im in ids:
        for rad in ("R1", "R2", "R3"):
            if rng.random() < 0.5:
                rows.append({"image_id": im, "class_name": "No finding", "class_id": 14, "rad_id": rad})
            else:
                c = int(rng.integers(0, 4))
                rows.append({"image_id": im, "class_name": names[c], "class_id": c, "rad_id": rad})
    for c, n in enumerate(names):  # make sure every class id exists once
        rows.append({"image_id": ids[c], "class_name": n, "class_id": c, "rad_id": "R9"})
    buf = io.BytesIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    (d / "vinbigdata-train.csv.gz").write_bytes(gzip.compress(buf.getvalue()))
    return ids


def fake_vindr(raw: Path, ids, seed=0):
    rng = np.random.default_rng(seed)
    for i, im in enumerate(ids):
        img(raw / "extracted" / "train" / f"{im}.png", i % 4, rng, mode="L")


def fake_chexpert(raw: Path, seed=0, flat=False):
    """flat=True mimics Kaggle mirrors that unpack train.csv and train/ without the CheXpert-v1.0-small folder."""
    from qbc.data.prepare import CHEXPERT_OBS
    rng = np.random.default_rng(seed)
    base = raw / "extracted" / ("" if flat else "CheXpert-v1.0-small")
    rows = []
    for p in range(30):
        for s in range(2):
            for v, fl in (("view1_frontal", "Frontal"), ("view2_lateral", "Lateral")):
                rel = f"CheXpert-v1.0-small/train/patient{p:05d}/study{s + 1}/{v}.jpg"
                vals = rng.choice([np.nan, 0.0, 1.0, -1.0], size=len(CHEXPERT_OBS), p=[0.5, 0.2, 0.2, 0.1])
                rows.append({"Path": rel, "Sex": "Male", "Age": 50, "Frontal/Lateral": fl, "AP/PA": "AP",
                             "No Finding": np.nan, **dict(zip(CHEXPERT_OBS, vals))})
                img(raw / "extracted" / (rel.split("/", 1)[1] if flat else rel), p % 5, rng, mode="L")
    base.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(base / "train.csv", index=False)
