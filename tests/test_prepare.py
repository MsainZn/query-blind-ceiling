import numpy as np

from fakes import fake_breakhis, fake_cbis, fake_chexpert, fake_isic, fake_rfmid, fake_vindr, fake_xrv_labels
from qbc.config import datasets_config
from qbc.data.prepare import load_prepared, prepare


def _cfg(name):
    d = datasets_config()[name]
    d["cache"] = {**d.get("cache", {}), "max_side": 64}
    return d


def test_prepare_all_layouts(work):
    raw = work / "raw"
    fake_isic(raw / "isic2019")
    n_bh = fake_breakhis(raw / "breakhis")
    fake_cbis(raw / "cbis_ddsm")
    fake_rfmid(raw / "rfmid")
    ids = fake_xrv_labels(raw)
    fake_vindr(raw / "vindr_cxr", ids)
    fake_chexpert(raw / "chexpert")
    for name in ("isic2019", "breakhis", "cbis_ddsm", "rfmid", "vindr_cxr", "chexpert"):
        cfg = _cfg(name)
        if name == "chexpert":
            cfg["options"]["n_images"] = 40
        d = prepare(name, cfg, work, workers=1)
        p = load_prepared(name, cfg, work)
        assert (d / "DONE.json").exists()
        assert set(p.manifest["split"]) == {"train", "val", "test"}, name
        assert len(p.labels) == len(p.manifest)
        assert all((p.dir / r).exists() for r in p.manifest["cache_relpath"])
        g = p.manifest.groupby("group_id")["split"].nunique()
        if name not in ("cbis_ddsm",):
            assert (g == 1).all(), f"{name}: a group spans several splits"
        if name == "breakhis":
            assert len(p.labels) == n_bh and p.task == "single"
        if name == "rfmid":
            assert p.manifest["split"].value_counts().to_dict() == {"train": 60, "val": 20, "test": 20}
        if name == "cbis_ddsm":
            assert p.macro_groups is not None and any(n.startswith("type:") for n in p.label_names)
        # second call: skipped, nothing rewritten
        m0 = (d / "manifest.csv").stat().st_mtime_ns
        prepare(name, cfg, work, workers=1)
        assert (d / "manifest.csv").stat().st_mtime_ns == m0


def test_prepare_chexpert_flat_kaggle_layout(work):
    """Kaggle mirror without the CheXpert-v1.0-small folder: same images, same ids as the nested layout."""
    fake_chexpert(work / "raw" / "chexpert", flat=True)
    cfg = _cfg("chexpert")
    cfg["options"]["n_images"] = 40
    d = prepare("chexpert", cfg, work, workers=1)
    p = load_prepared("chexpert", cfg, work)
    assert (d / "DONE.json").exists() and len(p.manifest) == 40
    assert p.manifest["image_id"].str.startswith("CheXpert-v1.0-small__train__").all()
    assert all((p.dir / r).exists() for r in p.manifest["cache_relpath"])
