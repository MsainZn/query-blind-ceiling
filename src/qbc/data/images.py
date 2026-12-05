"""Image decoding (JPEG/PNG incl. 16-bit, DICOM), the resized cache, and torch Datasets."""
from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

from .. import safeio

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = None
LOG = logging.getLogger("qbc.images")


def _to_uint8(a: np.ndarray, lo_pct=0.5, hi_pct=99.5) -> np.ndarray:
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [lo_pct, hi_pct])
    if hi <= lo:
        lo, hi = float(a.min()), float(a.max()) if a.max() > a.min() else float(a.min()) + 1
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def read_dicom(path) -> Image.Image:
    import pydicom
    try:
        from pydicom.pixels import apply_voi_lut  # pydicom >= 3
    except ImportError:
        from pydicom.pixel_data_handlers.util import apply_voi_lut
    ds = pydicom.dcmread(str(path))
    a = ds.pixel_array
    try:
        a = apply_voi_lut(a, ds)
    except Exception:
        pass
    a = _to_uint8(a)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        a = 255 - a
    return Image.fromarray(a, mode="L")


def read_any(path) -> Image.Image:
    p = str(path).lower()
    if p.endswith((".dcm", ".dicom")):
        return read_dicom(path)
    im = Image.open(path)
    im.load()
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        return Image.fromarray(_to_uint8(np.asarray(im)), mode="L")
    if im.mode in ("RGBA", "P", "CMYK", "LA"):
        im = im.convert("RGB")
    return im


def cache_one(args) -> tuple[str, str | None]:
    """(src, dst, max_side, grayscale, quality) -> (dst, error or None). Skips existing dst."""
    src, dst, max_side, gray, quality = args
    dst = Path(dst)
    if dst.exists():
        return str(dst), None
    try:
        im = read_any(src)
        im = im.convert("L") if gray else im.convert("RGB")
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        safeio.write_bytes_new(dst, buf.getvalue())
        return str(dst), None
    except safeio.OverwriteRefused:
        return str(dst), None
    except Exception as e:
        return str(dst), f"{type(e).__name__}: {e}"


def build_cache(jobs: list[tuple], workers: int = 8) -> dict:
    """Run cache_one over jobs in parallel. Returns {dst: error} for failures."""
    from concurrent.futures import ProcessPoolExecutor
    todo = [j for j in jobs if not Path(j[1]).exists()]
    LOG.info("image cache: %d of %d already present, %d to write", len(jobs) - len(todo), len(jobs), len(todo))
    errors = {}
    if not todo:
        return errors
    if workers <= 1:
        it = map(cache_one, todo)
        for i, (dst, err) in enumerate(it):
            if err:
                errors[dst] = err
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, (dst, err) in enumerate(ex.map(cache_one, todo, chunksize=64)):
                if err:
                    errors[dst] = err
                if (i + 1) % 2000 == 0:
                    LOG.info("cached %d / %d", i + 1, len(todo))
    return errors


# ----------------------------------------------------------------------------- torch datasets
def eval_transform(size=224, resize=256, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    from torchvision.transforms import v2 as T
    import torch
    return T.Compose([T.ToImage(), T.Resize(resize, antialias=True), T.CenterCrop(size),
                      T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)])


def train_transform(size=224, aug="color", mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    from torchvision.transforms import v2 as T
    import torch
    ops = [T.ToImage(), T.RandomResizedCrop(size, scale=(0.5, 1.0), antialias=True)]
    if aug in ("color", "derm", "histo"):
        ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ColorJitter(0.2, 0.2, 0.1, 0.02)]
    elif aug in ("fundus",):
        ops += [T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.1, 0.0)]
    elif aug in ("mammo",):
        ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ColorJitter(0.2, 0.2)]
    else:  # xray: no flips (laterality), mild intensity jitter
        ops += [T.ColorJitter(0.2, 0.2)]
    ops += [T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]
    return T.Compose(ops)


class CachedImages:
    """Index -> RGB PIL image from a prepared dataset's cache (grayscale is replicated to RGB)."""

    def __init__(self, prepared_dir, manifest):
        self.root = Path(prepared_dir)
        self.paths = [str(self.root / p) for p in manifest["cache_relpath"]]

    def __len__(self):
        return len(self.paths)

    def load(self, i: int) -> Image.Image:
        with Image.open(self.paths[i]) as im:
            return im.convert("RGB")


class IndexedImageDataset:
    """torch Dataset over a list of dataset indices, with one transform. Returns (tensor, idx)."""

    def __init__(self, images: CachedImages, indices, transform):
        self.images, self.indices, self.transform = images, np.asarray(indices), transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = int(self.indices[j])
        return self.transform(self.images.load(i)), i


class SeededItemDataset:
    """Items are (dataset index, augmentation seed); the seed fixes the random augmentation so a
    resumed run reproduces exactly the same batches, whatever the worker assignment."""

    def __init__(self, images: CachedImages, transform):
        self.images, self.transform = images, transform

    def __getitem__(self, item):
        import random
        import torch
        i, seed = item
        st_t, st_r = torch.get_rng_state(), random.getstate()
        torch.manual_seed(int(seed))
        random.seed(int(seed))
        x = self.transform(self.images.load(int(i)))
        torch.set_rng_state(st_t)
        random.setstate(st_r)
        return x
