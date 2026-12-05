#!/usr/bin/env python3
"""Qualitative retrieval examples for "The Query-blind Ceiling" (MIDL 2027 submission), Figure 4.

For test queries of every image dataset, the figure shows the query, the top-k images of the lazy list (the
same list for every query, ranked by how many training images each one is relevant to, from the training
labels only) and the top-k images retrieved by a frozen encoder (cosine similarity of the cached features).
A green frame marks a relevant image and an orange frame an irrelevant one, under the dataset's primary
relevance rule, and the label of every query is written beside it.

Queries are not hand-picked. For each dataset, a pool of test queries is ranked by how many training images
are relevant to each of them, the ranking is cut into --per-dataset equal bins, and one query is drawn at
random from each bin, so that the first query of a dataset has common labels and the last one rare labels.

It only reads the prepared data and the cached features of the qbc work folder; nothing is written there.

Usage, on the server where the experiments ran (CPU only, a few minutes):
    python make_examples.py --work $QBC_WORK --out ./figures
    python make_examples.py --work $QBC_WORK --out ./figures --per-dataset 3 --seed 1
    python make_examples.py --work $QBC_WORK --out ./figures --datasets isic2019 chexpert --encoder dinov2_vitb14
    python make_examples.py --work $QBC_WORK --out ./figures --queries isic2019:1234,5678   # fixed query indices

Outputs, in --out:
    fig_examples.pdf         the figure (images embedded at --side pixels, not resampled)
    fig_examples.json        the queries drawn and how many of the k images are relevant, to reproduce or cite
    fig_examples_rows.npz    the thumbnails, labels and frames, so the layout can be redrawn without the data:
                             python make_examples.py --from-rows ./figures/fig_examples_rows.npz --out ./figures
Needs numpy, pandas, matplotlib and pillow.
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

TEXT_W = 6.0  # inches, the text width of the paper
INK, INK2, RULE = "#191919", "#555555", "#bdbdbd"
OK, BAD = "#00b894", "#f47230"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.unicode_minus": False, "font.size": 7, "pdf.fonttype": 42,
    "axes.formatter.use_mathtext": True,
})

DATASETS = ["isic2019", "breakhis", "cbis_ddsm", "rfmid", "vindr_cxr", "chexpert"]
PRIMARY = {"isic2019": "class", "breakhis": "class", "cbis_ddsm": "jaccard0.5", "rfmid": "share",
           "vindr_cxr": "share", "chexpert": "share"}
DS_NAME = {"isic2019": "ISIC 2019", "breakhis": "BreakHis", "cbis_ddsm": "CBIS-DDSM", "rfmid": "RFMiD",
           "vindr_cxr": "VinDr-CXR", "chexpert": "CheXpert"}
ENC_NAME = {"resnet50_in": "ResNet-50", "dinov2_vitb14": "DINOv2", "clip_vitb16": "CLIP", "biomedclip": "BiomedCLIP",
            "xrv_densenet": "XRV DenseNet"}
ISIC_FULL = {"MEL": "melanoma", "NV": "melanocytic nevus", "BCC": "basal cell carcinoma", "AK": "actinic keratosis",
             "BKL": "benign keratosis", "DF": "dermatofibroma", "VASC": "vascular lesion",
             "SCC": "squamous cell carcinoma"}


# ----------------------------------------------------------------------------- loading
def newest(paths):
    paths = list(paths)
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


def load_prepared(work: Path, ds: str):
    cands = []
    for done in (work / "prepared" / ds).glob(f"{ds}__*/DONE.json"):
        meta = json.loads((done.parent / "meta.json").read_text())
        if meta.get("has_images"):
            cands.append(done.parent)
    d = newest(cands)
    if d is None:
        raise FileNotFoundError(f"{ds}: no prepared folder with images under {work / 'prepared' / ds}")
    man = pd.read_csv(d / "manifest.csv", keep_default_na=False, na_values=[""], low_memory=False)
    meta = json.loads((d / "meta.json").read_text())
    names = json.loads((d / "label_names.json").read_text())
    return d, man, np.load(d / "labels.npy"), names, meta["task"]


def load_features(work: Path, ds: str, enc: str, n: int) -> np.ndarray:
    unit = newest(p.parent for p in (work / "runs" / "e2_extract").glob(f"{ds}__{enc}__*/DONE.json"))
    if unit is None:
        raise FileNotFoundError(f"{ds}: no finished features for encoder {enc} under {work / 'runs' / 'e2_extract'}")
    F = None
    for sh in sorted((unit / "shards").glob("shard_*.npz")):
        z = np.load(sh)
        if F is None:
            F = np.zeros((n, z["feats"].shape[1]), dtype=np.float32)
        F[z["idx"]] = z["feats"]
    if F is None:
        raise FileNotFoundError(f"{unit}: no shards")
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)


# ----------------------------------------------------------------------------- relevance
def relevant(Yq: np.ndarray, Yg: np.ndarray, task: str, rule: str) -> np.ndarray:
    """Boolean matrix [len(Yq), len(Yg)] under the relevance rule (all-zero multi-label images are 'normal',
    and two normal images are relevant to each other)."""
    if task == "single":
        return Yq[:, None] == Yg[None, :]
    A, B = Yq.astype(np.float32), Yg.astype(np.float32)
    inter = A @ B.T
    nq, ng = A.sum(1)[:, None], B.sum(1)[None, :]
    both_normal = (nq == 0) & (ng == 0)
    if rule == "share":
        r = inter > 0
    elif rule.startswith("jaccard"):
        tau = float(rule[len("jaccard"):])
        union = nq + ng - inter
        r = (union > 0) & (inter / np.maximum(union, 1) >= tau)
    elif rule == "exact":
        r = (inter == nq) & (inter == ng)
    else:
        raise ValueError(rule)
    return r | both_normal


def degrees(Yq: np.ndarray, Yg: np.ndarray, task: str, rule: str, chunk: int = 1024) -> np.ndarray:
    """Number of images of Yg relevant to each row of Yq."""
    d = np.zeros(len(Yq), dtype=np.int64)
    for s in range(0, len(Yq), chunk):
        d[s:s + chunk] = relevant(Yq[s:s + chunk], Yg, task, rule).sum(1)
    return d


def draw_queries(Y, te, tr, task, rule, n, pool, rng) -> list[int]:
    """One random query from each of n equal bins of test queries ranked from common to rare labels."""
    cand = rng.choice(te, size=min(len(te), pool), replace=False)
    deg = degrees(Y[cand], Y[tr], task, rule)
    order = np.lexsort((rng.random(len(cand)), -deg))  # common first, random among ties
    bins = np.array_split(cand[order], n)
    return [int(rng.choice(b)) for b in bins if len(b)]


# ----------------------------------------------------------------------------- labels
def _pretty(name: str) -> str:
    return str(name).replace("_", " ").strip()


def label_text(ds: str, y, names, task, max_labels: int = 3) -> str:
    """Readable label of one image: full class names, CBIS-DDSM as abnormality and pathology."""
    if task == "single":
        n = str(names[int(y)])
        return ISIC_FULL.get(n, _pretty(n)) if ds == "isic2019" else _pretty(n)
    on = [str(names[i]) for i in np.flatnonzero(y)]
    if ds == "cbis_ddsm":
        typ = [t.split(":", 1)[1] for t in on if t.startswith("type:")]
        pat = [t.split(":", 1)[1] for t in on if t.startswith("pathology:")]
        typ = ["calcification" if t == "calc" else t for t in typ]
        pat = ["benign" if p.upper().startswith("BENIGN") else p.lower() for p in pat]
        return " ".join(pat[:1] + typ[:1]) or "no finding"
    on = [n for n in on if n.lower() != "no finding"]
    if not on:
        return "no finding"
    on = [n if ds == "rfmid" else _pretty(n).lower() for n in on]
    if len(on) > max_labels:
        return ", ".join(on[:max_labels]) + f" +{len(on) - max_labels}"
    return ", ".join(on)


# ----------------------------------------------------------------------------- images
def square(path: Path, side: int) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
    return np.asarray(im.resize((side, side), Image.Resampling.LANCZOS))


# ----------------------------------------------------------------------------- collection (needs the data)
def collect(args) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(args.seed)
    fixed = {q.split(":")[0]: [int(i) for i in q.split(":")[1].split(",")] for q in args.queries}
    datasets = args.datasets if not fixed else [d for d in args.datasets if d in fixed] or list(fixed)
    rows, summary = [], []
    for ds in datasets:
        rule = PRIMARY[ds]
        d, man, Y, names, task = load_prepared(args.work, ds)
        F = load_features(args.work, ds, args.encoder, len(man))
        tr = np.flatnonzero(man["split"].values == "train")
        te = np.flatnonzero(man["split"].values == "test")
        lazy = tr[np.argsort(-degrees(Y[tr], Y[tr], task, rule), kind="stable")[:args.k]]  # same list for every query
        qs = fixed.get(ds) or draw_queries(Y, te, tr, task, rule, args.per_dataset, args.pool, rng)
        img = lambda j: square(d / man["cache_relpath"].iloc[j], args.side)  # noqa: E731
        lazy_imgs = np.stack([img(v) for v in lazy])
        for q in qs:
            enc = tr[np.argsort(-(F[tr] @ F[q]), kind="stable")[:args.k]]
            r_lazy = relevant(Y[[q]], Y[lazy], task, rule)[0]
            r_enc = relevant(Y[[q]], Y[enc], task, rule)[0]
            rows.append(dict(ds=ds, label=label_text(ds, Y[q], names, task), query=img(q), lazy=lazy_imgs,
                             enc=np.stack([img(v) for v in enc]), r_lazy=r_lazy, r_enc=r_enc))
            summary.append(dict(dataset=ds, rule=rule, query_idx=int(q), query_label=label_text(ds, Y[q], names, task),
                                lazy_idx=[int(v) for v in lazy], lazy_relevant=int(r_lazy.sum()),
                                enc_idx=[int(v) for v in enc], enc_relevant=int(r_enc.sum()),
                                lazy_labels=[label_text(ds, Y[v], names, task) for v in lazy],
                                enc_labels=[label_text(ds, Y[v], names, task) for v in enc]))
            print(f"{DS_NAME[ds]:10s} query {q} ({summary[-1]['query_label']}): lazy {summary[-1]['lazy_relevant']}/"
                  f"{args.k}, {args.encoder} {summary[-1]['enc_relevant']}/{args.k} relevant", flush=True)
    return rows, summary


def save_rows(path: Path, rows: list[dict], encoder: str):
    np.savez_compressed(path, meta=json.dumps({"encoder": encoder, "rows": [
        {"ds": r["ds"], "label": r["label"], "r_lazy": r["r_lazy"].tolist(), "r_enc": r["r_enc"].tolist()}
        for r in rows]}), query=np.stack([r["query"] for r in rows]), lazy=np.stack([r["lazy"] for r in rows]),
        enc=np.stack([r["enc"] for r in rows]))


def load_rows(path: Path) -> tuple[list[dict], str]:
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    rows = [dict(ds=m["ds"], label=m["label"], r_lazy=np.array(m["r_lazy"], bool), r_enc=np.array(m["r_enc"], bool),
                 query=z["query"][i], lazy=z["lazy"][i], enc=z["enc"][i]) for i, m in enumerate(meta["rows"])]
    return rows, meta["encoder"]


# ----------------------------------------------------------------------------- drawing (no data needed)
def fit_label(fig, x, y, text, width, size=6.3, min_size=5.0):
    """Query label left of the query, wrapped on whole words and shrunk until it fits the label column."""
    r = fig.canvas.get_renderer()
    while True:
        chars = max(8, int(width * 72 / (0.5 * size)))
        lines = textwrap.wrap(text, chars, break_long_words=False, break_on_hyphens=False)
        if len(lines) > 4:
            lines = lines[:3] + ["\u2026"]
        t = fig.text(x, y, "\n".join(lines), ha="left", va="center", fontsize=size, color=INK2, linespacing=1.15)
        if t.get_window_extent(r).width / fig.dpi <= width or size <= min_size:
            return t
        t.remove()
        size -= 0.2


def render(rows: list[dict], encoder: str, out_pdf: Path, k: int):
    # every length in inches
    name_w, label_w = 0.16, 0.84          # rotated dataset name, query label
    g_img, g_q, g_blk = 0.03, 0.10, 0.17  # gap between images, after the query, between the two lists
    s = (TEXT_W - name_w - label_w - g_q - g_blk - 2 * (k - 1) * g_img) / (1 + 2 * k)
    g_row, g_ds = 0.05, 0.15              # gap between rows of a dataset and between datasets
    head, foot = 0.20, 0.20
    groups = [ds for i, ds in enumerate(r["ds"] for r in rows) if i == 0 or rows[i - 1]["ds"] != ds]
    H = head + len(rows) * s + (len(rows) - len(groups)) * g_row + (len(groups) - 1) * g_ds + foot
    fig = plt.figure(figsize=(TEXT_W, H))

    def box(x, y, w, h):  # inches from the top-left corner -> figure fraction
        return [x / TEXT_W, 1 - (y + h) / H, w / TEXT_W, h / H]

    x_q = name_w + label_w
    x_lazy = x_q + s + g_q
    x_enc = x_lazy + k * s + (k - 1) * g_img + g_blk

    def thumb(x, y, im, frame=None):
        ax = fig.add_axes(box(x, y, s, s))
        ax.imshow(im, interpolation="none")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(frame is not None)
            if frame is not None:
                sp.set_edgecolor(frame)
                sp.set_linewidth(1.6)
        return ax

    # column headers
    def header(x0, x1, text):
        fig.text((x0 + x1) / 2 / TEXT_W, 1 - (head - 0.05) / H, text, ha="center", va="bottom", fontsize=7.5,
                 color=INK)
    header(x_q, x_q + s, "Query")
    header(x_lazy, x_lazy + k * s + (k - 1) * g_img, "Lazy list (same for every query)")
    header(x_enc, x_enc + k * s + (k - 1) * g_img, f"{ENC_NAME.get(encoder, encoder)} (frozen), top {k}")

    y, first_of = head, {}
    for i, r in enumerate(rows):
        if i > 0:
            if r["ds"] != rows[i - 1]["ds"]:
                yl = 1 - (y + g_ds / 2) / H
                fig.add_artist(Line2D([0, 1], [yl, yl], color=RULE, lw=0.5))
                y += g_ds
            else:
                y += g_row
        first_of.setdefault(r["ds"], y)
        fit_label(fig, (name_w + 0.03) / TEXT_W, 1 - (y + s / 2) / H, r["label"], label_w - 0.09)
        thumb(x_q, y, r["query"])
        for j in range(k):
            thumb(x_lazy + j * (s + g_img), y, r["lazy"][j], OK if r["r_lazy"][j] else BAD)
            thumb(x_enc + j * (s + g_img), y, r["enc"][j], OK if r["r_enc"][j] else BAD)
        y += s
        last = i == len(rows) - 1 or rows[i + 1]["ds"] != r["ds"]
        if last:  # dataset name, rotated, centred on its rows
            y0 = first_of[r["ds"]]
            fig.text(0.06 / TEXT_W, 1 - ((y0 + y) / 2) / H, DS_NAME[r["ds"]], rotation=90, ha="center",
                     va="center", fontsize=7.5, color=INK)

    # legend for the frames
    ly = 1 - (y + foot * 0.55) / H
    lx = x_enc + k * s + (k - 1) * g_img
    for text, col in (("irrelevant", BAD), ("relevant", OK)):
        t = fig.text(lx / TEXT_W, ly, text, ha="right", va="center", fontsize=6.5, color=INK)
        fig.canvas.draw()
        w = t.get_window_extent().width / fig.dpi
        fig.add_artist(Rectangle(((lx - w - 0.16) / TEXT_W, ly - 0.045 / H), 0.09 / TEXT_W, 0.09 / H,
                                 transform=fig.transFigure, facecolor="white", edgecolor=col, lw=1.6))
        lx -= w + 0.36
    fig.savefig(out_pdf)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, help="the qbc work folder ($QBC_WORK)")
    ap.add_argument("--out", default=Path("figures"), type=Path)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--per-dataset", type=int, default=2, help="queries per dataset, from common to rare labels")
    ap.add_argument("--pool", type=int, default=3000, help="test queries ranked per dataset before drawing")
    ap.add_argument("--queries", nargs="*", default=[], help="dataset:idx,idx  (manifest idx of test queries)")
    ap.add_argument("--encoder", default="biomedclip")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--side", type=int, default=128, help="pixels per thumbnail in the PDF (about 300 ppi in print)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="fig_examples")
    ap.add_argument("--from-rows", type=Path, help="redraw from a saved fig_examples_rows.npz, without the data")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.from_rows:
        rows, encoder = load_rows(args.from_rows)
        k = len(rows[0]["r_lazy"])
    else:
        if args.work is None:
            ap.error("--work is required unless --from-rows is given")
        rows, summary = collect(args)
        encoder, k = args.encoder, args.k
        (args.out / f"{args.name}.json").write_text(json.dumps(
            {"encoder": encoder, "k": k, "seed": args.seed, "per_dataset": args.per_dataset, "pool": args.pool,
             "rows": summary}, indent=1))
        save_rows(args.out / f"{args.name}_rows.npz", rows, encoder)
    render(rows, encoder, args.out / f"{args.name}.pdf", k)
    print(f"wrote {args.out / (args.name + '.pdf')}")


if __name__ == "__main__":
    main()
