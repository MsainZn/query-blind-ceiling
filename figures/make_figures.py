#!/usr/bin/env python3
"""Figures for "The Query-blind Ceiling" (MIDL 2027 submission).

Reads the finished results and logs of the qbc repository and writes the vector PDF figures and
the two LaTeX tables that the paper uses, sized for the MIDL/PMLR text width (6.0 in), and prints
every number quoted in the paper next to the figure it comes from.

Usage (from anywhere; paths are resolved against --root):
    python figures/make_figures.py --root . --out figures/out

Only matplotlib, numpy and pandas are needed. Nothing in --root is modified.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

# ----------------------------------------------------------------------------- style
TEXT_W = 6.0  # inches, \textwidth of the MIDL (jmlr, pmlr) class
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
SPIDER_GRID = "#9e9e9e"  # rings and spokes of the spider plots
SPIDER_EDGE = "#5c5c5c"  # outer ring of the spider plots
REF = "#9c9c9c"  # neutral reference (random ranking, uniform sampler)
BLUE = "#257de0"  # frozen encoders / in-batch
ORANGE = "#f47230"  # query-blind list / popularity
AQUA = "#00b894"  # trained models / in-batch + logQ
VIOLET = "#6a4ce2"  # balanced sampler

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "figure.dpi": 150,
})

DS_NAME = {
    "isic2019": "ISIC 2019", "breakhis": "BreakHis", "cbis_ddsm": "CBIS-DDSM", "rfmid": "RFMiD",
    "vindr_cxr": "VinDr-CXR", "chexpert": "CheXpert", "padchest": "PadChest", "nih14": "NIH CXR14",
    "nih_google2019": "NIH-Google",
}
RULE_NAME = {"class": "class", "share": "share", "jaccard0.5": r"J$\geq$0.5", "jaccard0.3": r"J$\geq$0.3",
             "exact": "exact"}
DS_ORDER = ["isic2019", "breakhis", "cbis_ddsm", "rfmid", "vindr_cxr", "chexpert", "padchest", "nih14",
            "nih_google2019"]
RULE_ORDER = ["class", "share", "jaccard0.3", "jaccard0.5", "exact"]
ENCODERS = ["resnet50_in", "dinov2_vitb14", "clip_vitb16", "biomedclip", "xrv_densenet"]  # random-weight ResNet excluded

# ISIC 2019 training ground truth, images per class (MEL, NV, BCC, AK, BKL, DF, VASC, SCC)
ISIC_COUNTS = {"MEL": 4522, "NV": 12875, "BCC": 3323, "AK": 867, "BKL": 2624, "DF": 239, "VASC": 253, "SCC": 628}


# ----------------------------------------------------------------------------- loading
def latest(root: Path, pattern: str) -> Path:
    hits = sorted(root.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"nothing matches {root / pattern}")
    return hits[-1]


def parse_e1(log: Path) -> pd.DataFrame:
    rx = re.compile(r"qbc\.e1: E1 (\S+) (\S+) (\S+): (\w+) (\{.*\})\s*$")
    rows = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = rx.search(line)
        if m:
            ds, rule, sc, split, d = m.groups()
            dd = ast.literal_eval(d)
            dd.update(ds=ds, rule=rule, sc=sc, split=split)
            rows.append(dd)
    if not rows:
        raise RuntimeError(f"no E1 lines found in {log}")
    return pd.DataFrame(rows)


def parse_e2b(log: Path) -> pd.DataFrame:
    """Debiasing at inference: per (dataset, encoder, rule) the variant chosen on validation and its test
    class-balanced R@10, next to the test value of the plain encoder."""
    rx = re.compile(r"qbc\.e2b: E2b (\S+) (\S+) (\S+) chosen: (\{.*\})\s*$")
    rows = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = rx.search(line)
        if m:
            ds, enc, rule, d = m.groups()
            variant, debiased, plain = ast.literal_eval(re.sub(r"\b(nan|inf)\b", "None", d))["macro.R@10"]
            rows.append(dict(ds=ds, enc=enc, rule=rule, variant=variant, debiased=debiased, plain=plain))
    if not rows:
        raise RuntimeError(f"no E2b 'chosen' lines found in {log}")
    return pd.DataFrame(rows)


def e3_tables(root: Path) -> pd.DataFrame:
    """Latest E3 analysis table per training mode (head, finetune)."""
    best: dict[str, tuple[int, pd.DataFrame]] = {}
    for d in sorted((root / "results" / "e3").glob("analysis_*")):
        t = pd.read_csv(d / "e3_table.csv")
        for mode, g in t.groupby("mode"):
            score = g["anchor_law"].nunique() * 1000 + len(g)  # prefer runs with both anchor orders, then the larger
            if mode not in best or score >= best[mode][0]:
                best[mode] = (score, g)
    return pd.concat([g for _, g in best.values()], ignore_index=True)


def load(root: Path) -> dict:
    res = root / "results"
    logs = root / "logs" if (root / "logs").is_dir() else res / "logs"  # run logs next to results/ or inside it
    data = {
        "e0": pd.read_csv(res / "e0" / "e0_results.csv"),
        "e1": parse_e1(latest(logs, "e1_*.log")),
        "e2": pd.read_csv(latest(res / "e2", "summary_*") / "e2_headline.csv"),
        "e3": e3_tables(root),
        "bcf": pd.read_csv(latest(res / "beta_cf", "beta_cf_*") / "beta_cf.csv"),
        "e4": json.loads((latest(res / "e4", "regret_*") / "e4_regret.json").read_text()),
        "e2b": parse_e2b(latest(logs, "e2b_*.log")),
        "t3": pd.concat([pd.read_csv(f) for f in sorted((res / "e3").glob("analysis_*/theorem3_checks.csv"))],
                        ignore_index=True),
    }
    # E6 (patient-level bootstrap and query permutation); Table 1 falls back to Hoeffding without them
    if list((res / "e6").glob("bootstrap_*/cells.csv")):
        b = latest(res / "e6", "bootstrap_*")
        data["e6_cells"] = pd.read_csv(b / "cells.csv")
        data["e6_diffs"] = pd.read_csv(b / "differences.csv")
        data["e6_free"] = pd.read_csv(b / "free_share.csv")
    if list((res / "e6").glob("permutation_*/permutation_models.csv")):
        data["e6_perm"] = pd.read_csv(latest(res / "e6", "permutation_*") / "permutation_models.csv")
    # E7 random_exact: exact expected scores of a random ranking (replace the seeded random list of E1)
    rx = sorted((res / "e7").glob("review_*/random_exact.csv"))
    if rx:
        data["random_exact"] = pd.read_csv(rx[-1])
    return data


def random_exact(data: dict, ds: str, rule: str, protocol: str, metric: str) -> float:
    """Exact expected score of a random ranking from E7 random_exact (metric names as in qbc: P@10, AP@10, mAP)."""
    t = data["random_exact"]
    z = t[(t.dataset == ds) & (t.rule == rule) & (t.protocol == protocol) & (t.metric == metric)]
    if len(z) != 1:
        raise KeyError(f"random_exact: {ds} {rule} {protocol} {metric} has {len(z)} rows")
    return float(z["random_expected"].iloc[0])


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 1
def fig_audit(data: dict, out: Path, log: list[str]):
    """(a) ISIC 2019: one query-blind list, three verdicts. (b) lazy/random P@10 on every dataset and rule."""
    e0 = data["e0"]
    isic = e0[(e0.dataset == "isic2019") & (e0.scope == "all")].iloc[0]
    n = np.array(list(ISIC_COUNTS.values()), dtype=float)
    N, C = n.sum(), len(n)
    pi = n / N
    lam_macro = np.mean(np.log(1.0 / (C * pi)))
    lam_bal = np.log(C) + np.sum(pi * np.log(pi))
    rho = n * (n - 1) / np.sum(n * (n - 1))
    lam_pair = np.sum(rho * np.log(rho / pi))
    log.append(f"[Thm 2, ISIC closed forms] macro={lam_macro:.4f} bal={lam_bal:.4f} pair={lam_pair:.4f} | "
               f"E0: macro={isic['Lambda.macro.uniform']:.4f} bal={isic['Lambda.micro.balanced']:.4f} "
               f"pair={isic['Lambda.pair.uniform']:.4f}")
    k = 10
    p_fixed, p_rand = isic["P@10.micro.fixed_best"], isic["P@10.micro.random"]
    r_fixed, r_rand = isic["R@10.micro.fixed_best"], isic["R@10.micro.random"]
    n_df = ISIC_COUNTS["DF"]
    macro_fixed = (1.0 / C) * k / (n_df - 1)  # 10 dermatofibroma images; only DF queries score
    macro_rand = k / (N - 1)
    verdicts = [
        ("P@10, micro", p_fixed / p_rand, f"{p_fixed:.3f} vs {p_rand:.3f}"),
        ("R@10, micro", r_fixed / r_rand, f"{r_fixed:.6f} vs {r_rand:.6f}"),
        ("R@10, macro", macro_fixed / macro_rand, f"{macro_fixed:.5f} vs {macro_rand:.6f}"),
    ]
    for name, ratio, txt in verdicts:
        log.append(f"[Fig 1a] ISIC {name}: lazy/random = {ratio:.2f} ({txt})")

    rows = []
    for _, r in e0[e0.scope == "test_vs_train"].iterrows():
        rows.append(dict(ds=r.dataset, rule=r.rule, ratio=r["P@10.micro.fixed_best"] / r["P@10.micro.random"],
                         fixed=r["P@10.micro.fixed_best"], rand=r["P@10.micro.random"]))
    au = pd.DataFrame(rows)
    log.append(f"[Fig 1b] P@10 lazy/random, test vs train: min {au.ratio.min():.2f} ({au.loc[au.ratio.idxmin(), 'ds']} "
               f"{au.loc[au.ratio.idxmin(), 'rule']}), max {au.ratio.max():.2f} ({au.loc[au.ratio.idxmax(), 'ds']} "
               f"{au.loc[au.ratio.idxmax(), 'rule']}), n={len(au)}")
    al = e0[e0.scope == "all"]
    ra = al["P@10.micro.fixed_best"] / al["P@10.micro.random"]
    log.append(f"[E0 all-images] P@10 lazy/random range {ra.min():.2f}-{ra.max():.2f}; "
               f"max Lambda pair {al['Lambda.pair.uniform'].max():.3f}; max Lambda macro {al['Lambda.macro.uniform'].max():.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_W, 2.05), gridspec_kw=dict(width_ratios=[1.0, 1.25], wspace=0.55))
    # (a)
    y = np.arange(len(verdicts))[::-1]
    for yi, (name, ratio, _) in zip(y, verdicts):
        col = ORANGE if ratio > 1.05 else REF
        ax1.plot([1, ratio], [yi, yi], color=col, lw=2.0, solid_capstyle="round", zorder=2)
        ax1.plot(ratio, yi, "D", ms=5.5, color=col, mec="white", mew=0.8, zorder=3)
        lab = rf"{ratio:.1f}$\times$"
        ax1.annotate(lab, (ratio, yi), xytext=(6, 0), textcoords="offset points", va="center", ha="left",
                     color=INK, fontsize=7.5)
    ax1.axvline(1, color=INK2, lw=0.8, zorder=1)
    ax1.set_xscale("log")
    ax1.set_xlim(0.8, 40)
    ax1.set_xticks([1, 2, 5, 10, 20])
    ax1.set_xticklabels(["1", "2", "5", "10", "20"])
    ax1.set_yticks(y)
    ax1.set_yticklabels([v[0] for v in verdicts])
    ax1.set_ylim(-0.6, len(verdicts) - 0.4)
    ax1.set_xlabel(r"lazy list $\div$ random ranking  (1 = nothing free)")
    ax1.tick_params(axis="y", length=0)
    ax1.spines["left"].set_visible(False)
    ax1.set_title("(a) ISIC 2019, one list for every query", loc="left", color=INK)

    # (b)
    groups = {"loose": (["class", "share", "jaccard0.3"], BLUE, "o", "class or any shared finding"),
              "j05": (["jaccard0.5"], ORANGE, "s", r"Jaccard $\geq$ 0.5"),
              "exact": (["exact"], AQUA, "^", "identical label set")}
    dss = [d for d in DS_ORDER if d in set(au.ds)]
    ypos = {d: i for i, d in enumerate(dss[::-1])}
    for key, (rules, col, mk, lab) in groups.items():
        g = au[au.rule.isin(rules)]
        if key == "loose":  # CBIS-DDSM has both J>=0.3 (loosest) and J>=0.5 rules; J>=0.5 is plotted with j05
            g = g[~((g.ds == "cbis_ddsm") & (g.rule != "jaccard0.3"))]
        off = {"loose": 0.17, "j05": 0.0, "exact": -0.17}[key]
        ax2.scatter(g.ratio, [ypos[d] + off for d in g.ds], s=22, marker=mk, color=col, edgecolor="white",
                    linewidth=0.6, zorder=3, label=lab)
    for d, yi in ypos.items():
        ax2.axhline(yi, color=GRID, lw=0.6, zorder=0)
    ax2.axvline(1, color=INK2, lw=0.8, zorder=1)
    ax2.set_yticks(list(ypos.values()))
    ax2.set_yticklabels([DS_NAME[d] for d in ypos])
    ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax2.set_xlim(0.9, 4.1)
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xticklabels([r"1$\times$", r"2$\times$", r"3$\times$", r"4$\times$"])
    ax2.set_xlabel(r"P@10 of the lazy list $\div$ random ranking")
    ax2.set_title("(b) nine datasets, test queries vs. training database", loc="left", color=INK)
    ax2.legend(loc="lower right", bbox_to_anchor=(1.03, -0.02), handletextpad=0.1, borderaxespad=0.0,
               labelspacing=0.2, fontsize=6.6)
    save(fig, out, "fig1_audit")


# ----------------------------------------------------------------------------- figure 3 (main result)
def main_table(data: dict) -> pd.DataFrame:
    e0, e1, e2, e3 = data["e0"], data["e1"], data["e2"], data["e3"]
    e1t, e2t = e1[e1.split == "test"], e2[e2.split == "test"]
    e0t = e0[e0.scope == "test_vs_train"]
    ft = e3[(e3["mode"] == "finetune") & (e3.anchor_law == "micro") & (e3.sampler == "uniform")]
    ft_rule = {"isic2019": "class", "cbis_ddsm": "jaccard0.5", "rfmid": "share"}
    rows = []
    for (ds, rule), g in e2t.groupby(["dataset", "rule"]):
        enc = g[g.encoder.isin(ENCODERS)]
        lazy = e1t[(e1t.ds == ds) & (e1t.rule == rule) & (e1t.sc == "degreepop_train.pair")]
        z = e0t[(e0t.dataset == ds) & (e0t.rule == rule)]
        if lazy.empty or z.empty or enc.empty:
            continue
        row = dict(ds=ds, rule=rule, rand_P10=z["P@10.micro.random"].iloc[0],
                   lazy_P10=lazy["micro.P@10"].iloc[0], lazy_mAP=lazy["micro.AP"].iloc[0],
                   enc_P10=enc["micro.P@10"].tolist(), enc_mAP=enc["micro.mAP"].tolist(),
                   enc_names=enc.encoder.tolist())
        f = ft[ft.dataset == ds]
        if ft_rule.get(ds) == rule and not f.empty:
            row.update(ft_P10=f["micro.P@10"].mean(), ft_mAP=f["micro.AP"].mean())
        rows.append(row)
    t = pd.DataFrame(rows)
    t["ds_i"] = t.ds.map({d: i for i, d in enumerate(DS_ORDER)})
    t["rule_i"] = t.rule.map({r: i for i, r in enumerate(RULE_ORDER)})
    return t.sort_values(["ds_i", "rule_i"]).reset_index(drop=True)


def fig_main(data: dict, out: Path, log: list[str]):
    t = main_table(data)
    n = len(t)
    y = np.arange(n)[::-1].astype(float)
    # extra space between datasets
    gap, cur, prev = 0.0, 0.0, None
    ys = []
    for i, r in t.iterrows():
        if prev is not None and r.ds != prev:
            cur += 0.55
        ys.append(-(i + cur))
        prev = r.ds
    y = np.array(ys)

    wins_map = sum(max(r.enc_mAP) < r.lazy_mAP for _, r in t.iterrows())
    wins_p10 = sum(max(r.enc_P10) < r.lazy_P10 for _, r in t.iterrows())
    log.append(f"[Fig 3] lazy list beats every frozen encoder: mAP {wins_map}/{n}, P@10 {wins_p10}/{n}")
    for _, r in t.iterrows():
        s = (f"[Fig 3] {r.ds:10s} {r.rule:10s} randP10={r.rand_P10:.3f} lazyP10={r.lazy_P10:.3f} "
             f"encP10=[{min(r.enc_P10):.3f},{max(r.enc_P10):.3f}] lazymAP={r.lazy_mAP:.3f} "
             f"encmAP=[{min(r.enc_mAP):.3f},{max(r.enc_mAP):.3f}]")
        if not np.isnan(r.get("ft_P10", np.nan)):
            share = (r.lazy_P10 - r.rand_P10) / (r.ft_P10 - r.rand_P10)
            s += f" ftP10={r.ft_P10:.3f} ftmAP={r.ft_mAP:.3f} free_share_of_gain={share:.3f}"
        log.append(s)

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 3.55), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, metric, title in [(axes[0], "P10", "(a) P@10, micro"), (axes[1], "mAP", "(b) mAP, micro")]:
        for yi, (_, r) in zip(y, t.iterrows()):
            ev = np.array(r[f"enc_{metric}"])
            ax.plot([ev.min(), ev.max()], [yi, yi], color=BLUE, lw=1.4, alpha=0.45, solid_capstyle="round", zorder=2)
            ax.scatter(ev, np.full_like(ev, yi), s=9, color=BLUE, edgecolor="white", linewidth=0.4, zorder=3)
            if metric == "P10":
                ax.plot([r.rand_P10] * 2, [yi - 0.28, yi + 0.28], color=REF, lw=1.4, zorder=2)
            lz = r[f"lazy_{metric}"]
            ax.scatter([lz], [yi], s=26, marker="D", color=ORANGE, edgecolor="white", linewidth=0.7, zorder=4)
            ftv = r.get(f"ft_{metric}", np.nan)
            if not np.isnan(ftv):
                ax.scatter([ftv], [yi], s=46, marker="*", color=AQUA, edgecolor="white", linewidth=0.5, zorder=5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", ".25", ".50", ".75", "1"])
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", color=INK)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    labels = [f"{DS_NAME[r.ds]}  {RULE_NAME[r.rule]}" for _, r in t.iterrows()]
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    handles = [
        Line2D([], [], color=REF, lw=1.4, label="random ranking"),
        Line2D([], [], marker="D", ls="", color=ORANGE, mec="white", ms=5, label="lazy list (training labels only)"),
        Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=4, label="frozen encoders (range)"),
        Line2D([], [], marker="*", ls="", color=AQUA, mec="white", ms=8, label="fine-tuned ResNet-50"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.045), handletextpad=0.3,
               columnspacing=1.2)
    save(fig, out, "fig3_lazy_vs_models")
    return t


# ----------------------------------------------------------------------------- figure 4 (training)
SAMPLERS = [("uniform", "uniform", REF), ("inbatch", "in-batch", BLUE), ("inbatch_logq", r"in-batch+$\log Q$", AQUA),
            ("pop", "popularity", ORANGE), ("balanced", "balanced", VIOLET)]


def fig_training(data: dict, out: Path, log: list[str]):
    bcf, e3 = data["bcf"], data["e3"]
    b = bcf[(bcf.protocol == "pair") & (bcf.defined == True)].copy()  # noqa: E712
    b = b[b.K == b.K.max()]
    groups = [
        ("frozen\nencoders", b[(b.experiment == "e2") & b.model.str.startswith("enc.") &
                                ~b.model.str.contains("resnet50_random")], BLUE),
        ("trained\nhead", b[(b.experiment == "e3") & b.model.str.startswith("e3.head")], AQUA),
        ("fine-tuned\nResNet-50", b[(b.experiment == "e3") & b.model.str.startswith("e3.finetune")], AQUA),
    ]
    for name, g, _ in groups:
        log.append(f"[Fig 4a] beta_CF {name.replace(chr(10), ' ')}: n={len(g)} median={g.beta.median():.3f} "
                   f"IQR=[{g.beta.quantile(.25):.3f},{g.beta.quantile(.75):.3f}] min={g.beta.min():.3f} max={g.beta.max():.3f}")

    s = e3.groupby(["mode", "dataset", "anchor_law", "sampler"]).beta_implied.mean().reset_index()
    piv = s.pivot_table(index=["mode", "dataset", "anchor_law"], columns="sampler", values="beta_implied")
    rel = piv.sub(piv["uniform"], axis=0)
    for anchor in ["micro", "pair"]:
        r = rel.xs(anchor, level="anchor_law")
        log.append(f"[Fig 4b] {anchor} anchors (n={len(r)} settings): beta - beta_uniform mean: " +
                   ", ".join(f"{k}={r[k].mean():+.3f}" for k, _, _ in SAMPLERS))
    pr = piv.xs("pair", level="anchor_law")
    log.append(f"[Fig 4b] pair anchors |beta_inbatch - beta_pop| max={np.abs(pr['inbatch'] - pr['pop']).max():.3f}; "
               f"pop<uniform in {(piv['pop'] < piv['uniform']).sum()}/{len(piv)} settings")

    fig = plt.figure(figsize=(TEXT_W, 2.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.45)
    ax = fig.add_subplot(gs[0])
    rng = np.random.default_rng(0)
    for i, (name, g, col) in enumerate(groups):
        x = i + rng.uniform(-0.2, 0.2, len(g))
        ax.scatter(x, g.beta, s=5, color=col, alpha=0.55, edgecolor="none", zorder=3)
        med = g.beta.median()
        ax.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=1.4, zorder=4)
        # median value to the right of its bar, in the empty gap between groups
        ax.annotate(f"{med:.2f}", (i + 0.3, med), xytext=(1.5, 0), textcoords="offset points", va="center",
                    ha="left", fontsize=6.5, color=INK, zorder=5)
    # reference lines: 0 = ignores popularity, 1 = pure popularity ranker (explained in the caption)
    ax.axhline(0, color=INK2, lw=0.7, zorder=1)
    ax.axhline(1, color=ORANGE, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=7)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.45, 2.75)
    ax.set_ylim(-0.12, 1.25)
    ax.set_ylabel(r"popularity sensitivity $\beta_{\mathrm{CF}}$")
    ax.set_title("(a) all models", loc="left", color=INK)

    shown = SAMPLERS[1:]  # uniform is the zero line by construction
    for j, anchor in enumerate(["micro", "pair"]):
        ax = fig.add_subplot(gs[j + 1])
        r = rel.xs(anchor, level="anchor_law")
        for i, (k, lab, col) in enumerate(shown):
            v = r[k].values
            x = i + rng.uniform(-0.13, 0.13, len(v))
            ax.scatter(x, v, s=11, color=col, edgecolor="white", linewidth=0.4, zorder=3)
            ax.plot([i - 0.27, i + 0.27], [v.mean()] * 2, color=INK, lw=1.3, zorder=4)
        ax.axhline(0, color=INK2, lw=0.7, zorder=1)  # the uniform sampler (zero by construction)
        ax.set_xticks(range(len(shown)))
        ax.set_xticklabels([s[1] for s in shown], rotation=40, ha="right", rotation_mode="anchor", fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(shown) - 0.5)
        ax.set_ylim(-0.3, 0.2)
        ax.set_yticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2])
        if j == 0:
            ax.set_ylabel(r"$\beta - \beta_{\mathrm{uniform}}$ (same model, same data)")
        else:
            ax.set_yticklabels([])
        ttl = "(b) micro anchors" if anchor == "micro" else "(c) pair anchors"
        ax.set_title(ttl, loc="left", color=INK)
    save(fig, out, "fig4_training")


# ----------------------------------------------------------------------------- figure 5 (model selection)
PROT_ORDER = ["R@10|micro", "R@10|macro", "R@10|rare", "P@10|micro", "P@10|macro", "AP@10|micro", "AP@10|macro",
              "AP|micro", "AP|macro", "AP|macro_label", "NDCG@10|pair", "LK|micro|uniform|K256",
              "LK|macro|uniform|K256", "LK|micro|balanced|K256"]
PROT_LABEL = {"R@10|micro": "R@10 micro", "R@10|macro": "R@10 macro", "R@10|rare": "R@10 rare",
              "P@10|micro": "P@10 micro", "P@10|macro": "P@10 macro", "AP@10|micro": "AP@10 micro",
              "AP@10|macro": "AP@10 macro", "AP|micro": "mAP micro", "AP|macro": "mAP macro",
              "AP|macro_label": "mAP macro-label", "NDCG@10|pair": "NDCG@10 pair",
              "LK|micro|uniform|K256": r"$L_{256}$ micro, unif.", "LK|macro|uniform|K256": r"$L_{256}$ macro, unif.",
              "LK|micro|balanced|K256": r"$L_{256}$ micro, bal."}


def family(model: str) -> int:
    if model.startswith("blind."):
        return 0  # query-blind list
    if model.startswith("enc.") or model.startswith("e2b."):
        return 1  # frozen encoder (plain or debiased)
    return 2  # trained (projection head or fine-tuned)


def fig_selection(data: dict, out: Path, log: list[str]):
    j = data["e4"]
    keys = [k for k in j if not k.startswith("padchest")]
    keys.sort(key=lambda k: (DS_ORDER.index(k.split("__")[0]), RULE_ORDER.index(k.split("__")[1])))
    prots = [p for p in PROT_ORDER if any(p in j[k]["protocols"] for k in keys)]
    M = np.full((len(keys), len(prots)), np.nan)
    for i, k in enumerate(keys):
        v = j[k]
        models = np.array(v["models"])
        U = np.array(v["U"], dtype=float)  # models x protocols (test scores)
        keep = np.array([not m.startswith("blind.degreepop_oracle") for m in models])  # deployable models only
        models, U = models[keep], U[keep]
        lo, hi = np.nanmin(U, 0), np.nanmax(U, 0)
        Un = (U - lo) / np.where(hi > lo, hi - lo, 1.0)  # each protocol rescaled to [0, 1]
        voi = np.nanmean(np.nanmax(Un, 0)) - np.nanmax(np.nanmean(Un, 1))
        regret = 1.0 - Un
        minimax = models[np.nanargmin(np.nanmax(regret, 1))]
        winners = models[np.nanargmax(U, 0)]
        for p, b in zip(v["protocols"], winners):
            if p in prots:
                M[i, prots.index(p)] = family(b)
        fam = "".join("BET"[family(b)] for b in winners)
        log.append(f"[Fig 5] {k}: deployable models={len(models)} distinct winners={len(set(winners))}/"
                   f"{len(v['protocols'])} VOI={voi:.3f} minimax={minimax} winner families={fam}")
    n_blind = int(np.nansum(M == 0))
    log.append(f"[Fig 5] protocol cells won by a deployable query-blind list: {n_blind}/{int(np.sum(~np.isnan(M)))}")
    for i, k in enumerate(keys):
        log.append(f"[Fig 5] {k}: blind wins {int(np.nansum(M[i] == 0))}/{int(np.sum(~np.isnan(M[i])))}")
    cols = [ORANGE, BLUE, AQUA]
    fig, ax = plt.subplots(figsize=(TEXT_W, 3.0))
    for i in range(M.shape[0]):
        for c in range(M.shape[1]):
            if np.isnan(M[i, c]):
                ax.add_patch(plt.Rectangle((c, i), 1, 1, facecolor="#f4f4f4", edgecolor="white", lw=1.5))
                continue
            ax.add_patch(plt.Rectangle((c, i), 1, 1, facecolor=cols[int(M[i, c])], edgecolor="white", lw=1.5))
    ax.set_xlim(0, M.shape[1])
    ax.set_ylim(M.shape[0], 0)
    ax.set_xticks(np.arange(M.shape[1]) + 0.5)
    ax.set_xticklabels([PROT_LABEL[p] for p in prots], rotation=40, ha="right", fontsize=7)
    ax.set_yticks(np.arange(M.shape[0]) + 0.5)
    ax.set_yticklabels([f"{DS_NAME[k.split('__')[0]]}  {RULE_NAME[k.split('__')[1]]}" for k in keys], fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Patch(facecolor=cols[0], label="query-blind list"),
               Patch(facecolor=cols[1], label="frozen encoder (plain or debiased)"),
               Patch(facecolor=cols[2], label="trained model (head or fine-tuned)"),
               Patch(facecolor="#f4f4f4", label="not defined")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=4, handlelength=1.0,
              handletextpad=0.4, columnspacing=1.1, fontsize=7)
    save(fig, out, "figA2_selection")


# ----------------------------------------------------------------------------- appendix: Proposition 1
def fig_convergence(data: dict, out: Path, log: list[str]):
    e1 = data["e1"]
    o = e1[(e1.split == "test")]
    Ks = [16, 64, 256, 1024]
    combos = [("pair", "uniform", "degreepop_oracle.pair"), ("macro", "uniform", "degreepop_oracle.macro"),
              ("micro", "balanced", "degreepop_oracle.micro")]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 1.9), sharey=True, gridspec_kw=dict(wspace=0.1))
    worst = 0.0
    for ax, (w, law, sc) in zip(axes, combos):
        g = o[o.sc == sc]
        for _, r in g.iterrows():
            lam = r.get(f"Lambda.{w}.{law}", np.nan)
            if not np.isfinite(lam) or lam < 0.05:
                continue
            vals = [r.get(f"LK.{w}.{law}.K{K}", np.nan) / lam for K in Ks]
            worst = max(worst, abs(r.get(f"LK.{w}.{law}.K1024", np.nan) - lam))
            ax.plot(Ks, vals, color=BLUE, lw=1.0, alpha=0.6, marker="o", ms=2.5, mec="white", mew=0.3)
        ax.axhline(1, color=ORANGE, lw=0.9)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ks)
        ax.set_xticklabels([str(K) for K in Ks])
        ax.set_xlabel("candidates $K$")
        ax.set_title(f"({'abc'[combos.index((w, law, sc))]}) {w} weights, {law} $R$", loc="left", color=INK,
                     fontsize=7.5)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"oracle $L_K \div \Lambda$")
    axes[0].set_ylim(0, 1.1)
    log.append(f"[Fig A1] max |L_1024 - Lambda| over oracle rows with Lambda>=0.05: {worst:.4f}")
    save(fig, out, "figA1_convergence")


# ----------------------------------------------------------------------------- figure: training (bars)
def fig_samplers(data: dict, out: Path, log: list[str]):
    """(a) beta_CF of frozen encoders, trained heads and fine-tuned networks (median and IQR).
    (b) Popularity slope of each negative sampler relative to the uniform sampler, micro vs pair anchors."""
    bcf, e3 = data["bcf"], data["e3"]
    b = bcf[(bcf.protocol == "pair") & (bcf.defined == True)].copy()  # noqa: E712
    b = b[b.K == b.K.max()]
    groups = [
        ("Frozen\nencoders", b[(b.experiment == "e2") & b.model.str.startswith("enc.") &
                                ~b.model.str.contains("resnet50_random")].beta),
        ("Trained\nheads", b[(b.experiment == "e3") & b.model.str.startswith("e3.head")].beta),
        ("Fine-tuned\nResNet-50", b[(b.experiment == "e3") & b.model.str.startswith("e3.finetune")].beta),
    ]
    s = e3.groupby(["mode", "dataset", "anchor_law", "sampler"]).beta_implied.mean().reset_index()
    piv = s.pivot_table(index=["mode", "dataset", "anchor_law"], columns="sampler", values="beta_implied")
    rel = piv.sub(piv["uniform"], axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_W, 1.95), gridspec_kw=dict(width_ratios=[0.8, 1.6], wspace=0.32))
    cols = [REF, BLUE, AQUA]
    for i, (name, v) in enumerate(groups):
        med, q1, q3 = v.median(), v.quantile(0.25), v.quantile(0.75)
        ax1.bar(i, med, width=0.62, color=cols[i], edgecolor="none", zorder=2)
        ax1.errorbar(i, med, yerr=[[med - q1], [q3 - med]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.5,
                     capthick=0.8, zorder=3)
        if med > 0.3:  # value inside the bar, near its base
            ax1.text(i, 0.04, f"{med:.2f}", ha="center", va="bottom", fontsize=7.2, color="white")
        else:
            ax1.text(i, q3 + 0.03, f"{med:.2f}", ha="center", va="bottom", fontsize=7.2, color=INK)
        log.append(f"[Fig training a] {name.replace(chr(10), ' ')}: n={len(v)} median={med:.3f} IQR=[{q1:.3f},{q3:.3f}]")
    ax1.axhline(1.0, color=ORANGE, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax1.set_xticks(range(3))
    ax1.set_xticklabels([g[0] for g in groups], fontsize=7)
    ax1.tick_params(axis="x", length=0)
    ax1.set_xlim(-0.55, 2.5)
    ax1.set_ylim(0, 1.25)
    ax1.set_ylabel(r"popularity sensitivity $\beta_{\mathrm{CF}}$")
    ax1.set_title("(a) Popularity sensitivity", loc="left", color=INK)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)

    shown = [("inbatch", "In-batch"), ("inbatch_logq", r"In-batch + $\log Q$"), ("pop", "Popularity"),
             ("balanced", "Balanced")]
    w = 0.36
    for j, (anchor, col, lab) in enumerate([("micro", BLUE, "anchors drawn per image (micro)"),
                                             ("pair", ORANGE, "anchors drawn per relevant pair")]):
        r = rel.xs(anchor, level="anchor_law")
        for i, (k, _) in enumerate(shown):
            v = r[k].dropna().values
            m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            x = i + (j - 0.5) * w
            ax2.bar(x, m, width=w * 0.92, color=col, edgecolor="none", zorder=2, label=lab if i == 0 else None)
            ax2.errorbar(x, m, yerr=se, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.0, capthick=0.8, zorder=3)
            log.append(f"[Fig training b] {anchor} {k}: mean={m:+.3f} se={se:.3f} n={len(v)}")
    pr = piv.xs("pair", level="anchor_law")
    log.append(f"[Fig training b] pair anchors |beta_inbatch - beta_pop| max={np.abs(pr['inbatch'] - pr['pop']).max():.3f}; "
               f"pop<uniform in {(piv['pop'] < piv['uniform']).sum()}/{len(piv)} settings")
    ax2.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax2.set_xticks(range(len(shown)))
    ax2.set_xticklabels([sname for _, sname in shown], fontsize=7.2)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylabel(r"$\beta - \beta_{\mathrm{uniform}}$")
    ax2.set_ylim(-0.17, 0.1)
    ax2.set_title("(b) Negative sampler, relative to uniform negatives", loc="left", color=INK)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=6.8, handlelength=1.0, borderaxespad=0.2)
    save(fig, out, "fig_training")


# ----------------------------------------------------------------------------- LaTeX tables
PRIMARY = {"isic2019": "class", "breakhis": "class", "cbis_ddsm": "jaccard0.5", "rfmid": "share",
           "vindr_cxr": "share", "chexpert": "share"}
ENC_LABEL = {"resnet50_in": "ResNet-50 (ImageNet)", "dinov2_vitb14": "DINOv2 ViT-B/14", "clip_vitb16": "CLIP ViT-B/16",
             "biomedclip": "BiomedCLIP", "xrv_densenet": "XRV DenseNet-121"}


def _f3(x) -> str:
    """0.552 -> .552 ; NaN -> --"""
    if x is None or not np.isfinite(x):
        return "--"
    return f"{x:.3f}"


def _bold_best(cells: list[float], fmt=_f3) -> list[str]:
    vals = np.array([c if c is not None and np.isfinite(c) else -np.inf for c in cells])
    best = vals.max()
    return [(r"\textbf{" + fmt(c) + "}") if (np.isfinite(vals[i]) and np.isclose(vals[i], best)) else fmt(c)
            for i, c in enumerate(cells)]


def tab_main(data: dict, out: Path, log: list[str]):
    """Main comparison on the primary rule: methods as rows, datasets x {P@10, mAP} as columns."""
    e0, e1, e2, e3 = data["e0"], data["e1"], data["e2"], data["e3"]
    e1t, e2t = e1[e1.split == "test"], e2[e2.split == "test"]
    e0t = e0[e0.scope == "test_vs_train"]
    dss = [d for d in DS_ORDER if d in PRIMARY]
    rows: dict[str, dict] = {}

    def put(row, ds, p10, mAP):
        rows.setdefault(row, {})[ds] = (p10, mAP)

    for ds in dss:
        rule = PRIMARY[ds]
        z = e0t[(e0t.dataset == ds) & (e0t.rule == rule)]
        rz = e1t[(e1t.ds == ds) & (e1t.rule == rule) & (e1t.sc == "random")]
        put("Random ranking", ds, float(z["P@10.micro.random"].iloc[0]) if len(z) else np.nan,
            random_exact(data, ds, rule, "micro", "mAP") if "random_exact" in data
            else (float(rz["micro.AP"].iloc[0]) if len(rz) else np.nan))
        lz = e1t[(e1t.ds == ds) & (e1t.rule == rule) & (e1t.sc == "degreepop_train.pair")]
        put("Lazy list (labels only)", ds, float(lz["micro.P@10"].iloc[0]), float(lz["micro.AP"].iloc[0]))
        for enc in ENCODERS:
            g = e2t[(e2t.dataset == ds) & (e2t.rule == rule) & (e2t.encoder == enc)]
            if len(g):
                put(ENC_LABEL[enc], ds, float(g["micro.P@10"].iloc[0]), float(g["micro.mAP"].iloc[0]))
        for mode, lab in [("head", "Trained head"), ("finetune", "Fine-tuned ResNet-50")]:
            g = e3[(e3["mode"] == mode) & (e3.dataset == ds) & (e3.anchor_law == "micro") & (e3.sampler == "uniform")]
            if len(g):
                put(lab, ds, float(g["micro.P@10"].mean()), float(g["micro.AP"].mean()))
    order_free = ["Random ranking", "Lazy list (labels only)"]
    order_enc = [ENC_LABEL[e] for e in ENCODERS if ENC_LABEL[e] in rows]
    order_tr = [r for r in ["Trained head", "Fine-tuned ResNet-50"] if r in rows]
    # bold: best per column among the rankers that use no training on the target data (free + frozen)
    cand = order_free + order_enc
    cols = {}
    for ds in dss:
        for j in range(2):
            vals = [rows[r].get(ds, (np.nan, np.nan))[j] for r in cand]
            cols[(ds, j)] = _bold_best(vals)
    lines = []
    lines.append(r"\begin{tabular}{@{}l" + "cc" * len(dss) + r"@{}}")
    lines.append(r"\toprule")
    lines.append(" & " + " & ".join(r"\multicolumn{2}{c}{" + DS_NAME[d] + "}" for d in dss) + r" \\")
    lines.append("".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(dss))))
    lines.append("Method & " + " & ".join(["P@10 & mAP"] * len(dss)) + r" \\")
    lines.append(r"\midrule")

    def emit(rnames, bolded):
        for r in rnames:
            cells = []
            for ds in dss:
                for j in range(2):
                    if bolded:
                        i = cand.index(r)
                        cells.append(cols[(ds, j)][i])
                    else:
                        cells.append(_f3(rows[r].get(ds, (np.nan, np.nan))[j]))
            lines.append(r + " & " + " & ".join(cells) + r" \\")

    emit(order_free, True)
    lines.append(r"\midrule")
    emit(order_enc, True)
    lines.append(r"\midrule")
    emit(order_tr, False)
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out / "tab_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r in order_free + order_enc + order_tr:
        log.append("[Tab main] " + r + ": " + ", ".join(
            f"{d} P@10={rows[r].get(d, (np.nan, np.nan))[0]:.3f} mAP={rows[r].get(d, (np.nan, np.nan))[1]:.3f}"
            for d in dss))


def tab_rules(data: dict, out: Path, log: list[str]):
    """Appendix: every dataset and relevance rule, random / lazy / each frozen encoder, P@10 and mAP."""
    t = main_table(data)
    lines = [r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
             r" & & \multicolumn{4}{c}{P@10} & \multicolumn{3}{c}{mAP} \\",
             r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}",
             r"Dataset & Rule & Random & Lazy & Enc.\ min & Enc.\ max & Lazy & Enc.\ min & Enc.\ max \\",
             r"\midrule"]
    prev = None
    for _, r in t.iterrows():
        ds = DS_NAME[r.ds] if r.ds != prev else ""
        if prev is not None and r.ds != prev:
            lines.append(r"\addlinespace[2pt]")
        prev = r.ds
        ev, em = np.array(r.enc_P10), np.array(r.enc_mAP)
        lp = (r"\textbf{" + _f3(r.lazy_P10) + "}") if r.lazy_P10 > ev.max() else _f3(r.lazy_P10)
        lm = (r"\textbf{" + _f3(r.lazy_mAP) + "}") if r.lazy_mAP > em.max() else _f3(r.lazy_mAP)
        lines.append(f"{ds} & {RULE_NAME[r.rule]} & {_f3(r.rand_P10)} & {lp} & {_f3(ev.min())} & {_f3(ev.max())} & "
                     f"{lm} & {_f3(em.min())} & {_f3(em.max())} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_rules.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.append(f"[Tab rules] {len(t)} dataset/rule rows written")


def _e6_best_encoder(data: dict, ds: str, protocol: str, metric: str) -> str:
    c = data["e6_cells"]
    g = c[(c.dataset == ds) & (c.protocol == protocol) & (c.metric == metric) & c.ranker.isin([f"encoder.{e}" for e in ENCODERS])]
    return g.loc[g["mean"].idxmax(), "ranker"]


def _e6_cell(data: dict, ds: str, who: str, protocol: str, metric: str) -> pd.Series:
    c = data["e6_cells"]
    name = _e6_best_encoder(data, ds, protocol, metric) if who == "best" else who
    return c[(c.dataset == ds) & (c.protocol == protocol) & (c.metric == metric) & (c.ranker == name)].iloc[0]


def _e6_lazy_vs_best(data: dict, ds: str, lazy: str, metric: str, protocol: str) -> pd.Series:
    d = data["e6_diffs"]
    best = _e6_best_encoder(data, ds, protocol, metric)
    return d[(d.dataset == ds) & (d.protocol == protocol) & (d.metric == metric) & (d.lazy == lazy) & (d.versus == best)].iloc[0]


def log_e6(data: dict, log: list[str]):
    """Numbers behind the text: query permutation (share of the P@10 gain kept without the query) and the
    patient-level intervals of the Free ratio and of the lazy-vs-model differences."""
    if "e6_perm" in data:
        pm = data["e6_perm"]
        x = pm[(pm.metric == "P@10") & (pm.protocol == "micro")]
        for _, r in x[x.ranker.isin(["head", "finetune"] + [f"encoder.{e}" for e in ENCODERS])].iterrows():
            log.append(f"[E6 permutation] {r.dataset} {r.ranker}: P@10 {r.true:.3f} -> {r.perm_mean:.3f} permuted "
                       f"(random {r.random:.3f}), keeps {r.survives:.3f} of its gain; lazy list reaches {r.lazy_share:.3f}")
    if "e6_free" in data:
        f = data["e6_free"]
        x = f[(f.protocol == "micro") & (f.metric == "P@10") & (f.lazy == "lazy_common") & f.model.isin(["head", "finetune"])]
        for _, r in x.iterrows():
            log.append(f"[E6 bootstrap] Free P@10 {r.dataset} vs {r.model}: {r.free_share:.2f} "
                       f"patient 95% [{r.patient_lo:.2f}, {r.patient_hi:.2f}]")
        d = data["e6_diffs"]
        x = d[d.versus.isin(["head", "finetune"]) & (((d.protocol == "micro") & (d.lazy == "lazy_common") & d.metric.isin(["P@10", "AP"]))
                                                     | ((d.protocol == "macro") & (d.lazy == "lazy_rare") & (d.metric == "AP")))]
        for _, r in x.iterrows():
            log.append(f"[E6 bootstrap] {r.dataset} {r.protocol} {r.metric}: {r.lazy} - {r.versus} = {r.difference:+.3f} "
                       f"patient 95% [{r.patient_lo:+.3f}, {r.patient_hi:+.3f}]")
        info = data["e6_cells"].groupby("dataset").size()
        log.append(f"[E6 bootstrap] cells per dataset: {dict(info)}")


def tab_results(data: dict, out: Path, log: list[str]):
    """Main results table: label-only ceilings, and the lazy lists against the best frozen encoder and the trained head
    under P@10, mAP and class-balanced mAP (primary rule, test queries), with the free share of the head's P@10 gain."""
    V = spider_values(data)
    e0 = data["e0"]
    e0t = e0[e0.scope == "test_vs_train"]
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    bold = lambda v, win: (r"\textbf{" + f3(v) + "}") if win else f3(v)  # noqa: E731
    lines = [r"\begin{tabular}{@{}lcccccccccccccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{$\Lam$ (nats)} & \multicolumn{5}{c}{P@10} & \multicolumn{3}{c}{mAP}"
             r" & \multicolumn{3}{c}{class-balanced mAP} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-9}\cmidrule(lr){10-12}\cmidrule(lr){13-15}",
             r"Dataset & $\pm$ & pair & macro & Rand. & Lazy & Enc. & Head & Free"
             r" & Lazy & Enc. & Head & Lazy & Enc. & Head \\",
             r"\midrule"]
    shares = []
    boot = "e6_cells" in data
    dag = r"$^\dagger$"
    for ds in SPIDER_DS:
        z = e0t[(e0t.dataset == ds) & (e0t.rule == PRIMARY[ds])].iloc[0]
        v = V[ds]
        g = lambda who, key: v[(who, key)]  # noqa: E731
        rnd, lz, fr, hd = g("random", "micro.P@10"), g("common", "micro.P@10"), g("enc_hi", "micro.P@10"), g("head", "micro.P@10")
        mlz, mfr, mhd = g("common", "micro.mAP"), g("enc_hi", "micro.mAP"), g("head", "micro.mAP")
        blz, bfr, bhd = g("rare", "macro.mAP"), g("enc_hi", "macro.mAP"), g("head", "macro.mAP")
        sh = (lz - rnd) / (hd - rnd)
        shares.append((DS_NAME[ds], sh))
        free = f"{sh:.2f}"
        unres = {}
        if boot:  # largest 95% patient-level half-width among the micro scores of the row
            hw = max(_e6_cell(data, ds, who, "micro", m)["patient_halfwidth"]
                     for who in ("lazy_common", "best", "head") for m in ("P@10", "AP"))
            for key, (lzname, m, p) in {"p10": ("lazy_common", "P@10", "micro"), "map": ("lazy_common", "AP", "micro"),
                                        "bal": ("lazy_rare", "AP", "macro")}.items():
                r = _e6_lazy_vs_best(data, ds, lzname, m, p)
                unres[key] = not bool(r["patient_excludes_0"])
                log.append(f"[Tab results] {ds} {p} {m}: {lzname} - {r['versus']} = {r['difference']:+.3f}, "
                           f"patient 95% [{r['patient_lo']:+.3f}, {r['patient_hi']:+.3f}]")
        else:
            hw = np.sqrt(np.log(2 / 0.05) / (2 * z["n_valid_queries"]))  # 95% Hoeffding half-width of a micro average
        mark = lambda k: dag if unres.get(k) else ""  # noqa: E731
        lines.append(f"{DS_NAME[ds]} & {f3(hw)} & {z['Lambda.pair.uniform']:.2f} & {z['Lambda.macro.uniform']:.2f} & {f3(rnd)} & "
                     f"{bold(lz, lz > fr)}{mark('p10') if lz > fr else ''} & {bold(fr, fr >= lz)}{mark('p10') if fr >= lz else ''} & "
                     f"{f3(hd)} & {free} & "
                     f"{bold(mlz, mlz > mfr)}{mark('map') if mlz > mfr else ''} & {bold(mfr, mfr >= mlz)}{mark('map') if mfr >= mlz else ''} & "
                     f"{f3(mhd)} & "
                     f"{bold(blz, blz > bfr)}{mark('bal') if blz > bfr else ''} & {bold(bfr, bfr >= blz)}{mark('bal') if bfr >= blz else ''} & "
                     f"{f3(bhd)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.append("[Tab results] free share of the head's P@10 gain: " + ", ".join(f"{n} {sh:.2f}" for n, sh in shares))
    # does the label-only ceiling rank the benchmarks by their free part? (all 23 dataset/rule combinations)
    ratio = e0t["P@10.micro.fixed_best"] / e0t["P@10.micro.random"]
    gain = e0t["P@10.micro.fixed_best"] - e0t["P@10.micro.random"]
    lam = e0t["Lambda.pair.uniform"]
    log.append(f"[Tab results] Spearman(Lambda_pair, lazy/random P@10) = {lam.rank().corr(ratio.rank()):.2f}, "
               f"Spearman(Lambda_pair, lazy - random P@10) = {lam.rank().corr(gain.rank()):.2f}, n = {len(e0t)}")



METRIC_ROWS = [("P@10", "P@10"), ("AP@10", "AP@10"), ("NDCG@10", "NDCG@10"), ("mAP", "mAP")]
DS_SHORT = {"isic2019": "ISIC", "breakhis": "BreakHis", "cbis_ddsm": "DDSM", "rfmid": "RFMiD",
            "vindr_cxr": "VinDr", "chexpert": "CheXpert"}


def fig_metrics_range(data: dict, out: Path, log: list[str]):
    """Figure 2: per metric (rows) and weighting (columns), the frozen-encoder range as a bar and the two lazy lists,
    the trained head and a random ranking as markers, for the six datasets with images (primary rule, test)."""
    V = spider_values(data)
    fig, axes = plt.subplots(len(METRIC_ROWS), 2, figsize=(TEXT_W, 3.25), sharex=True, sharey=True)
    xs = np.arange(len(SPIDER_DS))
    bw = 0.62
    for j, (w, wname) in enumerate((("micro", "micro averaging"), ("macro", "class-balanced averaging"))):
        for i, (m, mname) in enumerate(METRIC_ROWS):
            ax = axes[i, j]
            key = f"{w}.{m}"
            for x, ds in zip(xs, SPIDER_DS):
                lo, hi = V[ds][("enc_lo", key)], V[ds][("enc_hi", key)]
                ax.add_patch(Rectangle((x - bw / 2, lo), bw, max(hi - lo, 0.006), facecolor=_tint(BLUE, 0.72),
                                       edgecolor=BLUE, linewidth=0.6, zorder=2))
                ax.plot([x - bw / 2, x + bw / 2], [V[ds][("random", key)]] * 2, color=INK, lw=0.9,
                        ls=(0, (1.2, 1.2)), zorder=3)
                ax.plot(x - 0.19, V[ds][("common", key)], "o", ms=4.2, color=ORANGE, mec="white", mew=0.5, zorder=5)
                ax.plot(x + 0.19, V[ds][("rare", key)], "D", ms=3.8, color=VIOLET, mec="white", mew=0.5, zorder=5)
                hv = V[ds][("head", key)]
                if np.isfinite(hv):
                    ax.plot(x, hv, "s", ms=3.6, color=AQUA, mec="white", mew=0.5, zorder=4)
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_yticklabels(["0", "0.5", "1"])
            ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            ax.set_xlim(-0.55, len(SPIDER_DS) - 0.45)
            ax.tick_params(axis="both", length=0, labelsize=6.8, pad=2)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if j == 0:
                ax.set_ylabel(mname, fontsize=7.5, labelpad=3)
            if i == 0:
                ax.set_title(wname, fontsize=8, color=INK, pad=3)
        axes[-1, j].set_xticks(xs)
        axes[-1, j].set_xticklabels([DS_SHORT[d] for d in SPIDER_DS], fontsize=6.8)
    handles = [Line2D([], [], ls="none", marker="o", ms=4.2, color=ORANGE, mec="white", mew=0.5,
                      label="lazy list, common first"),
               Line2D([], [], ls="none", marker="D", ms=3.8, color=VIOLET, mec="white", mew=0.5,
                      label="lazy list, rare first"),
               Patch(facecolor=_tint(BLUE, 0.72), edgecolor=BLUE, linewidth=0.6, label="frozen encoders (range)"),
               Line2D([], [], ls="none", marker="s", ms=3.6, color=AQUA, mec="white", mew=0.5, label="trained head"),
               Line2D([], [], color=INK, lw=0.9, ls=(0, (1.2, 1.2)), label="random ranking")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.945), ncol=5, fontsize=6.8,
               handlelength=1.4, handletextpad=0.4, columnspacing=1.1, frameon=False)
    fig.subplots_adjust(hspace=0.16, wspace=0.06, top=0.9)
    save(fig, out, "fig_metrics")
    # numbers behind the caption
    for w, m in (("micro", "P@10"), ("micro", "mAP"), ("macro", "mAP"), ("micro", "AP@10"), ("micro", "NDCG@10"),
                 ("macro", "P@10"), ("macro", "AP@10"), ("macro", "NDCG@10")):
        key = f"{w}.{m}"
        above_c = [DS_SHORT[d] for d in SPIDER_DS if V[d][("common", key)] > V[d][("enc_hi", key)]]
        above_r = [DS_SHORT[d] for d in SPIDER_DS if V[d][("rare", key)] > V[d][("enc_hi", key)]]
        above_h = [DS_SHORT[d] for d in SPIDER_DS if max(V[d][("common", key)], V[d][("rare", key)]) > V[d][("head", key)]]
        log.append(f"[Fig metrics] {key}: common>enc {len(above_c)} {above_c}; rare>enc {len(above_r)} {above_r}; "
                   f"best lazy>head {above_h}")


# ----------------------------------------------------------------------------- predictions of Section 3.3
T3_ROWS = [("in-batch negatives lower $\\beta$", "T3b-1 "),
           ("in-batch negatives lower $S_{\\mathrm{pop}}$", "T3b-1cf"),
           ("$\\log Q$ moves $\\beta$ back", "T3b-2 "),
           ("$\\log Q$ moves $S_{\\mathrm{pop}}$ back", "T3b-2cf"),
           ("best sampler reverses, micro $L_{1024}$", "T3b-3 preferred sampler reverses (micro"),
           ("best sampler reverses, pair $L_{1024}$", "T3b-3 preferred sampler reverses (pair")]


def fig_predictions(data: dict, out: Path, log: list[str]):
    """Appendix: number of training settings (dataset x anchor order) in which each prediction of Section 3.3
    holds, fails or is unresolved by the paired bootstrap, for the projection heads and fine-tuning
    (counts from results/e3/*/theorem3_checks.csv)."""
    t3 = data["t3"]
    counts = {}
    for mode in ("head", "finetune"):
        for label, prefix in T3_ROWS:
            sel = t3[(t3["mode"] == mode) & t3.check.str.startswith(prefix)]
            counts[(mode, label)] = tuple(int((sel.status == st).sum()) for st in ("held", "failed", "unresolved"))
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 1.55), sharey=True,
                             gridspec_kw={"width_ratios": [8, 4], "wspace": 0.05})
    ys = np.arange(len(T3_ROWS))[::-1]
    cols = {"held": BLUE, "failed": ORANGE, "unresolved": _tint(INK2, 0.65)}
    for ax, mode, title in ((axes[0], "head", "projection heads"), (axes[1], "finetune", "fine-tuned networks")):
        for y, (label, _) in zip(ys, T3_ROWS):
            held, failed, unres = counts[(mode, label)]
            left = 0
            for v, name in ((held, "held"), (failed, "failed"), (unres, "unresolved")):
                if v:
                    ax.barh(y, v, left=left, height=0.62, color=cols[name], edgecolor="white", linewidth=0.8, zorder=2)
                left += v
            ax.text(left + 0.12, y, f"{held}/{held + failed + unres}", va="center", ha="left", fontsize=6.6, color=INK)
        n = max(sum(counts[(mode, label)]) for label, _ in T3_ROWS)
        ax.set_xlim(0, n + 1.1)
        ax.set_xticks(range(0, n + 1, 2 if n > 4 else 1))
        ax.tick_params(axis="both", length=0, labelsize=6.8, pad=2)
        ax.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(title, fontsize=7.3, color=INK, pad=3)
        ax.set_xlabel("training settings", fontsize=7)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[0] for r in T3_ROWS], fontsize=7)
    handles = [Patch(facecolor=cols[c], label=c) for c in ("held", "failed", "unresolved")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.6, 0.99), ncol=3, fontsize=6.8,
               handlelength=1.2, handletextpad=0.4, columnspacing=1.0, frameon=False)
    save(fig, out, "fig_predictions")
    for (mode, label), c in counts.items():
        log.append(f"[Fig predictions] {mode:8s} {label}: held/failed/unresolved = {c}")


# ----------------------------------------------------------------------------- spider (radar) plots
SPIDER_DS = ["isic2019", "breakhis", "cbis_ddsm", "rfmid", "vindr_cxr", "chexpert"]
SPIDER_DS_LABEL = {"isic2019": "ISIC 2019", "breakhis": "BreakHis", "cbis_ddsm": "CBIS-DDSM", "rfmid": "RFMiD",
                   "vindr_cxr": "VinDr-CXR", "chexpert": "CheXpert"}


def _angles(n: int) -> np.ndarray:
    return np.linspace(0, 2 * np.pi, n, endpoint=False)


def _spider_frame(ax, labels, rmax, rticks, rmin=0.0, label_pad=1.13, fontsize=6.6, tick_fmt="{:.2g}"):
    """Polygon-style radar frame: straight grid polygons, spokes, axis labels outside, radial ticks on one spoke."""
    n = len(labels)
    th = _angles(n)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(rmin, rmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)
    ax.grid(False)
    ax.set_facecolor("none")
    thc = np.append(th, th[0])
    for r in rticks:  # spider grid drawn in a mid grey so that it stays visible in print
        ax.plot(thc, np.full_like(thc, r), color=SPIDER_GRID, lw=0.75, zorder=0)
    ax.plot(thc, np.full_like(thc, rmax), color=SPIDER_EDGE, lw=0.95, zorder=0)
    for t in th:
        ax.plot([t, t], [rmin, rmax], color=SPIDER_GRID, lw=0.75, zorder=0)
    for t, lab in zip(th, labels):
        deg = (90 - np.degrees(t)) % 360  # screen angle of the spoke
        ha = "center" if abs(np.cos(np.radians(deg))) < 0.3 else ("left" if np.cos(np.radians(deg)) > 0 else "right")
        va = "center" if abs(np.sin(np.radians(deg))) < 0.3 else ("bottom" if np.sin(np.radians(deg)) > 0 else "top")
        ax.text(t, rmin + (rmax - rmin) * label_pad, lab, ha=ha, va=va, fontsize=fontsize, color=INK)
    tick_th = np.pi / n  # radial tick labels halfway between the first two spokes, where no data are drawn
    for r in rticks:
        ax.text(tick_th, r, tick_fmt.format(r), ha="center", va="center", fontsize=5.2, color=INK2, zorder=5,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))



def _polar_row(n_cols: int, radius_in: float, fig_h: float, centre_y_in: float, titles: list[str],
               title_gap_in: float = 0.30):
    """A row of equal polar axes placed by hand, so that the radar size and the space for labels are controlled."""
    fig = plt.figure(figsize=(TEXT_W, fig_h))
    axes = []
    for i in range(n_cols):
        cx = TEXT_W * (i + 0.5) / n_cols
        ax = fig.add_axes([(cx - radius_in) / TEXT_W, (centre_y_in - radius_in) / fig_h,
                           2 * radius_in / TEXT_W, 2 * radius_in / fig_h], projection="polar")
        axes.append(ax)
        fig.text(cx / TEXT_W, (centre_y_in + radius_in + title_gap_in) / fig_h, titles[i], ha="center", va="bottom",
                 fontsize=8, color=INK)
    return fig, axes

def _poly(ax, vals, color, lw=1.2, ls="-", marker="o", ms=2.6, fill=None, zorder=3, label=None):
    th = _angles(len(vals))
    v = np.asarray(vals, dtype=float)
    ok = np.isfinite(v)
    if ok.all():
        thc, vc = np.append(th, th[0]), np.append(v, v[0])
        ax.plot(thc, vc, color=color, lw=lw, ls=ls, zorder=zorder, label=label, solid_joinstyle="round")
        if fill is not None:
            ax.fill(thc, vc, color=color, alpha=fill, lw=0, zorder=zorder - 1)
    if marker:
        ax.plot(th[ok], v[ok], ls="none", marker=marker, ms=ms, color=color, mec="white", mew=0.5, zorder=zorder + 1,
                label=label if not ok.all() else None)


def _band(ax, lo, hi, color, alpha=0.20, zorder=1, label=None):
    """Shaded ring between two polygons (the range of the frozen encoders)."""
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    th = _angles(len(lo))
    outer = list(zip(np.append(th, th[0]), np.append(hi, hi[0])))
    inner = list(zip(np.append(th, th[0])[::-1], np.append(lo, lo[0])[::-1]))
    verts = outer + inner
    codes = ([MPath.MOVETO] + [MPath.LINETO] * (len(outer) - 1) + [MPath.MOVETO] + [MPath.LINETO] * (len(inner) - 1))
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, alpha=alpha, edgecolor="none", zorder=zorder,
                           label=label))
    for edge in (lo, hi):
        ax.plot(np.append(th, th[0]), np.append(edge, edge[0]), color=color, lw=0.5, alpha=0.7, zorder=zorder)


def spider_values(data: dict) -> dict:
    """Per dataset (primary rule, test queries): random, lazy lists, frozen-encoder range, trained head, fine-tuned."""
    e0, e1, e2, e3 = data["e0"], data["e1"], data["e2"], data["e3"]
    e1t, e2t = e1[e1.split == "test"], e2[e2.split == "test"]
    e0t = e0[e0.scope == "test_vs_train"]
    out = {}
    for ds in SPIDER_DS:
        rule = PRIMARY[ds]
        r = {}
        z = e0t[(e0t.dataset == ds) & (e0t.rule == rule)]
        rnd = e1t[(e1t.ds == ds) & (e1t.rule == rule) & (e1t.sc == "random")]
        common = e1t[(e1t.ds == ds) & (e1t.rule == rule) & (e1t.sc == "degreepop_train.pair")]
        rare = e1t[(e1t.ds == ds) & (e1t.rule == rule) & (e1t.sc == "degreepop_train.macro")]
        enc = e2t[(e2t.dataset == ds) & (e2t.rule == rule) & (e2t.encoder.isin(ENCODERS))]
        head = e3[(e3["mode"] == "head") & (e3.dataset == ds) & (e3.anchor_law == "micro") & (e3.sampler == "uniform")]
        ft = e3[(e3["mode"] == "finetune") & (e3.dataset == ds) & (e3.anchor_law == "micro") & (e3.sampler == "uniform")]
        for w in ("micro", "macro"):
            for m in ("P@10", "AP@10", "NDCG@10"):
                key = f"{w}.{m}"
                r[("random", key)] = float(rnd[key].iloc[0])
                r[("common", key)] = float(common[key].iloc[0])
                r[("rare", key)] = float(rare[key].iloc[0])
                r[("enc_lo", key)], r[("enc_hi", key)] = float(enc[key].min()), float(enc[key].max())
                r[("head", key)] = float(head[key].mean()) if len(head) else np.nan
                r[("ft", key)] = float(ft[key].mean()) if len(ft) else np.nan
            key = f"{w}.mAP"
            r[("random", key)] = float(rnd[f"{w}.AP"].iloc[0])
            r[("common", key)] = float(common[f"{w}.AP"].iloc[0])
            r[("rare", key)] = float(rare[f"{w}.AP"].iloc[0])
            r[("enc_lo", key)], r[("enc_hi", key)] = float(enc[key].min()), float(enc[key].max())
            r[("head", key)] = float(head[f"{w}.AP"].mean()) if len(head) else np.nan
            r[("ft", key)] = float(ft[f"{w}.AP"].mean()) if len(ft) else np.nan
        # expected P@10 of a random ranking (as in Table 2) for the micro P@10 axis
        r[("random", "micro.P@10")] = float(z["P@10.micro.random"].iloc[0])
        if "random_exact" in data:  # exact expectation on every axis
            for w in ("micro", "macro"):
                for m in ("P@10", "AP@10", "NDCG@10", "mAP"):
                    r[("random", f"{w}.{m}")] = random_exact(data, ds, rule, w, m)
        out[ds] = r
    return out


def fig_spider_datasets(data: dict, out: Path, log: list[str]):
    """Spider plots across the six datasets: (a) P@10, (b) mAP, both micro-averaged, with the common-first lazy list,
    and (c) class-balanced (macro) mAP with the rare-first lazy list."""
    V = spider_values(data)
    labels = [SPIDER_DS_LABEL[d] for d in SPIDER_DS]
    panels = [("micro.P@10", "common", "(a) P@10", "lazy list, common images first"),
              ("micro.mAP", "common", "(b) mAP", "lazy list, common images first"),
              ("macro.mAP", "rare", "(c) Class-balanced mAP", "lazy list, rare images first")]
    fig, axes = _polar_row(3, 0.5, 1.93, 0.5 + 0.50, [p[2] for p in panels], title_gap_in=0.25)
    for ax, (key, lazy, title, _) in zip(axes, panels):
        _spider_frame(ax, labels, 1.0, [0.25, 0.5, 0.75], label_pad=1.1, fontsize=6.3)
        g = lambda who: [V[d][(who, key)] for d in SPIDER_DS]  # noqa: E731
        _band(ax, g("enc_lo"), g("enc_hi"), BLUE, alpha=0.22, zorder=1)
        _poly(ax, g("random"), REF, lw=0.9, ls=(0, (3, 2)), marker=None, zorder=2)
        _poly(ax, g("head"), AQUA, lw=1.1, marker="s", ms=2.4, zorder=3)
        _poly(ax, g(lazy), ORANGE if lazy == "common" else VIOLET, lw=1.5, marker="o", ms=2.8, zorder=4)
        lz, lo, hi, hd = np.array(g(lazy)), np.array(g("enc_lo")), np.array(g("enc_hi")), np.array(g("head"))
        log.append(f"[Fig spider datasets] {key} lazy={lazy}: above every frozen encoder on "
                   f"{int((lz > hi).sum())}/6 ({', '.join(d for d, a in zip(SPIDER_DS, lz > hi) if a)}); "
                   f"above trained head on {int((lz > hd).sum())}/6; values " +
                   ", ".join(f"{d}={v:.3f} (enc {a:.3f}-{b:.3f}, head {h:.3f})" for d, v, a, b, h in
                             zip(SPIDER_DS, lz, lo, hi, hd)))
    handles = [Line2D([], [], color=ORANGE, lw=1.5, marker="o", ms=3, mec="white", mew=0.5,
                      label="Lazy list, common images first (a, b)"),
               Line2D([], [], color=VIOLET, lw=1.5, marker="o", ms=3, mec="white", mew=0.5,
                      label="Lazy list, rare images first (c)"),
               Patch(facecolor=BLUE, alpha=0.3, edgecolor=BLUE, lw=0.5, label="Range of the five frozen encoders"),
               Line2D([], [], color=AQUA, lw=1.1, marker="s", ms=2.8, mec="white", mew=0.5,
                      label="Trained projection head"),
               Line2D([], [], color=REF, lw=0.9, ls=(0, (3, 2)), label="Random ranking")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=6.8,
               handlelength=1.8, columnspacing=1.4, frameon=False)
    save(fig, out, "fig_spider_datasets")


def fig_spider_training(data: dict, out: Path, log: list[str]):
    """(a) popularity sensitivity beta_CF per dataset of frozen encoders, trained heads and fine-tuned networks;
    (b, c) popularity slope beta of the trained heads per negative sampler, with anchors drawn per image and per
    relevant pair."""
    bcf, e3 = data["bcf"], data["e3"]
    b = bcf[(bcf.protocol == "pair") & (bcf.defined == True)]  # noqa: E712
    b = b[b.K == b.K.max()]
    fro = b[(b.experiment == "e2") & b.model.str.startswith("enc.") & ~b.model.str.contains("resnet50_random")]
    fro = fro[fro.apply(lambda r: r.rule == PRIMARY.get(r.dataset), axis=1)]
    hd = b[(b.experiment == "e3") & b.model.str.startswith("e3.head")]
    ft = b[(b.experiment == "e3") & b.model.str.startswith("e3.finetune")]
    med = lambda t: [float(t[t.dataset == d].beta.median()) if (t.dataset == d).any() else np.nan  # noqa: E731
                     for d in SPIDER_DS]
    labels = [SPIDER_DS_LABEL[d] for d in SPIDER_DS]
    fig, axes = _polar_row(3, 0.5, 2.0, 0.5 + 0.56, [r"(a) Popularity sensitivity $S_{\mathrm{pop}}$",
                                                        r"(b) Slope $\beta$, anchors per image",
                                                        r"(c) Slope $\beta$, anchors per relevant pair"])
    ax = axes[0]
    _spider_frame(ax, labels, 1.2, [0.3, 0.6, 0.9], label_pad=1.1, fontsize=6.3)
    th = _angles(6)
    ax.plot(np.append(th, th[0]), np.ones(7), color=ORANGE, lw=0.9, ls=(0, (4, 2)), zorder=2)
    _poly(ax, med(fro), BLUE, lw=1.2, marker="o", ms=2.6, zorder=3)
    _poly(ax, med(hd), AQUA, lw=1.2, marker="s", ms=2.6, zorder=4)
    _poly(ax, med(ft), VIOLET, lw=1.2, marker="D", ms=2.8, zorder=5)
    log.append("[Fig spider training a] median beta_CF per dataset: " + "; ".join(
        f"{d}: frozen {f:.3f}, head {h:.3f}, finetune {t:.3f}" for d, f, h, t in zip(SPIDER_DS, med(fro), med(hd), med(ft))))
    log.append(f"[Fig spider training a] pooled medians: frozen {fro.beta.median():.3f} (n={len(fro)}), "
               f"head {hd.beta.median():.3f} (n={len(hd)}), finetune {ft.beta.median():.3f} (n={len(ft)})")

    s = e3[e3["mode"] == "head"].groupby(["dataset", "anchor_law", "sampler"]).beta_implied.mean()
    samplers = [("uniform", REF, "-", "o"), ("inbatch", BLUE, "-", "o"), ("inbatch_logq", AQUA, "-", "s"),
                ("pop", ORANGE, "-", "D")]
    for ax, (anchor, title) in zip(axes[1:], [("micro", "(b) Anchors drawn per image"),
                                              ("pair", "(c) Anchors drawn per relevant pair")]):
        _spider_frame(ax, labels, 0.45, [0.15, 0.3], rmin=-0.03, label_pad=1.1, fontsize=6.3)
        for smp, col, ls, mk in samplers:
            v = [float(s.get((d, anchor, smp), np.nan)) for d in SPIDER_DS]
            _poly(ax, v, col, lw=1.15 if smp != "uniform" else 1.0, ls=ls, marker=mk, ms=2.5,
                  zorder=3 if smp == "uniform" else 4)
            log.append(f"[Fig spider training {title[:3]}] {anchor} {smp}: " +
                       ", ".join(f"{d}={x:.3f}" for d, x in zip(SPIDER_DS, v)))
    handles = [Line2D([], [], color=BLUE, lw=1.2, marker="o", ms=3, mec="white", mew=0.5, label="Frozen encoders (a)"),
               Line2D([], [], color=AQUA, lw=1.2, marker="s", ms=3, mec="white", mew=0.5, label="Trained heads (a)"),
               Line2D([], [], color=VIOLET, lw=1.2, marker="D", ms=3, mec="white", mew=0.5,
                      label="Fine-tuned ResNet-50 (a)"),
               Line2D([], [], color=ORANGE, lw=0.9, ls=(0, (4, 2)), label="Pure popularity ranker (a)"),
               Line2D([], [], color=REF, lw=1.0, marker="o", ms=3, mec="white", mew=0.5, label="Uniform negatives (b, c)"),
               Line2D([], [], color=BLUE, lw=1.15, marker="o", ms=3, mec="white", mew=0.5, label="In-batch (b, c)"),
               Line2D([], [], color=AQUA, lw=1.15, marker="s", ms=3, mec="white", mew=0.5,
                      label=r"In-batch with $\log Q$ (b, c)"),
               Line2D([], [], color=ORANGE, lw=1.15, marker="D", ms=3, mec="white", mew=0.5,
                      label="Popularity negatives (b, c)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=6.5,
               handlelength=1.8, columnspacing=1.0, frameon=False)
    save(fig, out, "fig_spider_training")


def fig_spider_metrics(data: dict, out: Path, log: list[str]):
    """Figure 2: one spider plot per dataset over eight metrics (four ranking metrics, micro and class-balanced),
    drawn large with thick lines so that each series stays readable."""
    V = spider_values(data)
    keys = ["micro.P@10", "micro.AP@10", "micro.NDCG@10", "micro.mAP",
            "macro.mAP", "macro.NDCG@10", "macro.AP@10", "macro.P@10"]
    lab = {"P@10": "P@10", "AP@10": "AP@10", "NDCG@10": "NDCG@10", "mAP": "mAP"}
    labels = [lab[k.split(".", 1)[1]] + ("" if k.startswith("micro") else "$^{\\mathrm{bal}}$") for k in keys]
    fig_h, R = 3.68, 0.52
    rows_y = (2.78, 1.12)
    fig = plt.figure(figsize=(TEXT_W, fig_h))
    axes = []
    for i, ds in enumerate(SPIDER_DS):
        cx, cy = TEXT_W * ((i % 3) + 0.5) / 3, rows_y[0] if i < 3 else rows_y[1]
        axes.append(fig.add_axes([(cx - R) / TEXT_W, (cy - R) / fig_h, 2 * R / TEXT_W, 2 * R / fig_h],
                                 projection="polar"))
        fig.text(cx / TEXT_W, (cy + R + 0.21) / fig_h, SPIDER_DS_LABEL[ds], ha="center", va="bottom", fontsize=8.5,
                 color=INK)
    for ax, ds in zip(axes, SPIDER_DS):
        _spider_frame(ax, labels, 1.0, [0.25, 0.5, 0.75], label_pad=1.09, fontsize=6.3)
        g = lambda who: [V[ds][(who, k)] for k in keys]  # noqa: E731
        _band(ax, g("enc_lo"), g("enc_hi"), BLUE, alpha=0.30, zorder=1)
        _poly(ax, g("random"), INK2, lw=1.0, ls=(0, (1.2, 1.4)), marker=None, zorder=2)
        _poly(ax, g("head"), AQUA, lw=1.5, marker="s", ms=3.2, zorder=3)
        _poly(ax, g("common"), ORANGE, lw=1.9, marker="o", ms=3.6, zorder=5)
        _poly(ax, g("rare"), VIOLET, lw=1.9, marker="D", ms=3.2, zorder=5)
    handles = [Line2D([], [], color=ORANGE, lw=1.9, marker="o", ms=4, mec="white", mew=0.5,
                      label="lazy list, common images first"),
               Line2D([], [], color=VIOLET, lw=1.9, marker="D", ms=3.6, mec="white", mew=0.5,
                      label="lazy list, rare images first"),
               Patch(facecolor=BLUE, alpha=0.35, edgecolor=BLUE, lw=0.6, label="range of the frozen encoders"),
               Line2D([], [], color=AQUA, lw=1.5, marker="s", ms=3.6, mec="white", mew=0.5, label="trained projection head"),
               Line2D([], [], color=INK2, lw=1.0, ls=(0, (1.2, 1.4)), label="random ranking")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=7.2,
               handlelength=2.0, columnspacing=1.4, frameon=False)
    save(fig, out, "fig_spider_metrics")


def tab_convergence(data: dict, out: Path, log: list[str]):
    """Appendix table: contrastive score of the oracle query-blind ranker divided by the ceiling, against K
    (median and range over the dataset and rule combinations with a ceiling of at least 0.05 nats)."""
    o = data["e1"][data["e1"].split == "test"]
    Ks = [16, 64, 256, 1024]
    combos = [("pair", "uniform", "degreepop_oracle.pair", "Pair, uniform"),
              ("macro", "uniform", "degreepop_oracle.macro", "Class-balanced, uniform"),
              ("micro", "balanced", "degreepop_oracle.micro", "Micro, class-balanced")]
    rows, worst = [], 0.0
    for w, law, sc, name in combos:
        ratios, n = {K: [] for K in Ks}, 0
        for _, r in o[o.sc == sc].iterrows():
            lam = r.get(f"Lambda.{w}.{law}", np.nan)
            if not np.isfinite(lam) or lam < 0.05:
                continue
            n += 1
            for K in Ks:
                ratios[K].append(r.get(f"LK.{w}.{law}.K{K}", np.nan) / lam)
            worst = max(worst, abs(r.get(f"LK.{w}.{law}.K1024", np.nan) - lam))
        cells = [f"{np.nanmedian(v):.2f} ({np.nanmin(v):.2f}--{np.nanmax(v):.2f})" for v in ratios.values()]
        rows.append(f"{name} & {n} & " + " & ".join(cells) + r" \\")
        log.append(f"[Tab convergence] {name}: n={n}; " + "; ".join(f"K={K}: {c}" for K, c in zip(Ks, cells)))
    log.append(f"[Tab convergence] max |L_1024 - Lambda| over oracle rows with Lambda>=0.05: {worst:.4f}")
    tex = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
           r"Weighting, candidates & $n$ & $K = 16$ & $K = 64$ & $K = 256$ & $K = 1024$ \\", r"\midrule",
           *rows, r"\bottomrule", r"\end{tabular}"]
    (out / "tab_convergence.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- debiasing at inference
DEBIAS_ENC = ["resnet50_in", "dinov2_vitb14", "clip_vitb16", "biomedclip"]
DEBIAS_LABEL = {"resnet50_in": "ResNet-50", "dinov2_vitb14": "DINOv2", "clip_vitb16": "CLIP", "biomedclip": "BiomedCLIP"}
# one hue per encoder (blue, aqua, yellow, magenta: validated for colour-blind separation as adjacent bars);
# violet stays reserved for the rare-first lazy list, as in the spider plots
DEBIAS_COLOR = {"resnet50_in": BLUE, "dinov2_vitb14": AQUA, "clip_vitb16": "#f2a600", "biomedclip": "#e24d8b"}


def _tint(hex_color: str, amount: float) -> tuple:
    """Mix a colour with white (amount = share of white)."""
    rgb = np.array(matplotlib.colors.to_rgb(hex_color))
    return tuple(rgb + (1.0 - rgb) * amount)


def fig_debias(data: dict, out: Path, log: list[str]):
    """Class-balanced R@10 of each frozen encoder before and after debiasing, divided by that of the
    rare-first lazy list, with the random ranking for reference (test queries, primary rule)."""
    e1, e2b, e0 = data["e1"], data["e2b"], data["e0"]
    dss = [d for d in DS_ORDER if d in PRIMARY]
    fig, ax = plt.subplots(figsize=(TEXT_W, 1.78))
    bw, gap = 0.17, 0.035
    offs = (np.arange(len(DEBIAS_ENC)) - (len(DEBIAS_ENC) - 1) / 2) * (bw + gap)
    ratios, factors, rows = [], [], []
    for i, ds in enumerate(dss):
        rule = PRIMARY[ds]
        lz = e1[(e1.split == "test") & (e1.ds == ds) & (e1.rule == rule) & (e1.sc == "degreepop_train.macro")]
        lazy = float(lz["macro.R@10"].iloc[0])
        ng = e0[(e0.dataset == ds) & (e0.rule == rule) & (e0.scope == "test_vs_train")]["n_gallery"]
        rnd = 10.0 / float(ng.iloc[0])
        ax.plot([i - 0.44, i + 0.44], [rnd / lazy] * 2, color=INK, lw=0.9, ls=(0, (1.0, 1.4)), zorder=6)
        cells = []
        for k, enc in enumerate(DEBIAS_ENC):
            r = e2b[(e2b.ds == ds) & (e2b.enc == enc) & (e2b.rule == rule)].iloc[0]
            p, d = r.plain / lazy, r.debiased / lazy
            x = i + offs[k]
            col = DEBIAS_COLOR[enc]
            ax.bar(x, p, width=bw, color=col, linewidth=0, zorder=3)
            ax.bar(x, d - p, bottom=p, width=bw, color=_tint(col, 0.65), edgecolor=col, linewidth=0.6, zorder=3)
            ratios.append(d)
            factors.append(r.debiased / r.plain)
            cells.append(f"{100 * r.plain:.2f}->{100 * r.debiased:.2f}")
        rows.append(f"{DS_NAME[ds]}: random {100 * rnd:.2f}, lazy {100 * lazy:.2f}, " + ", ".join(cells))
    ax.axhline(1.0, color=VIOLET, lw=1.4, ls=(0, (4, 2)), zorder=5)
    ax.set_xticks(range(len(dss)))
    ax.set_xticklabels([DS_NAME[d] for d in dss])
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_xlim(-0.55, len(dss) - 0.45)
    ax.set_ylim(0, max(2.0, np.ceil(max(ratios) * 4) / 4))
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel("class-balanced R@10\nrelative to the lazy list", fontsize=7.5)
    handles = [Patch(facecolor=DEBIAS_COLOR[e], label=DEBIAS_LABEL[e]) for e in DEBIAS_ENC]
    handles += [Line2D([0], [0], color=VIOLET, lw=1.4, ls=(0, (4, 2)), label="rare-first lazy list"),
                Line2D([0], [0], color=INK, lw=0.9, ls=(0, (1.0, 1.4)), label="random ranking")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6, fontsize=6.6,
              handlelength=1.3, handletextpad=0.4, columnspacing=0.9, borderaxespad=0.2)
    save(fig, out, "fig_debias")
    log.append("[Fig debias] class-balanced R@10 x100, plain->debiased (ResNet-50, DINOv2, CLIP, BiomedCLIP)")
    log.extend("    " + r for r in rows)
    log.append(f"[Fig debias] debiasing factor {min(factors):.2f} to {max(factors):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="the qbc repository (contains results/, with the run logs in logs/ or results/logs/)")
    ap.add_argument("--out", default=Path("figures"), type=Path, help="output folder for the figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load(args.root)
    log: list[str] = []
    # older figures that the paper does not use: only the numbers they print are kept, their files are discarded
    with tempfile.TemporaryDirectory() as tmp:
        for make in (fig_audit, fig_main, fig_training, fig_samplers, fig_selection, fig_convergence,
                     fig_spider_datasets):
            make(data, Path(tmp), log)
    fig_spider_metrics(data, args.out, log)
    tab_results(data, args.out, log)
    log_e6(data, log)
    fig_predictions(data, args.out, log)
    fig_spider_training(data, args.out, log)
    tab_main(data, args.out, log)
    tab_rules(data, args.out, log)
    tab_convergence(data, args.out, log)
    fig_debias(data, args.out, log)
    print("\n".join(log))
    print(f"\nwrote figures to {args.out.resolve()}")


if __name__ == "__main__":
    main()
