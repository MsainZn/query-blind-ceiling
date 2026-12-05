"""E5 (optional): what does the query-blind head look at? P-IBISA saliency in self mode.

For an image x and a model g, learn a low-resolution mask m = sigmoid(theta) (upsampled) so that
the masked image x_m = m * x + (1 - m) * blur(x) keeps g's output:
  loss = align(g(x_m), g(x)) + (beta / k) * ||m||_1 + (phi / k) * TV(m),   k = number of mask cells
align = 1 - cos for vector outputs (the encoder embedding); for the scalar query-blind head
(ridge on frozen features predicting log degree, as in E1) align = (g(x_m) - g(x))^2 / Var_gallery(g).
Several random initialisations per image; the final masks are averaged.
Statistics per image and model: mask mass in the border frame vs centre, mask area, final align;
the blind head and the encoder are compared on the same images (paired Wilcoxon + bootstrap).
Every optimisation step of every init is stored (loss terms), per image, in curves/*.npz.
"""
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as Fnn

from .. import safeio
from ..config import datasets_config
from ..data.images import CachedImages
from ..models.encoders import build_encoder
from .common import get_prepared, graph_for, load_features, pick_device
from .e1_query_blind import safe_log

LOG = logging.getLogger("qbc.e5")


class BlindHead(torch.nn.Module):
    def __init__(self, encoder, mean, scale, w, b):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("w", torch.as_tensor(w, dtype=torch.float32))
        self.b = float(b)

    def forward(self, x):
        f = self.encoder(x).float()
        return (((f - self.mean) / self.scale) @ self.w + self.b)[:, None]


def fit_head(F, y):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(F)
    m = RidgeCV(alphas=np.logspace(-2, 5, 15)).fit(sc.transform(F), y)
    return sc.mean_, np.where(sc.scale_ > 0, sc.scale_, 1.0), m.coef_, m.intercept_, float(m.alpha_)


def tv(m):
    return (m[..., 1:, :] - m[..., :-1, :]).abs().sum() + (m[..., :, 1:] - m[..., :, :-1]).abs().sum()


def gaussian_blur(x, sigma=10.0):
    k = int(2 * round(3 * sigma) + 1)
    t = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).view(1, 1, 1, k)
    c = x.shape[1]
    y = Fnn.conv2d(Fnn.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.expand(c, 1, 1, k), groups=c)
    return Fnn.conv2d(Fnn.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).expand(c, 1, k, 1), groups=c)


def upsample_matrix(n_in: int, n_out: int) -> torch.Tensor:
    """(n_out, n_in) matrix of 1-D linear interpolation (align_corners=False).

    Bilinear upsampling is separable, so interpolate(m, (H, W), "bilinear") == U_H @ m @ U_W^T exactly
    in exact arithmetic. The matmul form has a deterministic CUDA backward; interpolate's uses atomics.
    """
    eye = torch.eye(n_in, dtype=torch.float64)[:, None, :]
    return Fnn.interpolate(eye, size=n_out, mode="linear", align_corners=False)[:, 0, :].T.contiguous().float()


def pibisa(model, x, cfg, seed, var_scalar=1.0):
    """x: (1, 3, H, W) normalised. Returns (masks (I, h, w), curves (I, steps, 4), final align (I,))."""
    h = w = int(cfg.get("mask_res", 14))
    steps, lr = int(cfg.get("steps", 300)), float(cfg.get("lr", 0.1))
    beta, phi, n_init = float(cfg.get("beta", 1.0)), float(cfg.get("phi", 1.0)), int(cfg.get("n_inits", 5))
    k = h * w
    with torch.no_grad():
        target = model(x).float()
        base = gaussian_blur(x, float(cfg.get("blur_sigma", 10.0)))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    Uh = upsample_matrix(h, x.shape[-2]).to(x.device)
    Uw = upsample_matrix(w, x.shape[-1]).to(x.device)
    masks, curves, finals = [], [], []
    for i in range(n_init):
        theta = (torch.randn(1, 1, h, w, generator=gen) * float(cfg.get("init_std", 1.0))).to(x.device).requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=lr)
        cur = np.zeros((steps, 4), dtype=np.float32)
        for t in range(steps):
            m_low = torch.sigmoid(theta)
            m = (Uh @ m_low[0, 0] @ Uw.T)[None, None]  # == bilinear interpolate, deterministic backward
            xm = m * x + (1 - m) * base
            out = model(xm).float()
            if out.shape[1] == 1:
                align = ((out - target) ** 2).mean() / var_scalar
            else:
                align = 1 - Fnn.cosine_similarity(out, target, dim=1).mean()
            l1 = beta / k * m_low.abs().sum()
            tvl = phi / k * tv(m_low)
            loss = align + l1 + tvl
            opt.zero_grad()
            loss.backward()
            opt.step()
            cur[t] = [float(loss), float(align), float(l1), float(tvl)]
        masks.append(torch.sigmoid(theta).detach().cpu().numpy()[0, 0])
        curves.append(cur)
        finals.append(cur[-1, 1])
    return np.stack(masks), np.stack(curves), np.asarray(finals)


def mask_stats(mask: np.ndarray, frame: float = 0.125) -> dict:
    h, w = mask.shape
    bh, bw = max(1, int(round(frame * h))), max(1, int(round(frame * w)))
    border = np.ones_like(mask, dtype=bool)
    border[bh:h - bh, bw:w - bw] = False
    tot = mask.sum() + 1e-12
    return {"border_mass": float(mask[border].sum() / tot), "border_area": float(border.mean()),
            "border_enrichment": float((mask[border].sum() / tot) / border.mean()), "mask_mean": float(mask.mean()),
            "center_mass": float(mask[~border].sum() / tot)}


def run(cfg: dict, dsets=None):
    from scipy.stats import wilcoxon
    dsets = dsets or datasets_config()
    device = pick_device(cfg.get("device", "auto"))
    safeio.apply_determinism()
    for ds in cfg["datasets"]:
        with safeio.keep_going(f"E5 {ds}", experiment="e5", dataset=ds):
            try:
                prep = get_prepared(ds, dsets)
            except FileNotFoundError as e:
                LOG.warning("E5 skips %s: %s", ds, e)
                continue
            enc = cfg.get("encoder", "resnet50_in")
            rule = (cfg.get("rules") or {}).get(ds) or dsets[ds]["rules"][0]
            ucfg = {"dataset": ds, "prepared": prep.dir.name, "encoder": enc, "rule": rule,
                    **{k: cfg.get(k) for k in ("mask_res", "steps", "lr", "beta", "phi", "n_inits", "blur_sigma",
                                               "init_std", "n_images", "seed", "image_size")}}
            unit = safeio.Unit("e5", f"{ds}__{enc}__{rule}", ucfg)
            if unit.done:
                continue
            with unit.attempt_ctx():
                log = safeio.AppendLog(unit.dir, "e5_log", unit.attempt, flush_every=1)
                encoder, tf, info = build_encoder(enc, int(cfg.get("image_size", 224)))
                encoder = encoder.to(device)
                gtr = graph_for(prep, rule, "train", None, 0)
                F = load_features(prep, enc)
                y = safe_log(gtr.dg / gtr.dg.sum())
                hp = unit.path("blind_head.npz")
                if hp.exists():
                    z = np.load(hp)
                    mean, scale, wv, b = z["mean"], z["scale"], z["w"], float(z["b"])
                else:
                    mean, scale, wv, b, alpha = fit_head(F[gtr.g_idx], y)
                    safeio.save_npz_new(hp, mean=mean, scale=scale, w=wv, b=np.array(b), alpha=np.array(alpha))
                head = BlindHead(encoder, mean, scale, wv, b).to(device).eval()
                with torch.no_grad():
                    gv = ((torch.as_tensor(F[gtr.g_idx]) - torch.as_tensor(mean)) / torch.as_tensor(scale)).float() @ torch.as_tensor(wv).float() + b
                var_g = float(gv.var())
                models = {"blind_head": head, "encoder": encoder}
                test = prep.split_idx("test")
                rng = np.random.default_rng(int(cfg.get("seed", 0)))
                pick = np.sort(rng.choice(test, size=min(int(cfg.get("n_images", 200)), len(test)), replace=False))
                if not unit.path("images.npy").exists():
                    safeio.save_npy_new(unit.path("images.npy"), pick)
                images = CachedImages(prep.dir, prep.manifest)
                rows = []
                for j, i in enumerate(pick):
                    x = tf(images.load(int(i)))[None].to(device)
                    for mname, mdl in models.items():
                        p = unit.path("masks", mname, f"{int(i):07d}.npz")
                        if p.exists():
                            z = np.load(p)
                            masks, finals = z["masks"], z["final_align"]
                        else:
                            masks, curves, finals = pibisa(mdl, x, cfg, int(cfg.get("seed", 0)) * 100003 + int(i), var_g)
                            safeio.save_npz_new(p, masks=masks, curves=curves, final_align=finals,
                                                curve_columns=np.array(["loss", "align", "l1", "tv"]))
                        st = mask_stats(masks.mean(0))
                        row = {"image": int(i), "model": mname, "final_align": float(np.mean(finals)), **st}
                        rows.append(row)
                        log.log("image", row, step=j)
                    if j % 10 == 0:
                        LOG.info("E5 %s: %d / %d images", ds, j + 1, len(pick))
                if not unit.path("mask_stats.csv").exists():
                    safeio.write_csv_new(unit.path("mask_stats.csv"), rows)
                a = np.array([r["border_enrichment"] for r in rows if r["model"] == "blind_head"])
                e = np.array([r["border_enrichment"] for r in rows if r["model"] == "encoder"])
                comp = {"n": int(len(a)), "blind_border_enrichment_mean": float(a.mean()),
                        "encoder_border_enrichment_mean": float(e.mean())}
                if len(a) > 5:
                    comp["wilcoxon_p"] = float(wilcoxon(a, e).pvalue)
                    bs = [np.mean((a - e)[rng.integers(0, len(a), len(a))]) for _ in range(2000)]
                    comp["diff_boot_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                if not unit.path("comparison.json").exists():
                    safeio.write_json_new(unit.path("comparison.json"), comp)
                _figure(unit, prep, images, pick[: int(cfg.get("n_figure", 8))], tf)
                log.close()
                unit.mark_done(comp)
                LOG.info("E5 %s: %s", ds, comp)


def _figure(unit, prep, images, pick, tf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = unit.path("figure_masks.png")
    if out.exists():
        return
    n = len(pick)
    fig, ax = plt.subplots(3, n, figsize=(2.2 * n, 6.6), squeeze=False)
    for j, i in enumerate(pick):
        im = np.asarray(images.load(int(i)).resize((224, 224)))
        ax[0, j].imshow(im)
        for r, mname in ((1, "blind_head"), (2, "encoder")):
            m = np.load(unit.path("masks", mname, f"{int(i):07d}.npz"))["masks"].mean(0)
            ax[r, j].imshow(im)
            ax[r, j].imshow(np.kron(m, np.ones((224 // m.shape[0], 224 // m.shape[1]))), alpha=0.55, cmap="jet", vmin=0, vmax=1)
        for r in range(3):
            ax[r, j].axis("off")
    ax[1, 0].set_title("query-blind head", fontsize=8, loc="left")
    ax[2, 0].set_title("encoder (self)", fontsize=8, loc="left")
    fig.tight_layout()
    import io
    buf = io.BytesIO()
    fig.savefig(buf, dpi=150, format="png")
    plt.close(fig)
    safeio.write_bytes_new(out, buf.getvalue())
