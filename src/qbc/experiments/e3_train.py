"""E3: does the sampler theory hold? Train with sampled softmax under different negative samplers.

Model: backbone (fine-tuned ResNet-50, or frozen cached features in mode "head") + MLP projection,
L2-normalised, score = cos / tau. Anchors are train images with at least one relevant train
image; the positive is uniform in Rel(anchor). Anchors follow `anchor_law`:
  micro (default)  every valid anchor once per epoch, in a random order (micro protocol); the
                   training positive marginal is then q_micro, which is nearly uniform on
                   multi-label graphs, so in-batch negatives are close to uniform ones
  pair             anchors drawn with probability proportional to their degree d(u), with
                   replacement, same number of steps per epoch. (anchor, positive) is then a
                   uniformly random relevant pair, the positive marginal is q_pair = d / sum d,
                   and in-batch negatives follow popularity: the setting of the CF paper's
                   Proposition 2. Runs with anchor_law: pair get their own unit folders
                   (<dataset>__<mode>__pairanchors__<sampler>__s<seed>__<hash>); micro runs keep
                   the folders and hashes they had before this option existed.
Candidates per anchor:
  uniform       positive + n_neg shared negatives, uniform over the train gallery
  pop           ... negatives with probability proportional to degree d(v)
  balanced      ... negatives with equal mass per group (class / normal-abnormal)
  inbatch       the positives of all anchors in the batch (batch_size candidates)
  inbatch_logq  in-batch, logits corrected by - log q(v) (q = how often v is a positive under the
                anchor law: q_micro or q_pair)
Negatives are drawn regardless of relevance (as in Theorem 3); the share of relevant negatives
is logged every iteration. With batch_size = n_neg + 1 every sampler sees the same number of
candidates per anchor.

Logged: every iteration (loss, lr, grad norm, logit stats, accuracy within candidates, relevant-
negative share, timing, memory) to iter_log.{jsonl,long.csv}; every epoch the full evaluation
suite on train (leave-one-out subset), val and test, plus the training loss recomputed on fixed
val/test/train pairs and the CF paper's beta (Eq. 7, pair and micro, with bootstrap interval), to
epoch_log.*. Every epoch's step plan is saved.
Resume: full-state checkpoints (model, optimizer, scheduler, scaler, RNG, position) at the end of
every ckpt_every_epochs-th epoch and every ckpt_every_iters steps; the plan and augmentation seeds
are deterministic, so a resumed run replays exactly the batches it missed. Evaluation runs every
eval_every_epochs epochs and always after the last one. Before training starts, the run checks that
its checkpoints fit on the disk (nothing is ever deleted to make room).
"""
from __future__ import annotations

import logging
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from torch.utils.data import DataLoader, Dataset

from .. import safeio
from ..config import datasets_config
from ..data.images import CachedImages, IndexedImageDataset, SeededItemDataset, eval_transform, train_transform
from ..evaluation import EvalConfig, headline
from ..models.encoders import IMAGENET_MEAN, IMAGENET_STD, build_backbone_trainable
from ..relevance import rel_block
from .common import (amp_dtype, eval_splits, get_prepared, graph_for, load_features, pick_device)

LOG = logging.getLogger("qbc.e3")
SAMPLERS = ("uniform", "pop", "balanced", "inbatch", "inbatch_logq")
ANCHOR_LAWS = ("micro", "pair")


def anchor_law_of(cfg: dict) -> str:
    law = cfg.get("anchor_law") or "micro"
    if law not in ANCHOR_LAWS:
        raise ValueError(f"unknown anchor_law {law!r}; expected one of {ANCHOR_LAWS}")
    return law


# ----------------------------------------------------------------------------- model
class Projector(nn.Module):
    def __init__(self, d_in, hidden, d_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, d_out))

    def forward(self, x):
        return Fnn.normalize(self.net(x), dim=1)


class Embedder(nn.Module):
    def __init__(self, backbone: nn.Module | None, d_in: int, hidden: int, d_out: int):
        super().__init__()
        self.backbone = backbone
        self.proj = Projector(d_in, hidden, d_out)

    def forward(self, x):
        if self.backbone is not None:
            x = self.backbone(x)
        return self.proj(x.float())


# ----------------------------------------------------------------------------- planning
def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng([int(p) for p in parts])


def _seed_int(*parts) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0])


class Planner:
    """Deterministic per-epoch step plan: anchors, positives, negatives, augmentation seeds."""

    def __init__(self, graph, cfg: dict, sampler: str, seed: int):
        self.g, self.cfg, self.sampler, self.seed = graph, cfg, sampler, seed
        self.B = int(cfg["batch_size"])
        self.K = int(cfg["n_neg"])
        if self.B != self.K + 1 and not cfg.get("allow_unequal_candidates", False):
            raise ValueError(f"batch_size ({self.B}) must equal n_neg + 1 ({self.K + 1}) so that every sampler sees the "
                             f"same number of candidates per anchor; change both together")
        self.anchors = np.nonzero(graph.valid)[0]  # positions in the train gallery
        self.steps = len(self.anchors) // self.B
        if self.steps == 0:
            raise ValueError("fewer valid anchors than batch_size")
        law = {"uniform": graph.R["uniform"], "pop": graph.R["pop"], "balanced": graph.R["balanced"]}
        self.law = law.get(sampler)
        self.anchor_law = anchor_law_of(cfg)
        if self.anchor_law == "pair":
            w = np.asarray(graph.dq, dtype=np.float64)[self.anchors]
            self.anchor_p = w / w.sum()
        # positive marginal under the anchor law (what in-batch negatives follow)
        self.logq_in = np.log(np.maximum(graph.q[self.anchor_law], 1e-300))

    def plan_epoch(self, epoch: int) -> dict:
        rng = _rng(self.seed, epoch, 11)
        if self.anchor_law == "pair":
            perm = rng.choice(self.anchors, size=self.steps * self.B, replace=True,
                              p=self.anchor_p).reshape(self.steps, self.B)
        else:  # micro: unchanged, so earlier runs replay exactly
            perm = rng.permutation(self.anchors)[: self.steps * self.B].reshape(self.steps, self.B)
        pos = np.empty_like(perm)
        gen = torch.Generator().manual_seed(_seed_int(self.seed, epoch, 12))
        flat = perm.ravel()
        for s in range(0, len(flat), 1024):
            a = flat[s:s + 1024]
            A = rel_block(self.g.yq[a], self.g.yg, self.g.rule)
            A[torch.arange(len(a)), torch.as_tensor(a)] = False
            pos.ravel()[s:s + 1024] = torch.multinomial(A.float(), 1, generator=gen).squeeze(1).numpy()
        out = {"anchors": perm, "positives": pos}
        if self.sampler in ("uniform", "pop", "balanced"):
            p = torch.as_tensor(self.law, dtype=torch.float64)
            neg = torch.multinomial(p, self.steps * self.K, replacement=True, generator=gen).numpy()
            out["negatives"] = neg.reshape(self.steps, self.K)
        n_img = self.B * 2 + (self.K if "negatives" in out else 0)
        out["aug_seeds"] = _rng(self.seed, epoch, 13).integers(0, 2 ** 31 - 1, size=(self.steps, n_img))
        return out


class StepImages(Dataset):
    """Item = step index; returns the stacked images of that step (anchors, positives[, negatives])."""

    def __init__(self, plan: dict, g_idx: np.ndarray, items: SeededItemDataset):
        self.plan, self.g_idx, self.items = plan, g_idx, items

    def __len__(self):
        return self.plan["anchors"].shape[0]

    def __getitem__(self, step):
        ids = [self.plan["anchors"][step], self.plan["positives"][step]]
        if "negatives" in self.plan:
            ids.append(self.plan["negatives"][step])
        ids = np.concatenate(ids)
        seeds = self.plan["aug_seeds"][step]
        xs = [self.items[(int(self.g_idx[i]), int(sd))] for i, sd in zip(ids, seeds)]
        return torch.stack(xs), step


# ----------------------------------------------------------------------------- loss
def step_loss(z_a, z_p, z_n, sampler, tau, logq_pos=None, logq_neg=None):
    """Returns (loss, logits, target index). z_* are L2-normalised embeddings."""
    if sampler.startswith("inbatch"):
        logits = z_a @ z_p.T / tau  # (B, B); candidate j = positive of anchor j
        if sampler == "inbatch_logq":
            logits = logits - logq_pos[None, :]
        target = torch.arange(len(z_a), device=z_a.device)
    else:
        pos = (z_a * z_p).sum(1, keepdim=True) / tau
        neg = z_a @ z_n.T / tau
        logits = torch.cat([pos, neg], 1)
        target = torch.zeros(len(z_a), dtype=torch.long, device=z_a.device)
    return Fnn.cross_entropy(logits.float(), target), logits, target


# ----------------------------------------------------------------------------- checkpoints
CKPT_RE = re.compile(r"ep(\d+)_(end|step(\d+))\.pt$")


def latest_checkpoint(d: Path):
    best, key = None, None
    for p in d.glob("ep*.pt"):
        m = CKPT_RE.search(p.name)
        if not m:
            continue
        k = (int(m.group(1)), 1 if m.group(2) == "end" else 0, int(m.group(3) or 0))
        if key is None or k > key:
            best, key = p, k
    return best


def lr_lambda_factory(total_steps: int, warmup_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return f


# ----------------------------------------------------------------------------- one run
class Run:
    def __init__(self, prep, dataset_rule: str, sampler: str, seed: int, cfg: dict, device: str):
        self.prep, self.rule, self.sampler, self.seed, self.cfg, self.device = prep, dataset_rule, sampler, seed, cfg, device
        self.ecfg = EvalConfig.from_dict(cfg.get("eval"))
        mode = cfg["mode"]
        ucfg = {k: cfg[k] for k in ("mode", "backbone", "head_features", "proj_dim", "hidden_dim", "tau", "batch_size",
                                    "n_neg", "epochs", "lr", "head_lr", "weight_decay", "warmup_epochs", "grad_clip",
                                    "image_size", "amp", "n_train_queries", "eval_loss_queries") if k in cfg}
        ucfg.update({"dataset": prep.name, "prepared": prep.dir.name, "rule": dataset_rule, "sampler": sampler,
                     "seed": seed, "eval": self.ecfg.to_dict(), "aug": cfg.get("aug_override") or None})
        self.anchor_law = anchor_law_of(cfg)
        tag = ""
        if self.anchor_law != "micro":  # only non-default values enter the config, so old hashes stay valid
            ucfg["anchor_law"] = self.anchor_law
            tag = f"{self.anchor_law}anchors__"
        self.unit = safeio.Unit("e3", f"{prep.name}__{mode}__{tag}{sampler}__s{seed}", ucfg)
        self.ckpt_dir = safeio.ensure_dir(self.unit.dir / "checkpoints")

    # -- setup
    def build(self):
        cfg, dev = self.cfg, self.device
        safeio.seed_everything(self.seed)
        self.gtr = graph_for(self.prep, self.rule, "train", None, 0)
        self.g_idx = self.gtr.g_idx
        if cfg["mode"] == "head":
            F = load_features(self.prep, cfg.get("head_features", "resnet50_in"))
            self.F = torch.as_tensor(F, dtype=torch.float32, device=dev)
            model = Embedder(None, F.shape[1], int(cfg["hidden_dim"]), int(cfg["proj_dim"]))
            params = [{"params": model.parameters(), "lr": float(cfg["head_lr"])}]
        else:
            bb, d = build_backbone_trainable(cfg.get("backbone", "resnet50_in"))
            model = Embedder(bb, d, int(cfg["hidden_dim"]), int(cfg["proj_dim"]))
            params = [{"params": model.backbone.parameters(), "lr": float(cfg["lr"])},
                      {"params": model.proj.parameters(), "lr": float(cfg["head_lr"])}]
            images = CachedImages(self.prep.dir, self.prep.manifest)
            size = int(cfg.get("image_size", 224))
            aug = cfg.get("aug_override") or datasets_config()[self.prep.name].get("aug", "color")
            self.items = SeededItemDataset(images, train_transform(size, aug, IMAGENET_MEAN, IMAGENET_STD))
            self.eval_images = images
            self.eval_tf = eval_transform(size, int(size * 256 / 224), IMAGENET_MEAN, IMAGENET_STD)
        model = model.to(dev)
        if dev == "cuda" and cfg.get("channels_last", True) and model.backbone is not None:
            model = model.to(memory_format=torch.channels_last)
        self.model = model
        self.fwd = torch.compile(model) if cfg.get("compile", False) else model
        self.opt = torch.optim.AdamW(params, weight_decay=float(cfg["weight_decay"]))
        self.planner = Planner(self.gtr, cfg, self.sampler, self.seed)
        self.steps_per_epoch = self.planner.steps
        total = self.steps_per_epoch * int(cfg["epochs"])
        warm = int(float(cfg.get("warmup_epochs", 1)) * self.steps_per_epoch)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda_factory(total, warm))
        self.amp = amp_dtype(dev, cfg.get("amp", "auto"))
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.amp == torch.float16 and dev == "cuda"))
        self.logq_t = torch.as_tensor(self.planner.logq_in, dtype=torch.float32, device=dev)
        self.yq_t = self.gtr.yq
        if not (self.unit.dir / "run_info.json").exists():
            safeio.write_json_new(self.unit.dir / "run_info.json",
                                  {"steps_per_epoch": self.steps_per_epoch, "total_steps": total, "warmup_steps": warm,
                                   "n_valid_anchors": int(len(self.planner.anchors)), "n_gallery": int(len(self.g_idx)),
                                   "anchor_law": self.planner.anchor_law,
                                   "n_params": int(sum(p.numel() for p in model.parameters())),
                                   "amp": str(self.amp), "device": dev})

    def state(self, epoch, next_step, phase, global_step):
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict(), "sched": self.sched.state_dict(),
                "scaler": self.scaler.state_dict(), "epoch": epoch, "next_step": next_step, "phase": phase,
                "global_step": global_step, "rng": safeio.rng_state(), "config_hash": self.unit.hash,
                "attempt": self.unit.attempt, "time": time.time()}

    def save(self, epoch, next_step, phase, global_step):
        name = f"ep{epoch:03d}_end.pt" if phase == "epoch_end" else f"ep{epoch:03d}_step{next_step:06d}.pt"
        p = self.ckpt_dir / name
        if p.exists():
            return p
        safeio.torch_save_new(p, self.state(epoch, next_step, phase, global_step))
        self.it_log.log("checkpoint", {"file": name, "global_step": global_step}, epoch=epoch, step=next_step)
        self.it_log.flush()
        return p

    def load(self, p: Path):
        st = torch.load(p, map_location=self.device, weights_only=False)
        if st["config_hash"] != self.unit.hash:
            raise RuntimeError(f"checkpoint {p} belongs to another config")
        self.model.load_state_dict(st["model"])
        self.opt.load_state_dict(st["opt"])
        self.sched.load_state_dict(st["sched"])
        self.scaler.load_state_dict(st["scaler"])
        safeio.set_rng_state(st["rng"])
        return st

    # -- embedding for evaluation
    @torch.no_grad()
    def embed_all(self) -> np.ndarray:
        self.model.eval()
        if self.cfg["mode"] == "head":
            out = []
            for s in range(0, len(self.F), 8192):
                out.append(self.model(self.F[s:s + 8192]).float().cpu())
            self.model.train()
            return torch.cat(out).numpy()
        idx = np.arange(len(self.prep.manifest))
        dl = DataLoader(IndexedImageDataset(self.eval_images, idx, self.eval_tf), batch_size=int(self.cfg.get("eval_batch_size", 256)),
                        shuffle=False, num_workers=int(self.cfg.get("num_workers", 8)), pin_memory=self.device == "cuda")
        out = []
        for x, _ in dl:
            x = x.to(self.device, non_blocking=True)
            if self.device == "cuda" and self.cfg.get("channels_last", True):
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=self.device, dtype=self.amp, enabled=self.amp is not None):
                out.append(self.fwd(x).float().cpu())
        self.model.train()
        return torch.cat(out).numpy()

    @torch.no_grad()
    def eval_losses(self, E: np.ndarray, epoch: int) -> dict:
        """Training loss (this run's sampler and the uniform sampler) on fixed query/positive/negative draws."""
        Et = torch.as_tensor(E, device=self.device)
        Gm = Et[torch.as_tensor(self.g_idx, device=self.device)]
        out = {}
        n = int(self.cfg.get("eval_loss_queries", 1024))
        B = int(self.cfg["batch_size"])
        for split in ("train", "val", "test"):
            graph = graph_for(self.prep, self.rule, split, self.cfg.get("n_train_queries", 2000), 0)
            valid = np.nonzero(graph.valid)[0]
            rng = _rng(12345, {"train": 0, "val": 1, "test": 2}[split])
            pick = np.sort(rng.choice(valid, size=min(n, len(valid)), replace=False))
            gen = torch.Generator().manual_seed(_seed_int(777, len(pick)))
            A = graph.block(0, len(graph.dq))[torch.as_tensor(pick)]
            pos = torch.multinomial(A.float(), 1, generator=gen).squeeze(1).numpy()
            Q = Et[torch.as_tensor(graph.q_idx[pick], device=self.device)]
            P = Gm[torch.as_tensor(pos, device=self.device)]
            for smp in sorted({self.sampler, "uniform"}):
                losses = []
                for s in range(0, len(pick) - B + 1, B):
                    za, zp = Q[s:s + B], P[s:s + B]
                    zn = None
                    if not smp.startswith("inbatch"):
                        law = torch.as_tensor(self.gtr.R[smp], dtype=torch.float64)
                        neg = torch.multinomial(law, int(self.cfg["n_neg"]), replacement=True, generator=gen)
                        zn = Gm[neg.to(self.device)]
                    lq = self.logq_t[torch.as_tensor(pos[s:s + B], device=self.device)] if smp == "inbatch_logq" else None
                    loss, _, _ = step_loss(za, zp, zn, smp, float(self.cfg["tau"]), lq)
                    losses.append(float(loss.detach()))
                out[f"loss.{split}.{smp}"] = float(np.mean(losses)) if losses else float("nan")
        return out

    def evaluate_epoch(self, epoch: int, train_loss_mean: float):
        ed = safeio.ensure_dir(self.unit.dir / "epochs" / f"ep{epoch:03d}")
        if (ed / "EPOCH_DONE.json").exists():
            return safeio.read_json(ed / "EPOCH_DONE.json")
        t0 = time.time()
        emb_p = ed / "embeddings.npy"
        if emb_p.exists():
            E = np.load(emb_p)
        else:
            E = self.embed_all()
            if self.cfg.get("save_embeddings", True):
                safeio.save_npy_new(emb_p, E.astype(np.float16))
        losses = self.eval_losses(E, epoch)
        from .common import cosine_score_fn
        res = eval_splits(ed, cosine_score_fn(E, self.device), self.prep, self.rule, self.ecfg,
                          {"experiment": "e3", "dataset": self.prep.name, "model": f"e3.{self.sampler}.s{self.seed}",
                           "epoch": epoch}, self.device, n_train_queries=self.cfg.get("n_train_queries", 2000), seed=0)
        rec = {"train_loss_mean": train_loss_mean, **losses}
        for split, summ in res.items():
            for k, v in headline(summ).items():
                rec[f"{split}.{k}"] = v
        rec.update(self.epoch_beta_cf(ed))
        rec["eval_seconds"] = time.time() - t0
        self.ep_log.log("epoch", rec, epoch=epoch)
        self.ep_log.flush()
        safeio.write_json_new(ed / "EPOCH_DONE.json", rec)
        LOG.info("E3 %s %s s%d epoch %d: loss %.4f | val %s | test %s", self.prep.name, self.sampler, self.seed, epoch,
                 train_loss_mean, _brief(rec, "val"), _brief(rec, "test"))
        return rec

    def epoch_beta_cf(self, ed: Path) -> dict:
        """The CF paper's beta (Eq. 7) of this epoch's scores, per split and protocol (see qbc.sensitivity).

        Read from the per-query arrays this epoch's evaluation just wrote; nothing is re-scored.
        A failure is logged and recorded, never raised: a diagnostic must not stop a long run.
        """
        from ..sensitivity import beta_cf
        nan = float("nan")
        num = lambda v: nan if v is None else float(v)
        out = {}
        n_boot = int(self.cfg.get("beta_cf_n_boot", 200))
        for split in ("val", "test", "train"):
            d = ed / f"eval_{split}"
            if not (d / "per_query.npz").exists():
                continue
            graph = graph_for(self.prep, self.rule, split, self.cfg.get("n_train_queries", 2000), 0)
            for protocol in ("pair", "micro"):
                key = f"{split}.beta_cf.{protocol}"
                try:
                    b = beta_cf(d, graph, protocol, None, n_boot=n_boot, seed=0)
                except Exception as e:  # noqa: BLE001
                    LOG.warning("beta_cf %s %s failed: %r", split, protocol, e)
                    out[f"{key}.error"] = repr(e)[:300]
                    continue
                out[key] = num(b.get("beta"))
                out[f"{key}.lo"] = num(b.get("beta_boot_lo"))
                out[f"{key}.hi"] = num(b.get("beta_boot_hi"))
                out[f"{key}.numerator"] = num(b.get("numerator"))
                out[f"{key}.denominator"] = num(b.get("denominator"))
                if not b.get("defined", False):
                    out[f"{key}.undefined"] = str(b.get("reason", ""))
        return out

    def epoch_losses_before(self, epoch: int, start_step: int) -> list[float]:
        """Losses of steps < start_step of this epoch, from earlier attempts (last value per step)."""
        per = {}
        for r in safeio.read_jsonl(self.unit.dir / "iter_log.jsonl"):
            if r.get("kind") == "iter" and r.get("epoch") == epoch and r.get("step", 1 << 30) < start_step:
                per[r["step"]] = r["loss"]
        return [per[s] for s in sorted(per)]

    # -- main loop
    def train(self):
        if self.unit.done:
            LOG.info("E3 run done: %s", self.unit.dir)
            return self.unit.dir
        with self.unit.attempt_ctx():
            self.it_log = safeio.AppendLog(self.unit.dir, "iter_log", self.unit.attempt, flush_every=50)
            self.ep_log = safeio.AppendLog(self.unit.dir, "epoch_log", self.unit.attempt, flush_every=1)
            self.build()
            self.check_disk()
            epoch, start_step, global_step = 0, 0, 0
            ck = latest_checkpoint(self.ckpt_dir)
            if ck is not None:
                st = self.load(ck)
                global_step = st["global_step"]
                if st["phase"] == "epoch_end":
                    if self.should("eval_every_epochs", st["epoch"]):
                        self.evaluate_epoch(st["epoch"], float(np.mean(self.epoch_losses_before(st["epoch"], 1 << 30) or [np.nan])))
                    epoch, start_step = st["epoch"] + 1, 0
                else:
                    epoch, start_step = st["epoch"], st["next_step"]
                LOG.info("resumed from %s: epoch %d step %d", ck.name, epoch, start_step)
                self.it_log.log("resume", {"from": ck.name, "global_step": global_step}, epoch=epoch, step=start_step)
            elif not (self.unit.dir / "epochs" / "ep-01" / "EPOCH_DONE.json").exists() and self.cfg.get("eval_init", True):
                self.evaluate_epoch(-1, float("nan"))  # the untrained model, epoch -1
            E_total = int(self.cfg["epochs"])
            while epoch < E_total:
                self.run_epoch(epoch, start_step, global_step)
                global_step = (epoch + 1) * self.steps_per_epoch
                epoch, start_step = epoch + 1, 0
            self.it_log.close()
            self.ep_log.close()
            self.finalize()
            self.unit.mark_done({"epochs": E_total})
        return self.unit.dir

    def run_epoch(self, epoch: int, start_step: int, global_step: int):
        cfg, dev = self.cfg, self.device
        plan_p = self.unit.dir / "plans" / f"ep{epoch:03d}.npz"
        plan = self.planner.plan_epoch(epoch)
        if not plan_p.exists():
            safeio.save_npz_new(plan_p, **plan)
        else:  # the stored plan must equal the regenerated one (determinism check)
            z = np.load(plan_p)
            if not all(np.array_equal(z[k], plan[k]) for k in plan):
                raise RuntimeError(f"regenerated plan differs from {plan_p}; refusing to resume inconsistently")
        losses = self.epoch_losses_before(epoch, start_step)
        self.model.train()
        tau = float(cfg["tau"])
        B, K = self.planner.B, self.planner.K
        if cfg["mode"] == "head":
            batches = ((self._head_batch(plan, s), s) for s in range(start_step, self.steps_per_epoch))
        else:
            ds = StepImages(plan, self.g_idx, self.items)
            nw = int(cfg.get("num_workers", 8))
            dl = DataLoader(ds, batch_size=None, sampler=list(range(start_step, self.steps_per_epoch)), num_workers=nw,
                            pin_memory=dev == "cuda", prefetch_factor=2 if nw > 0 else None, persistent_workers=False)
            batches = iter(dl)
        t_data = time.time()
        for x, step in batches:
            step = int(step)
            t_start = time.time()
            data_time = t_start - t_data
            x = x.to(dev, non_blocking=True)
            if cfg["mode"] != "head" and dev == "cuda" and cfg.get("channels_last", True):
                x = x.contiguous(memory_format=torch.channels_last)
            try:
                with torch.autocast(device_type=dev, dtype=self.amp, enabled=self.amp is not None):
                    z = self.fwd(x)
                z = z.float()
                za, zp = z[:B], z[B:2 * B]
                zn = z[2 * B:] if z.shape[0] > 2 * B else None
                pos_ids = plan["positives"][step]
                lq = self.logq_t[torch.as_tensor(pos_ids, device=dev)] if self.sampler == "inbatch_logq" else None
                loss, logits, target = step_loss(za, zp, zn, self.sampler, tau, lq)
                self.opt.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
            except torch.cuda.OutOfMemoryError as e:
                self.it_log.flush()
                small = max(B // 2, 2)
                raise RuntimeError(
                    f"GPU out of memory at batch_size={B}, n_neg={K} ({x.shape[0]} images per step). Lower both and keep "
                    f"batch_size = n_neg + 1, e.g. --set batch_size={small} --set n_neg={small - 1}. A different batch "
                    f"size is a new run folder; this one is kept as it is.") from e
            self.scaler.unscale_(self.opt)
            gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(cfg.get("grad_clip", 1e9)))
            self.scaler.step(self.opt)
            self.scaler.update()
            self.sched.step()
            global_step = epoch * self.steps_per_epoch + step + 1
            with torch.no_grad():
                anc = plan["anchors"][step]
                cand = plan["positives"][step] if self.sampler.startswith("inbatch") else plan["negatives"][step]
                R = rel_block(self.yq_t[anc], self.yq_t[cand], self.rule)
                if self.sampler.startswith("inbatch"):
                    R.fill_diagonal_(False)
                    rel_frac = float(R.float().sum() / (B * (B - 1)))
                else:
                    rel_frac = float(R.float().mean())
                pl = logits.gather(1, target[:, None]).squeeze(1)
                mask = torch.ones_like(logits, dtype=torch.bool)
                mask.scatter_(1, target[:, None], False)
                acc1 = float((logits.argmax(1) == target).float().mean())
            if dev == "cuda":
                torch.cuda.synchronize()
            step_time = time.time() - t_start
            rec = {"global_step": global_step, "loss": float(loss.detach()), "lr": float(self.sched.get_last_lr()[0]),
                   "lr_head": float(self.sched.get_last_lr()[-1]), "grad_norm": float(gn),
                   "pos_logit": float(pl.mean()), "neg_logit": float(logits[mask].mean()), "acc1": acc1,
                   "relevant_neg_frac": rel_frac, "data_time": data_time, "step_time": step_time,
                   "img_per_s": float(x.shape[0] / max(step_time + data_time, 1e-9)), "amp_scale": float(self.scaler.get_scale()),
                   "gpu_mem_gb": float(torch.cuda.max_memory_allocated() / 1e9) if dev == "cuda" else 0.0}
            if not math.isfinite(rec["loss"]):
                self.it_log.flush()
                raise FloatingPointError(f"non-finite loss at epoch {epoch} step {step}")
            self.it_log.log("iter", rec, epoch=epoch, step=step)
            losses.append(rec["loss"])
            if step % int(cfg.get("print_every", 50)) == 0:
                LOG.info("ep %d step %d/%d loss %.4f acc1 %.3f lr %.2e relneg %.3f %.0f img/s", epoch, step,
                         self.steps_per_epoch, rec["loss"], acc1, rec["lr"], rel_frac, rec["img_per_s"])
            nxt = step + 1
            every = int(cfg.get("ckpt_every_iters", 0))
            if every and nxt % every == 0 and nxt < self.steps_per_epoch:
                self.save(epoch, nxt, "train", global_step)
            if cfg.get("_test_crash_at") is not None and global_step == int(cfg["_test_crash_at"]):
                self.it_log.flush()
                raise KeyboardInterrupt("simulated crash (tests)")
            t_data = time.time()
        if self.should("ckpt_every_epochs", epoch):
            self.save(epoch, self.steps_per_epoch, "epoch_end", global_step)
        self.it_log.log("epoch_train_done", {"train_loss_mean": float(np.mean(losses)) if losses else float("nan"),
                                             "n_steps_logged": len(losses)}, epoch=epoch)
        self.it_log.flush()
        if self.should("eval_every_epochs", epoch):
            self.evaluate_epoch(epoch, float(np.mean(losses)) if losses else float("nan"))

    def should(self, key: str, epoch: int) -> bool:
        k = int(self.cfg.get(key, 1) or 1)
        return epoch == int(self.cfg["epochs"]) - 1 or (epoch + 1) % k == 0

    def check_disk(self):
        """Refuse to start if the checkpoints this run will write do not fit on the disk."""
        import shutil
        pbytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        per = 3 * pbytes + 1_000_000  # weights + two AdamW moments + metadata
        E = int(self.cfg["epochs"])
        n = math.ceil(E / int(self.cfg.get("ckpt_every_epochs", 1) or 1)) + 1
        every = int(self.cfg.get("ckpt_every_iters", 0) or 0)
        if every:
            n += E * (self.steps_per_epoch // every)
        need = n * per
        free = shutil.disk_usage(self.unit.dir).free
        LOG.info("checkpoints for this run: about %d x %.0f MB = %.1f GB (free: %.1f GB)", n, per / 1e6, need / 1e9, free / 1e9)
        if need > free and not self.cfg.get("allow_low_disk", False):
            raise RuntimeError(f"not enough disk for this run's checkpoints ({need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free). "
                               f"Raise ckpt_every_epochs, or free space; nothing is ever deleted by this code.")

    def _head_batch(self, plan, step):
        ids = [plan["anchors"][step], plan["positives"][step]]
        if "negatives" in plan:
            ids.append(plan["negatives"][step])
        ids = np.concatenate(ids)
        return self.F[torch.as_tensor(self.g_idx[ids], device=self.device)]

    def finalize(self):
        """Pick the best epoch on val and write final.json (val-selected and last epoch, all splits)."""
        if (self.unit.dir / "final.json").exists():
            return
        sel = self.cfg.get("select_metric", "micro.mAP")
        eps = sorted(int(p.name[2:]) for p in (self.unit.dir / "epochs").glob("ep*") if (p / "EPOCH_DONE.json").exists())
        recs = {e: safeio.read_json(self.unit.dir / "epochs" / f"ep{e:03d}" / "EPOCH_DONE.json") for e in eps}
        trained = [e for e in eps if e >= 0]
        best = max(trained, key=lambda e: np.nan_to_num(recs[e].get(f"val.{sel}", np.nan), nan=-np.inf))
        last = max(trained)
        safeio.write_json_new(self.unit.dir / "final.json",
                              {"select_metric": sel, "best_epoch": best, "last_epoch": last,
                               "best": recs[best], "last": recs[last],
                               "best_eval_dir": str(self.unit.dir / "epochs" / f"ep{best:03d}"),
                               "last_eval_dir": str(self.unit.dir / "epochs" / f"ep{last:03d}")})


def _brief(rec, split):
    keys = ("micro.R@10", "micro.mAP", "macro.R@10", "micro.P@10", "beta_cf.pair")
    return {k: round(rec.get(f"{split}.{k}", float("nan")), 3) for k in keys}


def run(cfg: dict, dsets=None):
    dsets = dsets or datasets_config()
    device = pick_device(cfg.get("device", "auto"))
    bad = [s for s in cfg["samplers"] if s not in SAMPLERS]
    if bad:  # a config typo: stop before any run starts
        raise ValueError(f"unknown sampler(s) {bad}; expected some of {sorted(SAMPLERS)}")
    mode, alaw = cfg["mode"], anchor_law_of(cfg)
    for name in cfg["datasets"]:
        with safeio.keep_going(f"E3 {mode} ({alaw} anchors) {name}", experiment="e3", dataset=name):
            try:
                prep = get_prepared(name, dsets)
            except FileNotFoundError as e:
                LOG.warning("E3 skips %s: %s", name, e)
                continue
            if mode == "head":  # one clear failure per dataset instead of one per run
                features_dir_or_fail(prep, cfg.get("head_features", "resnet50_in"))
            rule = (cfg.get("rules") or {}).get(name) or dsets[name]["rules"][0]
            for sampler in cfg["samplers"]:
                for seed in cfg["seeds"]:
                    with safeio.keep_going(f"E3 {mode} ({alaw} anchors) {name} {sampler} seed {seed}",
                                           experiment="e3", dataset=name, sampler=sampler, seed=int(seed)):
                        Run(prep, rule, sampler, int(seed), cfg, device).train()


def features_dir_or_fail(prep, encoder: str):
    from .common import features_dir
    d = features_dir(prep, encoder)
    if not (d / "DONE.json").exists():
        raise FileNotFoundError(f"head mode needs {encoder} features for {prep.name}, which are not extracted yet "
                                f"(step e2x: bash scripts/e2.sh extract). Skipping {prep.name} for this step.")
    return d
