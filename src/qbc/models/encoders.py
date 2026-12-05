"""Frozen encoders: name -> (torch module returning one embedding per image, eval transform).

  resnet50_in      torchvision ResNet-50, ImageNet IMAGENET1K_V2 weights, 2048-d pooled features
  resnet50_random  same architecture, random init (seeded): a no-knowledge control
  dinov2_vitb14    DINOv2 ViT-B/14 (transformers: facebook/dinov2-base), CLS token after layernorm
  clip_vitb16      OpenAI CLIP ViT-B/16 (open_clip), image tower
  biomedclip       BiomedCLIP ViT-B/16 (open_clip, hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
  xrv_densenet     torchxrayvision densenet121-res224-all (chest X-ray only; optional extra `xrv`)
  tiny_cnn         a small random CNN for tests only

Weights are cached under $QBC_WORK/weights (TORCH_HOME, HF_HOME), set by `set_weight_dirs`.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn

from .. import safeio

ENCODERS = ["resnet50_in", "resnet50_random", "dinov2_vitb14", "clip_vitb16", "biomedclip", "xrv_densenet"]
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def set_weight_dirs(work: Path | None = None):
    work = Path(work) if work else safeio.work_root()
    w = safeio.ensure_dir(work / "weights")
    os.environ.setdefault("TORCH_HOME", str(w / "torch"))
    os.environ.setdefault("HF_HOME", str(w / "hf"))
    return w


class _Pool(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


class HFDino(nn.Module):
    def __init__(self, name="facebook/dinov2-base"):
        super().__init__()
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(name)

    def forward(self, x):
        out = self.m(pixel_values=x)
        return out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]


class OpenClipImage(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        return self.m.encode_image(x)


class XRVWrap(nn.Module):
    """torchxrayvision expects 1-channel images scaled to [-1024, 1024]."""

    def __init__(self):
        super().__init__()
        import torchxrayvision as xrv
        self.m = xrv.models.DenseNet(weights="densenet121-res224-all")

    def forward(self, x):  # x: ImageNet-normalised RGB -> back to [0,1] gray -> xrv range
        mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
        g = (x * std + mean).mean(1, keepdim=True)
        return self.m.features2(g * 2048 - 1024)


class GlobalAvgPool(nn.Module):
    """Same forward as nn.AdaptiveAvgPool2d(1), but its CUDA backward is deterministic (a mean, not atomics)."""

    def forward(self, x):
        return x.mean(dim=(-2, -1), keepdim=True)


def _det_resnet(m: nn.Module) -> nn.Module:
    m.avgpool = GlobalAvgPool()  # no parameters, so pretrained weights load unchanged
    m.fc = nn.Identity()
    return m


class TinyCNN(nn.Module):
    def __init__(self, dim=32, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, dim, 3, 2, 1), nn.ReLU(),
                                 GlobalAvgPool(), nn.Flatten())
        for p in self.net.parameters():
            with torch.no_grad():
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)

    def forward(self, x):
        return self.net(x)


def build_encoder(name: str, image_size: int = 224, seed: int = 0):
    """Returns (module in eval mode, eval transform, info dict)."""
    from ..data.images import eval_transform
    set_weight_dirs()
    if name in ("resnet50_in", "resnet50_random"):
        import torchvision
        if name == "resnet50_in":
            m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        else:
            torch.manual_seed(seed)
            m = torchvision.models.resnet50(weights=None)
        m = _det_resnet(m)
        tf = eval_transform(image_size, 232 if image_size == 224 else int(image_size * 1.14), IMAGENET_MEAN, IMAGENET_STD)
        info = {"dim": 2048, "source": "torchvision IMAGENET1K_V2" if name == "resnet50_in" else f"random seed {seed}"}
    elif name == "dinov2_vitb14":
        m = HFDino("facebook/dinov2-base")
        tf = eval_transform(image_size, 256, IMAGENET_MEAN, IMAGENET_STD)
        info = {"dim": 768, "source": "hf facebook/dinov2-base"}
    elif name == "clip_vitb16":
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
        m = OpenClipImage(model)
        tf = eval_transform(image_size, image_size, CLIP_MEAN, CLIP_STD)
        info = {"dim": 512, "source": "open_clip ViT-B-16 openai"}
    elif name == "biomedclip":
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
        m = OpenClipImage(model)
        tf = eval_transform(image_size, image_size, CLIP_MEAN, CLIP_STD)
        info = {"dim": 512, "source": "hf microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"}
    elif name == "xrv_densenet":
        m = XRVWrap()
        tf = eval_transform(image_size, image_size, IMAGENET_MEAN, IMAGENET_STD)
        info = {"dim": 1024, "source": "torchxrayvision densenet121-res224-all"}
    elif name.startswith("tiny_cnn"):
        m = TinyCNN(seed=int(name[len("tiny_cnn"):] or seed))
        tf = eval_transform(image_size, image_size, IMAGENET_MEAN, IMAGENET_STD)
        info = {"dim": 32, "source": "random tiny CNN (tests)"}
    else:
        raise KeyError(f"unknown encoder {name}; choose from {ENCODERS}")
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    info["name"] = name
    info["n_params"] = int(sum(p.numel() for p in m.parameters()))
    return m, tf, info


def build_backbone_trainable(name: str = "resnet50_in"):
    """Backbone for E3 fine-tuning: returns (module, feature dim, eval transform mean/std)."""
    import torchvision
    set_weight_dirs()
    if name == "resnet50_in":
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        return _det_resnet(m), 2048
    if name == "resnet18_random":
        m = torchvision.models.resnet18(weights=None)
        return _det_resnet(m), 512
    if name == "tiny_cnn":
        return TinyCNN(), 32
    raise KeyError(name)
