"""Bitwise reproducibility: same seed + same machine -> identical weights, losses and metrics."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from qbc import safeio
from qbc.models.encoders import GlobalAvgPool
from qbc.experiments.e5_pibisa import upsample_matrix
from test_pipeline import _e3_cfg, prepared  # noqa: F401  (fixture)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_global_avgpool_equals_adaptive():
    x = torch.randn(3, 7, 5, 6, dtype=torch.float64)
    assert torch.allclose(GlobalAvgPool()(x), nn.AdaptiveAvgPool2d(1)(x), atol=1e-12)


@pytest.mark.parametrize("hw", [(4, 4, 32, 32), (14, 14, 224, 224), (5, 7, 33, 50)])
def test_upsample_matrix_equals_bilinear(hw):
    h, w, H, W = hw
    m = torch.rand(1, 1, h, w, dtype=torch.float64)
    ref = Fnn.interpolate(m, size=(H, W), mode="bilinear", align_corners=False)
    Uh, Uw = upsample_matrix(h, H).double(), upsample_matrix(w, W).double()
    assert torch.allclose((Uh @ m[0, 0] @ Uw.T)[None, None], ref, atol=1e-6)


def test_determinism_switch(monkeypatch):
    monkeypatch.setenv("QBC_DETERMINISTIC", "1")
    st = safeio.apply_determinism()
    assert st["deterministic_algorithms"] and st["cudnn_deterministic"] and not st["cudnn_benchmark"]
    assert safeio.env_snapshot()["determinism"]["deterministic_algorithms"]


@pytest.mark.parametrize("device", DEVICES)
def test_e3_finetune_bitwise_identical(prepared, work, device, monkeypatch):  # noqa: F811
    """Two identical E3 fine-tuning runs (ResNet-18: conv, BN, max-pool, avg-pool, AMP on GPU) -> same bits."""
    monkeypatch.setenv("QBC_DETERMINISTIC", "1")
    from qbc.experiments import e3_train
    runs = []
    for q in (32, 33):  # eval_loss_queries only changes the folder (and the held-out loss), not training
        cfg = _e3_cfg(mode="finetune", backbone="resnet18_random", epochs=1, samplers=["uniform", "inbatch"],
                      device=device, amp="auto" if device == "cuda" else "off", eval_loss_queries=q,
                      ckpt_every_iters=0)
        e3_train.run(cfg, prepared)
        runs.append(q)
    for smp in ("uniform", "inbatch"):
        dirs = {}
        for d in (work / "runs" / "e3").glob(f"isic2019__finetune__{smp}__s0__*"):
            c = safeio.read_json(d / "config.json")
            if c.get("backbone") == "resnet18_random":
                dirs[c["eval_loss_queries"]] = d
        a, b = dirs[32], dirs[33]
        wa = torch.load(a / "checkpoints" / "ep000_end.pt", weights_only=False)["model"]
        wb = torch.load(b / "checkpoints" / "ep000_end.pt", weights_only=False)["model"]
        for k in wa:
            assert torch.equal(wa[k], wb[k]), f"{smp} {device}: weights differ at {k}"
        la = [r["loss"] for r in safeio.read_jsonl(a / "iter_log.jsonl") if r["kind"] == "iter"]
        lb = [r["loss"] for r in safeio.read_jsonl(b / "iter_log.jsonl") if r["kind"] == "iter"]
        assert la and la == lb, f"{smp} {device}: training losses differ"
        ea = [r for r in safeio.read_jsonl(a / "epoch_log.jsonl") if r["kind"] == "epoch"]
        eb = [r for r in safeio.read_jsonl(b / "epoch_log.jsonl") if r["kind"] == "epoch"]
        for ra, rb in zip(ea, eb):
            for k in ("test.micro.mAP", "test.micro.R@10", "val.macro.R@10", "test.beta_cf.pair"):
                assert ra[k] == rb[k] or (ra[k] != ra[k] and rb[k] != rb[k]), f"{smp} {device}: {k} differs"
