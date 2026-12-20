"""Shared evaluation and single-image model profiling."""

import random
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def metrics(y, p, k):
    cm = confusion_matrix(y, p, labels=list(range(k)))
    per_class = np.diag(cm) / np.maximum(cm.sum(1), 1)
    return {
        "acc": 100 * (y == p).mean(),
        "mca": 100 * per_class.mean(),
        "f1": 100 * f1_score(y, p, average="macro", labels=list(range(k)), zero_division=0),
        "per_class": (100 * per_class).round(2).tolist(),
        "cm": cm,
    }


@torch.no_grad()
def evaluate(model, loader, k, *, DEVICE, USE_AMP):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP and DEVICE.type == "cuda"):
            out = model(x.to(DEVICE, non_blocking=True))
        ps.append(out.argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return metrics(np.concatenate(ys), np.concatenate(ps), k)


def model_cost(model, *, IMG_SIZE, DEVICE, USE_AMP):
    """Measure parameters in millions, GMACs per image and batch-one throughput."""
    params = sum(p.numel() for p in model.parameters()) / 1e6
    model.eval()
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x)
        gmacs = fc.get_total_flops() / 2e9
    except Exception:
        gmacs = float("nan")
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP and DEVICE.type == "cuda"),
    ):
        for _ in range(20):
            model(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            model(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
    return params, gmacs, 100 / (time.perf_counter() - t0)
