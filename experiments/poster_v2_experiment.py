#!/usr/bin/env python3
"""
POSTER V2 Experiment - Real-Time Facial Expression Recognition for HRI
Converted from experiment_4/experiment.ipynb
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.cli import run_single


# Model
MODEL_NAME = "posterv2"
POSTER_REPO = "https://github.com/Talented-Q/POSTER_V2"
# Official POSTER V2 pretrained weights
POSTER_WEIGHTS = {
    "ir50.pth": "17QAIPlpZUwkQzOTNiu-gUFLTqAxS-qHt",
    "mobilefacenet_model_best.pth.tar": "1SMYP5NDkmDE3eLlciN7Z4px-bvFEuHEX",
}

# Experiment
DATASETS_TO_RUN = ["rafdb", "ferplus"]
SEEDS = [0]  # Keep the original training seed

# Training parameters
IMG_SIZE = 224
BATCH_SIZE = 64
LR = 3.5e-5
WEIGHT_DECAY = 0.05
WARMUP_EPOCHS = 2
LABEL_SMOOTHING = 0.1
# Sample each class in proportion to the square root of its size
SAMPLING = "sqrt"
EARLY_STOP_PATIENCE = 10
NUM_WORKERS = 4
USE_AMP = True  # FP16 mixed precision


def experiment(INPUT_ROOT, OUTPUT_ROOT):
    """Run training, checkpoint selection and reporting on RAF-DB and FERPlus."""
    import json
    import math
    import os
    import time
    import warnings
    from functools import partial

    os.environ["MPLBACKEND"] = "Agg"
    import pandas as pd
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, WeightedRandomSampler
    import timm
    from torchvision import transforms as T
    from src.methods.poster_v2 import prepare_poster

    from src.methods import evaluation
    from src.methods.evaluation import seed_everything
    from src.utils.data import FERDataset, load_data, sqrt_sample_weights, expected_class_share
    from src.utils.paths import prepare_labels
    from src.utils import reporting

    CACHE_DIR = OUTPUT_ROOT / ".cache"
    LABEL_PATH = prepare_labels(INPUT_ROOT, CACHE_DIR)

    # Dataset configuration
    # Map numbered folders to labels in the original order
    DATASETS = {
        "rafdb": dict(
            type="folder",
            root=str(INPUT_ROOT / "datasets" / "shuvoalok" / "raf-db-dataset"),
            train_dir="train",
            test_dir="test",
            class_dirs=["1", "2", "3", "4", "5", "6", "7"],
            classes=["surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral"],
            val_ratio=0.1,
            epochs=40,
        ),
        # Pair FER2013 pixels with the corresponding FERPlus votes
        "ferplus": dict(
            type="ferplus_csv",
            fer2013_csv="auto",
            ferplus_csv=str(LABEL_PATH),
            epochs=30,
        ),
    }

    OUT_DIR = OUTPUT_ROOT / f"{MODEL_NAME}_{SAMPLING}"
    SPLIT_SEED = 2026  # Use the same stratified split for all five models
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Model:", MODEL_NAME, "| lr:", LR, "| output:", OUT_DIR)

    warnings.filterwarnings("ignore", category=UserWarning)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        "torch",
        torch.__version__,
        "| timm",
        timm.__version__,
        "| device:",
        DEVICE,
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    )

    # Load datasets
    DATA = load_data(DATASETS, DATASETS_TO_RUN, INPUT_ROOT, CACHE_DIR, SPLIT_SEED)
    model_cost = partial(evaluation.model_cost, IMG_SIZE=IMG_SIZE, DEVICE=DEVICE, USE_AMP=USE_AMP)
    evaluate = partial(evaluation.evaluate, DEVICE=DEVICE, USE_AMP=USE_AMP)
    plot_run = partial(reporting.plot_run, MODEL_NAME=MODEL_NAME, OUT_DIR=OUT_DIR)

    PosterV2, patch_dir = prepare_poster(INPUT_ROOT, CACHE_DIR, POSTER_REPO, POSTER_WEIGHTS)

    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    train_tf = T.Compose(
        [
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2)], p=0.5),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
            T.RandomErasing(p=0.25, scale=(0.02, 0.25)),
        ]
    )
    eval_tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])

    def make_loaders(tr, va, te, seed):
        """Build the weighted training loader and sequential evaluation loaders."""
        g = torch.Generator().manual_seed(seed)
        ds_tr = FERDataset(tr, train_tf)
        # Sample with replacement and keep the original training set size
        w = torch.as_tensor(sqrt_sample_weights(ds_tr.labels), dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(ds_tr), replacement=True, generator=g)
        kw = dict(num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS > 0)
        return (
            DataLoader(ds_tr, BATCH_SIZE, sampler=sampler, drop_last=True, **kw),
            DataLoader(FERDataset(va, eval_tf), BATCH_SIZE * 2, shuffle=False, **kw),
            DataLoader(FERDataset(te, eval_tf), BATCH_SIZE * 2, shuffle=False, **kw),
        )

    def build_model(num_classes):
        """Build POSTER V2 with IR-50 and a frozen MobileFaceNet."""
        return PosterV2(img_size=IMG_SIZE, num_classes=num_classes)

    # Profile the initial model
    m = build_model(7).to(DEVICE)
    print("%s: %.2fM params, %.2f GMACs, %.0f FPS" % (MODEL_NAME, *model_cost(m)))
    print(
        "Trainable parameters: %.2fM (MobileFaceNet frozen)"
        % (sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6)
    )
    with torch.no_grad():
        print(
            "Forward pass:",
            tuple(m.eval()(torch.randn(2, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)).shape),
            "(expected (2, 7))",
        )
    del m

    def train_one_run(name, seed):
        """Select the best validation checkpoint and evaluate it on the test split."""
        tr, va, te, classes = DATA[name]
        cfg, k = DATASETS[name], len(classes)
        epochs = cfg["epochs"]
        seed_everything(seed)
        train_dl, val_dl, test_dl = make_loaders(tr, va, te, seed)
        before, after = expected_class_share(tr["label"].to_numpy())
        print(
            "  Expected class share (%) before and after resampling: "
            + ", ".join(f"{c} {b:.1f}->{a:.1f}" for c, b, a in zip(classes, before, after))
        )
        model = build_model(k).to(DEVICE)

        # Group parameters for AdamW
        trainable = [
            p for p in model.parameters() if p.requires_grad
        ]  # Exclude frozen MobileFaceNet parameters
        decay = [p for p in trainable if p.ndim > 1]
        no_decay = [p for p in trainable if p.ndim <= 1]
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
            lr=LR,
        )
        total, warm = epochs * len(train_dl), WARMUP_EPOCHS * len(train_dl)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (
                (s + 1) / warm
                if s < warm
                else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
            ),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP and DEVICE.type == "cuda")
        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

        best_path = OUT_DIR / f"{name}_s{seed}_best.pt"
        best_acc, best_ep, bad, hist = -1, 0, 0, []
        t_start = time.time()
        for ep in range(1, epochs + 1):
            model.train()
            t0, loss_sum, correct, n = time.time(), 0.0, 0, 0
            for x, y in train_dl:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP and DEVICE.type == "cuda"):
                    out = model(x)
                loss = criterion(out.float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                loss_sum += loss.item() * len(y)
                correct += (out.argmax(1) == y).sum().item()
                n += len(y)
            v = evaluate(model, val_dl, k)
            hist.append(
                {
                    "epoch": ep,
                    "train_loss": loss_sum / n,
                    "train_acc": 100 * correct / n,
                    "val_acc": v["acc"],
                    "val_f1": v["f1"],
                    "lr": opt.param_groups[0]["lr"],
                }
            )
            if v["acc"] > best_acc:
                best_acc, best_ep, bad = v["acc"], ep, 0
                torch.save(model.state_dict(), best_path)
            else:
                bad += 1
            print(
                f"  ep {ep:2d}/{epochs}  loss {loss_sum / n:.4f}  train {100 * correct / n:5.2f}  "
                f"val {v['acc']:5.2f} (f1 {v['f1']:5.2f})  best@{best_ep}  {time.time() - t0:.0f}s"
            )
            if EARLY_STOP_PATIENCE and bad >= EARLY_STOP_PATIENCE:
                print(f"  Early stopping after {EARLY_STOP_PATIENCE} epochs without validation improvement")
                break

        # Evaluate the checkpoint with the highest validation accuracy
        model.load_state_dict(torch.load(best_path, map_location=DEVICE))
        t = evaluate(model, test_dl, k)
        params, gmacs, fps = model_cost(model)
        pd.DataFrame(hist).to_csv(OUT_DIR / f"{name}_s{seed}_history.csv", index=False)
        plot_run(name, seed, hist, t["cm"], classes)
        return {
            "model": MODEL_NAME,
            "sampling": SAMPLING,
            "dataset": name,
            "seed": seed,
            "test_acc": round(t["acc"], 2),
            "test_mca": round(t["mca"], 2),
            "test_f1": round(t["f1"], 2),
            "best_val_acc": round(best_acc, 2),
            "best_epoch": best_ep,
            "epochs_run": len(hist),
            "n_train": len(tr),
            "n_val": len(va),
            "n_test": len(te),
            "params_M": round(params, 2),
            "trainable_params_M": round(sum(p.numel() for p in trainable) / 1e6, 2),
            "gmacs": round(gmacs, 2),
            "fps": round(fps, 1),
            "train_min": round((time.time() - t_start) / 60, 1),
            "per_class_acc": json.dumps(dict(zip(classes, t["per_class"]))),
        }

    # Run the experiment
    RESULTS = OUT_DIR / "results.csv"
    done = set()
    if RESULTS.exists():
        old = pd.read_csv(RESULTS)
        done = set(zip(old.dataset, old.seed))

    for name in DATASETS_TO_RUN:
        for seed in SEEDS:
            if (name, seed) in done:
                print(f"[skip] {name} seed {seed} already recorded")
                continue
            print(f"\n########## {MODEL_NAME} | {name} | seed {seed} ##########")
            row = train_one_run(name, seed)
            pd.DataFrame([row]).to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)
            print(
                f"==> TEST  acc {row['test_acc']:.2f}  |  mean class acc {row['test_mca']:.2f}  |  macro-F1 {row['test_f1']:.2f}"
            )
            torch.cuda.empty_cache()

    def build_for_test(classes):
        return build_model(len(classes))

    reporting.report(
        OUT_DIR,
        MODEL_NAME,
        DATASETS_TO_RUN,
        DATA,
        build_for_test,
        eval_tf,
        BATCH_SIZE,
        NUM_WORKERS,
        DEVICE,
        USE_AMP,
    )


def main():
    run_single("poster_v2", experiment)


if __name__ == "__main__":
    main()
