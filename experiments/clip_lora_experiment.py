#!/usr/bin/env python3
"""
CLIP-LoRA Experiment - Real-Time Facial Expression Recognition for HRI
Converted from experiment_5/experiment.ipynb
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.cli import run_single


# Model
PEFT_METHOD = "lora"
MODEL_NAME = f"clip_{PEFT_METHOD}"
CLIP_ARCH, CLIP_PRETRAINED = "ViT-B-16", "openai"
LORA_RANK, LORA_ALPHA = 8, 16  # Adapt query, key and value projections in every visual attention block
LR_BY_METHOD = {"lora": 2e-4, "linear": 1e-3}
LOGIT_SCALE = 100.0  # Cosine classifier scale
# Use the same four prompts for each expression
PROMPT_TEMPLATES = [
    "a photo of a face showing {}.",
    "a photo of a person with a {} expression.",
    "a close-up photo of a {} face.",
    "a face that looks {}.",
]

# Experiment
DATASETS_TO_RUN = ["rafdb", "ferplus"]
SEEDS = [0]  # Keep the original training seed

# Training parameters
IMG_SIZE = 224
BATCH_SIZE = 64
LR = LR_BY_METHOD[PEFT_METHOD]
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
    from torchvision import transforms as T
    import open_clip
    import torch.nn.functional as F
    import torch.nn.utils.parametrize as parametrize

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
            root=str(INPUT_ROOT / "raf-db-dataset"),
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
        "| open_clip",
        open_clip.__version__,
        "| device:",
        DEVICE,
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    )

    # Load datasets
    DATA = load_data(DATASETS, DATASETS_TO_RUN, INPUT_ROOT, CACHE_DIR, SPLIT_SEED)
    model_cost = partial(evaluation.model_cost, IMG_SIZE=IMG_SIZE, DEVICE=DEVICE, USE_AMP=USE_AMP)
    evaluate = partial(evaluation.evaluate, DEVICE=DEVICE, USE_AMP=USE_AMP)
    plot_run = partial(reporting.plot_run, MODEL_NAME=MODEL_NAME, OUT_DIR=OUT_DIR)

    MEAN, STD = (
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    )  # Use CLIP normalization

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

    PROMPT_NAMES = {
        "happiness": "happy",
        "sadness": "sad",
        "anger": "angry",
        "surprise": "surprised",
        "fear": "fearful",
        "disgust": "disgusted",
        "neutral": "neutral",
        "contempt": "contemptuous",
    }
    _CLIP_CACHE = {}

    def clip_base():
        """Cache the pretrained image encoder, CLIP model and tokenizer."""
        if "visual_sd" not in _CLIP_CACHE:
            clip = open_clip.create_model(CLIP_ARCH, pretrained=CLIP_PRETRAINED)
            clip.eval()
            tok = open_clip.get_tokenizer(CLIP_ARCH)
            _CLIP_CACHE["visual_sd"] = {k: v.clone() for k, v in clip.visual.state_dict().items()}
            _CLIP_CACHE["text"] = (clip, tok)
        return _CLIP_CACHE

    @torch.no_grad()
    def text_classifier(classes):
        """Average normalized text embeddings across prompts for each class."""
        key = tuple(classes)
        if key not in _CLIP_CACHE:
            clip, tok = clip_base()["text"]
            embs = []
            for c in classes:
                name = PROMPT_NAMES.get(c, c)
                e = F.normalize(
                    clip.encode_text(tok([t.format(name) for t in PROMPT_TEMPLATES])).float(), dim=-1
                ).mean(0)
                embs.append(F.normalize(e, dim=-1))
            _CLIP_CACHE[key] = torch.stack(embs)  # (K, 512)
        return _CLIP_CACHE[key].clone()

    class LoRAQKV(nn.Module):
        """Apply separate low-rank updates to Q, K and V with zero-initialized B."""

        def __init__(self, dim, r, alpha):
            super().__init__()
            self.scale = alpha / r
            self.A = nn.Parameter(torch.empty(3, r, dim))
            self.B = nn.Parameter(torch.zeros(3, dim, r))
            for i in range(3):
                nn.init.kaiming_uniform_(self.A[i], a=math.sqrt(5))

        def forward(self, W):  # W has shape (3 * dim, dim)
            delta = torch.cat([self.B[i] @ self.A[i] for i in range(3)], dim=0)
            return W + self.scale * delta.to(W.dtype)

    def add_lora(visual, r, alpha):
        n = 0
        for blk in visual.transformer.resblocks:
            attn = blk.attn
            W = getattr(attn, "in_proj_weight", None)
            if not isinstance(W, nn.Parameter):
                raise RuntimeError("LoRA requires a combined Q/K/V in_proj_weight in OpenCLIP.")
            parametrize.register_parametrization(attn, "in_proj_weight", LoRAQKV(W.shape[1], r, alpha))
            n += 1
        return n

    class CLIPPEFT(nn.Module):
        def __init__(self, visual, text_emb, method):
            super().__init__()
            self.visual, self.method = visual, method
            self.head = nn.Parameter(text_emb)  # Initialize from text embeddings
            self.register_buffer("logit_scale", torch.tensor(LOGIT_SCALE))

        def forward(self, x):
            if self.method == "linear":
                with torch.no_grad():
                    f = self.visual(x)
            else:
                f = self.visual(x)
            f = F.normalize(f.float(), dim=-1)
            return self.logit_scale * f @ F.normalize(self.head, dim=-1).t()

    def build_model(num_classes, classes=None, method=None, verbose=False):
        """Build a CLIP image encoder with a prompt-initialized cosine classifier."""
        method = method or PEFT_METHOD
        if classes is None or len(classes) != num_classes:
            raise ValueError("Provide the class names for the text prompts.")
        base = clip_base()
        visual = open_clip.create_model(CLIP_ARCH, pretrained=None).visual
        visual.load_state_dict(base["visual_sd"])
        for p in visual.parameters():
            p.requires_grad = False
        if method == "lora":
            n = add_lora(visual, LORA_RANK, LORA_ALPHA)
            if verbose:
                print(
                    f"  Applied LoRA (rank {LORA_RANK}, alpha {LORA_ALPHA}) to Q/K/V in {n} attention layers"
                )
        model = CLIPPEFT(visual, text_classifier(classes), method)
        if method == "zeroshot":
            model.head.requires_grad = False
        return model

    # Profile the initial model
    _classes0 = DATA[DATASETS_TO_RUN[0]][3]
    m = build_model(len(_classes0), _classes0, verbose=True).to(DEVICE)
    print("%s: %.2fM params, %.2f GMACs, %.0f FPS" % (MODEL_NAME, *model_cost(m)))
    n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(
        "Trainable parameters: %.3fM (%.2f%% of total)"
        % (n_tr / 1e6, 100 * n_tr / sum(p.numel() for p in m.parameters()))
    )
    with torch.no_grad():
        print(
            "Forward pass:",
            tuple(m.eval()(torch.randn(2, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)).shape),
            f"(expected (2, {len(_classes0)}))",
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
        model = build_model(k, classes).to(DEVICE)

        # Group parameters for AdamW
        trainable = [p for p in model.parameters() if p.requires_grad]  # Exclude the frozen image encoder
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
            "trainable_params_M": round(sum(p.numel() for p in trainable) / 1e6, 3),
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

    # Evaluate zero-shot CLIP separately
    zs_rows = []
    for name in DATASETS_TO_RUN:
        tr, va, te, classes = DATA[name]
        zs_model = build_model(len(classes), classes, method="zeroshot").to(DEVICE)
        _, _, test_dl = make_loaders(tr, va, te, seed=0)
        t = evaluate(zs_model, test_dl, len(classes))
        zs_rows.append(
            {
                "model": "clip_zeroshot",
                "dataset": name,
                "test_acc": round(t["acc"], 2),
                "test_mca": round(t["mca"], 2),
                "test_f1": round(t["f1"], 2),
                "per_class_acc": json.dumps(dict(zip(classes, t["per_class"]))),
            }
        )
        print(
            f"{name:8s} zero-shot  acc {t['acc']:.2f}  |  mean class acc {t['mca']:.2f}  |  macro-F1 {t['f1']:.2f}"
        )
        del zs_model
        torch.cuda.empty_cache()
    pd.DataFrame(zs_rows).to_csv(OUT_DIR.parent / "clip_zeroshot.csv", index=False)
    print(pd.DataFrame(zs_rows).drop(columns=["per_class_acc"]))

    def build_for_test(classes):
        return build_model(len(classes), classes)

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
    run_single("clip_lora", experiment)


if __name__ == "__main__":
    main()
