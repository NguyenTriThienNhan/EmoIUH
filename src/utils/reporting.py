"""Save training curves, test predictions and per-class statistics."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from src.utils.data import FERDataset


def plot_run(name, seed, hist, cm, classes, *, MODEL_NAME, OUT_DIR):
    h = pd.DataFrame(hist)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    a1.plot(h.epoch, h.train_acc, color="#2a78d6", lw=2, label="train acc")
    a1.plot(h.epoch, h.val_acc, color="#eb6834", lw=2, label="val acc")
    a1.set_xlabel("epoch")
    a1.set_ylabel("accuracy (%)")
    a1.legend(frameon=False)
    a1.set_title(f"{MODEL_NAME} / {name} / seed {seed}", loc="left", fontsize=10)
    a1.spines[["top", "right"]].set_visible(False)
    a1.grid(axis="y", color="#e6e6e3")
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    a2.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    a2.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
    a2.set_yticks(range(len(classes)), classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            a2.text(
                j,
                i,
                f"{100 * norm[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if norm[i, j] > 0.55 else "#222",
            )
    a2.set_xlabel("Predicted")
    a2.set_ylabel("Actual")
    a2.set_title("confusion matrix (test, %)", loc="left", fontsize=10)
    plt.tight_layout()
    fig.savefig(OUT_DIR / f"{name}_s{seed}_curves_cm.png", dpi=120)
    plt.close(fig)


def report(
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
):
    """Summarize completed runs and evaluate the saved checkpoints."""
    RESULTS = OUT_DIR / "results.csv"
    res = pd.read_csv(RESULTS)
    print(res.drop(columns=["per_class_acc"]))

    def pm(s):
        return f"{s.mean():.2f} ± {s.std():.2f}" if len(s) > 1 else f"{s.mean():.2f}"

    summary = (
        res.groupby("dataset")
        .agg(
            seeds=("seed", "nunique"),
            acc=("test_acc", pm),
            mca=("test_mca", pm),
            f1=("test_f1", pm),
            params_M=("params_M", "first"),
            gmacs=("gmacs", "first"),
            fps=("fps", "median"),
        )
        .reindex([d for d in DATASETS_TO_RUN if d in set(res.dataset)])
    )
    summary.insert(0, "model", MODEL_NAME)
    summary.to_csv(OUT_DIR / "summary.csv")
    print(summary)

    print("\nPer-class accuracy (first seed):")
    for _, r in res.drop_duplicates("dataset").iterrows():
        print(f"  {r.dataset:10s}", json.loads(r.per_class_acc))

    from sklearn.metrics import precision_recall_fscore_support

    FIG_DIR = OUT_DIR / "figures"
    FIG_DIR.mkdir(exist_ok=True)
    # Use the same class colors throughout
    PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e3"
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.titlelocation": "left",
            "axes.titlesize": 11,
            "axes.titlecolor": INK,
            "legend.frameon": False,
            "figure.dpi": 100,
        }
    )

    def style_grid(ax):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)

    def save(fig, fname):
        fig.savefig(FIG_DIR / fname, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def available(name):
        return sorted(res.loc[res.dataset == name, "seed"].unique())

    # Recompute predictions from the best checkpoint
    @torch.no_grad()
    def predict_test(name, seed):
        tr, va, te, classes = DATA[name]
        path = OUT_DIR / f"{name}_s{seed}_best.pt"
        if not path.exists():
            print(f"  Missing {path.name}, skipping")
            return None
        model = build_for_test(classes).to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()
        dl = DataLoader(FERDataset(te, eval_tf), BATCH_SIZE * 2, shuffle=False, num_workers=NUM_WORKERS)
        probs = []
        for x, _ in dl:
            with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP and DEVICE.type == "cuda"):
                probs.append(model(x.to(DEVICE)).float().softmax(1).cpu().numpy())
        del model
        torch.cuda.empty_cache()
        probs = np.concatenate(probs)
        return {
            "y": te["label"].to_numpy(),
            "p": probs.argmax(1),
            "prob": probs,
            "paths": te["path"].to_numpy(),
        }

    PRED = {}
    for name in DATASETS_TO_RUN:
        for seed in available(name):
            out = predict_test(name, seed)
            if out is not None:
                PRED[(name, seed)] = out
                print(f"  {name} seed {seed}: test acc {100 * (out['y'] == out['p']).mean():.2f}%")

    def plot_curves(name):
        hs = []
        for seed in available(name):
            f = OUT_DIR / f"{name}_s{seed}_history.csv"
            if f.exists():
                hs.append(pd.read_csv(f).assign(seed=seed))
        if not hs:
            return
        h = pd.concat(hs)
        agg = h.groupby("epoch").agg(["mean", "min", "max"])
        best = res.loc[res.dataset == name, "best_epoch"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
        panels = [
            ("Loss (train)", [("train_loss", "train", PALETTE[0])], "loss"),
            (
                "Accuracy",
                [("train_acc", "train", PALETTE[0]), ("val_acc", "val", PALETTE[1])],
                "accuracy (%)",
            ),
            ("Macro-F1 (val)", [("val_f1", "val", PALETTE[1])], "macro-F1 (%)"),
        ]
        for ax, (title, series, ylab) in zip(axes, panels):
            for col, lab, color in series:
                ax.plot(agg.index, agg[(col, "mean")], color=color, lw=2, label=lab)
                if h.seed.nunique() > 1:
                    ax.fill_between(
                        agg.index, agg[(col, "min")], agg[(col, "max")], color=color, alpha=0.15, lw=0
                    )
            for b in best:
                ax.axvline(b, color=MUTED, ls="--", lw=1)
            ax.set_title(title)
            ax.set_xlabel("epoch")
            ax.set_ylabel(ylab)
            style_grid(ax)
            if len(series) > 1:
                ax.legend(loc="lower right")
        fig.suptitle(f"{MODEL_NAME} / {name}  ({h.seed.nunique()} seed)", x=0.01, ha="left", color=INK)
        fig.tight_layout()
        save(fig, f"curves_{name}.png")

    for name in DATASETS_TO_RUN:
        plot_curves(name)

    def plot_confusion(name):
        keys = [k for k in PRED if k[0] == name]
        if not keys:
            return
        classes = DATA[name][3]
        k = len(classes)
        cm = sum(confusion_matrix(PRED[x]["y"], PRED[x]["p"], labels=list(range(k))) for x in keys)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, axes = plt.subplots(1, 2, figsize=(2 * (1.2 + 0.72 * k) + 1, 1.0 + 0.72 * k))
        for ax, mat, fmt, title in (
            (axes[0], cm, "{:.0f}", "Count"),
            (axes[1], norm * 100, "{:.0f}", "Row percentage"),
        ):
            scale = mat / mat.max() if title == "Count" else mat / 100
            ax.imshow(scale, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(k), classes, rotation=45, ha="right", fontsize=9)
            ax.set_yticks(range(k), classes, fontsize=9)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.spines[:].set_visible(False)
            for i in range(k):
                for j in range(k):
                    ax.text(
                        j,
                        i,
                        fmt.format(mat[i, j]),
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if scale[i, j] > 0.55 else INK,
                    )
            ax.set_title(f"{name}: {title}")
        fig.tight_layout()
        save(fig, f"confusion_{name}.png")

    for name in DATASETS_TO_RUN:
        plot_confusion(name)

    def per_class_report(name):
        keys = [k for k in PRED if k[0] == name]
        if not keys:
            return None
        classes = DATA[name][3]
        k = len(classes)
        rows = []
        for key in keys:
            p, r, f, n = precision_recall_fscore_support(
                PRED[key]["y"], PRED[key]["p"], labels=list(range(k)), zero_division=0
            )
            rows.append(
                pd.DataFrame(
                    {
                        "class": classes,
                        "precision": 100 * p,
                        "recall": 100 * r,
                        "f1": 100 * f,
                        "n_test": n,
                        "seed": key[1],
                    }
                )
            )
        df = pd.concat(rows)
        rep = df.groupby("class", sort=False).agg(
            precision=("precision", "mean"),
            precision_std=("precision", "std"),
            recall=("recall", "mean"),
            recall_std=("recall", "std"),
            f1=("f1", "mean"),
            f1_std=("f1", "std"),
            n_test=("n_test", "first"),
        )
        rep.round(2).to_csv(OUT_DIR / f"per_class_{name}.csv")
        return rep

    def plot_per_class(name, rep):
        x = np.arange(len(rep))
        w = 0.26
        fig, ax = plt.subplots(figsize=(1.3 * len(rep) + 2, 4.2))
        for i, (m, lab) in enumerate((("precision", "precision"), ("recall", "Recall"), ("f1", "F1"))):
            err = rep[f"{m}_std"].fillna(0).to_numpy()
            ax.bar(
                x + (i - 1) * w,
                rep[m],
                width=w - 0.03,
                color=PALETTE[i],
                label=lab,
                yerr=err if err.any() else None,
                error_kw=dict(ecolor=INK, elinewidth=1, capsize=2),
            )
        ax.set_xticks(x, [f"{c}\n(n={int(n)})" for c, n in zip(rep.index, rep.n_test)], fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_ylabel("%")
        style_grid(ax)
        ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12))
        ax.set_title(f"{MODEL_NAME} / {name}: per-class test scores", pad=28)
        fig.tight_layout()
        save(fig, f"per_class_{name}.png")

    for name in DATASETS_TO_RUN:
        rep = per_class_report(name)
        if rep is not None:
            print(f"\n===== {name}")
            print(rep.round(2))
            plot_per_class(name, rep)

    def plot_overall():
        metrics_ = [("test_acc", "accuracy"), ("test_mca", "mean class acc"), ("test_f1", "macro-F1")]
        names = [d for d in DATASETS_TO_RUN if d in set(res.dataset)]
        g = res.groupby("dataset")
        x = np.arange(len(names))
        w = 0.26
        fig, ax = plt.subplots(figsize=(2.4 * len(names) + 2.5, 4))
        for i, (col, lab) in enumerate(metrics_):
            mean = g[col].mean().reindex(names).to_numpy()
            std = g[col].std().reindex(names).fillna(0).to_numpy()
            bars = ax.bar(
                x + (i - 1) * w,
                mean,
                width=w - 0.03,
                color=PALETTE[i],
                label=lab,
                yerr=std if std.any() else None,
                error_kw=dict(ecolor=INK, elinewidth=1, capsize=3),
            )
            for b, v, e in zip(bars, mean, std):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + e + 1.2,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=INK,
                )
        ax.set_xticks(x, names)
        ax.set_ylim(0, 105)
        ax.set_ylabel("%")
        style_grid(ax)
        ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13))
        ax.set_title(f"{MODEL_NAME}: test scores ({res.seed.nunique()} seed)", pad=28)
        fig.tight_layout()
        save(fig, "overall.png")

    plot_overall()

    def plot_errors(name, n=16, seed_pick=0):
        keys = sorted(k for k in PRED if k[0] == name)
        if not keys:
            return
        d = PRED[keys[0]]
        classes = DATA[name][3]
        wrong = np.where(d["y"] != d["p"])[0]
        if len(wrong) == 0:
            print(f"{name}: all test images were classified correctly")
            return
        rng = np.random.default_rng(seed_pick)
        pick = rng.choice(wrong, size=min(n, len(wrong)), replace=False)
        cols = 8
        rows = int(np.ceil(len(pick) / cols))
        fig, axes = plt.subplots(
            rows, cols, figsize=(cols * 1.9, rows * 2.2 + 0.4), gridspec_kw={"hspace": 0.32}
        )
        for ax in np.atleast_1d(axes).ravel():
            ax.axis("off")
        for ax, i in zip(np.atleast_1d(axes).ravel(), pick):
            ax.imshow(Image.open(d["paths"][i]).convert("RGB"))
            ax.set_title(
                f"True: {classes[d['y'][i]]}\nPredicted: {classes[d['p'][i]]} ({100 * d['prob'][i].max():.0f}%)",
                fontsize=8,
                loc="center",
                color=INK,
            )
        fig.suptitle(
            f"{name}: {len(wrong)}/{len(d['y'])} test images misclassified (seed {keys[0][1]}), showing {len(pick)}",
            x=0.01,
            ha="left",
            color=INK,
            fontsize=10,
        )
        fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=1 - 0.75 / (rows * 2.2 + 0.4))
        save(fig, f"errors_{name}.png")

    for name in DATASETS_TO_RUN:
        plot_errors(name)

    print("\nSaved figures:", sorted(p.name for p in FIG_DIR.glob("*.png")))
