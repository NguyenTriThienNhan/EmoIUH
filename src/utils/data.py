"""Load RAF-DB and FERPlus for the five FER experiments."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_dir(root, name, max_depth=4):
    """Find the shallowest matching folder under root."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    level = [root]
    for _ in range(max_depth + 1):
        nxt = []
        for d in level:
            if d.name.lower() == name.lower() and d != root:
                return d
            try:
                subs = [p for p in d.iterdir() if p.is_dir()]
            except PermissionError:
                continue
            if len(subs) < 200:  # Skip large image directories
                nxt += subs
        level = nxt
    raise FileNotFoundError(f"Cannot find directory '{name}' under {root}")


def list_images(d):
    out = []
    for dp, _, files in os.walk(d):
        out += [os.path.join(dp, f) for f in files if os.path.splitext(f)[1].lower() in IMG_EXTS]
    return sorted(out)


def load_folder_split(root, split_dir, class_dirs):
    base = find_dir(root, split_dir)
    present = {p.name.lower(): p for p in base.iterdir() if p.is_dir()}
    rows = []
    for label, cd in enumerate(class_dirs):
        if cd.lower() not in present:
            raise FileNotFoundError(f"Missing class folder '{cd}' under {base}. Found: {sorted(present)}")
        rows += [(p, label) for p in list_images(present[cd.lower()])]
    return pd.DataFrame(rows, columns=["path", "label"])


def auto_find_folder_root(train_dir, test_dir, class_dirs, search_root, max_depth=5):
    """Find a training and test pair with the requested class folders."""
    want = {c.lower() for c in class_dirs}
    for dp, dirs, _ in os.walk(search_root):
        if len(Path(dp).relative_to(search_root).parts) >= max_depth:
            dirs[:] = []
            continue
        low = {d.lower(): d for d in dirs}
        if train_dir.lower() in low and test_dir.lower() in low:
            sub = {s.lower() for s in os.listdir(os.path.join(dp, low[train_dir.lower()]))}
            if want <= sub:
                return Path(dp)
    return None


def find_csv(path, names, search_root):
    """Use an explicit CSV path or search the input directory."""
    if path != "auto" and Path(path).exists():
        return Path(path)
    for dp, _, files in os.walk(search_root):
        for n in names:
            if n in files:
                return Path(dp) / n
    raise FileNotFoundError(
        f"Cannot find {names} (configured path: {path}). Check the FER2013 and FERPlus CSV files."
    )


FERPLUS_CLASSES = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]


class FERDataset(Dataset):
    """Load RGB faces and apply the split-specific transform."""

    def __init__(self, df, tf):
        self.paths, self.labels, self.tf = df["path"].tolist(), df["label"].to_numpy(), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")  # Convert grayscale inputs to three channels
        return self.tf(img), int(self.labels[i])


def sqrt_sample_weights(labels):
    """Assign each image the inverse square root of its class count."""
    counts = np.bincount(labels)
    return 1.0 / np.sqrt(counts[labels])


def expected_class_share(labels):
    """Return expected class percentages before and after resampling."""
    counts = np.bincount(labels)
    return 100 * counts / counts.sum(), 100 * np.sqrt(counts) / np.sqrt(counts).sum()


def load_data(DATASETS, DATASETS_TO_RUN, INPUT_ROOT, CACHE_DIR, SPLIT_SEED):
    """Read both datasets and print class counts for each split."""

    def load_ferplus(fer2013_csv, ferplus_csv, cache_dir):
        fer_path = find_csv(fer2013_csv, ["fer2013.csv", "icml_face_data.csv"], INPUT_ROOT)
        new_path = find_csv(
            ferplus_csv, ["fer2013new.csv"], INPUT_ROOT if ferplus_csv == "auto" else Path(ferplus_csv).parent
        )
        print(f"  Images: {fer_path}\n  Labels: {new_path}")
        fer = pd.read_csv(fer_path)
        fer.columns = [c.strip() for c in fer.columns]  # Trim whitespace in the original CSV headers
        new = pd.read_csv(new_path)
        if not {"pixels", "Usage"} <= set(fer.columns):
            raise ValueError(
                f"{fer_path.name} is missing 'pixels' or 'Usage' (columns: {list(fer.columns)}). "
                "Use the original FER2013 CSV file."
            )
        if len(fer) != len(new):
            raise ValueError(
                f"Row counts differ: {fer_path.name} has {len(fer)}, fer2013new.csv has {len(new)} (expected 35887)."
            )
        cols = {c.lower(): c for c in new.columns}
        votes = new[[cols[c] for c in FERPLUS_CLASSES]].to_numpy()
        junk = np.maximum(new[cols["unknown"]].to_numpy(), new[cols["nf"]].to_numpy())
        usage = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}
        img_dir = Path(cache_dir) / "ferplus"
        img_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, (px, use) in enumerate(zip(fer["pixels"], fer["Usage"].astype(str).str.strip())):
            top = votes[i].max()
            if top <= 0 or junk[i] >= top or use not in usage:
                continue
            f = img_dir / f"{i:05d}.png"
            if not f.exists():
                Image.fromarray(np.asarray(px.split(), dtype=np.uint8).reshape(48, 48)).save(f)
            rows.append((str(f), int(votes[i].argmax()), usage[use]))
        df = pd.DataFrame(rows, columns=["path", "label", "split"])
        parts = [
            df[df.split == s][["path", "label"]].reset_index(drop=True) for s in ("train", "val", "test")
        ]
        return (*parts, list(FERPLUS_CLASSES))

    def load_dataset(name):
        c = DATASETS[name]
        if c["type"] == "ferplus_csv":
            return load_ferplus(c["fer2013_csv"], c["ferplus_csv"], CACHE_DIR)
        if not Path(c["root"]).exists():
            found = auto_find_folder_root(c["train_dir"], c["test_dir"], c["class_dirs"], INPUT_ROOT)
            if found is None:
                raise FileNotFoundError(
                    f"[{name}] Cannot find '{c['root']}' or a folder containing "
                    f"'{c['train_dir']}/' and '{c['test_dir']}/'. Check the dataset location."
                )
            print(f"  [{name}] Using {found} instead of '{c['root']}'")
            c["root"] = str(found)
        train = load_folder_split(c["root"], c["train_dir"], c["class_dirs"])
        test = load_folder_split(c["root"], c["test_dir"], c["class_dirs"])
        # Reserve a stratified validation split, keeping the official test set intact
        train, val = train_test_split(
            train, test_size=c.get("val_ratio", 0.1), stratify=train["label"], random_state=SPLIT_SEED
        )
        return (
            train.reset_index(drop=True),
            val.reset_index(drop=True),
            test.reset_index(drop=True),
            c["classes"],
        )

    DATA = {}
    for name in DATASETS_TO_RUN:
        tr, va, te, classes = load_dataset(name)
        DATA[name] = (tr, va, te, classes)
        counts = pd.DataFrame(
            {s: d["label"].value_counts().sort_index() for s, d in (("train", tr), ("val", va), ("test", te))}
        )
        counts.index = [classes[i] for i in counts.index]
        print(f"\n===== {name}: train {len(tr)} | val {len(va)} | test {len(te)}")
        print(counts.fillna(0).astype(int).T)

    def show_samples(name, per_class=6, seed=0):
        tr, _, _, classes = DATA[name]
        rng = np.random.default_rng(seed)
        fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 1.3, len(classes) * 1.4))
        for c, cname in enumerate(classes):
            paths = tr[tr.label == c].path.to_numpy()
            pick = rng.choice(paths, size=min(per_class, len(paths)), replace=False)
            for k in range(per_class):
                ax = axes[c, k]
                ax.axis("off")
                if k < len(pick):
                    ax.imshow(Image.open(pick[k]).convert("RGB"))
                if k == 0:
                    ax.set_title(cname, fontsize=9, loc="left")
        fig.suptitle(name, x=0.01, ha="left")
        plt.tight_layout()
        plt.close(fig)

    for name in DATASETS_TO_RUN:
        show_samples(name)
    return DATA
