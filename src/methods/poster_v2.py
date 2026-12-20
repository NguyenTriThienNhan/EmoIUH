"""Load the POSTER V2 revision used in the original experiment."""

import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch


def prepare_poster(INPUT_ROOT, CACHE_DIR, POSTER_REPO, POSTER_WEIGHTS):
    """Prepare a private copy of the official model and its loading code."""
    WORK = CACHE_DIR / "posterv2"
    REPO_DIR = WORK / "POSTER_V2"
    PRETRAIN_DIR = WORK / "pretrain"
    WORK.mkdir(parents=True, exist_ok=True)

    # Load the official source
    revision = "18de559"
    if not (REPO_DIR / "models").exists():
        subprocess.run(["git", "clone", "--no-checkout", POSTER_REPO, str(REPO_DIR)], check=True)
        subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "--detach", revision], check=True)
    commit = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], text=True).strip()
    if not commit.startswith(revision):
        raise RuntimeError(f"Expected POSTER V2 {revision} in {REPO_DIR}, found {commit}.")
    print("POSTER V2 commit:", commit)

    # Load pretrained weights
    def is_torch_file(p):
        try:
            torch.load(p, map_location="cpu", weights_only=False)
            return True
        except Exception:
            return False

    def find_in_input(fname):
        for dp, _, files in os.walk(INPUT_ROOT):
            if fname in files:
                return Path(dp) / fname
        return None

    WEIGHT_PATHS = {}
    for fname, gid in POSTER_WEIGHTS.items():
        p = find_in_input(fname)
        if p is None:
            p = PRETRAIN_DIR / fname
            if not (p.exists() and is_torch_file(p)):
                PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
                import gdown

                gdown.download(f"https://drive.google.com/uc?id={gid}", str(p), quiet=False)
        if not (p.exists() and is_torch_file(p)):
            raise FileNotFoundError(
                f"Could not load {fname}. Download the weights from "
                f"https://drive.google.com/file/d/{gid} "
                f"and place them under the data directory."
            )
        WEIGHT_PATHS[fname] = str(p)
        print(f"{fname}: {p} ({p.stat().st_size / 1e6:.1f} MB)")

    # Apply compatibility changes to a temporary copy
    patch_dir = tempfile.TemporaryDirectory(dir=WORK)
    PATCHED = Path(patch_dir.name) / "posterv2_patched"
    shutil.copytree(REPO_DIR / "models", PATCHED)
    (PATCHED / "__init__.py").write_text("")
    loader = (
        "import os as _os\nimport torch as _torch\n"
        f"_FERLAB_WEIGHTS = {WEIGHT_PATHS!r}\n"
        "def _ferlab_load(path, *args, **kwargs):\n"
        "    name = _os.path.basename(str(path).replace('\\\\', '/'))\n"
        "    return _torch.load(_FERLAB_WEIGHTS.get(name, path), map_location='cpu', weights_only=False)\n"
    )
    f = PATCHED / "PosterV2_8cls.py"
    code_src = f.read_text(encoding="utf-8")
    code_src = re.sub(r"^from thop import profile\s*$", "profile = None", code_src, flags=re.M)
    n_load = code_src.count("torch.load(")
    code_src = code_src.replace("torch.load(", "_ferlab_load(")
    code_src = re.sub(r"int\(torch\.div\(([^,()]+), ([^()]+)\)\.item\(\)\)", r"int((\1) // (\2))", code_src)
    code_src = code_src.replace("head_dim = torch.div(dim, num_heads)", "head_dim = dim / num_heads")
    assert n_load == 2, f"Unexpected POSTER V2 source: found {n_load} torch.load calls instead of two"
    assert "torch.div(" not in code_src, "Unexpected torch.div call in POSTER V2. Check the source revision."
    f.write_text(loader + code_src, encoding="utf-8")

    if str(PATCHED.parent) not in sys.path:
        sys.path.insert(0, str(PATCHED.parent))
    for m in [m for m in sys.modules if m.split(".")[0] == "posterv2_patched"]:
        del sys.modules[m]
    PosterV2 = importlib.import_module("posterv2_patched.PosterV2_8cls").pyramid_trans_expr2
    print("Loaded POSTER V2:", PosterV2.__name__)
    return PosterV2, patch_dir
