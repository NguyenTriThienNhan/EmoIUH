"""Attentive patch and token pooling for APViT."""

import os
from pathlib import Path

import torch
import torch.nn as nn


# First three IR-50 stages
class BottleneckIR(nn.Module):
    def __init__(self, in_c, depth, stride):
        super().__init__()
        if in_c == depth:
            self.shortcut_layer = nn.MaxPool2d(1, stride)
        else:
            self.shortcut_layer = nn.Sequential(
                nn.Conv2d(in_c, depth, (1, 1), stride, bias=False), nn.BatchNorm2d(depth)
            )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(in_c),
            nn.Conv2d(in_c, depth, (3, 3), (1, 1), 1, bias=False),
            nn.PReLU(depth),
            nn.Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            nn.BatchNorm2d(depth),
        )

    def forward(self, x):
        return self.res_layer(x) + self.shortcut_layer(x)


class IR50Stage3(nn.Module):
    # Input channels, output channels and number of units
    STAGES = [(64, 64, 3), (64, 128, 4), (128, 256, 14)]

    def __init__(self):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, (3, 3), 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64)
        )
        units = []
        for in_c, depth, n in self.STAGES:
            units.append(BottleneckIR(in_c, depth, 2))
            units += [BottleneckIR(depth, depth, 1) for _ in range(n - 1)]
        self.body = nn.Sequential(*units)  # Match the IR-50 checkpoint keys

    def forward(self, x):
        return self.body(self.input_layer(x))  # (B, 256, 14, 14)


# Vision Transformer with attentive token pooling
class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def gather_tokens(x, idx):
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


class PoolingAttention(nn.Module):
    def __init__(self, dim, num_heads, keep_rate=1.0):
        super().__init__()
        self.num_heads, self.keep_rate = num_heads, keep_rate
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale  # Attention scores before softmax
        keep = None
        if self.keep_rate < 1:
            # Sum the CLS attention scores over heads before softmax
            # Keep CLS and retain the original order of the selected tokens
            score = attn[:, :, 0, 1:].sum(dim=1)  # (B, N-1)
            n_keep = max(int((N - 1) * self.keep_rate), 1)
            if n_keep < N - 1:
                idx = score.topk(n_keep, dim=1, sorted=False).indices.sort(dim=1).values + 1
                keep = torch.cat([torch.zeros(B, 1, dtype=idx.dtype, device=idx.device), idx], dim=1)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x), keep


class PoolingBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, keep_rate):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = PoolingAttention(dim, num_heads, keep_rate)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        y, keep = self.attn(self.norm1(x))
        x = x + y
        if keep is not None:  # Pool before the MLP
            x = gather_tokens(x, keep)
        return x + self.mlp(self.norm2(x))


class APViT(nn.Module):
    def __init__(
        self,
        num_classes,
        embed_dim=768,
        depth=8,
        num_heads=8,
        mlp_ratio=3.0,
        patch_num=196,
        cnn_keep_num=160,
        vit_keep_rates=(1.0,) * 8,
    ):
        super().__init__()
        self.extractor = IR50Stage3()
        self.projs = nn.ModuleList([nn.Conv2d(256, embed_dim, 1)])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_pos_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.patch_pos_embed = nn.Parameter(torch.zeros(1, patch_num, embed_dim))
        self.blocks = nn.ModuleList(
            [PoolingBlock(embed_dim, num_heads, mlp_ratio, vit_keep_rates[i]) for i in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.zeros_(self.head.weight)  # Initialize the classification head to zero
        nn.init.zeros_(self.head.bias)
        self.cnn_keep_num = cnn_keep_num
        self.last_num_tokens = None  # Track the number of tokens after pooling

    def forward(self, x):
        f = self.projs[0](self.extractor(x))  # (B, D, 14, 14)
        score = f.abs().sum(dim=1).flatten(1)  # APP scores for the 196 patches
        t = f.flatten(2).transpose(1, 2)  # (B, 196, D)
        if t.shape[1] != self.patch_pos_embed.shape[1]:
            raise ValueError(
                f"Patch count {t.shape[1]} != {self.patch_pos_embed.shape[1]}. APViT requires IMG_SIZE = 112"
            )
        t = t + self.patch_pos_embed
        if self.cnn_keep_num < t.shape[1]:
            idx = score.topk(self.cnn_keep_num, dim=1, sorted=False).indices.sort(dim=1).values
            t = gather_tokens(t, idx)
        z = torch.cat([self.cls_token.expand(t.shape[0], -1, -1) + self.cls_pos_embed, t], dim=1)
        for blk in self.blocks:
            z = blk(z)
        self.last_num_tokens = z.shape[1]
        return self.head(self.norm(z)[:, 0])


# Load pretrained weights
def find_in_input(names, INPUT_ROOT):
    for name in names:
        for dp, _, files in os.walk(INPUT_ROOT):
            if name in files:
                return Path(dp) / name
    return None


def unwrap(sd):
    for key in ("state_dict", "model"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def load_ir50(extractor, path):
    # Accept both face.evoLVe and POSTER V2 key formats
    sd = unwrap(torch.load(path, map_location="cpu", weights_only=False))
    offsets = {"body1": 0, "body2": 3, "body3": 7}
    new = {}
    for k, v in sd.items():
        p = k.split(".")
        if p[0] in offsets:
            p = ["body", str(int(p[1]) + offsets[p[0]])] + p[2:]
        new[".".join(p)] = v
    own = extractor.state_dict()
    ok = {k: v for k, v in new.items() if k in own and own[k].shape == v.shape}
    missing = [k for k in own if k not in ok and not k.endswith("num_batches_tracked")]
    if missing:
        raise RuntimeError(
            f"IR-50: {len(missing)} parameters missing in {path.name}, including {missing[:5]}"
        )
    extractor.load_state_dict(ok, strict=False)
    return len(ok)


def load_vit_small(model, path):
    sd = unwrap(torch.load(path, map_location="cpu", weights_only=False))
    pos = sd.pop("pos_embed")  # (1, 197, 768)
    new = {"cls_pos_embed": pos[:, :1], "patch_pos_embed": pos[:, 1:]}
    new.update({k: v for k, v in sd.items() if k.startswith(("blocks.", "norm.")) or k == "cls_token"})
    own = model.state_dict()
    want = [
        k for k in own if k.startswith(("blocks.", "norm.", "cls_token", "cls_pos_embed", "patch_pos_embed"))
    ]
    bad = [k for k in want if k not in new or new[k].shape != own[k].shape]
    if bad:
        raise RuntimeError(f"ViT-Small: {len(bad)} mismatched parameters, including {bad[:5]}")
    model.load_state_dict({k: new[k] for k in want}, strict=False)
    return len(want)
