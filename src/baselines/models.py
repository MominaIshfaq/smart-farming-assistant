"""Module 2 - the 8 established baselines (4 per track).

Image  : ResNet-50, MobileNetV2, DenseNet-121, EfficientNet-B0   (torchvision, ImageNet-pretrained)
Tabular: MLP, Residual MLP, 1D-CNN, FT-Transformer (self-attention over feature tokens)

Every model's forward takes the batch inputs without the label: model(x)
"""
import torch
import torch.nn as nn
from torchvision import models as tvm

from src.common import load_json, pre_dir


# --------------------------------------------------------------------- image
def build_image_model(name, nc, pretrained):
    w = "IMAGENET1K_V1" if pretrained else None
    if name == "resnet50":
        m = tvm.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, nc)
    elif name == "mobilenet_v2":
        m = tvm.mobilenet_v2(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, nc)
    elif name == "densenet121":
        m = tvm.densenet121(weights=w)
        m.classifier = nn.Linear(m.classifier.in_features, nc)
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, nc)
    else:
        raise ValueError(name)
    return m


# ------------------------------------------------------------------- tabular
class MLP(nn.Module):
    def __init__(self, d, nc, h=(128, 64), p=0.2):
        super().__init__()
        layers, prev = [], d
        for k in h:
            layers += [nn.Linear(prev, k), nn.BatchNorm1d(k), nn.ReLU(), nn.Dropout(p)]
            prev = k
        self.net = nn.Sequential(*layers, nn.Linear(prev, nc))

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, h, p):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h))

    def forward(self, x):
        return x + self.f(x)


class ResidualMLP(nn.Module):
    def __init__(self, d, nc, h=128, blocks=3, p=0.1):
        super().__init__()
        self.inp = nn.Linear(d, h)
        self.blocks = nn.Sequential(*[ResBlock(h, p) for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, nc))

    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))


class CNN1D(nn.Module):
    def __init__(self, d, nc, p=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(64 * d, 128), nn.ReLU(),
                                  nn.Dropout(p), nn.Linear(128, nc))

    def forward(self, x):
        return self.head(self.conv(x.unsqueeze(1)))


class FTTransformer(nn.Module):
    """Feature-tokenizer transformer: each scalar feature -> d-dim token, CLS token readout."""

    def __init__(self, d, nc, dim=32, heads=4, layers=2, p=0.1):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d, dim) * 0.1)
        self.b = nn.Parameter(torch.zeros(d, dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        enc = nn.TransformerEncoderLayer(dim, heads, dim * 2, p, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, nc))

    def forward(self, x):
        tok = x.unsqueeze(-1) * self.w + self.b
        tok = torch.cat([self.cls.expand(len(x), -1, -1), tok], 1)
        return self.head(self.enc(tok)[:, 0])


# ------------------------------------------------------------------- factory
def build_model(track, name, cfg, pretrained=None):
    pretrained = cfg.get("pretrained", True) if pretrained is None else pretrained
    nc = len(load_json(pre_dir(cfg) / f"{track}_class_map.json"))
    if track == "image":
        return build_image_model(name, nc, pretrained)
    if track == "tabular":
        d = len(cfg["tabular"]["features"])
        return {"mlp": MLP, "residual_mlp": ResidualMLP, "cnn1d": CNN1D, "ft_transformer": FTTransformer}[name](d, nc)
    raise ValueError(track)
