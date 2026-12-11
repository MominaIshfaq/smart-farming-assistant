"""Shared helpers: config, seeding, paths, json IO."""
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def abs_path(rel):
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def _ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def pre_dir(cfg):
    return _ensure(abs_path(cfg["paths"]["preprocessors"]))


def base_dir(cfg):
    return _ensure(abs_path(cfg["paths"]["baselines"]))


def exp_dir(cfg):
    return _ensure(abs_path(cfg["paths"]["experiments"]))


def manifest_path(cfg):
    p = abs_path(cfg["paths"]["manifest"])
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def get_device(cfg):
    d = cfg.get("device", "auto")
    if d == "auto":
        d = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(d)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def class_names(cfg, track):
    m = load_json(pre_dir(cfg) / f"{track}_class_map.json")
    return [m[str(i)] for i in range(len(m))]
