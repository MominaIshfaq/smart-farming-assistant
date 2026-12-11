"""Reload every SAVED checkpoint from the manifest and benchmark on the held-out TEST split.

Usage: python -m src.baselines.evaluate_baselines --track all
Writes experiments/lab3_baselines_table.csv, per-model confusion matrices and class reports.
"""
import argparse

import pandas as pd
import torch

from src.baselines.datasets import get_loaders
from src.baselines.models import build_model
from src.common import (base_dir, exp_dir, get_device, load_config, load_json, manifest_path,
                        save_json)
from src.metrics import evaluate_model, plot_confusion_matrix

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="all", choices=["all", "image", "tabular"])
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    device = get_device(cfg)
    manifest = load_json(manifest_path(cfg))
    rows = []
    for e in manifest:
        if a.track != "all" and e["track"] != a.track:
            continue
        track, name = e["track"], e["model"]
        loaders, names = get_loaders(track, name, cfg)
        model = build_model(track, name, cfg, pretrained=False)
        model.load_state_dict(torch.load(base_dir(cfg) / e["file"], map_location="cpu"))
        res, cm, report = evaluate_model(model, loaders["test"], device, names)
        plot_confusion_matrix(cm, names, exp_dir(cfg) / f"{track}_{name}_confusion.png", f"{track}/{name}")
        save_json(report, exp_dir(cfg) / f"{track}_{name}_class_report.json")
        rows.append({"track": track, "model": name, **res, "size_mb": e["size_mb"], "best_val_epoch": e["best_val_epoch"]})
        print(f"[{track}/{name}] acc={res['accuracy']:.4f} f1_macro={res['f1_macro']:.4f} "
              f"latency={res['latency_ms_per_sample']:.2f}ms params={res['params_M']:.2f}M")
    df = pd.DataFrame(rows).round(4)
    df.to_csv(exp_dir(cfg) / "lab3_baselines_table.csv", index=False)
    print(df.to_string(index=False))
