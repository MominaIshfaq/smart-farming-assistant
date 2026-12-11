"""Module 1 - deterministic, leakage-free data pipeline (image + tabular tracks).

Usage:  python -m src.data_pipeline --track all [--config configs/config.yaml]

Outputs (saved_models/preprocessors/):
  <track>_split.json      exact train/val/test indices + labels  (reused by Lab 4)
  <track>_class_map.json  {"0": "class name", ...}
  scaler.pkl              StandardScaler fitted on TRAIN only   (tabular)
  image_norm.json         ImageNet mean/std                     (image)
experiments/<track>_split_summary.csv  -> per-class counts per split (report evidence)
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.common import (abs_path, exp_dir, load_config, pre_dir, save_json,
                        set_seed)


# ----------------------------------------------------------------- splitting
def stratified_split(y, cfg):
    r, seed = cfg["split"], cfg["seed"]
    assert abs(r["train"] + r["val"] + r["test"] - 1.0) < 1e-6, "split ratios must sum to 1"
    y = np.asarray(y)
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=r["test"], stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=r["val"] / (r["train"] + r["val"]),
                              stratify=y[trv], random_state=seed)
    split = {k: sorted(int(i) for i in v) for k, v in
             {"train": tr, "val": va, "test": te}.items()}
    s = {k: set(v) for k, v in split.items()}
    assert not (s["train"] & s["val"] or s["train"] & s["test"] or s["val"] & s["test"]), "LEAKAGE: overlap"
    assert sum(len(v) for v in s.values()) == len(y)
    return split


def _summary(track, labels, split, names, cfg):
    labels = np.asarray(labels)
    rows = []
    for i, n in enumerate(names):
        rows.append({"class": n, **{k: int((labels[v] == i).sum()) for k, v in split.items()}})
    df = pd.DataFrame(rows)
    df.loc[len(df)] = ["TOTAL", *[len(v) for v in split.values()]]
    df.to_csv(exp_dir(cfg) / f"{track}_split_summary.csv", index=False)
    print(f"[{track}] split sizes:", {k: len(v) for k, v in split.items()})


def _save(track, cfg, names, labels, split, extra=None):
    save_json({str(i): n for i, n in enumerate(names)}, pre_dir(cfg) / f"{track}_class_map.json")
    payload = {"seed": cfg["seed"], "ratios": cfg["split"], "labels": [int(x) for x in labels], **split}
    payload.update(extra or {})
    save_json(payload, pre_dir(cfg) / f"{track}_split.json")
    _summary(track, labels, split, names, cfg)


# --------------------------------------------------------------------- image
def build_image(cfg):
    c = cfg["image"]
    root = abs_path(c["data_dir"])
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    paths, labels = [], []
    for i, cl in enumerate(classes):
        for f in sorted((root / cl).iterdir()):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(f"{cl}/{f.name}")
                labels.append(i)
    split = stratified_split(labels, cfg)
    save_json({"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
              pre_dir(cfg) / "image_norm.json")
    _save("image", cfg, classes, labels, split, {"root": str(root), "paths": paths})
    # NOTE: PlantVillage has several photos of the same leaf; a random split can put
    # near-duplicates in train and test. Report this as a limitation in the Lab 3 report.


# ------------------------------------------------------------------- tabular
def build_tabular(cfg):
    c = cfg["tabular"]
    df = pd.read_csv(abs_path(c["csv"]))
    df = df.dropna(subset=c["features"] + [c["label"]]).drop_duplicates().reset_index(drop=True)
    le = LabelEncoder()
    y = le.fit_transform(df[c["label"]].astype(str))
    X = df[c["features"]].values.astype("float32")
    split = stratified_split(y, cfg)
    scaler = StandardScaler().fit(X[split["train"]])          # fit on TRAIN only
    joblib.dump(scaler, pre_dir(cfg) / "scaler.pkl")
    clean_csv = pre_dir(cfg) / "tabular_clean.csv"
    df.to_csv(clean_csv, index=False)
    _save("tabular", cfg, list(le.classes_), y, split, {"clean_csv": str(clean_csv)})


BUILDERS = {"image": build_image, "tabular": build_tabular}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="all", choices=["all", *BUILDERS])
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    for t in (BUILDERS if a.track == "all" else [a.track]):
        BUILDERS[t](cfg)
