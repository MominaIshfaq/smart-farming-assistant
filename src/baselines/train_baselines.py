"""Train all baselines under identical conditions (same splits, early stopping, best-checkpoint).

Usage:
  python -m src.baselines.train_baselines --track tabular
  python -m src.baselines.train_baselines --track image --models resnet50 mobilenet_v2
  python -m src.baselines.train_baselines --track all
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.baselines.datasets import get_loaders
from src.baselines.models import build_model
from src.common import (base_dir, exp_dir, get_device, load_config, load_json, manifest_path,
                        save_json, set_seed)


def run_epoch(model, loader, device, crit, opt=None, scaler=None, amp=False):
    train = opt is not None
    model.train(train)
    tot, n, ys, ps = 0.0, 0, [], []
    with torch.set_grad_enabled(train):
        for *inp, y in tqdm(loader, leave=False, disable=not train):
            inp, y = [t.to(device) for t in inp], y.to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(*inp)
                loss = crit(out, y)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
            ps.append(out.argmax(1).cpu()); ys.append(y.cpu())
    ys, ps = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return tot / n, float((ys == ps).mean()), float(f1_score(ys, ps, average="macro", zero_division=0))


def update_manifest(cfg, entry):
    p = manifest_path(cfg)
    items = load_json(p) if p.exists() else []
    items = [e for e in items if e["file"] != entry["file"]] + [entry]
    save_json(sorted(items, key=lambda e: (e["track"], e["model"])), p)


def train_one(track, name, cfg, epochs=None):
    c, device = cfg[track], get_device(cfg)
    set_seed(cfg["seed"])
    loaders, names = get_loaders(track, name, cfg)
    model = build_model(track, name, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    weight = None
    if cfg.get("use_class_weights"):
        cnt = np.bincount(loaders["train"].dataset.labels, minlength=len(names)).clip(1)
        weight = torch.tensor(cnt.sum() / (len(names) * cnt), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=weight)

    lr = c.get("lr_overrides", {}).get(name, c["lr"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, c["patience"] // 3))
    amp = bool(c.get("amp")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    out_file = base_dir(cfg) / f"{track}_{name}_best.pt"
    best, best_ep, bad, hist = float("inf"), 0, 0, []
    t0 = time.time()
    for ep in range(1, (epochs or c["epochs"]) + 1):
        tr = run_epoch(model, loaders["train"], device, crit, opt, scaler, amp)
        va = run_epoch(model, loaders["val"], device, crit, amp=False)
        sched.step(va[0])
        hist.append(dict(epoch=ep, train_loss=tr[0], train_acc=tr[1], val_loss=va[0], val_acc=va[1], val_macro_f1=va[2]))
        print(f"[{track}/{name}] ep{ep:03d} tr_loss={tr[0]:.4f} val_loss={va[0]:.4f} "
              f"val_acc={va[1]:.4f} val_f1={va[2]:.4f}")
        if va[0] < best - 1e-5:
            best, best_ep, bad = va[0], ep, 0
            torch.save(model.state_dict(), out_file)          # best-checkpoint callback
        else:
            bad += 1
            if bad >= c["patience"]:
                print(f"[{track}/{name}] early stop at epoch {ep}")
                break

    hdf = pd.DataFrame(hist)
    hdf.to_csv(exp_dir(cfg) / f"{track}_{name}_history.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(hdf.epoch, hdf.train_loss, label="train"); ax[0].plot(hdf.epoch, hdf.val_loss, label="val")
    ax[0].axvline(best_ep, ls="--", c="gray"); ax[0].set_title(f"{name} loss"); ax[0].legend()
    ax[1].plot(hdf.epoch, hdf.val_acc, label="val acc"); ax[1].plot(hdf.epoch, hdf.val_macro_f1, label="val macro-F1")
    ax[1].set_title(f"{name} validation"); ax[1].legend()
    fig.tight_layout(); fig.savefig(exp_dir(cfg) / f"{track}_{name}_curves.png", dpi=150); plt.close(fig)

    update_manifest(cfg, {
        "track": track, "model": name, "file": out_file.name, "framework": f"pytorch {torch.__version__}",
        "params": n_params, "params_M": round(n_params / 1e6, 3),
        "size_mb": round(out_file.stat().st_size / 1e6, 3),
        "best_val_epoch": best_ep, "best_val_loss": round(best, 5),
        "epochs_run": len(hist), "lr": lr, "train_seconds": round(time.time() - t0, 1),
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="all", choices=["all", "image", "tabular"])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    for t in (["image", "tabular"] if a.track == "all" else [a.track]):
        for m in (a.models or cfg[t]["models"]):
            train_one(t, m, cfg, a.epochs)
