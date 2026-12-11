"""Module 3 - shared multi-metric evaluation (reused unchanged in Lab 4).

Classification metrics: Accuracy, Balanced Acc, Top-3 Acc, Macro/Weighted Precision/Recall/F1,
ROC-AUC (OvR macro), PR-AUC (macro AP), Confusion Matrix, worst-class recall,
plus Parameter Count (M) and Inference Latency (ms/sample).
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.preprocessing import label_binarize


@torch.no_grad()
def predict(model, loader, device):
    model.eval().to(device)
    ys, ps = [], []
    for *inp, y in loader:
        out = model(*[t.to(device) for t in inp])
        ps.append(out.float().softmax(-1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def count_params_m(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


@torch.no_grad()
def measure_latency_ms(model, loader, device, warmup=10, runs=50):
    """Mean ms/sample at batch size 1 (forward pass only, data loading excluded)."""
    model.eval().to(device)
    *inp, _ = next(iter(loader))
    inp = [t[:1].to(device) for t in inp]
    for _ in range(warmup):
        model(*inp)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(*inp)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000


def compute_metrics(y_true, y_prob, names):
    nc = y_prob.shape[1]
    y_pred = y_prob.argmax(1)
    labels = list(range(nc))
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class_recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
    present = np.unique(y_true)
    worst = int(present[np.argmin(per_class_recall[present])])
    res = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": p_m, "recall_macro": r_m, "f1_macro": f_m,
        "precision_weighted": p_w, "recall_weighted": r_w, "f1_weighted": f_w,
        "worst_class": names[worst], "worst_class_recall": float(per_class_recall[worst]),
    }
    if nc > 3:
        top3 = np.argsort(-y_prob, 1)[:, :3]
        res["top3_accuracy"] = float(np.mean([t in row for t, row in zip(y_true, top3)]))
    try:  # only classes present in y_true; renormalise probabilities over them
        pp = y_prob[:, present] / y_prob[:, present].sum(1, keepdims=True).clip(1e-12)
        res["roc_auc_ovr_macro"] = roc_auc_score(y_true, pp, multi_class="ovr", average="macro", labels=present)
        res["pr_auc_macro"] = average_precision_score(label_binarize(y_true, classes=present), pp, average="macro")
    except ValueError:
        res["roc_auc_ovr_macro"] = res["pr_auc_macro"] = float("nan")
    return res, cm, classification_report(y_true, y_pred, labels=labels, target_names=names,
                                          output_dict=True, zero_division=0)


def evaluate_model(model, loader, device, names):
    y, p = predict(model, loader, device)
    res, cm, report = compute_metrics(y, p, names)
    res["params_M"] = count_params_m(model)
    res["latency_ms_per_sample"] = measure_latency_ms(model, loader, device)
    return res, cm, report


def plot_confusion_matrix(cm, names, path, title=""):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    n = len(names)
    s = max(6, min(0.28 * n + 3, 16))
    fig, ax = plt.subplots(figsize=(s, s))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if n <= 40:
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(names, rotation=90, fontsize=6); ax.set_yticklabels(names, fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
