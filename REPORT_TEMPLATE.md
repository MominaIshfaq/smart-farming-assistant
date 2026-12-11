# Lab 3 Technical Report — AI Smart Farming Assistant (3–4 pages)
Group: ____  Members/roles: ____  Repo: ____  Tag: v1.0-lab3

## 1. Problem specification
Two-module assistant: (A) leaf-image disease diagnosis (CNN), (B) soil/climate crop recommendation (ANN).
Input/output/loss: see README table. Loss = cross-entropy for all tracks.

## 2. 2024–2026 literature table
| # | Paper (journal, year) | Task / Dataset | Architectures | Metrics reported | Used for baseline |
|---|---|---|---|---|---|
| 1 | Anoop et al., *Discover Applied Sciences* (Springer), 2026, doi:10.1007/s42452-026-09575-0 | Plant disease, PlantVillage | DenseNet121, MobileNetV2, VGG16, DeiT | CV accuracy (mean 99.41%) | DenseNet-121, MobileNetV2 |
| 2 | *Scientific Reports* (Nature), 2025, article s41598-025-32607-5 | Potato (PlantVillage) + mango leaf | Custom CNN, AlexNet, ResNet, EfficientNet | Train/val/test accuracy | ResNet-50, EfficientNet-B0 |
| 3 | *AgriEngineering* (MDPI), 2025, vol. 7, art. 159 | PlantVillage, PlantDoc, FieldPlant | InceptionResNetV2, MobileNetV2, EfficientNetB3 (ensemble) | Accuracy; drops to ~60% (PlantDoc), ~83% (FieldPlant) | MobileNetV2, EfficientNet-B0; motivates lab-to-field gap |
| 4 | *Scientific Reports* (Nature), 2026, article s41598-026-52369-y | PlantVillage + Kaggle + Mendeley | MobileNetV3, EfficientNetB4, ResNet50 | Accuracy comparison; multilingual web deployment | ResNet-50 / EfficientNet |
| 5 | *Information* (MDPI), 2025, 16(8), 632, doi:10.3390/info16080632 | Crop recommendation (tabular) | ML vs DL (incl. neural nets) + LLMs | Accuracy-type metrics | MLP, Residual MLP, 1D-CNN |

> Open each paper, fill in authors/volume/pages, and write 1–2 lines of *your own* summary of dataset, architecture and metrics. Remove any you cannot access.

## 3. Dataset split verification
Paste `experiments/<track>_split_summary.csv` (per-class train/val/test counts) and state: seed 42, stratified 70/15/15, scaler/vocab fit on train only, indices saved in `saved_models/preprocessors/`.
Limitation to state: PlantVillage contains several photos of the same leaf and lab backgrounds, so random splits can inflate accuracy (see paper 3 for the field-image drop).

## 4. Baseline comparison (from `experiments/lab3_baselines_table.csv`)
One table per track: Accuracy | Macro-F1 | Weighted-F1 | Macro-Precision | Macro-Recall | ROC-AUC | PR-AUC | Worst-class recall | Params (M) | Latency (ms/sample) | Best val epoch.
Plots: learning curves (`*_curves.png`) and confusion matrices (`*_confusion.png`).

## 5. Gap Analysis (write from YOUR numbers)
Check each hypothesis against your table and keep only what the data supports:
- **Image:** heavy models (ResNet-50/DenseNet) vs MobileNetV2 latency/size trade-off for phone deployment; confusions between visually similar diseases of the same crop; lab-image bias (no field images).
- **Tabular:** near-saturated accuracy on a 2,200-row balanced dataset → check overfitting gap (train vs val), confusable crop pairs (e.g., from confusion matrix), no uncertainty estimate or top-k ranking.
- **System level:** the two models are independent — no fusion of image + soil context. State what your Lab 4 custom (e.g., multimodal fusion / lightweight attention) model will fix.
