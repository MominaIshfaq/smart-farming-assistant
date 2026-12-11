"""Create tiny synthetic datasets + configs/config_demo.yaml to smoke-test the WHOLE pipeline in minutes.
Not for submission results.   python scripts/make_demo_data.py"""
import numpy as np, pandas as pd, yaml
from PIL import Image
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)
D = ROOT / "data_demo"

for k in range(4):                                   # images
    d = D / "plantvillage" / f"class_{k}"; d.mkdir(parents=True, exist_ok=True)
    for i in range(40):
        a = np.clip(rng.normal(40 + 55 * k, 25, (64, 64, 3)), 0, 255).astype("uint8")
        Image.fromarray(a).save(d / f"{i}.jpg")

centers = rng.normal(0, 3, (5, 7))                   # tabular
rows = [np.append(c + rng.normal(0, 1, 7), f"crop_{k}") for k, c in enumerate(centers) for _ in range(60)]
(D / "crop").mkdir(exist_ok=True)
pd.DataFrame(rows, columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]).to_csv(D / "crop" / "crop.csv", index=False)

cfg = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
cfg.update(pretrained=False, device="cpu")
cfg["paths"] = {"preprocessors": "saved_models_demo/preprocessors", "baselines": "saved_models_demo/baselines",
                "manifest": "saved_models_demo/weights_manifest.json", "experiments": "experiments_demo"}
cfg["image"].update(data_dir="data_demo/plantvillage", image_size=96, batch_size=16, epochs=2, patience=2, num_workers=0, amp=False)
cfg["tabular"].update(csv="data_demo/crop/crop.csv", epochs=5, patience=3)
yaml.safe_dump(cfg, open(ROOT / "configs" / "config_demo.yaml", "w"), sort_keys=False)
print("demo data + configs/config_demo.yaml ready")
