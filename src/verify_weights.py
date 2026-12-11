"""5-minute viva check: reload each saved checkpoint cleanly (strict) and run a dummy forward pass.
Usage: python -m src.verify_weights"""
import argparse

import torch

from src.baselines.models import build_model
from src.common import base_dir, load_config, load_json, manifest_path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    ok = True
    for e in load_json(manifest_path(cfg)):
        f = base_dir(cfg) / e["file"]
        try:
            m = build_model(e["track"], e["model"], cfg, pretrained=False)
            m.load_state_dict(torch.load(f, map_location="cpu"), strict=True)
            m.eval()
            t = e["track"]
            if t == "image":
                x = (torch.randn(1, 3, cfg["image"]["image_size"], cfg["image"]["image_size"]),)
            elif t == "tabular":
                x = (torch.randn(1, len(cfg["tabular"]["features"])),)
            with torch.no_grad():
                out = m(*x)
            n = sum(p.numel() for p in m.parameters())
            assert n == e["params"], "param count differs from manifest"
            print(f"OK   {e['file']:<40} params={n/1e6:.2f}M out={tuple(out.shape)} size={f.stat().st_size/1e6:.1f}MB")
        except Exception as ex:
            ok = False
            print(f"FAIL {e['file']}: {ex}")
    print("ALL CHECKPOINTS RELOAD CLEANLY" if ok else "SOME CHECKPOINTS FAILED")
