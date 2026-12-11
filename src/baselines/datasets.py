"""Dataset + DataLoader factory shared by training, evaluation and Lab 4."""
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.common import abs_path, class_names, load_json, pre_dir


class ImageDS(Dataset):
    def __init__(self, root, paths, labels, tf):
        self.root, self.paths, self.labels, self.tf = abs_path(root), paths, np.asarray(labels), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.root / self.paths[i]).convert("RGB")
        return self.tf(img), int(self.labels[i])


class TabDS(Dataset):
    def __init__(self, X, y):
        self.X, self.labels = torch.tensor(X, dtype=torch.float32), np.asarray(y)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def get_loaders(track, model_name, cfg):
    """Returns ({'train','val','test'} loaders, class_names)."""
    c = cfg[track]
    sp = load_json(pre_dir(cfg) / f"{track}_split.json")
    y = np.asarray(sp["labels"])
    kw = dict(batch_size=c["batch_size"], num_workers=c["num_workers"],
              pin_memory=torch.cuda.is_available())
    gen = torch.Generator().manual_seed(cfg["seed"])

    if track == "image":
        norm = load_json(pre_dir(cfg) / "image_norm.json")
        sz = c["image_size"]
        nrm = T.Normalize(norm["mean"], norm["std"])
        tf_train = T.Compose([T.RandomResizedCrop(sz, scale=(0.8, 1.0)), T.RandomHorizontalFlip(),
                              T.ColorJitter(0.1, 0.1), T.ToTensor(), nrm])
        tf_eval = T.Compose([T.Resize((sz, sz)), T.ToTensor(), nrm])
        mk = lambda s: ImageDS(sp["root"], [sp["paths"][i] for i in sp[s]], y[sp[s]],
                               tf_train if s == "train" else tf_eval)
    elif track == "tabular":
        df = pd.read_csv(sp["clean_csv"])
        scaler = joblib.load(pre_dir(cfg) / "scaler.pkl")
        X = scaler.transform(df[c["features"]].values.astype("float32"))
        mk = lambda s: TabDS(X[sp[s]], y[sp[s]])
    else:
        raise ValueError(track)

    loaders = {}
    for s in ("train", "val", "test"):
        loaders[s] = DataLoader(mk(s), shuffle=(s == "train"), generator=gen if s == "train" else None,
                                **kw)
    return loaders, class_names(cfg, track)
