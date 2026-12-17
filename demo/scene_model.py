"""Load the exported ensemble and classify images. Shared by app.py, predict_cli.py and benchmark.py."""
import os, json
import sys
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from net import build_net
MODEL_DIR = os.path.join(HERE, "models")


class SceneEnsemble:
    def __init__(self, device="cpu", model_dir=MODEL_DIR):
        self.meta = json.load(open(os.path.join(model_dir, "meta.json")))
        self.classes = self.meta["classes"]
        self.size = self.meta.get("img", 128)
        self.device = device
        self.models = []
        for m in self.meta["models"]:
            net = build_net(m["arch"], m["init"])
            net.load_state_dict(torch.load(os.path.join(model_dir, m["file"]), map_location="cpu", weights_only=True))
            self.models.append(net.eval().to(device))
        self.mean = torch.tensor(self.meta["mean"]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor(self.meta["std"]).view(1, 3, 1, 1).to(device)

    def preprocess(self, img):
        """PIL image -> 1x3x128x128 tensor in 0..1 (shorter side resized to 128, then centre crop)."""
        img = img.convert("RGB")
        w, h = img.size
        s = self.size / min(w, h)
        img = img.resize((max(self.size, round(w * s)), max(self.size, round(h * s))), Image.BILINEAR)
        w, h = img.size
        l, t = (w - self.size) // 2, (h - self.size) // 2
        img = img.crop((l, t, l + self.size, t + self.size))
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return x.unsqueeze(0)

    @torch.no_grad()
    def probabilities(self, x, models=None):
        """Average softmax over the networks and over each image and its mirror image."""
        x = ((x.to(self.device) - self.mean) / self.std)
        x = torch.cat([x, torch.flip(x, dims=[3])])          # image + mirror
        p = 0
        ms = models if models is not None else self.models
        for m in ms:
            p = p + m(x).float().softmax(1).mean(0)
        return (p / len(ms)).cpu()

    def top5(self, img):
        p = self.probabilities(self.preprocess(img))
        v, i = p.topk(5)
        return [(self.classes[k].replace("_", " "), float(s)) for s, k in zip(v, i)]
