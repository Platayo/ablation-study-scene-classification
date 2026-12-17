"""Top-5 predictions for every image in a folder, written as JSON (the Gradescope format).
    python predict_cli.py path/to/images predictions.json"""
import os, sys, json
import torch
from PIL import Image
from scene_model import SceneEnsemble

folder, out = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "predictions.json")
ens = SceneEnsemble("cuda" if torch.cuda.is_available() else "cpu")
files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
res = {}
for f in files:
    p = ens.probabilities(ens.preprocess(Image.open(os.path.join(folder, f))))
    res[f] = [ens.classes[k] for k in p.topk(5).indices.tolist()]
json.dump(res, open(out, "w"), sort_keys=True, indent=4)
print(f"wrote top-5 predictions for {len(files)} images to {out}")
