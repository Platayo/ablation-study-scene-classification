"""Model size and prediction time per image, on CPU and (if available) GPU.
    python benchmark.py"""
import os, time, statistics
import torch
from PIL import Image
from scene_model import SceneEnsemble, MODEL_DIR

def timed(fn, n=20, warm=3, sync=False):
    for _ in range(warm): fn()
    ts = []
    for _ in range(n):
        if sync: torch.cuda.synchronize()
        t0 = time.perf_counter(); fn()
        if sync: torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)

img = Image.new("RGB", (400, 300), (120, 160, 200))
sizes = {f: os.path.getsize(os.path.join(MODEL_DIR, f)) / 1e6 for f in os.listdir(MODEL_DIR) if f.endswith(".pt")}
ens0 = SceneEnsemble("cpu")
print("Parameters:", ", ".join(f"{m['arch']} {sum(p.numel() for p in n.parameters()):,}" for m, n in zip(ens0.meta["models"], ens0.models)))
print("Model files:")
for f, s in sorted(sizes.items()): print(f"  {f:28s} {s:6.1f} MB")
print(f"  total                        {sum(sizes.values()):6.1f} MB")

devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
print("\nMedian time per image (ms), including preprocessing and mirror averaging:")
for dev in devices:
    ens = SceneEnsemble(dev)
    x = ens.preprocess(img)
    one = timed(lambda: ens.probabilities(x, ens.models[:1]), sync=(dev == "cuda"))
    allm = timed(lambda: ens.probabilities(x), sync=(dev == "cuda"))
    name = torch.cuda.get_device_name(0) if dev == "cuda" else f"CPU ({torch.get_num_threads()} threads)"
    print(f"  {name}: one network {one:.1f} ms, ensemble of {len(ens.models)} {allm:.1f} ms")
