"""Decode every image once into .npy files, and fix the validation split. Run once, before training."""
import os, sys, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, CACHE, IMG


def list_imagefolder(root):
    # same order as torchvision's ImageFolder: classes sorted, files sorted within each class
    classes = sorted(c for c in os.listdir(root) if os.path.isdir(os.path.join(root, c)))
    samples = [(os.path.join(root, c, f), i) for i, c in enumerate(classes)
               for f in sorted(os.listdir(os.path.join(root, c))) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return classes, samples


def decode(paths, out_path):
    if os.path.exists(out_path):
        return
    t0 = time.time()
    tmp = out_path[:-4] + ".partial.npy"
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(paths), IMG, IMG, 3))

    def one(i):
        im = Image.open(paths[i]).convert("RGB")
        if im.size != (IMG, IMG):
            im = im.resize((IMG, IMG), Image.BILINEAR)
        mm[i] = np.asarray(im, dtype=np.uint8)
    with ThreadPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))) as ex:
        list(ex.map(one, range(len(paths))))
    mm.flush(); del mm
    os.replace(tmp, out_path)
    print(f"decoded {len(paths)} images into {out_path} in {time.time() - t0:.0f}s", flush=True)


classes, tr = list_imagefolder(os.path.join(DATA, "train"))
vclasses, va = list_imagefolder(os.path.join(DATA, "val"))
assert classes == vclasses, "train and val class folders differ"
test_dir = os.path.join(DATA, "test")
test_files = sorted(f for f in os.listdir(test_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))

decode([p for p, _ in tr], os.path.join(CACHE, "train.npy"))
decode([p for p, _ in va], os.path.join(CACHE, "val.npy"))
decode([os.path.join(test_dir, f) for f in test_files], os.path.join(CACHE, "test.npy"))
ytr = np.array([c for _, c in tr], dtype=np.int64)
yva = np.array([c for _, c in va], dtype=np.int64)
np.save(os.path.join(CACHE, "train_y.npy"), ytr)
np.save(os.path.join(CACHE, "val_y.npy"), yva)

# validation halves: alternate images within each class (same rule as the preliminary notebook)
is_tune = np.zeros(len(yva), dtype=bool)
for c in range(len(classes)):
    is_tune[np.where(yva == c)[0][::2]] = True
rng = np.random.default_rng(43)       # 50 training images per class to measure clean training error
probe = np.concatenate([rng.permutation(np.where(ytr == c)[0])[:50] for c in range(len(classes))])
np.savez(os.path.join(CACHE, "splits.npz"), tune=np.where(is_tune)[0], report=np.where(~is_tune)[0], probe=probe)

Xtr = np.load(os.path.join(CACHE, "train.npy"), mmap_mode="r")
sample = np.array(Xtr[np.sort(np.random.default_rng(0).choice(len(Xtr), size=min(2000, len(Xtr)), replace=False))])
mean = (sample.reshape(-1, 3).mean(0) / 255).tolist()
std = (sample.reshape(-1, 3).std(0) / 255).tolist()
json.dump(dict(classes=classes, mean=mean, std=std, n_train=len(ytr), n_val=len(yva),
               test_files=test_files), open(os.path.join(CACHE, "meta.json"), "w"), indent=1)
print(f"train {len(ytr)} | val {len(yva)} (tune {is_tune.sum()}, report {(~is_tune).sum()}) | "
      f"test {len(test_files)} | probe {len(probe)} | mean {np.round(mean, 3)} std {np.round(std, 3)}")
