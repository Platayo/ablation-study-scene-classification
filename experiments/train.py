"""Train one configuration. Settings not given keep the reference values (common.REFERENCE).
Example:  python train.py --name aug__cutmix__s42 --aug cutmix --seed 42"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
for k, v in C.REFERENCE.items():
    ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
ap.add_argument("--save-best", action="store_true", help="keep the best weights (needed for the final model)")
a = ap.parse_args()
cfg = {k: getattr(a, k) for k in C.REFERENCE}

out = os.path.join(C.DIRS["runs"], a.name + ".json")
if os.path.exists(out):
    print(f"[{a.name}] already finished, skipping"); sys.exit(0)
print(f"[{a.name}] {cfg} on {C.GPU_NAME}", flush=True)
t0 = time.time()
d = C.load_data()
ckpt = os.path.join(C.DIRS["ckpt"], a.name + "_last.pt")
best = os.path.join(C.DIRS["ckpt"], a.name + "_best.pt") if a.save_best else None
hist = C.train_run(cfg, d, ckpt=ckpt, best_path=best, log=lambda s: print(s, flush=True))
model = C.build_net(cfg["arch"], cfg["init"])
json.dump(dict(name=a.name, cfg=cfg, gpu=C.GPU_NAME, params=C.n_params(model), hist=hist,
               wall_sec=time.time() - t0), open(out, "w"), indent=1)
os.remove(ckpt)                       # the run is complete, so the resume file is no longer needed
print(f"[{a.name}] done: final val top-5 error {hist['val_top5_err'][-1]:.1f}%" if hist["val_top5_err"] else
      f"[{a.name}] done (diverged)")
