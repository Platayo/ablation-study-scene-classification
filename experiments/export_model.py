"""Prepare the six final networks for the web demo.

Run on Beocat from ~/stat766/final (the folder with common.py):
    python export_model.py
It writes ~/stat766/scene_demo/:
  net.py              the network definition, copied from common.py (classes, functions and constants only)
  models/*.pt         the weights of each final network (plain tensors, work with any PyTorch version)
  models/meta.json    class names, normalization, and which architecture each file uses
and checks that the copied definition gives exactly the same outputs as the training code.
"""
import os, sys, json, glob, ast
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

DEMO = os.path.expanduser("~/stat766/scene_demo")
OUT = os.path.join(DEMO, "models")
os.makedirs(OUT, exist_ok=True)

# 1. net.py: keep imports, class/function definitions and simple constants; drop anything that runs code
src = open(os.path.join(HERE, "common.py")).read()
body = ast.parse(src).body
defs = {n.name: n for n in body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
consts = {}
for n in body:
    if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
        try:
            ast.literal_eval(n.value); consts[n.targets[0].id] = n
        except Exception:
            pass
# keep only build_net and the classes, functions and constants it uses (not the training code)
need, todo = set(), ["build_net"]
while todo:
    name = todo.pop()
    if name in need:
        continue
    need.add(name)
    node = defs.get(name) or consts.get(name)
    if node is not None:
        todo += [x.id for x in ast.walk(node) if isinstance(x, ast.Name)]
keep = [n for n in body if isinstance(n, (ast.Import, ast.ImportFrom))]
keep += [n for n in body if (isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in need)
         or (n in consts.values() and n.targets[0].id in need)]
net_src = '"""Network definition copied from the training code (common.py)."""\n' + "\n\n".join(ast.unparse(n) for n in keep) + "\n"
ast.parse(net_src, feature_version=(3, 10))     # must also run on older Python
open(os.path.join(DEMO, "net.py"), "w").write(net_src)
sys.path.insert(0, DEMO)
import importlib, net
importlib.reload(net)

# 2. weights, checked against the training code
names = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(C.DIRS["runs"], "final__*.json")))
if not names:
    sys.exit("No final runs found in " + C.DIRS["runs"])
models = []
x = torch.randn(4, 3, C.IMG, C.IMG)
for n in names:
    cfg = json.load(open(os.path.join(C.DIRS["runs"], n + ".json")))["cfg"]
    sd = torch.load(os.path.join(C.DIRS["ckpt"], n + "_best.pt"), map_location="cpu")
    ref = C.build_net(cfg["arch"], cfg["init"]); ref.load_state_dict(sd); ref.eval()
    dem = net.build_net(cfg["arch"], cfg["init"]); dem.load_state_dict(sd); dem.eval()
    with torch.no_grad():
        diff = (ref(x) - dem(x)).abs().max().item()
    assert diff < 1e-5, f"{n}: copied network differs from training code (max diff {diff})"
    torch.save({k: v.cpu() for k, v in sd.items()}, os.path.join(OUT, n + ".pt"))
    models.append(dict(file=n + ".pt", arch=cfg["arch"], init=cfg["init"]))
    print(f"{n}: {cfg['arch']}, {sum(p.numel() for p in dem.parameters()):,} parameters, check OK")

meta = json.load(open(os.path.join(C.CACHE, "meta.json")))
json.dump(dict(classes=meta["classes"], mean=meta["mean"], std=meta["std"], img=C.IMG, models=models),
          open(os.path.join(OUT, "meta.json"), "w"), indent=1)
print("wrote", DEMO)
