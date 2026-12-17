"""Evaluate the final model(s) on the reporting half of validation, with and without averaging over
the mirror image, ensemble them, and write the Gradescope file for the test set."""
import os, sys, glob, json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

names = sys.argv[1:] or sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(C.DIRS["runs"], "final__*.json")))
if not names:
    sys.exit("No final runs found (final__s*.json). Train them first.")
d = C.load_data(test=True)
y = d["yva"][d["report"]]
classes = d["meta"]["classes"]
lines = ["| Model | Top-5 acc % | Top-1 acc % | Top-5 acc % with mirror averaging |", "|---|---|---|---|"]
P_val, P_test = [], []
for n in names:
    r = json.load(open(os.path.join(C.DIRS["runs"], n + ".json")))
    m = C.build_net(r["cfg"]["arch"], r["cfg"]["init"]).to(C.device).to(memory_format=torch.channels_last)
    m.load_state_dict(torch.load(os.path.join(C.DIRS["ckpt"], n + "_best.pt"), map_location=C.device))
    p = C.logits_for(m, d["Xva"], d["report"], d).softmax(1)
    pf = (p + C.logits_for(m, d["Xva"], d["report"], d, flip=True).softmax(1)) / 2
    e1, e5, _ = C.scores(p.log(), y)
    _, e5f, _ = C.scores(pf.log(), y)
    lines.append(f"| {n} | {100 - e5:.1f} | {100 - e1:.1f} | {100 - e5f:.1f} |")
    P_val.append(pf)
    allidx = torch.arange(len(d["Xte"]), device=C.device)
    P_test.append((C.logits_for(m, d["Xte"], allidx, d).softmax(1)
                   + C.logits_for(m, d["Xte"], allidx, d, flip=True).softmax(1)) / 2)
ens = torch.stack(P_val).mean(0)
e1, e5, _ = C.scores(ens.log(), y)
lines.append(f"| Ensemble of {len(names)}, with mirror averaging | {100 - e5:.1f} | {100 - e1:.1f} | (included) |")
print("\n".join(lines))

top5 = ens.topk(5, 1).indices.cpu().numpy(); yy = y.cpu().numpy()
hit5, hit1 = (top5 == yy[:, None]).any(1), top5[:, 0] == yy
acc = np.array([100 * hit5[yy == c].mean() for c in range(len(classes))])
pairs = {}
for t, p in zip(yy[~hit1], top5[~hit1, 0]):
    pairs[(t, p)] = pairs.get((t, p), 0) + 1
extra = ["", f"Per-class top-5 accuracy: lowest {acc.min():.0f}% ({classes[acc.argmin()]}), median {np.median(acc):.0f}%, "
         f"highest {acc.max():.0f}% ({classes[acc.argmax()]})", "", "Most common top-1 mistakes:"]
extra += [f"- {classes[t]} -> {classes[p]}: {n}" for (t, p), n in sorted(pairs.items(), key=lambda kv: -kv[1])[:10]]
print("\n".join(extra))
open(os.path.join(C.DIRS["tables"], "final_model.md"), "w").write("\n".join(lines + extra) + "\n")

pt = torch.stack(P_test).mean(0).topk(5, 1).indices.cpu().numpy()
files = d["meta"]["test_files"]
out = os.path.join(C.OUT, "test_set_predictions.json")
json.dump({f: [classes[c] for c in row] for f, row in zip(files, pt)}, open(out, "w"), sort_keys=True, indent=4)
print(f"\nWrote {len(files)} test predictions to {out}")
