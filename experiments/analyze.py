"""Tables and figures for the final report, from everything in final_runs/runs and final_runs/search."""
import os, sys, glob, json, csv, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice")
from common import DIRS

INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e4dc"
REF_COLOR = "#4b4a45"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})

# ---------------------------------------------------------------- load runs
runs = {}
for f in glob.glob(os.path.join(DIRS["runs"], "*.json")):
    r = json.load(open(f))
    parts = r["name"].split("__")
    if len(parts) != 3:                 # the final model (final__s42) is summarised by predict.py
        continue
    group, setting, seed = parts
    runs.setdefault((group, setting), {})[int(seed[1:])] = r
if ("ref", "resnet18") not in runs:
    sys.exit("No reference runs yet (ref__resnet18__s*). Nothing to analyze.")
REF = runs[("ref", "resnet18")]


def last(r, key):
    h = r["hist"]
    return float("nan") if h.get("diverged") or not h[key] else h[key][-1]


def best_epoch_val(r):
    """val top-5 error at the epoch with the lowest TUNING-half error"""
    h = r["hist"]
    if not h["tune_top5_err"]:
        return float("nan")
    return h["val_top5_err"][int(np.argmin(h["tune_top5_err"]))]


def gpu_short(r):
    return r.get("gpu", "?").replace("NVIDIA ", "").replace("GeForce ", "")


def sec_epoch(r):
    return float(np.mean(r["hist"]["sec"]))


def ref_sec_on(gpu):
    v = [sec_epoch(r) for r in REF.values() if gpu_short(r) == gpu]
    return np.mean(v) if v else None


def gpu_min(r):
    return float(np.sum(r["hist"]["sec"])) / 60


def ms(a):
    a = np.asarray([x for x in a if np.isfinite(x)], dtype=float)
    if len(a) == 0:
        return "diverged"
    return f"{a.mean():.1f}" if len(a) == 1 else f"{a.mean():.1f} ± {a.std(ddof=1):.1f}"


def row(label, rs, ref=None):
    seeds = sorted(rs)
    tr = [last(rs[s], "train_top5_err") for s in seeds]
    va = [last(rs[s], "val_top5_err") for s in seeds]
    v1 = [100 - last(rs[s], "val_top1_err") for s in seeds]
    tu = [last(rs[s], "tune_top5_err") for s in seeds]
    delta = "" if ref is None else ms([last(rs[s], "val_top5_err") - last(ref[s], "val_top5_err")
                                       for s in seeds if s in ref])
    cost = np.mean([gpu_min(rs[s]) for s in seeds])
    # Runs landed on different GPU models, so compare speed only with reference runs on the same model.
    ratios = [sec_epoch(rs[s]) / ref_sec_on(gpu_short(rs[s])) for s in seeds if ref_sec_on(gpu_short(rs[s]))]
    rel = f"{np.mean(ratios):.2f}x" if ratios else "n/a (no reference on same GPU)"
    gpus = ", ".join(sorted({gpu_short(rs[s]) for s in seeds}))
    return dict(Setting=label, Seeds=len(seeds), **{
        "Train top-5 err %": ms(tr), "Val top-5 err %": ms(va), "Val top-5 acc %": ms([100 - x for x in va]),
        "Gap": ms([b - a for a, b in zip(tr, va)]), "Val top-1 acc %": ms(v1),
        "Change vs reference": delta, "Best-epoch val top-5 err %": ms([best_epoch_val(rs[s]) for s in seeds]),
        "Tune-half top-5 err %": ms(tu), "s / epoch": f"{np.mean([np.mean(rs[s]['hist']['sec']) for s in seeds]):.1f}",
        "GPU-min / run": f"{cost:.1f}", "Cost vs reference (same GPU)": rel, "GPU": gpus}), np.nanmean(tu)


GROUPS = [("residual", "Residual connections and depth", "ResNet-18 (reference)"),
          ("aug", "Data augmentation", "flip + crop + colour (reference)"),
          ("sched", "Learning-rate schedule", "cosine (reference)"),
          ("lr", "Learning rate (SGD, cosine)", "0.05 (reference)"),
          ("opt", "Optimizer", "SGD, lr 0.05 (reference)")]
NICE = {"plain18": "Plain-18", "resnet34": "ResNet-34", "plain34": "Plain-34", "none": "no augmentation",
        "cutmix": "+ CutMix", "mix": "+ CutMix or mixup", "constant": "constant", "step": "step (÷10 at 50%, 75%)",
        "onecycle": "one-cycle"}


def nice(g, s):
    if g == "lr":
        return s
    if g == "opt":
        o, lr = s.split("_lr")
        return f"{'AdamW' if o == 'adamw' else 'Adam'}, lr {lr}"
    return NICE.get(s, s)


def sort_key(g, s):
    return float(s) if g == "lr" else s


rows, best_by_tune = [], {}
for g, title, ref_label in GROUPS:
    settings = sorted([s for (gg, s) in runs if gg == g], key=lambda s: sort_key(g, s))
    if not settings:
        continue
    r0, tune0 = row(ref_label, REF)
    rows.append(dict(Group=title, **r0))
    cands = [(tune0, ref_label)]
    for s in settings:
        r, tune = row(nice(g, s), runs[(g, s)], REF)
        rows.append(dict(Group=title, **r))
        cands.append((tune, nice(g, s)))
    best_by_tune[title] = min(cands, key=lambda c: c[0] if np.isfinite(c[0]) else 1e9)

cols = list(rows[0].keys())
with open(os.path.join(DIRS["tables"], "ablation.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
show = ["Group", "Setting", "Seeds", "Train top-5 err %", "Val top-5 err %", "Val top-5 acc %", "Gap",
        "Val top-1 acc %", "Change vs reference", "s / epoch", "Cost vs reference (same GPU)", "GPU"]
md = ["| " + " | ".join(show) + " |", "|" + "---|" * len(show)]
md += ["| " + " | ".join(str(r[c]) for c in show) + " |" for r in rows]
open(os.path.join(DIRS["tables"], "ablation.md"), "w").write(
    "Final-epoch results, mean ± SD over seeds. Validation numbers use the reporting half (5,000 images). "
    "'Change vs reference' is the paired difference in validation top-5 error (negative = better). "
    "Runs used different GPU models, so cost is compared only with reference runs on the same model.\n\n"
    + "\n".join(md) + "\n")
print("\n".join(md))
print("\nBest setting in each group, chosen on the TUNING half (use these for the final model):")
for t, (v, lab) in best_by_tune.items():
    print(f"  {t:32s} {lab}  (tune-half top-5 err {v:.1f}%)")


# ---------------------------------------------------------------- curves: modified vs reference
def band(rs, key):
    a = np.array([r["hist"][key] for r in rs.values() if not r["hist"].get("diverged")])
    ep = np.arange(1, a.shape[1] + 1)
    return ep, a.mean(0), a.min(0), a.max(0)


def curves(g, title, settings, loss=False):
    keys = ("train_loss_clean", "val_loss") if loss else ("train_top5_err", "val_top5_err")
    subs = (("Training loss (clean images)", "Validation loss") if loss else
            ("Training top-5 error (clean images)", "Validation top-5 error"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    seen = []                                   # loss values after epoch 2, to keep early spikes from squashing the plot
    for ax, key, sub in zip(axes, keys, subs):
        series = [("reference", REF, REF_COLOR, "--")] + \
                 [(nice(g, s), runs[(g, s)], PALETTE[i], "-") for i, s in enumerate(settings)]
        for lab, rs, col, ls in series:
            if all(r["hist"].get("diverged") for r in rs.values()):
                continue
            ep, m, lo, hi = band(rs, key)
            if len(rs) > 1:
                ax.fill_between(ep, lo, hi, color=col, alpha=0.15, linewidth=0)
            ax.plot(ep, m, color=col, lw=2, ls=ls, label=lab)
            seen += list(hi[2:])
        ax.set_title(sub); ax.set_xlabel("Epoch")
        if loss:
            ax.set_ylim(0, 1.15 * max(seen) if seen else None)
        else:
            ax.set_ylim(0, 100)
        ax.xaxis.get_major_locator().set_params(integer=True)
    axes[0].set_ylabel("Cross-entropy loss" if loss else "Top-5 error (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{title}: each setting changed alone from the reference (mean of seeds, band = min to max)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(DIRS["figures"], f"curves_{g}{'_loss' if loss else ''}.png"), bbox_inches="tight")
    plt.close(fig)


for g, title, _ in GROUPS:
    settings = sorted([s for (gg, s) in runs if gg == g], key=lambda s: sort_key(g, s))
    if g == "opt":   # one line per optimizer: its best learning rate on the tuning half
        best = {}
        for s in settings:
            o = s.split("_lr")[0]
            t = np.nanmean([last(r, "tune_top5_err") for r in runs[(g, s)].values()])
            if o not in best or t < best[o][0]:
                best[o] = (t, s)
        settings = [s for _, s in best.values()]
    if g != "lr" and settings:
        curves(g, title, settings)
        curves(g, title, settings, loss=True)

# ---------------------------------------------------------------- learning-rate sweep
lrs = sorted([float(s) for (gg, s) in runs if gg == "lr"] + [0.05])
if len(lrs) > 1:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for key, lab, col, mk in [("train_top5_err", "Training (clean images)", PALETTE[0], "o"),
                              ("val_top5_err", "Validation", PALETTE[1], "s")]:
        m, sd, xs = [], [], []
        for lr in lrs:
            rs = REF if lr == 0.05 else runs[("lr", f"{lr:g}")]
            v = [last(r, key) for r in rs.values()]
            v = [x for x in v if np.isfinite(x)]
            if v:
                xs.append(lr); m.append(np.mean(v)); sd.append(np.std(v, ddof=1) if len(v) > 1 else 0)
        ax.errorbar(xs, m, yerr=sd, color=col, marker=mk, ms=7, lw=2, capsize=3, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("Learning rate (log scale)")
    ax.set_xticks(lrs); ax.set_xticklabels([f"{v:g}" for v in lrs]); ax.minorticks_off(); ax.set_ylabel("Top-5 error after 50 epochs (%)")
    ax.set_title("Learning rate vs top-5 error (SGD, batch 128, cosine schedule)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(DIRS["figures"], "lr_sweep.png"), bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- search comparison
studies = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(DIRS["search"], "*.json")))]
if studies:
    budget = max(s["budget"] for s in studies)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    lines = ["| Strategy | Repeats | Best tune-half top-5 err % | Trials (pruned) | Epochs used | Best settings per repeat |",
             "|---|---|---|---|---|---|"]
    for i, strat in enumerate(["grid", "random", "tpe"]):
        ss = [s for s in studies if s["strategy"] == strat]
        if not ss:
            continue
        grid_e = np.arange(0, budget + 1)
        curves_ = []
        for s in ss:
            used, best, pts = 0, np.inf, []
            for t in s["trials"]:
                used += t["epochs"]
                if t["state"] == "COMPLETE":
                    best = min(best, t["value"])
                pts.append((used, best))
            c = np.full(len(grid_e), np.nan)
            for e, b in pts:
                c[grid_e >= e] = b
            c[grid_e > used] = np.nan              # a study that used less of its budget stops there
            curves_.append(c)
        a = np.array(curves_)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m, lo, hi = np.nanmean(a, 0), np.nanmin(a, 0), np.nanmax(a, 0)
        lab = {"grid": "Grid", "random": "Random", "tpe": "TPE"}[strat]
        ax.fill_between(grid_e, lo, hi, color=PALETTE[i], alpha=0.15, linewidth=0, step="post")
        ax.step(grid_e, m, where="post", color=PALETTE[i], lw=2, label=f"{lab} (mean of {len(ss)})")
        bests = [s["best"]["value"] for s in ss]
        lines.append(f"| {lab} | {len(ss)} | {ms(bests)} | "
                     + ", ".join(f"{len(s['trials'])} ({sum(t['state'] == 'PRUNED' for t in s['trials'])})" for s in ss)
                     + " | " + ", ".join(str(s["epochs_used"]) for s in ss) + " | "
                     + "; ".join(", ".join(f"{k} {v:.3g}" for k, v in s["best"]["params"].items()) for s in ss) + " |")
    ax.set_xlabel("Training epochs used"); ax.set_ylabel("Best tune-half top-5 error so far (%)")
    ax.set_title("Hyperparameter search: same epoch budget for every strategy (band = min to max of repeats)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(DIRS["figures"], "search.png"), bbox_inches="tight")
    plt.close(fig)
    open(os.path.join(DIRS["tables"], "search.md"), "w").write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

# ---------------------------------------------------------------- cost per technique
total = {}
for (g, s), rs in runs.items():
    total[g] = total.get(g, 0) + sum(gpu_min(r) for r in rs.values())
for s in studies:
    total["search"] = total.get("search", 0) + s["epochs_used"] * np.mean([np.mean(r["hist"]["sec"]) for r in REF.values()]) / 60
print("\nGPU minutes spent per group (search estimated from epochs used x reference seconds per epoch):")
for g, m in total.items():
    print(f"  {g:10s} {m:7.1f}")
print(f"\nTables in {DIRS['tables']}\nFigures in {DIRS['figures']}")
