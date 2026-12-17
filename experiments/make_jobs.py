"""Write jobs.txt (or, with --final "ARGS", final_jobs.txt for the final model): one command per line, in priority order (most important first), so that if time
runs out the runs left unfinished are the ones that matter least."""
import sys
SEEDS = [42, 1, 2]
jobs = []
if len(sys.argv) > 2 and sys.argv[1] == "--final":
    # e.g. python make_jobs.py --final "--aug mix --sched cosine --lr 0.1 --ls 0.1"
    lines = [f"train.py --name final__s{s} --seed {s} --epochs 90 --save-best {sys.argv[2]}" for s in SEEDS]
    open("final_jobs.txt", "w").write("\n".join(lines) + "\n")
    print("wrote final_jobs.txt:\n" + "\n".join(lines))
    sys.exit(0)


def train(name, args=""):
    for s in SEEDS_NOW:
        jobs.append(f"train.py --name {name}__s{s} --seed {s} {args}".strip())


# ---- Tier 1: core ablations, each one change from the reference ----
SEEDS_NOW = SEEDS
train("ref__resnet18")                                           # the reference itself
train("residual__plain18", "--arch plain18")                     # residual vs plain, with augmentation
for aug in ["none", "cutmix", "mix"]:
    train(f"aug__{aug}", f"--aug {aug}")
for sched in ["constant", "step"]:
    train(f"sched__{sched}", f"--sched {sched}")
SEEDS_NOW = [42]
for lr in [0.0125, 0.025, 0.1, 0.2, 0.4, 0.8]:
    train(f"lr__{lr:g}", f"--lr {lr}")
OPT = [("adam", lr, 5e-4) for lr in (3e-4, 1e-3, 3e-3)] + [("adamw", lr, 0.05) for lr in (3e-4, 1e-3, 3e-3)]
for o, lr, wd in OPT:
    train(f"opt__{o}_lr{lr:g}", f"--opt {o} --lr {lr} --wd {wd}")

# ---- Tier 2: hyperparameter search, every strategy repeated 3 times ----
for r in range(3):
    for s in ["grid", "random", "tpe"]:
        jobs.append(f"search.py --strategy {s} --repeat {r}")

# ---- Tier 3: deeper networks, one-cycle, and the extra seeds for the sweeps ----
SEEDS_NOW = SEEDS
train("residual__resnet34", "--arch resnet34")
train("residual__plain34", "--arch plain34")
train("sched__onecycle", "--sched onecycle")
SEEDS_NOW = [1, 2]
for lr in [0.0125, 0.025, 0.1, 0.2, 0.4, 0.8]:
    train(f"lr__{lr:g}", f"--lr {lr}")
for o, lr, wd in OPT:
    train(f"opt__{o}_lr{lr:g}", f"--opt {o} --lr {lr} --wd {wd}")

open("jobs.txt", "w").write("\n".join(jobs) + "\n")
print(f"wrote {len(jobs)} jobs to jobs.txt")
