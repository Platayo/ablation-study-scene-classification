"""One hyperparameter search study: one strategy, one repeat, a fixed budget in training epochs.
Example:  python search.py --strategy tpe --repeat 0"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import optuna
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--strategy", choices=["grid", "random", "tpe"], required=True)
ap.add_argument("--repeat", type=int, choices=[0, 1, 2], required=True)
ap.add_argument("--budget", type=int, default=96, help="total training epochs this study may use")
ap.add_argument("--trial-epochs", type=int, default=6)
a = ap.parse_args()

# Four hyperparameters. Random search and TPE draw from these ranges; the grid uses 2 values of each.
SPACE = dict(lr=(0.02, 0.8, True), wd=(1e-5, 2e-3, True), ls=(0.0, 0.2, False), aug_strength=(0.5, 1.5, False))
GRID = dict(lr=[0.05, 0.3], wd=[5e-5, 5e-4], ls=[0.05, 0.15], aug_strength=[0.75, 1.25])   # 16 points
seed = C.SEEDS[a.repeat]
name = f"{a.strategy}_r{a.repeat}"
out = os.path.join(C.DIRS["search"], name + ".json")
if os.path.exists(out):
    print(f"[{name}] already finished, skipping"); sys.exit(0)

sampler = {"grid": lambda: optuna.samplers.GridSampler(GRID, seed=seed),
           "random": lambda: optuna.samplers.RandomSampler(seed=seed),
           "tpe": lambda: optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)}[a.strategy]()
# Stop a trial when its error after an epoch is worse than the median of earlier trials at that epoch.
pruner = optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=2)
study = optuna.create_study(study_name=name, direction="minimize", sampler=sampler, pruner=pruner,
                            storage="sqlite:///" + os.path.join(C.DIRS["search"], name + ".db"), load_if_exists=True)
optuna.logging.set_verbosity(optuna.logging.WARNING)
d = C.load_data()


def objective(trial):
    p = {k: trial.suggest_float(k, lo, hi, log=lg) for k, (lo, hi, lg) in SPACE.items()}
    cfg = dict(p, epochs=a.trial_epochs, seed=seed)     # every other setting stays at the reference
    hist = C.train_run(cfg, d, trial=trial, log=lambda s: None)
    trial.set_user_attr("epochs", len(hist["epoch"]) if not hist.get("diverged") else len(hist["epoch"]) + 1)
    if hist.get("diverged"):
        trial.set_user_attr("diverged", True)
        return 95.0                                        # chance-level top-5 error
    return hist["tune_top5_err"][-1]


def finished():
    return [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]


while True:
    done = finished()
    used = sum(t.user_attrs.get("epochs", 0) for t in done)
    if a.strategy == "grid" and len(done) >= 16:
        break                                              # every grid point has been tried
    if a.budget - used < a.trial_epochs:
        break                                              # not enough budget left for a full trial
    study.optimize(objective, n_trials=1)
    t = study.trials[-1]
    print(f"[{name}] trial {t.number:2d} {t.state.name:8s} epochs {t.user_attrs.get('epochs', 0)}  "
          + "  ".join(f"{k}={v:.3g}" for k, v in t.params.items())
          + (f"  tune top-5 err {t.value:.1f}%" if t.value is not None else ""), flush=True)

trials = [dict(number=t.number, state=t.state.name, params=t.params, value=t.value,
               epochs=t.user_attrs.get("epochs", 0), curve=t.user_attrs.get("curve", []),
               diverged=t.user_attrs.get("diverged", False)) for t in finished()]
best = min((t for t in trials if t["state"] == "COMPLETE"), key=lambda t: t["value"])
json.dump(dict(strategy=a.strategy, repeat=a.repeat, seed=seed, budget=a.budget, trial_epochs=a.trial_epochs,
               epochs_used=sum(t["epochs"] for t in trials), best=best, trials=trials, gpu=C.GPU_NAME),
          open(out, "w"), indent=1)
print(f"[{name}] done: best tune top-5 err {best['value']:.1f}% with {best['params']}")
