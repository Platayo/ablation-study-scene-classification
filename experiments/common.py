"""Shared code for the Stat 766 final experiments: data, the course ResNet, augmentation, training."""
import os, json, math, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT = os.environ.get("STAT766_HOME", os.path.expanduser("~/stat766"))
DATA = os.path.join(PROJECT, "data")                 # train/, val/, test/ from the course zip
CACHE = os.path.join(PROJECT, "final_runs", "cache")   # decoded images (shared, made by prepare.py)
OUT = os.path.join(PROJECT, "final_runs_proposal_net") # results of the runs with the proposal network
DIRS = {k: os.path.join(OUT, k) for k in ("runs", "ckpt", "search", "figures", "tables")}
for d in [CACHE, *DIRS.values()]:
    os.makedirs(d, exist_ok=True)

IMG = 128
NUM_CLASSES = 100
SEEDS = [42, 1, 2]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

# The reference configuration. Every ablation changes exactly one of these.
REFERENCE = dict(arch="resnet18", init="kaiming", aug="std", aug_strength=1.0, sched="cosine",
                 opt="sgd", lr=0.05, wd=5e-4, ls=0.0, epochs=50, batch_size=128, seed=42)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------------------------
# The network from the proposal: ResNet-18/34 with the first layer adapted to 128 x 128 images
# (3 x 3 convolution with stride 2 and no max pooling), batch norm on the 1 x 1 shortcut, and
# Kaiming initialization. residual=False keeps every layer and removes the shortcuts.
# ----------------------------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, cin, cout, stride, residual):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.residual = residual
        self.shortcut = None
        if residual and (stride != 1 or cin != cout):
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + (x if self.shortcut is None else self.shortcut(x))
        return F.relu(out)


class ProposalNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, residual=True, layers=(2, 2, 2, 2), width=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 2, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        blocks, cin = [], width
        for stage, n in enumerate(layers):
            cout = width * 2 ** stage
            for b in range(n):
                blocks.append(Block(cin, cout, 2 if (b == 0 and stage > 0) else 1, residual))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


BLOCKS = {"18": (2, 2, 2, 2), "34": (3, 4, 6, 3)}


def build_net(arch="resnet18", init="kaiming", num_classes=NUM_CLASSES):
    """arch: resnet18, plain18, resnet34, plain34 (proposal network), or the same names with
    'course_' in front for the network from the course notebook."""
    if arch.startswith("course_"):
        return build_course_net(arch[len("course_"):], init, num_classes)
    net = ProposalNet(num_classes, residual=arch.startswith("resnet"), layers=BLOCKS[arch[-2:]])
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            if init == "xavier":
                nn.init.xavier_uniform_(m.weight)
            else:
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    return net


# ----------------------------------------------------------------------------------------------
# ResNet from the course notebook (alexnet_vgg_googlenet_resnet.ipynb), changed only to take
# 3-channel input and give 100 outputs. residual=False keeps every layer but removes the shortcut,
# which gives the plain network used as the comparison.
# ----------------------------------------------------------------------------------------------
class Residual(nn.Module):
    def __init__(self, input_channels, num_channels, use_1x1conv=False, strides=1, residual=True):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, num_channels, kernel_size=3, padding=1, stride=strides)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.conv3 = (nn.Conv2d(input_channels, num_channels, kernel_size=1, stride=strides)
                      if (use_1x1conv and residual) else None)
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.bn2 = nn.BatchNorm2d(num_channels)
        self.residual = residual

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.residual:
            if self.conv3 is not None:
                X = self.conv3(X)
            Y = Y + X
        return F.relu(Y)


def resnet_block(input_channels, num_channels, num_residuals, first_block=False, residual=True):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(Residual(input_channels, num_channels, use_1x1conv=True, strides=2, residual=residual))
        else:
            blk.append(Residual(num_channels, num_channels, residual=residual))
    return blk


def build_course_net(arch="resnet18", init="xavier", num_classes=NUM_CLASSES):
    residual = arch.startswith("resnet")
    n = BLOCKS[arch[-2:]]
    b1 = nn.Sequential(nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
                       nn.BatchNorm2d(64), nn.ReLU(),
                       nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
    b2 = nn.Sequential(*resnet_block(64, 64, n[0], first_block=True, residual=residual))
    b3 = nn.Sequential(*resnet_block(64, 128, n[1], residual=residual))
    b4 = nn.Sequential(*resnet_block(128, 256, n[2], residual=residual))
    b5 = nn.Sequential(*resnet_block(256, 512, n[3], residual=residual))
    net = nn.Sequential(b1, b2, b3, b4, b5, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                        nn.Linear(512, num_classes))
    for m in net.modules():                       # the course code uses Xavier on conv and linear
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if init == "xavier":
                nn.init.xavier_uniform_(m.weight)
            else:
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    return net


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------------------------
# Data (decoded once by prepare.py into .npy files, then held on the GPU as uint8)
# ----------------------------------------------------------------------------------------------
def _to_device(path):
    arr = np.load(path, mmap_mode="r")
    x = torch.empty((len(arr), 3, IMG, IMG), dtype=torch.uint8, device=device)
    for i in range(0, len(arr), 5000):
        x[i:i + 5000] = torch.from_numpy(np.array(arr[i:i + 5000])).permute(0, 3, 1, 2).to(device)
    return x


def load_data(test=False):
    meta = json.load(open(os.path.join(CACHE, "meta.json")))
    sp = np.load(os.path.join(CACHE, "splits.npz"))
    d = dict(meta=meta,
             Xtr=_to_device(os.path.join(CACHE, "train.npy")),
             ytr=torch.from_numpy(np.load(os.path.join(CACHE, "train_y.npy"))).long().to(device),
             Xva=_to_device(os.path.join(CACHE, "val.npy")),
             yva=torch.from_numpy(np.load(os.path.join(CACHE, "val_y.npy"))).long().to(device),
             tune=torch.from_numpy(sp["tune"]).to(device),
             report=torch.from_numpy(sp["report"]).to(device),
             probe=torch.from_numpy(sp["probe"]).to(device),
             mean=torch.tensor(meta["mean"], device=device).view(1, 3, 1, 1),
             std=torch.tensor(meta["std"], device=device).view(1, 3, 1, 1))
    if test:
        d["Xte"] = _to_device(os.path.join(CACHE, "test.npy"))
    return d


# ----------------------------------------------------------------------------------------------
# Augmentation
# ----------------------------------------------------------------------------------------------
def augment(xb, strength=1.0):
    """Per-image random flip, crop-and-resize and colour jitter on the GPU. strength=1 is the default
    level (crop 70-100% of the side, +/-20% brightness, contrast and saturation)."""
    B = xb.size(0)
    lo = max(0.2, 1.0 - 0.3 * strength)
    j = 0.2 * strength
    s = torch.empty(B, device=xb.device).uniform_(lo, 1.0)
    tx = (torch.rand(B, device=xb.device) * 2 - 1) * (1 - s)
    ty = (torch.rand(B, device=xb.device) * 2 - 1) * (1 - s)
    flip = torch.where(torch.rand(B, device=xb.device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=xb.device)
    theta[:, 0, 0] = s * flip; theta[:, 0, 2] = tx
    theta[:, 1, 1] = s;        theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, list(xb.shape), align_corners=False)
    xb = F.grid_sample(xb, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    def u():
        return torch.empty(B, 1, 1, 1, device=xb.device).uniform_(1 - j, 1 + j)
    xb = xb * u()
    m = xb.mean(dim=(1, 2, 3), keepdim=True); xb = (xb - m) * u() + m
    g = xb.mean(dim=1, keepdim=True);         xb = (xb - g) * u() + g
    return xb.clamp(0, 1)


def mix_batch(xb, yb, mode):
    """CutMix (Yun et al. 2019, alpha=1) or mixup (Zhang et al. 2018, alpha=0.2).
    mode='cutmix' always uses CutMix; mode='mix' picks one of the two at random for each batch."""
    use_cutmix = mode == "cutmix" or random.random() < 0.5
    lam = float(np.random.beta(1.0, 1.0) if use_cutmix else np.random.beta(0.2, 0.2))
    perm = torch.randperm(xb.size(0), device=xb.device)
    if use_cutmix:
        H, W = xb.shape[2:]
        r = math.sqrt(1 - lam)
        ch, cw = int(H * r), int(W * r)
        cy, cx = np.random.randint(H), np.random.randint(W)
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, H)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, W)
        xb = xb.clone()
        xb[:, :, y1:y2, x1:x2] = xb[perm, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)          # exact share of the pasted area
    else:
        xb = lam * xb + (1 - lam) * xb[perm]
    return xb, yb, yb[perm], lam


# ----------------------------------------------------------------------------------------------
# Learning-rate schedules, as a multiplier of the base learning rate at a given step
# ----------------------------------------------------------------------------------------------
def lr_factor(sched, step, total, steps_per_epoch):
    p = step / max(1, total)
    if sched == "constant":
        return 1.0
    if sched == "step":                                    # divide by 10 at 50% and 75% of training
        return 1.0 if p < 0.5 else (0.1 if p < 0.75 else 0.01)
    if sched == "cosine":                                  # one warm-up epoch, then cosine to zero
        warm = steps_per_epoch
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    if sched == "onecycle":                                # Smith & Topin 2019: up for 30%, then down
        lo, end = 1 / 25, 1 / 25 / 1e4
        if p < 0.3:
            return lo + (1 - lo) * (1 - math.cos(math.pi * p / 0.3)) / 2
        return end + (1 - end) * (1 + math.cos(math.pi * (p - 0.3) / 0.7)) / 2
    raise ValueError(sched)


def make_optimizer(params, opt, lr, wd):
    if opt == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    if opt == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)       # weight decay as L2 penalty
    if opt == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)      # decoupled weight decay
    raise ValueError(opt)


# ----------------------------------------------------------------------------------------------
# Evaluation and training
# ----------------------------------------------------------------------------------------------
def prep(xb_u8, d):
    return ((xb_u8.float() / 255.0 - d["mean"]) / d["std"]).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def logits_for(model, X, idx, d, flip=False, bs=500):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        xb = prep(X[idx[i:i + bs]], d)
        if flip:
            xb = torch.flip(xb, dims=[3])
        with torch.autocast(device.type, enabled=(device.type == "cuda")):
            out.append(model(xb).float())
    return torch.cat(out)


def scores(logits, y):
    """(top-1 error %, top-5 error %, mean cross-entropy loss)"""
    top5 = logits.topk(5, dim=1).indices
    e1 = (top5[:, 0] != y).float().mean().item() * 100
    e5 = (~(top5 == y[:, None]).any(dim=1)).float().mean().item() * 100
    return e1, e5, F.cross_entropy(logits, y).item()


def train_run(cfg, d, ckpt=None, best_path=None, trial=None, log=print):
    """Train one network with the settings in cfg. With ckpt, saves a resumable checkpoint each epoch
    and picks up from it if it exists. With best_path, saves the weights of the epoch with the lowest
    top-5 error on the TUNING half of validation (never the reporting half). With an Optuna trial,
    reports that error each epoch and stops the trial early if the pruner says so."""
    c = {**REFERENCE, **cfg}
    set_seed(c["seed"])
    model = build_net(c["arch"], c["init"]).to(device).to(memory_format=torch.channels_last)
    opt = make_optimizer(model.parameters(), c["opt"], c["lr"], c["wd"])
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))
    keys = ["epoch", "lr", "train_loss", "train_top5_err", "train_loss_clean",
            "tune_top1_err", "tune_top5_err", "tune_loss",
            "val_top1_err", "val_top5_err", "val_loss", "sec"]
    hist = {k: [] for k in keys}
    start, best = 0, float("inf")
    if ckpt and os.path.exists(ckpt):
        s = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        hist, start, best = s["hist"], s["epoch"], s["best"]
        random.setstate(s["py_rng"]); np.random.set_state(s["np_rng"]); torch.set_rng_state(s["torch_rng"].cpu())
        if s.get("cuda_rng") is not None and device.type == "cuda":
            torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda_rng"]])
        log(f"  resumed from epoch {start}")

    Xtr, ytr = d["Xtr"], d["ytr"]
    bs, N = c["batch_size"], len(ytr)
    spe = N // bs
    total = c["epochs"] * spe
    mixing = c["aug"] in ("cutmix", "mix")
    stop_after = int(os.environ.get("STAT766_TEST_STOP_AFTER", "0"))   # only used to test resuming

    for ep in range(start, c["epochs"]):
        t0 = time.time()
        model.train()
        perm = torch.randperm(N, device=device)
        run_loss = 0.0
        for b in range(spe):
            step = ep * spe + b
            for g in opt.param_groups:
                g["lr"] = c["lr"] * lr_factor(c["sched"], step, total, spe)
            j = perm[b * bs:(b + 1) * bs]
            xb = Xtr[j].float() / 255.0
            ya = ytr[j]
            if c["aug"] != "none":
                xb = augment(xb, c["aug_strength"])
            if mixing:
                xb, ya, yb, lam = mix_batch(xb, ya, c["aug"])
            xb = ((xb - d["mean"]) / d["std"]).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, enabled=(device.type == "cuda")):
                out = model(xb)
            out = out.float()
            if mixing:
                loss = lam * F.cross_entropy(out, ya, label_smoothing=c["ls"]) + \
                       (1 - lam) * F.cross_entropy(out, yb, label_smoothing=c["ls"])
            else:
                loss = F.cross_entropy(out, ya, label_smoothing=c["ls"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item()
        if not math.isfinite(run_loss):
            log(f"  epoch {ep + 1}: loss is not finite, the run diverged")
            hist["diverged"] = True
            break
        _, tr5, trl = scores(logits_for(model, Xtr, d["probe"], d), ytr[d["probe"]])
        t1, t5, tl = scores(logits_for(model, d["Xva"], d["tune"], d), d["yva"][d["tune"]])
        v1, v5, vl = scores(logits_for(model, d["Xva"], d["report"], d), d["yva"][d["report"]])
        for k, v in zip(keys, [ep + 1, c["lr"] * lr_factor(c["sched"], (ep + 1) * spe - 1, total, spe),
                               run_loss / spe, tr5, trl, t1, t5, tl, v1, v5, vl, time.time() - t0]):
            hist[k].append(v)
        log(f"  epoch {ep + 1:3d}/{c['epochs']}  loss {run_loss / spe:.3f}  train top-5 err {tr5:5.1f}%  "
            f"tune {t5:5.1f}%  val {v5:5.1f}%  ({hist['sec'][-1]:.0f}s)")
        if best_path and t5 < best:
            best = t5
            torch.save(model.state_dict(), best_path)
        if ckpt:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                            hist=hist, epoch=ep + 1, best=best, py_rng=random.getstate(),
                            np_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else None), ckpt)
        if trial is not None:
            trial.set_user_attr("epochs", ep + 1)
            trial.set_user_attr("curve", hist["tune_top5_err"])
            trial.report(t5, ep)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
        if stop_after and ep + 1 == stop_after:
            raise SystemExit("test stop")
    return hist
