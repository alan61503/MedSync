"""Reproduction of the original published result under three evaluation protocols.

Pre-registered plan: docs/REPRODUCTION_PLAN.md. Same networks, settings and training code in every arm; only the
evaluation changes: A = as published (random 95:5, best epoch), B = image-level 5-fold CV, C = clean grouped CV.

Usage:
    python -m backend.research.reproduction_study prepare            # locally: 256 px images -> data/reproduction_cohort.npz
    python -m backend.research.reproduction_study run [--out DIR]    # GPU recommended (Colab); resumes per run
    python -m backend.research.reproduction_study summarize [--out DIR]
    python -m backend.research.reproduction_study run --smoke        # pipeline check only
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from backend.research import cv_study as cv
from backend.research.cohort import REPO_ROOT, TASKS, build_cohort

DATA_PATH = Path(__file__).resolve().parent / "data" / "reproduction_cohort.npz"
DEFAULT_OUT = REPO_ROOT / "backend" / "evaluation" / "results" / "reproduction_study"

CLASSES = ("normal", "osteopenia", "osteoporosis")
MODELS = ("alexnet", "vgg16", "vgg19", "resnet50")
PUBLISHED = {"alexnet": 0.911, "vgg16": 0.863, "vgg19": 0.842, "resnet50": 0.863}  # Wani & Arora 2023, pretrained
ARMS = ("A", "B", "C")
ARM_NAMES = {"A": "As published (95:5 split, best epoch)", "B": "Image-level 5-fold CV",
             "C": "Clean grouped 5-fold CV"}
HP = {"epochs": 10, "batch_size": 16, "lr": 1e-4, "weight_decay": 1e-4,
      "load_size": cv.HPARAMS["load_size"], "input_size": cv.HPARAMS["input_size"], "seed": 42}
A_SEEDS, A_VAL_FRACTION, FOLDS = 20, 0.05, 5


# --------------------------------------------------------------------------- cohort and splits

def prepare() -> Path:
    records = build_cohort(task="three_class")
    labels_map = TASKS["three_class"]
    paths = [r.path for r in records]
    images = np.stack([np.asarray(im) for im in cv.load_images(paths, HP["load_size"])]).astype(np.uint8)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        DATA_PATH, images=images,
        labels=np.array([labels_map[r.source_class] for r in records]),
        clusters=np.array([r.cluster for r in records]),
        clean=np.array([r.status == "included" for r in records]),
        ages=np.array([r.age for r in records], dtype=float),
        subject_ids=np.array([r.subject_id for r in records]))
    d = np.load(DATA_PATH)
    print(f"wrote {DATA_PATH}: {len(paths)} images, {int(d['clean'].sum())} clean, "
          f"{DATA_PATH.stat().st_size / 1e6:.1f} MB")
    return DATA_PATH


def load_cohort() -> dict:
    d = np.load(DATA_PATH)
    return {k: d[k] for k in d.files}


def splits(c: dict, smoke: bool = False) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """(arm, split id, train indices, evaluation indices) for every run."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

    n, y = len(c["labels"]), c["labels"]
    out = []
    for s in range(2 if smoke else A_SEEDS):
        tr, ev = train_test_split(np.arange(n), test_size=A_VAL_FRACTION, random_state=s, shuffle=True)
        out.append(("A", f"seed{s}", np.sort(tr), np.sort(ev)))
    for k, (tr, ev) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=HP["seed"]).split(np.zeros(n), y)):
        out.append(("B", f"fold{k}", tr, ev))
    clean = np.flatnonzero(c["clean"])
    sgk = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=HP["seed"])
    for k, (tr, ev) in enumerate(sgk.split(clean, y[clean], c["clusters"][clean])):
        assert not set(c["clusters"][clean[tr]]) & set(c["clusters"][clean[ev]]), "train/test leakage"
        out.append(("C", f"fold{k}", clean[tr], clean[ev]))
    if smoke:
        out = [s for s in out if s[0] == "A" or s[1] == "fold0"]
    return out


# --------------------------------------------------------------------------- models and training

def build_model(name: str, n_classes: int = 3) -> nn.Module:
    from torchvision import models as M

    if name == "alexnet":
        m = M.alexnet(weights=M.AlexNet_Weights.IMAGENET1K_V1)
    elif name == "vgg16":
        m = M.vgg16(weights=M.VGG16_Weights.IMAGENET1K_V1)
    elif name == "vgg19":
        m = M.vgg19(weights=M.VGG19_Weights.IMAGENET1K_V1)
    elif name == "resnet50":
        m = M.resnet50(weights=M.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    else:
        raise ValueError(name)
    m.classifier[6] = nn.Linear(m.classifier[6].in_features, n_classes)
    return m


@torch.inference_mode()
def predict(model, imgs, device) -> np.ndarray:
    model.eval()
    tf = cv.transforms(False, HP["input_size"])
    x = torch.stack([tf(im) for im in imgs]).to(device)
    return torch.softmax(model(x), dim=1).float().cpu().numpy()


# Robustness configurations (docs/ROBUSTNESS_PLAN.md, R1); the original arms use DEFAULT_CONFIG.
DEFAULT_CONFIG = {"weighted_loss": False, "balanced_sampler": False, "epochs": HP["epochs"], "head_lr": None}
ROBUSTNESS_CONFIGS = {
    "weighted": {"weighted_loss": True, "balanced_sampler": False, "epochs": 10, "head_lr": None},
    "balanced": {"weighted_loss": False, "balanced_sampler": True, "epochs": 10, "head_lr": None},
    "long": {"weighted_loss": True, "balanced_sampler": False, "epochs": 30, "head_lr": 1e-3},
}


def _head(model: nn.Module, name: str) -> nn.Module:
    return model.fc if name == "resnet50" else model.classifier[6]


def train_eval(name, tr_imgs, tr_y, ev_imgs, ev_y, seed, device, epochs, per_epoch: bool, config: dict | None = None):
    """Train for a fixed number of epochs; return final eval probabilities and (optionally) per-epoch eval accuracy."""
    cfg = {**DEFAULT_CONFIG, "epochs": epochs, **(config or {})}
    epochs = cfg["epochs"]
    cv.set_seed(seed)
    model = build_model(name).to(device)
    counts = np.bincount(tr_y, minlength=3).astype(float)
    dataset = cv.ImageDataset(tr_imgs, tr_y, cv.transforms(True, HP["input_size"]))
    gen = torch.Generator().manual_seed(seed)
    if cfg["balanced_sampler"]:
        sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(1.0 / counts[tr_y], dtype=torch.double),
                                                         num_samples=len(tr_y), replacement=True, generator=gen)
        loader = torch.utils.data.DataLoader(dataset, batch_size=HP["batch_size"], sampler=sampler, num_workers=0)
    else:
        loader = torch.utils.data.DataLoader(dataset, batch_size=HP["batch_size"], shuffle=True, num_workers=0,
                                             generator=gen)
    weight = torch.tensor(len(tr_y) / (3.0 * np.maximum(counts, 1)), dtype=torch.float32, device=device) \
        if cfg["weighted_loss"] else None
    criterion = nn.CrossEntropyLoss(weight=weight)  # unweighted by default, as in the original
    if cfg["head_lr"]:
        head = list(_head(model, name).parameters())
        head_ids = {id(p) for p in head}
        groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": HP["lr"]},
                  {"params": head, "lr": cfg["head_lr"]}]
        optimizer = torch.optim.AdamW(groups, weight_decay=HP["weight_decay"])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    epoch_acc = []
    for _ in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            criterion(model(x), y).backward()
            optimizer.step()
        scheduler.step()
        if per_epoch:
            epoch_acc.append(float((predict(model, ev_imgs, device).argmax(1) == ev_y).mean()))
    return predict(model, ev_imgs, device), epoch_acc


def environment() -> dict:
    import torchvision

    return {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": np.__version__,
            "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def run(out: Path, smoke: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 1 if smoke else HP["epochs"]
    models = ("alexnet",) if smoke else MODELS
    c = load_cohort()
    plan = splits(c, smoke)
    log_fh = open(out / "run.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    (out / "environment.json").write_text(json.dumps({**environment(), "hyperparameters": {**HP, "epochs": epochs},
                                                     "smoke": smoke}, indent=2), encoding="utf-8")
    total = len(models) * len(plan)
    log(f"device={device} {environment()['cuda'] or ''} | {len(c['labels'])} images | {total} runs")
    images = [Image.fromarray(im) for im in c["images"]]
    done = 0
    for name in models:
        for arm, split_id, tr, ev in plan:
            done += 1
            path = out / arm / name / f"{split_id}.json"
            if path.exists():
                continue
            t0 = time.time()
            seed = HP["seed"] + done
            probs, epoch_acc = train_eval(name, [images[i] for i in tr], c["labels"][tr], [images[i] for i in ev],
                                          c["labels"][ev], seed, device, epochs, per_epoch=(arm == "A"))
            result = {"arm": arm, "model": name, "split": split_id, "seed": seed, "eval_index": ev.tolist(),
                      "labels": c["labels"][ev].tolist(), "probs": probs.tolist(), "epoch_accuracy": epoch_acc,
                      "seconds": round(time.time() - t0, 1)}
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result), encoding="utf-8")
            tmp.replace(path)
            best = f" best-epoch acc {max(epoch_acc):.2f}" if epoch_acc else ""
            log(f"[{done}/{total}] {name} arm {arm} {split_id}: saved ({result['seconds']}s){best}")
    log("run complete")
    log_fh.close()


def run_robustness(out: Path, smoke: bool = False) -> None:
    """R1 of docs/ROBUSTNESS_PLAN.md: the clean protocol (arm C folds) under three imbalance remedies."""
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = ("alexnet",) if smoke else MODELS
    c = load_cohort()
    folds = [s for s in splits(c) if s[0] == "C"][: 1 if smoke else None]
    log_fh = open(out / "run_robustness.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    (out / "environment_robustness.json").write_text(json.dumps({**environment(), "configs": ROBUSTNESS_CONFIGS,
                                                                "smoke": smoke}, indent=2), encoding="utf-8")
    images = [Image.fromarray(im) for im in c["images"]]
    total = len(ROBUSTNESS_CONFIGS) * len(models) * len(folds)
    log(f"device={device} {environment()['cuda'] or ''} | robustness | {total} runs")
    done = 0
    for ci, (cfg_name, cfg) in enumerate(ROBUSTNESS_CONFIGS.items()):
        for name in models:
            for _, split_id, tr, ev in folds:
                done += 1
                path = out / "R" / cfg_name / name / f"{split_id}.json"
                if path.exists():
                    continue
                t0 = time.time()
                seed = HP["seed"] + 5000 + done
                cfg_run = {**cfg, "epochs": 1} if smoke else cfg
                probs, _ = train_eval(name, [images[i] for i in tr], c["labels"][tr], [images[i] for i in ev],
                                      c["labels"][ev], seed, device, cfg_run["epochs"], per_epoch=False, config=cfg_run)
                result = {"arm": "R", "config": cfg_name, "model": name, "split": split_id, "seed": seed,
                          "eval_index": ev.tolist(), "labels": c["labels"][ev].tolist(), "probs": probs.tolist(),
                          "seconds": round(time.time() - t0, 1)}
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result), encoding="utf-8")
                tmp.replace(path)
                log(f"[{done}/{total}] {cfg_name} {name} {split_id}: saved ({result['seconds']}s)")
    log("robustness complete")
    log_fh.close()


# --------------------------------------------------------------------------- summary

def multiclass_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    pred = p.argmax(1)
    auc = float(roc_auc_score(y, p, multi_class="ovr", average="macro")) if len(np.unique(y)) == 3 else float("nan")
    return {"n": int(len(y)), "accuracy": float((pred == y).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "macro_auc": auc}


def multiclass_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx_by_class = [np.flatnonzero(y == k) for k in range(3)]
    reps = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by_class if len(ix)])
        reps.append(multiclass_metrics(y[i], p[i]))
    return {k: [float(np.nanquantile([r[k] for r in reps], 0.025)), float(np.nanquantile([r[k] for r in reps], 0.975))]
            for k in ("accuracy", "balanced_accuracy", "macro_auc")}


def baselines(c: dict) -> dict:
    """No-image references on the clean cohort, evaluated with arm C's folds."""
    from sklearn.linear_model import LogisticRegression

    clean = np.flatnonzero(c["clean"])
    y = c["labels"]
    majority = int(np.bincount(y[clean]).argmax())
    p_age = np.zeros((len(y), 3))
    for arm, _, tr, ev in splits(c):
        if arm != "C":
            continue
        lr = LogisticRegression(max_iter=1000).fit(c["ages"][tr, None], y[tr])
        p_age[ev] = lr.predict_proba(c["ages"][ev, None])
    age = multiclass_metrics(y[clean], p_age[clean])
    return {"majority_class": CLASSES[majority],
            "majority_accuracy_clean": float((y[clean] == majority).mean()),
            "majority_accuracy_all": float((y == int(np.bincount(y).argmax())).mean()),
            "age_only": {**age, "ci95": multiclass_ci(y[clean], p_age[clean])}}


def summarize(out: Path) -> dict:
    c = load_cohort()
    runs: dict = {}
    for f in sorted(out.glob("*/*/*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        runs.setdefault((r["arm"], r["model"]), []).append(r)
    models = [m for m in MODELS if any(k[1] == m for k in runs)]
    base = baselines(c)
    summary = {"plan": "docs/REPRODUCTION_PLAN.md", "published": PUBLISHED, "baselines": base, "models": {}}
    for m in models:
        entry = {}
        a = runs.get(("A", m), [])
        if a:
            best = np.array([max(r["epoch_accuracy"]) for r in a])
            final = np.array([float((np.array(r["probs"]).argmax(1) == np.array(r["labels"])).mean()) for r in a])
            entry["A"] = {"seeds": len(a), "val_size": len(a[0]["labels"]),
                          "best_epoch_accuracy": best.tolist(), "best_mean": float(best.mean()),
                          "best_median": float(np.median(best)), "best_min": float(best.min()), "best_max": float(best.max()),
                          "share_seeds_at_or_above_published": float((best >= PUBLISHED[m] - 1e-9).mean()),
                          "final_epoch_mean": float(final.mean())}
        for arm in ("B", "C"):
            rs = runs.get((arm, m), [])
            if rs:
                y = np.concatenate([r["labels"] for r in rs])
                p = np.concatenate([r["probs"] for r in rs])
                entry[arm] = {**multiclass_metrics(y, p), "folds": len(rs), "ci95": multiclass_ci(y, p)}
        # Exploratory (not pre-registered): does arm A's accuracy simply track the validation set's class mix,
        # and how often do the networks predict the most common class?
        if a:
            majority = int(np.bincount(c["labels"]).argmax())
            share = np.array([float((np.array(r["labels"]) == majority).mean()) for r in a])
            best = np.array(entry["A"]["best_epoch_accuracy"])
            entry["A"]["val_majority_share"] = share.tolist()
            entry["A"]["corr_best_accuracy_vs_majority_share"] = float(np.corrcoef(best, share)[0, 1]) if best.std() > 0 else float("nan")
            entry["A"]["seeds_where_best_equals_majority_share"] = int(np.sum(np.isclose(best, share)))
        for arm in ("B", "C"):
            rs = runs.get((arm, m), [])
            if rs:
                pred = np.concatenate([np.array(r["probs"]).argmax(1) for r in rs])
                entry[arm]["predicted_class_counts"] = np.bincount(pred, minlength=3).tolist()
                entry[arm]["share_predicted_majority"] = float((pred == int(np.bincount(c["labels"]).argmax())).mean())
        if "A" in entry and "C" in entry:
            entry["hypotheses"] = {
                "H1_published_range_reached": entry["A"]["best_max"] >= min(PUBLISHED.values()),
                "H2_clean_within_5pts_of_majority": entry["C"]["accuracy"] - base["majority_accuracy_clean"] <= 0.05,
                "H3_gap_A_minus_C_at_least_10pts": entry["A"]["best_mean"] - entry["C"]["accuracy"] >= 0.10,
            }
        summary["models"][m] = entry
    rob_runs: dict = {}
    for f in sorted(out.glob("R/*/*/*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rob_runs.setdefault((r["config"], r["model"]), []).append(r)
    if rob_runs:  # docs/ROBUSTNESS_PLAN.md, R1
        age_auc = base["age_only"]["macro_auc"]
        summary["robustness"] = {}
        for (cfg, m), rs in sorted(rob_runs.items()):
            y = np.concatenate([r["labels"] for r in rs])
            p = np.concatenate([r["probs"] for r in rs])
            met, ci = multiclass_metrics(y, p), multiclass_ci(y, p)
            summary["robustness"].setdefault(cfg, {})[m] = {
                **met, "ci95": ci, "folds": len(rs),
                "predicted_class_counts": np.bincount(p.argmax(1), minlength=3).tolist(),
                "image_signal": bool(ci["balanced_accuracy"][0] > 0.40 and ci["macro_auc"][0] > 0.60),
                "beats_age": bool(met["macro_auc"] > age_auc and ci["macro_auc"][0] > age_auc)}
        plot_robustness(summary, out / "robustness.png")
    env = out / "environment.json"
    summary["environment"] = json.loads(env.read_text(encoding="utf-8")) if env.exists() else {}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(summary, out / "protocol_comparison.png")
    (out / "report.md").write_text(render(summary), encoding="utf-8")
    print((out / "report.md").read_text(encoding="utf-8"))
    return summary


def plot(s: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(s["models"])
    if not models:
        return
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=200)
    names = {"alexnet": "AlexNet", "vgg16": "VGG-16", "vgg19": "VGG-19", "resnet50": "ResNet-50"}
    for i, m in enumerate(models):
        e = s["models"][m]
        if "A" in e:
            best = np.array(e["A"]["best_epoch_accuracy"])
            jitter = np.linspace(-0.12, 0.12, len(best))
            ax.scatter(i - 0.22 + jitter, best, s=12, color="#C9A227", alpha=0.6, lw=0,
                       label="A: as published, one dot per random split" if i == 0 else None)
            ax.plot([i - 0.34, i - 0.10], [e["A"]["best_mean"]] * 2, color="#9A7A10", lw=2)
        for arm, dx, col, lab in (("B", 0.05, "#7A8FB0", "B: image-level 5-fold CV"),
                                  ("C", 0.25, "#2E6FD8", "C: clean grouped 5-fold CV")):
            if arm in e:
                v, ci = e[arm]["accuracy"], e[arm]["ci95"]["accuracy"]
                ax.errorbar(i + dx, v, yerr=[[v - ci[0]], [ci[1] - v]], fmt="o", color=col, capsize=3, ms=6,
                            label=lab if i == 0 else None)
        ax.scatter(i - 0.22, s["published"][m], marker="*", s=140, color="#C0392B", zorder=5,
                   label="Published (Wani & Arora 2023)" if i == 0 else None)
    for val, lab in ((s["baselines"]["majority_accuracy_clean"], f"always '{s['baselines']['majority_class']}'"),
                     (s["baselines"]["age_only"]["accuracy"], "age only, no image")):
        ax.axhline(val, color="#888888", ls=(0, (4, 3)), lw=1)
        ax.text(len(models) - 0.5, val, f" {lab}\n ({val:.0%})", ha="left", va="center", fontsize=7.5, color="#555555")
    ax.set_xlim(-0.6, len(models) + 0.35)  # room on the right for the reference-line labels
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([names.get(m, m) for m in models])
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("Accuracy (3 classes)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2)
    ax.set_title("Accuracy of the published networks under three evaluation protocols", loc="left", fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_robustness(s: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rob = s["robustness"]
    cfgs = [c for c in ROBUSTNESS_CONFIGS if c in rob]
    names = {"alexnet": "AlexNet", "vgg16": "VGG-16", "vgg19": "VGG-19", "resnet50": "ResNet-50"}
    shades = {"weighted": "#9DB7E0", "balanced": "#5C8FD6", "long": "#1F4E99"}
    labels = {"weighted": "class-weighted loss", "balanced": "balanced sampling", "long": "weighted loss, 30 epochs, higher head LR"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=200)
    for ax, metric, chance, age, ylab in (
            (axes[0], "balanced_accuracy", 1 / 3, s["baselines"]["age_only"]["balanced_accuracy"], "Balanced accuracy"),
            (axes[1], "macro_auc", 0.5, s["baselines"]["age_only"]["macro_auc"], "Macro AUC (one-vs-rest)")):
        for i, m in enumerate(MODELS):
            for j, cfg in enumerate(cfgs):
                v = rob[cfg].get(m)
                if not v:
                    continue
                x, ci = i + (j - 1) * 0.22, v["ci95"][metric]
                ax.errorbar(x, v[metric], yerr=[[v[metric] - ci[0]], [ci[1] - v[metric]]], fmt="o", ms=5, capsize=2.5,
                            color=shades[cfg], label=labels[cfg] if i == 0 else None)
        for val, lab in ((chance, "chance"), (age, "age only")):
            ax.axhline(val, color="#888888", ls=(0, (4, 3)), lw=1)
            ax.text(len(MODELS) - 0.45, val, f" {lab} ({val:.2f})", va="center", fontsize=7.5, color="#555555")
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([names[m] for m in MODELS], fontsize=8.5)
        ax.set_xlim(-0.5, len(MODELS) + 0.4)
        ax.set_ylim(0.2, 1.0)
        ax.set_ylabel(ylab, fontsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Clean testing with standard class-imbalance remedies (3 classes, 210 images)", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def render(s: dict) -> str:
    env, b = s.get("environment", {}), s["baselines"]
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    lines = ["# Reproduction of the published result — results", "",
             "Auto-generated by `python -m backend.research.reproduction_study summarize`. Plan: `docs/REPRODUCTION_PLAN.md`.",
             *(["", "> **SMOKE TEST — not for reporting.**"] if env.get("smoke") else []), "",
             f"Run on {env.get('cuda') or 'CPU'}, torch {env.get('torch', '?')}. Figure: `protocol_comparison.png`.", "",
             f"No-image references (clean cohort): always '{b['majority_class']}' = {pct(b['majority_accuracy_clean'])}; "
             f"age only = {pct(b['age_only']['accuracy'])} accuracy, balanced {pct(b['age_only']['balanced_accuracy'])}, "
             f"macro AUC {b['age_only']['macro_auc']:.2f}.", "",
             "| Network | Published | A: mean best-epoch (min–max over seeds) | A: final epoch | B: image-level CV | C: clean CV (95% CI) | C balanced acc. | C macro AUC |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m, e in s["models"].items():
        a, bb, cc = e.get("A"), e.get("B"), e.get("C")
        lines.append(
            f"| {m} | {pct(s['published'][m])} | "
            + (f"{pct(a['best_mean'])} ({pct(a['best_min'])}–{pct(a['best_max'])}) | {pct(a['final_epoch_mean'])} | " if a else "– | – | ")
            + (f"{pct(bb['accuracy'])} | " if bb else "– | ")
            + (f"{pct(cc['accuracy'])} ({pct(cc['ci95']['accuracy'][0])}–{pct(cc['ci95']['accuracy'][1])}) | "
               f"{pct(cc['balanced_accuracy'])} | {cc['macro_auc']:.2f} |" if cc else "– | – | – |"))
    lines += ["", "## Pre-registered hypotheses", "", "| Network | H1 published range reached | H2 clean ≈ majority | H3 gap ≥ 10 pts |",
              "| --- | --- | --- | --- |"]
    for m, e in s["models"].items():
        h = e.get("hypotheses")
        if h:
            yn = lambda v: "yes" if v else "no"  # noqa: E731
            lines.append(f"| {m} | {yn(h['H1_published_range_reached'])} | {yn(h['H2_clean_within_5pts_of_majority'])} | "
                         f"{yn(h['H3_gap_A_minus_C_at_least_10pts'])} |")
    lines += ["", "## Exploratory (not pre-registered)", "",
              "| Network | A: seeds reaching the published figure | A: seeds where best accuracy = share of the majority class in the 12 validation images | A: correlation of the two | B / C: share of predictions = majority class |",
              "| --- | --- | --- | --- | --- |"]
    for m, e in s["models"].items():
        a = e.get("A")
        if not a or "val_majority_share" not in a:
            continue
        n_pub = round(a["share_seeds_at_or_above_published"] * a["seeds"])
        bc = " / ".join(f"{100 * e[k]['share_predicted_majority']:.0f}%" for k in ("B", "C") if k in e)
        lines.append(f"| {m} | {n_pub} / {a['seeds']} | {a['seeds_where_best_equals_majority_share']} / {a['seeds']} | "
                     f"{a['corr_best_accuracy_vs_majority_share']:.2f} | {bc} |")
    if s.get("robustness"):
        age = s["baselines"]["age_only"]
        lines += ["", "## Robustness R1: class-imbalance remedies (`docs/ROBUSTNESS_PLAN.md`)", "",
                  f"Clean protocol. References: chance = balanced accuracy 33%, AUC 0.50; age only = balanced accuracy "
                  f"{100 * age['balanced_accuracy']:.1f}%, AUC {age['macro_auc']:.2f}. Figure: `robustness.png`.", "",
                  "| Config | Network | Balanced acc. (95% CI) | Macro AUC (95% CI) | Accuracy | Predicted N / OP / OS | Image signal | Beats age |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for cfg, models in s["robustness"].items():
            for m, v in models.items():
                ba, au = v["ci95"]["balanced_accuracy"], v["ci95"]["macro_auc"]
                lines.append(f"| {cfg} | {m} | {100 * v['balanced_accuracy']:.1f}% ({100 * ba[0]:.1f}–{100 * ba[1]:.1f}) | "
                             f"{v['macro_auc']:.2f} ({au[0]:.2f}–{au[1]:.2f}) | {100 * v['accuracy']:.1f}% | "
                             f"{' / '.join(map(str, v['predicted_class_counts']))} | "
                             f"{'yes' if v['image_signal'] else 'no'} | {'yes' if v['beats_age'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "run", "robustness", "summarize"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    out = args.out or (DEFAULT_OUT.with_name(DEFAULT_OUT.name + "_smoke") if args.smoke else DEFAULT_OUT)
    if args.command == "prepare":
        prepare()
    elif args.command == "run":
        run(out, smoke=args.smoke)
    elif args.command == "robustness":
        run_robustness(out, smoke=args.smoke)
    else:
        summarize(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
