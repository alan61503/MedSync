"""Leakage-free cross-validated evaluation on real knee radiographs.

Protocol (all choices fixed before looking at test folds):
  * Cohort: deduplicated real images only (see cohort.py); no synthetic data.
  * Stratified group k-fold CV; every image is scored exactly once by a model that never saw it.
    Optional repeats with different seeds quantify split/initialisation variability.
  * Primary model: ImageNet-pretrained ResNet-50 fine-tuned for a fixed number of epochs
    (no early stopping / checkpoint selection, so test folds never influence training).
  * Comparators: the app's deployed hybrid score (0.7 x ResNet + 0.3 x radiometric rule),
    the radiometric rule alone (no training), radiometric features + logistic regression,
    and an age-only logistic regression (confounding reference; no image).
  * Primary endpoint: ROC-AUC of pooled out-of-fold predictions (first repeat); secondary metrics
    at a pre-specified 0.5 threshold. 95% CIs by stratified bootstrap (2000 resamples).
  * Secondary analyses: incremental value of the image over age (likelihood-ratio test on
    out-of-fold scores), calibration, agreement of the app's heuristic T-score with measured
    QUS T-scores, and model-derived Grad-CAM maps for every out-of-fold prediction.

Usage:
    python -m backend.research.cv_study --repeats 3 --train-final          # primary task
    python -m backend.research.cv_study --task osteopenia_vs_osteoporosis  # secondary task
    python -m backend.research.cv_study --input bone --save-fold-models    # XAI-guided bone-only variant
    python -m backend.research.cv_study --smoke                            # pipeline check only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.research.cohort import (
    PRIMARY_TASK, REPO_ROOT, TASKS, build_cohort, flow_summary, included, write_manifest,
)
from backend.research.stats import (
    agreement, binary_metrics, bootstrap_ci, calibration_bins, incremental_value_over, paired_bootstrap_difference,
)
from backend.services.bone_mask import apply_bone_mask
from backend.services.risk import estimate_t_score
from backend.services.xai import grad_cam as xai_grad_cam
from backend.services.xray_service import FRACTURE_PRIOR, extract_radiomic_features

RESULTS_ROOT = REPO_ROOT / "backend" / "evaluation" / "results"
MODELS_DIR = REPO_ROOT / "backend" / "models"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
THRESHOLD = 0.5
HYBRID_WEIGHT = 0.70  # must match xray_service.run_inference

HPARAMS = {
    "folds": 5,
    "seed": 42,
    "repeats": 1,
    "epochs": 20,
    "batch_size": 16,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "load_size": 256,
    "input_size": 224,
    "weights": "IMAGENET1K_V2",
    "input_mode": "full",  # "full" image, or "bone": everything outside the heuristic bone mask zeroed
}
INPUT_MODES = ("full", "bone")

IMAGE_MODELS = ("resnet50_finetuned", "hybrid_deployed")
MODELS = ("resnet50_finetuned", "hybrid_deployed", "radiometric_rule", "radiometric_logreg", "age_logreg")
COMPARISONS = (
    ("resnet50_finetuned", "radiometric_rule"),
    ("resnet50_finetuned", "radiometric_logreg"),
    ("resnet50_finetuned", "age_logreg"),
    ("hybrid_deployed", "radiometric_rule"),
    ("hybrid_deployed", "age_logreg"),
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


# --------------------------------------------------------------------------- data

def load_images(paths: list[str], size: int, input_mode: str = "full") -> list[Image.Image]:
    imgs = []
    for p in paths:
        with Image.open(REPO_ROOT / p) as img:
            im = img.convert("L").resize((size, size), Image.Resampling.BILINEAR)
        if input_mode == "bone":
            im = Image.fromarray(apply_bone_mask(np.asarray(im)))
        imgs.append(im)
    return imgs


def transforms(train: bool, input_size: int):
    from torchvision import transforms as T

    to_tensor = [T.ToTensor(), T.Lambda(lambda x: x.expand(3, -1, -1)), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return T.Compose([
            T.RandomResizedCrop(input_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            *to_tensor,
        ])
    return T.Compose([T.CenterCrop(input_size), *to_tensor])


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), int(self.labels[i])


# --------------------------------------------------------------------------- models

def build_resnet50(weights: str | None) -> nn.Module:
    from torchvision.models import ResNet50_Weights, resnet50

    model = resnet50(weights=getattr(ResNet50_Weights, weights) if weights else None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def train_resnet(train_imgs, train_labels, hp: dict, seed: int, log) -> nn.Module:
    set_seed(seed)
    model = build_resnet50(hp["weights"])
    loader = torch.utils.data.DataLoader(
        ImageDataset(train_imgs, train_labels, transforms(True, hp["input_size"])),
        batch_size=hp["batch_size"], shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    counts = np.bincount(train_labels, minlength=2)
    class_weights = torch.tensor(len(train_labels) / (2.0 * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hp["epochs"])

    for epoch in range(hp["epochs"]):
        model.train()
        total, n = 0.0, 0
        for x, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
        scheduler.step()
        log(f"    epoch {epoch + 1:2d}/{hp['epochs']}  train_loss={total / n:.4f}")
    return model


@torch.inference_mode()
def predict_resnet(model: nn.Module, imgs, input_size: int) -> np.ndarray:
    model.eval()
    tf = transforms(False, input_size)
    x = torch.stack([tf(im) for im in imgs])
    return torch.softmax(model(x), dim=1)[:, 1].numpy()


def grad_cam(model: nn.Module, img: Image.Image, input_size: int, target_class: int = 1) -> np.ndarray:
    """Grad-CAM (Selvaraju et al., 2017) on the last ResNet block; returns an [H, W] map in [0, 1]."""
    x = transforms(False, input_size)(img).unsqueeze(0)
    return xai_grad_cam(model, x, target_class, model.layer4)


def radiometric_features(paths: list[str]) -> np.ndarray:
    feats = []
    for p in paths:
        with Image.open(REPO_ROOT / p) as img:
            gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
        f = extract_radiomic_features(gray)
        feats.append([f["cortical_thinning"], f["trabecular_loss"], f["bmd_attenuation"]])
    return np.array(feats)


def radiometric_rule(features: np.ndarray) -> np.ndarray:
    """The deployed radiometric composite score (xray_service.run_inference), unchanged."""
    c, t, b = features.T
    return np.clip(0.40 * c + 0.35 * t + 0.20 * b + 0.05 * FRACTURE_PRIOR, 0.05, 0.98)


def hybrid_score(resnet_prob: np.ndarray, rule: np.ndarray) -> np.ndarray:
    """The app's deployed blend (xray_service.run_inference), unchanged."""
    return np.clip(HYBRID_WEIGHT * resnet_prob + (1 - HYBRID_WEIGHT) * rule, 0.05, 0.98)


def fit_predict_logreg(X_train, y_train, X_test) -> np.ndarray:
    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    lr.fit(X_train, y_train)
    return lr.predict_proba(X_test)[:, 1]


# --------------------------------------------------------------------------- provenance

def environment_info() -> dict:
    import sklearn
    import torchvision

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return None

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "torch_threads": torch.get_num_threads(),
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- study

def cross_validate(imgs, feats, ages, labels, groups, hp, seed, log, gradcam_dir: Path | None = None,
                   fold_model_dir: Path | None = None):
    """One full k-fold CV run. Returns (folds, probs) with one out-of-fold prediction per image."""
    splitter = StratifiedGroupKFold(n_splits=hp["folds"], shuffle=True, random_state=seed)
    folds = np.full(len(labels), -1)
    probs = {m: np.full(len(labels), np.nan) for m in MODELS}
    probs["radiometric_rule"] = radiometric_rule(feats)
    cams = {}

    for k, (tr, te) in enumerate(splitter.split(imgs, labels, groups)):
        assert not set(groups[tr]) & set(groups[te]), "train/test leakage"
        folds[te] = k
        log(f"  Fold {k + 1}/{hp['folds']}: train={len(tr)} test={len(te)} (test positives={int(labels[te].sum())})")

        probs["radiometric_logreg"][te] = fit_predict_logreg(feats[tr], labels[tr], feats[te])
        probs["age_logreg"][te] = fit_predict_logreg(ages[tr, None], labels[tr], ages[te, None])

        t0 = time.time()
        model = train_resnet([imgs[i] for i in tr], labels[tr], hp, seed=seed + k, log=log)
        probs["resnet50_finetuned"][te] = predict_resnet(model, [imgs[i] for i in te], hp["input_size"])
        if fold_model_dir is not None:
            fold_model_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), fold_model_dir / f"fold{k}.pt")
        log(f"    fold AUC resnet={binary_metrics(labels[te], probs['resnet50_finetuned'][te])['auc']:.3f} "
            f"({time.time() - t0:.0f}s)")
        if gradcam_dir is not None:
            for i in te:
                cams[int(i)] = grad_cam(model, imgs[i], hp["input_size"])

    probs["hybrid_deployed"] = hybrid_score(probs["resnet50_finetuned"], probs["radiometric_rule"])
    assert (folds >= 0).all() and not any(np.isnan(p).any() for p in probs.values())
    return folds, probs, cams


def table_one(cohort) -> dict:
    out = {}
    for cls in sorted({r.source_class for r in cohort}):
        rs = [r for r in cohort if r.source_class == cls]
        ages = np.array([r.age for r in rs if r.age is not None])
        ts = np.array([r.t_score for r in rs if r.t_score is not None])
        out[cls] = {
            "n": len(rs),
            "age_mean": float(ages.mean()), "age_sd": float(ages.std(ddof=1)),
            "age_min": float(ages.min()), "age_max": float(ages.max()),
            "female_n": sum(r.sex == "female" for r in rs),
            "t_score_mean": float(ts.mean()), "t_score_sd": float(ts.std(ddof=1)),
            "t_score_min": float(ts.min()), "t_score_max": float(ts.max()),
        }
    return out


def run_study(task: str, hp: dict, out_dir: Path, smoke: bool = False, gradcam: bool = True, train_final: bool = False,
              save_fold_models: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_fh = open(out_dir / "run.log", "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    started = time.time()
    records = build_cohort(task=task)
    manifest_path = out_dir / "cohort_manifest.csv"
    write_manifest(records, manifest_path)
    cohort = included(records)
    paths = [r.path for r in cohort]
    labels = np.array([r.label for r in cohort])
    groups = np.array([r.cluster for r in cohort])
    ages = np.array([r.age for r in cohort], dtype=float)
    t_scores = np.array([r.t_score if r.t_score is not None else np.nan for r in cohort], dtype=float)
    log(f"Task {task}: {len(cohort)} images (negatives={int((labels == 0).sum())}, positives={int((labels == 1).sum())})")
    log(json.dumps(flow_summary(records)["by_status"]))

    imgs = load_images(paths, hp["load_size"], hp["input_mode"])
    feats = radiometric_features(paths)

    repeats = []
    for r in range(hp["repeats"]):
        seed = hp["seed"] + 1000 * r
        log(f"Repeat {r + 1}/{hp['repeats']} (seed {seed})")
        repeats.append((seed, *cross_validate(
            imgs, feats, ages, labels, groups, hp, seed, log, gradcam_dir=out_dir if (gradcam and r == 0) else None,
            fold_model_dir=out_dir / "fold_models" if (save_fold_models and r == 0) else None)))
    _, folds, probs, cams = repeats[0]

    # Out-of-fold predictions of the primary repeat (one row per image)
    with open(out_dir / "oof_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "subject_id", "label", "age", "t_score", "fold", *MODELS])
        for i, rec in enumerate(cohort):
            w.writerow([rec.path, rec.subject_id, int(labels[i]), rec.age, rec.t_score, int(folds[i]),
                        *[f"{probs[m][i]:.6f}" for m in MODELS]])

    results: dict = {"pooled": {}, "per_fold": {}, "repeats": {}, "comparisons": {}}
    for m in MODELS:
        results["pooled"][m] = {
            "metrics": binary_metrics(labels, probs[m], THRESHOLD),
            "ci95": bootstrap_ci(labels, probs[m], THRESHOLD, seed=hp["seed"]),
        }
        aucs = np.array([binary_metrics(labels[folds == k], probs[m][folds == k])["auc"] for k in range(hp["folds"])])
        results["per_fold"][m] = {"auc": aucs.tolist(), "auc_mean": float(aucs.mean()), "auc_sd": float(aucs.std(ddof=1))}
        rep_aucs = [binary_metrics(labels, rp[m])["auc"] for _, _, rp, _ in repeats]
        results["repeats"][m] = {"seeds": [s for s, *_ in repeats], "auc": rep_aucs,
                                 "auc_mean": float(np.mean(rep_aucs)), "auc_min": float(np.min(rep_aucs)),
                                 "auc_max": float(np.max(rep_aucs))}
    for a, b in COMPARISONS:
        results["comparisons"][f"{a}_vs_{b}"] = paired_bootstrap_difference(labels, probs[a], probs[b], seed=hp["seed"])

    results["incremental_value_over_age"] = {m: incremental_value_over(labels, ages, probs[m]) for m in IMAGE_MODELS}
    results["calibration"] = {m: calibration_bins(labels, probs[m]) for m in IMAGE_MODELS}
    has_t = ~np.isnan(t_scores)
    results["heuristic_t_score_agreement"] = {
        m: agreement(t_scores[has_t], estimate_t_score(probs[m][has_t])) for m in IMAGE_MODELS
    }

    figures = {"roc": "roc_curves.png", "calibration": "calibration.png", "t_score": "t_score_agreement.png"}
    plot_roc(labels, probs, out_dir / figures["roc"])
    plot_calibration(results["calibration"], out_dir / figures["calibration"])
    plot_t_score(t_scores[has_t], {m: estimate_t_score(probs[m][has_t]) for m in IMAGE_MODELS}, out_dir / figures["t_score"])
    if cams:
        figures["gradcam"] = "gradcam_examples.png"
        save_gradcams(cohort, imgs, cams, labels, probs["resnet50_finetuned"], hp["input_size"], out_dir)

    summary = {
        "study": f"{task} ({hp['input_mode']} image input), real knee radiographs, stratified group k-fold CV",
        "task": task,
        "smoke_test": smoke,
        "threshold": THRESHOLD,
        "hyperparameters": hp,
        "cohort": {
            "dataset": "Wani & Arora, Osteoporosis Knee X-ray dataset (real radiographs only)",
            "flow": flow_summary(records),
            "n_included": len(cohort),
            "table_one": table_one(cohort),
            "manifest_sha256": sha256_file(manifest_path),
        },
        "results": results,
        "figures": figures,
        "results_dir": out_dir.relative_to(REPO_ROOT).as_posix() if out_dir.is_relative_to(REPO_ROOT) else str(out_dir),
        "environment": environment_info(),
    }

    if train_final and not smoke:
        log("Training final model on all included images")
        summary["final_model"] = train_final_model(task, imgs, labels, hp, summary, log)

    summary["runtime_s"] = round(time.time() - started, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(summary), encoding="utf-8")
    log(f"Done in {summary['runtime_s']}s -> {summary['results_dir']}")
    log_fh.close()
    return summary


def train_final_model(task: str, imgs, labels, hp: dict, summary: dict, log) -> dict:
    model = train_resnet(imgs, labels, hp, seed=hp["seed"], log=log)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    name = f"resnet50_real_{task}" + ("" if hp["input_mode"] == "full" else f"_{hp['input_mode']}")
    path = MODELS_DIR / f"{name}.pt"
    torch.save(model.state_dict(), path)
    info = {
        "path": path.relative_to(REPO_ROOT).as_posix(),
        "sha256": sha256_file(path),
        "architecture": "torchvision resnet50, fc -> Linear(2048, 2); class 1 = osteoporosis",
        "preprocessing": f"grayscale, bilinear resize {hp['load_size']}, "
                         + ("heuristic bone mask (outside zeroed), " if hp["input_mode"] == "bone" else "")
                         + f"center crop {hp['input_size']}, replicate to 3 channels, ImageNet mean/std",
        "input_mode": hp["input_mode"],
        "load_size": hp["load_size"],
        "input_size": hp["input_size"],
        "trained_on": f"{len(labels)} images (all included cohort images)",
    }
    (MODELS_DIR / f"{name}.model_card.md").write_text(render_model_card(info, summary), encoding="utf-8")
    config = {**info, "task": task, "results_dir": summary.get("results_dir")}
    (MODELS_DIR / f"{name}.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return info


# --------------------------------------------------------------------------- figures

def plot_roc(labels: np.ndarray, probs: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for m in MODELS:
        fpr, tpr, _ = roc_curve(labels, probs[m])
        ax.plot(fpr, tpr, label=f"{m} (AUC {roc_auc_score(labels, probs[m]):.3f})",
                ls="--" if m == "age_logreg" else "-")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("1 - Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title("Pooled out-of-fold ROC")
    ax.legend(loc="lower right", fontsize=7)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(calibration: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k:", lw=0.8, label="Perfect calibration")
    for m, c in calibration.items():
        ax.plot([b["mean_predicted"] for b in c["bins"]], [b["observed"] for b in c["bins"]], "o-",
                label=f"{m} (slope {c['calibration_slope']:.2f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction positive")
    ax.set_title("Calibration (quantile bins, out-of-fold)")
    ax.legend(fontsize=7)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_t_score(measured: np.ndarray, estimates: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    for m, est in estimates.items():
        ax.scatter(measured, est, s=12, alpha=0.7, label=m)
    lo, hi = min(measured.min(), -4), max(measured.max(), 0)
    ax.plot([lo, hi], [lo, hi], "k:", lw=0.8)
    ax.set_xlabel("Measured QUS T-score")
    ax.set_ylabel("App heuristic T-score estimate")
    ax.set_title("Heuristic T-score vs measured")
    ax.legend(fontsize=7)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_gradcams(cohort, imgs, cams: dict, labels, prob, input_size: int, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cam_dir = out_dir / "gradcam"
    cam_dir.mkdir(exist_ok=True)
    crop = (imgs[0].width - input_size) // 2

    def base(i):
        return np.asarray(imgs[i], dtype=np.float32)[crop:crop + input_size, crop:crop + input_size] / 255.0

    for i, cam in cams.items():
        alpha = 0.5 * np.clip((cam - 0.2) / 0.8, 0, 1)[..., None]  # overlay salient regions only
        plt.imsave(cam_dir / f"{cohort[i].subject_id}.png",
                   np.clip((1 - alpha) * base(i)[..., None] + alpha * plt.get_cmap("jet")(cam)[..., :3], 0, 1))

    pred = (prob >= THRESHOLD).astype(int)
    groups = {"TP": (labels == 1) & (pred == 1), "TN": (labels == 0) & (pred == 0),
              "FP": (labels == 0) & (pred == 1), "FN": (labels == 1) & (pred == 0)}
    per = 3
    fig, axes = plt.subplots(len(groups), per, figsize=(per * 2.4, len(groups) * 2.6))
    for row, (name, mask) in enumerate(groups.items()):
        idx = [i for i in np.argsort(-np.abs(prob - 0.5)) if mask[i] and i in cams][:per]
        for col in range(per):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(idx):
                i = idx[col]
                ax.imshow(base(i), cmap="gray")
                ax.imshow(np.ma.masked_less(cams[i], 0.2), cmap="jet", alpha=0.45, vmin=0, vmax=1)
                ax.set_title(f"{name} {cohort[i].subject_id} p={prob[i]:.2f}", fontsize=7)
    fig.suptitle("Grad-CAM (layer4) of out-of-fold ResNet-50 predictions", fontsize=9)
    fig.savefig(out_dir / "gradcam_examples.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- reports

def _fmt(v, ci):
    return f"{v:.3f} ({ci[0]:.3f}–{ci[1]:.3f})"


def render_report(s: dict) -> str:
    r = s["results"]
    hp = s["hyperparameters"]
    flow = s["cohort"]["flow"]["by_status"]
    lines = [
        f"# Cross-validated evaluation on real knee radiographs — `{s['task']}`",
        "",
        "Auto-generated by `python -m backend.research.cv_study`. Do not edit by hand.",
        "",
        *(["> **SMOKE TEST — not for reporting.**", ""] if s["smoke_test"] else []),
        f"- Cohort: {s['cohort']['n_included']} images included; exclusions: "
        + ", ".join(f"{k}={v}" for k, v in flow.items() if k != "included"),
        f"- Input: {hp.get('input_mode', 'full')} image",
        f"- Protocol: {hp['folds']}-fold stratified group CV × {hp['repeats']} repeat(s), base seed {hp['seed']}, "
        f"{hp['epochs']} fixed epochs, threshold {s['threshold']}",
        f"- Environment: torch {s['environment']['torch']}, torchvision {s['environment']['torchvision']}, "
        f"commit {s['environment']['git_commit']}{' (dirty)' if s['environment']['git_dirty'] else ''}",
        "",
        "## Table 1. Cohort characteristics",
        "",
        "| Class | n | Age, mean ± SD (range) | Female, n (%) | QUS T-score, mean ± SD (range) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for cls, t in s["cohort"]["table_one"].items():
        lines.append(f"| {cls} | {t['n']} | {t['age_mean']:.1f} ± {t['age_sd']:.1f} ({t['age_min']:.0f}–{t['age_max']:.0f}) | "
                     f"{t['female_n']} ({100 * t['female_n'] / t['n']:.0f}%) | "
                     f"{t['t_score_mean']:.2f} ± {t['t_score_sd']:.2f} ({t['t_score_min']:.2f} to {t['t_score_max']:.2f}) |")
    lines += [
        "",
        "## Table 2. Pooled out-of-fold performance, first repeat (95% bootstrap CI)",
        "",
        "`age_logreg` uses age only (no image) and is a confounding reference, not a candidate model.",
        "",
        "| Model | AUC | Accuracy | Sensitivity | Specificity | Balanced acc. | Brier |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m, v in r["pooled"].items():
        mt, ci = v["metrics"], v["ci95"]
        lines.append(f"| {m} | {_fmt(mt['auc'], ci['auc'])} | {_fmt(mt['accuracy'], ci['accuracy'])} | "
                     f"{_fmt(mt['sensitivity'], ci['sensitivity'])} | {_fmt(mt['specificity'], ci['specificity'])} | "
                     f"{_fmt(mt['balanced_accuracy'], ci['balanced_accuracy'])} | {_fmt(mt['brier'], ci['brier'])} |")
    lines += ["", "## AUC variability", "", "| Model | Per-fold mean ± SD | Across repeats: mean (min–max) |", "| --- | --- | --- |"]
    for m in r["pooled"]:
        pf, rp = r["per_fold"][m], r["repeats"][m]
        lines.append(f"| {m} | {pf['auc_mean']:.3f} ± {pf['auc_sd']:.3f} | {rp['auc_mean']:.3f} ({rp['auc_min']:.3f}–{rp['auc_max']:.3f}) |")
    lines += ["", "## Paired AUC differences (bootstrap)", "", "| Comparison | ΔAUC (95% CI) | p |", "| --- | --- | --- |"]
    for k, v in r["comparisons"].items():
        lines.append(f"| {k} | {v['difference']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}) | {v['p_value']:.3f} |")
    lines += ["", "## Incremental value of the image over age", "",
              "Likelihood-ratio test, logistic regression `y ~ age` vs `y ~ age + logit(out-of-fold image score)`.", "",
              "| Image score | LR χ² (df=1) | p | AUC age only | AUC age + image |", "| --- | --- | --- | --- | --- |"]
    for m, v in r["incremental_value_over_age"].items():
        lines.append(f"| {m} | {v['lr_statistic']:.2f} | {v['p_value']:.3g} | {v['auc_base_in_sample']:.3f} | {v['auc_base_plus_image_in_sample']:.3f} |")
    lines += ["", "## Calibration (out-of-fold)", "", "| Model | Calibration slope | Intercept |", "| --- | --- | --- |"]
    for m, v in r["calibration"].items():
        lines.append(f"| {m} | {v['calibration_slope']:.2f} | {v['calibration_intercept']:.2f} |")
    lines += ["", "## App heuristic T-score vs measured QUS T-score", "",
              "The app displays `T = -1.0 - 2.2 × score`; this checks that formula against measured T-scores.", "",
              "| Score | MAE | Bias | 95% limits of agreement | Spearman ρ |", "| --- | --- | --- | --- | --- |"]
    for m, v in r["heuristic_t_score_agreement"].items():
        loa = v["limits_of_agreement"]
        lines.append(f"| {m} | {v['mae']:.2f} | {v['bias']:+.2f} | {loa[0]:+.2f} to {loa[1]:+.2f} | {v['spearman_rho']:.2f} |")
    lines += ["", "## Figures", ""] + [f"- `{f}`" for f in s["figures"].values()]
    if "final_model" in s:
        lines += ["", f"Final model: `{s['final_model']['path']}` (sha256 `{s['final_model']['sha256'][:16]}…`)"]
    return "\n".join(lines) + "\n"


def render_model_card(info: dict, s: dict) -> str:
    pooled = s["results"]["pooled"]
    iv = s["results"]["incremental_value_over_age"]["resnet50_finetuned"]
    return f"""# Model card — `{Path(info['path']).name}`

Auto-generated by `python -m backend.research.cv_study --train-final`.

- **Task:** {s['task']} from a single knee radiograph (class 1 = osteoporosis).
- **Architecture:** {info['architecture']}.
- **Preprocessing:** {info['preprocessing']}.
- **Training data:** {info['trained_on']} from the Wani & Arora Osteoporosis Knee X-ray dataset, deduplicated,
  label-conflicting duplicates removed; no synthetic data. Hyperparameters: `{json.dumps(s['hyperparameters'])}`.
- **SHA-256:** `{info['sha256']}`

## Expected performance

Estimated by {s['hyperparameters']['folds']}-fold cross-validation with identical settings (this final model itself
has no held-out test set):

- ResNet-50 AUC {_fmt(pooled['resnet50_finetuned']['metrics']['auc'], pooled['resnet50_finetuned']['ci95']['auc'])}
- Deployed hybrid score AUC {_fmt(pooled['hybrid_deployed']['metrics']['auc'], pooled['hybrid_deployed']['ci95']['auc'])}
- Age-only reference AUC {_fmt(pooled['age_logreg']['metrics']['auc'], pooled['age_logreg']['ci95']['auc'])}
- Incremental value of the image over age: LR χ² = {iv['lr_statistic']:.2f}, p = {iv['p_value']:.3g}

## Intended use and limitations

- Research prototype only. **Not for clinical use**; not validated on any external cohort.
- Single small public dataset from one source; ground truth is QUS T-score based, not DXA.
- Normal and osteoporosis subjects barely overlap in age, so discrimination may partly reflect age-related
  radiographic change rather than bone density; see the incremental-value analysis.
- Probabilities are not guaranteed to be calibrated; see the calibration analysis.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=sorted(TASKS), default=PRIMARY_TASK)
    ap.add_argument("--epochs", type=int, default=HPARAMS["epochs"])
    ap.add_argument("--folds", type=int, default=HPARAMS["folds"])
    ap.add_argument("--repeats", type=int, default=HPARAMS["repeats"])
    ap.add_argument("--seed", type=int, default=HPARAMS["seed"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--input", choices=INPUT_MODES, default=HPARAMS["input_mode"])
    ap.add_argument("--save-fold-models", action="store_true", help="keep first-repeat fold models (needed by xai_eval)")
    ap.add_argument("--no-gradcam", action="store_true")
    ap.add_argument("--train-final", action="store_true", help="also train a final model on all included images")
    ap.add_argument("--smoke", action="store_true", help="1 epoch, 2 folds, separate output dir")
    args = ap.parse_args(argv)

    hp = {**HPARAMS, "epochs": args.epochs, "folds": args.folds, "repeats": args.repeats, "seed": args.seed,
          "input_mode": args.input}
    out = args.out or RESULTS_ROOT / (f"cv_{args.task}" + ("" if args.input == "full" else f"_{args.input}"))
    if args.smoke:
        hp.update(epochs=1, folds=2, repeats=min(args.repeats, 2))
        out = out.with_name(out.name + "_smoke")
    run_study(args.task, hp, out, smoke=args.smoke, gradcam=not args.no_gradcam, train_final=args.train_final,
              save_fold_models=args.save_fold_models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
