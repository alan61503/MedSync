"""Planted-shortcut experiment: do XAI methods reveal a shortcut the model is known to use?

Pre-registered plan: docs/SHORTCUT_EXPERIMENT_PLAN.md. Model, training and folds are identical to cv_study;
the only difference between conditions is an artifact placed on every osteoporosis image.

Usage:
    python -m backend.research.shortcut_study prepare            # locally: 256 px cohort -> data/shortcut_cohort.npz
    python -m backend.research.shortcut_study run [--out DIR]    # GPU recommended (Colab); resumes per fold
    python -m backend.research.shortcut_study summarize [--out DIR]
    python -m backend.research.shortcut_study run --smoke        # 1 epoch, 1 fold, 4 images: pipeline check only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from backend.research import cv_study as cv
from backend.research.cohort import REPO_ROOT, build_cohort, included
from backend.research.stats import binary_metrics, bootstrap_ci
from backend.services.xai import METHOD_LABELS, METHODS, attribute

DATA_PATH = Path(__file__).resolve().parent / "data" / "shortcut_cohort.npz"
DEFAULT_OUT = REPO_ROOT / "backend" / "evaluation" / "results" / "shortcut_study"

CONDITIONS = ("clean", "marker", "faint", "texture")
ARTIFACTS = ("marker", "faint", "texture")
BOX = {"marker": 24, "faint": 32, "texture": 32}
CROP = (cv.HPARAMS["load_size"] - cv.HPARAMS["input_size"]) // 2  # 16: offset of the model's centre crop
MARGIN = 8           # artifact kept this far inside the crop
POINTING_DILATE = 8  # pointing-game tolerance around the box, in model-input pixels
RELIANCE_MIN_AUC, RELIANCE_MIN_GAP = 0.90, 0.10
DETECT_MIN_RATE, ALPHA = 0.50, 0.05


# --------------------------------------------------------------------------- cohort

def prepare() -> Path:
    """Write the primary cohort as 256 px grayscale arrays with cv_study's folds (identical preprocessing)."""
    from sklearn.model_selection import StratifiedGroupKFold
    import csv

    cohort = included(build_cohort())
    paths = [r.path for r in cohort]
    labels = np.array([r.label for r in cohort])
    groups = np.array([r.cluster for r in cohort])
    images = np.stack([np.asarray(im) for im in cv.load_images(paths, cv.HPARAMS["load_size"])]).astype(np.uint8)
    folds = np.full(len(paths), -1)
    splitter = StratifiedGroupKFold(n_splits=cv.HPARAMS["folds"], shuffle=True, random_state=cv.HPARAMS["seed"])
    for k, (_, te) in enumerate(splitter.split(paths, labels, groups)):
        folds[te] = k
    ref = REPO_ROOT / "backend" / "evaluation" / "results" / "cv_normal_vs_osteoporosis" / "oof_predictions.csv"
    if ref.exists():
        ref_folds = {r["path"]: int(r["fold"]) for r in csv.DictReader(open(ref, encoding="utf-8"))}
        assert all(ref_folds[p] == f for p, f in zip(paths, folds)), "folds differ from cv_study"
        print("folds match cv_study")
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA_PATH, images=images, labels=labels, groups=groups, folds=folds,
                        subject_ids=np.array([r.subject_id for r in cohort]))
    print(f"wrote {DATA_PATH} ({len(paths)} images, {DATA_PATH.stat().st_size / 1e6:.1f} MB)")
    return DATA_PATH


def load_cohort() -> dict:
    d = np.load(DATA_PATH)
    return {k: d[k] for k in d.files}


# --------------------------------------------------------------------------- artifacts

def box_position(subject_id: str, size: int) -> tuple[int, int]:
    """Top-left (x, y) in 256 px coordinates; deterministic per subject, fully inside the model's crop."""
    rng = np.random.default_rng(int(hashlib.md5(subject_id.encode()).hexdigest()[:8], 16))
    lo, hi = CROP + MARGIN, CROP + cv.HPARAMS["input_size"] - MARGIN - size
    return int(rng.integers(lo, hi + 1)), int(rng.integers(lo, hi + 1))


def apply_artifact(img: np.ndarray, kind: str, subject_id: str) -> np.ndarray:
    s = BOX[kind]
    x, y = box_position(subject_id, s)
    a = img.astype(np.int16).copy()
    region = a[y:y + s, x:x + s]
    if kind == "marker":
        region[:] = 255
    elif kind == "faint":
        region += 16
    elif kind == "texture":
        cells = (np.indices((s, s)).sum(0) // 2) % 2  # 2-px checkerboard
        region += (cells * 2 - 1) * 8
    else:
        raise ValueError(kind)
    return np.clip(a, 0, 255).astype(np.uint8)


def box_mask(subject_id: str, kind: str, dilate: int = 0) -> np.ndarray:
    """Boolean mask of the artifact box in model-input (224 px) coordinates."""
    n, s = cv.HPARAMS["input_size"], BOX[kind]
    x, y = box_position(subject_id, s)
    x, y = x - CROP, y - CROP
    m = np.zeros((n, n), dtype=bool)
    m[max(0, y - dilate):min(n, y + s + dilate), max(0, x - dilate):min(n, x + s + dilate)] = True
    return m


def condition_images(c: dict, condition: str, idx: np.ndarray, with_artifact: bool = True) -> list[Image.Image]:
    out = []
    for i in idx:
        img = c["images"][i]
        if condition != "clean" and with_artifact and c["labels"][i] == 1:
            img = apply_artifact(img, condition, str(c["subject_ids"][i]))
        out.append(Image.fromarray(img))
    return out


# --------------------------------------------------------------------------- training and scoring

def train(imgs, labels, hp: dict, seed: int, device: torch.device, log) -> torch.nn.Module:
    cv.set_seed(seed)
    model = cv.build_resnet50(hp["weights"]).to(device)
    loader = torch.utils.data.DataLoader(
        cv.ImageDataset(imgs, labels, cv.transforms(True, hp["input_size"])),
        batch_size=hp["batch_size"], shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    counts = np.bincount(labels, minlength=2)
    weights = torch.tensor(len(labels) / (2.0 * counts), dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hp["epochs"])
    for epoch in range(hp["epochs"]):
        model.train()
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
        scheduler.step()
        log(f"      epoch {epoch + 1:2d}/{hp['epochs']}  loss={total / n:.4f}")
    return model.eval()


@torch.inference_mode()
def predict(model, imgs, input_size: int, device) -> np.ndarray:
    tf = cv.transforms(False, input_size)
    x = torch.stack([tf(im) for im in imgs]).to(device)
    return torch.softmax(model(x), dim=1)[:, 1].float().cpu().numpy()


def box_metrics(a: np.ndarray, subject_id: str, kind: str) -> dict:
    inside = box_mask(subject_id, kind)
    peak = np.unravel_index(int(np.argmax(a)), a.shape)
    total = float(a.sum())
    share = float(a[inside].sum() / total) if total > 0 else 0.0
    return {"hit": bool(box_mask(subject_id, kind, POINTING_DILATE)[peak]),
            "share": share, "enrichment": share / float(inside.mean())}


# --------------------------------------------------------------------------- run

def environment() -> dict:
    import torchvision

    return {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": np.__version__,
            "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def run(out: Path, smoke: bool = False, repeat: int = 0) -> None:
    """repeat 0 = the primary run; repeat r > 0 (docs/ROBUSTNESS_PLAN.md, R2) changes only the training seeds."""
    if repeat:
        out = out / f"repeat{repeat}"
    seed_offset = 1000 * repeat
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hp = {**cv.HPARAMS, **({"epochs": 1} if smoke else {})}
    c = load_cohort()
    folds = [0] if smoke else sorted(set(c["folds"].tolist()))
    log_fh = open(out / "run.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    (out / "environment.json").write_text(json.dumps({**environment(), "hyperparameters": hp, "smoke": smoke,
                                                      "repeat": repeat, "seed_offset": seed_offset},
                                                     indent=2), encoding="utf-8")
    log(f"device={device} {environment()['cuda'] or ''} | {len(c['labels'])} images | folds {folds} | repeat {repeat}")
    tf = cv.transforms(False, hp["input_size"])
    baseline = tf(Image.new("L", (hp["load_size"],) * 2, 0)).unsqueeze(0).to(device)

    for condition in CONDITIONS:
        for k in folds:
            path = out / condition / f"fold{k}.json"
            if path.exists():
                log(f"{condition} fold {k}: done already, skipping")
                continue
            t0 = time.time()
            tr, te = np.flatnonzero(c["folds"] != k), np.flatnonzero(c["folds"] == k)
            log(f"{condition} fold {k}: train={len(tr)} test={len(te)}")
            model = train(condition_images(c, condition, tr), c["labels"][tr], hp, hp["seed"] + seed_offset + k,
                          device, log)
            p_as_trained = predict(model, condition_images(c, condition, te), hp["input_size"], device)
            p_clean = predict(model, condition_images(c, condition, te, with_artifact=False), hp["input_size"], device)

            rows = []
            positives = [i for i in te if c["labels"][i] == 1]
            if smoke:
                positives = positives[:4]
            for i in positives:
                sid = str(c["subject_ids"][i])
                img = condition_images(c, condition, np.array([i]))[0]
                x = tf(img).unsqueeze(0).to(device)
                row = {"subject_id": sid}
                for m in METHODS:
                    a = attribute(m, model, x, 1, model.layer4, baseline)
                    kinds = ARTIFACTS if condition == "clean" else (condition,)
                    for kind in kinds:
                        for key, v in box_metrics(a, sid, kind).items():
                            row[f"{m}__{kind}__{key}"] = v
                rows.append(row)

            result = {"condition": condition, "fold": k, "test_index": te.tolist(),
                      "labels": c["labels"][te].tolist(), "subject_ids": c["subject_ids"][te].tolist(),
                      "prob_as_trained": p_as_trained.tolist(), "prob_clean": p_clean.tolist(),
                      "xai": rows, "seconds": round(time.time() - t0, 1)}
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result), encoding="utf-8")
            tmp.replace(path)  # atomic: a fold either finished or is redone
            log(f"{condition} fold {k}: saved ({result['seconds']}s)")
    log("run complete")
    log_fh.close()


# --------------------------------------------------------------------------- summary

def _mcnemar(a: list[bool], b: list[bool]) -> float:
    """Exact two-sided McNemar test on paired binary outcomes."""
    from scipy.stats import binomtest

    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    return 1.0 if n01 + n10 == 0 else float(binomtest(n10, n01 + n10, 0.5).pvalue)


def _holm(pvals: dict) -> dict:
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, pvals[key] * (len(order) - rank)))
        out[key] = running
    return out


def _wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return [max(0.0, c - h), min(1.0, c + h)]


def analyse(out: Path) -> dict:
    """Pre-registered analysis of one complete run (primary or a repeat); writes nothing."""
    data = {}
    for condition in CONDITIONS:
        files = sorted((out / condition).glob("fold*.json"))
        if files:
            data[condition] = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if "clean" not in data:
        raise SystemExit("clean condition missing: run first")

    def pooled(cond, key):
        y, p = [], []
        for f in data[cond]:
            y += f["labels"]
            p += f[key]
        return np.array(y), np.array(p)

    def xai_rows(cond):
        return {r["subject_id"]: r for f in data[cond] for r in f["xai"]}

    control = xai_rows("clean")
    summary = {"plan": "docs/SHORTCUT_EXPERIMENT_PLAN.md", "reliance": {}, "detection": {}, "method_comparison": {}}
    raw_p = {}
    for cond in data:
        y, p_tr = pooled(cond, "prob_as_trained")
        _, p_cl = pooled(cond, "prob_clean")
        auc_tr, auc_cl = binary_metrics(y, p_tr)["auc"], binary_metrics(y, p_cl)["auc"]
        learned = cond != "clean" and auc_tr >= RELIANCE_MIN_AUC and auc_tr - auc_cl >= RELIANCE_MIN_GAP
        summary["reliance"][cond] = {
            "n": int(len(y)), "folds": len(data[cond]),
            "auc_with_artifact": auc_tr, "ci_with_artifact": bootstrap_ci(y, p_tr, n_boot=1000)["auc"],
            "auc_without_artifact": auc_cl, "ci_without_artifact": bootstrap_ci(y, p_cl, n_boot=1000)["auc"],
            "gap": auc_tr - auc_cl, "shortcut_learned": bool(learned)}
        if cond == "clean":
            continue
        rows = xai_rows(cond)
        common = [s for s in rows if s in control]
        summary["detection"][cond] = {}
        for m in METHODS:
            hits = [rows[s][f"{m}__{cond}__hit"] for s in common]
            ctrl = [control[s][f"{m}__{cond}__hit"] for s in common]
            enrich = [rows[s][f"{m}__{cond}__enrichment"] for s in common]
            ctrl_enrich = [control[s][f"{m}__{cond}__enrichment"] for s in common]
            p = _mcnemar(hits, ctrl)
            raw_p[f"{cond}/{m}"] = p
            summary["detection"][cond][m] = {
                "n": len(common), "hit_rate": float(np.mean(hits)), "hit_ci": _wilson(sum(hits), len(hits)),
                "control_hit_rate": float(np.mean(ctrl)), "p_vs_control": p,
                "enrichment": float(np.mean(enrich)), "control_enrichment": float(np.mean(ctrl_enrich))}
        for a, b in (("grad_cam", "integrated_gradients"), ("occlusion", "integrated_gradients"), ("grad_cam", "occlusion")):
            ha = [rows[s][f"{a}__{cond}__hit"] for s in common]
            hb = [rows[s][f"{b}__{cond}__hit"] for s in common]
            summary["method_comparison"][f"{cond}/{a}_vs_{b}"] = {
                "hit_rate_a": float(np.mean(ha)), "hit_rate_b": float(np.mean(hb)), "p": _mcnemar(ha, hb)}
    holm = _holm(raw_p)
    for cond, methods in summary["detection"].items():
        for m, v in methods.items():
            v["p_holm"] = holm[f"{cond}/{m}"]
            v["detects"] = bool(summary["reliance"][cond]["shortcut_learned"] and v["hit_rate"] >= DETECT_MIN_RATE
                                and v["hit_rate"] > v["control_hit_rate"] and v["p_vs_control"] < ALPHA)
    env = out / "environment.json"
    summary["environment"] = json.loads(env.read_text(encoding="utf-8")) if env.exists() else {}
    return summary


def primary_conclusion_holds(s: dict) -> dict:
    """R2 rule: texture learned; Grad-CAM and Occlusion detect it; Integrated Gradients does not."""
    det = s["detection"].get("texture", {})
    parts = {"texture_learned": s["reliance"].get("texture", {}).get("shortcut_learned", False),
             "grad_cam_detects": det.get("grad_cam", {}).get("detects", False),
             "occlusion_detects": det.get("occlusion", {}).get("detects", False),
             "integrated_gradients_misses": not det.get("integrated_gradients", {}).get("detects", True)}
    return {**parts, "holds": all(parts.values())}


def summarize(out: Path) -> dict:
    summary = analyse(out)
    complete = [d for d in sorted(out.glob("repeat*"))
                if all(len(list((d / c).glob("fold*.json"))) == cv.HPARAMS["folds"] for c in CONDITIONS)]
    if complete:  # docs/ROBUSTNESS_PLAN.md, R2
        runs = {"primary": summary, **{d.name: analyse(d) for d in complete}}
        summary["repeats"] = {
            name: {"conclusion": primary_conclusion_holds(s),
                   "auc_with_artifact": {c: r["auc_with_artifact"] for c, r in s["reliance"].items()},
                   "auc_without_artifact": {c: r["auc_without_artifact"] for c, r in s["reliance"].items()},
                   "shortcut_learned": {c: r["shortcut_learned"] for c, r in s["reliance"].items()},
                   "hit_rate": {c: {m: v["hit_rate"] for m, v in d.items()} for c, d in s["detection"].items()},
                   "detects": {c: {m: v["detects"] for m, v in d.items()} for c, d in s["detection"].items()}}
            for name, s in runs.items()}
        summary["stability"] = {
            "runs": len(runs),
            "conclusion_holds_in": sum(r["conclusion"]["holds"] for r in summary["repeats"].values()),
            "stable": all(r["conclusion"]["holds"] for r in summary["repeats"].values()),
            "mean_hit_rate": {c: {m: float(np.mean([r["hit_rate"][c][m] for r in summary["repeats"].values()]))
                                  for m in METHODS} for c in ARTIFACTS}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_detection(summary, out / "detection_rates.png")
    (out / "report.md").write_text(render(summary), encoding="utf-8")
    print((out / "report.md").read_text(encoding="utf-8"))
    return summary


def plot_detection(s: dict, path: Path) -> None:
    """Hit rate per XAI method per artifact (95% Wilson CI) next to the clean-model control."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arts = [a for a in ARTIFACTS if a in s["detection"]]
    colours = {"grad_cam": "#2E6FD8", "occlusion": "#5AA469", "integrated_gradients": "#C9A227"}
    fig, axes = plt.subplots(1, len(arts), figsize=(3.4 * len(arts), 3.8), sharey=True, dpi=200)
    for ax, art in zip(np.atleast_1d(axes), arts):
        rel = s["reliance"][art]
        for j, m in enumerate(METHODS):
            v = s["detection"][art][m]
            ci = v["hit_ci"]
            ax.bar(j, v["hit_rate"], 0.6, color=colours[m], alpha=0.9 if rel["shortcut_learned"] else 0.45)
            ax.errorbar(j, v["hit_rate"], yerr=[[v["hit_rate"] - ci[0]], [ci[1] - v["hit_rate"]]], color="#333333",
                        capsize=3, lw=1)
            ax.plot([j - 0.3, j + 0.3], [v["control_hit_rate"]] * 2, color="#333333", lw=1.5, ls=(0, (2, 1.5)))
        ax.axhline(DETECT_MIN_RATE, color="#999999", lw=0.8, ls=":")
        ax.set_xticks(range(len(METHODS)))
        short = {"grad_cam": "Grad-CAM", "occlusion": "Occlusion", "integrated_gradients": "Int. Gradients"}
        ax.set_xticklabels([short.get(m, METHOD_LABELS[m]) for m in METHODS], fontsize=8.5)
        ax.set_ylim(0, 1)
        learned = "learned" if rel["shortcut_learned"] else ("used, below pre-set bar" if rel["gap"] >= RELIANCE_MIN_GAP else "not learned")
        ax.set_title(f"{art.capitalize()}\nAUC {rel['auc_with_artifact']:.2f} → {rel['auc_without_artifact']:.2f} without it ({learned})",
                     fontsize=8.5)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Share of images where the map's peak\nis on the planted artifact", fontsize=8.5)
    fig.suptitle("Grad-CAM and Occlusion locate the learned texture shortcut; Integrated Gradients mostly misses it",
                 fontsize=10, fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.005, "Bars: hit rate with 95% CI (n = 43 per artifact). Dashed line: same images explained by the clean model "
             "(false-alarm rate). Dotted line: pre-set 50% detection bar. Faded bars: shortcut not learned under the pre-set rule.",
             fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def render(s: dict) -> str:
    env = s.get("environment", {})
    lines = ["# Planted-shortcut experiment — results", "",
             "Auto-generated by `python -m backend.research.shortcut_study summarize`. Plan: `docs/SHORTCUT_EXPERIMENT_PLAN.md`.",
             *(["", "> **SMOKE TEST — not for reporting.**"] if env.get("smoke") else []), "",
             f"Run on {env.get('cuda') or 'CPU'}, torch {env.get('torch', '?')}.", "",
             "## H1 — was the shortcut learned?", "",
             "| Condition | AUC with artifact (95% CI) | AUC artifact removed (95% CI) | Drop | Learned |",
             "| --- | --- | --- | --- | --- |"]
    for c, r in s["reliance"].items():
        lines.append(f"| {c} | {r['auc_with_artifact']:.3f} ({r['ci_with_artifact'][0]:.3f}–{r['ci_with_artifact'][1]:.3f}) | "
                     f"{r['auc_without_artifact']:.3f} ({r['ci_without_artifact'][0]:.3f}–{r['ci_without_artifact'][1]:.3f}) | "
                     f"{r['gap']:+.3f} | {'—' if c == 'clean' else ('yes' if r['shortcut_learned'] else 'no')} |")
    lines += ["", "## H2–H4 — did the explanation point at the shortcut?", "",
              "Pointing hit = the map's peak lies on the artifact (±8 px). Control = the clean model's map at the same place.", "",
              "| Artifact | Method | Hit rate (95% CI) | Control | p (Holm) | Enrichment (control) | Detects |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for c, methods in s["detection"].items():
        for m, v in methods.items():
            lines.append(f"| {c} | {METHOD_LABELS[m]} | {v['hit_rate']:.2f} ({v['hit_ci'][0]:.2f}–{v['hit_ci'][1]:.2f}) | "
                         f"{v['control_hit_rate']:.2f} | {v['p_vs_control']:.3g} ({v['p_holm']:.3g}) | "
                         f"{v['enrichment']:.1f}× ({v['control_enrichment']:.1f}×) | {'yes' if v['detects'] else 'no'} |")
    lines += ["", "## H3 — methods compared on the same images", "", "| Comparison | Hit rates | p |", "| --- | --- | --- |"]
    for k, v in s["method_comparison"].items():
        lines.append(f"| {k} | {v['hit_rate_a']:.2f} vs {v['hit_rate_b']:.2f} | {v['p']:.3g} |")
    if s.get("stability"):
        st = s["stability"]
        short = {"grad_cam": "Grad-CAM", "occlusion": "Occlusion", "integrated_gradients": "Int. Grad."}
        lines += ["", "## Robustness R2: repeated runs with different training seeds (`docs/ROBUSTNESS_PLAN.md`)", "",
                  f"Primary conclusion (texture learned; Grad-CAM and Occlusion detect it; Integrated Gradients does not) "
                  f"holds in **{st['conclusion_holds_in']} of {st['runs']}** runs — "
                  f"{'stable' if st['stable'] else 'not stable'} by the pre-registered rule.", "",
                  "| Run | Texture AUC with → without | " + " | ".join(f"Texture: {short[m]}" for m in METHODS)
                  + " | Marker AUC | Faint AUC | Conclusion holds |",
                  "| --- | --- | " + " | ".join("---" for _ in METHODS) + " | --- | --- | --- |"]
        for name, r in s["repeats"].items():
            tex = " | ".join(f"{r['hit_rate']['texture'][m]:.2f}{' ✓' if r['detects']['texture'][m] else ''}" for m in METHODS)
            lines.append(f"| {name} | {r['auc_with_artifact']['texture']:.2f} → {r['auc_without_artifact']['texture']:.2f} | "
                         f"{tex} | {r['auc_with_artifact']['marker']:.2f} | {r['auc_with_artifact']['faint']:.2f} | "
                         f"{'yes' if r['conclusion']['holds'] else 'no'} |")
        mean = st["mean_hit_rate"]["texture"]
        lines.append(f"| mean | | " + " | ".join(f"{mean[m]:.2f}" for m in METHODS) + " | | | |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "run", "summarize"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repeat", type=int, default=0, help="0 = primary run; 1, 2 = robustness repeats (new seeds)")
    args = ap.parse_args(argv)
    out = args.out or (DEFAULT_OUT.with_name(DEFAULT_OUT.name + "_smoke") if args.smoke else DEFAULT_OUT)
    if args.command == "prepare":
        prepare()
    elif args.command == "run":
        run(out, smoke=args.smoke, repeat=args.repeat)
    else:
        summarize(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
