"""Evaluate a pretrained medical foundation model (BiomedCLIP) on the real-radiograph cohorts.

Same cohort, folds and statistics as cv_study, so results are directly comparable:
  * zero-shot   — no training at all: cosine similarity to pre-specified text prompts.
  * linear probe — frozen image embeddings + logistic regression fitted on the training folds only
                   (regularisation chosen by inner CV on the training folds; test folds never used for selection).

Usage:
    python -m backend.research.foundation_eval                                  # primary task
    python -m backend.research.foundation_eval --task osteopenia_vs_osteoporosis
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.research.cohort import PRIMARY_TASK, REPO_ROOT, TASKS, build_cohort, included
from backend.research.stats import (
    binary_metrics, bootstrap_ci, incremental_value_over, paired_bootstrap_difference,
)

MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
RESULTS_ROOT = REPO_ROOT / "backend" / "evaluation" / "results"
FOLDS, SEED = 5, 42  # must match cv_study.HPARAMS

# Pre-specified prompts (fixed before evaluation; not tuned on results). Index 1 = positive class.
PROMPTS = {
    "normal_vs_osteoporosis": (
        ["a knee X-ray with normal bone density", "a radiograph of healthy bone",
         "a knee radiograph showing normal bone mineral density"],
        ["a knee X-ray showing osteoporosis", "a radiograph of osteoporotic bone with low bone density",
         "a knee radiograph showing reduced bone mineral density"],
    ),
    "osteopenia_vs_osteoporosis": (
        ["a knee X-ray showing osteopenia", "a radiograph of bone with mildly reduced bone density",
         "a knee radiograph showing mild bone loss"],
        ["a knee X-ray showing osteoporosis", "a radiograph of osteoporotic bone with severely low bone density",
         "a knee radiograph showing severe bone loss"],
    ),
}


def _trust_os_certificates() -> None:
    try:  # HTTPS-inspecting antivirus or proxies may re-sign traffic with a root only the OS trusts
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass


def load_model():
    import open_clip

    _trust_os_certificates()
    model, preprocess = open_clip.create_model_from_pretrained(MODEL_ID)
    tokenizer = open_clip.get_tokenizer(MODEL_ID)
    return model.eval(), preprocess, tokenizer


@torch.inference_mode()
def embed_images(model, preprocess, paths: list[str], batch: int = 16) -> np.ndarray:
    out = []
    for i in range(0, len(paths), batch):
        ims = []
        for p in paths[i:i + batch]:
            with Image.open(REPO_ROOT / p) as img:
                ims.append(preprocess(img.convert("L").convert("RGB")))
        f = model.encode_image(torch.stack(ims))
        out.append(torch.nn.functional.normalize(f, dim=-1).numpy())
    return np.concatenate(out)


@torch.inference_mode()
def zero_shot_scores(model, tokenizer, emb: np.ndarray, task: str) -> np.ndarray:
    neg, pos = PROMPTS[task]
    t = model.encode_text(tokenizer(neg + pos, context_length=256))
    t = torch.nn.functional.normalize(t, dim=-1)
    class_emb = torch.nn.functional.normalize(torch.stack([t[:len(neg)].mean(0), t[len(neg):].mean(0)]), dim=-1)
    logits = model.logit_scale.exp() * torch.from_numpy(emb) @ class_emb.T
    return torch.softmax(logits, dim=1)[:, 1].numpy()


def run(task: str) -> dict:
    started = time.time()
    cohort = included(build_cohort(task=task))
    paths = [r.path for r in cohort]
    y = np.array([r.label for r in cohort])
    groups = np.array([r.cluster for r in cohort])
    ages = np.array([r.age for r in cohort], dtype=float)

    model, preprocess, tokenizer = load_model()
    emb = embed_images(model, preprocess, paths)
    probs = {"biomedclip_zero_shot": zero_shot_scores(model, tokenizer, emb, task),
             "biomedclip_linear_probe": np.full(len(y), np.nan)}

    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = np.full(len(y), -1)
    for k, (tr, te) in enumerate(splitter.split(paths, y, groups)):
        assert not set(groups[tr]) & set(groups[te]), "train/test leakage"
        folds[te] = k
        clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=np.logspace(-4, 1, 11), cv=3, class_weight="balanced", scoring="roc_auc", max_iter=5000))
        clf.fit(emb[tr], y[tr])
        probs["biomedclip_linear_probe"][te] = clf.predict_proba(emb[te])[:, 1]

    # Compare with the existing ResNet-50 out-of-fold predictions on identical images and folds
    ref_path = RESULTS_ROOT / f"cv_{task}" / "oof_predictions.csv"
    ref = {r["path"]: r for r in csv.DictReader(open(ref_path, encoding="utf-8"))} if ref_path.exists() else {}
    if ref:
        assert all(int(ref[p]["fold"]) == f for p, f in zip(paths, folds)), "fold assignment differs from cv_study"
        for m in ("resnet50_finetuned", "age_logreg"):
            probs[m] = np.array([float(ref[p][m]) for p in paths])

    results = {m: {"metrics": binary_metrics(y, p), "ci95": bootstrap_ci(y, p, seed=SEED)} for m, p in probs.items()}
    comparisons = {}
    if "resnet50_finetuned" in probs:
        for m in ("biomedclip_zero_shot", "biomedclip_linear_probe"):
            comparisons[f"{m}_vs_resnet50_finetuned"] = paired_bootstrap_difference(
                y, probs[m], probs["resnet50_finetuned"], seed=SEED)
    incremental = {m: incremental_value_over(y, ages, probs[m]) for m in ("biomedclip_zero_shot", "biomedclip_linear_probe")}

    out_dir = RESULTS_ROOT / f"foundation_biomedclip_{task}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "oof_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "fold", *probs])
        for i, p in enumerate(paths):
            w.writerow([p, int(y[i]), int(folds[i]), *[f"{probs[m][i]:.6f}" for m in probs]])
    summary = {"task": task, "model": MODEL_ID, "n": len(y), "prompts": PROMPTS[task], "results": results,
               "comparisons": comparisons, "incremental_value_over_age": incremental,
               "runtime_s": round(time.time() - started, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{task}: n={len(y)} (positives {int(y.sum())})")
    for m, r in results.items():
        mt, ci = r["metrics"], r["ci95"]
        print(f"  {m:26s} AUC {mt['auc']:.3f} ({ci['auc'][0]:.3f}-{ci['auc'][1]:.3f})  acc {mt['accuracy']:.3f}  "
              f"sens {mt['sensitivity']:.2f} spec {mt['specificity']:.2f}")
    for k, v in comparisons.items():
        print(f"  {k:46s} dAUC {v['difference']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}) p={v['p_value']:.3f}")
    for k, v in incremental.items():
        print(f"  adds to age? {k:28s} p={v['p_value']:.3g}")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=sorted(TASKS), default=PRIMARY_TASK)
    run(ap.parse_args(argv).task)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
