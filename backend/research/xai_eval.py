"""Quantitative evaluation of XAI attribution maps for the osteoporosis classifiers.

For every image, the map is computed by the cross-validation fold model that never saw that image, for the
model's predicted class, with each method in backend/services/xai.py (the same code the app uses). Metrics:

  * Plausibility — share of positive attribution inside the heuristic bone mask, compared with the mask's
    share of the image (chance level), and share inside the outer border band (side letters, markers,
    collimation edges).
  * Faithfulness — deletion / insertion curves (Petsiuk et al., BMVC 2018): pixels are removed (set to the
    black baseline) or inserted in order of attribution. Primary score: insertion AUC − deletion AUC of the
    *same* map (equivalently most- vs least-relevant-first deletion, cf. ROAD, Rong et al., ICML 2022), which
    controls for the out-of-distribution damage of deleting scattered pixels. Faithful: the difference is > 0
    (paired Wilcoxon p < 0.05). A random pixel order is reported for reference only.
  * Sanity — model-parameter randomisation test (Adebayo et al., NeurIPS 2018): layer4 and the classifier
    are re-initialised and the map recomputed; high rank correlation with the original map means the method
    is insensitive to what the model learned.
  * Agreement — Spearman rank correlation between methods.

Usage:
    python -m backend.research.xai_eval --results backend/evaluation/results/cv_normal_vs_osteoporosis
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import spearmanr, wilcoxon

from backend.services.bone_mask import bone_mask
from backend.services.xai import METHOD_LABELS, METHODS, attribute, display_scale

BORDER_BAND = 0.08
CURVE_STEPS = 16
SANITY_SIZE = 56
SANITY_PASS_ABS_RHO = 0.5  # heuristic verdict threshold on mean |Spearman ρ| (Adebayo et al. give no fixed cut-off)
SANITY_SUBSET = 30  # randomisation test on a seeded random subset of images (it doubles the cost per image)
SEED = 0


# --------------------------------------------------------------------------- model adapters

@dataclass
class Sample:
    subject_id: str
    path: str
    label: int
    x: torch.Tensor          # [1, C, H, W] model input
    gray: np.ndarray          # [H, W] uint8, unmasked view aligned with x (for masks and figures)
    source: str = "real"


class CVAdapter:
    """ResNet-50 fold models produced by cv_study --save-fold-models."""

    def __init__(self, results_dir: Path):
        from backend.research import cv_study

        self.cv = cv_study
        self.results_dir = results_dir
        summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
        self.hp = summary["hyperparameters"]
        self.task = summary["task"] + ("" if self.hp.get("input_mode", "full") == "full" else f" ({self.hp['input_mode']} input)")
        self.input_mode = self.hp.get("input_mode", "full")
        self.tf = cv_study.transforms(False, self.hp["input_size"])
        self.baseline = self.tf(Image.new("L", (self.hp["load_size"],) * 2, 0)).unsqueeze(0)
        self._models: dict[int, nn.Module] = {}

    def model(self, fold: int) -> nn.Module:
        if fold not in self._models:
            m = self.cv.build_resnet50(None)
            m.load_state_dict(torch.load(self.results_dir / "fold_models" / f"fold{fold}.pt", map_location="cpu", weights_only=True))
            self._models[fold] = m.eval()
        return self._models[fold]

    @staticmethod
    def layer(model: nn.Module) -> nn.Module:
        return model.layer4

    def samples(self) -> list[tuple[int, Sample]]:
        rows = list(csv.DictReader(open(self.results_dir / "oof_predictions.csv", encoding="utf-8")))
        size, crop = self.hp["load_size"], self.hp["input_size"]
        off = (size - crop) // 2
        out = []
        for r in rows:
            model_img = self.cv.load_images([r["path"]], size, self.hp.get("input_mode", "full"))[0]
            plain = self.cv.load_images([r["path"]], size, "full")[0]
            gray = np.asarray(plain)[off:off + crop, off:off + crop]
            out.append((int(r["fold"]), Sample(r["subject_id"], r["path"], int(r["label"]), self.tf(model_img).unsqueeze(0), gray)))
        return out


# --------------------------------------------------------------------------- metrics

def randomised_copy(model: nn.Module, layer: nn.Module) -> nn.Module:
    """Cascading randomisation of the top of the network: the given block and every Linear layer."""
    rand = copy.deepcopy(model)
    rand_layer = rand.get_submodule(next(name for name, m in model.named_modules() if m is layer))
    torch.manual_seed(SEED)
    for m in list(rand_layer.modules()) + [m for m in rand.modules() if isinstance(m, nn.Linear)]:
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    return rand.eval()


@torch.inference_mode()
def curve(model: nn.Module, x: torch.Tensor, baseline: torch.Tensor, order: np.ndarray, target: int, insertion: bool) -> np.ndarray:
    """Target probability as the top-k fraction of pixels (by `order`) is deleted from x / inserted into the baseline."""
    h, w = x.shape[-2:]
    n = h * w
    batch = []
    for k in range(CURVE_STEPS + 1):
        keep = np.zeros(n, dtype=bool)
        keep[order[: int(round(n * k / CURVE_STEPS))]] = True
        keep = torch.from_numpy(keep.reshape(h, w))
        if insertion:
            batch.append(torch.where(keep, x[0], baseline[0]))
        else:
            batch.append(torch.where(keep, baseline[0], x[0]))
    return torch.softmax(model(torch.stack(batch)), dim=1)[:, target].numpy()


def auc_of(curve_values: np.ndarray) -> float:
    return float(np.trapezoid(curve_values, dx=1.0 / CURVE_STEPS))


def downsample(a: np.ndarray, size: int = SANITY_SIZE) -> np.ndarray:
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize((size, size), Image.Resampling.BILINEAR)).ravel()


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def evaluate_sample(adapter, fold: int, s: Sample, methods: tuple[str, ...], rng: np.random.Generator,
                    sanity: bool = True) -> tuple[dict, dict]:
    model = adapter.model(fold)
    layer = adapter.layer(model)
    with torch.inference_mode():
        probs = torch.softmax(model(s.x), dim=1)[0].numpy()
    pred = int(probs.argmax())
    mask = bone_mask(s.gray)
    h, w = mask.shape
    band = np.zeros_like(mask)
    b = int(round(BORDER_BAND * min(h, w)))
    band[:b] = band[-b:] = True
    band[:, :b] = band[:, -b:] = True

    rand_order = rng.permutation(h * w)
    rand_del = auc_of(curve(model, s.x, adapter.baseline, rand_order, pred, insertion=False))
    rand_ins = auc_of(curve(model, s.x, adapter.baseline, rand_order, pred, insertion=True))
    rand_model = randomised_copy(model, layer) if sanity else None

    row = {
        "subject_id": s.subject_id, "source": s.source, "label": s.label, "fold": fold,
        "prob_osteoporosis": float(probs[1]), "predicted": pred, "correct": int(pred == s.label),
        "bone_area_fraction": float(mask.mean()), "border_area_fraction": float(band.mean()),
        "random_deletion_auc": rand_del, "random_insertion_auc": rand_ins,
    }
    maps = {}
    for m in methods:
        a = attribute(m, model, s.x, pred, layer, adapter.baseline)
        maps[m] = a
        total = a.sum()
        order = np.argsort(-a.ravel(), kind="stable")
        row[f"{m}_bone_fraction"] = float((a * mask).sum() / total) if total > 0 else float("nan")
        row[f"{m}_border_fraction"] = float((a * band).sum() / total) if total > 0 else float("nan")
        row[f"{m}_deletion_auc"] = auc_of(curve(model, s.x, adapter.baseline, order, pred, insertion=False))
        row[f"{m}_insertion_auc"] = auc_of(curve(model, s.x, adapter.baseline, order, pred, insertion=True))
        if rand_model is not None:
            a_rand = attribute(m, rand_model, s.x, pred, adapter.layer(rand_model), adapter.baseline)
            row[f"{m}_randomisation_rank_corr"] = rank_corr(downsample(a), downsample(a_rand))
        else:
            row[f"{m}_randomisation_rank_corr"] = float("nan")
    for i, m1 in enumerate(methods):
        for m2 in methods[i + 1:]:
            row[f"agreement_{m1}_vs_{m2}"] = rank_corr(downsample(maps[m1]), downsample(maps[m2]))
    return row, maps


# --------------------------------------------------------------------------- aggregation

def _stat(vals) -> dict:
    v = np.asarray(vals, dtype=float)
    v = v[~np.isnan(v)]
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "median": float(np.median(v))}


def _wilcoxon(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 5 or np.allclose(a[ok], b[ok]):
        return float("nan")
    return float(wilcoxon(a[ok], b[ok]).pvalue)


def aggregate(rows: list[dict], methods: tuple[str, ...]) -> dict:
    col = lambda k, rs=rows: [r[k] for r in rs]  # noqa: E731
    out: dict = {"n_images": len(rows), "methods": {}, "agreement": {}}
    for m in methods:
        bone, area = col(f"{m}_bone_fraction"), col("bone_area_fraction")
        dele, ins = col(f"{m}_deletion_auc"), col(f"{m}_insertion_auc")
        out["methods"][m] = {
            "bone_fraction": _stat(bone),
            "bone_enrichment": _stat(np.asarray(bone) / np.asarray(area)),
            "bone_fraction_vs_chance_p": _wilcoxon(bone, area),
            "border_fraction": _stat(col(f"{m}_border_fraction")),
            "border_area_fraction": _stat(col("border_area_fraction")),
            "deletion_auc": _stat(dele),
            "insertion_auc": _stat(ins),
            "insertion_minus_deletion": _stat(np.asarray(ins) - np.asarray(dele)),
            "insertion_vs_deletion_p": _wilcoxon(ins, dele),
            "faithful": bool(np.nanmean(np.asarray(ins) - np.asarray(dele)) > 0 and _wilcoxon(ins, dele) < 0.05),
            "random_deletion_auc": _stat(col("random_deletion_auc")),
            "random_insertion_auc": _stat(col("random_insertion_auc")),
            "randomisation_rank_corr": _stat(col(f"{m}_randomisation_rank_corr")),
            "randomisation_abs_rank_corr": _stat(np.abs(col(f"{m}_randomisation_rank_corr"))),
            "passes_sanity": bool(np.nanmean(np.abs(col(f"{m}_randomisation_rank_corr"))) < SANITY_PASS_ABS_RHO),
            "bone_fraction_correct": _stat([r[f"{m}_bone_fraction"] for r in rows if r["correct"]]),
            "bone_fraction_incorrect": _stat([r[f"{m}_bone_fraction"] for r in rows if not r["correct"]]),
        }
    for i, m1 in enumerate(methods):
        for m2 in methods[i + 1:]:
            out["agreement"][f"{m1}_vs_{m2}"] = _stat(col(f"agreement_{m1}_vs_{m2}"))
    return out


# --------------------------------------------------------------------------- outputs

def example_picks(rows: list[dict]) -> list[int]:
    """Two most confident examples each of TP, TN, FN, FP."""
    picks = []
    for want in ((1, 1), (0, 1), (1, 0), (0, 0)):  # (label, correct)
        idx = [i for i, r in enumerate(rows) if r["label"] == want[0] and r["correct"] == want[1]]
        idx.sort(key=lambda i: -abs(rows[i]["prob_osteoporosis"] - 0.5))
        picks += idx[:2]
    return picks


def plot_examples(samples: list[Sample], maps: list[dict], rows: list[dict], methods, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = example_picks(rows)
    if not picks:
        return
    fig, axes = plt.subplots(len(picks), len(methods) + 1, figsize=(2.3 * (len(methods) + 1), 2.4 * len(picks)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(picks):
        row = rows[i]
        kind = ("TP" if row["label"] else "TN") if row["correct"] else ("FN" if row["label"] else "FP")
        axes[r, 0].imshow(samples[i].gray, cmap="gray")
        axes[r, 0].contour(bone_mask(samples[i].gray), levels=[0.5], colors="cyan", linewidths=0.6)
        axes[r, 0].set_title(f"{kind} {row['subject_id']} p={row['prob_osteoporosis']:.2f}", fontsize=7)
        for c, m in enumerate(methods, start=1):
            axes[r, c].imshow(samples[i].gray, cmap="gray")
            axes[r, c].imshow(np.ma.masked_less(display_scale(maps[i][m]), 0.2), cmap="jet", alpha=0.5, vmin=0, vmax=1)
            axes[r, c].set_title(f"{METHOD_LABELS[m]} (bone {row[f'{m}_bone_fraction']:.0%})", fontsize=7)
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle("Attribution maps for the predicted class (cyan: heuristic bone mask; each map scaled to its 99th percentile)", fontsize=9)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metric_boxes(rows: list[dict], methods, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    labels = [METHOD_LABELS[m] for m in methods]
    axes[0].boxplot([[r[f"{m}_bone_fraction"] for r in rows] for m in methods], tick_labels=labels)
    axes[0].axhline(np.mean([r["bone_area_fraction"] for r in rows]), ls=":", c="k", label="bone area (chance)")
    axes[0].set_title("Attribution on bone", fontsize=9)
    axes[0].legend(fontsize=7)
    axes[1].boxplot([[r[f"{m}_insertion_auc"] - r[f"{m}_deletion_auc"] for r in rows] for m in methods], tick_labels=labels)
    axes[1].axhline(0, ls=":", c="k")
    axes[1].set_title("Faithfulness: insertion − deletion AUC", fontsize=9)
    axes[2].boxplot([[r[f"{m}_randomisation_rank_corr"] for r in rows if not np.isnan(r[f"{m}_randomisation_rank_corr"])]
                     for m in methods], tick_labels=labels)
    axes[2].set_title("Sanity: rank corr. with randomised model", fontsize=9)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_report(summary: dict) -> str:
    def ms(d):
        return f"{d['mean']:.3f} ± {d['sd']:.3f}" if d.get("n") else "–"

    lines = [f"# XAI evaluation — `{summary['model']}`", "",
             "Auto-generated by `python -m backend.research.xai_eval`. Do not edit by hand.", "",
             f"- Images: {summary['overall']['n_images']}; maps explain the predicted class; each image is explained by a model that did not train on it"
             + (" (legacy audit: single model, images include its training data)" if summary["legacy"] else "") + ".",
             f"- Methods: {', '.join(METHOD_LABELS[m] for m in summary['methods'])}. Runtime {summary['runtime_s']:.0f}s.", ""]
    for group, agg in summary["groups"].items():
        lines += [f"## {group} (n={agg['n_images']})", "",
                  "**Plausibility and sanity**", "",
                  "| Method | Attribution on bone | Bone enrichment (×chance) | p vs chance | On border band | Randomisation ρ | \\|ρ\\| | Passes sanity |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for m, v in agg["methods"].items():
            lines.append(
                f"| {METHOD_LABELS[m]} | {ms(v['bone_fraction'])} | {ms(v['bone_enrichment'])} | {v['bone_fraction_vs_chance_p']:.3g} | "
                f"{ms(v['border_fraction'])} | {ms(v['randomisation_rank_corr'])} | {ms(v['randomisation_abs_rank_corr'])} | "
                f"{'yes' if v['passes_sanity'] else 'no'} |")
        mean = lambda d: d.get("mean", float("nan"))  # noqa: E731
        lines += ["", "**Faithfulness** (area under the predicted-class probability curve as pixels are deleted from the image / "
                  "inserted into a black image, most relevant first)", "",
                  "| Method | Deletion AUC ↓ | Insertion AUC ↑ | Insertion − deletion | p | Faithful | Random order: deletion / insertion |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for m, v in agg["methods"].items():
            lines.append(
                f"| {METHOD_LABELS[m]} | {mean(v['deletion_auc']):.3f} | {mean(v['insertion_auc']):.3f} | {ms(v['insertion_minus_deletion'])} | "
                f"{v['insertion_vs_deletion_p']:.3g} | {'yes' if v['faithful'] else 'no'} | "
                f"{mean(v['random_deletion_auc']):.3f} / {mean(v['random_insertion_auc']):.3f} |")
        lines += ["", "| Method | Bone attribution, correct predictions | Bone attribution, errors |", "| --- | --- | --- |"]
        for m, v in agg["methods"].items():
            lines.append(f"| {METHOD_LABELS[m]} | {ms(v['bone_fraction_correct'])} | {ms(v['bone_fraction_incorrect'])} |")
        if agg["agreement"]:
            lines += ["", "| Method pair | Spearman ρ between maps |", "| --- | --- |"]
            for k, v in agg["agreement"].items():
                a, b = k.split("_vs_")
                lines.append(f"| {METHOD_LABELS[a]} vs {METHOD_LABELS[b]} | {ms(v)} |")
        lines.append("")
    if summary.get("input_mode") == "bone":
        lines += ["> **Bone-only input:** pixels outside the mask are already black (= the attribution baseline), so",
                  "> Integrated Gradients and Occlusion assign them no attribution by construction. Their bone fractions are",
                  "> not evidence of plausibility for this model; compare Grad-CAM, faithfulness and sanity metrics instead.", ""]
    lines += ["## Reading the metrics", "",
              "- *Bone enrichment* > 1: attribution concentrates on bone more than its area alone would give.",
              "- *Border band*: outer 8% of the image, where side letters, markers and collimation edges sit; its area share is "
              f"{summary['border_area_fraction']:.2f}.",
              "- *Faithful*: inserting the map's most relevant pixels restores the prediction faster than deleting them destroys it",
              "  (insertion − deletion > 0, p < 0.05). The random-order column is for reference only: deleting scattered pixels is far",
              "  more out-of-distribution than removing a region, so it is not a fair comparator.",
              f"- *Randomisation rank correlation* (seeded random subset of up to {SANITY_SUBSET} images) near 0 in absolute value: the map depends on the learned weights; large |ρ| (positive or negative): the map's structure is fixed by the image/architecture rather than what the model learned. Verdict: mean |ρ| < {SANITY_PASS_ABS_RHO} (heuristic).",
              "", "Figures: `xai_examples.png`, `xai_metrics.png`; per-image values: `xai_per_image.csv`."]
    return "\n".join(lines) + "\n"


def run(adapter, out_dir: Path, methods: tuple[str, ...], legacy: bool, max_images: int | None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    started = time.time()
    rng = np.random.default_rng(SEED)
    items = adapter.samples()
    if max_images:
        items = items[:max_images]
    sanity_idx = set(np.random.default_rng(SEED + 1).permutation(len(items))[:SANITY_SUBSET].tolist())
    rows, maps, samples = [], [], []
    for n, (fold, s) in enumerate(items, 1):
        row, m = evaluate_sample(adapter, fold, s, methods, rng, sanity=(n - 1) in sanity_idx)
        rows.append(row)
        maps.append(m)
        samples.append(s)
        print(f"  [{n}/{len(items)}] {s.subject_id}: p={row['prob_osteoporosis']:.2f} "
              + " ".join(f"{k}={row[f'{k}_bone_fraction']:.2f}" for k in methods), flush=True)

    with open(out_dir / "xai_per_image.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    meta = {"model": adapter.task, "legacy": legacy, "input_mode": adapter.input_mode, "runtime_s": time.time() - started}
    summary = _summarise(rows, methods, meta, out_dir)
    real = [i for i, r in enumerate(rows) if r["source"] == "real"]
    plot_examples([samples[i] for i in real], [maps[i] for i in real], [rows[i] for i in real], methods, out_dir / "xai_examples.png")
    if legacy:
        synth = [i for i, r in enumerate(rows) if r["source"] == "synthetic"]
        plot_examples([samples[i] for i in synth], [maps[i] for i in synth], [rows[i] for i in synth], methods,
                      out_dir / "xai_examples_synthetic.png")
    print(f"Done in {summary['runtime_s']:.0f}s -> {out_dir}")
    return summary


def _summarise(rows: list[dict], methods, meta: dict, out_dir: Path) -> dict:
    groups = {"All images": aggregate(rows, methods)}
    if meta["legacy"]:
        for src in ("real", "synthetic"):
            groups[f"{src.capitalize()} images"] = aggregate([r for r in rows if r["source"] == src], methods)
    summary = {**meta, "methods": list(methods), "overall": groups["All images"], "groups": groups,
               "border_area_fraction": float(np.mean([r["border_area_fraction"] for r in rows]))}
    (out_dir / "xai_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_metric_boxes(rows, methods, out_dir / "xai_metrics.png")
    (out_dir / "xai_report.md").write_text(render_report(summary), encoding="utf-8")
    return summary


def regenerate_examples(adapter, out_dir: Path, rows: list[dict], methods) -> None:
    """Recompute maps for the example images only and redraw the example figure(s)."""
    items = {s.subject_id + s.source: (f, s) for f, s in adapter.samples()}
    for src, fname in (("real", "xai_examples.png"), ("synthetic", "xai_examples_synthetic.png")):
        sub = [r for r in rows if r["source"] == src]
        if not sub:
            continue
        picks = example_picks(sub)
        samples, maps, prow = [], [], []
        for i in picks:
            fold, s = items[sub[i]["subject_id"] + src]
            model = adapter.model(fold)
            maps.append({m: attribute(m, model, s.x, sub[i]["predicted"], adapter.layer(model), adapter.baseline) for m in methods})
            samples.append(s)
            prow.append(sub[i])
        plot_examples(samples, maps, prow, methods, out_dir / fname)


def reaggregate(out_dir: Path, adapter=None) -> dict:
    """Recompute summary, report and metrics figure from a saved xai_per_image.csv (no model evaluation)."""
    old = json.loads((out_dir / "xai_summary.json").read_text(encoding="utf-8"))
    rows = []
    for r in csv.DictReader(open(out_dir / "xai_per_image.csv", encoding="utf-8")):
        conv = {}
        for k, v in r.items():
            if k in ("subject_id", "source"):
                conv[k] = v
            elif k in ("label", "fold", "predicted", "correct"):
                conv[k] = int(v)
            else:
                conv[k] = float(v) if v not in ("", "nan") else float("nan")
        rows.append(conv)
    meta = {k: old[k] for k in ("model", "legacy", "input_mode", "runtime_s") if k in old}
    summary = _summarise(rows, tuple(old["methods"]), meta, out_dir)
    if adapter is not None:
        regenerate_examples(adapter, out_dir, rows, tuple(old["methods"]))
    print(f"Re-aggregated {len(rows)} images -> {out_dir}")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, help="cv_study results dir (run with --save-fold-models)")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--max-images", type=int, default=None, help="for quick checks only")
    ap.add_argument("--reaggregate", action="store_true", help="rebuild summary/report from xai_per_image.csv only")
    args = ap.parse_args(argv)
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.results is None:
        ap.error("pass --results DIR")
    results = args.results.resolve()
    if args.reaggregate:
        reaggregate(results, CVAdapter(results))
    else:
        run(CVAdapter(results), results, methods, legacy=False, max_images=args.max_images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
