"""Regenerate every figure of the conference paper from saved results.

    python -I docs/paper_src/make_figures.py [repo_root] [--manifest PATH]

Reads only existing files (results JSON/CSV, the cohort manifest, the prepared shortcut cohort and two dataset
images). It trains nothing and runs no model. The planted cues are drawn with `apply_artifact` from
backend/research/shortcut_study.py, which is pure NumPy (importing the module loads torch, but no model is built).

Every figure is designed at its printed size (column 3.45 in or full width 7.0 in) and saved at 300 dpi without
cropping, so the PNG is inserted at exactly that width with all text at 8 pt or larger.

Figures written to docs/figures/ (figure numbers are set by the paper, not here):
    audit_pipeline.png       four-stage audit protocol
    dataset_audit.png        byte-identical duplicate under two labels; age by class
    protocol_comparison.png  reproduction of the published protocol (arms A, B, C)
    trust_tests.png          per-image trust tests and example attribution maps
    planted_cues.png         the three planted cues on one radiograph
    detection_rates.png      pointing hit rate per method and cue over three runs
With --manifest, also writes a JSON with each figure's print width, pixel size, key numbers and a draft caption.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import site
import sys
from pathlib import Path

# `python -I` drops the user site-packages; add them back so a per-user matplotlib install is found.
_usp = site.getusersitepackages()
if _usp not in sys.path:
    sys.path.append(_usp)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from PIL import Image  # noqa: E402

_argv = sys.argv[1:]
MANIFEST = None
if "--manifest" in _argv:
    _j = _argv.index("--manifest")
    MANIFEST = Path(_argv[_j + 1])
    del _argv[_j:_j + 2]
REPO = Path(_argv[0]).resolve() if _argv else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

OUT = REPO / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RES = REPO / "backend" / "evaluation" / "results"
DPI = 300
COL, FULL = 3.45, 7.0  # IEEE column and full text width, inches

# ------------------------------------------------------------------ shared style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 0.9,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": DPI, "figure.dpi": DPI,
})
# One colour per attribution method, used in every figure (Okabe-Ito; colour-blind safe, validated).
METHODS = [("grad_cam", "Grad-CAM", "#0072B2"),
           ("integrated_gradients", "Integrated Gradients", "#D55E00"),
           ("occlusion", "Occlusion", "#009E73")]
WRAP = {"Grad-CAM": "Grad-CAM", "Integrated Gradients": "Integrated\nGradients", "Occlusion": "Occlusion"}
INK, GREY, LIGHT = "#222222", "#6E6E6E", "#BDBDBD"
CUE_BOX = "#FFD400"  # outline of the cue box on radiographs
info: dict = {}


def save(fig, name: str, width: float, caption: str, numbers: dict) -> None:
    path = OUT / name
    fig.savefig(path, dpi=DPI)  # no bbox cropping: the PNG is exactly figsize x 300 dpi
    plt.close(fig)
    w, h = Image.open(path).size
    info[name] = {"file": f"docs/figures/{name}", "print_width_in": width, "pixel_width": w, "pixel_height": h,
                  "print_height_in": round(h / DPI, 3), "caption": caption, "numbers": numbers}
    print(f"wrote {path} ({w} x {h} px, {width} in wide)")


def panel_label(ax, text: str, x: float = -0.02) -> None:
    ax.set_title(text, loc="left", x=x, fontsize=8, fontweight="bold", pad=8)


def pct(v: float) -> str:
    return f"{100 * v:.1f}"


# ================================================================== audit protocol
def fig_pipeline() -> None:
    fig = plt.figure(figsize=(FULL, 2.45))
    ax = fig.add_axes((0, 0, 1, 1))
    W, H = FULL, 2.45
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    edge, fill = "#1F4E8C", "#EAF0F8"

    def box(x, y, w, h, fc, ec, lw=0.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=lw))

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK, shrinkA=0, shrinkB=0))

    # input band
    m = 0.04
    box(m, 2.08, W - 2 * m, 0.30, "#F2F2F2", "#555555")
    ax.text(W / 2, 2.23, r"Input: images $X$, labels $y$, confounding variable $c$, classifier $f$, attribution methods $M$",
            ha="center", va="center")
    stages = [
        ("Stage 1", "Duplicate and label-\nconflict screening",
         ["Difference hash of each image", r"Group images with $d_H \leq \tau$", "Remove label-conflict groups",
          "Keep one image per group"]),
        ("Stage 2", "Grouped evaluation with\na confound baseline",
         ["Grouped cross-validation", "($K$ folds), out-of-fold scores", r"Baseline $g$ on $c$ only",
          r"Likelihood-ratio test $\Lambda$"]),
        ("Stage 3", "Attribution\ntrust tests",
         [r"Sanity: $\bar{\rho} < \rho_{\max}$", r"Faithfulness: $\Delta > 0$", r"Plausibility: $E$ (reported)",
          "Retain methods passing both"]),
        ("Stage 4", "Planted-cue\ncheck",
         ["Insert cue in positive class", "Retrain; check cue is learned", "Pointing hit rate vs. model",
          "trained without the cue"]),
    ]
    n, gap = len(stages), 0.22
    bw = (W - 2 * m - (n - 1) * gap) / n
    y0, bh, lh = 0.50, 1.40, 0.158
    xs = []
    for i, (num, name, body) in enumerate(stages):
        x = m + i * (bw + gap)
        xs.append(x)
        box(x, y0, bw, bh, fill, edge)
        ax.text(x + bw / 2, y0 + bh - 0.08, num, ha="center", va="top", fontweight="bold", color=edge)
        ax.text(x + bw / 2, y0 + bh - 0.24, name, ha="center", va="top", fontweight="bold", linespacing=1.05)
        ax.plot([x + 0.08, x + bw - 0.08], [y0 + bh - 0.60] * 2, color=edge, lw=0.5)
        for j, line in enumerate(body):  # one text per line keeps the spacing even when a line holds math
            ax.text(x + 0.1, y0 + bh - 0.74 - j * lh, line, ha="left", va="center")
        if i:
            arrow((x - gap + 0.02, y0 + bh / 2), (x - 0.02, y0 + bh / 2))
    arrow((xs[0] + bw / 2, 2.08), (xs[0] + bw / 2, y0 + bh))
    # output band, fed by every stage
    box(m, 0.04, W - 2 * m, 0.30, "#F2F2F2", "#555555")
    ax.text(W / 2, 0.19, "Output: duplicate and confound findings (Stages 1–2), performance estimate (Stage 2), "
            "trusted attribution methods (Stages 3–4)", ha="center", va="center")
    for x in xs:
        arrow((x + bw / 2, y0), (x + bw / 2, 0.34))
    save(fig, "audit_pipeline.png", FULL,
         "Overview of the proposed audit protocol. Stage 1 screens the images for duplicates with a difference hash "
         "and removes groups with conflicting labels; Stage 2 estimates performance with cross-validation grouped by "
         "duplicate cluster against a baseline that sees only the confounding variable c; Stage 3 tests each attribution "
         "method for sanity and faithfulness (plausibility is shown for context only and plays no part in selection); Stage 4 checks the "
         "retained methods against a cue planted in one class, comparing their pointing hit rate with that of a model "
         "trained without the cue. Every stage contributes to the output.", {})


# ================================================================== dataset audit
def fig_dataset() -> None:
    rows = list(csv.DictReader(open(RES / "cv_normal_vs_osteoporosis" / "cohort_manifest.csv", encoding="utf-8")))
    by_id = {r["subject_id"]: r for r in rows}
    a_id, b_id = "N15", "OP73"
    pa, pb = REPO / by_id[a_id]["path"], REPO / by_id[b_id]["path"]
    md5a, md5b = (hashlib.md5(p.read_bytes()).hexdigest() for p in (pa, pb))
    assert md5a == md5b == by_id[a_id]["md5"] == by_id[b_id]["md5"], "pair is not byte-identical"
    ia, ib = (Image.open(p).convert("L") for p in (pa, pb))
    assert np.array_equal(np.asarray(ia), np.asarray(ib))
    size = ia.size

    cur = [r for r in rows if r["status"] in ("included", "excluded_not_in_task")]
    classes = ["normal", "osteopenia", "osteoporosis"]
    ages = {c: np.array([float(r["age"]) for r in cur if r["source_class"] == c]) for c in classes}
    conflict_groups = {}
    for r in rows:
        if r["status"] == "excluded_label_conflict":
            conflict_groups.setdefault(r["md5"], []).append(r["subject_id"])

    fig = plt.figure(figsize=(FULL, 2.75), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1])
    disp_w = 640  # display resolution per image, ample for ~1.8 in at 300 dpi
    small = np.asarray(ia.resize((disp_w, round(disp_w * size[1] / size[0])), Image.LANCZOS))
    gap = 40
    pair = np.full((small.shape[0], 2 * disp_w + gap), 255, dtype=np.uint8)
    pair[:, :disp_w], pair[:, disp_w + gap:] = small, small  # ib is pixel-identical to ia (asserted above)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(pair, cmap="gray", vmin=0, vmax=255, interpolation="antialiased")
    for x0 in (0, disp_w + gap):
        ax.add_patch(Rectangle((x0 - 0.5, -0.5), disp_w, small.shape[0], fill=False, ec=INK, lw=0.5))
    ax.axis("off")
    for k, sid in enumerate((a_id, b_id)):
        r = by_id[sid]
        ax.text(k * (disp_w + gap) + disp_w / 2, small.shape[0] + 18, f"{Path(r['path']).name}, filed as {r['source_class']}",
                ha="center", va="top")
    ax.text(pair.shape[1] / 2, small.shape[0] + 105, f"Identical MD5: {md5a}", ha="center", va="top")
    panel_label(ax, "(a)", x=0)
    ax = fig.add_subplot(gs[0, 1])
    rng = np.random.default_rng(0)
    pos = np.arange(1, 4)
    ax.boxplot([ages[c] for c in classes], positions=pos, widths=0.5, showfliers=False, whis=1.5,
               medianprops={"color": INK, "lw": 1.1}, boxprops={"lw": 0.7, "color": GREY},
               whiskerprops={"lw": 0.7, "color": GREY}, capprops={"lw": 0.7, "color": GREY})
    for j, c in zip(pos, classes):
        ax.scatter(j + rng.uniform(-0.17, 0.17, len(ages[c])), ages[c], s=5, color=INK, alpha=0.55, lw=0, zorder=3)
    ax.axhline(50, color=GREY, lw=0.7, ls=":", zorder=1)
    ax.text(0.5, 50.8, "50 years", ha="left", va="bottom", color=GREY)
    for c, j in zip(classes, pos):
        for v in ages[c]:
            if v < 20 or v > 100:
                ax.annotate(f"{v:.0f}", (j, v), xytext=(j + 0.3, v), va="center", ha="left")
    ax.set_xticks(pos, [f"{c.capitalize()}\n(n = {len(ages[c])})" for c in classes])
    ax.set_xlim(0.45, 3.65)
    ax.set_ylabel("Age (years)")
    ax.set_ylim(10, 112)
    panel_label(ax, "(b)", x=-0.12)
    nums = {"md5": md5a, "pair": [a_id, b_id], "image_size_px": list(size),
            "records": {s: {k: by_id[s][k] for k in ("source_class", "age", "sex", "t_score")} for s in (a_id, b_id)},
            "age": {c: {"n": int(len(v)), "mean": round(float(v.mean()), 1), "sd": round(float(v.std(ddof=1)), 1),
                        "min": float(v.min()), "max": float(v.max()), "under_50": int((v < 50).sum())}
                    for c, v in ages.items()},
            "label_conflict_groups": sorted(conflict_groups.values())}
    ra, rb = by_id[a_id], by_id[b_id]
    an, ap, ao = (nums["age"][c] for c in classes)
    MINUS = "−"
    save(fig, "dataset_audit.png", FULL,
         f"Dataset audit. (a) The same radiograph released twice: {Path(ra['path']).name} filed as normal and "
         f"{Path(rb['path']).name} filed as osteopenia are byte-identical (MD5 {md5a[:8]}…, {size[0]} × {size[1]} "
         f"pixels) but are linked to two participant records ({ra['sex']}, {float(ra['age']):.0f} years, T = {ra['t_score'].replace('-', MINUS)} "
         f"versus {rb['sex']}, {float(rb['age']):.0f} years, T = {rb['t_score'].replace('-', MINUS)}). All {sum(map(len, conflict_groups.values()))} "
         f"label-conflict images removed in Stage 1 belong to {len(conflict_groups)} groups of byte-identical files of this kind. "
         f"(b) Age of each participant in the curated set of {sum(len(v) for v in ages.values())} images by class; boxes show "
         f"the median and interquartile range (whiskers 1.5 times the interquartile range), dots individual participants, and the dotted line 50 years. Normal: "
         f"{an['mean']} ± {an['sd']} years ({an['min']:.0f}–{an['max']:.0f}); osteopenia: {ap['mean']} ± {ap['sd']} "
         f"({ap['min']:.0f}–{ap['max']:.0f}); osteoporosis: {ao['mean']} ± {ao['sd']} ({ao['min']:.0f}–{ao['max']:.0f}), "
         f"with {ao['under_50']} participant under 50. The labelled ages 17 and 107 years appear implausible and were kept as released.",
         nums)


# ================================================================== reproduction of the published protocol
def fig_protocol() -> None:
    s = json.load(open(RES / "reproduction_study" / "summary.json", encoding="utf-8"))
    nets = [("alexnet", "AlexNet"), ("vgg16", "VGG-16"), ("vgg19", "VGG-19"), ("resnet50", "ResNet-50")]
    base = s["baselines"]
    c_a, c_b, c_c, c_pub = "#8A8A8A", "#6A51A3", INK, "#E6AB02"
    fig, ax = plt.subplots(figsize=(FULL, 2.9), layout="constrained")
    off_a, off_pub, off_b, off_c = -0.27, -0.06, 0.11, 0.29
    for i, (key, _) in enumerate(nets):
        e = s["models"][key]
        acc = np.round(np.array(e["A"]["best_epoch_accuracy"]) * 100, 6)
        vals, counts = np.unique(acc, return_counts=True)
        xs, ys = [], []
        for v, k in zip(vals, counts):
            xs += list(i + off_a + (np.arange(k) - (k - 1) / 2) * 0.034)
            ys += [v] * k
        ax.scatter(xs, ys, s=9, color=c_a, lw=0, zorder=3)
        ax.plot([i + off_a - 0.13, i + off_a + 0.13], [e["A"]["best_mean"] * 100] * 2, color=INK, lw=1.4, zorder=4)
        ax.scatter(i + off_pub, s["published"][key] * 100, marker="*", s=55, color=c_pub, ec=INK, lw=0.5, zorder=5)
        for arm, off, col, mk in (("B", off_b, c_b, "s"), ("C", off_c, c_c, "D")):
            v, ci = e[arm]["accuracy"] * 100, np.array(e[arm]["ci95"]["accuracy"]) * 100
            ax.errorbar(i + off, v, yerr=[[v - ci[0]], [ci[1] - v]], fmt=mk, ms=3.6, color=col, mfc=col, mec=col,
                        elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=5)
        ax.plot([i + off_b - 0.075, i + off_b + 0.075], [base["majority_accuracy_all"] * 100] * 2, color=GREY, lw=0.9,
                ls=(0, (2.5, 1.5)), zorder=2)
        ax.plot([i + off_c - 0.075, i + off_c + 0.075], [base["majority_accuracy_clean"] * 100] * 2, color=GREY, lw=0.9,
                ls=(0, (2.5, 1.5)), zorder=2)
    age = base["age_only"]["accuracy"] * 100
    ax.set_xticks(range(len(nets)), [n for _, n in nets])
    ax.set_xlim(-0.55, len(nets) - 0.5)
    ax.set_ylim(35, 100)
    ax.set_ylabel("Three-class accuracy (%)")
    ax.yaxis.grid(True, color="#EBEBEB", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    handles = [
        Line2D([], [], ls="", marker="o", ms=3.4, color=c_a, label="Published protocol: one 12-image split"),
        Line2D([], [], color=INK, lw=1.4, label="Published protocol: mean of 20 splits"),
        Line2D([], [], ls="", marker="*", ms=7, mfc=c_pub, mec=INK, mew=0.5, label="Accuracy reported by Wani and Arora"),
        Line2D([], [], ls="-", marker="s", ms=3.6, color=c_b, label="Image-level cross-validation (95% CI)"),
        Line2D([], [], ls="-", marker="D", ms=3.4, color=c_c, label="Grouped cross-validation (95% CI)"),
        Line2D([], [], color=GREY, lw=0.9, ls=(0, (2.5, 1.5)), label="Always predicting osteopenia"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=3, handletextpad=0.5)
    m = s["models"]
    a_rng = (min(min(m[k]["A"]["best_epoch_accuracy"]) for k, _ in nets), max(max(m[k]["A"]["best_epoch_accuracy"]) for k, _ in nets))
    nums = {k: {"published": s["published"][k] * 100, "A_mean": round(m[k]["A"]["best_mean"] * 100, 1),
                "A_min": round(m[k]["A"]["best_min"] * 100, 1), "A_max": round(m[k]["A"]["best_max"] * 100, 1),
                "A_splits_at_or_above_published": round(m[k]["A"]["share_seeds_at_or_above_published"] * 20),
                "B": round(m[k]["B"]["accuracy"] * 100, 1), "B_ci": [round(v * 100, 1) for v in m[k]["B"]["ci95"]["accuracy"]],
                "C": round(m[k]["C"]["accuracy"] * 100, 1), "C_ci": [round(v * 100, 1) for v in m[k]["C"]["ci95"]["accuracy"]]}
            for k, _ in nets}
    nums["baselines"] = {"majority_all_239": round(base["majority_accuracy_all"] * 100, 1),
                         "majority_curated_210": round(base["majority_accuracy_clean"] * 100, 1), "age_only": round(age, 1)}
    save(fig, "protocol_comparison.png", FULL,
         f"Three-class accuracy of each network from the original study in evaluation arms A, B and C. Arm A, the published "
         f"protocol: best-epoch accuracy when 12 randomly chosen images form the validation set, one dot per split (20 splits; "
         f"{pct(a_rng[0])}% to {pct(a_rng[1])}%), with the black bar marking the mean ({nums['alexnet']['A_mean']}% for AlexNet, "
         f"{nums['vgg16']['A_mean']}% for the other three networks). Arm B, image-level five-fold cross-validation on all 239 "
         f"images, and arm C, grouped five-fold cross-validation on the 210 curated images, with stratified bootstrap 95% "
         f"confidence intervals (1000 resamples);the intervals have zero width for VGG-16 and VGG-19, which predicted osteopenia for every "
         f"image. Stars mark the published accuracies. Dashed ticks mark the majority-class rate of each arm's images "
         f"(always predicting osteopenia: {nums['baselines']['majority_all_239']}% for arm B, "
         f"{nums['baselines']['majority_curated_210']}% for arm C), and the dash-dot line marks logistic regression on age "
         f"alone under grouped cross-validation ({age:.1f}%).", nums)


# ================================================================== trust tests
def fig_trust() -> None:
    rows = list(csv.DictReader(open(RES / "cv_normal_vs_osteoporosis" / "xai_per_image.csv", encoding="utf-8")))

    def col(r, k):
        v = r[k]
        return float(v) if v not in ("", "nan", "NaN") else np.nan

    def finite(a):
        a = np.asarray(a, float)
        return a[np.isfinite(a)]

    E = {m: finite([col(r, f"{m}_bone_fraction") / col(r, "bone_area_fraction") for r in rows]) for m, _, _ in METHODS}
    D = {m: finite([col(r, f"{m}_insertion_auc") - col(r, f"{m}_deletion_auc") for r in rows])
         for m in [x for x, _, _ in METHODS] + ["random"]}
    R = {m: finite([abs(col(r, f"{m}_randomisation_rank_corr")) for r in rows]) for m, _, _ in METHODS}

    fig = plt.figure(figsize=(FULL, 2.75 + 3.0), layout="constrained")
    outer = fig.add_gridspec(2, 1, height_ratios=[2.75, 3.0])
    gs = outer[0].subgridspec(1, 3, width_ratios=[3.2, 4.6, 3.2])
    rng = np.random.default_rng(0)
    specs = [
        (E, [(m, WRAP[l], c) for m, l, c in METHODS], 1.0, "Bone enrichment $E$", "(a)"),
        (D, [(m, WRAP[l], c) for m, l, c in METHODS] + [("random", "Random\npixel order", "#9E9E9E")], 0.0,
         r"Faithfulness $\Delta$", "(b)"),
        (R, [(m, WRAP[l], c) for m, l, c in METHODS], 0.5, r"$|\rho_s|$ with randomised model", "(c)"),
    ]
    for k, (data, items, ref, ylabel, lab) in enumerate(specs):
        ax = fig.add_subplot(gs[0, k])
        vals = [data[m] for m, _, _ in items]
        pos = np.arange(1, len(items) + 1)
        bp = ax.boxplot(vals, positions=pos, widths=0.55, showfliers=False, whis=1.5, patch_artist=True,
                        medianprops={"color": INK, "lw": 1.0}, whiskerprops={"lw": 0.7}, capprops={"lw": 0.7},
                        boxprops={"lw": 0.7})
        for j, (patch, (m, _, c)) in enumerate(zip(bp["boxes"], items)):
            patch.set_facecolor("none")
            patch.set_edgecolor(c)
            for w in bp["whiskers"][2 * j:2 * j + 2] + bp["caps"][2 * j:2 * j + 2]:
                w.set_color(c)
            d = data[m]
            ax.scatter(pos[j] + rng.uniform(-0.18, 0.18, len(d)), d, s=4.5, color=c, alpha=0.45, lw=0, zorder=3)
            ax.scatter(pos[j], d.mean(), marker="D", s=16, color="white", ec=INK, lw=0.8, zorder=5)
        ax.axhline(ref, ls=":", lw=0.9, color=INK, zorder=1)
        ax.set_xticks(pos, [l for _, l, _ in items])
        ax.set_xlim(0.5, len(items) + 0.5)
        ax.set_ylabel(ylabel)
        panel_label(ax, lab, x=-0.18 if k != 1 else -0.14)
        if k == 2:
            ax.set_ylim(0, 1.0)
            ax.text(2.0, ref + 0.02, r"$\rho_{\max}$ (rule on mean)", ha="center", va="bottom")
    # (d) Example maps cropped from the saved xai_examples.png (map rows 1 and 3, below their baked-in titles).
    src = Image.open(RES / "cv_normal_vs_osteoporosis" / "xai_examples.png").convert("RGB")
    byid = {r["subject_id"]: r for r in rows if r["source"] == "real"}
    TILE_Y = {"OS25": (609, 1074), "N7": (1741, 2206)}
    TILE_X = [(30, 496), (588, 1053), (1146, 1611), (1704, 2170)]
    sub = outer[1].subgridspec(2, 4)
    ex = {}
    for i, sid in enumerate(["OS25", "N7"]):
        r = byid[sid]
        area = col(r, "bone_area_fraction")
        y0, y1 = TILE_Y[sid]
        ex[sid] = {m: round(col(r, f"{m}_bone_fraction") / area, 2) for m, _, _ in METHODS}
        for j, (x0, x1) in enumerate(TILE_X):
            ax = fig.add_subplot(sub[i, j])
            ax.imshow(src.crop((x0, y0, x1, y1)))
            ax.set_axis_off()
            if j == 0:
                ax.set_title(f"{'Osteoporosis' if r['label'] == '1' else 'Normal'} ({sid}), $p$ = {col(r, 'prob_osteoporosis'):.2f}")
            else:
                m, lab, _ = METHODS[j - 1]
                ax.set_title(f"{lab}, $E$ = {ex[sid][m]:.2f}")
            if i == 0 and j == 0:
                # left-aligned with the (a) label, clear of the first tile's centred title
                ax.text(0.005, 1.04, "(d)", transform=blended_transform_factory(fig.transFigure, ax.transAxes),
                        fontweight="bold", ha="left", va="bottom", in_layout=False)
    handles = [Patch(fc="none", ec=INK, lw=0.7, label="Median and interquartile range"),
               Line2D([], [], ls="", marker="D", ms=3.6, mfc="white", mec=INK, mew=0.8, label="Mean (Table IV)"),
               Line2D([], [], ls="", marker="o", ms=2.6, color=GREY, alpha=0.6, label="Single image"),
               Line2D([], [], ls=":", color=INK, lw=0.9, label=r"Reference: $E = 1$, $\Delta = 0$, $\rho_{\max} = 0.5$")]
    fig.legend(handles=handles, loc="outside upper center", ncols=4)
    stat = lambda a: {"n": int(len(a)), "mean": round(float(a.mean()), 3), "median": round(float(np.median(a)), 3)}
    nums = {"E": {m: stat(E[m]) for m in E}, "Delta": {m: stat(D[m]) for m in D}, "abs_rho": {m: stat(R[m]) for m in R},
            "abs_rho_above_0.5": {m: int((R[m] > 0.5).sum()) for m in R}, "examples_E": ex}
    g, i, o = "grad_cam", "integrated_gradients", "occlusion"
    save(fig, "trust_tests.png", FULL,
         f"Per-image trust-test results of the ResNet-50 fold models (normal versus osteoporosis, grouped cross-validation). "
         f"(a) Bone enrichment E (n = {len(E[g])}); the dotted line marks chance (E = 1). (b) Faithfulness Δ = AUC_ins − "
         f"AUC_del (n = {len(D[g])}); the dotted line marks no effect (Δ = 0), and the grey box shows a random pixel "
         f"ordering for reference (mean Δ = {D['random'].mean():.3f}, against {D[i].mean():.3f} for Integrated Gradients). "
         f"(c) Absolute Spearman rank correlation of each image's map before versus after weight randomisation (n = {len(R[g])}); the "
         f"dotted line marks ρ_max = 0.5, which the retention rule applies to the mean, not to single images. Boxes show the "
         f"median and interquartile range (whiskers 1.5 × IQR), dots individual images and white diamonds the means given "
         f"in Table IV (E: {E[g].mean():.2f}, {E[i].mean():.2f}, {E[o].mean():.2f}; Δ: {D[g].mean():.3f}, {D[i].mean():.3f}, "
         f"{D[o].mean():.3f}; |ρ_s|: {R[g].mean():.2f}, {R[i].mean():.2f}, {R[o].mean():.2f} for Grad-CAM, Integrated "
         f"Gradients and Occlusion). (d) Maps of the three methods for one osteoporosis image (OS25, top) and one normal "
         f"image (N7, bottom), each explained by the fold model not trained on it; p is the predicted probability of "
         f"osteoporosis and E the bone enrichment of each map. The cyan outline is the heuristic bone mask; each map is "
         f"scaled to its 99th percentile and values below 0.2 are not shown; Integrated Gradients used a black baseline. "
         f"The model was near chance on this task (Table II), so the maps illustrate the methods rather than show what "
         f"the model uses.", nums)


# ================================================================== planted-cue helpers
def _cue_runs():
    """Per-run, per-image pointing hits for each cue (model trained with the cue) and for the control model."""
    from backend.research import shortcut_study as ss
    base = RES / "shortcut_study"
    runs = [("primary", base), ("repeat1", base / "repeat1"), ("repeat2", base / "repeat2")]
    out = {}
    for name, d in runs:
        hits = {}
        for cond in ("clean", "marker", "faint", "texture"):
            per = {}
            for f in sorted(glob.glob(str(d / cond / "fold*.json"))):
                for x in json.load(open(f, encoding="utf-8"))["xai"]:
                    per[x["subject_id"]] = x
            hits[cond] = per
        out[name] = hits
    return ss, out


# ================================================================== planted cues
def fig_cues() -> None:
    from backend.research import shortcut_study as ss
    c = ss.load_cohort()
    ids = [str(v) for v in c["subject_ids"]]
    sid = "OS37"
    i = ids.index(sid)
    assert c["labels"][i] == 1
    clean = c["images"][i]
    imgs = [("No cue", clean, None)] + [(k.capitalize(), ss.apply_artifact(clean, k, sid), k) for k in ss.ARTIFACTS]
    lo_c, hi_c = ss.CROP, ss.CROP + 224  # model input crop
    # zoom window: 64 x 64 region centred on the 32-px cue box, in 256-px coordinates
    tx, ty = ss.box_position(sid, 32)
    zx, zy, zs = tx + 16 - 32, ty + 16 - 32, 64
    reg = clean[ty:ty + 32, tx:tx + 32].astype(float)  # window set by the grey levels under the cue
    wlo, whi = float(np.percentile(reg, 1)) - 24, min(255.0, float(np.percentile(reg, 99)) + 24)
    fig = plt.figure(figsize=(FULL, 3.75), layout="constrained")
    gs = fig.add_gridspec(2, 4)
    changed = {}
    for k, (title, im, kind) in enumerate(imgs):
        a1 = fig.add_subplot(gs[0, k])
        a1.imshow(im[lo_c:hi_c, lo_c:hi_c], cmap="gray", vmin=0, vmax=255, interpolation="none")
        a2 = fig.add_subplot(gs[1, k])
        a2.imshow(im[zy:zy + zs, zx:zx + zs], cmap="gray", vmin=wlo, vmax=whi, interpolation="nearest")
        for a in (a1, a2):
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.5)
        size = ss.BOX[kind] if kind else 32
        bx, by = ss.box_position(sid, size)
        ls = "-" if kind else (0, (2, 1.5))
        a1.add_patch(Rectangle((bx - lo_c - 1.5, by - lo_c - 1.5), size + 2, size + 2, fill=False, ec=CUE_BOX, lw=0.8, ls=ls))
        a1.add_patch(Rectangle((zx - lo_c - 0.5, zy - lo_c - 0.5), zs, zs, fill=False, ec="white", lw=0.5, ls=(0, (1, 1))))
        a2.add_patch(Rectangle((bx - zx - 1.5, by - zy - 1.5), size + 2, size + 2, fill=False, ec=CUE_BOX, lw=1.0, ls=ls))
        a1.set_title(title, fontsize=8)
        if k == 0:
            a1.set_ylabel("Network input (224 px)")
            a2.set_ylabel("Zoom (64 px)")
        if kind:
            diff = im.astype(int) - clean.astype(int)
            changed[kind] = {"pixels_changed": int((diff != 0).sum()), "box_pixels": size * size,
                             "max_abs_change": int(np.abs(diff).max()), "box_xy_256": [bx, by]}
    box_mean = float(clean[ty:ty + 32, tx:tx + 32].mean())
    nums = {"subject_id": sid, "texture_box_mean_grey": round(box_mean, 1), "zoom_window_grey": [round(wlo), round(whi)],
            "zoom_region_xy_256": [zx, zy, zs], "cues": changed}
    save(fig, "planted_cues.png", FULL,
         f"The three planted cues on one osteoporosis radiograph of the study cohort ({sid}). Top: the 224-pixel network "
         f"input without a cue and with the marker (24 × 24-pixel white square), faint (32 × 32-pixel patch brightened by 16 "
         f"grey levels) and texture (32 × 32-pixel pattern of ±8 grey levels; the code's 2-pixel 'checkerboard', "
         f"((i + j) div 2) mod 2, forms diagonal stripes 2 pixels wide) cues, all clipped to 0–255; the yellow "
         f"square outlines the cue (dashed: where the cue would be placed) and the dotted white square the zoomed region. "
         f"Bottom: the 64 × 64-pixel region around the cue magnified, shown with a narrowed grey-level window "
         f"({round(wlo)}–{round(whi)}) shared by the four panels so that the faint and texture cues are visible; the top "
         f"row uses the full range 0–255. The cue position is random but fixed per participant; here it lies on bone "
         f"(mean grey level {box_mean:.0f}).", nums)


# ================================================================== detection rates
def fig_detection() -> None:
    ss, runs = _cue_runs()
    s = json.load(open(RES / "shortcut_study" / "summary.json", encoding="utf-8"))
    c = ss.load_cohort()
    ids = [str(v) for v in c["subject_ids"]]
    pos_ids = [sid for sid, l in zip(ids, c["labels"]) if l == 1]
    # cue placement split (post hoc): texture box on near-black background if its mean grey level < 20 in the clean image
    bg = {}
    for sid in pos_ids:
        x, y = ss.box_position(sid, ss.BOX["texture"])
        bg[sid] = float(c["images"][ids.index(sid)][y:y + 32, x:x + 32].mean()) < 20
    cues = ["marker", "faint", "texture"]
    run_names = ["primary", "repeat1", "repeat2"]

    def rate(run, cond, cue, m, subset=None):
        per = runs[run][cond]
        sids = [x for x in pos_ids if subset is None or subset(x)]
        assert all(x in per for x in sids), (run, cond)
        return float(np.mean([bool(per[x][f"{m}__{cue}__hit"]) for x in sids])), len(sids)

    cue_rate, ctl_rate = {}, {}
    for cue in cues:
        for m, _, _ in METHODS:
            cue_rate[cue, m] = np.array([rate(r, cue, cue, m)[0] for r in run_names])
            ctl_rate[cue, m] = np.array([rate(r, "clean", cue, m)[0] for r in run_names])
            for r, v in zip(run_names, cue_rate[cue, m]):  # cross-check against the saved summary
                assert abs(v - s["repeats"][r]["hit_rate"][cue][m]) < 1e-9, (r, cue, m)
    groups = {"anatomy": lambda x: not bg[x], "background": lambda x: bg[x]}
    split, split_ctl, split_n, split_counts = {}, {}, {}, {}
    for g, f in groups.items():
        for m, _, _ in METHODS:
            vals = [rate(r, "texture", "texture", m, f) for r in run_names]
            split[g, m] = np.array([v for v, _ in vals])
            split_n[g] = vals[0][1]
            split_counts[g, m] = [round(v * n) for v, n in vals]
            split_ctl[g, m] = np.array([rate(r, "clean", "texture", m, f)[0] for r in run_names])

    fig = plt.figure(figsize=(FULL, 2.85), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 2.15])
    offs = {"grad_cam": -0.25, "integrated_gradients": 0.0, "occlusion": 0.25}

    def draw(ax, keys, get, get_ctl, labels):
        for gi, key in enumerate(keys):
            for m, _, col in METHODS:
                x = gi + offs[m] - 0.04
                v = get(key, m)
                ax.scatter(np.full(3, x - 0.055), v, s=5, color=col, alpha=0.5, lw=0, zorder=3)
                ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=4, color=col, elinewidth=0.9, capsize=2,
                            capthick=0.9, zorder=4)
                w = get_ctl(key, m)
                ax.scatter(x + 0.085, w.mean(), marker="o", s=16, facecolor="white", ec=col, lw=0.9, zorder=4)
        ax.axhline(0.5, ls=":", lw=0.9, color=INK, zorder=1)
        ax.set_xticks(range(len(keys)), labels)
        ax.set_xlim(-0.5, len(keys) - 0.5)
        ax.set_ylim(-0.035, 1.0)
        ax.yaxis.grid(True, color="#EBEBEB", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for gi in range(1, len(keys)):
            ax.axvline(gi - 0.5, color="#DDDDDD", lw=0.5, zorder=0)

    a = fig.add_subplot(gs[0, 0])
    draw(a, cues, lambda k, m: cue_rate[k, m], lambda k, m: ctl_rate[k, m],
         [f"{k.capitalize()}\n(n = {len(pos_ids)})" for k in cues])
    a.set_ylabel("Pointing hit rate")
    panel_label(a, "(a)", x=-0.1)
    b = fig.add_subplot(gs[0, 1], sharey=a)
    draw(b, ["anatomy", "background"], lambda k, m: split[k, m], lambda k, m: split_ctl[k, m],
         [f"Texture, cue on\nanatomy (n = {split_n['anatomy']})", f"Texture, cue on\nbackground (n = {split_n['background']})"])
    plt.setp(b.get_yticklabels(), visible=False)
    panel_label(b, "(b)", x=-0.04)
    handles = [Line2D([], [], ls="", marker="s", ms=5, color=col, label=lab) for _, lab, col in METHODS]
    handles += [Line2D([], [], ls="-", marker="o", ms=4, color=GREY, label="Model trained with the cue (mean ± SD)"),
                Line2D([], [], ls="", marker="o", ms=2.6, color=GREY, alpha=0.6, label="Single run"),
                Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=GREY, mew=0.9, label="Model trained without the cue (mean)"),
                Line2D([], [], ls=":", color=INK, lw=0.9, label=r"Detection threshold $\eta = 0.5$")]
    fig.legend(handles=handles, loc="outside upper center", ncols=3)

    r3 = lambda v: round(float(v), 3)
    nums = {"runs": 3, "n_positive": len(pos_ids),
            "hit_rate": {k: {m: {"mean": r3(cue_rate[k, m].mean()), "sd": r3(cue_rate[k, m].std(ddof=1)),
                                 "runs": [r3(v) for v in cue_rate[k, m]]} for m, _, _ in METHODS} for k in cues},
            "control_hit_rate": {k: {m: {"mean": r3(ctl_rate[k, m].mean()), "sd": r3(ctl_rate[k, m].std(ddof=1)),
                                         "runs": [r3(v) for v in ctl_rate[k, m]]} for m, _, _ in METHODS} for k in cues},
            "auc_with_cue": {k: {"mean": r3(np.mean([s["repeats"][r]["auc_with_artifact"][k] for r in run_names])),
                                 "sd": r3(np.std([s["repeats"][r]["auc_with_artifact"][k] for r in run_names], ddof=1))} for k in cues},
            "auc_without_cue": {k: {"mean": r3(np.mean([s["repeats"][r]["auc_without_artifact"][k] for r in run_names])),
                                    "sd": r3(np.std([s["repeats"][r]["auc_without_artifact"][k] for r in run_names], ddof=1))} for k in cues},
            "texture_split": {g: {"n_per_run": split_n[g],
                                  **{m: {"hits_per_run": split_counts[g, m], "hits_total": int(sum(split_counts[g, m])),
                                         "n_total": 3 * split_n[g], "mean": r3(split[g, m].mean()),
                                         "sd": r3(split[g, m].std(ddof=1)), "control_mean": r3(split_ctl[g, m].mean())}
                                     for m, _, _ in METHODS}} for g in groups},
            "background_rule": "mean grey level of the 32 x 32 texture box in the clean 256-px image < 20"}
    h, ctl, sp = nums["hit_rate"], nums["control_hit_rate"], nums["texture_split"]
    f2 = lambda d: f"{d['mean']:.2f} ± {d['sd']:.2f}"
    g, i, o = "grad_cam", "integrated_gradients", "occlusion"
    save(fig, "detection_rates.png", FULL,
         f"Pointing hit rate per attribution method and cue, averaged over the three training runs (mean ± SD; filled "
         f"markers with error bars; small dots are the single runs), compared with the same images and cue positions explained "
         f"by a model trained without the cue (hollow markers, mean over the three runs). (a) All {len(pos_ids)} osteoporosis "
         f"images per run, cues in the order of Table V. Marker: Grad-CAM {f2(h['marker'][g])}, Integrated Gradients "
         f"{f2(h['marker'][i])}, Occlusion {f2(h['marker'][o])}; faint: {f2(h['faint'][g])}, {f2(h['faint'][i])}, "
         f"{f2(h['faint'][o])}; texture: {f2(h['texture'][g])}, {f2(h['texture'][i])}, {f2(h['texture'][o])}; model trained without "
         f"the cue at the texture positions: {ctl['texture'][g]['mean']:.2f}, {ctl['texture'][i]['mean']:.2f}, "
         f"{ctl['texture'][o]['mean']:.2f}. Only the texture cue met "
         f"the learning criterion (AUC {f2(nums['auc_with_cue']['texture'])} with the cue, "
         f"{f2(nums['auc_without_cue']['texture'])} without it). (b) Texture cue split post hoc by placement: cue on anatomy "
         f"(n = {sp['anatomy']['n_per_run']} per run) or on near-black background (mean grey level of the cue region below 20 in "
         f"the unmodified image, n = {sp['background']['n_per_run']} per run). Hits summed over the three runs, on anatomy: "
         f"Grad-CAM {sp['anatomy'][g]['hits_total']}/{sp['anatomy'][g]['n_total']}, Integrated Gradients "
         f"{sp['anatomy'][i]['hits_total']}/{sp['anatomy'][i]['n_total']}, Occlusion {sp['anatomy'][o]['hits_total']}/"
         f"{sp['anatomy'][o]['n_total']}; on background: {sp['background'][g]['hits_total']}/{sp['background'][g]['n_total']}, "
         f"{sp['background'][i]['hits_total']}/{sp['background'][i]['n_total']}, {sp['background'][o]['hits_total']}/"
         f"{sp['background'][o]['n_total']}. The dotted line marks the detection threshold η = 0.5.", nums)


if __name__ == "__main__":
    fig_pipeline()
    fig_dataset()
    fig_protocol()
    fig_trust()
    fig_cues()
    fig_detection()
    if MANIFEST is not None:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        json.dump(info, open(MANIFEST, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("wrote", MANIFEST)
