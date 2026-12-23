#!/usr/bin/env python3
"""Inference and explanations for the osteoporosis ResNet-50 trained on real radiographs.

The model, its preprocessing config (`<name>.json`) and model card are produced by
`python -m backend.research.cv_study --train-final` (optionally `--input bone`). Select the deployed model with
the MEDSYNC_MODEL environment variable (default: the full-image primary model). Preprocessing here must stay
identical to cv_study (load_images + transforms(train=False)); backend/tests/test_research.py checks this.
"""

import json
import os
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from backend.services.bone_mask import apply_bone_mask, bone_mask
from backend.services.xai import METHOD_LABELS, METHODS, attribute, display_map

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
REPO_ROOT = MODELS_DIR.parents[1]
DEFAULT_MODEL = "resnet50_real_normal_vs_osteoporosis"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

_MODEL = None
_CONFIG: dict | None = None
_LOAD_LOCK = threading.Lock()


def model_name() -> str:
    return os.environ.get("MEDSYNC_MODEL", DEFAULT_MODEL)


def model_config() -> dict:
    """Preprocessing config written next to the weights by cv_study (defaults match the full-image model)."""
    global _CONFIG
    if _CONFIG is None:
        path = MODELS_DIR / f"{model_name()}.json"
        cfg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        _CONFIG = {"input_mode": "full", "load_size": 256, "input_size": 224, **cfg}
    return _CONFIG


def load_finetuned_model():
    """Load the model once (thread-safe). Returns None if the weights are unavailable."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    with _LOAD_LOCK:
        if _MODEL is not None:
            return _MODEL
        path = MODELS_DIR / f"{model_name()}.pt"
        if not path.exists():
            # An untrained network would produce meaningless scores, so refuse to guess.
            print(f"[!] Model file not found: {path} (run `python -m backend.research.cv_study --train-final`)")
            return None
        try:
            from torchvision.models import resnet50

            model = resnet50(weights=None)
            model.fc = nn.Linear(model.fc.in_features, 2)
            model.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True))
            model.eval()
            print(f"[+] Loaded model from {path}")
            _MODEL = model
        except Exception as e:
            print(f"[-] Error loading model: {e}")
            return None
    return _MODEL


def _to_grayscale_image(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image if image.mode == "L" else image.convert("L")
    if isinstance(image, (str, Path)):
        with Image.open(str(image)) as img:
            return img.convert("L")
    # numpy array, grayscale in [0, 1]
    arr = np.asarray(image, dtype=np.float32)
    return Image.fromarray(np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8))


def _crop(arr: np.ndarray) -> np.ndarray:
    cfg = model_config()
    off = (cfg["load_size"] - cfg["input_size"]) // 2
    return arr[off:off + cfg["input_size"], off:off + cfg["input_size"]]


def _resized(image) -> np.ndarray:
    cfg = model_config()
    size = cfg["load_size"]
    return np.asarray(_to_grayscale_image(image).resize((size, size), Image.Resampling.BILINEAR))


def _tensor(arr_uint8: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(arr_uint8.astype(np.float32) / 255.0).unsqueeze(0).expand(3, -1, -1)
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def preprocess(image) -> torch.Tensor:
    """Grayscale -> bilinear resize -> [bone mask] -> center crop -> 3 channels -> ImageNet normalisation. [3, H, W]."""
    arr = _resized(image)
    if model_config()["input_mode"] == "bone":
        arr = apply_bone_mask(arr)
    return _tensor(_crop(arr))


def _baseline() -> torch.Tensor:
    size = model_config()["input_size"]
    return _tensor(np.zeros((size, size), dtype=np.uint8)).unsqueeze(0)


def get_osteoporosis_score(image) -> float | None:
    """Osteoporosis probability [0, 1] for a PIL image, image path, or grayscale [0,1] array; None if unavailable."""
    try:
        model = load_finetuned_model()
        if model is None:
            return None
        with torch.inference_mode():
            probs = torch.softmax(model(preprocess(image).unsqueeze(0)), dim=1)
        return float(probs[0, 1].item())
    except Exception as e:
        print(f"✗ Inference error: {e}")
        return None


def explain(image, method: str = "grad_cam") -> dict | None:
    """Attribution map for the model's predicted class, mapped onto the full image, plus plausibility indicators.

    Returns {"map": raw [H, W] in [0, 1], "display": smoothed [H, W] in [0, 1] for rendering only, "method", "label",
    "target_class", "bone_fraction", "bone_area_fraction"} or None.
    The model sees the central input_size/load_size of the resized image, so the map covers that region only.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown XAI method '{method}'. Choose one of: {', '.join(METHODS)}")
    model = load_finetuned_model()
    if model is None:
        return None
    gray = _to_grayscale_image(image)
    x = preprocess(gray).unsqueeze(0)
    with torch.inference_mode():
        target = int(torch.softmax(model(x), dim=1)[0].argmax())
    a = attribute(method, model, x, target, model.layer4, _baseline())

    mask = bone_mask(_crop(_resized(gray)))
    total = a.sum()
    cfg = model_config()
    w, h = gray.size
    ratio = (cfg["load_size"] - cfg["input_size"]) / 2 / cfg["load_size"]
    x0, y0 = round(w * ratio), round(h * ratio)
    cw, ch = w - 2 * x0, h - 2 * y0
    def to_full(m: np.ndarray, resample) -> np.ndarray:
        crop_map = np.asarray(Image.fromarray(m.astype(np.float32)).resize((cw, ch), resample))
        full = np.zeros((h, w), dtype=np.float32)
        full[y0:y0 + ch, x0:x0 + cw] = np.clip(crop_map, 0, None)
        return full / full.max() if full.max() > 0 else full

    return {
        "map": to_full(a, Image.Resampling.BILINEAR),
        "display": np.clip(to_full(display_map(a, method), Image.Resampling.BICUBIC), 0.0, 1.0),
        "method": method,
        "label": METHOD_LABELS[method],
        "target_class": target,
        "bone_fraction": float((a * mask).sum() / total) if total > 0 else None,
        "bone_area_fraction": float(mask.mean()),
    }


def research_summary() -> dict:
    """Cross-validated performance and XAI evaluation of the deployed model (from its results directory), if available."""
    results_dir = model_config().get("results_dir")
    if not results_dir:
        return {}
    root = REPO_ROOT / results_dir
    out: dict = {"results_dir": results_dir}
    try:
        s = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        pooled = s["results"]["pooled"]
        out["cv_auc"] = {m: {"auc": pooled[m]["metrics"]["auc"], "ci95": pooled[m]["ci95"]["auc"]}
                         for m in ("resnet50_finetuned", "hybrid_deployed", "age_logreg") if m in pooled}
        out["n_images"] = s["cohort"]["n_included"]
    except (OSError, KeyError, ValueError):
        pass
    try:
        x = json.loads((root / "xai_summary.json").read_text(encoding="utf-8"))
        out["xai"] = {
            m: {
                "sanity_abs_rank_corr": v.get("randomisation_abs_rank_corr", {}).get("mean"),
                "passes_sanity": v.get("passes_sanity"),
                "faithful": v.get("faithful"),
                "insertion_minus_deletion": v.get("insertion_minus_deletion", {}).get("mean"),
                "bone_enrichment": v["bone_enrichment"].get("mean"),
            }
            for m, v in x["overall"]["methods"].items()
        }
    except (OSError, KeyError, ValueError):
        pass
    return out
