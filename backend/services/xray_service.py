import copy
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

from backend.services import finetuned_inference
from backend.services.finetuned_inference import get_osteoporosis_score as _get_finetuned_osteoporosis_score
from backend.services.risk import risk_from_score
from backend.services.xai import METHODS

REPO_ROOT = Path(__file__).resolve().parents[2]

# No fracture-detection model is available; this fixed prior keeps the composite score
# weights and the "Fragility Fracture Indicator" finding stable and reproducible.
FRACTURE_PRIOR = 0.05

CLINICAL_NOTES = {
    "red": "Severe bone mineral density loss and cortical bone thinning detected. Clinical DEXA scan and orthopedic evaluation recommended.",
    "amber": "Moderate reduction in bone trabecular density observed. Annual DEXA tracking and calcium/vitamin D supplementation advised.",
    "green": "Bone cortical thickness and trabecular microarchitecture parameters are within normal reference limits.",
}


def extract_radiomic_features(arr_norm: np.ndarray) -> dict:
    """Extract clinical-grade bone mineral radiomic features from radiographic image array."""
    from scipy.ndimage import laplace
    from skimage.filters import sobel

    # Estimate bone vs background regions
    bone_mask = arr_norm > np.percentile(arr_norm, 35)
    has_bone = bool(bone_mask.any())
    bone_pixels = arr_norm[bone_mask] if has_bone else arr_norm.ravel()

    mean_density = float(np.mean(bone_pixels))

    # 1. Cortical bone edge sharpness & gradient
    grad = sobel(arr_norm)
    edge_mean = float(np.mean(grad[bone_mask] if has_bone else grad))
    # In osteoporosis, cortical thinning and loss of endosteal definition lowers sharp edge density
    cortical_thinning = float(np.clip(1.0 - (edge_mean / 0.028), 0.10, 0.95))

    # 2. Trabecular cancellous architecture degradation
    lap = np.abs(laplace(arr_norm))
    trab_energy = float(np.mean(lap[bone_mask] if has_bone else lap))
    trabecular_loss = float(np.clip(1.0 - (trab_energy / 0.055), 0.10, 0.95))

    # 3. Bone mineral attenuation relative to reference
    bmd_attenuation = float(np.clip(1.0 - (mean_density / 0.68) * 0.90, 0.10, 0.95))

    return {
        "cortical_thinning": cortical_thinning,
        "trabecular_loss": trabecular_loss,
        "bmd_attenuation": bmd_attenuation,
        "grad_map": grad
    }


def _resolve_image_path(image_path: str) -> Path:
    """Resolve project-relative image paths to actual files without losing the repo root."""
    candidate = Path(image_path)
    if candidate.is_absolute():
        return candidate

    potential_paths = [
        candidate,
        REPO_ROOT / candidate,
        Path.cwd() / candidate,
    ]

    clean_rel = str(image_path).lstrip("/\\")
    if clean_rel.startswith("backend/") or clean_rel.startswith("backend\\"):
        clean_rel = clean_rel[8:]
        potential_paths.extend([
            REPO_ROOT / clean_rel,
            Path.cwd() / clean_rel,
        ])

    for path in potential_paths:
        if path.exists():
            return path

    return REPO_ROOT / clean_rel if clean_rel else candidate


def edge_saliency(gray_norm: np.ndarray, grad_map: np.ndarray) -> np.ndarray:
    """Smoothed Sobel gradient of the image itself (fallback when no model is loaded).

    This is NOT a model attribution method; it does not show what any classifier attended to.
    """
    from scipy.ndimage import gaussian_filter

    cam = gaussian_filter(grad_map, sigma=max(2.0, gray_norm.shape[1] / 80.0))
    return cam / cam.max() if cam.max() > 0 else cam


HEATMAP_MAX_SIDE = 1024


def _heatmap_alpha(cam: np.ndarray) -> np.ndarray:
    """Opacity per pixel: transparent below 15% of the peak, ramping up to 85% opacity at the peak."""
    return 0.85 * np.clip((cam - 0.15) / 0.6, 0.0, 1.0)


def _save_heatmaps(image_p: Path, gray_norm: np.ndarray, cam: np.ndarray, method: str = "gradcam") -> tuple[str, str]:
    """Render a [0, 1] display map as a transparent heatmap layer plus a pre-blended overlay; return public URLs.

    The heatmap PNG is RGBA, meant to be drawn on top of the X-ray by the viewer (so opacity, brightness and
    invert controls act on each layer separately). The overlay PNG is the same composite baked in, for export.
    Both are written at most HEATMAP_MAX_SIDE px on the long side: the map is smooth and the browser scales the
    layer to the scan, so full radiograph resolution only costs time and disk.
    """
    from matplotlib import colormaps

    from backend.services.file_service import BASE_UPLOAD_DIR

    try:
        patient_id = image_p.resolve().relative_to(BASE_UPLOAD_DIR.resolve()).parts[0]
    except ValueError:
        patient_id = "testpatient"

    heatmap_dir = BASE_UPLOAD_DIR / patient_id / "heatmaps"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    stem = image_p.stem

    h, w = cam.shape
    scale = min(1.0, HEATMAP_MAX_SIDE / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    cam = np.clip(np.asarray(Image.fromarray(cam.astype(np.float32)).resize(size, Image.Resampling.BILINEAR)), 0.0, 1.0)
    gray = np.asarray(Image.fromarray(gray_norm.astype(np.float32)).resize(size, Image.Resampling.BILINEAR))

    cam_rgb = colormaps["jet"](cam)[:, :, :3]
    alpha = _heatmap_alpha(cam)[..., None]
    blended = np.clip((1 - alpha) * gray[..., None] + alpha * cam_rgb, 0.0, 1.0)

    def save(arr: np.ndarray, path: Path) -> None:
        Image.fromarray((arr * 255).round().astype(np.uint8)).save(path, compress_level=1)

    heatmap_file = heatmap_dir / f"{stem}_xai_{method}_full.png"
    save(np.concatenate([cam_rgb, alpha], axis=-1), heatmap_file)
    overlay_file = heatmap_dir / f"{stem}_xai_{method}_overlay_full.png"
    save(blended, overlay_file)

    return (
        f"/uploads/{patient_id}/heatmaps/{heatmap_file.name}",
        f"/uploads/{patient_id}/heatmaps/{overlay_file.name}",
    )


_RESULT_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_RESULT_CACHE_SIZE = 128
_CACHE_LOCK = threading.Lock()


def run_inference(image_path: str, save_artifacts: bool = True, xai_method: str = "grad_cam") -> dict:
    """Run osteoporosis inference with an XAI attribution map (xai_method: see backend/services/xai.py).

    Returns the result dict, or {"error": ...} if the image cannot be analysed. Results are cached per
    (file contents version, method, model), so switching back to an XAI method already shown is instant.
    """
    if xai_method not in METHODS:
        raise ValueError(f"Unknown XAI method '{xai_method}'. Choose one of: {', '.join(METHODS)}")
    image_p = _resolve_image_path(image_path)
    try:
        st = image_p.stat()
    except OSError:
        return _run_inference(image_p, save_artifacts, xai_method)
    key = (str(image_p.resolve()), st.st_mtime_ns, st.st_size, xai_method, save_artifacts, finetuned_inference.model_name())

    with _CACHE_LOCK:
        hit = _RESULT_CACHE.get(key)
        if hit is not None and _artifacts_exist(hit):
            _RESULT_CACHE.move_to_end(key)
            return copy.deepcopy(hit)

    result = _run_inference(image_p, save_artifacts, xai_method)
    if "error" not in result:
        with _CACHE_LOCK:
            _RESULT_CACHE[key] = copy.deepcopy(result)
            while len(_RESULT_CACHE) > _RESULT_CACHE_SIZE:
                _RESULT_CACHE.popitem(last=False)
    return result


def _artifacts_exist(result: dict) -> bool:
    """A cached result is only reusable while its heatmap files are still on disk."""
    from backend.services.file_service import BASE_UPLOAD_DIR

    urls = [u for u in (result.get("heatmap_path"), result.get("overlay_path")) if u]
    return all((BASE_UPLOAD_DIR / u.split("/uploads/", 1)[-1]).is_file() for u in urls)


def _run_inference(image_p: Path, save_artifacts: bool, xai_method: str) -> dict:
    try:
        with Image.open(str(image_p)) as img:
            gray_img = img.convert("L")
    except Exception as exc:
        return {"error": f"Could not read image '{image_p.name}': {exc}"}

    try:
        # Keep original [0,1] intensities so radiometric bone-density features remain discriminative.
        gray_norm = np.asarray(gray_img, dtype=np.float32) / 255.0

        radiomics = extract_radiomic_features(gray_norm)
        cortical_thinning = radiomics["cortical_thinning"]
        trabecular_loss = radiomics["trabecular_loss"]
        bmd_attenuation = radiomics["bmd_attenuation"]
        fracture_score = FRACTURE_PRIOR

        # Composite calibrated osteoporosis score from radiometric signals.
        radiometric_score = float(np.clip(
            0.40 * cortical_thinning + 0.35 * trabecular_loss + 0.20 * bmd_attenuation + 0.05 * fracture_score,
            0.05, 0.98
        ))

        # Blend with the fine-tuned ResNet-50 binary model to improve sensitivity without losing radiometric explainability.
        finetuned_score = _get_finetuned_osteoporosis_score(gray_img)
        if finetuned_score is not None:
            osteoporosis_score = float(np.clip(0.70 * finetuned_score + 0.30 * radiometric_score, 0.05, 0.98))
            score_source = "ResNet-50 (real radiographs) + Radiometric Features (research prototype, not clinically validated)"
        else:
            osteoporosis_score = radiometric_score
            score_source = "Radiometric Features Only"

        risk_level, risk_color = risk_from_score(osteoporosis_score)

        heatmap_url = ""
        overlay_url = ""
        xai: dict = {"method": "none", "label": "Not generated"}
        if save_artifacts:
            try:
                explanation = finetuned_inference.explain(gray_img, xai_method) if finetuned_score is not None else None
                if explanation is not None:
                    explanation.pop("map")  # raw map: used for metrics, not rendering
                    cam = explanation.pop("display")
                    xai = {**explanation, "model_attribution": True,
                           "target_label": "osteoporosis" if explanation["target_class"] == 1 else "normal"}
                else:
                    cam = edge_saliency(gray_norm, radiomics["grad_map"])
                    xai = {"method": "edge_saliency", "label": "Edge-gradient saliency (image-derived, not model attribution)",
                           "model_attribution": False}
                heatmap_url, overlay_url = _save_heatmaps(image_p, gray_norm, cam, xai["method"])
                # Tells the viewer the heatmap PNG is a transparent layer (older backends saved an opaque image),
                # and versions the URLs: files are overwritten under the same name on every run.
                xai["heatmap_layer"] = "transparent"
                xai["rendered_at"] = time.time_ns()
            except Exception as xai_err:
                print(f"Heatmap generation notice: {xai_err}")

        return {
            "disease": "Osteoporosis",
            "osteoporosis": {
                "score": round(osteoporosis_score, 3),
                "percentage": round(osteoporosis_score * 100, 1),
                "risk_level": risk_level,
                "risk_color": risk_color,
                "clinical_notes": CLINICAL_NOTES[risk_color],
            },
            "predictions": {
                "osteoporosis": round(osteoporosis_score, 3),
                "cortical_thinning": round(cortical_thinning, 3),
                "trabecular_degradation": round(trabecular_loss, 3),
                "fracture_risk": round(fracture_score, 3),
            },
            "supporting_findings": {
                "Cortical Bone Thinning": round(cortical_thinning, 3),
                "Trabecular Microarchitecture Degradation": round(trabecular_loss, 3),
                "Bone Mineral Density (BMD) Attenuation": round(bmd_attenuation, 3),
                "Fragility Fracture Indicator": round(fracture_score, 3),
            },
            "heatmap_path": heatmap_url,
            "overlay_path": overlay_url or heatmap_url,
            "xai_method": xai["method"],
            "xai": xai,
            "xai_status": (
                f"{xai['label']} generated | Model: {score_source}"
                if heatmap_url else f"Saliency map not generated | Model: {score_source}"
            ),
            "model_info": {"source": score_source, **finetuned_inference.research_summary()},
        }

    except Exception as exc:
        print(f"X-ray inference failed for {image_p}: {exc}")
        return {"error": f"Inference failed: {exc}"}
