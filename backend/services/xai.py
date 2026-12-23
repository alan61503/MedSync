"""Model attribution (XAI) methods shared by the app and the research evaluation.

All methods take a model, a preprocessed input `x` of shape [1, C, H, W] and a target class, and return a
non-negative [H, W] numpy map scaled to [0, 1] (evidence *for* the target class; 0 = none).

  * grad_cam              — Selvaraju et al., ICCV 2017 (gradient-weighted class activation map).
  * integrated_gradients  — Sundararajan et al., ICML 2017 (path integral from a baseline image).
  * occlusion             — Zeiler & Fergus, ECCV 2014 (drop in target probability when a patch is hidden).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

METHODS = ("grad_cam", "integrated_gradients", "occlusion")
METHOD_LABELS = {
    "grad_cam": "Grad-CAM",
    "integrated_gradients": "Integrated Gradients",
    "occlusion": "Occlusion sensitivity",
}


def _normalise(a: torch.Tensor | np.ndarray) -> np.ndarray:
    a = np.asarray(a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else a, dtype=np.float32)
    a = np.maximum(a, 0.0)
    m = a.max()
    return a / m if m > 0 else a


def _target_prob(model: nn.Module, x: torch.Tensor, target: int) -> torch.Tensor:
    return torch.softmax(model(x), dim=1)[:, target]


def grad_cam(model: nn.Module, x: torch.Tensor, target: int, layer: nn.Module) -> np.ndarray:
    model.eval()
    acts, grads = {}, {}
    fwd = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    bwd = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    try:
        with torch.enable_grad():
            model.zero_grad()
            xin = x.clone().requires_grad_(True)
            model(xin)[0, target].backward()
        cam = torch.relu((grads["g"].mean(dim=(2, 3), keepdim=True) * acts["a"]).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    finally:
        fwd.remove()
        bwd.remove()
    return _normalise(cam)


def integrated_gradients(
    model: nn.Module, x: torch.Tensor, target: int, baseline: torch.Tensor, steps: int = 32, batch: int = 16,
) -> np.ndarray:
    model.eval()
    alphas = (torch.arange(steps, dtype=x.dtype, device=x.device) + 0.5) / steps  # midpoint Riemann sum
    total = torch.zeros_like(x)
    for i in range(0, steps, batch):
        a = alphas[i:i + batch].view(-1, 1, 1, 1)
        path = (baseline + a * (x - baseline)).requires_grad_(True)
        with torch.enable_grad():
            model.zero_grad()
            _target_prob(model, path, target).sum().backward()
        total += path.grad.sum(0, keepdim=True)
    attr = ((x - baseline) * total / steps).sum(1)[0]  # sum over channels
    return _normalise(attr)


@torch.inference_mode()
def occlusion(
    model: nn.Module, x: torch.Tensor, target: int, baseline: torch.Tensor,
    patch: int = 32, stride: int = 16, batch: int = 32,
) -> np.ndarray:
    model.eval()
    h, w = x.shape[-2:]
    p0 = _target_prob(model, x, target).item()
    heat = torch.zeros(h, w, device=x.device)
    count = torch.zeros(h, w, device=x.device)
    boxes = [(r, c) for r in range(0, h - patch + 1, stride) for c in range(0, w - patch + 1, stride)]
    for i in range(0, len(boxes), batch):
        chunk = boxes[i:i + batch]
        xs = x.repeat(len(chunk), 1, 1, 1)
        for j, (r, c) in enumerate(chunk):
            xs[j, :, r:r + patch, c:c + patch] = baseline[0, :, r:r + patch, c:c + patch]
        drops = p0 - _target_prob(model, xs, target)
        for j, (r, c) in enumerate(chunk):
            heat[r:r + patch, c:c + patch] += drops[j]
            count[r:r + patch, c:c + patch] += 1
    return _normalise(heat / count.clamp(min=1))


def display_scale(a: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    """Visualisation only: scale by the given percentile of positive values and clip to [0, 1].

    Max-normalised pixel attributions (e.g. Integrated Gradients) are dominated by a few extreme pixels and
    render almost invisibly; metrics must always use the raw maps.
    """
    pos = a[a > 0]
    if not pos.size:
        return a
    return np.clip(a / np.percentile(pos, percentile), 0.0, 1.0).astype(np.float32)


# Visualisation smoothing per method, in model-input pixels: about half the method's native resolution cell
# (Grad-CAM: one layer4 cell = 32 px at 224; Occlusion: stride 16 px). Integrated Gradients is pixel-level.
_DISPLAY_SIGMA = {"grad_cam": 12.0, "occlusion": 8.0, "integrated_gradients": 2.0}


def display_map(a: np.ndarray, method: str) -> np.ndarray:
    """Visualisation only: a smooth [0, 1] map for rendering an attribution at model-input resolution.

    Removes the diamond/block artefacts of upsampling a coarse map, lets the map fade out at the input
    border instead of stopping abruptly, and (for pixel-level methods) applies percentile scaling so the
    map is visible. Metrics must always use the raw map from `attribute`.
    """
    from scipy.ndimage import gaussian_filter

    a = np.asarray(a, dtype=np.float32)
    if method == "integrated_gradients":
        a = display_scale(a)
    a = gaussian_filter(a, sigma=_DISPLAY_SIGMA.get(method, 4.0), mode="constant")
    m = a.max()
    return (a / m).astype(np.float32) if m > 0 else a


def attribute(method: str, model: nn.Module, x: torch.Tensor, target: int, layer: nn.Module, baseline: torch.Tensor) -> np.ndarray:
    if method == "grad_cam":
        return grad_cam(model, x, target, layer)
    if method == "integrated_gradients":
        return integrated_gradients(model, x, target, baseline)
    if method == "occlusion":
        return occlusion(model, x, target, baseline)
    raise ValueError(f"Unknown XAI method: {method}")
