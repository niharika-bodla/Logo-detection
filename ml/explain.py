"""Grad-CAM (Selvaraju et al., 2017) for the trained CNNs, and PNG helpers.

A heatmap shows where the trained network's evidence for its predicted class is
concentrated. It is model attention, not visual proof of forgery.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np


def gradcam(model, x, target_layer, class_idx: int) -> np.ndarray:
    """Return an HxW map in [0, 1] at the input resolution for one image tensor x (1xCxHxW)."""
    store = {}

    def hook(_module, _inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = target_layer.register_forward_hook(hook)
    try:
        model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)  # works even when backbone weights are frozen
        model(x)[0, class_idx].backward()
    finally:
        handle.remove()
    act, grad = store["act"][0].detach(), store["grad"][0].detach()
    weights = grad.mean(dim=(1, 2))
    cam = (weights[:, None, None] * act).sum(0).clamp(min=0).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cv2.resize(cam.astype(np.float32), (x.shape[3], x.shape[2]), interpolation=cv2.INTER_LINEAR)


def overlay(canvas_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (canvas_rgb.astype(np.float32) * (1 - alpha) + heat.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)


def png_base64(rgb_or_gray: np.ndarray) -> str:
    img = rgb_or_gray if rgb_or_gray.ndim == 2 else cv2.cvtColor(rgb_or_gray, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")
