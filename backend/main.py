"""FastAPI backend for WBC Nucleus & Cytoplasm Segmentation (Classical DIP).

Runs the exact tuned pipeline from evaluate_raabin.py:
- Preprocessing: 2D Median Filter (3x3)
- Whole WBC mask: 0.5 * S + 0.5 * (R+B-2G), threshold = 0.7 * Otsu,
  morphological close/fill/open + largest connected component
- Nucleus mask: 0.6 * a* + 0.4 * S, threshold = 1.1 * Otsu + cleanup
- Cytoplasm mask: pred_wbc & ~pred_nuc
"""

import base64
import io
import math
import time
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from scipy import ndimage

app = FastAPI(
    title="WBC DIP Segmentation API",
    description="Classical Digital Image Processing backend for WBC Nucleus & Cytoplasm Segmentation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def rgb2lab_a_channel(img_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to CIE L*a*b* a* channel (D65)."""
    rgb = img_rgb.astype(np.float64) / 255.0
    mask = rgb > 0.04045
    rgb_lin = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)

    r, g, b = rgb_lin[..., 0], rgb_lin[..., 1], rgb_lin[..., 2]
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750

    x /= 0.95047
    y /= 1.00000

    delta = 6.0 / 29.0
    delta3 = delta ** 3

    def f(t):
        return np.where(t > delta3, np.cbrt(t), t / (3.0 * delta ** 2) + 4.0 / 29.0)

    return 500.0 * (f(x) - f(y))


def mat2gray(arr: np.ndarray) -> np.ndarray:
    mn = arr.min()
    mx = arr.max()
    if mx - mn == 0:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - mn) / (mx - mn)


def otsu_threshold(arr_01: np.ndarray, nbins: int = 256) -> float:
    hist, _ = np.histogram(arr_01.ravel(), bins=nbins, range=(0.0, 1.0))
    total = arr_01.size
    if total == 0:
        return 0.0
    prob = hist.astype(np.float64) / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(nbins))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = (mu_t * omega - mu) ** 2 / denom
    sigma_b2 = np.nan_to_num(sigma_b2, nan=-1.0, posinf=-1.0, neginf=-1.0)
    max_val = sigma_b2.max()
    idx = np.mean(np.where(sigma_b2 == max_val)[0])
    return (idx + 0.5) / nbins


def disk_selem(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (x * x + y * y) <= (radius * radius)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    structure = np.ones((3, 3), dtype=bool)
    labeled, num_features = ndimage.label(mask, structure=structure)
    if num_features == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == sizes.argmax()


def bwareaopen(mask: np.ndarray, min_size: int) -> np.ndarray:
    structure = np.ones((3, 3), dtype=bool)
    labeled, num_features = ndimage.label(mask, structure=structure)
    if num_features == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labeled]


def rgb_to_hsv_s(img_rgb: np.ndarray) -> np.ndarray:
    rgb = img_rgb.astype(np.float64) / 255.0
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    delta = cmax - cmin
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(cmax == 0, 0.0, delta / cmax)
    return s


SELEM_DISK3 = disk_selem(3)
SELEM_DISK5 = disk_selem(5)


def segment_wbc(img_rgb: np.ndarray):
    t0 = time.perf_counter()

    # Preprocessing: 2D Median Filter (3x3)
    img_filt = np.empty_like(img_rgb)
    for c in range(3):
        img_filt[..., c] = ndimage.median_filter(img_rgb[..., c], size=3)

    a_norm = mat2gray(rgb2lab_a_channel(img_filt))
    s_ch = rgb_to_hsv_s(img_filt)

    # Nucleus mask: 0.6 * a* + 0.4 * S, threshold = 1.1 * Otsu + cleanup
    nuc_feat = mat2gray(0.6 * a_norm + 0.4 * s_ch)
    pred_nuc = nuc_feat > (1.1 * otsu_threshold(nuc_feat))
    pred_nuc = ndimage.binary_fill_holes(pred_nuc)
    pred_nuc = ndimage.binary_opening(pred_nuc, structure=SELEM_DISK3)
    pred_nuc = bwareaopen(pred_nuc, 150)

    # Whole WBC mask: 0.5 * S + 0.5 * (R+B-2G), threshold = 0.7 * Otsu
    rgb_f = img_filt.astype(np.float64) / 255.0
    rb_2g = mat2gray(np.clip(rgb_f[..., 0] + rgb_f[..., 2] - 2.0 * rgb_f[..., 1], 0.0, None))
    wbc_feat = mat2gray(0.5 * s_ch + 0.5 * rb_2g)
    pred_wbc = wbc_feat > (0.7 * otsu_threshold(wbc_feat))
    pred_wbc = ndimage.binary_closing(pred_wbc, structure=SELEM_DISK5)
    pred_wbc = ndimage.binary_fill_holes(pred_wbc)
    pred_wbc = ndimage.binary_opening(pred_wbc, structure=SELEM_DISK3)
    pred_wbc = bwareaopen(pred_wbc, 500)
    pred_wbc = keep_largest_component(pred_wbc)
    pred_wbc = pred_wbc | pred_nuc

    # Cytoplasm mask: pred_wbc & ~pred_nuc
    pred_cyto = bwareaopen(pred_wbc & (~pred_nuc), 50)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return pred_nuc, pred_cyto, pred_wbc, elapsed_ms


def compute_morphology(pred_nuc: np.ndarray, pred_cyto: np.ndarray, pred_wbc: np.ndarray):
    nuc_area = int(pred_nuc.sum())
    cyto_area = int(pred_cyto.sum())
    wbc_area = int(pred_wbc.sum())

    nc_ratio: Optional[float] = round(nuc_area / cyto_area, 3) if cyto_area > 0 else None

    nuc_main = keep_largest_component(pred_nuc)
    area_main = float(nuc_main.sum())
    circularity = 0.0
    solidity = 0.0
    eccentricity = 0.0

    if area_main > 0:
        eroded = ndimage.binary_erosion(nuc_main)
        boundary = nuc_main & (~eroded)
        perimeter = float(boundary.sum())
        if perimeter > 0:
            circularity = min((4.0 * math.pi * area_main) / (perimeter * perimeter), 1.0)

        ys, xs = np.nonzero(nuc_main)
        bbox_area = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
        if bbox_area > 0:
            solidity = min(area_main / bbox_area, 1.0)
            try:
                from scipy.spatial import ConvexHull
                pts = np.column_stack((xs, ys))
                if len(pts) >= 3:
                    hull = ConvexHull(pts)
                    if hull.volume > 0:
                        solidity = min(area_main / float(hull.volume), 1.0)
            except Exception:
                pass

        dy = ys - ys.mean()
        dx = xs - xs.mean()
        mu20 = np.mean(dx * dx)
        mu02 = np.mean(dy * dy)
        mu11 = np.mean(dx * dy)
        common = math.sqrt(max((mu20 - mu02) ** 2 + 4.0 * (mu11 ** 2), 0.0))
        lam1 = (mu20 + mu02 + common) * 0.5
        lam2 = max((mu20 + mu02 - common) * 0.5, 0.0)
        if lam1 > 0:
            eccentricity = math.sqrt(max(1.0 - (lam2 / lam1), 0.0))

    return {
        "nucleus_area": nuc_area,
        "cytoplasm_area": cyto_area,
        "wbc_area": wbc_area,
        "nc_ratio": nc_ratio,
        "circularity": round(circularity, 3),
        "solidity": round(solidity, 3),
        "eccentricity": round(eccentricity, 3),
    }


def make_overlay(img_rgb: np.ndarray, pred_nuc: np.ndarray, pred_cyto: np.ndarray) -> np.ndarray:
    overlay = img_rgb.copy()
    cyto_edge = ndimage.binary_dilation(pred_cyto & (~ndimage.binary_erosion(pred_cyto)), iterations=1)
    nuc_edge = ndimage.binary_dilation(pred_nuc & (~ndimage.binary_erosion(pred_nuc)), iterations=1)
    overlay[cyto_edge] = [22, 163, 74]  # green
    overlay[nuc_edge] = [220, 38, 38]   # red
    return overlay


def encode_png_b64(arr_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def rule_based_assessment(metrics: dict) -> dict:
    nc = metrics["nc_ratio"]
    circ = metrics["circularity"]
    if nc is None:
        return {
            "category": "No Cytoplasm Detected — Indeterminate N:C Ratio",
            "level": "warning",
            "message": "Sparse or absent cytoplasm mask (educational DIP indicator only — not a medical diagnosis).",
        }
    if nc > 2.5:
        return {
            "category": "Elevated N:C Ratio — Lymphocyte / Blast-like Morphology",
            "level": "alert",
            "message": f"High N:C ratio ({nc:.3f}) with circularity {circ:.3f}. Further review suggested. Rule-based educational DIP indicator only (not a medical diagnosis).",
        }
    if nc > 1.2:
        return {
            "category": "Moderately Elevated N:C Ratio — Monocyte / Large Lymphocyte-like",
            "level": "info",
            "message": f"Moderate N:C ratio ({nc:.3f}) with circularity {circ:.3f}. Rule-based educational DIP indicator only (not a medical diagnosis).",
        }
    return {
        "category": "Normal Mature-like Range (Granulocyte-like Morphology)",
        "level": "normal",
        "message": f"Balanced N:C ratio ({nc:.3f}) with circularity {circ:.3f}. Rule-based educational DIP indicator only (not a medical diagnosis).",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/segment")
async def segment(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        img_rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    pred_nuc, pred_cyto, pred_wbc, elapsed_ms = segment_wbc(img_rgb)
    metrics = compute_morphology(pred_nuc, pred_cyto, pred_wbc)
    overlay = make_overlay(img_rgb, pred_nuc, pred_cyto)

    nuc_vis = np.stack([(pred_nuc * 255).astype(np.uint8)] * 3, axis=-1)
    cyto_vis = np.stack([(pred_cyto * 255).astype(np.uint8)] * 3, axis=-1)

    return {
        "filename": file.filename or "uploaded_image.png",
        "original": encode_png_b64(img_rgb),
        "nucleus_mask": encode_png_b64(nuc_vis),
        "cytoplasm_mask": encode_png_b64(cyto_vis),
        "overlay": encode_png_b64(overlay),
        "nucleus_area": metrics["nucleus_area"],
        "cytoplasm_area": metrics["cytoplasm_area"],
        "wbc_area": metrics["wbc_area"],
        "nc_ratio": metrics["nc_ratio"],
        "circularity": metrics["circularity"],
        "solidity": metrics["solidity"],
        "eccentricity": metrics["eccentricity"],
        "processing_time_ms": round(elapsed_ms, 2),
        "assessment": rule_based_assessment(metrics),
    }
