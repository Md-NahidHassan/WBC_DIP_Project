"""Python equivalent of evaluate_raabin.m (Batch Evaluation on Raabin-WBC).

Uses only numpy, scipy, and Pillow (no OpenCV/scikit-image required).
"""

import glob
import os
import time
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def list_images(folder):
    exts = ("*.jpg", "*.png", "*.bmp", "*.tif")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
    return sorted(files)


def rgb2gray_matlab(img_rgb):
    """Match MATLAB rgb2gray weights (0.2989, 0.5870, 0.1140)."""
    r = img_rgb[..., 0].astype(np.float64)
    g = img_rgb[..., 1].astype(np.float64)
    b = img_rgb[..., 2].astype(np.float64)
    return 0.2989 * r + 0.5870 * g + 0.1140 * b


def rgb2lab_a_channel(img_rgb):
    """Convert uint8 RGB image to CIE L*a*b* a* channel (D65, matching MATLAB rgb2lab)."""
    rgb = img_rgb.astype(np.float64) / 255.0
    # sRGB inverse companding
    mask = rgb > 0.04045
    rgb_lin = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)

    # Linear RGB -> XYZ (D65)
    r, g, b = rgb_lin[..., 0], rgb_lin[..., 1], rgb_lin[..., 2]
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041

    # Normalize by D65 white point
    x /= 0.95047
    y /= 1.00000
    z /= 1.08883

    delta = 6.0 / 29.0
    delta3 = delta ** 3
    def f(t):
        return np.where(t > delta3, np.cbrt(t), t / (3.0 * delta ** 2) + 4.0 / 29.0)

    fx = f(x)
    fy = f(y)
    a_star = 500.0 * (fx - fy)
    return a_star


def mat2gray(arr):
    mn = arr.min()
    mx = arr.max()
    if mx - mn == 0:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - mn) / (mx - mn)


def otsu_threshold(arr_01, nbins=256):
    """Equivalent to MATLAB graythresh() on a [0, 1] array."""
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


def disk_selem(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y) <= (radius * radius)


def keep_largest_component(mask):
    """Keep only the largest 8-connected component."""
    structure = np.ones((3, 3), dtype=bool)
    labeled, num_features = ndimage.label(mask, structure=structure)
    if num_features == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == sizes.argmax()


def bwareaopen(mask, min_size):
    """Remove connected components smaller than min_size (8-connectivity, like MATLAB)."""
    structure = np.ones((3, 3), dtype=bool)
    labeled, num_features = ndimage.label(mask, structure=structure)
    if num_features == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labeled]


def dice_score(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0
    return (2.0 * inter) / denom


def iou_score(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return inter / union


def rgb_to_hsv_s(img_rgb):
    """Return HSV saturation channel in [0, 1]."""
    rgb = img_rgb.astype(np.float64) / 255.0
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    delta = cmax - cmin
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(cmax == 0, 0.0, delta / cmax)
    return s


def save_sample_preview(img_rgb, gt_gray, pred_nuc, pred_cyto, d_nuc, d_cyto, out_path):
    h, w = img_rgb.shape[:2]
    pad = 10
    header = 30
    canvas = Image.new("RGB", (w * 4 + pad * 5, h + header + pad * 2), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    panels = [
        (Image.fromarray(img_rgb), "Original"),
        (Image.fromarray(np.clip(gt_gray, 0, 255).astype(np.uint8)).convert("RGB"), "Ground Truth"),
        (Image.fromarray((pred_nuc * 255).astype(np.uint8)).convert("RGB"), f"Pred Nucleus (Dice: {d_nuc:.2f})"),
        (Image.fromarray((pred_cyto * 255).astype(np.uint8)).convert("RGB"), f"Pred Cytoplasm (Dice: {d_cyto:.2f})"),
    ]
    for idx, (im, title) in enumerate(panels):
        x0 = pad + idx * (w + pad)
        draw.text((x0, pad), title, fill=(0, 0, 0))
        canvas.paste(im, (x0, header + pad))
    canvas.save(out_path)


def main():
    orig_dir = "Original"
    gt_dir = "Ground Truth"

    orig_files = list_images(orig_dir)
    gt_files = list_images(gt_dir)

    num_imgs = min(len(orig_files), len(gt_files))
    print(f"Found {num_imgs} image pairs for evaluation.\n")

    if num_imgs == 0:
        raise RuntimeError("No images found! Check folder names and subfolders inside Original / Ground Truth.")

    gt_by_key = {}
    for p in gt_files:
        rel = os.path.relpath(p, gt_dir)
        key = os.path.splitext(rel)[0]
        if key not in gt_by_key:
            gt_by_key[key] = p

    dice_nuc = np.zeros(num_imgs)
    iou_nuc = np.zeros(num_imgs)
    acc_nuc = np.zeros(num_imgs)

    dice_cyto = np.zeros(num_imgs)
    iou_cyto = np.zeros(num_imgs)
    acc_cyto = np.zeros(num_imgs)

    dice_base = np.zeros(num_imgs)
    iou_base = np.zeros(num_imgs)

    nc_errors = []
    nc_skipped = 0
    runtimes = np.zeros(num_imgs)

    classes = []
    selem_disk3 = disk_selem(3)
    selem_disk5 = disk_selem(5)

    for i in range(num_imgs):
        img_path = orig_files[i]
        img = np.array(Image.open(img_path).convert("RGB"))

        rel = os.path.relpath(img_path, orig_dir)
        cls_name = rel.split(os.sep)[0] if os.sep in rel else "Unknown"
        classes.append(cls_name)
        key = os.path.splitext(rel)[0]
        gt_path = gt_by_key.get(key, gt_files[i])
        gt_pil = Image.open(gt_path)
        if gt_pil.size != (img.shape[1], img.shape[0]):
            gt_pil = gt_pil.resize((img.shape[1], img.shape[0]), Image.NEAREST)
        gt_arr = np.array(gt_pil)

        if gt_arr.ndim == 3:
            gt_gray = rgb2gray_matlab(gt_arr[..., :3])
        else:
            gt_gray = gt_arr.astype(np.float64)

        # In Raabin-WBC GT JPEG masks:
        #   ~0   (0-10)    = Background
        #   ~100 (93-108)  = Nucleus (darkest, deepest purple)
        #   ~255 (246-255) = Cytoplasm
        gt_nuc = (gt_gray >= 50) & (gt_gray < 180)
        gt_cyto = gt_gray >= 180
        gt_wbc = gt_nuc | gt_cyto

        # ---- 1. BASELINE: Simple Grayscale Otsu ----
        gray = rgb2gray_matlab(img) / 255.0
        base_mask = gray <= otsu_threshold(gray)
        dice_base[i] = dice_score(base_mask, gt_wbc)
        iou_base[i] = iou_score(base_mask, gt_wbc)

        # ---- 2. PROPOSED METHOD: L*a*b* + Otsu + Morphology + XOR ----
        t0 = time.perf_counter()
        img_filt = np.empty_like(img)
        for c in range(3):
            img_filt[..., c] = ndimage.median_filter(img[..., c], size=3)

        # RGB to L*a*b* (a* channel) & HSV Saturation
        a_norm = mat2gray(rgb2lab_a_channel(img_filt))
        s_ch = rgb_to_hsv_s(img_filt)

        # Nucleus Segmentation: combine L*a*b* a* and HSV S with 1.1 * Otsu
        nuc_feat = mat2gray(0.6 * a_norm + 0.4 * s_ch)
        pred_nuc = nuc_feat > (1.1 * otsu_threshold(nuc_feat))
        pred_nuc = ndimage.binary_fill_holes(pred_nuc)
        pred_nuc = ndimage.binary_opening(pred_nuc, structure=selem_disk3)
        pred_nuc = bwareaopen(pred_nuc, 150)

        # Full WBC Extraction: HSV S + color-diff (R + B - 2*G) with lower threshold
        rgb_f = img_filt.astype(np.float64) / 255.0
        rb_2g = mat2gray(np.clip(rgb_f[..., 0] + rgb_f[..., 2] - 2.0 * rgb_f[..., 1], 0.0, None))
        wbc_feat = mat2gray(0.5 * s_ch + 0.5 * rb_2g)
        pred_wbc = wbc_feat > (0.7 * otsu_threshold(wbc_feat))
        pred_wbc = ndimage.binary_closing(pred_wbc, structure=selem_disk5)
        pred_wbc = ndimage.binary_fill_holes(pred_wbc)
        pred_wbc = ndimage.binary_opening(pred_wbc, structure=selem_disk3)
        pred_wbc = bwareaopen(pred_wbc, 500)
        pred_wbc = keep_largest_component(pred_wbc)
        pred_wbc = pred_wbc | pred_nuc

        # Cytoplasm = WBC & (~Nucleus)
        pred_cyto = pred_wbc & (~pred_nuc)
        pred_cyto = bwareaopen(pred_cyto, 50)
        runtimes[i] = time.perf_counter() - t0

        # ---- 3. Calculate Metrics ----
        dice_nuc[i] = dice_score(pred_nuc, gt_nuc)
        iou_nuc[i] = iou_score(pred_nuc, gt_nuc)
        acc_nuc[i] = np.mean(pred_nuc == gt_nuc) * 100.0

        dice_cyto[i] = dice_score(pred_cyto, gt_cyto)
        iou_cyto[i] = iou_score(pred_cyto, gt_cyto)
        acc_cyto[i] = np.mean(pred_cyto == gt_cyto) * 100.0

        gt_cyto_area = gt_cyto.sum()
        pred_cyto_area = pred_cyto.sum()
        if gt_cyto_area > 0 and pred_cyto_area > 0:
            gt_nc = gt_nuc.sum() / gt_cyto_area
            pred_nc = pred_nuc.sum() / pred_cyto_area
            nc_errors.append(abs(pred_nc - gt_nc))
        else:
            nc_skipped += 1

        if i == 0:
            save_sample_preview(
                img, gt_gray, pred_nuc, pred_cyto, dice_nuc[i], dice_cyto[i], "sample_evaluation.png"
            )

    # ---- 4. Print Summary Results ----
    classes_arr = np.array(classes)
    mask_4 = classes_arr != "Basophil"
    print(f"================ EVALUATION SUMMARY ({num_imgs} images - ALL) ================")
    print(f"Baseline (Grayscale Otsu) -> WBC Dice: {dice_base.mean():.4f} | IoU: {iou_base.mean():.4f}")
    print(f"Proposed Nucleus          -> Dice: {dice_nuc.mean():.4f} | IoU: {iou_nuc.mean():.4f} | Acc: {acc_nuc.mean():.2f}%")
    print(f"Proposed Cytoplasm        -> Dice: {dice_cyto.mean():.4f} | IoU: {iou_cyto.mean():.4f} | Acc: {acc_cyto.mean():.2f}%")
    nc_mae_val = float(np.mean(nc_errors)) if nc_errors else float("nan")
    print(f"N:C Ratio MAE             -> {nc_mae_val:.4f} (computed on {len(nc_errors)} images, skipped {nc_skipped} with zero cytoplasm)")
    print(f"Avg. Runtime per Image    -> {runtimes.mean():.4f} sec")
    print("============================================================================")
    if mask_4.any():
        print(f"\n---- 4-Class Summary (excl. Basophil, {mask_4.sum()} images) ----")
        print(f"Baseline WBC Dice         -> {dice_base[mask_4].mean():.4f} | IoU: {iou_base[mask_4].mean():.4f}")
        print(f"Proposed Nucleus          -> Dice: {dice_nuc[mask_4].mean():.4f} | IoU: {iou_nuc[mask_4].mean():.4f} | Acc: {acc_nuc[mask_4].mean():.2f}%")
        print(f"Proposed Cytoplasm        -> Dice: {dice_cyto[mask_4].mean():.4f} | IoU: {iou_cyto[mask_4].mean():.4f} | Acc: {acc_cyto[mask_4].mean():.2f}%")
    print("\n---- Per-Class Breakdown ----")
    for c in sorted(set(classes)):
        mc = classes_arr == c
        print(f"{c:12s} (n={mc.sum():3d}) | Base WBC: {dice_base[mc].mean():.4f} | Nuc Dice: {dice_nuc[mc].mean():.4f} | Cyto Dice: {dice_cyto[mc].mean():.4f}")
    print("Saved first-image sanity check to: sample_evaluation.png")


if __name__ == "__main__":
    main()
