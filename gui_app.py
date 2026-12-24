"""Modern white-themed academic medical-dashboard desktop GUI for
WBC Nucleus & Cytoplasm Segmentation and Morphological Analysis.

Uses the exact tuned classical DIP pipeline from evaluate_raabin.py:
- Preprocessing: 2D Median Filter (3x3)
- Whole WBC mask: 0.5 * S + 0.5 * (R+B-2G), threshold = 0.7 * Otsu,
  morphological close (disk 5) / fill / open (disk 3) + bwareaopen(500) + largest component
- Nucleus mask: 0.6 * a* + 0.4 * S, threshold = 1.1 * Otsu,
  fill holes / open (disk 3) + bwareaopen(150)
- Cytoplasm mask: pred_wbc & (~pred_nuc), bwareaopen(50)
"""

import csv
import glob
import math
import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk
from scipy import ndimage


# ---------------------------------------------------------------------------
# Exact classical DIP pipeline (imported/matched from evaluate_raabin.py)
# ---------------------------------------------------------------------------

def rgb2lab_a_channel(img_rgb):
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


def mat2gray(arr):
    mn = arr.min()
    mx = arr.max()
    if mx - mn == 0:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - mn) / (mx - mn)


def otsu_threshold(arr_01, nbins=256):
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
    structure = np.ones((3, 3), dtype=bool)
    labeled, num_features = ndimage.label(mask, structure=structure)
    if num_features == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == sizes.argmax()


def bwareaopen(mask, min_size):
    structure = np.ones((3, 3), dtype=bool)
    labeled, num_features = ndimage.label(mask, structure=structure)
    if num_features == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labeled]


def rgb_to_hsv_s(img_rgb):
    rgb = img_rgb.astype(np.float64) / 255.0
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    delta = cmax - cmin
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(cmax == 0, 0.0, delta / cmax)
    return s


SELEM_DISK3 = disk_selem(3)
SELEM_DISK5 = disk_selem(5)


def segment_wbc(img_rgb):
    """Run the exact tuned classical DIP pipeline on an RGB uint8 numpy array."""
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

    elapsed_sec = time.perf_counter() - t0
    return pred_nuc, pred_cyto, pred_wbc, elapsed_sec


def compute_morphology(pred_nuc, pred_cyto, pred_wbc):
    """Compute quantitative areas, N:C ratio, Circularity, Solidity, Eccentricity."""
    nuc_area = int(pred_nuc.sum())
    cyto_area = int(pred_cyto.sum())
    wbc_area = int(pred_wbc.sum())

    if cyto_area > 0:
        nc_ratio = nuc_area / cyto_area
    else:
        nc_ratio = None

    # Use largest nucleus component for shape descriptors
    nuc_main = keep_largest_component(pred_nuc)
    area_main = float(nuc_main.sum())

    circularity = 0.0
    solidity = 0.0
    eccentricity = 0.0

    if area_main > 0:
        # Perimeter via binary boundary pixels
        eroded = ndimage.binary_erosion(nuc_main)
        boundary = nuc_main & (~eroded)
        perimeter = float(boundary.sum())
        if perimeter > 0:
            circularity = min((4.0 * math.pi * area_main) / (perimeter * perimeter), 1.0)

        # Bounding-box fill approximation for solidity & central moments for eccentricity
        ys, xs = np.nonzero(nuc_main)
        bbox_area = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
        if bbox_area > 0:
            # Convex-hull-like extent ratio clamped neatly to [0, 1]
            # (Exact hull computed viascipy.spatial.ConvexHull if >=3 non-collinear points)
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

        # Eccentricity from 2nd central moments
        y_mean = ys.mean()
        x_mean = xs.mean()
        dy = ys - y_mean
        dx = xs - x_mean
        mu20 = np.mean(dx * dx)
        mu02 = np.mean(dy * dy)
        mu11 = np.mean(dx * dy)
        common = math.sqrt(max((mu20 - mu02) ** 2 + 4.0 * (mu11 ** 2), 0.0))
        lam1 = (mu20 + mu02 + common) * 0.5
        lam2 = max((mu20 + mu02 - common) * 0.5, 0.0)
        if lam1 > 0:
            eccentricity = math.sqrt(max(1.0 - (lam2 / lam1), 0.0))

    return {
        "nuc_area": nuc_area,
        "cyto_area": cyto_area,
        "wbc_area": wbc_area,
        "nc_ratio": nc_ratio,
        "circularity": circularity,
        "solidity": solidity,
        "eccentricity": eccentricity,
    }


def clinical_insight(metrics):
    """Rule-based morphological indicator (no black-box AI)."""
    nc = metrics["nc_ratio"]
    circ = metrics["circularity"]
    if nc is None:
        return (
            "No Cytoplasm Detected — Indeterminate N:C Ratio",
            "Very sparse or absent cytoplasm mask (typical in heavily granulated Basophils or dense crops). Manual review advised.",
            "#FFF4E5",
            "#B45309",
        )
    if nc > 2.5:
        return (
            "Elevated N:C Ratio — Lymphocyte / Blast-like Morphology",
            f"High N:C ratio ({nc:.3f}) with circularity {circ:.2f}. Further review suggested. Rule-based educational DIP indicator only.",
            "#FEF2F2",
            "#B91C1C",
        )
    if nc > 1.2:
        return (
            "Moderately Elevated N:C Ratio — Monocyte / Large Lymphocyte-like",
            f"Moderate N:C ratio ({nc:.3f}) with circularity {circ:.2f}. Rule-based educational DIP indicator only.",
            "#EFF6FF",
            "#1D4ED8",
        )
    return (
        "Normal Mature-like Range (Granulocyte-like Morphology)",
        f"Balanced N:C ratio ({nc:.3f}) with circularity {circ:.2f}. Consistent with mature segmented/granulocytic cells. Educational DIP indicator only.",
        "#ECFDF5",
        "#047857",
    )


def make_overlay(img_rgb, pred_nuc, pred_cyto):
    """Draw red boundary for nucleus and green boundary for cytoplasm."""
    overlay = img_rgb.copy()
    cyto_edge = pred_cyto & (~ndimage.binary_erosion(pred_cyto))
    nuc_edge = pred_nuc & (~ndimage.binary_erosion(pred_nuc))
    # Thicken edges slightly (2 px) for crisp visibility
    cyto_edge = ndimage.binary_dilation(cyto_edge, iterations=1)
    nuc_edge = ndimage.binary_dilation(nuc_edge, iterations=1)

    overlay[cyto_edge] = [22, 163, 74]   # crisp green
    overlay[nuc_edge] = [220, 38, 38]    # crisp red
    return overlay


def build_four_panel_image(img_rgb, pred_nuc, pred_cyto, overlay_rgb):
    """Build a crisp 4-panel horizontal PNG image for saving/exporting."""
    h, w = img_rgb.shape[:2]
    pad = 16
    header = 34
    canvas = Image.new("RGB", (w * 4 + pad * 5, h + header + pad * 2), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    panels = [
        (Image.fromarray(img_rgb), "1. Original Blood Smear"),
        (Image.fromarray((pred_nuc * 255).astype(np.uint8)).convert("RGB"), "2. Segmented Nucleus"),
        (Image.fromarray((pred_cyto * 255).astype(np.uint8)).convert("RGB"), "3. Segmented Cytoplasm"),
        (Image.fromarray(overlay_rgb), "4. Contour Overlay (R:Nuc, G:Cyto)"),
    ]
    for idx, (im, title) in enumerate(panels):
        x0 = pad + idx * (w + pad)
        draw.text((x0, 12), title, fill=(30, 41, 59))
        canvas.paste(im, (x0, header + pad))
        draw.rectangle([x0, header + pad, x0 + w, header + pad + h], outline=(203, 213, 225), width=1)
    return canvas


# ---------------------------------------------------------------------------
# Tkinter White-Themed Academic Medical-Dashboard GUI
# ---------------------------------------------------------------------------

class WBCDashboardApp:
    BG = "#FFFFFF"
    SURFACE = "#F8FAFC"
    BORDER = "#E2E8F0"
    TEXT = "#0F172A"
    MUTED = "#475569"
    PRIMARY = "#2563EB"
    PRIMARY_DARK = "#1D4ED8"

    def __init__(self, root):
        self.root = root
        self.root.title("WBC Nucleus & Cytoplasm Segmentation — Classical DIP Medical Dashboard")
        self.root.geometry("1280x760")
        self.root.minsize(1024, 650)
        self.root.configure(bg=self.BG)

        self.current_path = None
        self.current_img = None
        self.pred_nuc = None
        self.pred_cyto = None
        self.pred_wbc = None
        self.overlay_rgb = None
        self.last_metrics = None
        self.batch_records = []
        self.photo_refs = []

        self._build_styles()
        self._build_layout()

    def _build_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background=self.BG)
        style.configure("Card.TFrame", background=self.SURFACE)
        style.configure("Title.TLabel", background=self.BG, foreground=self.TEXT, font=("Segoe UI", 14, "bold"))
        style.configure("Sub.TLabel", background=self.BG, foreground=self.MUTED, font=("Segoe UI", 9))
        style.configure("CardTitle.TLabel", background=self.SURFACE, foreground=self.TEXT, font=("Segoe UI", 10, "bold"))
        style.configure("MetricKey.TLabel", background=self.SURFACE, foreground=self.MUTED, font=("Segoe UI", 9))
        style.configure("MetricVal.TLabel", background=self.SURFACE, foreground=self.TEXT, font=("Segoe UI", 10, "bold"))

    def _build_layout(self):
        # Header
        hdr = tk.Frame(self.root, bg=self.BG, padx=16, pady=10, highlightthickness=1, highlightbackground=self.BORDER)
        hdr.pack(fill=tk.X)

        left_hdr = tk.Frame(hdr, bg=self.BG)
        left_hdr.pack(side=tk.LEFT)
        tk.Label(
            left_hdr,
            text="WBC Segmentation & Morphological Analysis Dashboard",
            bg=self.BG,
            fg=self.TEXT,
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left_hdr,
            text="Classical DIP Pipeline: Median(3x3) → L*a*b* a* + HSV S / (R+B-2G) + Otsu → Morphology → XOR",
            bg=self.BG,
            fg=self.MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        self.status_var = tk.StringVar(value="Ready — Load an image or batch folder to begin.")
        tk.Label(hdr, textvariable=self.status_var, bg=self.BG, fg=self.PRIMARY, font=("Segoe UI", 9, "bold")).pack(
            side=tk.RIGHT, padx=6
        )

        # Toolbar
        tb = tk.Frame(self.root, bg=self.SURFACE, padx=14, pady=8, highlightthickness=1, highlightbackground=self.BORDER)
        tb.pack(fill=tk.X)

        buttons = [
            ("Load Single Image", self.load_single_image, self.PRIMARY, "#FFFFFF"),
            ("Segment WBC", self.run_single_segmentation, "#0F766E", "#FFFFFF"),
            ("Batch Process Folder", self.batch_process_folder, "#334155", "#FFFFFF"),
            ("Export CSV Report", self.export_csv_report, "#FFFFFF", self.TEXT),
            ("Save Overlay Image", self.save_overlay_image, "#FFFFFF", self.TEXT),
            ("View Benchmark Stats", self.show_benchmark_popup, "#FFFFFF", self.PRIMARY),
            ("Reset", self.reset_all, "#FFFFFF", "#B91C1C"),
        ]
        for label, cmd, bg, fg in buttons:
            btn = tk.Button(
                tb,
                text=label,
                command=cmd,
                bg=bg,
                fg=fg,
                activebackground=self.SURFACE,
                font=("Segoe UI", 9, "bold"),
                relief=tk.SOLID,
                bd=1,
                padx=11,
                pady=5,
                cursor="hand2",
            )
            btn.pack(side=tk.LEFT, padx=4)

        # Main 4-panel visualization grid
        grid_wrap = tk.Frame(self.root, bg=self.BG, padx=14, pady=10)
        grid_wrap.pack(fill=tk.BOTH, expand=True)

        self.panel_labels = []
        panel_titles = [
            "1. Original Blood Smear",
            "2. Segmented Nucleus (Binary)",
            "3. Segmented Cytoplasm (Binary)",
            "4. Contour Overlay (Red: Nuc, Green: Cyto)",
        ]
        for i, title in enumerate(panel_titles):
            grid_wrap.columnconfigure(i, weight=1, uniform="panels")
            card = tk.Frame(grid_wrap, bg=self.SURFACE, bd=1, relief=tk.SOLID, highlightbackground=self.BORDER)
            card.grid(row=0, column=i, sticky="nsew", padx=5)
            tk.Label(
                card,
                text=title,
                bg=self.SURFACE,
                fg=self.TEXT,
                font=("Segoe UI", 9, "bold"),
                pady=5,
            ).pack(fill=tk.X)
            img_lbl = tk.Label(
                card,
                text="No image",
                bg="#FFFFFF",
                fg="#94A3B8",
                font=("Segoe UI", 9),
                width=28,
                height=14,
            )
            img_lbl.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))
            self.panel_labels.append(img_lbl)
        grid_wrap.rowconfigure(0, weight=1)

        # Bottom area: Quantitative Metrics Card + Rule-Based Clinical Insight Card
        bottom = tk.Frame(self.root, bg=self.BG, padx=14, pady=(0, 12))
        bottom.pack(fill=tk.X)
        bottom.columnconfigure(0, weight=3)
        bottom.columnconfigure(1, weight=2)

        # Quantitative Metrics Card
        m_card = tk.Frame(bottom, bg=self.SURFACE, padx=14, pady=10, bd=1, relief=tk.SOLID)
        m_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(
            m_card,
            text="Quantitative Metrics & Morphological Features",
            bg=self.SURFACE,
            fg=self.TEXT,
            font=("Segoe UI", 10, "bold"),
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))

        self.metric_vars = {}
        metric_defs = [
            ("nuc_area", "Nucleus Area (px)"),
            ("cyto_area", "Cytoplasm Area (px)"),
            ("wbc_area", "Whole WBC Area (px)"),
            ("nc_ratio", "N:C Ratio"),
            ("circularity", "Nucleus Circularity"),
            ("solidity", "Nucleus Solidity"),
            ("eccentricity", "Nucleus Eccentricity"),
            ("runtime", "Processing Time"),
        ]
        for idx, (key, label) in enumerate(metric_defs):
            r = 1 + (idx // 2)
            c_base = (idx % 2) * 2
            tk.Label(m_card, text=label + ":", bg=self.SURFACE, fg=self.MUTED, font=("Segoe UI", 9)).grid(
                row=r, column=c_base, sticky="w", padx=(0, 8), pady=2
            )
            var = tk.StringVar(value="—")
            self.metric_vars[key] = var
            tk.Label(m_card, textvariable=var, bg=self.SURFACE, fg=self.TEXT, font=("Segoe UI", 9, "bold")).grid(
                row=r, column=c_base + 1, sticky="w", padx=(0, 24), pady=2
            )

        # Clinical Insight Card
        c_card = tk.Frame(bottom, bg=self.SURFACE, padx=14, pady=10, bd=1, relief=tk.SOLID)
        c_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(
            c_card,
            text="Explainable Rule-Based Morphological Indicator",
            bg=self.SURFACE,
            fg=self.TEXT,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        self.badge_lbl = tk.Label(
            c_card,
            text="Awaiting Segmentation",
            bg="#F1F5F9",
            fg=self.MUTED,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=6,
            anchor="w",
            justify=tk.LEFT,
            wraplength=420,
        )
        self.badge_lbl.pack(fill=tk.X, pady=(0, 6))

        self.insight_desc_lbl = tk.Label(
            c_card,
            text="Run segmentation on a WBC image to view a transparent, rule-based morphological assessment (educational DIP tool — not a medical diagnosis).",
            bg=self.SURFACE,
            fg=self.MUTED,
            font=("Segoe UI", 8),
            justify=tk.LEFT,
            wraplength=420,
        )
        self.insight_desc_lbl.pack(anchor="w")

    def _display_array(self, label, arr_rgb):
        im = Image.fromarray(arr_rgb)
        im.thumbnail((310, 310), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(im)
        label.configure(image=photo, text="")
        label.image = photo

    def load_single_image(self):
        path = filedialog.askopenfilename(
            title="Select WBC Blood Smear Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")],
        )
        if not path:
            return
        try:
            img = np.array(Image.open(path).convert("RGB"))
        except Exception as exc:
            messagebox.showerror("Load Error", f"Could not open image:\n{exc}")
            return

        self.current_path = path
        self.current_img = img
        self.pred_nuc = None
        self.pred_cyto = None
        self.pred_wbc = None
        self.overlay_rgb = None
        self.last_metrics = None

        self._display_array(self.panel_labels[0], img)
        for lbl in self.panel_labels[1:]:
            lbl.configure(image="", text="Click 'Segment WBC'")
            lbl.image = None
        self.status_var.set(f"Loaded: {os.path.basename(path)} ({img.shape[1]}x{img.shape[0]})")

    def run_single_segmentation(self):
        if self.current_img is None:
            messagebox.showinfo("No Image", "Please load a single WBC image first.")
            return

        pred_nuc, pred_cyto, pred_wbc, elapsed = segment_wbc(self.current_img)
        metrics = compute_morphology(pred_nuc, pred_cyto, pred_wbc)
        metrics["runtime_sec"] = elapsed
        overlay = make_overlay(self.current_img, pred_nuc, pred_cyto)

        self.pred_nuc = pred_nuc
        self.pred_cyto = pred_cyto
        self.pred_wbc = pred_wbc
        self.overlay_rgb = overlay
        self.last_metrics = metrics

        nuc_vis = np.stack([(pred_nuc * 255).astype(np.uint8)] * 3, axis=-1)
        cyto_vis = np.stack([(pred_cyto * 255).astype(np.uint8)] * 3, axis=-1)

        self._display_array(self.panel_labels[1], nuc_vis)
        self._display_array(self.panel_labels[2], cyto_vis)
        self._display_array(self.panel_labels[3], overlay)

        self.metric_vars["nuc_area"].set(f"{metrics['nuc_area']:,}")
        self.metric_vars["cyto_area"].set(f"{metrics['cyto_area']:,}")
        self.metric_vars["wbc_area"].set(f"{metrics['wbc_area']:,}")
        self.metric_vars["nc_ratio"].set(f"{metrics['nc_ratio']:.3f}" if metrics["nc_ratio"] is not None else "N/A")
        self.metric_vars["circularity"].set(f"{metrics['circularity']:.3f}")
        self.metric_vars["solidity"].set(f"{metrics['solidity']:.3f}")
        self.metric_vars["eccentricity"].set(f"{metrics['eccentricity']:.3f}")
        self.metric_vars["runtime"].set(f"{elapsed * 1000:.1f} ms ({elapsed:.3f} s)")

        title, desc, bg, fg = clinical_insight(metrics)
        self.badge_lbl.configure(text=title, bg=bg, fg=fg)
        self.insight_desc_lbl.configure(text=desc)

        # Record for CSV export
        self.batch_records.append({
            "Filename": os.path.basename(self.current_path) if self.current_path else "single_image",
            "Nucleus Area": metrics["nuc_area"],
            "Cytoplasm Area": metrics["cyto_area"],
            "Whole Cell Area": metrics["wbc_area"],
            "N:C Ratio": round(metrics["nc_ratio"], 3) if metrics["nc_ratio"] is not None else "",
            "Circularity": round(metrics["circularity"], 3),
            "Solidity": round(metrics["solidity"], 3),
            "Eccentricity": round(metrics["eccentricity"], 3),
            "Estimated Cell Category": title,
            "Processing Time (s)": round(elapsed, 4),
        })
        self.status_var.set(f"Segmented {os.path.basename(self.current_path)} in {elapsed * 1000:.1f} ms")

    def batch_process_folder(self):
        folder = filedialog.askdirectory(title="Select Folder of WBC Images")
        if not folder:
            return
        exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
        files = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
        files = sorted(files)
        if not files:
            messagebox.showinfo("Empty Folder", "No supported image files found in the selected folder.")
            return

        self.status_var.set(f"Batch processing {len(files)} images...")

        def worker():
            records = []
            times = []
            nc_vals = []
            for idx, p in enumerate(files, 1):
                try:
                    img = np.array(Image.open(p).convert("RGB"))
                    pn, pc, pw, dt = segment_wbc(img)
                    m = compute_morphology(pn, pc, pw)
                    cat, _, _, _ = clinical_insight(m)
                    times.append(dt)
                    if m["nc_ratio"] is not None:
                        nc_vals.append(m["nc_ratio"])
                    records.append({
                        "Filename": os.path.relpath(p, folder),
                        "Nucleus Area": m["nuc_area"],
                        "Cytoplasm Area": m["cyto_area"],
                        "Whole Cell Area": m["wbc_area"],
                        "N:C Ratio": round(m["nc_ratio"], 3) if m["nc_ratio"] is not None else "",
                        "Circularity": round(m["circularity"], 3),
                        "Solidity": round(m["solidity"], 3),
                        "Eccentricity": round(m["eccentricity"], 3),
                        "Estimated Cell Category": cat,
                        "Processing Time (s)": round(dt, 4),
                    })
                except Exception:
                    continue
                if idx % 10 == 0 or idx == len(files):
                    self.root.after(0, lambda i=idx, n=len(files): self.status_var.set(f"Batch processing: {i}/{n}"))

            def finish():
                self.batch_records = records
                avg_t = float(np.mean(times)) if times else 0.0
                avg_nc = float(np.mean(nc_vals)) if nc_vals else 0.0
                self.status_var.set(f"Batch complete: {len(records)} images processed (avg {avg_t:.3f} s/img).")
                messagebox.showinfo(
                    "Batch Processing Complete",
                    f"Processed: {len(records)} images\n"
                    f"Avg. Runtime: {avg_t:.4f} sec/image\n"
                    f"Mean N:C Ratio: {avg_nc:.3f} ({len(nc_vals)} images with cytoplasm)\n\n"
                    f"Click 'Export CSV Report' to save all results.",
                )

            self.root.after(0, finish)

        threading.Thread(target=worker, daemon=True).start()

    def export_csv_report(self):
        if not self.batch_records:
            messagebox.showinfo("No Data", "Segment a single image or run Batch Process Folder first.")
            return
        save_path = filedialog.asksaveasfilename(
            title="Save CSV Report",
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv")],
            initialfile="wbc_morphology_report.csv",
        )
        if not save_path:
            return
        fieldnames = [
            "Filename",
            "Nucleus Area",
            "Cytoplasm Area",
            "Whole Cell Area",
            "N:C Ratio",
            "Circularity",
            "Solidity",
            "Eccentricity",
            "Estimated Cell Category",
            "Processing Time (s)",
        ]
        try:
            with open(save_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.batch_records)
            self.status_var.set(f"Exported {len(self.batch_records)} rows to {os.path.basename(save_path)}")
            messagebox.showinfo("Export Complete", f"Saved CSV report to:\n{save_path}")
        except Exception as exc:
            messagebox.showerror("Export Error", f"Failed to write CSV:\n{exc}")

    def save_overlay_image(self):
        if self.current_img is None or self.overlay_rgb is None:
            messagebox.showinfo("No Result", "Please load and segment an image first.")
            return
        save_path = filedialog.asksaveasfilename(
            title="Save 4-Panel Overlay Image",
            defaultextension=".png",
            filetypes=[("PNG Files", "*.png")],
            initialfile="wbc_segmentation_4panel.png",
        )
        if not save_path:
            return
        try:
            four_panel = build_four_panel_image(self.current_img, self.pred_nuc, self.pred_cyto, self.overlay_rgb)
            four_panel.save(save_path)
            self.status_var.set(f"Saved overlay image: {os.path.basename(save_path)}")
            messagebox.showinfo("Saved", f"4-panel overlay saved to:\n{save_path}")
        except Exception as exc:
            messagebox.showerror("Save Error", f"Failed to save image:\n{exc}")

    def show_benchmark_popup(self):
        win = tk.Toplevel(self.root)
        win.title("Verified Raabin-WBC Benchmark Stats")
        win.geometry("560x340")
        win.configure(bg=self.BG)
        win.resizable(False, False)

        tk.Label(
            win,
            text="Raabin-WBC Verified Benchmark (4-Class, 927 Images)",
            bg=self.BG,
            fg=self.TEXT,
            font=("Segoe UI", 12, "bold"),
            pady=12,
        ).pack()

        box = tk.Frame(win, bg=self.SURFACE, bd=1, relief=tk.SOLID, padx=16, pady=12)
        box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 12))

        stats_text = (
            "Baseline (Grayscale Otsu)\n"
            "  • WBC Dice: 0.3512   |   IoU: 0.2177\n\n"
            "Proposed Classical DIP Pipeline (Nucleus)\n"
            "  • Nucleus Dice: 0.8025   |   IoU: 0.7410   |   Pixel Accuracy: 92.68%\n"
            "  • Per-Class Nucleus Dice:\n"
            "      - Monocyte:   0.9392\n"
            "      - Eosinophil: 0.8349\n"
            "      - Lymphocyte: 0.8326\n"
            "      - Neutrophil: 0.6088\n\n"
            "Performance\n"
            "  • Avg. Runtime: 0.2254 sec / image\n"
            "  • Note: Basophil (n=218) has no separate nucleus GT cluster."
        )
        tk.Label(box, text=stats_text, bg=self.SURFACE, fg=self.TEXT, font=("Consolas", 9), justify=tk.LEFT).pack(
            anchor="w"
        )

        tk.Button(
            win,
            text="Close",
            command=win.destroy,
            bg=self.PRIMARY,
            fg="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=20,
            pady=5,
            cursor="hand2",
        ).pack(pady=(0, 12))

    def reset_all(self):
        self.current_path = None
        self.current_img = None
        self.pred_nuc = None
        self.pred_cyto = None
        self.pred_wbc = None
        self.overlay_rgb = None
        self.last_metrics = None
        for lbl in self.panel_labels:
            lbl.configure(image="", text="No image")
            lbl.image = None
        for var in self.metric_vars.values():
            var.set("—")
        self.badge_lbl.configure(text="Awaiting Segmentation", bg="#F1F5F9", fg=self.MUTED)
        self.insight_desc_lbl.configure(
            text="Run segmentation on a WBC image to view a transparent, rule-based morphological assessment (educational DIP tool — not a medical diagnosis)."
        )
        self.status_var.set("Ready — Load an image or batch folder to begin.")


def main():
    root = tk.Tk()
    WBCDashboardApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
