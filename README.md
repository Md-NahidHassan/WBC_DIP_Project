# Automated WBC Nucleus & Cytoplasm Segmentation (Classical DIP)

An undergraduate Digital Image Processing (DIP) project for segmenting White Blood Cell (WBC) nuclei and cytoplasm from microscopic blood smear images and calculating the **Nucleus-to-Cytoplasm (N:C) Ratio** without deep learning.

## Pipeline Overview
- **Preprocessing:** 2D Median Filtering (`3x3`)
- **Whole WBC Extraction:** `0.5 * S + 0.5 * (R+B-2G)` with `0.7 * Otsu` thresholding, morphological close/fill/open, and largest connected component selection.
- **Nucleus Segmentation:** `0.6 * a* + 0.4 * S` (CIE `L*a*b*` + HSV) with `1.1 * Otsu` thresholding and morphological cleanup.
- **Cytoplasm Segmentation:** Logical difference (`pred_wbc & ~pred_nuc`).

## Evaluation Results (Raabin-WBC Dataset)
Evaluated on **927 images** across 4 classes containing both Nucleus and Cytoplasm ground-truth masks (*Eosinophil, Lymphocyte, Monocyte, Neutrophil*; *Basophil* excluded due to missing separate nucleus labels).

| Method / Component | Dice Score | IoU | Pixel Accuracy |
| :--- | :---: | :---: | :---: |
| **Baseline (Grayscale Otsu) — WBC** | 0.3512 | 0.2177 | — |
| **Proposed Nucleus** (`0.6*a* + 0.4*S`) | **0.8025** | **0.7410** | **92.68%** |
| **Proposed Cytoplasm** (`pred_wbc & ~pred_nuc`) | 0.2645 | 0.1672 | 91.32% |

- **Average Runtime:** `0.2254 sec / image` (CPU)
- **Per-Class Nucleus Dice:** Monocyte (`0.9392`), Eosinophil (`0.8349`), Lymphocyte (`0.8326`), Neutrophil (`0.6088`).

## How to Run
```bash
# Run batch evaluation on the Raabin-WBC dataset
python evaluate_raabin.py

# Launch the interactive desktop GUI dashboard
python gui_app.py
```

## Visual Check
![Sample Evaluation](sample_evaluation.png)

## Dataset & Citation
This project uses the **Nucleus and Cytoplasm Ground Truths** component of the [Raabin-WBC](https://raabindata.com/) dataset.
- Mousavi Kouzehkanan, Z. et al. *A large dataset of white blood cells containing cell locations and types, along with segmented nuclei and cytoplasm.* Scientific Reports 12, 1123 (2022). https://doi.org/10.1038/s41598-021-04426-x
