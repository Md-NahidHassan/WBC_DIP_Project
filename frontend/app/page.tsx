"use client";

import React, { useRef, useState } from "react";

type Assessment = {
  category: string;
  level: "normal" | "info" | "warning" | "alert";
  message: string;
};

type SegmentResponse = {
  filename: string;
  original: string;
  nucleus_mask: string;
  cytoplasm_mask: string;
  overlay: string;
  nucleus_area: number;
  cytoplasm_area: number;
  wbc_area: number;
  nc_ratio: number | null;
  circularity: number;
  solidity: number;
  eccentricity: number;
  processing_time_ms: number;
  assessment: Assessment;
};

const API_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

const BADGE_STYLES: Record<Assessment["level"], string> = {
  normal: "bg-emerald-50 border-emerald-200 text-emerald-800",
  info: "bg-blue-50 border-blue-200 text-blue-800",
  warning: "bg-amber-50 border-amber-200 text-amber-800",
  alert: "bg-red-50 border-red-200 text-red-800",
};

export default function HomePage() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<SegmentResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [showBenchmarks, setShowBenchmarks] = useState(false);

  const handleFile = (file: File) => {
    setSelectedFile(file);
    setResult(null);
    setError(null);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  };

  const handleSegment = async () => {
    if (!selectedFile) {
      setError("Please select a WBC blood smear image first.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", selectedFile);
      const res = await fetch(`${API_URL}/segment`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const text = await res.text();
        throw new Error(`API error (${res.status}): ${text}`);
      }
      const data: SegmentResponse = await res.json();
      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Failed to connect to segmentation backend."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleDownloadCsv = () => {
    if (!result) return;
    const headers = [
      "Filename",
      "Nucleus Area (px)",
      "Cytoplasm Area (px)",
      "Whole WBC Area (px)",
      "N:C Ratio",
      "Circularity",
      "Solidity",
      "Eccentricity",
      "Processing Time (ms)",
      "Rule-Based Category",
    ];
    const values = [
      result.filename,
      result.nucleus_area,
      result.cytoplasm_area,
      result.wbc_area,
      result.nc_ratio !== null ? result.nc_ratio.toFixed(3) : "N/A",
      result.circularity.toFixed(3),
      result.solidity.toFixed(3),
      result.eccentricity.toFixed(3),
      result.processing_time_ms.toFixed(2),
      `"${result.assessment.category}"`,
    ];
    const csv = `${headers.join(",")}\n${values.join(",")}\n`;
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "wbc_segmentation_report.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const panels = [
    {
      title: "1. Original Blood Smear",
      src: result?.original || previewUrl,
    },
    {
      title: "2. Segmented Nucleus (Binary)",
      src: result?.nucleus_mask || null,
    },
    {
      title: "3. Segmented Cytoplasm (Binary)",
      src: result?.cytoplasm_mask || null,
    },
    {
      title: "4. Contour Overlay (R: Nuc, G: Cyto)",
      src: result?.overlay || null,
    },
  ];

  return (
    <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="mb-6 flex flex-col justify-between gap-2 border-b border-slate-200 pb-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            WBC Nucleus &amp; Cytoplasm Segmentation
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Classical DIP Pipeline: Median (3×3) → CIE L*a*b* a* + HSV S / (R+B−2G)
            + Otsu → Morphology → XOR
          </p>
        </div>
        <span className="inline-flex items-center rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-600">
          API: {API_URL}
        </span>
      </header>

      {/* Upload & Controls */}
      <section className="mb-6 grid gap-4 lg:grid-cols-3">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-5 text-center transition lg:col-span-2 ${
            dragActive
              ? "border-blue-500 bg-blue-50"
              : "border-slate-300 bg-slate-50 hover:border-slate-400"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleFile(f);
            }}
          />
          <p className="text-sm font-semibold text-slate-800">
            {selectedFile
              ? selectedFile.name
              : "Drag & drop a WBC blood smear image here, or click to browse"}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Supports PNG, JPG, BMP, TIF
          </p>
        </div>

        <div className="flex flex-col justify-center gap-2 rounded-xl border border-slate-200 bg-slate-50 p-4">
          <button
            onClick={handleSegment}
            disabled={loading || !selectedFile}
            className="w-full rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Segmenting..." : "Segment WBC"}
          </button>
          <div className="grid grid-cols-2 gap-2">
            <button
              onClick={handleDownloadCsv}
              disabled={!result}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-50"
            >
              Download Report (CSV)
            </button>
            <button
              onClick={handleReset}
              className="rounded-lg border border-red-200 bg-white px-3 py-2 text-xs font-semibold text-red-700 transition hover:bg-red-50"
            >
              Reset
            </button>
          </div>
        </div>
      </section>

      {error && (
        <div className="mb-6 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
          {error}
        </div>
      )}

      {/* 4-Panel Image Grid */}
      <section className="mb-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {panels.map((p) => (
          <div
            key={p.title}
            className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm"
          >
            <div className="border-b border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700">
              {p.title}
            </div>
            <div className="flex aspect-square items-center justify-center bg-white p-2">
              {p.src ? (
                <img
                  src={p.src}
                  alt={p.title}
                  className="max-h-full max-w-full rounded object-contain"
                />
              ) : (
                <span className="text-xs text-slate-400">No image</span>
              )}
            </div>
          </div>
        ))}
      </section>

      {/* Metrics & Clinical Insight */}
      <section className="mb-6 grid gap-4 lg:grid-cols-5">
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 lg:col-span-3">
          <h2 className="mb-4 text-sm font-bold text-slate-900">
            Quantitative Metrics &amp; Morphological Features
          </h2>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              ["Nucleus Area", result ? `${result.nucleus_area.toLocaleString()} px` : "—"],
              ["Cytoplasm Area", result ? `${result.cytoplasm_area.toLocaleString()} px` : "—"],
              ["Whole WBC Area", result ? `${result.wbc_area.toLocaleString()} px` : "—"],
              [
                "N:C Ratio",
                result
                  ? result.nc_ratio !== null
                    ? result.nc_ratio.toFixed(3)
                    : "N/A"
                  : "—",
              ],
              ["Circularity", result ? result.circularity.toFixed(3) : "—"],
              ["Solidity", result ? result.solidity.toFixed(3) : "—"],
              ["Eccentricity", result ? result.eccentricity.toFixed(3) : "—"],
              [
                "Processing Time",
                result ? `${result.processing_time_ms.toFixed(1)} ms` : "—",
              ],
            ].map(([label, val]) => (
              <div
                key={label}
                className="rounded-lg border border-slate-200 bg-white p-3"
              >
                <div className="text-[11px] font-medium text-slate-500">
                  {label}
                </div>
                <div className="mt-1 text-sm font-bold text-slate-900">
                  {val}
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 lg:col-span-2">
          <h2 className="mb-3 text-sm font-bold text-slate-900">
            Rule-Based Morphological Assessment
          </h2>
          {result ? (
            <div
              className={`rounded-lg border p-4 ${
                BADGE_STYLES[result.assessment.level]
              }`}
            >
              <div className="text-sm font-bold">
                {result.assessment.category}
              </div>
              <p className="mt-1.5 text-xs leading-relaxed">
                {result.assessment.message}
              </p>
            </div>
          ) : (
            <div className="rounded-lg border border-slate-200 bg-white p-4 text-xs text-slate-500">
              Upload and segment a blood smear image to display an explainable,
              rule-based morphological indicator (educational DIP project — not a
              medical diagnosis).
            </div>
          )}
        </div>
      </section>

      {/* Collapsible Benchmark Evaluation Stats */}
      <section className="rounded-xl border border-slate-200 bg-white">
        <button
          onClick={() => setShowBenchmarks((v) => !v)}
          className="flex w-full items-center justify-between px-5 py-3.5 text-left text-sm font-bold text-slate-900 hover:bg-slate-50"
        >
          <span>
            Benchmark Evaluation Stats (Raabin-WBC 4-Class, 927 images)
          </span>
          <span className="text-xs font-medium text-blue-600">
            {showBenchmarks ? "Hide" : "Show"}
          </span>
        </button>
        {showBenchmarks && (
          <div className="border-t border-slate-200 bg-slate-50 px-5 py-4 text-xs text-slate-700">
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="rounded-lg border border-slate-200 bg-white p-3">
                <div className="font-semibold text-slate-900">
                  Baseline (Grayscale Otsu)
                </div>
                <p className="mt-1">WBC Dice: 0.3512 | IoU: 0.2177</p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-white p-3">
                <div className="font-semibold text-slate-900">
                  Proposed Nucleus
                </div>
                <p className="mt-1">
                  Dice: <strong>0.8025</strong> | IoU: <strong>0.7410</strong> |
                  Acc: <strong>92.68%</strong>
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-white p-3">
                <div className="font-semibold text-slate-900">
                  Proposed Cytoplasm &amp; Speed
                </div>
                <p className="mt-1">
                  Cytoplasm Dice: 0.2645 | Avg Runtime: 0.2254 sec/image
                </p>
              </div>
            </div>
            <div className="mt-3 rounded-lg border border-slate-200 bg-white p-3">
              <span className="font-semibold text-slate-900">
                Per-Class Nucleus Dice:{" "}
              </span>
              Monocyte <strong>0.9392</strong> · Eosinophil{" "}
              <strong>0.8349</strong> · Lymphocyte <strong>0.8326</strong> ·
              Neutrophil <strong>0.6088</strong>
            </div>
          </div>
        )}
      </section>
    </main>
  );
}
