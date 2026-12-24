import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "WBC Segmentation & Morphological Analysis — Classical DIP",
  description:
    "Academic medical dashboard for automated White Blood Cell nucleus and cytoplasm segmentation using classical Digital Image Processing.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-white text-slate-900 antialiased">
        {children}
      </body>
    </html>
  );
}
