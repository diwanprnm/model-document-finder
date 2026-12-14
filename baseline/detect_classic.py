"""Baseline klasik — sengaja naif. Ini titik nol yang harus dikalahkan model.

Otsu → contour terbesar → approxPolyDP 4 titik. Tanpa model, tanpa trik.
Kalau model tidak bisa menang jauh dari ini, model itu tidak layak dipakai.

Kenapa hanya binerisasi Otsu (bukan putih+invert): kertas di dataset ini lebih terang
dari meja, jadi sisi terang adalah kandidat. Menambah sisi gelap membuat detektor
memilih bayangan/tepi frame sebagai "kertas" dan menurunkan hasil — sudah diukur, bukan
dugaan (runs/bench_baseline2.py).

    python baseline/detect_classic.py <folder>       # lihat 1 gambar
"""

import sys
from pathlib import Path

import cv2
import numpy as np


def detect(gray: np.ndarray) -> np.ndarray | None:
    """Kembalikan 4×2 sudut (urut sembarang), atau None kalau gagal."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.02 * w * h:
        return None
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.05, 0.08, 0.12):
        ap = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float32)
    # Gagal jadi 4 titik: minAreaRect sebagai tebakan terakhir. Tanpa ini null_rate 62%;
    # dengan ini 56% — 6 poin lebih sedikit yang menyerah.
    (cx, cy), (bw, bh), ang = cv2.minAreaRect(c)
    return cv2.boxPoints(((cx, cy), (bw, bh), ang)).astype(np.float32)


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/data/synth10k")
    for p in sorted(src.glob("*.jpg"))[:1]:
        img = cv2.imread(str(p))
        q = detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        print(p.name, "->", None if q is None else q.round(1).tolist())
