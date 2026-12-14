"""Satu-satunya fungsi metrik. Baseline (tahap 2) dan model (tahap 4) wajib pakai ini,
supaya angka keduanya bisa dibandingkan.

Aturan corner error, dipegang di semua tahap:

- satuan ‰ (per-mille) dari diagonal gambar, bukan piksel, supaya 900×1200 dan 3000×4000
  sebanding;
- dicoba 4 rotasi sudut, diambil terkecil — GT dijamin urut TL,TR,BR,BL, prediksi tidak;
- corner error dihitung hanya untuk sudut GT yang **di dalam frame**. Di dataset sintetis
  ini 65.8% sampel punya minimal satu sudut keluar gambar; model tidak mungkin menebak
  koordinat piksel yang tidak ada, jadi menagihnya cuma mengukur error floor.
"""

import json
from pathlib import Path

import numpy as np


def order_quad(q) -> np.ndarray:
    """Urutkan 4 titik jadi TL, TR, BR, BL (searah jarum jam di koordinat gambar, y ke bawah).

    Sort sudut relatif centroid naik → TL,TR,BR,BL langsung, lalu digeser supaya
    titik paling kiri-atas jadi elemen pertama. Untuk quad GT yang sudah urut, idempoten.
    """
    q = np.asarray(q, np.float32).reshape(4, 2)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    start = int(np.argmin(q.sum(1)))
    return np.roll(q, -start, axis=0)


def _aligned_variants(p: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Semua cara menempelkan pred ke GT: 4 rotasi × 2 arah putar.

    Arah putar WAJIB dicoba. OpenCV (`approxPolyDP`, `findContours`) dan
    `cv2.boxPoints` menghasilkan urutan berlawanan arah jarum jam, sedangkan quad GT
    di dataset ini searah jarum jam. Tanpa percobaan balik, error 4 px terbaca 500 px.
    """
    return np.stack([np.roll(p[::s], -k, axis=0) for s in (1, -1) for k in range(4)])


def corner_error(pred, gt, diag: float) -> float | None:
    """Mean L2 antar sudut (‰ diagonal), variasi terbaik. None kalau tidak mendeteksi.

    `gt` harus urut TL,TR,BR,BL. Sudut GT yang di luar frame dilewati — error floor-nya
    tidak adil ditagih ke pendeteksi mana pun.
    """
    if pred is None:
        return None
    p = np.asarray(pred, np.float32).reshape(4, 2)
    g = np.asarray(gt, np.float32).reshape(4, 2)
    d = np.linalg.norm(_aligned_variants(p, g) - g, axis=2).mean(1)
    return float(d.min()) / diag * 1000.0


def inside_mask(quad, w: int, h: int) -> np.ndarray:
    """True untuk sudut GT yang di dalam frame (sudut di tepi tetap dihitung di dalam)."""
    q = np.asarray(quad, np.float32)
    return (q[:, 0] >= 0) & (q[:, 0] <= w) & (q[:, 1] >= 0) & (q[:, 1] <= h)


def corner_error_inframe(pred, gt, w: int, h: int) -> float | None:
    """corner error hanya pada sudut GT yang di dalam frame. None kalau tak ada sudut
    di dalam (6.8% dataset) atau tidak mendeteksi."""
    if pred is None:
        return None
    keep = inside_mask(gt, w, h)
    if not keep.any():
        return None
    g = np.asarray(gt, np.float32).reshape(4, 2)[keep]
    p = np.asarray(pred, np.float32).reshape(4, 2)
    d = np.linalg.norm(_aligned_variants(p, g)[:, keep] - g, axis=2).mean(1)
    return float(d.min()) / float(np.hypot(w, h)) * 1000.0


def load_index(src: Path) -> list[dict]:
    path = src / "quads.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} tidak ada — bukan folder dataset")
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def summarize(rows: list[dict]) -> dict:
    """Ringkas daftar record {err, null, has_inframe}.

    Aturan penilaian: denomitor = sampel yang punya sudut GT di dalam frame (`has_inframe`).
    Di situ, deteksi gagal (`null` atau err None) dihitung **gagal**, bukan dibuang —
    kalau dibuang, pendeteksi yang menolak menjawab akan terlihat lebih bagus.
    Sampel yang semua sudutnya di luar frame tidak punya jawaban benar, jadi tidak dinilai.
    """
    scored = [r for r in rows if r["has_inframe"]]
    vals = np.array([r["err"] for r in scored if r["err"] is not None], np.float32)
    n = len(scored)
    out = {
        "n": len(rows),
        "n_eval": n,
        "null_rate": round(100.0 * sum(r["null"] for r in rows) / len(rows), 1) if rows else 0.0,
        "err_mean": round(float(vals.mean()), 1) if len(vals) else None,
        "err_p90": round(float(np.quantile(vals, 0.9)), 1) if len(vals) else None,
        "err_max": round(float(vals.max()), 1) if len(vals) else None,
    }
    for t in (5, 10, 20):
        hit = sum(1 for r in scored if r["err"] is not None and r["err"] <= t)
        out[f"pass@{t}"] = round(100.0 * hit / n, 1) if n else 0.0
    return out
