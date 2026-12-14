"""Preview model di folder foto tanpa label — tahap 5, langkah 1.

Tidak menghitung error (tidak ada GT). Yang dihasilkan: overlay mask+quad per foto,
satu contact sheet untuk dilihat sekaligus, dan null_rate kasar.

    .venv\\Scripts\\python.exe tools\\preview_real.py --src D:\\data\\real
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.mask_to_quad import load_model, predict_mask, quad_from_mask, ordinal

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def overlay(img, prob, q):
    vis = img.copy()
    m = (prob > 0.5).astype(np.uint8)
    tint = np.zeros_like(vis)
    tint[..., 1] = 255                     # hijau = mask
    vis = np.where(m[..., None] > 0, (0.65 * vis + 0.35 * tint).astype(np.uint8), vis)
    if q is not None:
        cv2.polylines(vis, [np.int32(ordinal(q))], True, (0, 0, 255), 4)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("D:/data/real"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/synth_model/best.pt"))
    ap.add_argument("--out", type=Path, default=Path("runs/real_preview"))
    ap.add_argument("--cell", type=int, default=320, help="lebar thumbnail di contact sheet")
    args = ap.parse_args()

    files = sorted(p for p in args.src.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"tidak ada gambar di {args.src}")

    model = load_model(args.ckpt)
    args.out.mkdir(parents=True, exist_ok=True)

    tiles, nulls, ratios = [], 0, []
    for p in files:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  lewat (tak terbaca): {p.name}")
            continue
        prob = predict_mask(model, img)
        q = quad_from_mask(prob)
        nulls += q is None
        ratios.append(img.shape[1] / img.shape[0])
        vis = overlay(img, prob, q)
        cv2.imwrite(str(args.out / f"prev_{p.stem}.jpg"), vis)
        h = round(args.cell * img.shape[0] / img.shape[1])
        tiles.append(cv2.resize(vis, (args.cell, h)))

    th = max(t.shape[0] for t in tiles)
    cols = min(6, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * th, cols * args.cell, 3), 30, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * th:r * th + t.shape[0], c * args.cell:(c + 1) * args.cell] = t
    cv2.imwrite(str(args.out / "grid.jpg"), sheet)

    r = np.array(ratios)
    print(f"{len(tiles)} foto -> {args.out / 'grid.jpg'}")
    print(f"null: {nulls}/{len(tiles)} ({100 * nulls / max(1, len(tiles)):.0f}%) tidak ada quad")
    print(f"rasio w/h: p50={np.median(r):.2f} min={r.min():.2f} max={r.max():.2f} "
          f"(latih 3:4 = 0.75; beda jauh = gambar terdistorsi saat resize)")


if __name__ == "__main__":
    main()
