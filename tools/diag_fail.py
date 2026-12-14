"""Lihat kenapa satu foto gagal: mask, quad model, quad baseline, GT — satu gambar.

    .venv\\Scripts\\python.exe tools\\diag_fail.py --files 1602994546986.jpg IMG-20201014-WA0002.jpg

Keluar ke runs/diag/<nama>.jpg. Hijau = GT, merah = model, biru = baseline Otsu,
panel kanan = peta probabilitas mask (terang = kertas menurut model).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baseline.detect_classic import detect as detect_classic
from eval.mask_to_quad import load_model, ordinal, predict_mask, quad_from_mask


def overlay(img, quads):
    vis = img.copy()
    for q, color, thick in quads:
        if q is not None:
            cv2.polylines(vis, [np.round(np.asarray(q, np.float32)).astype(np.int32)],
                          True, color, thick)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("D:/data/real"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/best_v1_baseline.pt"))
    ap.add_argument("--out", type=Path, default=Path("runs/diag"))
    ap.add_argument("--files", nargs="+", required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    labels = {r["file"]: r for r in
              (json.loads(l) for l in (args.src / "quads.jsonl").open(encoding="utf-8") if l.strip())}
    model = load_model(args.ckpt)

    for name in args.files:
        img = cv2.imread(str(args.src / name))
        if img is None:
            print(f"{name}: tidak terbaca")
            continue
        r = labels.get(name)
        if r is None:
            print(f"{name}: tidak ada di quads.jsonl")
            continue

        prob = predict_mask(model, img)
        qm = quad_from_mask(prob)
        if qm is not None:
            qm = ordinal(qm)
        qb = detect_classic(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

        vis = overlay(img, [([r["quad"]], (0, 200, 0), 3),
                            (qm, (0, 0, 255), 3),
                            (qb, (255, 120, 0), 3)])
        heat = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        side = np.hstack([vis, heat])
        s = 700 / side.shape[0]
        side = cv2.resize(side, (round(side.shape[1] * s), 700))
        cv2.imwrite(str(args.out / name), side)
        print(f"{name}: mask area {float((prob > 0.5).mean()):.2f} frame, "
              f"model={'null' if qm is None else 'ada'}, baseline={'null' if qb is None else 'ada'}")

    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
