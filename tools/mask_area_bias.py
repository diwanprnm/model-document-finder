"""Bias luas mask: apakah model cenderung melebarkan atau menyusutkan kertas?

Untuk tiap foto: luas mask prediksi vs luas GT (dari quad), keduanya sebagai fraksi
frame. Yang dicetak bias per pita luas GT — positif berarti model melebarkan.

    .venv\\Scripts\\python.exe tools\\mask_area_bias.py --ckpt runs\\synth_full_v2\\best.pt

Dipisah per pita karena kesalahan menyusut dan melebar bisa saling menutupi kalau
dirata-rata seluruh set. Tanda yang berlawanan antar pita adalah tanda dua mode
kegagalan berbeda, bukan satu.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.mask_to_quad import load_model, predict_mask


def quad_area_frac(q, w: int, h: int) -> float:
    q = np.asarray(q, np.float32)
    x, y = q[:, 0], q[:, 1]
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2 / (w * h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("D:/data/real"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/best_v1_baseline.pt"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = [json.loads(l) for l in (args.src / "quads.jsonl").open(encoding="utf-8") if l.strip()]
    model = load_model(args.ckpt)
    recs = []
    for r in rows:
        img = cv2.imread(str(args.src / r["file"]))
        if img is None:
            continue
        gt = quad_area_frac(r["quad"], r["w"], r["h"])
        pred = float((predict_mask(model, img) > 0.5).mean())
        recs.append({"file": r["file"], "gt": float(gt), "pred": float(pred),
                     "ratio": float(pred / max(gt, 1e-6))})

    print(f"{args.ckpt}  n={len(recs)}")
    print(f"{'pita luas GT':16s} {'n':>4s} {'GT p50':>7s} {'pred p50':>9s} {'rasio p50':>10s}")
    bands = [(0.0, 0.4), (0.4, 0.7), (0.7, 0.9), (0.9, 1.01)]
    for lo, hi in bands:
        g = [r for r in recs if lo <= r["gt"] < hi]
        if not g:
            continue
        print(f"{f'{lo:.2f}-{hi:.2f}':16s} {len(g):4d} "
              f"{np.median([r['gt'] for r in g]):7.2f} "
              f"{np.median([r['pred'] for r in g]):9.2f} "
              f"{np.median([r['ratio'] for r in g]):10.2f}")
    allr = np.array([r["ratio"] for r in recs])
    print(f"\nrasio pred/GT seluruh set: p10 {np.percentile(allr, 10):.2f} "
          f"p50 {np.median(allr):.2f} p90 {np.percentile(allr, 90):.2f}")
    print(f"menyusut (<0.7): {(allr < 0.7).sum()}   melebar (>1.3): {(allr > 1.3).sum()}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(recs, indent=1), encoding="utf-8")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
