"""Sinyal kepercayaan mana yang memisahkan model gagal dari model berhasil?

Untuk tiap foto dihitung beberapa kuantitas yang bisa diketahui TANPA GT, lalu
dikelompokkan menurut error sebenarnya. Kalau sebuah sinyal memisahkan dua
kelompok di ambang tertentu, sinyal itu boleh dipakai sebagai penjaga di
inferensi; kalau tidak, penjagaan hanya akan membuang foto bagus.

    .venv\\Scripts\\python.exe tools\\guard_probe.py --src D:/data/real

Keluaran: tabel per sinyal, plus baris saran ambang.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.mask_to_quad import load_model, predict_mask, quad_from_mask
from eval.metrics import corner_error_inframe, inside_mask


def signals(prob: np.ndarray, q: np.ndarray | None) -> dict:
    """Semua GT-free. q = quad hasil ekstraksi, bisa None."""
    h, w = prob.shape
    m = prob > 0.5
    mask_area = float(m.mean())
    out = {"mask_area": mask_area, "quad_area": 0.0, "cover": 0.0,
           "outside": 1.0, "solidity": 0.0, "null": float(q is None)}
    if q is None:
        return out
    qq = np.round(np.asarray(q, np.float32)).astype(np.int32)

    if mask_area > 0:
        out["border"] = float(np.r_[m[0], m[-1], m[:, 0], m[:, -1]].mean())
    else:
        out["border"] = 0.0

    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [qq], 1)
    out["quad_area"] = float(inside.mean())
    if mask_area > 0:
        out["cover"] = float((m & (inside > 0)).sum() / max(1, m.sum()))
        out["outside"] = float((m & (inside == 0)).sum() / max(1, m.sum()))

    # solidity mask: seberapa "gumpal" mask, bukan berpecah-pecah
    cnts, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        ha = cv2.contourArea(hull)
        out["solidity"] = float(cv2.contourArea(c) / ha) if ha > 0 else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("D:/data/real"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/best_v1_baseline.pt"))
    ap.add_argument("--out", type=Path, default=Path("runs/guard_probe.json"))
    args = ap.parse_args()

    rows = [json.loads(l) for l in (args.src / "quads.jsonl").open(encoding="utf-8") if l.strip()]
    model = load_model(args.ckpt)
    recs = []
    for i, r in enumerate(rows):
        img = cv2.imread(str(args.src / r["file"]))
        if img is None:
            continue
        prob = predict_mask(model, img)
        q = quad_from_mask(prob)
        # quadraturan: prediksi harus urut supaya corner_error membandingkan yang benar
        from eval.metrics import order_quad
        qo = None if q is None else order_quad(q)
        err = corner_error_inframe(qo, r["quad"], r["w"], r["h"])
        if not inside_mask(r["quad"], r["w"], r["h"]).any() or err is None:
            continue
        s = signals(prob, q)
        s.update(file=r["file"], err=float(err))
        recs.append(s)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(rows)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(recs, indent=1), encoding="utf-8")

    good = [r for r in recs if r["err"] <= 10]
    bad = [r for r in recs if r["err"] > 100]
    print(f"\nn={len(recs)}  bagus(err<=10)={len(good)}  hancur(err>100)={len(bad)}")
    print(f"{'sinyal':11s} {'bagus p50':>10s} {'hancur p50':>11s} {'pisah?':>8s}")
    for k in ("mask_area", "quad_area", "cover", "outside", "solidity", "border"):
        a = np.array([r[k] for r in good])
        b = np.array([r[k] for r in bad])
        if not len(a) or not len(b):
            continue
        pa, pb = np.percentile(a, 50), np.percentile(b, 50)
        spread = (abs(pa - pb) / (np.percentile(np.r_[a, b], 90)
                                  - np.percentile(np.r_[a, b], 10) + 1e-9))
        print(f"{k:11s} {pa:10.3f} {pb:11.3f} {spread:8.2f}")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
