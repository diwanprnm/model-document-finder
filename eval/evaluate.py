"""Jalankan baseline di SATU split (default test), simpan error per sampel ke JSON.

Kenapa disimpan, bukan langsung dicetak: report.py bisa mengiris ulang per kondisi
tanpa menjalankan detektor lagi (baca 2000 JPEG itu lambat, mengiris dict itu instan).

    python eval/evaluate.py --src D:/data/synth10k --split 12000 14000 --out runs/baseline_test.json
    python eval/evaluate.py --src ... --split 12000 14000 --nf 200   # uji cepat
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baseline.detect_classic import detect
from eval.metrics import corner_error_inframe, inside_mask, load_index


def conditions(img, quad, rw, rh) -> dict:
    """Label kondisi per sampel. Dipakai report.py untuk mengiris tabel."""
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(quad, np.int32)], 1)
    inside = m > 0
    desk = img[~inside].reshape(-1, 3).mean(0) if (~inside).any() else img.reshape(-1, 3).mean(0)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    return {
        "offframe": bool((~inside_mask(quad, rw, rh)).any()),
        "area_gt90": bool(cv2.contourArea(np.asarray(quad, np.float32)) / (rw * rh) > 0.9),
        "rot_gt30": bool(abs(np.degrees(np.arctan2(quad[1][1] - quad[0][1],
                                                  quad[1][0] - quad[0][0]))) > 30),
        "desk_bright": bool(desk.mean() > 150),
        "distractor": bool((sat > 90).mean() > 0.01),
    }


def evaluate(src: Path, rows: list[dict], detect_fn=detect) -> list[dict]:
    """Detektor apa pun (baseline sekarang, model tahap 4 nanti) menghasilkan record
    yang sama, jadi metrik & report tidak perlu diubah saat model masuk.

    `detect_fn` menerima gambar **BGR** — warna, bukan grayscale, karena model butuh
    warna. Konversi ke grayscale adalah urusan detektor yang memang membutuhkannya.
    """
    out = []
    t0 = time.time()
    for i, r in enumerate(rows):
        img = cv2.imread(str(src / r["file"]))
        if img is None:
            continue
        gt = np.asarray(r["quad"], np.float32)
        w, h = r["w"], r["h"]
        pred = detect_fn(img)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
        out.append({
            "file": r["file"],
            # GT di luar frame dilewati (65.8% sampel) — error floor tidak adil ditagih.
            "err": corner_error_inframe(pred, gt, w, h),
            "null": pred is None,
            "has_inframe": bool(inside_mask(gt, w, h).any()),
            "cond": conditions(img, gt, w, h),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("D:/data/synth10k"))
    ap.add_argument("--split", type=int, nargs=2, default=[12000, 14000],
                    metavar=("START", "END"), help="rentang index, default test 12000-13999")
    ap.add_argument("--ckpt", type=Path, default=None,
                    help="checkpoint model; tanpa ini pakai baseline Otsu")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: runs/model_test.json atau runs/baseline_test.json")
    ap.add_argument("--nf", type=int, default=0, help="batasi jumlah, 0 = semua")
    args = ap.parse_args()

    detect_fn = detect
    if args.ckpt:
        from eval.mask_to_quad import detect_factory
        detect_fn = detect_factory(args.ckpt)
    else:
        # Baseline Otsu membutuhkan grayscale; model justru butuh warna.
        gray_only = detect

        def detect_fn(img):
            return gray_only(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    out_path = args.out or Path("runs/model_test.json" if args.ckpt else "runs/baseline_test.json")

    rows = load_index(args.src)[args.split[0]:args.split[1]]
    if args.nf:
        rows = rows[:args.nf]

    t0 = time.time()
    out = evaluate(args.src, rows, detect_fn)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out), encoding="utf-8")
    ok = sum(1 for r in out if r["err"] is not None)
    null = sum(1 for r in out if r["null"])
    print(f"done -> {out_path}  ({len(out)} sampel, {ok} error terhitung, "
          f"{null} tak terdeteksi, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
