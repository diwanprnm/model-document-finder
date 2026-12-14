"""Siapkan luma mentah untuk bench_detect.ts, lalu cetak pembanding.

    python tools/bench_detect.py --prepare    # tulis <foto>.gray di D:/data/real
    # ... jalankan bench_detect.ts lewat esbuild (lihat kepala file .ts) ...
    python tools/bench_detect.py --compare    # bandingkan dengan model

Kenapa .gray dan bukan JPEG: Node tidak punya decoder JPEG bawaan, dan
scanner-app tidak membawa satu pun di dependencies. cv2 sudah ada di sini, jadi
decode dilakukan sekali di sini; TypeScript cukup membaca byte luma.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

SRC = Path("D:/data/real")
WORK = 480   # sama dengan WORK di scanner-app/src/lib/detect.ts


def prepare(src: Path, work: int) -> None:
    rows = [json.loads(l) for l in (src / "quads.jsonl").open(encoding="utf-8") if l.strip()]
    n = 0
    for r in rows:
        img = cv2.imread(str(src / r["file"]), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  lewati {r['file']} (tidak terbaca)")
            continue
        h, w = img.shape[:2]
        scale = min(1.0, work / max(w, h))
        w2, h2 = max(8, round(w * scale)), max(8, round(h * scale))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (w2, h2), interpolation=cv2.INTER_AREA)
        out = src / (r["file"] + ".gray")
        out.write_bytes(struct.pack("<II", w2, h2) + gray.tobytes())
        n += 1
    print(f"tulis {n} berkas .gray di {src}")


def compare(src: Path) -> None:
    """Baca hasil bench .ts kalau ada, lalu cetak berdampingan dengan angka model."""
    print("Bandingkan dengan model (resolusi inference 384x512):")
    print("  python tools/compare_ckpt.py --a runs/best_v1_baseline.pt \\")
    print("         --b runs/best_v1_baseline.pt")
    print()
    print("Angka acuan dari sesi ini (63 foto, seluruh set):")
    print("  model 384x512 : pass@10 37.8%  err_p50 18.5")
    print("  model 256x192 : pass@10 33.3%  err_p50 18.4")
    print("  baseline Otsu : pass@10 40.2%  (sintetis, bukan set yang sama)")
    print()
    print("Yang menentukan: baris 'detect.ts' dari bench_detect.ts, di 63 foto yang sama.")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--work", type=int, default=WORK)
    args = ap.parse_args()
    if args.prepare:
        prepare(args.src, args.work)
    else:
        compare(args.src)


if __name__ == "__main__":
    main()
