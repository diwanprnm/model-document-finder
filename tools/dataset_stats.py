"""
Ukur isi satu folder dataset sintetis.

Angka ini yang masuk logbook, supaya "datasetnya beda" bisa dibuktikan, bukan
ditebak. Semua metrik dihitung dari quads.jsonl + JPEG di folder yang sama.

    python tools/dataset_stats.py data/synth
    python tools/dataset_stats.py data/synth --json
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def load_index(src: Path) -> list[dict]:
    path = src / "quads.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} tidak ada — bukan folder dataset")
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def rotation_deg(quad) -> float:
    """Sudut sisi atas halaman terhadap horizontal. Hanya besarnya."""
    q = np.asarray(quad, np.float32)
    v = q[1] - q[0]
    return abs(math.degrees(math.atan2(v[1], v[0])))


def stats(src: Path) -> dict:
    rows = load_index(src)
    ang = np.array([rotation_deg(r["quad"]) for r in rows])
    area = np.array([cv2.contourArea(np.asarray(r["quad"], np.float32)) / (r["w"] * r["h"])
                     for r in rows])
    outside = np.array([sum(not (0 <= x <= r["w"] and 0 <= y <= r["h"]) for x, y in r["quad"])
                        for r in rows])

    pixel_hits, grain, sizes, desk = [], [], [], []
    for r in rows:
        img = cv2.imread(str(src / r["file"]))
        if img is None:
            continue
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.asarray(r["quad"], np.int32)], 1)
        inside = m > 0

        # distraktor: benda berwarna (pulpen/kabel/jari) menandai dirinya sendiri
        sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
        pixel_hits.append(float((sat > 90).mean() > 0.01))

        # kekasaran permukaan kertas: makin tinggi, makin mirip foto HP
        lap = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_32F)
        grain.append(float(lap[inside].std()))

        sizes.append((src / r["file"]).stat().st_size)
        if (~inside).any():
            desk.append(img[~inside].reshape(-1, 3).mean(0))

    desk = np.mean(desk, 0) if desk else np.zeros(3)
    return {
        "dir": str(src).replace("\\", "/"),
        "n": len(rows),
        "rot_p50": round(float(np.median(ang)), 1),
        "rot_p90": round(float(np.quantile(ang, 0.9)), 1),
        "rot_gt30_pct": round(float((ang > 30).mean() * 100), 1),
        "area_p10": round(float(np.quantile(area, 0.1)), 2),
        "area_p50": round(float(np.median(area)), 2),
        "area_gt90_pct": round(float((area > 0.9).mean() * 100), 1),
        "offframe_pct": round(float((outside > 0).mean() * 100), 1),
        "distractor_pct": round(float(np.mean(pixel_hits) * 100), 1) if pixel_hits else 0.0,
        "grain": round(float(np.median(grain)), 1) if grain else 0.0,
        "jpg_kb": round(float(np.median(sizes)) / 1024, 1) if sizes else 0.0,
        # BGR: warmth > 0 berarti meja hangat (kayu), < 0 berarti dingin (abu/biru)
        "desk_warmth": round(float(desk[2] - desk[0]), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    s = stats(args.src)
    if args.json:
        print(json.dumps(s, ensure_ascii=False))
        return
    print(f"{s['dir']}  ({s['n']} sampel)")
    for k, label, fmt in [
        ("rot_p50", "rotasi p50", "{:.1f}°"),
        ("rot_p90", "rotasi p90", "{:.1f}°"),
        ("rot_gt30_pct", "rotasi >30°", "{:.1f}%"),
        ("area_p10", "luas p10", "{:.2f}"),
        ("area_p50", "luas p50", "{:.2f}"),
        ("area_gt90_pct", "luas >90%", "{:.1f}%"),
        ("offframe_pct", "keluar frame", "{:.1f}%"),
        ("distractor_pct", "ada distraktor", "{:.1f}%"),
        ("grain", "kekasaran kertas", "{:.1f}"),
        ("jpg_kb", "ukuran JPEG", "{:.1f} KB"),
        ("desk_warmth", "meja (R-B)", "{:+.1f}"),
    ]:
        print(f"  {label:<20} {fmt.format(s[k])}")


if __name__ == "__main__":
    main()
