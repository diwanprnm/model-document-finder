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
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    check_integrity(src, rows)
    return rows


def check_integrity(src: Path, rows: list[dict]) -> None:
    """Tangkap kerusakan akibat batch yang salah digabung, sebelum angkanya dipakai.

    Dua cara rusak yang diam-diam: index menunjuk file yang tidak ada, atau dua
    baris menunjuk file yang sama (batch kedua menimpa tanpa --start).
    """
    names = [r["file"] for r in rows]
    dup = len(names) - len(set(names))
    missing = [n for n in names if not (src / n).exists()]
    if dup or missing:
        print(f"  PERINGATAN: {dup} entri duplikat, {len(missing)} file hilang "
              f"dari {len(rows)} baris di {src}")
        if missing[:3]:
            print(f"    contoh hilang: {missing[:3]}")

    # Ada JPEG yang tidak tercatat di index? (sisa batch yang index-nya ditimpa)
    indexed = set(names)
    on_disk = {p.name for p in src.glob("*.jpg")}
    orphan = on_disk - indexed
    if orphan:
        print(f"  PERINGATAN: {len(orphan)} JPEG ada di disk tapi tidak ada di index "
              f"(contoh: {sorted(orphan)[:3]})")


def rotation_deg(quad) -> float:
    """Sudut sisi atas halaman terhadap horizontal. Hanya besarnya."""
    q = np.asarray(quad, np.float32)
    v = q[1] - q[0]
    return abs(math.degrees(math.atan2(v[1], v[0])))


def index_stats(rows: list[dict]) -> dict:
    """Metrik yang cuma butuh quads.jsonl — tidak baca JPEG, jadi cepat."""
    ang = np.array([rotation_deg(r["quad"]) for r in rows])
    area = np.array([cv2.contourArea(np.asarray(r["quad"], np.float32)) / (r["w"] * r["h"])
                     for r in rows])
    outside = np.array([sum(not (0 <= x <= r["w"] and 0 <= y <= r["h"]) for x, y in r["quad"])
                        for r in rows])
    return {
        "n": len(rows),
        "rot_p50": round(float(np.median(ang)), 1),
        "rot_p90": round(float(np.quantile(ang, 0.9)), 1),
        "rot_gt30_pct": round(float((ang > 30).mean() * 100), 1),
        "area_p10": round(float(np.quantile(area, 0.1)), 2),
        "area_p50": round(float(np.median(area)), 2),
        "area_gt90_pct": round(float((area > 0.9).mean() * 100), 1),
        "offframe_pct": round(float((outside > 0).mean() * 100), 1),
        "offframe_all4_pct": round(float((outside == 4).mean() * 100), 1),
    }


def split_ranges(n: int, edges: list[int]) -> list[tuple[str, int, int]]:
    """[0,10000,12000] + n=14000 -> [('0-9999',0,10000), ('10000-11999',10000,12000), ...]"""
    cuts = [0] + [e for e in edges if 0 < e < n] + [n]
    return [(f"{a}-{b - 1}", a, b) for a, b in zip(cuts, cuts[1:])]


def stats(src: Path) -> dict:
    rows = load_index(src)
    base = index_stats(rows)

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
        **base,
        "dir": str(src).replace("\\", "/"),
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
    ap.add_argument("--index-only", action="store_true",
                    help="lewati JPEG; cuma metrik geometri (detik, bukan menit)")
    ap.add_argument("--split", type=int, nargs="+", metavar="EDGE",
                    help="batas split, mis. --split 10000 12000  (train/val/test)")
    args = ap.parse_args()

    rows = load_index(args.src)
    if args.split:
        for name, a, b in split_ranges(len(rows), args.split):
            s = index_stats(rows[a:b])
            print(f"[{name}] " + " ".join(f"{k}={v}" for k, v in s.items()))
        return
    if args.index_only:
        print(json.dumps(index_stats(rows), ensure_ascii=False))
        return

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
