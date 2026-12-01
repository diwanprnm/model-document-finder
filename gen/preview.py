"""
Lihat 20 sampel hasil generator, dengan quad GT digambar.

    python gen/preview.py --src data/synth --out runs/preview --n 20
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/synth"))
    ap.add_argument("--out", type=Path, default=Path("runs/preview"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cols", type=int, default=5)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.src / "quads.jsonl", encoding="utf-8")]
    if not rows:
        raise SystemExit("quads.jsonl kosong — jalankan gen/make_synth.py dulu")
    step = max(1, len(rows) // args.n)
    picks = rows[::step][:args.n]

    tiles = []
    for r in picks:
        img = cv2.imread(str(args.src / r["file"]))
        q = np.array(r["quad"], np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [q], True, (0, 0, 255), 3)
        for p in q.reshape(-1, 2):
            cv2.circle(img, tuple(p), 7, (0, 255, 0), -1)
        img = cv2.resize(img, (270, 360))
        tiles.append(img)

    cols = min(args.cols, len(tiles))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "grid.png"
    cv2.imwrite(str(path), grid)
    print(f"{len(picks)} sampel -> {path}")


if __name__ == "__main__":
    main()
