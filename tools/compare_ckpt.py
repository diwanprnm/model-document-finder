"""Bandingkan dua checkpoint di set yang sama. Satu perintah, satu tabel.

    python tools/compare_ckpt.py --a runs/best_v1_baseline.pt --b runs/aug_model/best.pt
    python tools/compare_ckpt.py --a runs/best_v1_baseline.pt --b runs/aug_model/best.pt --src D:/data/real

Kenapa perlu: `val_iou` di data sintetis tidak pernah menangkap domain gap. Yang
menentukan adalah pass@10 di foto asli. Skrip ini menjalankan KEDUA model pada
gambar yang sama lalu membandingkan per file, jadi tidak ada perbedaan split.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from eval.mask_to_quad import load_model, predict_mask, quad_from_mask  # noqa: E402
from eval.metrics import corner_error_inframe  # noqa: E402


def run(ckpt: Path, src: Path, rows: list[dict]) -> list[dict]:
    model = load_model(ckpt)
    out = []
    for r in rows:
        img = cv2.imread(str(src / r["file"]))
        if img is None:
            continue
        q = quad_from_mask(predict_mask(model, img))
        out.append({
            "file": r["file"],
            "err": corner_error_inframe(q, r["quad"], r["w"], r["h"]),
            "null": q is None,
            "has_inframe": True,
            "cond": {"offframe": False, "area_gt90": False, "rot_gt30": False,
                     "desk_bright": False, "distractor": False},
        })
    return out


def summarize(rows: list[dict]) -> dict:
    errs = np.array([r["err"] for r in rows if r["err"] is not None], np.float32)
    return {
        "n": len(rows),
        "err_mean": round(float(errs.mean()), 1) if len(errs) else None,
        "err_p50": round(float(np.median(errs)), 1) if len(errs) else None,
        "err_p90": round(float(np.quantile(errs, .9)), 1) if len(errs) else None,
        "pass@5": round(100 * float((errs <= 5).mean()), 1) if len(errs) else 0.0,
        "pass@10": round(100 * float((errs <= 10).mean()), 1) if len(errs) else 0.0,
        "pass@20": round(100 * float((errs <= 20).mean()), 1) if len(errs) else 0.0,
        "null_rate": round(100 * sum(r["null"] for r in rows) / max(1, len(rows)), 1),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="checkpoint lama (baseline)")
    ap.add_argument("--b", type=Path, required=True, help="checkpoint baru")
    ap.add_argument("--src", type=Path, default=Path("D:/data/real"))
    ap.add_argument("--out", type=Path, default=None, help="simpan hasil per file ke JSON")
    args = ap.parse_args()

    rows = [json.loads(l) for l in (args.src / "quads.jsonl").open(encoding="utf-8")
            if l.strip()]
    if not rows:
        raise SystemExit(f"tidak ada label di {args.src / 'quads.jsonl'}")

    ra, rb = run(args.a, args.src, rows), run(args.b, args.src, rows)
    sa, sb = summarize(ra), summarize(rb)

    print(f"# {args.src}  ({len(ra)} foto)\n")
    cols = ["err_mean", "err_p50", "err_p90", "pass@5", "pass@10", "pass@20", "null_rate"]
    print(f"{'':<12}" + "".join(f"{c:>10}" for c in cols) + f"{'delta':>12}")
    for label, s in [("A (lama)", sa), ("B (baru)", sb)]:
        print(f"{label:<12}" + "".join(f"{s[c]:>10}" for c in cols))
    print(f"{'selisih':<12}" + "".join(
        f"{(sb[c] - sa[c]) if sb[c] is not None and sa[c] is not None else 0:>+10.1f}"
        for c in cols))

    ba = {r["file"]: r for r in ra}
    common = [(r, ba[r["file"]]) for r in rb if r["file"] in ba
              and r["err"] is not None and ba[r["file"]]["err"] is not None]
    win = sum(1 for b, a in common if b["err"] < a["err"])
    print(f"\nB lebih baik di {win}/{len(common)} foto")

    verdict = "MENANG" if sb["pass@10"] > sa["pass@10"] else (
        "seri" if sb["pass@10"] == sa["pass@10"] else "KALAH")
    print(f"gerbang pass@10: {verdict}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"a": sa, "b": sb, "a_rows": ra, "b_rows": rb},
                                       indent=2), encoding="utf-8")
        print(f"detail -> {args.out}")


if __name__ == "__main__":
    main()
