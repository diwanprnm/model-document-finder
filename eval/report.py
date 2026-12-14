"""Cetak tabel tahap 2 dari runs/baseline_test.json — diiris per kondisi.

    python eval/report.py runs/baseline_test.json
    python eval/report.py runs/baseline_test.json --md   # tempel ke README/LOGBOOK

Kolom `err_*` hanya sudut GT di dalam frame. `null_rate` = gagal total mendeteksi,
dihitung dari semua gambar. Gambar tanpa sudut GT di dalam frame (6.8%) tidak
dinilai error-nya, tapi tetap dihitung null_rate-nya kalau detektor gagal.
"""

import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # label pakai "≥"; cmd cp1252
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.metrics import summarize

# (label, filter) — urutan sengaja: total dulu, lalu pecahan yang saling menutup.
SLICES = [
    ("semua", lambda r: True),
    ("di dalam frame", lambda r: not r["cond"]["offframe"]),
    ("keluar frame (≥1 sudut)", lambda r: r["cond"]["offframe"]),
    ("rotasi>30°", lambda r: r["cond"]["rot_gt30"]),
    ("area>90%", lambda r: r["cond"]["area_gt90"]),
    ("meja terang", lambda r: r["cond"]["desk_bright"]),
    ("meja gelap", lambda r: not r["cond"]["desk_bright"]),
    ("ada distraktor", lambda r: r["cond"]["distractor"]),
    ("tanpa distraktor", lambda r: not r["cond"]["distractor"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, nargs="?", default=Path("runs/baseline_test.json"))
    ap.add_argument("--md", action="store_true", help="format markdown")
    args = ap.parse_args()

    rows = json.loads(args.src.read_text(encoding="utf-8"))
    print(f"# {args.src}  ({len(rows)} sampel)\n")

    headers = ["kondisi", "n", "err_mean", "err_p90", "pass@5", "pass@10", "pass@20",
               "null_rate"]
    table = []
    for label, fn in SLICES:
        sub = [r for r in rows if fn(r)]
        if not sub:
            continue
        s = summarize(sub)
        table.append([label, s["n"], s["err_mean"], s["err_p90"], s["pass@5"],
                      s["pass@10"], s["pass@20"], s["null_rate"]])

    if args.md:
        print("| " + " | ".join(headers) + " |")
        print("|" + "|".join(["---"] * len(headers)) + "|")
        for row in table:
            print("| " + " | ".join("—" if v is None else str(v) for v in row) + " |")
    else:
        widths = [max(len(str(r[i])) for r in table + [headers]) for i in range(len(headers))]
        for row in [headers] + table:
            print("  ".join(str(v).ljust(w) if i < 1 else str(v).rjust(w)
                            for i, (v, w) in enumerate(zip(row, widths))))


if __name__ == "__main__":
    main()
