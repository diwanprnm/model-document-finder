"""Ukur aturan "serahkan ke detektor lain" dengan validasi split-half.

Kenapa split-half: memilih ambang penjaga pada seluruh set lalu menilai set yang
sama membuat angkanya selalu terlihat bagus. Di sini ambang dipilih di separuh A,
dinilai di separuh B, lalu dibalik dan dirata-rata. Angka itulah yang dipakai.

Butuh dua berkas hasil lebih dulu:
    runs/guard_probe.json  <- tools/guard_probe.py
    runs/detect_ts.json    <- tools/bench_detect.ts

    .venv\\Scripts\\python.exe tools/hybrid_probe.py
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def load(name: str) -> dict:
    return {r["file"]: r for r in json.loads((RUNS / name).read_text(encoding="utf-8"))}


def pass_at(errs: dict, keys: list[str], t: int) -> float:
    hit = sum(1 for k in keys if errs.get(k) is not None and errs[k] <= t)
    return 100.0 * hit / len(keys)


def main() -> None:
    probe = load("guard_probe.json")
    base = {r["file"]: (None if r["null"] else r["err"])
            for r in json.loads((RUNS / "real_baseline.json").read_text(encoding="utf-8"))}
    if not (RUNS / "detect_ts.json").exists():
        raise SystemExit("runs/detect_ts.json belum ada — jalankan tools/bench_detect.ts dulu")
    dts = {r["file"]: r["err"] for r in json.loads(
        (RUNS / "detect_ts.json").read_text(encoding="utf-8"))}

    keys = sorted(k for k in probe if k in base and k in dts)
    model = {k: probe[k]["err"] for k in keys}
    print(f"n={len(keys)}  model pass@10 {pass_at(model, keys, 10):.1f}%  "
          f"baseline {pass_at(base, keys, 10):.1f}%  detect.ts {pass_at(dts, keys, 10):.1f}%")

    rules = {
        "solidity < t": lambda r, t: r["solidity"] < t,
        "cover < t": lambda r, t: r["cover"] < t,
        "outside > t": lambda r, t: r["outside"] > t,
        "quad_area < t": lambda r, t: r["quad_area"] < t,
    }
    fallbacks = {"baseline": base, "detect.ts": dts}
    thresholds = [round(x * 0.05, 2) for x in range(6, 20)]

    rng = random.Random(7)
    order = keys[:]
    rng.shuffle(order)
    halves = [order[:len(order) // 2], order[len(order) // 2:]]
    if len(halves[1]) > len(halves[0]):
        halves[0].append(halves[1].pop())

    results = []
    for rname, rule in rules.items():
        for fname, fb in fallbacks.items():
            for t in thresholds:
                vals = []
                for a, b in (halves, halves[::-1]):
                    best = max(thresholds, key=lambda tt: pass_at(
                        {k: (fb[k] if rule(probe[k], tt) else model[k]) for k in a}, a, 10))
                    h = {k: (fb[k] if rule(probe[k], best) else model[k]) for k in b}
                    vals.append(pass_at(h, b, 10))
                results.append((sum(vals) / 2, rname, fname, t))
    results.sort(reverse=True)

    print(f"\n{'aturan':22s} {'cadangan':10s} {'ambang':>6s} {'pass@10 (held-out)':>19s}")
    for v, rname, fname, t in results[:8]:
        print(f"{rname:22s} {fname:10s} {t:6.2f} {v:18.1f}%")

    best = results[0][0]
    solo = max(pass_at(model, keys, 10), pass_at(base, keys, 10), pass_at(dts, keys, 10))
    print(f"\nterbaik hybrid {best:.1f}%  vs detektor tunggal terbaik {solo:.1f}%  "
          f"selisih {best - solo:+.1f} poin")
    if best - solo < 2:
        print("selisih < 2 poin: tidak layak jadi aturan produksi.")


if __name__ == "__main__":
    main()
