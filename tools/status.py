"""Cek progress tanpa perlu ingat angka. Baca apa adanya, jangan menebak.

    python tools/status.py              # ringkas: tahap + angka
    python tools/status.py --md         # tempel ke LOGBOOK/README
    python tools/status.py --html runs/status.html   # papan visual (buka di browser)

Sumber kebenaran hanya file yang ada di disk. Kalau artefak tidak ada, tahap
ditandai "belum" — itu berarti, bukan kegagalan skrip.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import summarize  # noqa: E402

SYNTH = Path("D:/data/synth10k")


def count_synth(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.glob("*.jpg"))


def jload(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def train_log(path: Path) -> dict | None:
    if not path.is_file():
        return None
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return None
    best = max(rows, key=lambda r: r["val_iou"])
    return {"epochs": len(rows), "best": best, "last": rows[-1]}


def size_mb(path: Path) -> float | None:
    return round(path.stat().st_size / 1e6, 1) if path.is_file() else None


def collect() -> dict:
    checks = {}
    checks["train"] = train_log(ROOT / "runs/synth_model/log.jsonl")
    checks["ckpt_mb"] = size_mb(ROOT / "runs/synth_model/best.pt")

    synth_files = count_synth(SYNTH)
    checks["synth"] = {"file": synth_files, "dir": str(SYNTH),
                       "index": (SYNTH / "quads.jsonl").is_file()}

    checks["model"] = jload(ROOT / "runs/model_test.json")
    checks["baseline"] = jload(ROOT / "runs/baseline_test.json")
    checks["real_model"] = jload(ROOT / "runs/real_gap.json")
    checks["real_baseline"] = jload(ROOT / "runs/real_baseline.json")
    checks["onnx"] = sorted(p.name for p in (ROOT / "export").glob("*.onnx"))
    return checks


def model_vs_base(model, base) -> dict | None:
    """Bandingkan per file. `err` model lebih kecil = lebih baik."""
    if not model or not base:
        return None
    b = {r["file"]: r for r in base}
    pairs = [(r, b[r["file"]]) for r in model if r["file"] in b]
    if not pairs:
        return None
    s_m = summarize([m for m, _ in pairs])
    s_b = summarize([g for _, g in pairs])
    # err None = semua sudut GT keluar frame; tidak bisa dibandingkan, lewati.
    ranked = [(m["err"], g["err"]) for m, g in pairs
              if m["err"] is not None and g["err"] is not None and m["has_inframe"]]
    better = sum(1 for a, c in ranked if a < c)
    return {"n": len(pairs), "ranked": len(ranked), "model": s_m, "base": s_b,
            "better": better, "gate": s_m["pass@10"] >= s_b["pass@10"]}


def fmt(s: dict) -> str:
    if s["err_mean"] is None:
        return f"tidak ada sudut GT di dalam frame (n={s['n']}, null {s['null_rate']}%)"
    return (f"err {s['err_mean']}‰  pass@5 {s['pass@5']}%  "
            f"pass@10 {s['pass@10']}%  pass@20 {s['pass@20']}%  null {s['null_rate']}%")


def render_text(c: dict) -> str:
    out = [f"# status model-document-finder  ({datetime.now():%Y-%m-%d %H:%M})", ""]

    t = c["train"]
    if t:
        b = t["best"]
        out.append(f"T1-T3  training   {t['epochs']} epoch, val IoU terbaik {b['val_iou']} "
                   f"(epoch {b['epoch']}), checkpoint {c['ckpt_mb']} MB")
    else:
        out.append("T1-T3  training   belum ada runs/synth_model/log.jsonl")

    s = c["synth"]
    if s["file"] and s["index"]:
        out.append(f"T1     dataset    {s['file']:,} sampel di {s['dir']} + quads.jsonl")
    else:
        out.append(f"T1     dataset    KURANG: {s['file']} jpg di {s['dir']}, "
                   f"index {'ada' if s['index'] else 'TIDAK ADA'}")

    for label, key, tag in [("T2     baseline", "baseline", "sintetis"),
                            ("T4     model", "model", "sintetis")]:
        d = c[key]
        out.append(f"{label:<16} {tag}   {fmt(summarize(d)) if d else 'belum dievaluasi'}")

    cmp = model_vs_base(c["model"], c["baseline"])
    if cmp:
        out.append(f"       menang      model lebih baik di {cmp['better']}/{cmp['n']} "
                   f"sampel sintetis")
        out.append(f"       selisih     pass@10 {cmp['model']['pass@10'] - cmp['base']['pass@10']:+.1f} "
                   f"poin versus baseline")

    rcmp = model_vs_base(c["real_model"], c["real_baseline"])
    if rcmp:
        verdict = "LULUS gerbang" if rcmp["gate"] else "TIDAK lulus (pass@10 kalah)"
        out.append("")
        out.append(f"T5     foto asli  {rcmp['n']} foto berlabel")
        out.append(f"       baseline    {fmt(rcmp['base'])}")
        out.append(f"       model       {fmt(rcmp['model'])}")
        out.append(f"       gerbang     {verdict}; model lebih baik di "
                   f"{rcmp['better']}/{rcmp['n']} foto")
    else:
        out.append("")
        out.append("T5     foto asli  belum ada label / belum dievaluasi "
                   "(python tools/label_quads.py)")

    out.append("")
    if c["onnx"]:
        out.append(f"T6     export     {len(c['onnx'])} file ONNX: {', '.join(c['onnx'])}")
    else:
        out.append("T6     export     belum ada .onnx di export/")

    missing = []
    if not t:
        missing.append("latih model: python train/train.py --epochs 10")
    if not c["model"]:
        missing.append("evaluasi sintetis: python eval/evaluate.py ...")
    if not rcmp:
        missing.append("label foto asli: python tools/label_quads.py")
    elif not rcmp["gate"]:
        missing.append("tambah foto asli, ulangi fine-tune (T5)")
    if not c["onnx"]:
        missing.append("export ONNX (T6), lalu jalankan fixture scanner-app (T7)")
    out.append("langkah berikutnya:")
    out += [f"  {i}. {m}" for i, m in enumerate(missing, 1)] or ["  - tidak ada, semua artefak lengkap"]

    return "\n".join(out)


def render_md(c: dict) -> str:
    rows = [("tahap", "artefak", "status", "angka")]
    t = c["train"]
    rows.append(("T1-T3", "runs/synth_model/", "selesai" if t else "belum",
                 f"{t['epochs']} epoch, val IoU {t['best']['val_iou']}" if t else "—"))
    s = c["synth"]
    rows.append(("T1", s["dir"], "selesai" if s["file"] and s["index"] else "belum",
                 f"{s['file']:,} sampel"))
    for key, name in [("baseline", "runs/baseline_test.json"), ("model", "runs/model_test.json")]:
        d = c[key]
        rows.append(("T2" if key == "baseline" else "T4", name,
                     "selesai" if d else "belum", fmt(summarize(d)) if d else "—"))
    rcmp = model_vs_base(c["real_model"], c["real_baseline"])
    rows.append(("T5", "runs/real_gap.json",
                 ("LULUS" if rcmp["gate"] else "kalah") if rcmp else "belum",
                 fmt(rcmp["model"]) + " (baseline " + fmt(rcmp["base"]) + ")" if rcmp else "—"))
    rows.append(("T6", "export/*.onnx", "selesai" if c["onnx"] else "belum",
                 ", ".join(c["onnx"]) or "—"))
    md = ["| " + " | ".join(rows[0]) + " |", "|" + "|".join(["---"] * 4) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(md)


def serve(port: int, out: Path) -> None:
    """Sajikan papan di http://127.0.0.1:<port>/, dibuat ulang tiap kali halaman diminta.

    Kenapa server, bukan file diam: tombol T3 cuma menjalankan perintah, dan preview
    T3 menampilkan port — bukan path file. Dengan begini, klik tombol = papan segar.
    Hanya 127.0.0.1, tidak bisa diakses dari jaringan.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.split("?")[0] not in ("/", "/index.html"):
                self.send_error(404)
                return
            out.parent.mkdir(parents=True, exist_ok=True)
            body = render_html(collect()).encode("utf-8")
            out.write_bytes(body)  # sisakan salinan untuk dibuka manual
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a) -> None:  # jangan banjiri terminal
            pass

    url = f"http://127.0.0.1:{port}/"
    print(f"papan status: {url}   (Ctrl+C untuk berhenti)")
    try:
        ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    except KeyboardInterrupt:
        print("\nberhenti")


def render_html(c: dict) -> str:
    """Papan sederhana: satu blok per tahap. Tidak pakai JS, jadi bisa dibuka offline."""
    t = c["train"]
    s = c["synth"]
    rcmp = model_vs_base(c["real_model"], c["real_baseline"])
    sc = model_vs_base(c["model"], c["baseline"])

    def card(code, title, body, chips, st="belum"):
        chip_html = "".join(f'<span class="chip">{x}</span>' for x in chips)
        return (f'<article class="card {st}"><div class="code">{code}</div>'
                f'<h3>{title}</h3><p>{body}</p><div class="chips">{chip_html}</div></article>')

    cards = []
    cards.append(card("T1", "Dataset sintetis",
                      f"{s['file']:,} JPEG di <code>{s['dir']}</code>, index "
                      f"{'ada' if s['index'] else 'tidak ada'}.",
                      [f"{s['file']:,} sampel", "quads.jsonl" if s["index"] else "index hilang"],
                      "selesai" if s["file"] and s["index"] else "belum"))
    cards.append(card("T2", "Baseline klasik",
                      "Lantai yang harus dikalahkan model.",
                      [f"sintetis {summarize(c['baseline'])['pass@10']}% pass@10"] if c["baseline"]
                      else ["belum ada eval"],
                      "selesai" if c["baseline"] else "belum"))
    if t:
        b = t["best"]
        cards.append(card("T3", "Model segmen",
                          f"UNet, {t['epochs']} epoch, checkpoint {c['ckpt_mb']} MB.",
                          [f"IoU {b['val_iou']}", f"{c['ckpt_mb']} MB"], "selesai"))
    else:
        cards.append(card("T3", "Model segmen", "Belum dilatih.", ["belum ada log"], "belum"))
    if c["model"]:
        m = summarize(c["model"])
        chips = [f"err {m['err_mean']}‰", f"pass@10 {m['pass@10']}%", f"null {m['null_rate']}%"]
        if sc:
            chips.append(f"menang {sc['better']}/{sc['n']}")
        cards.append(card("T4", "Mask → quad + eval", "Evaluasi 2.000 sampel test.",
                          chips, "selesai"))
    if rcmp:
        done = rcmp["gate"]
        cards.append(card("T5", "Fine-tune foto asli",
                          f"{rcmp['n']} foto berlabel. Gerbang: "
                          f"{'lulus' if done else 'belum lulus (pass@10 kalah)'}.",
                          [f"model pass@10 {rcmp['model']['pass@10']}%",
                           f"baseline {rcmp['base']['pass@10']}%",
                           f"menang {rcmp['better']}/{rcmp['n']}"],
                          "lulus" if done else "kalah"))
    else:
        cards.append(card("T5", "Fine-tune foto asli", "Belum ada foto berlabel.",
                          ["tools/label_quads.py"], "belum"))
    cards.append(card("T6", "Export ONNX",
                      "Model siap jalan di browser." if c["onnx"] else
                      "Belum ada .onnx. onnxruntime belum terpasang.",
                      c["onnx"] or ["belum"], "selesai" if c["onnx"] else "belum"))
    cards.append(card("T7", "Gerbang ship",
                      "Bandingkan dengan detect.ts di fixture scanner-app.",
                      ["LULUS" if rcmp and rcmp["gate"] else "belum"],
                      "selesai" if rcmp and rcmp["gate"] else "kalah"))

    return f"""<!doctype html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Papan Status DocFinder</title>
<style>
:root{{--bg:#f3f5f1;--surface:#fff;--ink:#1b2420;--muted:#5d6b63;--line:#dae1d9;
--accent:#0f6b5c;--st-done:#0f6b5c;--danger:#9c2b2b;--font-sans:"IBM Plex Sans",system-ui,sans-serif;
--font-mono:ui-monospace,Consolas,monospace;color-scheme:light}}
@media(prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#111816;--surface:#1a2320;
--ink:#e7ede8;--muted:#9baaa1;--line:#2d3a34;--accent:#5cc7ae;--st-done:#5cc7ae;
--danger:#e58d87;color-scheme:dark}}}}
:root[data-theme="dark"]{{--bg:#111816;--surface:#1a2320;--ink:#e7ede8;--muted:#9baaa1;
--line:#2d3a34;--accent:#5cc7ae;--st-done:#5cc7ae;--danger:#e58d87;color-scheme:dark}}
body{{background:var(--bg);color:var(--ink);font-family:var(--font-sans);line-height:1.5;
padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}}
.wrap{{max-width:1100px;margin-inline:auto;padding-block:28px 44px}}
h1{{font-size:clamp(24px,4vw,34px);letter-spacing:-.02em;margin:8px 0 4px}}
.lede{{color:var(--muted);max-width:60ch;margin:0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:10px;margin-top:22px}}
.card{{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px;
border-left:3px solid var(--muted)}}
.card.selesai{{border-left-color:var(--st-done)}}.card.lulus{{border-left-color:var(--st-done)}}
.card.kalah{{border-left-color:var(--danger)}}
.code{{font-family:var(--font-mono);font-size:10.5px;letter-spacing:.1em;color:var(--muted)}}
h3{{font-size:14.5px;margin:4px 0 6px}}
.card p{{font-size:12.8px;color:var(--muted);margin:0}}
code{{font-family:var(--font-mono);font-size:11.5px}}
.chips{{display:flex;flex-wrap:wrap;gap:5px;margin-top:9px}}
.chip{{font-family:var(--font-mono);font-size:11px;font-variant-numeric:tabular-nums;
background:var(--bg);border:1px solid var(--line);border-radius:5px;padding:1px 6px}}
</style></head><body><div class="wrap">
<h1>Papan Status DocFinder</h1>
<p class="lede">Dibuat {datetime.now():%Y-%m-%d %H:%M} dari file di disk oleh
<code>tools/status.py</code>. Jalankan ulang skripnya untuk memperbarui.</p>
<div class="grid">{''.join(cards)}</div>
</div></body></html>"""


def selftest() -> None:
    """Gerbang: pass@10 model >= baseline. Err None (sudut di luar frame) harus dilewati."""
    def rec(f, err, null=False, inframe=True):
        return {"file": f, "err": err, "null": null, "has_inframe": inframe,
                "cond": {"offframe": False}}

    base = [rec("a", 20), rec("b", 5), rec("c", 30)]
    model = [rec("a", 2), rec("b", 4), rec("c", 40)]
    r = model_vs_base(model, base)
    assert r["better"] == 2, r["better"]          # a dan b menang, c kalah
    assert r["gate"], "pass@10 model harus lulus di data buatan ini"

    # satu sampel tanpa sudut GT di frame tidak boleh ikut dihitung "lebih baik"
    base.append(rec("d", None, inframe=False))
    model.append(rec("d", None, inframe=False))
    r = model_vs_base(model, base)
    assert r["better"] == 2 and r["ranked"] == 3, r
    print("selftest ok")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # label pakai "‰"; cmd cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="cek logika gerbang lalu keluar")
    ap.add_argument("--md", action="store_true", help="keluarkan tabel markdown")
    ap.add_argument("--html", type=Path, help="tulis papan HTML ke path ini")
    ap.add_argument("--serve", action="store_true",
                    help="sajikan papan di http://127.0.0.1:8765/ (segarkan tiap request)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--json", action="store_true", help="keluarkan JSON mentah")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    if args.serve:
        serve(args.port, args.html or ROOT / "runs/status.html")
        return

    c = collect()
    if args.json:
        print(json.dumps({k: v for k, v in c.items() if not isinstance(v, list) or k == "onnx"},
                         indent=2, default=str))
    elif args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_html(c), encoding="utf-8")
        print(f"tulis {args.html}")
    elif args.md:
        print(render_md(c))
    else:
        print(render_text(c))


if __name__ == "__main__":
    main()
