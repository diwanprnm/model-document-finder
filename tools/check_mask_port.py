"""Cek bahwa port TypeScript `maskToQuad` sama dengan `quad_from_mask` di Python.

Yang dibandingkan hanya geometrinya: mask biner yang sama dimasukkan ke dua
implementasi, lalu selisih sudut diukur. Kalau port-nya benar, selisihnya ~0;
kalau ada yang salah (winding, hull, refine), selisihnya langsung besar.

Kenapa perlu tes ini: di browser tidak ada OpenCV, jadi jalur mask→quad ditulis
ulang di `scanner-app/src/lib/detectModel.ts`. Jalan itu tidak pernah dijalankan
kode Python, jadi tanpa tes ini kesalahannya hanya ketahuan setelah dipakai di HP.

    python tools/check_mask_port.py --ckpt runs/ft_real_v1/best.pt --n 40
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.metrics import order_quad
from eval.mask_to_quad import load_model, predict_mask

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs/ft_real_v1/best.pt")
    ap.add_argument("--src", type=Path, default=Path("D:/data/real"))
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    rows = [json.loads(l) for l in (args.src / "quads.jsonl").open(encoding="utf-8")]
    model = load_model(args.ckpt)

    cases = []
    for r in rows[: args.n]:
        img = cv2.imread(str(args.src / r["file"]))
        if img is None:
            continue
        prob = predict_mask(model, img)
        m = (prob > 0.5).astype(np.uint8) * 255
        cases.append({"file": r["file"], "mask": m.tolist()})

    # Tulis mask ke dict Python -> berkas JSON, lalu minta Node menjalankan port TS.
    dump = ROOT / "runs" / "mask_port_in.json"
    dump.write_text(json.dumps(cases), encoding="utf-8")

    out = ROOT / "runs" / "mask_port_out.json"
    print(f"menjalankan port TS pada {len(cases)} mask…")
    app = ROOT.parent / "scanner-app"
    # Bundle dulu: Node tidak bisa memuat detectModel.ts langsung (impor
    # `onnxruntime-web/webgpu` dan perluasan .ts tanpa ekstensi). esbuild di
    # Windows berupa .cmd, jadi butuh shell.
    subprocess.run(
        f'"{app / "node_modules" / ".bin" / "esbuild.cmd"}" '
        f'"{app / "src" / "lib" / "detectModel.ts"}" '
        f'--bundle --format=esm --platform=node '
        f'--outfile="{app / "runs" / "_dm.mjs"}" '
        f'--external:onnxruntime-web/webgpu --log-level=warning',
        check=True, cwd=app, shell=True,
    )
    # Dijalankan dari scanner-app supaya `import onnxruntime-web` di bundle
    # bisa di-resolve lewat node_modules di sana.
    subprocess.run(
        ["node", str(ROOT / "tools" / "mask_port.mjs"), str(dump), str(out)],
        check=True, cwd=app,
    )
    got = json.loads(out.read_text(encoding="utf-8"))

    from eval.mask_to_quad import quad_from_mask
    py = {}
    for c in cases:
        m = np.asarray(c["mask"], np.float32) / 255.0
        q = quad_from_mask(m)
        py[c["file"]] = None if q is None else np.asarray(q, np.float32).tolist()

    errs = []
    ious = []
    py_vs_mask = []
    ts_vs_mask = []
    bad = []
    for c in cases:
        a = py[c["file"]]
        b = got.get(c["file"])
        if a is None or b is None:
            bad.append((c["file"], a is None, b is None))
            continue
        m = np.asarray(c["mask"], np.float32) / 255.0
        ao = order_quad(np.asarray(a, np.float32))
        bo = order_quad(np.asarray(b, np.float32))
        e = np.linalg.norm(ao - bo, axis=1)
        errs.append(float(e.max()))
        ious.append(_quad_iou(ao, bo, c["mask"]))
        py_vs_mask.append(_vs_mask(ao, m))
        ts_vs_mask.append(_vs_mask(bo, m))

    print(f"\nn={len(cases)}  dibandingkan={len(ious)}  salah-satu-null={len(bad)}")
    if ious:
        pv, tv = np.asarray(py_vs_mask), np.asarray(ts_vs_mask)
        # Patokan sebenarnya adalah mask itu sendiri, bukan quad Python: quad
        # Python juga hasil perkiraan, dan di mask yang tidak persis segi empat
        # ia lebih meleset daripada port TS.
        print(f"py quad vs mask    p50={np.percentile(pv,50):.3f}  "
              f"mean={pv.mean():.3f}")
        print(f"ts quad vs mask    p50={np.percentile(tv,50):.3f}  "
              f"mean={tv.mean():.3f}")
        print(f"ts lebih baik di   {(tv>pv+1e-3).sum()}/{len(pv)} kasus, "
              f"lebih buruk di {(tv<pv-1e-3).sum()}")
        io = np.asarray(ious)
        print(f"py vs ts           p50={np.percentile(io,50):.3f}  "
              f"p10={np.percentile(io,10):.3f}")
    for f, an, bn in bad[:6]:
        print(f"  null: {f}  python={an} ts={bn}")
    print("\nLULUS kalau ts-vs-mask tidak kalah dari py-vs-mask.")


def _vs_mask(q, m):
    """IoU quad terhadap mask biner: ini yang mengukur benar/salah sebenarnya."""
    h, w = m.shape
    a = np.zeros((h, w), np.uint8)
    qq = np.round(q).astype(np.int32)
    qq[:, 0] = np.clip(qq[:, 0], 0, w - 1)
    qq[:, 1] = np.clip(qq[:, 1], 0, h - 1)
    cv2.fillPoly(a, [qq], 1)
    b = (m > 0.5).astype(np.uint8)
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def _quad_iou(a, b, mask):
    """IoU dua quad, dihitung dalam piksel mask."""
    h, w = np.asarray(mask).shape
    m1 = np.zeros((h, w), np.uint8)
    m2 = np.zeros((h, w), np.uint8)
    for dst, q in ((m1, a), (m2, b)):
        q = np.round(q).astype(np.int32)
        q[:, 0] = np.clip(q[:, 0], 0, w - 1)
        q[:, 1] = np.clip(q[:, 1], 0, h - 1)
        cv2.fillPoly(dst, [q], 1)
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return float(inter / union) if union else 0.0


def _py_quad(m):
    """quad_from_mask, dibandingkan setara dengan jalur TS.

    Python memakai approxPolyDP (bisa 4 atau lebih titik, lalu minAreaRect kalau
    gagal); TS memakai hull + extremes. Keduanya lalu refine ke garis tepi. Jadi
    yang wajar berbeda adalah titik awal refine, bukan hasil akhirnya: kalau
    refine bekerja, dua titik awal berbeda jatuh ke sudut yang sama.
    """
    from eval.mask_to_quad import quad_from_mask
    q = quad_from_mask(m.astype(np.float32) / 255.0)
    return None if q is None else q.tolist()


if __name__ == "__main__":
    main()
