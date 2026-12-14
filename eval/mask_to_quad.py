"""Model → mask → 4 sudut. Ini jembatan tahap 4.

IoU tinggi tidak otomatis berarti sudut presisi: mask 192×256 kertas selebar 140 px
meleset 3 px di tepi → IoU masih 0.98, tapi sudut di frame asli meleset 14 px.
Karena itu quad diambil dengan cara yang tahan noise tepi:

1. mask di-threshold → naikkan ke resolusi frame (interpolasi bilinear, lebih halus
   dari nearest);
2. contour terbesar → approxPolyDP 4 titik;
3. kalau gagal → minAreaRect;
4. **refine**: tiap sisi dicocokkan garis lurus (fitLine) ke tepi mask, lalu
   irisan 4 garis = sudut. Ini yang mengubah tepi bergerigi jadi sudut presisi,
   sama semangatnya dengan `refine` + `fitLine` di detect.ts.

    python eval/mask_to_quad.py --ckpt runs/synth_model/best.pt --show 3
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train.dataset import IN_H, IN_W, MEAN, STD
from train.model import DocFinder


INFER_W, INFER_H = 384, 512   # 2x ukuran latih: +4.5 poin pass@10 di foto asli


@torch.no_grad()
def predict_mask(model, img_bgr, size: tuple[int, int] | None = None) -> np.ndarray:
    """Mask probabilitas (h, w) skala frame asli.

    Resolusi inference boleh beda dari resolusi latih (256×192): model fully
    convolutional. Sudah diukur di 45 foto asli — 384×512 memberi pass@10 37.8%
    vs 33.3% di 192×256, tanpa retrain. 480×640 tidak lebih baik, hanya 3x lebih lambat.
    """
    w, h = size or (INFER_W, INFER_H)
    x = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)
    x = (x[:, :, ::-1].astype(np.float32) / 255.0 - MEAN) / STD
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
    p = torch.sigmoid(model(t))[0, 0].numpy()
    return cv2.resize(p, (img_bgr.shape[1], img_bgr.shape[0]),
                      interpolation=cv2.INTER_LINEAR)


def quad_from_mask(prob: np.ndarray, thr: float = 0.5) -> np.ndarray | None:
    h, w = prob.shape
    m = (prob > thr).astype(np.uint8) * 255
    if m.sum() == 0:
        return None
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.01 * w * h:
        return None
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.05, 0.08, 0.12):
        ap = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap) == 4:
            return refine_corners(m, ap.reshape(4, 2).astype(np.float32))
    (cx, cy), (bw, bh), ang = cv2.minAreaRect(c)
    return refine_corners(m, cv2.boxPoints(((cx, cy), (bw, bh), ang)).astype(np.float32))


def refine_corners(mask: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Cocokkan tiap sisi ke tepi mask (toleransi ±6 px), lalu potong 4 garis itu.

    approxPolyDP sudah memberi 4 titik, tapi posisinya menempel di piksel tepi yang
    bergerigi. fitLine memakai semua piksel tepi di sepanjang sisi → garis lurus
    yang tidak condong karena satu piksel aneh.
    """
    edges = cv2.Canny(mask, 50, 150)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        # trapezoid sempit di sepanjang sisi (a→b), lebar ±6 px
        d = b - a
        n = np.linalg.norm(d)
        if n < 8:
            return q
        t = d / n
        nrm = np.array([-t[1], t[0]])
        box = np.array([a + nrm * 6, b + nrm * 6, b - nrm * 6, a - nrm * 6], np.int32)
        roi = np.zeros(mask.shape[:2], np.uint8)
        cv2.fillPoly(roi, [box], 255)
        ys, xs = np.nonzero((edges > 0) & (roi > 0))
        if len(xs) < 20:
            return q
        pts = np.stack([xs, ys], 1).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        lines.append((float(vx), float(vy), float(x0), float(y0)))

    out = []
    for i in range(4):
        p = intersect(lines[i - 1], lines[i])
        if p is None:
            return q
        out.append(p)
    q2 = np.array(out, np.float32)
    # Jalankan refine sekali lagi dengan sudut baru (1 iterasi biasanya cukup).
    moved = np.linalg.norm(q2 - q, axis=1).max()
    if not (0.5 < moved < 40):
        return q
    return q2


def intersect(l1, l2):
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    den = vx1 * vy2 - vy1 * vx2
    if abs(den) < 1e-6:
        return None
    t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / den
    return np.array([x1 + t * vx1, y1 + t * vy1], np.float32)


def ordinal(q: np.ndarray) -> np.ndarray:
    """Urutkan TL,TR,BR,BL. Model bisa memberi urutan mana pun."""
    from eval.metrics import order_quad
    return order_quad(q)


def load_model(ckpt: Path) -> DocFinder:
    model = DocFinder(pretrained=False)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def detect_factory(ckpt: Path):
    """Kembalikan fungsi yang cocok untuk eval/evaluate.py (input BGR)."""
    model = load_model(ckpt)

    def detect(img_bgr):
        m = predict_mask(model, img_bgr)
        q = quad_from_mask(m)
        return None if q is None else ordinal(q)

    return detect


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("runs/synth_model/best.pt"))
    ap.add_argument("--src", type=Path, default=Path("D:/data/synth10k"))
    ap.add_argument("--show", type=int, default=0, help="simpan N visual ke runs/mask_preview")
    args = ap.parse_args()

    model = load_model(args.ckpt)
    print(f"model dari {args.ckpt}")

    if args.show:
        import json
        rows = [json.loads(l) for l in (args.src / "quads.jsonl").open(encoding="utf-8")]
        out = Path("runs/mask_preview")
        out.mkdir(parents=True, exist_ok=True)
        for r in rows[12000:12000 + args.show]:
            img = cv2.imread(str(args.src / r["file"]))
            prob = predict_mask(model, img)
            q = quad_from_mask(prob)
            vis = img.copy()
            cv2.polylines(vis, [np.asarray(r["quad"], np.int32)], True, (0, 200, 0), 3)
            if q is not None:
                cv2.polylines(vis, [np.int32(ordinal(q))], True, (0, 0, 255), 3)
            cv2.imwrite(str(out / r["file"]), vis)
        print(f"visual -> {out}")
