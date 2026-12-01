"""
Tahap 1 — generator data sintetis.

Halaman bersih ditempel ke latar meja dengan homografi acak, lalu diberi efek
kamera (lampu, bayangan, blur, noise, JPEG). Quad GT didapat gratis: 4 sudut
halaman di frame output adalah hasil H itu sendiri.

Tanpa data apa pun, halaman & meja dibuat prosedural, jadi skrip langsung jalan.
Kalau ada data/pages/*.jpg|png dan data/backgrounds/*.jpg|png, keduanya dipakai.

    python gen/make_synth.py --n 1000 --out data/synth
    python gen/make_synth.py --selftest
"""

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

W, H = 900, 1200       # frame output
PAGE_W, PAGE_H = 1275, 1650  # ukuran halaman prosedural

# ---------------------------------------------------------------- knob variasi
# Semua variasi diatur di sini. Ubah angka, generate ulang. Tidak perlu sentuh kode lain.
#   (a, b) = ambil acak antara a dan b
#   angka  = peluang (0..1) atau nilai tetap

CFG = {
    # --- geometri
    "area":       (0.06, 0.98),  # luas kertas sebagai fraksi frame
    "rot_p":      0.35,          # 35% sampel rotasi besar, sisanya kecil
    "rot_max":    45,            # derajat, untuk sampel rotasi besar
    "rot_max_sm": 15,            # derajat, untuk sampel rotasi kecil
    "persp":      0.10,          # jitter sudut (perspektif), fraksi sisi pendek
    "offframe_p": 0.10,          # 10% sampel kertas keluar tepi frame
    # --- fotometri
    "lamp_k":     (0.05, 0.35),  # kekuatan gradien lampu
    "shadow_p":   0.60,          # peluang ada bayangan
    "shadow_s":   (0.25, 0.60),  # kekuatan bayangan
    "blur_p":     0.50,          # peluang blur
    "blur_s":     (0.5, 3.0),    # sigma blur
    "noise":      (1, 14),       # sigma noise
    # --- distraktor (pulpen / kabel / jari di atas kertas)
    "distract_p": 0.40,
}

NG = np.random.default_rng(0)  # generator numpy; di-seed ulang di main()


# ---------------------------------------------------------------- sumber data

def load_pages(root: Path, n: int, rng: random.Random) -> list[np.ndarray]:
    files = sorted(list(root.glob("*.jpg")) + list(root.glob("*.png")) +
                   list(root.glob("*.jpeg")))
    if files:
        rng.shuffle(files)
        out = []
        for f in files[:n]:
            im = cv2.imread(str(f))
            if im is not None:
                out.append(im)
        return out
    return [synth_page(rng) for _ in range(n)]


def load_backgrounds(root: Path, n: int, rng: random.Random) -> list[np.ndarray]:
    files = sorted(list(root.glob("*.jpg")) + list(root.glob("*.png")))
    if files:
        out = []
        for f in files[:n]:
            im = cv2.imread(str(f))
            if im is not None:
                out.append(im)
        return out
    return [synth_desk(rng) for _ in range(max(8, n // 4))]


def synth_page(rng: random.Random) -> np.ndarray:
    """Halaman prosedural: kertas + baris teks + kadang tabel/gambar."""
    tone = rng.choice([238, 242, 246, 250, 252, 232, 228])
    page = np.full((PAGE_H, PAGE_W, 3), tone, np.uint8)
    page = np.clip(page + NG.normal(0, 2.5, page.shape), 0, 255).astype(np.uint8)
    y = 120
    ink = (rng.randint(10, 70),) * 3
    while y < 1520:
        if rng.random() < 0.06 and y < 1400:  # gambar/tabel
            h = rng.randint(120, 260)
            cv2.rectangle(page, (110, y), (1165, y + h), ink, rng.randint(1, 3))
            for k in range(3):
                yy = y + (k + 1) * h // 4
                cv2.line(page, (110, yy), (1165, yy), ink, 1)
            y += h + 50
        else:
            for _ in range(rng.randint(1, 4)):
                x1 = 110 + rng.randint(0, 60)
                x2 = 1165 - rng.randint(0, 400 if rng.random() < 0.2 else 0)
                cv2.line(page, (x1, y), (x2, y), ink, rng.randint(2, 4))
                y += rng.randint(34, 46)
            y += rng.randint(30, 70)
    return page


def synth_desk(rng: random.Random) -> np.ndarray:
    """Meja prosedural: warna dasar + tekstur kayu/abu + bintik."""
    base = np.array(rng.choice([
        (200, 195, 185), (120, 100, 80), (95, 75, 55), (60, 60, 62),
        (175, 165, 150), (230, 228, 222), (140, 120, 95), (85, 95, 100),
    ]), np.float32)
    bg = np.full((1600, 1600, 3), base, np.float32)
    yy, xx = np.mgrid[0:1600, 0:1600].astype(np.float32)
    freq = rng.uniform(0.004, 0.02)
    phase = rng.uniform(0, 6.28)
    bg += (np.sin(xx * freq + np.sin(yy * freq * 0.3 + phase) * 3.0)
           * rng.uniform(2, 9))[..., None]
    bg += NG.normal(0, rng.uniform(1.5, 6), bg.shape)
    return np.clip(bg, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- geometri

def random_quad(w: int, h: int, rng: random.Random) -> np.ndarray:
    """4 sudut halaman di frame, urut TL,TR,BR,BL.

    Sudut dihasilkan langsung, bukan dicari: persegi rasio halaman, diberi
    jitter perspektif, diputar, lalu digeser. Label = nilai kembalian ini.
    """
    ar = PAGE_W / PAGE_H
    for _ in range(200):
        area = rng.uniform(*CFG["area"])
        big = rng.random() < CFG["rot_p"]
        theta = math.radians(rng.uniform(0, CFG["rot_max"] if big else CFG["rot_max_sm"]))
        theta *= rng.choice([-1, 1])

        w0 = math.sqrt(area * w * h * ar)
        h0 = w0 / ar
        j = CFG["persp"] * min(w0, h0)
        q = np.array([[-w0 / 2, -h0 / 2], [w0 / 2, -h0 / 2],
                      [w0 / 2, h0 / 2], [-w0 / 2, h0 / 2]], np.float32)
        q += np.array([[rng.uniform(-j, j), rng.uniform(-j, j)] for _ in range(4)], np.float32)

        c, s = math.cos(theta), math.sin(theta)
        q = q @ np.array([[c, s], [-s, c]], np.float32)

        cx = rng.uniform(w0 / 2, w - w0 / 2) if w0 < w else w / 2
        cy = rng.uniform(h0 / 2, h - h0 / 2) if h0 < h else h / 2
        if rng.random() < CFG["offframe_p"]:
            d = rng.uniform(0.25, 0.55) * (w0 if rng.random() < 0.5 else h0)
            a = rng.uniform(0, 2 * math.pi)
            cx += d * math.cos(a)
            cy += d * math.sin(a)
        q += (cx, cy)

        qi = q.astype(np.int32)
        if not cv2.isContourConvex(qi):
            continue
        if not (0.05 < cv2.contourArea(q) / (w * h) < 0.99):
            continue
        if cv2.arcLength(q, True) < 0.3 * (w + h):  # terlalu kecil/gepeng
            continue
        return q
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]])


# ---------------------------------------------------------------- distraktor

def add_distractor(canvas: np.ndarray, rng: random.Random) -> None:
    """Gambar benda di atas kertas: pulpen, kabel, atau jari. In-place."""
    kind = rng.choice(["pen", "cable", "finger"])
    if kind == "pen":
        c = (rng.uniform(0, W), rng.uniform(0, H))
        ang = rng.uniform(0, 180)
        size = (rng.uniform(180, 340), rng.uniform(10, 20))
        box = cv2.boxPoints((c, size, ang)).astype(np.int32)
        cv2.fillPoly(canvas, [box], tuple(float(v) for v in rng.choice(
            [(30, 30, 200), (40, 40, 40), (180, 90, 20), (20, 150, 60)])))
        cv2.polylines(canvas, [box], True, (15, 15, 15), 2)
    elif kind == "cable":
        pts = np.array([[rng.uniform(0, W), rng.uniform(0, H)] for _ in range(rng.randint(3, 6))],
                       np.int32)
        cv2.polylines(canvas, [pts], False, tuple(float(v) for v in rng.choice(
            [(20, 20, 20), (210, 210, 210), (60, 60, 120)])), rng.randint(6, 14))
    else:  # finger
        c = (rng.uniform(0, W), rng.uniform(H * 0.6, H * 1.05))
        ax = (rng.uniform(60, 140), rng.uniform(25, 45))
        cv2.ellipse(canvas, (int(c[0]), int(c[1])), (int(ax[0]), int(ax[1])),
                    rng.uniform(0, 180), 0, 360, (150, 175, 205), -1)
        cv2.ellipse(canvas, (int(c[0]), int(c[1])), (int(ax[0]), int(ax[1])),
                    rng.uniform(0, 180), 0, 360, (120, 145, 175), 3)


# ---------------------------------------------------------------- render

def render(page: np.ndarray, bg: np.ndarray, rng: random.Random):
    """Tempel halaman ke latar dengan homografi, lalu beri efek kamera."""
    ph, pw = page.shape[:2]
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    q = random_quad(W, H, rng)
    M = cv2.getPerspectiveTransform(src, q)

    bh, bw = bg.shape[:2]
    if bh < H or bw < W:
        bg = cv2.resize(bg, (max(bw, W), max(bh, H)))
        bh, bw = bg.shape[:2]
    x = rng.randint(0, bw - W)
    y = rng.randint(0, bh - H)
    canvas = bg[y:y + H, x:x + W].astype(np.float32)

    warped = cv2.warpPerspective(page, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H))
    # >127: buang piksel tepi hasil antialias yang tercampur hitam
    canvas[mask > 127] = warped[mask > 127].astype(np.float32)

    if rng.random() < CFG["distract_p"]:
        add_distractor(canvas, rng)

    # Gradien lampu.
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    k = rng.uniform(*CFG["lamp_k"])
    ramp = (np.cos(a) * gx + np.sin(a) * gy) / max(W, H)
    ramp = (ramp - ramp.min()) / (ramp.max() - ramp.min() + 1e-6)
    canvas *= (1 - k + 2 * k * ramp)[..., None]

    # Bayangan lembut dari satu sisi.
    if rng.random() < CFG["shadow_p"]:
        s = rng.uniform(*CFG["shadow_s"])
        axis = rng.randint(0, 3)  # 0 kiri, 1 kanan, 2 atas, 3 bawah
        t = np.linspace(0, 1, W if axis < 2 else H, dtype=np.float32)
        if axis % 2:
            t = t[::-1]
        canvas *= np.clip(1 - s * (t[None, :] if axis < 2 else t[:, None]), 0, 1)[..., None]

    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    if rng.random() < CFG["blur_p"]:
        canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(*CFG["blur_s"]))
    canvas = np.clip(canvas + NG.normal(0, rng.uniform(*CFG["noise"]), canvas.shape),
                     0, 255).astype(np.uint8)
    return canvas, q


# ---------------------------------------------------------------- cek label

def selftest() -> None:
    """Pastikan quad GT benar-benar menunjuk piksel kertas."""
    rng = random.Random(3)
    page = synth_page(rng)
    bg = synth_desk(rng)
    ph, pw = page.shape[:2]
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    for _ in range(20):
        _, q = render(page, bg, rng)
        M = cv2.getPerspectiveTransform(src, q)
        paper = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H)) > 127
        label = np.zeros((H, W), np.uint8)
        cv2.fillPoly(label, [q.astype(np.int32)], 255)
        label = label > 0
        iou = (paper & label).sum() / (paper | label).sum()
        assert iou > 0.98, f"quad GT meleset dari piksel kertas: IoU={iou:.3f}"
    print("selftest ok — quad GT cocok dengan piksel kertas (IoU > 0.98)")


# ---------------------------------------------------------------- main

def main():
    global NG
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("data/synth"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pages", type=Path, default=Path("data/pages"))
    ap.add_argument("--backgrounds", type=Path, default=Path("data/backgrounds"))
    ap.add_argument("--selftest", action="store_true", help="cek quad GT lalu keluar")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    NG = np.random.default_rng(args.seed)

    if args.selftest:
        selftest()
        return

    args.out.mkdir(parents=True, exist_ok=True)
    pages = load_pages(args.pages, max(8, args.n // 20), rng)
    bgs = load_backgrounds(args.backgrounds, 64, rng)
    print(f"pages={len(pages)} backgrounds={len(bgs)}")

    index = open(args.out / "quads.jsonl", "w", encoding="utf-8")
    for i in range(args.n):
        img, q = render(rng.choice(pages), rng.choice(bgs), rng)
        name = f"{i:06d}.jpg"
        cv2.imwrite(str(args.out / name), img,
                    [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 95)])
        index.write(json.dumps({"file": name, "quad": q.round(2).tolist(),
                                "w": W, "h": H}) + "\n")
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{args.n}")
    index.close()
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
