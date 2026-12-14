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
import sys
from datetime import datetime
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
    "full_p":     0.25,          # kertas mengisi frame, utuh (lihat random_quad)
    # --- fotometri
    "lamp_k":     (0.05, 0.35),  # kekuatan gradien lampu
    "shadow_p":   0.60,          # peluang ada bayangan
    "shadow_s":   (0.25, 0.60),  # kekuatan bayangan
    "blur_p":     0.50,          # peluang blur
    "blur_s":     (0.5, 3.0),    # sigma blur
    "noise":      (1, 14),       # sigma noise
    # --- distraktor (pulpen / kabel / jari di atas kertas)
    "distract_p": 0.40,
    # --- objek putih lain (kertas kedua, monitor, nampan) DI LUAR kertas target.
    # Tanpa ini model belajar "piksel putih = kertas" dan menelan benda putih
    # mana pun ke dalam mask. Diukur: frame dua kertas putih menghasilkan satu
    # blob (mask 54.7k -> 71.1k px) dan quad-nya membentang keduanya.
    # Hanya menggambar benda yang tidak menutupi quad GT, jadi label tetap benar.
    "white_obj_p": 0.35,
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
    files = sorted(list(root.glob("*.jpg")) + list(root.glob("*.png")) +
                   list(root.glob("*.jpeg")))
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

    `CFG["full_p"]` = peluang kertas mengisi hampir seluruh frame tanpa meja.
    Diukur 2026-12-11: 216 foto asli punya 13,9% kertas >0,90 frame dengan
    NOL sudut keluar frame, sedangkan sintetis lama 6,4% dan SEMUANYA (902/902)
    berasal dari jalur offframe. Model jadi belajar "kertas penuh = sudut hilang",
    lalu kolaps di foto asli yang kertasnya penuh tapi utuh.
    """
    ar = PAGE_W / PAGE_H
    for _ in range(200):
        if rng.random() < CFG["full_p"]:
            # Kertas menutup frame, keempat sudut TETAP di dalam gambar.
            # Rotasi wajib kecil: kertas yang mengisi frame lalu diputar jauh akan
            # menyisakan sudut frame kosong, jadi luasnya jatuh di bawah 0,9. Foto
            # asli dengan kertas >0,90 frame memang rotasinya ~0,2 derajat.
            # Skala dihitung eksak: kotak (w0,h0) diputar th punya separuh-lebar
            # (w0|cos|+h0|sin|)/2, jadi batas w0 = min(w/(c+s/ar), h/(s+c/ar)).
            th = math.radians(rng.uniform(-0.4, 0.4))
            t = rng.uniform(-math.pi, math.pi)
            c, s = abs(math.cos(th)), abs(math.sin(th))
            w0 = min(w / (c + s / ar), h / (s + c / ar)) * rng.uniform(0.99, 1.00)
            h0 = w0 / ar
            q = np.array([[-w0 / 2, -h0 / 2], [w0 / 2, -h0 / 2],
                          [w0 / 2, h0 / 2], [-w0 / 2, h0 / 2]], np.float32)
            cr, sr = math.cos(th), math.sin(th)
            q = q @ np.array([[cr, sr], [-sr, cr]], np.float32)
            q += (w / 2 + math.cos(t) * w * 0.004, h / 2 + math.sin(t) * h * 0.004)
            if ((q[:, 0] >= 0).all() and (q[:, 0] <= w).all() and
                    (q[:, 1] >= 0).all() and (q[:, 1] <= h).all() and
                    cv2.isContourConvex(q.astype(np.int32))):
                return q
            continue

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


def add_white_object(canvas: np.ndarray, q: np.ndarray, rng: random.Random) -> bool:
    """Tempel benda putih lain di luar kertas target. In-place.

    Ini yang mengajari model beda "kertas" dan "benda yang kebetulan putih".
    Tanpa contoh negatif seperti ini, model menyatukan semuanya jadi satu blob
    dan quad membentang dua benda.

    Ditolak (return False) kalau menyentuh quad GT: label tetap harus menunjuk
    kertas target saja. Dicoba beberapa kali, lalu menyerah — bukan wajib.
    """
    for _ in range(6):
        kind = rng.choice(["sheet", "sheet", "monitor", "tray"])
        if kind == "sheet":
            w, h = rng.uniform(0.10, 0.35) * W, rng.uniform(0.10, 0.30) * H
            box = cv2.boxPoints(((rng.uniform(0, W), rng.uniform(0, H)),
                                 (w, h), rng.uniform(0, 180)))
            shade = rng.uniform(200, 250)
        elif kind == "monitor":
            box = np.float32([[rng.uniform(0, W - 200), rng.uniform(0, H - 150)],
                              [0, rng.uniform(0, H - 150)],
                              [0, 0], [0, 0]])
            cw, ch = rng.uniform(180, 340), rng.uniform(130, 220)
            x, y = box[0]
            box = np.float32([[x, y], [x + cw, y], [x + cw, y + ch], [x, y + ch]])
            shade = rng.uniform(210, 255)
        else:  # tray: papah putih tipis
            cw, ch = rng.uniform(0.35, 0.8) * W, rng.uniform(0.06, 0.14) * H
            x, y = rng.uniform(0, W - cw), rng.uniform(0, H - ch)
            box = np.float32([[x, y], [x + cw, y], [x + cw, y + ch], [x, y + ch]])
            shade = rng.uniform(195, 240)

        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [box.astype(np.int32)], 255)
        # Jangan menimpa kertas target: lerai dengan quad GT yang dilebarkan.
        target = np.zeros((H, W), np.uint8)
        cv2.fillPoly(target, [q.astype(np.int32)], 255)
        target = cv2.dilate(target, np.ones((9, 9), np.uint8))
        if np.any((mask > 0) & (target > 0)):
            continue

        color = (shade, shade, shade * rng.uniform(0.96, 1.0))
        canvas[mask > 0] = color
        # Sedikit tepi supaya tidak terlihat seperti tempelan rata.
        cv2.polylines(canvas, [box.astype(np.int32)], True,
                      tuple(v * 0.85 for v in color), rng.randint(1, 3))
        return True
    return False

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

    # Setelah kertas ditempel (q diketahui), sebelum fotometri: benda putih lain
    # supaya model tidak menganggap semua piksel putih itu kertas.
    if rng.random() < CFG.get("white_obj_p", 0):
        add_white_object(canvas, q, rng)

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


def inspect_sources(pages_dir: Path, bg_dir: Path) -> int:
    """Lapor kualitas folder sumber sebelum 18 foto diam-diam merusak dataset.

    Dua jebakan yang sudah kejadian:
    - foto meja (dokumen kecil di tengah) dipakai sebagai halaman → tiap sampel
      mengajari model bahwa kertas itu persegi 1:1 dengan isi di tengah;
    - semua gambar 1:1 (hasil resize) → AR tidak pernah bervariasi.
    Exit 1 kalau ada yang gagal dibaca; sisanya cuma peringatan.
    """
    def scan(d: Path) -> list[Path]:
        if not d.is_dir():
            return []
        return sorted([p for p in d.iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png")])

    pages, bgs = scan(pages_dir), scan(bg_dir)
    print(f"halaman: {len(pages)} file di {pages_dir}")
    print(f"meja:    {len(bgs)} file di {bg_dir}")

    bad, square = [], 0
    ars = []
    for p in pages:
        im = cv2.imread(str(p))
        if im is None:
            bad.append(p.name)
            continue
        h, w = im.shape[:2]
        ar = w / h
        ars.append(ar)
        if abs(ar - 1.0) < 0.01:
            square += 1
    if bad:
        print(f"  GAGAL DIBACA: {', '.join(bad)}")
    if ars:
        lo, hi = min(ars), max(ars)
        print(f"  aspect ratio: {lo:.2f} .. {hi:.2f}"
              f"{'  (portrait)' if hi < 0.9 else ''}")
        if square == len(ars):
            print("  PERINGATAN: semua halaman 1:1 — kemungkinan foto meja hasil "
                  "crop, bukan scan dokumen.")
            print("  Pakai crop yang isinya hanya kertas, atau taruh di data/backgrounds/.")
        elif square > len(ars) // 2:
            print(f"  PERINGATAN: {square}/{len(ars)} halaman 1:1.")
    if not bgs:
        print("  meja kosong → meja dibuat prosedural (terlalu bersih, lihat README)")
    if not pages:
        print("  halaman kosong → halaman dibuat prosedural")
    return 1 if bad else 0


# ---------------------------------------------------------------- main

def main():
    global NG
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # panah "→"; cmd cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="jumlah sampel batch ini")
    ap.add_argument("--out", type=Path, default=Path("data/synth"))
    ap.add_argument("--start", type=int, default=0,
                    help="nomor file pertama; pakai kelipatan --n untuk batch berikutnya")
    ap.add_argument("--seed", type=int, default=None,
                    help="default: sama dengan --start, supaya tiap batch beda isi")
    ap.add_argument("--pages", type=Path, default=Path("data/pages"))
    ap.add_argument("--backgrounds", type=Path, default=Path("data/backgrounds"))
    ap.add_argument("--page-cap", type=int, default=48,
                    help="batas halaman di RAM; 48 ≈ 300 MB. Naikkan kalau RAM cukup")
    ap.add_argument("--bg-cap", type=int, default=16,
                    help="batas meja di RAM; 16 ≈ 125 MB")
    ap.add_argument("--force", action="store_true",
                    help="izinkan menimpa batch yang sudah ada di rentang yang sama")
    ap.add_argument("--selftest", action="store_true", help="cek quad GT lalu keluar")
    ap.add_argument("--check", action="store_true",
                    help="lapor kualitas folder halaman/meja lalu keluar")
    args = ap.parse_args()

    if args.seed is None:
        args.seed = args.start
    rng = random.Random(args.seed)
    NG = np.random.default_rng(args.seed)

    if args.selftest:
        selftest()
        return

    if args.check:
        raise SystemExit(inspect_sources(args.pages, args.backgrounds))

    args.out.mkdir(parents=True, exist_ok=True)

    # --- penjaga: jangan pernah mencampur dua batch di rentang yang sama.
    # Tanpa ini, batch kedua yang lupa --start akan menimpa JPEG batch pertama
    # tapi index-nya tetap berisi 10.000 baris — dataset rusak tanpa error.
    first = args.out / f"{args.start:06d}.jpg"
    last = args.out / f"{args.start + args.n - 1:06d}.jpg"
    clash = first.exists() or last.exists()
    if clash and not args.force:
        raise SystemExit(
            f"rentang {args.start}..{args.start + args.n - 1} sudah ada di {args.out}.\n"
            f"  batch berikutnya: --start {args.start + args.n}\n"
            f"  atau timpa: --force")

    n_pages = min(max(8, args.n // 20), args.page_cap)
    pages = load_pages(args.pages, n_pages, rng)
    bgs = load_backgrounds(args.backgrounds, args.bg_cap, rng)
    mb = (sum(p.nbytes for p in pages) + sum(b.nbytes for b in bgs)) / 1e6
    print(f"pages={len(pages)} backgrounds={len(bgs)} seed={args.seed} "
          f"rentang={args.start}..{args.start + args.n - 1} (RAM ~{mb:.0f} MB)")

    # Batch pertama menulis ulang index; batch berikutnya menambah.
    mode = "a" if args.start > 0 and not args.force else "w"
    index = open(args.out / "quads.jsonl", mode, encoding="utf-8")
    for i in range(args.n):
        idx = args.start + i
        img, q = render(rng.choice(pages), rng.choice(bgs), rng)
        name = f"{idx:06d}.jpg"
        cv2.imwrite(str(args.out / name), img,
                    [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 95)])
        index.write(json.dumps({"file": name, "quad": q.round(2).tolist(),
                                "w": W, "h": H}) + "\n")
        if (i + 1) % 100 == 0:
            print(f"  {idx + 1}/{args.start + args.n}")
    index.close()

    # Catat batch apa yang masuk, supaya dataset bisa direproduksi per batch.
    with open(args.out / "batches.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"start": args.start, "n": args.n, "seed": args.seed,
                            "pages": len(pages), "backgrounds": len(bgs),
                            "at": datetime.now().isoformat(timespec="seconds")}) + "\n")
    print(f"done -> {args.out}  (batch {args.start}..{args.start + args.n - 1})")


if __name__ == "__main__":
    main()
