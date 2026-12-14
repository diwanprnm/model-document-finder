"""Label quad manual: klik 4 sudut (TL,TR,BR,BL), simpan ke quads.jsonl.

Urutan = urutan klik, BUKAN sum-min: pada rotasi >30° sum-min bisa memilih sudut salah
(LOGBOOK tahap 1 no. 5). Klik berurutan mengelilingi kertas, hasilnya selalu benar.

    .venv\\Scripts\\python.exe tools\\label_quads.py --src D:\\data\\real

Tombol: kiri = klik sudut (4x) · Enter/s = simpan · u = ulang
        scroll atas = zoom in · scroll bawah = zoom out · +/− = cadangan keyboard
        klik kanan = geser tampilan (sambil zoom) · x = reset zoom · q = keluar
Jendela autosize tidak bisa di-scroll — gambar awal dibuat muat layar, lalu zoom
memperbesar bagian tepi yang perlu diklik presisi.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
WINDOW = "label"
MAX_W = 1100          # batas tampilan awal; koordinat tetap disimpan di skala asli
MAX_H = 720           # penting di laptop 1366×768: tanpa batas tinggi, jendela
                      # 1100×1467 lebih besar dari layar dan bagian bawah tak terjangkau
ZOOM = 1.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("D:/data/real"))
    ap.add_argument("--out", type=Path, default=None, help="default <src>/quads.jsonl")
    args = ap.parse_args()
    out = args.out or args.src / "quads.jsonl"

    files = sorted(p for p in args.src.iterdir() if p.suffix.lower() in EXTS)
    done = set()
    if out.exists():
        done = {json.loads(l)["file"] for l in out.open(encoding="utf-8") if l.strip()}
    todo = [p for p in files if p.name not in done]
    print(f"{len(files)} foto, {len(done)} sudah berlabel, {len(todo)} sisa")
    if not todo:
        return

    state = {"pts": [], "img": None, "scale": 1.0, "zoom": 1.0, "cx": 0.0, "cy": 0.0}
    disp_size = [0, 0]

    def view_rect():
        """(x0, y0, vw, vh) di koordinat asli — apa yang terlihat di jendela."""
        img, z = state["img"], state["zoom"]
        h, w = img.shape[:2]
        vw, vh = w / z, h / z
        x0 = min(max(state["cx"] - vw / 2, 0), w - vw)
        y0 = min(max(state["cy"] - vh / 2, 0), h - vh)
        return x0, y0, vw, vh

    def paint():
        """Susun ulang tampilan: crop sesuai zoom, lalu overlay titik + garis."""
        img = state["img"]
        x0, y0, vw, vh = view_rect()
        crop = img[int(y0):int(y0 + vh) + 1, int(x0):int(x0 + vw) + 1]
        d = cv2.resize(crop, tuple(disp_size))
        fx, fy = disp_size[0] / vw, disp_size[1] / vh
        pts = state["pts"]
        prev = None
        for j, (px, py) in enumerate(pts):
            c = (round((px - x0) * fx), round((py - y0) * fy))
            cv2.circle(d, c, 7, (0, 0, 255), 2)
            if prev is not None:
                cv2.line(d, prev, c, (0, 0, 255), 2)
            prev = c
        if len(pts) == 4:
            cv2.polylines(d, [np.int32([[(px - x0) * fx, (py - y0) * fy] for px, py in pts])],
                          True, (0, 0, 255), 2)
            cv2.putText(d, "Enter/s=simpan  u=ulangi  q=keluar", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(WINDOW, d)

    def on_click(event, x, y, flags, _):
        img = state["img"]
        if img is None:
            return
        x0, y0, vw, vh = view_rect()
        ox = x0 + x * vw / disp_size[0]
        oy = y0 + y * vh / disp_size[1]

        h, w = img.shape[:2]
        if event == cv2.EVENT_MOUSEWHEEL:
            # flags > 0 = scroll ke atas (zoom in), < 0 = ke bawah (zoom out).
            # Zoom out tidak boleh melampaui 1.0 — di bawah itu tidak ada gambar lagi.
            z = state["zoom"] * (ZOOM if flags > 0 else 1 / ZOOM)
            state.update(zoom=min(max(z, 1.0), 8.0), cx=ox, cy=oy)
            paint()
        elif event == cv2.EVENT_RBUTTONDOWN:          # geser tampilan ke titik ini
            state.update(cx=ox, cy=oy)
            paint()
        elif event == cv2.EVENT_LBUTTONDOWN and len(state["pts"]) < 4:
            state["pts"].append([ox, oy])             # simpan di koordinat asli
            paint()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_click)

    with out.open("a", encoding="utf-8") as f:
        for i, p in enumerate(todo):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                print(f"  lewat (tak terbaca): {p.name}")
                continue
            h, w = img.shape[:2]
            s = min(1.0, MAX_W / w, MAX_H / h)   # gambar utuh muat di layar
            disp_size[:] = [round(w * s), round(h * s)]
            state.update(pts=[], img=img, scale=s, zoom=1.0, cx=w / 2, cy=h / 2)
            paint()
            cv2.setWindowTitle(WINDOW, f"[{i + 1}/{len(todo)}] {p.name}")

            action = None
            while action is None:
                k = cv2.waitKey(30) & 0xFF
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    action = "quit"
                elif k in (ord("q"), 27):
                    action = "quit"
                elif k == ord("u"):
                    state["pts"].clear()
                    paint()
                elif k == ord("x"):
                    state.update(zoom=1.0, cx=w / 2, cy=h / 2)
                    paint()
                elif k in (ord("+"), ord("="), ord("-"), ord("_")):
                    # cadangan kalau scroll mouse tidak sampai (beberapa build OpenCV)
                    f = ZOOM if k in (ord("+"), ord("=")) else 1 / ZOOM
                    state["zoom"] = min(max(state["zoom"] * f, 1.0), 8.0)
                    paint()
                elif len(state["pts"]) == 4 and k in (13, 10, ord("s")):
                    action = "save"

            if action == "quit":
                print(f"keluar di foto {i + 1}, yang sudah tersimpan tetap ada")
                break
            f.write(json.dumps({"file": p.name,
                                "quad": [[round(float(x), 1), round(float(y), 1)]
                                         for x, y in state["pts"]],
                                "w": w, "h": h}) + "\n")
            f.flush()

    cv2.destroyAllWindows()
    total = sum(1 for _ in out.open(encoding="utf-8"))
    print(f"quads.jsonl: {total} baris -> {out}")
    print("cek: .venv\\Scripts\\python.exe eval\\evaluate.py --src "
          f"{args.src} --split 0 {total} --ckpt runs\\synth_model\\best.pt "
          "--out runs\\real_gap.json")


if __name__ == "__main__":
    main()
