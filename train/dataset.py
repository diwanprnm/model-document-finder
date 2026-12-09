"""Dataset: JPEG + quad GT → gambar 192×256 + mask 192×256.

Kenapa resize seluruh frame, bukan crop: sudah diukur (runs/paper_size.py) — di input
192 px lebar, kertas masih 77 px di persentil 10. Crop tidak membeli detail; yang hilang
justru posisi global kertas, yang dibutuhkan tahap 4 untuk mengembalikan mask ke frame.

Cek mandiri: `python train/dataset.py --check`
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IN_W, IN_H = 192, 256  # rasio 3:4 sama dengan frame 900×1200
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def mask_from_quad(quad, w, h) -> np.ndarray:
    """Quad di koordinat frame asli → mask biner (IN_H, IN_W) float32. Tepi clip otomatis
    oleh fillPoly: kertas yang keluar frame tetap menghasilkan mask setengah, itu memang
    yang terlihat di gambar."""
    q = np.asarray(quad, np.float32).copy()
    q[:, 0] *= IN_W / w
    q[:, 1] *= IN_H / h
    m = np.zeros((IN_H, IN_W), np.uint8)
    cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
    return m.astype(np.float32)


class SynthDocs(Dataset):
    def __init__(self, src: Path, start: int, end: int, train: bool):
        self.src = Path(src)
        rows = [json.loads(l) for l in (self.src / "quads.jsonl").open(encoding="utf-8")
                if l.strip()]
        self.rows = rows[start:end]
        self.train = train
        self.g = np.random.default_rng(0)  # augmentasi deterministik per proses

        # Cek di awal, bukan di tengah epoch. Sudah kejadian: quads.jsonl berisi 63
        # label tapi hanya 45 JPEG yang tersalin, jadi DataLoader baru mati setelah
        # beberapa ratus langkah dan seluruh progres epoch hilang.
        missing = [r["file"] for r in self.rows if not (self.src / r["file"]).is_file()]
        if missing:
            raise SystemExit(
                f"{len(missing)}/{len(self.rows)} file di {self.src / 'quads.jsonl'} "
                f"tidak ada di disk:\n  " + "\n  ".join(missing[:10])
                + (f"\n  ... dan {len(missing) - 10} lainnya" if len(missing) > 10 else ""))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        img = cv2.imread(str(self.src / r["file"]), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"{r['file']} tidak terbaca")
        img = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        mask = mask_from_quad(r["quad"], r["w"], r["h"])

        if self.train:
            img, mask = self._augment(img, mask)

        x = (img[:, :, ::-1].astype(np.float32) / 255.0 - MEAN) / STD  # BGR→RGB
        return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))),
                torch.from_numpy(mask)[None])

    def _augment(self, img, mask):
        """Geometri diterapkan ke gambar DAN mask; fotometri hanya ke gambar.

        DIKEMBALIKAN ke versi asli setelah diukur. Yang dicoba dan hasilnya
        (45 foto asli, checkpoint terbaik tiap varian):
          - baseline, augmentasi asli            -> pass@10 33.3%
          - + highlight jenuh + rotasi 12°       -> 2.3%
          - - highlight, rotasi tetap            -> 9.1%  (val IoU 0.9870 di sintetis!)
        Penyebab kegagalan: augmentasi cahaya mendorong kertas ke putih murni,
        model lalu menolak kertas krem/berwarna (31/45 foto). Rotasi juga merusak
        objek bercitra (notebook bergaris).

        Yang DIPERTAHANKAN dari percobaan itu hanya dua optimasi yang tidak
        mengubah hasil: gamma lewat LUT (28x lebih cepat) dan grid bayangan
        di-cache. Cetak biru asli: flip saja.
        """
        g = self.g
        if g.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if g.random() < 0.5:
            img, mask = img[::-1], mask[::-1]

        img = img.astype(np.float32)
        img = img * g.uniform(0.75, 1.25) + g.uniform(-25, 25)      # kecerahan/kontras
        img += g.normal(0, g.uniform(0, 6), img.shape)             # noise sensor
        if g.random() < 0.2:                                       # blur fokus HP
            k = int(g.integers(3, 7)) | 1
            img = cv2.GaussianBlur(img.astype(np.uint8), (k, k), 0).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8), np.ascontiguousarray(mask)



def check(src: Path) -> None:
    """Bukti bahwa mask benar-benar menutup kertas, bukan offset atau terbalik."""
    ds = SynthDocs(src, 12000, 12100, train=False)
    ious, empty = [], 0
    for i in range(len(ds)):
        _, mask = ds[i]
        m = mask[0].numpy() > 0.5
        if not m.any():
            empty += 1
        # Bandingkan dengan quad yang diraster ulang langsung di resolusi input.
        q = np.asarray(ds.rows[i]["quad"], np.float32).copy()
        q[:, 0] *= IN_W / ds.rows[i]["w"]
        q[:, 1] *= IN_H / ds.rows[i]["h"]
        ref = np.zeros((IN_H, IN_W), np.uint8)
        cv2.fillPoly(ref, [np.round(q).astype(np.int32)], 1)
        inter = (m & (ref > 0)).sum()
        union = (m | (ref > 0)).sum()
        ious.append(inter / max(1, union))

    ious = np.array(ious)
    print(f"mask cek: {len(ds)} sampel, IoU p50={np.median(ious):.3f} "
          f"min={ious.min():.3f}, empty={empty}")
    assert ious.min() > 0.98, "mask tidak cocok dengan quad GT"
    assert empty == 0, "ada mask kosong padahal kertas terlihat"
    x, _ = ds[0]
    assert x.shape == (3, IN_H, IN_W) and x.dtype == torch.float32
    assert torch.isfinite(x).all(), "NaN/Inf di gambar ternormalisasi"
    print("dataset ok: 4/4 cek lolos")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--src", type=Path, default=Path("D:/data/synth10k"))
    args = ap.parse_args()
    if args.check:
        check(args.src)
    else:
        sys.exit("pakai --check")
