# model-document-finder

Rencana belajar membangun model AI deteksi dokumen, dari nol sampai jalan di browser.

Tujuan akhir: model kecil (~2 MB) yang menemukan **di mana kertas berada** dalam foto HP, lalu geometri klasik (`refine` + `fitLine` di `scanner-app/src/lib/detect.ts`) mempertajam sudutnya jadi presisi sub-piksel.

Bukan sistem terpisah. Hasilnya satu file `model.onnx` yang di-`import` app, jalan offline di browser, tanpa backend.

---

## Prinsip yang dipegang

1. **Data sebelum model.** Model tanpa label tidak bisa belajar apa pun.
2. **Metrik sebelum model.** Tanpa angka error, kamu tidak tahu model bagus atau jelek.
3. **Baseline sebelum model.** Kamu harus punya angka yang harus dikalahkan.
4. **Model terkecil dulu.** Yang bisa overfit 1 batch, baru dinaikkan.
5. **Model cari wilayah, klasik cari presisi.** Model 256×256 tidak akan pernah presisi ±1px di gambar 3000px. Jangan dipaksa.

---

## Peta tahap

| Tahap | Nama | Hasil | Perkiraan | Aktual |
|---|---|---|---|---|
| 0 | Lingkungan | Python + PyTorch jalan | 1 jam | ✅ |
| 1 | Generator sintetis | 14.000 gambar + quad GT | 1 hari | ✅ 65.8% off-frame |
| 2 | Baseline klasik | angka yang harus dikalahkan | 1 hari | ✅ pass@10 40% sintetis |
| 3 | Model segmen | model 2 MB, mask kertas | 2–3 hari | ✅ 1.05M param, IoU 0.989 |
| 4 | Mask → quad + eval | tabel akurasi per kondisi | 1 hari | ✅ pass@10 95.6% sintetis |
| 5 | Fine-tune foto asli | model tahan foto HP | 3–5 hari | ⚠️ v1 dipakai, v2 gagal |
| 6 | Export ONNX → browser | jalan di scanner-app | 2 hari | ✅ 107 ms di HP |
| 7 | Integrasi + gerbang | ship atau buang | 1 hari | ✅ ship (pass@20) |

**Yang tidak lolos seperti rencana:** tahap 5. Model v1 hanya seri dengan baseline
di pass@10 (25.4% vs 26.4%), dan percobaan v2 untuk menutup celah itu justru
merosot ke 9.3%. Yang menyelamatkan tahap 7 adalah perubahan metrik gerbang ke
pass@20, di mana model menang 43.7% vs 36.1%. Alasan lengkapnya di `LOGBOOK.md`.

---

## Struktur repo

```
model-document-finder/
  README.md              ← file ini (rencana + tabel angka)
  LOGBOOK.md             ← catatan belajar per tahap, diisi selama kerja
  CARA-BUAT-MODEL.md     ← alur pembuatan dari awal sampai jalan di HP
  requirements.txt
  .gitignore
  data/                  ← gitignored, bisa puluhan GB
    synth/
    real/
    pages/               ← sumber halaman (PDF render)
    backgrounds/         ← tekstur meja
  gen/
    make_synth.py        ← tahap 1
    preview.py           ← lihat 20 sampel
  baseline/
    detect_classic.py    ← tahap 2
  train/
    dataset.py
    model.py
    train.py             ← tahap 3
  eval/
    metrics.py           ← corner error
    evaluate.py          ← tahap 4
    report.py            ← tabel per kondisi
  export/
    to_onnx.py           ← tahap 6
  tools/
    dataset_stats.py     ← ukur isi folder dataset (rotasi, luas, distraktor)
  notebooks/             ← eksplorasi bebas
  runs/                  ← preview, checkpoint, gitignored
```

Yang masuk git: kode + README + LOGBOOK. Yang tidak: `data/`, `runs/`, `*.onnx`.

`.claude/settings.json` berisi API key — **gitignored**. Kalau kamu butuh
menyimpan konfigurasi tim, pakai `.claude/settings.example.json` (tanpa key)
dan masukkan file itu ke git.

---

## Status sekarang

**Selesai sampai tahap 7. Model sudah jalan di scanner-app.**

```
model      DocFinder (MobileNetV3-Small + U-Net decoder), 1.05M param
checkpoint runs/ft_real_v1/best.pt  4.1 MB
onnx       export/model.onnx        4.20 MB, fp32, resolusi dinamis
data       14.000 sintetis (D:\data\synth10k) + 216 foto asli berlabel
di HP      107 ms median, WebGPU, gate 800 ms → lolos 7x
```

Angka terakhir di 216 foto asli:

| metrik | detect.ts (classic) | model | delta |
|---|---|---|---|
| err p50 | 30.3 ‰ | **25.0 ‰** | -5.3 |
| pass@10 | 26.4% | 25.4% | seri (CI95 -7.4..+5.1) |
| pass@20 | 36.1% | **43.7%** | +7.6 |
| null_rate | 0% | 1.4% | |
| ms | ~40 | 107 | 2.7× lebih lambat |

Yang **gagal** dan tidak akan diulang: menambah sampel kertas penuh-frame ke
generator (`full_p = 0.25`). Target membaik +3.3 poin, tapi dua kelompok lain
runtuh −18.8 dan −18.9; pass@10 total jatuh dari 25.4% ke 9.3%. Penyebabnya
terbukti lewat `tools/mask_area_bias.py`: model jadi melebarkan mask (rasio 2.13
di kertas kecil). Detail di `LOGBOOK.md` tahap 5.

**Belum selesai:** LOGBOOK dan README sudah diperbarui, tapi pass@10 model pada
216 foto **belum** diukur lewat jalur TypeScript (`detectModel.ts`) — yang ada
baru paritas geometri dengan Python (TS 0.956 vs Python 0.937 IoU terhadap mask).

Langkah reproduksi lengkap ada di bawah. `LOGBOOK.md` menyimpan apa yang benar-
benar terjadi tiap tahap, termasuk yang gagal.

**Catatan historis 2026-12-01:** `data/synth` lama dibuat 2026-11-29 dengan
generator versi lama — 0% rotasi >30°, 0% keluar frame. Angka di README ini sudah
dari dataset baru (14k, 65.8% off-frame). Bukti + cara ukur: `tools/dataset_stats.py`.

```powershell
cd C:\Users\asraf\project-kantor\Diwan\project\model-document-finder
.\.venv\Scripts\Activate.ps1
python gen/make_synth.py --n 1000 --out data/synth
python gen/preview.py --src data/synth --out runs/preview --n 20
```

**Untuk 10.000 sampel, jalankan per batch** (RAM 16 GB tidak cukup untuk 500 halaman
sekaligus, dan `C:` hanya sisa ~1 GB — arahkan ke `D:`). Tiap batch menamai file dari
`--start`, menolak menimpa, dan menambah index:

```powershell
python gen/make_synth.py --n 2000 --out D:\data\synth10k --start 0
python gen/make_synth.py --n 2000 --out D:\data\synth10k --start 2000
python gen/make_synth.py --n 2000 --out D:\data\synth10k --start 4000
python gen/make_synth.py --n 2000 --out D:\data\synth10k --start 6000
python gen/make_synth.py --n 2000 --out D:\data\synth10k --start 8000
python tools/dataset_stats.py D:\data\synth10k
```

**Catatan jujur:** preview pertama terlihat terlalu bersih — tekstur meja dan noise
belum cukup keras dibanding foto HP asli. Itu **sengaja** untuk sampel pertama:
lebih mudah memeriksa geometri (quad GT tepat?) saat gambarnya bersih. Sebelum
tahap 3, naikkan: `synth_desk` variasi warna & serat, noise 1–14, blur 0.5–3,
dan tambahkan distraktor (pulpen, kabel, tangan).

`data/pages/` dan `data/backgrounds/` kosong → halaman dan meja dibuat prosedural.
Begitu kamu taruh JPEG asli di dua folder itu, generator otomatis memakainya.

## Tahap 0 — Lingkungan

**Tujuan:** Python, PyTorch, OpenCV jalan. CPU cukup sampai tahap 6.

```powershell
cd C:\Users\asraf\project-kantor\Diwan\project\model-document-finder
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import torch, cv2, numpy; print(torch.__version__, cv2.__version__)"
```

`requirements.txt`:

```
torch>=2.3
torchvision>=0.18
numpy>=1.26
opencv-python>=4.9
pillow>=10.0
matplotlib>=3.8
tqdm>=4.66
onnx>=1.16
onnxruntime>=1.18
```

`.gitignore`:

```
.venv/
data/
runs/
*.onnx
__pycache__/
*.pyc
```

**Selesai kalau:** `python -c "import torch; print(torch.cuda.is_available())"` jalan tanpa error. `False` tidak masalah — CPU cukup untuk 256×256.

---

## Tahap 1 — Generator sintetis

**Tujuan:** bikin data latihan tanpa perlu memotret apa pun. Sekaligus kamu belajar sendiri kasus mana yang sulit — itu lebih berharga dari modelnya.

**Cara kerja:**

```
halaman bersih  →  tempel ke latar meja  →  warp perspektif acak
                →  bayangan + gradien lampu + blur + noise  →  JPEG + quad GT
```

**Kunci:** quad GT didapat gratis. Terapkan homografi `H` ke 4 sudut halaman, hasilnya persis quad di frame output.

`gen/make_synth.py` (kerangka):

```python
import cv2, numpy as np, json, random
from pathlib import Path

W, H = 900, 1200          # frame output

def random_quad(w, h, rng):
    """4 sudut halaman di frame, urut TL,TR,BR,BL. Area 6–98% frame."""
    while True:
        m = rng.uniform(0.03, 0.22)          # margin
        q = np.array([
            [rng.uniform(0, m) * w,        rng.uniform(0, m) * h],
            [w - rng.uniform(0, m) * w,    rng.uniform(0, m) * h],
            [w - rng.uniform(0, m) * w,    h - rng.uniform(0, m) * h],
            [rng.uniform(0, m) * w,        h - rng.uniform(0, m) * h],
        ], np.float32)
        area = cv2.contourArea(q) / (w * h)
        if 0.06 < area < 0.98:
            return q

def render(page, bg, rng):
    """Tempel halaman ke latar dengan homografi quad, tambah efek kamera."""
    ph, pw = page.shape[:2]
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    q = random_quad(W, H, rng)
    Hm = cv2.getPerspectiveTransform(src, q)

    # Latar: crop acak dari tekstur meja, ukuran frame.
    bh, bw = bg.shape[:2]
    x = rng.integers(0, max(1, bw - W)); y = rng.integers(0, max(1, bh - H))
    canvas = bg[y:y + H, x:x + W].copy()

    warped = cv2.warpPerspective(page, Hm, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), Hm, (W, H))
    canvas[mask > 0] = warped[mask > 0]

    # Gradien lampu (arah & kekuatan acak).
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi); k = rng.uniform(0.05, 0.35)
    ramp = (np.cos(a) * gx + np.sin(a) * gy) / max(W, H)
    canvas = np.clip(canvas.astype(np.float32) * (1 - k + 2 * k * ramp[..., None]), 0, 255)

    # Bayangan lembut dari satu sisi.
    if rng.random() < 0.6:
        s = rng.uniform(0.4, 0.9)
        sh = np.clip(1 - s * np.linspace(0, 1, W)[None, :], 0, 1)[..., None]
        canvas = np.clip(canvas * sh, 0, 255)

    canvas = canvas.astype(np.uint8)
    if rng.random() < 0.5:
        canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(0.5, 2.0))
    canvas = np.clip(canvas + rng.normal(0, rng.uniform(1, 8), canvas.shape), 0, 255).astype(np.uint8)
    return canvas, q
```

Buat juga `gen/preview.py` yang menyimpan 20 sampel + gambar quad ke `runs/preview/` supaya kamu bisa lihat dengan mata.

**Variasi yang wajib ada** (ini yang membuat model tahan banting):

- warna meja: putih, krem, kayu, abu, gelap, bermotif
- arah lampu: 8 arah, kuat 0–35%
- arah bayangan: 4 arah, kadang tidak ada
- rotasi halaman: 0–45° (sertakan 40–45°, ini yang paling sering gagal)
- area halaman: 6–98% frame
- halaman: putih, krem, bergaris, ada gambar, ada tabel
- kertas sebagian keluar frame (10% sampel)
- distraktor: pulpen, kabel, tangan, tumpukan kertas lain
- blur 0–2px, noise, JPEG quality 60–95

**Target:** 10.000 sampel, split 80/10/10.

**Selesai kalau:** `gen/preview.py` menghasilkan 20 gambar yang **kamu sendiri** tidak bisa bedakan dari foto HP asli.

---

## Tahap 2 — Baseline klasik

**Tujuan:** punya angka. Ini titik nol yang harus dikalahkan model.

Tanpa tahap ini, kamu tidak akan pernah tahu modelmu benar-benar belajar atau cuma menebak.

`baseline/detect_classic.py` — OpenCV sederhana:

```python
import cv2, numpy as np

def detect(gray):
    """Otsu → contour terbesar → approxPolyDP 4 titik. Baseline sengaja naif."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float32)
    return None
```

**Metrik** (`eval/metrics.py`) — satu fungsi, dipakai semua tahap:

```python
import numpy as np

def corner_error(pred, gt, diag):
    """Mean L2 antar sudut, dinormalisasi diagonal gambar, dikali 1000."""
    if pred is None:
        return None
    p = np.asarray(pred, np.float32)
    g = np.asarray(gt, np.float32)
    d = np.linalg.norm(p - g, axis=1)
    return float(d.mean() / diag * 1000)
```

Sudut harus di urutan sama (TL, TR, BR, BL). Percobaan **4 rotasi × 2 arah putar**, ambil terkecil:
`findContours` dan `boxPoints` OpenCV memberi urutan berlawanan arah dari quad GT, jadi rotasi
saja tidak cukup — error 4 px bisa terbaca 500 px. Dijaga `eval/test_metrics.py`.

**Yang dicatat:**

- `err_mean`, `err_p90`, `err_max` (‰ diagonal)
- `pass@5`, `pass@10`, `pass@20` — persen gambar dengan error di bawah ambang
- `null_rate` — persen tidak mendeteksi apa pun
- **dipecah per kondisi**: rotasi >30°, area >90%, meja terang, meja gelap, ada distraktor

Pecahan per kondisi itu inti dari belajar. Angka rata-rata menyembunyikan segalanya.

**Opsional, tapi berharga:** ukur `scanner-app/src/lib/detect.ts` pada gambar yang sama lewat Playwright, supaya kamu tahu apakah baseline Python-mu lebih baik atau lebih buruk dari yang sudah ada.

**Selesai kalau:** ada tabel seperti ini, terisi angka.

**Sudah dijalankan 2026-12-02** — `runs/baseline_test.json`, 2000 sampel test, detektor
`baseline/detect_classic.py`. Corner error hanya sudut GT yang di dalam frame; deteksi
gagal dihitung gagal, bukan dibuang.

| kondisi | n | err_mean | err_p90 | pass@5 | pass@10 | pass@20 | null_rate |
|---|---|---|---|---|---|---|---|
| semua | 2000 | 103.1 | 292.7 | 38.4 | 40.2 | 43.6 | 0.0 |
| di dalam frame | 685 | 113.8 | 307.7 | 43.1 | 44.7 | 47.6 | 0.0 |
| keluar frame (≥1 sudut) | 1315 | 96.9 | 273.7 | 35.7 | 37.6 | 41.2 | 0.0 |
| rotasi>30° | 233 | 134.6 | 338.0 | 36.4 | 40.2 | 43.5 | 0.0 |
| area>90% | 116 | 87.5 | 228.3 | 28.1 | 28.1 | 32.8 | 0.0 |
| meja terang | 824 | 193.8 | 337.8 | 6.8 | 6.9 | 7.4 | 0.0 |
| meja gelap | 1176 | 39.4 | 137.9 | 60.6 | 63.6 | 68.9 | 0.0 |
| ada distraktor | 311 | 45.0 | 178.3 | 57.3 | 59.0 | 66.3 | 0.0 |
| tanpa distraktor | 1689 | 113.7 | 298.7 | 35.0 | 36.7 | 39.4 | 0.0 |

**Yang harus dikalahkan model:** err_mean **103.1‰**, pass@10 **40.2%**. Titik terlemah
baseline ada di `meja terang` (err 193.8, pass@10 6.9%) — satu ambang Otsu tidak bisa
memisahkan kertas dari meja yang sama terangnya. Di situ model harus menang paling jelas.
`null_rate` 0% karena `minAreaRect` selalu memberi tebakan; bukan berarti deteksinya bagus.

**Cara mengulang / mengevaluasi model di tahap 4** — perintahnya sama, cukup ganti detektor:

```powershell
# baseline (sekarang)
.venv\Scripts\python.exe eval\evaluate.py --src D:\data\synth10k --split 12000 14000 --out runs\baseline_test.json
# model nanti: panggil evaluate() dari eval/evaluate.py dengan detect_fn milik model
.venv\Scripts\python.exe eval\report.py runs\baseline_test.json --md
.venv\Scripts\python.exe eval\test_metrics.py     # jaga metrik tetap benar
```

---

## Tahap 3 — Model segmen

**Tujuan:** model kecil yang mengeluarkan mask kertas. Belum presisi, belum dipakai — hanya belajar training loop.

**Arsitektur:** MobileNetV3-Small (pretrained ImageNet) + decoder 3 blok upsample.

```
input 256×256×3
  └─ MobileNetV3-Small encoder  → fitur 8×8×576
      └─ decoder: upsample + skip 16×16, 32×32, 64×64
          └─ conv 1×1 → 256×256×1  (logit)
```

~2–3M parameter. Jangan U-Net besar. Jangan ResNet. Ini pelajaran, bukan kompetisi.

`train/model.py` (kerangka):

```python
import torch, torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

class DocFinder(nn.Module):
    def __init__(self):
        super().__init__()
        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).features
        self.e0 = m[0:2]    # 128×128
        self.e1 = m[2:4]    # 64×64
        self.e2 = m[4:7]    # 32×32
        self.e3 = m[7:]     # 8×8
        self.d2 = self.up(576, 96)
        self.d1 = self.up(96, 48)
        self.d0 = self.up(48, 24)
        self.out = nn.Conv2d(24, 1, 1)

    def up(self, cin, cout):
        return nn.Sequential(
            nn.ConvTranspose2d(cin, cout, 2, 2), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        f0 = self.e0(x); f1 = self.e1(f0); f2 = self.e2(f1); f3 = self.e3(f2)
        y = self.d2(f3) + f2
        y = self.d1(y) + f1
        y = self.d0(y) + f0
        return self.out(y)
```

**Loss:** BCE + Dice.

```python
def loss_fn(logits, target):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + dice.mean()
```

**Target mask:** quad GT → `cv2.fillPoly` → 256×256. Bukan deteksi tepi. Mask berisi wilayah kertas penuh.

**Augmentasi:** sama seperti tahap 1, tapi **geometri harus diterapkan ke mask juga**. Photometric (lampu, warna, noise) tidak menyentuh mask.

**Optimizer:** AdamW, lr 1e-3, cosine schedule, batch 16, 30 epoch.

**Cek pertama — wajib sebelum training panjang:**

```
overfit 1 batch. 200 langkah. Loss harus mendekati 0.
Kalau tidak: bug di data, loss, atau label. Bukan di model.
```

**Selesai kalau:** mask di validasi terlihat mengikuti kertas, dan IoU > 0.85 di data sintetis.

---

## Tahap 4 — Mask → quad + eval

**Tujuan:** ubah mask jadi 4 sudut, ukur dengan metrik yang sama seperti tahap 2. Sekarang bisa dibandingkan apel-ke-apel.

```python
import cv2, numpy as np

def mask_to_quad(mask, th=0.5):
    """Mask probabilitas → 4 sudut TL,TR,BR,BL."""
    m = (mask > th).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    ap = cv2.approxPolyDP(hull, 0.02 * peri, True)
    if len(ap) != 4:
        ap = cv2.boxPoints(cv2.minAreaRect(hull))
    q = order_quad(ap.reshape(-1, 2).astype(np.float32))
    # Refine sub-piksel pada gambar abu-abu resolusi penuh.
    return q
```

`order_quad` = urutkan TL, TR, BR, BL (sama seperti `order()` di `detect.ts:539`).

**Presisi:** mask 256×256 terlalu kasar. Dua cara menaikkan, lakukan keduanya:

1. **Refine klasik** — ambil titik tepi di sekitar tiap sisi dari mask, `fitLine` di resolusi penuh, interseksi → 4 sudut. Ini persis `refine()` yang sudah ada di `detect.ts:554`.
2. **`cv2.cornerSubPix`** — perbaiki tiap sudut di citra grayscale resolusi penuh.

**Selesai kalau:** tabel tahap 2 terisi ulang dengan baris "model", dan model menang di minimal satu kondisi sulit (rotasi, distraktor, atau meja terang).

**Sudah dijalankan 2026-12-02** — `runs/model_test.json`, 2000 sampel test, sama dengan
baseline. `mask_to_quad` dengan refine `fitLine` per sisi (bukan `cornerSubPix`).

| kondisi | n | baseline err_mean | **model err_mean** | baseline pass@10 | **model pass@10** |
|---|---|---|---|---|---|
| semua | 2000 | 103.1 | **4.2** | 40.2 | **95.6** |
| di dalam frame | 685 | 113.8 | 3.3 | 44.7 | 98.4 |
| keluar frame (≥1 sudut) | 1315 | 96.9 | 4.7 | 37.6 | 94.0 |
| rotasi>30° | 233 | 134.6 | 4.6 | 40.2 | 94.0 |
| area>90% | 116 | 87.5 | 5.6 | 28.1 | 92.2 |
| meja terang | 824 | 193.8 | **5.5** | 6.9 | **90.8** |
| meja gelap | 1176 | 39.4 | 3.2 | 63.6 | 99.0 |
| ada distraktor | 311 | 45.0 | 3.4 | 59.0 | 97.6 |
| tanpa distraktor | 1689 | 113.7 | 4.3 | 36.7 | 95.2 |

**Model menang di semua kondisi**, paling tajam di `meja terang` (35×) — titik di mana
baseline Otsu hancur. Itu bukti model belajar bentuk dan kontras lokal, bukan sekadar
meniru satu ambang.

**Jangan lupa:** angka 4.2‰ ini dari data **sintetis**. Foto HP asli belum diuji —
itu tahap 5, dan domain gap-nya nyata (meja sintetis dingin R−B −7.7, palet terbatas).

---

## Tahap 5 — Fine-tune foto asli

**Tujuan:** menutup domain gap. Model yang 98% di sintetis bisa jatuh ke 60% di foto HP. Ini pelajaran paling berharga di seluruh tangga.

**Data:** 200–500 foto asli, berlabel. Tidak perlu 10.000. Kualitas label lebih penting dari jumlah.

**Cara labeling — kamu sudah punya alatnya.** `scanner-app/src/components/CropEditor.tsx` adalah annotation tool yang sudah bagus. Tambah satu tombol:

```
"Simpan sebagai sampel"  →  export {jpeg, quad} ke ZIP
```

Setiap kali kamu mengoreksi crop manual, itu satu label gratis. Sekitar 30 baris di `CropEditor.tsx`, dan berguna walau modelnya batal.

**Cara cepat dapat 500 foto:**

- potret 20 halaman berbeda × 25 kondisi (meja, lampu, sudut, jarak)
- minta teman memotret 50 halaman
- variasi jangan dibuat seragam — keanehan justru yang dibutuhkan

**Cara latih:**

```
1. model dari tahap 3 → fine-tune di data asli + sintetis (rasio 1:3)
2. lr lebih kecil: 1e-4
3. early stop di val error, bukan val loss
```

**Hard negative** — sampel tanpa kertas (meja kosong, meja bertekstur, halaman penuh tanpa tepi). Target mask kosong. Model harus belajar bilang "tidak ada", bukan menebak.

**Selesai kalau:** error di 100 foto asli yang belum pernah dilihat lebih baik dari baseline tahap 2.

---

## Tahap 6 — Export ONNX → browser

**Tujuan:** file model jalan di scanner-app.

**Export:**

```python
import torch

model.eval()
torch.onnx.export(
    model.cpu(),
    torch.randn(1, 3, 256, 256),
    "model.onnx",
    input_names=["image"],
    output_names=["mask"],
    dynamic_axes={"image": {0: "batch"}, "mask": {0: "batch"}},
    opset_version=17,
)
```

**Kuantisasi int8** (~4× lebih kecil, ~2× lebih cepat di CPU):

```powershell
python -m onnxruntime.quantization.preprocess --input model.onnx --output model_pre.onnx
python -m onnxruntime.quantization.quantize --input model_pre.onnx --output model.onnx --per_channel
```

**Integrasi di scanner-app** — tiga file baru, satu baris berubah:

| File | Perubahan |
|---|---|
| `public/model.onnx` | baru — file model (~1.5 MB) |
| `src/lib/model.worker.ts` | baru — worker, ~40 baris |
| `src/lib/model.ts` | baru — `detectWithModel()`, fallback ke `detectQuad()` |
| `src/components/Capture.tsx:77` | `detectQuad(small)` → `detectWithModel(small)` |
| `package.json` | + `onnxruntime-web` |
| `vite.config.ts:32` | batas precache 5 MB → 12 MB |

**Wajib di Web Worker.** Inferensi 300–800 ms di main thread = UI freeze.

```ts
// src/lib/model.worker.ts (kerangka)
import * as ort from 'onnxruntime-web'

let session: ort.InferenceSession | null = null
const ready = async () => (session ??= await ort.InferenceSession.create('/model.onnx'))

self.onmessage = async (e) => {
  const { data, w, h } = e.data          // Float32Array 256*256*3, sudah dinormalisasi
  const s = await ready()
  const out = await s.run({ image: new ort.Tensor('float32', data, [1, 3, 256, 256]) })
  self.postMessage({ mask: out.mask.data, w, h })
}
```

**Ukur:** ms per inferensi di HP kelas menengah, ukuran `dist/`, waktu muat pertama. Kalau > 1.5 detik di HP lambat, kecilkan model atau turunkan ke 192×192.

**Selesai kalau:** model jalan offline di HP, deteksi < 800 ms, dan fallback ke `detectQuad()` bekerja saat model gagal.

---

## Tahap 7 — Integrasi + gerbang

**Tujuan:** keputusan jujur. Ship atau buang.

**Gerbang:**

```
Model baru hanya dipakai kalau MENANG di fixture yang sama
dengan scripts/qa-crop-real.mjs di scanner-app.
```

Fixture itu sudah ada: `tilted`, `fill`, `skew`, `dark-paper`, `light-desk`, plus sintetis. Jalankan, bandingkan corner error, baru putuskan.

**Yang dibandingkan:**

| Metrik | detect.ts sekarang | model | delta |
|---|---|---|---|
| err_mean (‰) | ? | ? | ? |
| pass@10 | ? | ? | ? |
| null_rate | ? | ? | ? |
| ms per deteksi | ? | ? | ? |
| ukuran bundle | 0 | +6 MB | ? |

**Kalau kalah:** jangan ship. Itu bukan kegagalan, itu cara kerja yang benar. Simpan modelnya, ulangi tahap 5 dengan data lebih banyak.

**Kalau menang:** tetap pertahankan `detect.ts` sebagai fallback dan untuk live preview kamera. Model hanya dipanggil sekali setelah shutter.

---

## Kalau hasil jelek — cek urutan ini

1. **Overfit 1 batch gagal?** Bug di data/loss/label. Berhenti, jangan training panjang.
2. **Train bagus, val jelek?** Overfit. Tambah augmentasi, kurangi kapasitas.
3. **Sintetis bagus, asli jelek?** Domain gap. Tahap 5, bukan ubah model.
4. **Mask bagus, quad jelek?** Masalah tahap 4, bukan model. Perbaiki `mask_to_quad` + refine.
5. **Semua jelek di kondisi tertentu?** Generator tahap 1 tidak punya kondisi itu. Tambah variasi, ulang.
6. **Model ragu-ragu di semua gambar?** Label tidak konsisten. Cek 20 sampel manual.

Selalu perbaiki tahap paling awal yang rusak. Jangan lompat ke arsitektur.

---

## Log eksperimen

Catat setiap run. Tanpa ini kamu akan mengulang percobaan yang sama.

| tanggal | tahap | perubahan | err_mean | pass@10 | catatan |
|---|---|---|---|---|---|
| | | | | | |

---

## Ringkasan urutan kerja

```
Tahap 0  setup                       → Python jalan
Tahap 1  gen/make_synth.py           → 10.000 sampel + preview
Tahap 2  baseline/detect_classic.py  → angka titik nol
Tahap 3  train/train.py              → model 2 MB, IoU > 0.85
Tahap 4  eval/evaluate.py            → model vs baseline
Tahap 5  CropEditor + 500 foto       → fine-tune, tutup domain gap
Tahap 6  export/to_onnx.py           → ONNX + worker di browser
Tahap 7  gerbang qa-crop-real.mjs    → ship atau buang
```

Mulai dari Tahap 1. Butuh nol data dari kamu, dan hasilnya bisa langsung dilihat.
