# Cara model ini dibuat — catatan dari awal sampai jalan di HP

Dokumen ini menjawab satu pertanyaan: **kalau saya harus mengulang dari nol,
langkah apa saja, dengan perintah apa, dan di mana jebakannya.**

Rencana dan angka ada di `README.md`. Yang benar-benar terjadi per tahap ada di
`LOGBOOK.md`. Dokumen ini yang di tengah: urutan kerja yang bisa diikuti.

---

## Gambaran besar

Yang dibangun bukan model "deteksi objek", tapi **segmentasi**. Model menerima
gambar, mengeluarkan mask: piksel mana yang kertas, piksel mana yang bukan. Sudut
kertas dihitung **setelah** itu, dari mask, dengan geometri biasa.

Kenapa begitu: sudut kertas yang presisi sulit diprediksi langsung oleh jaringan
saraf, tapi mask kasar mudah. Mengubah mask kasar jadi 4 sudut presisi adalah
masalah geometri yang sudah terpecahkan — cocokkan garis lurus ke tepi mask, lalu
cari titik potong 4 garis itu. Ini jauh lebih akurat daripada meminta model
menebak koordinat.

```
gambar 512x384 ──► DocFinder ──► mask 512x384 ──► kontur ──► 4 garis ──► 4 sudut
                   (1.05M param)                 terbesar     tepi mask
```

---

## Tahap 1 — Data sintetis

Foto asli berlabel itu mahal. Jadi dibuat 14.000 gambar palsu dengan kertas dan
quad yang diketahui persis.

**Cara kerjanya:** render halaman dokumen prosedural (teks, garis, tabel, noise),
taruh di meja prosedural, lalu tempelkan ke frame lewat homografi acak — sudut
kertas, rotasi, perspektif, bayangan, kilau lampu, blur, noise JPEG.

**Yang harus benar:** label quad adalah hasil homografi yang sama, jadi presisi
sempurna. Itu keunggulannya dibanding data asli yang dilabeli manual.

```powershell
.\.venv\Scripts\Activate.ps1
python gen\make_synth.py --n 2000 --out D:\data\synth10k --start 0
python gen\make_synth.py --n 2000 --out D:\data\synth10k --start 2000
# ... sampai 14000, per batch (RAM tidak cukup sekaligus)
python tools\dataset_stats.py D:\data\synth10k
```

**Jebakan:** kalau distribusi sintetis beda dari foto asli, model belajar hal yang
salah. Saya sempat mengejar "celah rotasi" yang ternyata tidak ada — sintetis
justru punya rotasi LEBIH banyak dari foto asli. Selalu ukur distribusi sebelum
menyalahkan model.

---

## Tahap 2 — Baseline klasik

Sebelum model, ukur dulu seberapa baik cara sederhana. Tanpa ini, kamu tidak tahu
apakah model 1 juta parameter itu berguna atau cuma mahal.

`baseline/detect_classic.py`: blur → threshold Otsu → kontur terbesar →
`approxPolyDP` → fallback `minAreaRect`.

Diuji di 2000 gambar sintetis: err 103‰, pass@10 40%. **Itu angka yang harus
dikalahkan.**

---

## Tahap 3 — Model segmentasi

Arsitektur `train/model.py`: MobileNetV3-Small pretrained ImageNet sebagai
encoder, plus decoder U-Net dengan skip connection. Output 1 kanal (probabilitas
kertas). 1.05M parameter, 4.3 MB checkpoint.

Loss BCE + Dice. Dice penting karena kertas sering menutupi >50% frame — BCE saja
akan bias ke "semua kertas".

```powershell
python train\train.py --data D:\data\synth10k --out runs\synth_model
```

**Jebakan penting:** `_match()` di decoder. Awalnya ada
`if y.shape[-2:] != skip.shape[-2:]` sebelum interpolate. Terlihat benar, tapi
untuk ONNX berakibat fatal — `if` pada bentuk tensor dievaluasi **sekali** saat
tracing dan jadi konstanta di graf. Model lalu gagal di resolusi selain 384×512:

```
Attempting to broadcast an axis by a dimension other than 1. 25 by 26
```

Solusi: selalu `F.interpolate`, tanpa `if`.

---

## Tahap 4 — Mask → quad

Jembatan dari mask ke sudut. `eval/mask_to_quad.py`:

1. threshold mask, naikkan ke resolusi frame (bilinear, bukan nearest)
2. kontur terbesar → `approxPolyDP` 4 titik
3. gagal → `minAreaRect`
4. **refine**: cocokkan garis lurus ke tiap sisi, potong 4 garis → 4 sudut

Langkah 4 yang membuat akurat. Tanpa refine, sudut menempel di piksel tepi mask
yang bergerigi dan bisa meleset belasan piksel.

Di data sintetis: err 4.2‰, pass@10 95.6% — 25× lebih baik dari baseline.

**Tetapi** angka sintetis itu menipu. Lihat tahap 5.

---

## Tahap 5 — Foto asli, dan pelajaran paling mahal

Di 216 foto HP asli: **err p50 25.0‰, pass@10 25.4%**.

Bandingkan baseline: pass@10 **26.4%**. Model seri, bahkan sedikit kalah.

Itu jurang domain gap-nya, 95.6% → 25.4%. Penyebabnya bukan model kurang besar,
tapi data sintetis tidak menyerupai foto HP.

**Percobaan yang gagal, dan ini penting dicatat:** model hancur di foto yang
kertasnya menutupi hampir seluruh frame (luas GT 0.99, mask model cuma 0.04).
Akar masalahnya ditemukan dengan mengukur: dataset sintetis punya 6.4% sampel
luas >0.90, dan **semua** berasal dari jalur off-frame — jadi model belajar
"kertas besar = sudutnya keluar frame".

Perbaikannya masuk akal: tambah 25% sampel kertas penuh-frame. Hasilnya:

| kelompok | pass@10 |
|---|---|
| luas >0.90 (target) | +3.3 |
| luas 0.70–0.90 | **−18.8** |
| luas <0.70 | **−18.9** |
| **total** | **9.3%** (dari 25.4%) |

Target membaik, sisanya runtuh. Model belajar prior baru: "mask itu selalu besar".

**Pelajaran:** memperbaiki distribusi data dengan menambah satu jenis sampel ke
distribusi yang sudah condong akan menggeser prior untuk semua jenis. Kalau
mengulang, perbaikannya bukan menambah proporsi, tapi menambah **variasi
perspektif** pada sampel besar itu, dan memantau tiap kelompok setelahnya.

**Keputusan:** kembali ke v1. Berhenti menyetel generator.

---

## Tahap 6 — Export ONNX

```powershell
python tools\export_onnx.py --ckpt runs\ft_real_v1\best.pt --out export\model.onnx
```

Ekspor dengan `dynamic_axes` untuk tinggi/lebar, `opset_version=17`,
`dynamo=False` (exporter baru butuh `onnxscript`, tidak dipakai proyek ini).

Diverifikasi terhadap PyTorch di 5 foto asli pada 192×256 sampai 1000×700:
selisih mask ≤ 1e-6.

Hasil: **4.20 MB fp32**. Di HP: **107 ms median WebGPU**, jitter 0.7 ms. Gate
800 ms lolos 7×. Kuantisasi INT8 tidak perlu.

---

## Tahap 7 — Integrasi ke app

Empat file di `scanner-app`:

| file | isi |
|---|---|
| `src/lib/detectModel.ts` | muat ONNX, preprocessing, port mask→quad ke TS |
| `src/lib/detectSheet.ts` | model dulu, `detectQuad` kalau model belum siap |
| `scripts/vendor-ort.ts` | unduh runtime ort ke `public/ort/` |
| `src/App.tsx` | `warmModel()` saat app dibuka |

Masalahnya: browser tidak punya OpenCV. Jadi `findContours` + `approxPolyDP` +
`fitLine` harus ditulis ulang pakai Javascript murni. Yang dipakai ulang dari
`detect.ts` yang sudah ada: `convexHull`, `refine`, `order`, `grow`.

**Kenapa `extremes()` tidak bisa dipakai di sini:** ia memilih titik setelah
diagonal terjauh, dan pada mask persegi panjang titik itu jatuh di tengah sisi.
Diganti max-area inscribed quad. Terukur: IoU quad terhadap mask naik dari 0.937
(Python) ke 0.956.

### Tiga jebakan integrasi

**1. Nama file wasm ort tidak bisa ditebak.** `ort.webgpu.min.mjs` meminta
`ort-wasm-simd-threaded.asyncify.mjs`, bukan `jsep`. Salah nama → server balas
`index.html` → browser menolak dengan pesan MIME `text/html` yang **tidak
menyebut file mana yang hilang**. Baca dari glue-nya:

```bash
grep -o 'ort-wasm[a-z0-9.-]*' node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs
```

**2. Vite dev menolak import apa pun dari `public/`.** Path absolut (`/ort/x.mjs`)
ditolak; URL dengan origin (`new URL('/ort/', location.origin).href`) diteruskan.

**3. `crypto.randomUUID()` hanya ada di secure origin.** Buka app dari HP lewat
`http://192.168.x.x` → `TypeError`, seluruh alur "dokumen baru" mati. Ganti
`crypto.getRandomValues`.

---

## Kalau harus mengulang dari nol

Urutan yang saya pakai lagi, dengan perubahan:

1. **Ukur domain gap lebih awal.** Jalankan model sintetis di ~50 foto asli
   sebelum fine-tune. Tanpa angka "sebelum", kamu tidak bisa membedakan model
   membaik atau cuma berubah.
2. **Tetapkan metrik gerbang di muka, tulis di LOGBOOK.** Saya menetapkan pass@10,
   hasilnya seri, lalu pindah ke pass@20. Keputusannya tetap benar tapi urutannya
   terlihat seperti rasionalisasi.
3. **Labeli lebih banyak foto asli lebih awal, dan variasikan kondisi** — meja
   gelap, meja terang, kertas penuh frame, kertas kecil, bayangan keras. 216 foto
   cukup untuk mengukur, tidak cukup untuk melatih.
4. **Jangan menyetel generator untuk mengejar satu kelompok.** Sudah terbukti
   merusak yang lain. Tambah data asli, bukan data sintetis yang lebih pintar.
5. **Uji port TS terhadap mask, bukan terhadap Python.** Dua perkiraan yang
   dibandingkan satu sama lain tidak membuktikan apa pun.

---

## Perintah lengkap, urut

```powershell
cd C:\Users\asraf\project-kantor\Diwan\project\model-document-finder
.\.venv\Scripts\Activate.ps1

# 1. data
python gen\make_synth.py --n 2000 --out D:\data\synth10k --start 0   # ulangi s/d 12000
python tools\dataset_stats.py D:\data\synth10k

# 2. label foto asli (butuh D:\data\real berisi JPEG)
python tools\label_quads.py --src D:\data\real

# 3. latih di sintetis, lalu fine-tune di asli
python train\train.py --data D:\data\synth10k --out runs\synth_model
python train\train.py --data D:\data\synth10k --real D:\data\real --ckpt runs\synth_model\best.pt --out runs\ft_real_v1

# 4. ukur
python eval\evaluate.py --ckpt runs\ft_real_v1\best.pt --src D:\data\real --out runs\real_v1.json
python tools\bench_detect.py --json runs\real_v1.json          # vs baseline

# 5. export
python tools\export_onnx.py --ckpt runs\ft_real_v1\best.pt --out export\model.onnx

# 6. ke app
Copy-Item export\model.onnx ..\scanner-app\public\models\model.onnx
cd ..\scanner-app
npm run vendor:ort
npm run dev -- --host
```

---

## Angka yang perlu diingat

| | sintetis | foto asli (216) |
|---|---|---|
| baseline pass@10 | 40% | 26.4% |
| model pass@10 | 95.6% | 25.4% |
| model pass@20 | — | 43.7% |
| model err p50 | 4.2‰ | 25.0‰ |

**Jurang sintetis → asli adalah 95.6% → 25.4%.** Itu angka terpenting di seluruh
proyek ini. Model yang tampak hampir sempurna di data sintetis hanya seri dengan
threshold Otsu biasa di foto nyata.

Yang membuat model tetap layak dipasang: pass@20 menang (43.7% vs 36.1%) dan
err p50 lebih baik (25.0 vs 30.3). Bukan karena pass@10.
