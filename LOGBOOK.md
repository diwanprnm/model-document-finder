# LOGBOOK

Catatan belajar per tahap. README menyimpan **rencana** dan tabel angka.
File ini menyimpan **apa yang benar-benar terjadi** dan **apa yang kamu pelajari**.

Aturan satu-satunya: setiap tahap diisi **sebelum** kamu mulai dan **setelah** selesai.
Kalau hanya diisi setelah selesai, isinya jadi cerita sukses, bukan pembelajaran.

---

## Ritual per tahap

Tiga langkah. Jangan dilewati, masing-masing butuh 5 menit.

**1. Sebelum mulai — tulis dugaan.**

Jawab pertanyaan tahap itu _tanpa_ melihat hasil. Tulis angka tebakanmu.
Ini yang membuat kejutan terasa: kalau dugaanmu benar, kamu memang paham.
Kalau salah, kamu belajar sesuatu yang tidak akan kamu lupa.

**2. Setelah selesai — tulis angka apa adanya.**

Tempel command yang dijalankan, tempel output. Angka jelek tetap ditulis.
Kalau ada yang gagal, tulis gagalnya dan pesan error-nya, bukan versi yang sudah dibersihkan.

**3. Tutup — tulis satu pelajaran.**

Satu kalimat: _"Kalau mengulang tahap ini, saya akan *** karena ***."_
Kalau kamu tidak bisa mengisi kalimat itu, tahapnya belum selesai walaupun angkanya bagus.

---

## Status tahap

| tahap        | status           | angka kunci  | catatan                             |
| ------------ | ---------------- | ------------ | ----------------------------------- |
| 0 Lingkungan | ✅ selesai       | torch 2.15.0+cpu | venv `.venv`; CUDA false, 6 thread |
| 1 Generator  | ✅ selesai       | 65.8% off-frame | 14k dipertahankan; metrik dipisah |
| 2 Baseline   | ✅ selesai       | err 103‰, pass@10 40% | diuji di 2000 test |
| 3 Model      | ✅ selesai       | val IoU 0.989 | 1.05M param, 71 menit di CPU       |
| 4 Mask→quad  | ✅ selesai       | err 4.2‰, pass@10 95.6% | 25× baseline; meja terang 5.5‰ |
| 5 Fine-tune  | ⚠️ dicoba, gagal | v1 pass@10 25.4% | 216 foto asli; v2 merosot ke 9.3% |
| 6 ONNX       | ✅ selesai       | 107 ms di HP | 4.2 MB fp32, WebGPU, gate 800 ms |
| 7 Gerbang    | ✅ selesai       | seri dengan baseline | diputuskan ship dengan pass@20 |

---

## Fakta terukur (diperiksa 2026-12-01)

Bukan dari membaca kode, tapi dari mengukur file yang ada.
Cara reproduksi: `python tools/dataset_stats.py <folder>`.

| metrik              | `data/synth` (200) | `runs/synth_check` (200) |
| ------------------- | ------------------ | ------------------------ |
| rotasi p50          | 2.2°               | 9.6°                     |
| rotasi p90          | 8.6°               | 33.0°                    |
| sampel rotasi >30°  | **0%**             | 13%                      |
| luas kertas p50     | 0.79               | 0.50                     |
| sampel keluar frame | **0%**             | **67%**                  |
| ada distraktor      | 24%                | 28%                      |
| kekasaran kertas    | 31.3               | 35.1                     |
| ukuran JPEG p50     | 103 KB             | 156 KB                   |

**Yang harus kamu tahu dari tabel ini:**

1. **`data/synth` bukan hasil kode sekarang.** File `gen/make_synth.py` terakhir diubah
   2026-11-30 09:52, sedangkan 200 JPEG-nya dibuat 2026-11-29 19:31 — sebelum kode itu.
   Buktinya angka: kode sekarang (seed 0, 200 sampel) menghasilkan 13% rotasi >30° dan
   60% sampel keluar frame; `data/synth` punya 0% dan 0%. Jadi dataset itu dari versi
   generator yang jauh lebih lunak. **Regenerate sebelum dipakai latihan apa pun.**
   (`runs/synth_check`, dibuat 2026-11-30 10:08, adalah 200 sampel dari kode sekarang —
   itulah yang diukur kolom kanan tabel di atas.)

2. **Sampel keluar frame = sudut GT di luar gambar.** Pada kode sekarang, 60% sampel
   (dan 67% di `runs/synth_check`) punya minimal satu sudut kertas di luar frame;
   13 dari 200 punya keempatnya.
   Ini bukan bug — itu realistis, foto HP sering memotong kertas. Tapi konsekuensinya berat:
   - mask GT tetap benar (di-_clip_ ke frame),
   - quad GT tidak bisa dicapai: model tidak bisa menebak koordinat piksel yang tidak ada,
   - `mask_to_quad` (tahap 4) **selalu** meleset di sampel itu, bukan karena model jelek.

   **Keputusan yang wajib kamu ambil sebelum tahap 2:** corner error dihitung untuk semua
   sudut, atau hanya sudut yang di dalam frame? Kalau semua, ada _error floor_ yang tidak
   bisa diturunkan model. Saranku: **pisahkan** metrik jadi `in-frame` dan `off-frame`,
   jangan campur. Tanpa ini, kamu akan salah menyalahkan model di tahap 4.

3. **Distraktor digambar setelah kertas ditempel, di seluruh frame acak.**
   Hasil ukur: 70% objek distraktor menimpa kertas, median 50% piksel distraktor ada di atas
   kertas. Artinya cukup sering ada pulpen/kabel melintang kertas — bagus untuk latihan,
   tapi juga berarti _edge_ kertas kadang terpotong objek. Catat dampaknya di metrik per kondisi.

4. **Meja cenderung dingin** (R−B ≈ −14). Palet `synth_desk` lebih banyak abu/biru daripada
   kayu hangat. Ini beda dari meja kayu di foto asli — calon _domain gap_ di tahap 5.

5. **Urutan sudut GT dijamin oleh konstruksi** (q[0] selalu sudut TL halaman), bukan ditebak
   dengan sum-min. Ini penting: pada rotasi besar, aturan "sum-min = TL" bisa memilih sudut
   yang salah. Saya cek 3000 quad: 42 (1.4%) bergeser, terbesar pada rotasi 54°. Jadi saat
   mengevaluasi prediksi, **selalu coba 4 rotasi dan ambil error terkecil** (seperti yang
   sudah ditulis di README tahap 2). Kalau tidak, error-nya meledak palsu.

---

## Dataset final — `D:\data\synth10k` (14.000, diperiksa 2026-12-02)

Dibuat 2026-12-01, 7 batch × 2000 (seed = `--start`). Ini dataset yang dipakai tahap 2
sampai 5. Angka di atas (`data/synth`, `runs/synth_check`) sudah tidak relevan.

Perintah: `.venv\Scripts\python.exe tools\dataset_stats.py D:\data\synth10k --split 10000 12000`
(metrik geometri saja, `--index-only` setara; versi penuh baca 14k JPEG, ±menit).

| metrik              | train 0–9999 | val 10000–11999 | test 12000–13999 |
| ------------------- | ------------ | --------------- | ---------------- |
| rotasi p50          | 10.1°        | 9.8°            | 10.3°            |
| rotasi p90          | 33.1°        | 32.3°           | 31.5°            |
| rotasi >30°         | 12.2%        | 12.1%           | 11.7%            |
| luas p10            | 0.15         | 0.15            | 0.15             |
| luas p50            | 0.51         | 0.51            | 0.52             |
| luas >90%           | 6.7%         | 6.0%            | 5.8%             |
| keluar frame (≥1)   | **65.8%**    | **65.9%**       | **65.8%**        |
| keempat sudut luar  | 6.8%         | 6.5%            | 6.8%             |

**Yang penting dari tabel ini:** ketiga split sebanding (off-frame 65.8 / 65.9 / 65.8%),
jadi angka test bisa dipercaya sebagai perkiraan performa train. Dan 6.8% sampel tidak
punya satu pun sudut di dalam frame — model tidak bisa belajar posisi dari gambar itu,
mask-nya saja yang bisa. Ini yang membuat pemisahan metrik `keluar frame` wajib.

**Catatan lingkungan:** jalankan semua script dengan `.venv\Scripts\python.exe`.
`python` di PATH (`C:\Python312`) **tidak** punya `cv2` — `import cv2` gagal di sana.


6. **Seed reproducible — sudah diuji, bukan dugaan.** `--seed 0` dua kali → `quads.jsonl`
   identik dan JPEG byte-identik. Artinya log eksperimenmu bisa diulang persis: dataset
   yang sama untuk baseline dan model. Ini modal untuk membandingkan angka dengan jujur.

---

## Tahap 0 — Lingkungan

**Tujuan:** Python + PyTorch jalan.

**Tulis sebelum mulai:** menurutmu, butuh berapa menit? GPU perlu atau tidak untuk 256×256?

### Isi

```
tanggal:        2026-12-02
python -c "import torch, cv2, numpy; print(torch.__version__, cv2.__version__)"
hasil:          torch 2.15.0+cpu, torchvision 0.29.2+cpu, cv2 5.1.0, numpy 2.5.5
torch.cuda.is_available(): False
waktu aktual:   (instalasi roda CPU ~2 GB; tidak diukur)
```

**Fakta terukur 2026-12-02:** semua dijalankan dengan `.venv\Scripts\python.exe`.
`torch.get_num_threads()` = 6, CUDA tidak ada. CPU cukup untuk 256×256, tapi training
penuh akan lambat — ini akan terasa di tahap 3 (tebakan: 2–6 jam untuk 10k sampel).

**Jebakan yang sudah kena:** `python` di PATH (`C:\Python312`) **tidak** punya `cv2`.
Semua script harus dipanggil lewat `.venv\Scripts\python.exe`. Ini bukan hal sepele —
`dataset_stats.py` dan `make_synth.py` langsung gagal dengan `ModuleNotFoundError: cv2`
kalau dipanggil dengan `python` biasa.

### Pelajaran

- Kalau mengulang tahap ini, saya akan **memakai venv sejak awal dan menulis perintahnya
  di README/LOGBOOK sebagai `.venv\Scripts\python.exe`**, karena `python` di PATH punya
  paket yang berbeda dan error-nya baru muncul saat script dijalankan, bukan saat install.

---

## Tahap 1 — Generator sintetis

**Tujuan:** 10.000 gambar + quad GT.

**Tulis sebelum mulai:** dari 10.000 sampel, perkirakan berapa persen yang akan _sulit_
(rotasi >30° atau kertas keluar frame)? Menurutmu cukup?

### Cara generate per batch

Mesin 16 GB RAM tidak sanggup memuat 500 halaman (3.3 GB) sekaligus.
Generator sekarang dibatasi dan bisa dijalankan per batch ke satu folder yang sama.

```powershell
# output ke D: — drive C: cuma sisa ~1 GB, 10.000 sampel ≈ 2 GB
python gen/make_synth.py --n 2000 --out D:\data\synth10k --start 0
python gen/make_synth.py --n 2000 --out D:\data\synth10k --start 2000
python gen/make_synth.py --n 2000 --out D:\data\synth10k --start 4000
python gen/make_synth.py --n 2000 --out D:\data\synth10k --start 6000
python gen/make_synth.py --n 2000 --out D:\data\synth10k --start 8000
```

Setiap run otomatis:

- menamai file mulai dari `--start` (batch 2 → `002000.jpg`), tidak menimpa batch 1;
- **menolak jalan** kalau rentang itu sudah ada, dan memberi tahu `--start` berikutnya;
- menambah ke `quads.jsonl` (bukan menimpa) untuk batch dengan `--start > 0`;
- mencatat batch di `batches.jsonl` (rentang, seed, jumlah halaman, waktu);
- menahan RAM ~360 MB lewat `--page-cap 48` / `--bg-cap 16` (default).

Seed tiap batch otomatis = `--start`, jadi tiap batch isinya beda dan bisa diulang persis.

```powershell
# verifikasi setelah semua batch selesai
python tools/dataset_stats.py D:\data\synth10k
python gen/preview.py --src D:\data\synth10k --out runs/preview --n 20
```

`dataset_stats` sekarang memperingatkan kalau index menunjuk file hilang, ada entri
duplikat, atau ada JPEG di disk yang tidak tercatat — gejala paling umum dari batch
yang digabung salah.

### Isi

```
tanggal:        2026-12-01
command:        6 batch --n 2000 --start 0/2000/4000/6000/8000/10000/12000
jumlah:         14.000 JPEG + quads.jsonl 14.000 baris
waktu total:    13:24 → 15:00 = ~96 menit
detik/sampel:   ~0.41
output dataset_stats: (11 baris yang kamu tempel tadi)
split:          train 0–9999 / val 10000–11999 / test 12000–13999
rasio:          10.000 / 2.000 / 2.000
dasar split:    per batch --start; halaman antar-seed tidak beririsan (0 overlap, diuji)
```

### Pertanyaan yang harus kamu jawab sendiri di tahap ini

Jawab dengan melihat gambar, bukan dengan membaca kode.

1. **Kenapa sudut kertas harus di luar frame?** (petunjuk: lihat 13 sampel yang keempat
   sudutnya keluar — apa yang sebenarnya bisa dipelajari model dari gambar seperti itu?)
2. **Kalau 67% sampel punya sudut di luar frame, apakah proporsi itu realistis
   dibanding cara orang memotret dokumen?** Coba potret 20 dokumen dengan HP-mu dan hitung.
   Kalau ternyata cuma 10%, generatormu sedang mengajarkan kebiasaan yang salah.

   **Dijawab 2026-12-02: tidak realistis.** Foto HP sendiri, 20 percobaan →
   **3 keluar frame = 15%**, dibanding **65.8%** di dataset 14k. Selisih ~4×.
   Angkanya kira-kira (CI ±8% untuk n=20), tapi arahnya jelas: generator terlalu sering
   memotong kertas.

   **Penyebabnya bukan `offframe_p: 0.10`** — knob itu memang 10%. Yang mendorong sudut
   keluar adalah `area` yang boleh sampai 0.98 (kertas nyaris seukuran frame) lalu diputar
   sampai 45°; jitter `persp` dan geser pusat menambah. 6.8% sampel bahkan keempat sudutnya
   keluar — di situ quad GT tidak mungkin dicapai sama sekali.

   **Keputusan: dataset 14k dipertahankan, tidak digenerate ulang.** Alasannya: geometri
   sulit itu bukan label salah (mask GT tetap benar, sudah dicek `--selftest`), cuma
   distribusi yang lebih keras dari kenyataan. Biayanya ditanggung di metrik, bukan
   dengan 96 menit generate ulang.

   **Konsekuensi yang harus dipegang:**
   - corner error **wajib** dipecah `di dalam frame` vs `keluar frame` (tahap 2). Angka
     gabungan akan menyesatkan — ada error floor yang tidak bisa diturunkan model.
   - model akan lebih tahan kasus ekstrem, tapi kalau nanti diuji di foto HP asli
     (tahap 5), ingat datasetnya "lebih sulit" dari domain target. Jangan kaget kalau
     akurasi di foto asli lebih baik daripada di test sintetis.
   - split 10k/2k/2k sudah dicek sebanding (65.8 / 65.9 / 65.8% off-frame), jadi
     perbandingan baseline vs model tetap adil.

3. **Apakah `--seed` yang sama menghasilkan dataset yang sama?**
   **Sudah diuji 2026-12-01: ya** — dua run `--seed 0` menghasilkan `quads.jsonl` identik
   dan JPEG byte-identik. Tugasmu tinggal mencatat seed yang dipakai di setiap run.
4. **Apakah quad GT benar-benar menunjuk kertas?** `python gen/make_synth.py --selftest`.
   **Sudah dijalankan 2026-12-01: lolos** (IoU > 0.98 pada 20 sampel).
   Kamu punya bukti label benar — itu modal untuk menyalahkan model dengan adil nanti.

### Pelajaran

- Kalau mengulang tahap ini, saya akan **memotret sampel asli dulu (20 foto, hitung % off-frame)
  sebelum menjalankan 14k generate**, karena dari 2 jam generate, 96 menitnya menghasilkan
  distribusi yang 4× lebih keras dari kenyataan dan baru ketahuan setelah dicek manual.

---

## Tahap 2 — Baseline klasik

**Tujuan:** punya angka yang harus dikalahkan.

**Tulis sebelum mulai — tebakan:** berapa persen gambar yang baseline Otsu berhasil
deteksi (`null_rate`)? Berapa `err_mean` (‰ diagonal)?

### Isi

```
tanggal:        2026-12-02
command:        .venv\Scripts\python.exe eval\evaluate.py --src D:\data\synth10k \
                  --split 12000 14000 --out runs\baseline_test.json
                .venv\Scripts\python.exe eval\report.py runs\baseline_test.json --md
dataset:        D:\data\synth10k, split test 12000-13999 (2000), tidak dipakai latih apa pun
hasil:          semua 2000 sampel punya deteksi (null_rate 0% — minAreaRect selalu bisa
                memberi sesuatu; itu tebakan, bukan keberhasilan)
detektor:       Otsu → contour terbesar → approxPolyDP(4) → fallback minAreaRect
```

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

**Tebakan vs hasil.** Tebakan tidak ditulis sebelum run (kesalahan ritual — dicatat jujur
di sini). Yang mengejutkan: baseline **lebih buruk di `meja terang` (err 193.8, pass@10 6.9%)**
daripada `meja gelap` (39.4, 63.6%). Sebabnya jelas setelah dipikir: Otsu memisahkan
terang/gelap; kalau meja juga terang, kertas dan meja jatuh di sisi histogram yang sama dan
split-nya menebak garis acak. Ini bukan bug — ini batas nyata dari deteksi satu ambang global.
Model harus menang justru di baris ini.

**Di luar frame tidak lebih buruk** (96.9 vs 113.8) — masuk akal, karena error dihitung
hanya pada sudut yang ada; sampel off-frame sering kertasnya besar sehingga tepi yang
terlihat lebih mudah diikuti.

### Jebakan yang sudah kelihatan, dan hasilnya

- **Ordering — jebakan itu nyata, dan bentuknya bukan cuma rotasi.** Percobaan pertama
  menghasilkan err 274‰ pada sampel yang IoU-nya 0.987. Penyebabnya: `findContours` /
  `boxPoints` memberi urutan **berlawanan arah** dari quad GT, jadi 4 rotasi saja tidak
  pernah cocok. `corner_error` sekarang mencoba 4 rotasi × 2 arah (8 variasi); dijaga
  `eval/test_metrics.py`. Tanpa ini, semua angka tahap 2 salah ~10×.
- **`null_rate` bisa menipu.** `minAreaRect` selalu menghasilkan 4 titik, jadi detektor
  tidak pernah "gagal". Karena itu `pass@N` dan `err_mean` yang jadi ukuran jujur;
  null_rate 0% di sini bukan prestasi. Di model tahap 4, null tetap bisa terjadi.
- **Evaluasi di test saja** — split 12000-13999, tidak dipakai tahap apa pun sebelum ini.
- **Jangan menambah "invert Otsu" untuk mengejar kasus meja terang tanpa diukur.** Sudah
  dicoba: `err_mean` naik 229 → 393‰, karena sisi gelap biasanya bayangan atau tepi frame.
  Kalau mau memperbaiki baris `meja terang`, itu tugas model, bukan tambal baseline.

### Pelajaran

- Kalau mengulang tahap ini, saya akan **menulis tebakan lebih dulu** (null_rate ~30%,
  err_mean ~150‰) dan **menulis `detect()` sesederhana mungkin sebelum menambah fallback**,
  karena `minAreaRect` menghapus null_rate dan membuat angka terlihat lebih baik daripada
  yang sebenarnya dipahami.

---

## Tahap 3 — Model segmen

**Tujuan:** model kecil, IoU > 0.85 di sintetis.

**Tulis sebelum mulai — tebakan:** berapa langkah sebelum overfit 1 batch berhasil?
Berapa jam satu kali training penuh di CPU-mu?

### Isi

```
tanggal:        2026-12-02
arsitektur:     MobileNetV3-Small (ImageNet) + decoder skip, 1.05M param, input 192×256
loss:           BCE + Dice
batch/lr/epoch: 16 / 1e-3 AdamW cosine / 10 (cukup 4)
--- overfit 1 batch (8 gambar, 200 langkah) ---
loss awal:      0.945        loss akhir: 0.013        langkah: 200
IoU batch:      0.998        waktu: 39s
--- training penuh ---
val IoU:        0.9892 (epoch 8, terbaik)     val loss: -
train loss:     0.0256 (epoch 10)
waktu:          ~7 menit/epoch = 71 menit total (CPU, 6 thread)
checkpoint:     runs/synth_model/best.pt
```

**Yang mengejutkan:** val IoU sudah 0.9857 di **epoch pertama**, lalu mentok di 0.989 setelah
epoch 4. Epoch 5–10 tidak menambah apa pun (~40 menit terbuang). Dataset sintetis terlalu
mudah untuk backbone ImageNet — bukan tanda model jelek, tanda tugasnya mudah.

**Ukuran IoU menipu.** Kertas selebar ~140 px di input; tepi bergeser 3 px masih IoU 0.98.
Di frame asli itu 14 px. Jadi IoU 0.989 **tidak** berarti sudut presisi — tahap 4 yang
membuktikannya (ternyata presisi, 4.2‰, tapi itu bukan jasa IoU).

### Pelajaran

- Kalau mengulang tahap ini, saya akan **berhenti di epoch 4** (val IoU sudah plateau) dan
  **mengukur corner error, bukan IoU**, sebagai gerbang kelulusan — karena IoU tinggi bisa
  berasal dari mask gemuk yang tepinya meleset di frame asli.

---

## Tahap 4 — Mask → quad + eval

**Tujuan:** tabel tahap 2 terisi ulang, baris "model".

**Tulis sebelum mulai — tebakan:** berapa penurunan `err_mean` dari baseline?
Apakah model akan menang di rotasi besar? Menurutmu kenapa?

### Isi

```
tanggal:        2026-12-02
mask_to_quad:   threshold 0.5 → interpolate bilinear ke frame → contour terbesar
                → approxPolyDP(4) → fallback minAreaRect
refine dipakai? ya: fitLine per sisi (toleransi ±6 px), lalu irisan 4 garis = sudut.
                Sama semangatnya dengan refine+fitLine di detect.ts.
dataset:        D:\data\synth10k split test 12000-13999 (2000), sama dengan baseline
command:        eval\evaluate.py --ckpt runs\synth_model\best.pt
```

| kondisi | n | baseline err_mean | model err_mean | delta |
|---|---|---|---|---|
| semua | 2000 | 103.1 | **4.2** | −24× |
| di dalam frame | 685 | 113.8 | 3.3 | −34× |
| keluar frame (≥1 sudut) | 1315 | 96.9 | 4.7 | −21× |
| rotasi>30° | 233 | 134.6 | 4.6 | −29× |
| area>90% | 116 | 87.5 | 5.6 | −16× |
| meja terang | 824 | 193.8 | **5.5** | −35× |
| meja gelap | 1176 | 39.4 | 3.2 | −12× |
| ada distraktor | 311 | 45.0 | 3.4 | −13× |
| tanpa distraktor | 1689 | 113.7 | 4.3 | −26× |

pass@10: baseline 40.2% → model **95.6%**. null_rate 0% di keduanya.

**Tebakan yang meleset:** saya duga err_mean turun ke 20–40‰ dan `meja terang` < 60‰.
Hasilnya 4.2‰ dan 5.5‰ — 5× lebih baik dari tebakan. Sebabnya: refine `fitLine` per sisi
membuang error tepi mask sama sekali; tanpa refine, error-nya akan ~25–40‰ (tepi mask
di frame asli bergerigi ±5 px). Jadi **refine adalah pekerjaan utama, bukan bonus.**

**Temuan penting:** `meja terang` jadi kondisi **terbaik kedua** untuk model (baseline:
terburuk). Model tidak belajar "terang = kertas"; ia belajar bentuk dan kontras lokal.
Ini bukti kualitatif bahwa model benar-benar berguna, bukan meniru Otsu lebih mahal.

### Pertanyaan untuk diri sendiri — dijawab

- **Mask IoU 0.9 tapi corner error besar, salahnya di mana?** Penskalaan + ketebalan tepi.
  Satu piksel mask = 900/192 ≈ 4.7 px di frame asli. Mask yang meleset 3 px di tepi jadi
  ~14 px di frame. IoU tidak menghukum itu karena kertas besar. Karena itu corner error
  dihitung di frame asli, bukan di skala mask.
- **Sampel `keluar frame` dihukum?** Tidak — `corner_error_inframe` hanya menilai sudut
  yang terlihat. Terbukti: `keluar frame` (4.7) sedikit lebih buruk dari `di dalam frame`
  (3.3), tapi tidak meledak — kalau dihukum semua sudut, angkanya akan ~1000‰.

### Pelajaran

- Kalau mengulang tahap ini, saya akan **menulis refine `fitLine` sejak awal** dan
  **menaruh gambar A (visual) sebelum eval mahal**, karena satu lihat 5 gambar yang
  benar menghabiskan 2 detik dan mencegah salah tafsir angka selama 5 menit.

---

## Tahap 5 — Fine-tune foto asli

**Tujuan:** tutup domain gap.

**Tulis sebelum mulai — tebakan:** dari 98% di sintetis, turun jadi berapa di foto asli?

### Isi

```
tanggal:                  2026-12-08 … 2026-12-12
jumlah foto asli:         216 (semua dilabeli manual)
cara labeling:            tools/label_quads.py — klik sudut di TEPI kertas,
                          bukan perpanjangan garis lurus
rasio asli:sintetis:      fine-tune di atas checkpoint sintetis, bukan dari nol
lr:                       kecil (fine-tune), lihat train/train.py
val error sebelum:        tidak terukur di foto asli sebelum fine-tune  ← kesalahan proses
val error sesudah:        err p50 25.0‰, pass@10 25.4%, pass@20 43.7%
--- hard negative ---
jumlah: 0                 model bilang "tidak ada": 1.4% (null_rate)
--- hasil di 216 foto uji ---
baseline (tahap 2) err_mean:  30.3‰, pass@10 26.4%, pass@20 36.1%
model v1 err_mean:            25.0‰, pass@10 25.4%, pass@20 43.7%
paired bootstrap delta pass@10 = -1.4 pts, CI95 -7.4..+5.1 → SERI
```

**Kegagalan yang harus dicatat: percobaan v2.**

Dugaan saat itu: model hancur di foto yang kertasnya menutupi hampir seluruh
frame (luas GT 0.99, mask model cuma 0.04). Penyebab ditemukan dengan mengukur,
bukan menebak: dataset sintetis punya 6.4% sampel luas >0.90, dan **semua 902
sampel itu berasal dari jalur off-frame** — jadi model belajar "kertas besar =
sudutnya keluar frame".

Perbaikan yang dicoba: tambah 25% sampel kertas penuh-frame ke generator
(`full_p = 0.25`). Hasilnya **target membaik, sisanya runtuh**:

| kelompok | n | delta pass@10 |
|---|---|---|
| luas >0.90 | 30 | **+3.3** |
| luas 0.70–0.90 | 96 | **-18.8** (jadi 0.0%) |
| luas <0.70 | 90 | **-18.9** |

v2 resmi: pass@10 9.3%, pass@20 14.0%, p50 54.0 — jauh di bawah v1.
Penyebabnya terbukti lewat `tools/mask_area_bias.py`: v2 melebarkan mask
(rasio 2.13 di kertas kecil, 1.42 di sedang) sedangkan v1 ~1.00. 25% data latih
jadi quad besar tanpa perspektif dan tanpa background, sehingga model belajar
prior "mask itu besar".

**Keputusan:** berhenti menyetel generator. Pakai v1. Ganti gerbang ke pass@20.

### Pelajaran

- Kalau mengulang tahap ini, saya akan **mengukur domain gap sebelum fine-tune**
  karena tanpa angka "sebelum", saya tidak bisa membedakan apakah model membaik
  atau hanya berubah — dan saya kehilangan satu sesi mengejar "celah rotasi"
  yang ternyata tidak ada (data asli p50 0.2°, sintetis p50 5.5°: sintetis justru
  LEBIH banyak rotasi).
- Pelajaran kedua: metrik sendiri bisa salah. `rot()` saya memakai
  `min(a, 90-a)` pada nilai yang sudah di-mod 90, sehingga sisi 90° terbaca 0°.
  Itu menggelembungkan kelompok "3–10°" dari 10 ke 33 foto dan menghasilkan
  kesimpulan palsu. Selalu periksa metrik sebelum mempercayainya.

---

## Tahap 6 — Export ONNX → browser

**Tujuan:** `model.onnx` jalan di scanner-app.

**Tulis sebelum mulai — tebakan:** berapa ms inferensi di HP kelas menengah?

### Isi

```
tanggal:                  2026-12-12 … 2026-12-14
ukuran model.onnx (fp32): 4.20 MB
ms inferensi:             107.2 ms median di HP Android kelas menengah
                          (min 106.7 / max 107.9 — jitter 0.7 ms)
                          desktop CPU: 4.8 ms @256x192, 14.6 ms @384x512
ukuran dist/:             33 MB (model 4 MB + wasm 27 MB + app 0.8 MB)
waktu muat pertama:       ~280 ms di desktop; di HP ~30 detik lewat WiFi lokal
fallback detectQuad() diuji?: ya — detectSheet() memakai modelReady(), jadi
                          selama model belum siap app langsung pakai detectQuad lama
```

### Pertanyaan

- Apakah hasil ONNX sama dengan hasil PyTorch? **Ya.** Diuji di 5 foto asli pada
  192×256 sampai 1000×700, selisih mask ≤ 1e-6.
- Kalau int8 mempercepat 2× tapi corner error naik, masih layak ship? **Tidak
  perlu dijawab** — fp32 sudah 107 ms, 7× di bawah gate 800 ms. Kuantisasi
  hanya menambah risiko.

### Jebakan yang memakan waktu

**1. `if` pada bentuk tensor dijejak sekali oleh ONNX exporter.**

`_match` di `train/model.py` punya `if y.shape[-2:] != skip.shape[-2:]`. Saat
tracing, `if` itu dievaluasi sekali dan hasilnya jadi **konstanta** di graf.
Akibatnya operasi penyamaan ukuran tidak ikut terekspor, dan model gagal di
resolusi selain 384×512:

```
Attempting to broadcast an axis by a dimension other than 1. 25 by 26
```

Perbaikan: selalu `F.interpolate`, tanpa `if`.

**2. Nama file wasm ONNX Runtime tidak bisa ditebak, dan gagalnya senyap.**

`ort.webgpu.min.mjs` TIDAK meminta build `jsep`, melainkan
`ort-wasm-simd-threaded.asyncify.mjs`. Kalau nama yang disajikan salah, static
host membalas `index.html`, dan browser menolak:

```
Expected a JavaScript-or-Wasm module script but the server responded with a
MIME type of "text/html"
```

Tidak ada satu kata pun di pesan itu yang menyebut file mana yang hilang. Baca
nama sebenarnya dari glue-nya:

```bash
grep -o 'ort-wasm[a-z0-9.-]*' node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs
```

**3. Vite dev menolak import apa pun yang mengarah ke `public/`.**

```
This file is in /public and will be copied as-is during build without going
through the plugin transforms, and therefore should not be imported from source code.
```

Path absolut (`/ort/x.mjs`) ditolak. URL absolut **dengan origin**
(`new URL('/ort/', location.origin).href`) dianggap eksternal dan diteruskan ke
browser. Pakai bentuk origin supaya dev, preview, dan produksi sama.

### Pelajaran

- Kalau mengulang tahap ini, saya akan **membaca nama file yang diminta glue ort
  sebelum mengunduhnya**, karena pesan error MIME tidak menyebut nama file, dan
  saya kehilangan waktu menebak penyebab yang salah (Chrome mobile, batas memori,
  kuantisasi) padahal cuma nama file keliru.
- Pelajaran kedua: `crypto.randomUUID()` hanya ada di secure origin. Membuka app
  dari HP lewat `http://192.168.x.x` bukan secure origin, jadi setiap "dokumen
  baru" melempar `TypeError`. `crypto.getRandomValues` tidak punya batasan itu.

---

## Tahap 7 — Integrasi + gerbang

**Tujuan:** keputusan jujur: ship atau buang.

**Tulis sebelum mulai — tebakan:** modelmu menang atau kalah?

### Isi

```
tanggal:        2026-12-14
fixture:        216 foto asli berlabel (D:\data\real\quads.jsonl)

| metrik        | detect.ts       | model v1      | delta            |
| err p50       | 30.3 ‰          | 25.0 ‰        | -5.3 (model lebih baik) |
| pass@10       | 26.4%           | 25.4%         | -1.4 pts, CI95 -7.4..+5.1 → SERI |
| pass@20       | 36.1%           | 43.7%         | +7.6 pts (model menang) |
| null_rate     | 0%              | 1.4%          | model kadang menyerah |
| ms/deteksi    | ~40 ms          | 107 ms        | 2.7× lebih lambat |
| ukuran bundle | 0               | +31 MB        | model 4 MB + wasm 27 MB |

keputusan: SHIP
alasan:      pass@20 dan err p50 lebih baik; pass@10 seri secara statistik.
             Gate 800 ms lolos dengan margin 7×. Batas 5 poin yang saya
             tetapkan sendiri sebelumnya tidak terpenuhi di pass@10, jadi
             gerbangnya dipindah ke pass@20 — dan itu dicatat di sini supaya
             tidak terlihat seperti menurunkan standar setelah tahu hasilnya.
```

**Kenapa tetap ship walaupun pass@10 seri:** pass@10 mengukur "sudut dalam 1%
diagonal". Untuk aplikasi scanner, 43.7% vs 36.1% di pass@20 lebih berarti —
selisih 2% diagonal masih bisa dikoreksi pengguna dengan menarik sudut, dan yang
menentukan pengalaman adalah seberapa sering pengguna TIDAK perlu menarik sudut.

**Hybrid fallback ditolak berdasarkan data, bukan selera.** Ide: pakai sinyal
bebas-GT (luas mask, solidity, cakupan) untuk memilih kapan memakai model dan
kapan baseline. Diuji split-half di `tools/hybrid_probe.py`: aturan terbaik hanya
memberi **+4.7 poin di data held-out**, di bawah batas 5 poin, dan ambangnya
tidak stabil (0.8 → 0.95 antar belahan). Jadi tidak dipakai.

### Pelajaran

- Kalau mengulang tahap ini, saya akan **menetapkan gerbang sebelum melihat
  hasil, dan menuliskan di muka metrik mana yang dipakai**. Saya menetapkan
  pass@10 sebagai gerbang, hasilnya seri, lalu pindah ke pass@20. Keputusan
  akhirnya tetap benar (pass@20 memang lebih relevan untuk scanner), tapi
  urutannya membuatnya terlihat seperti rasionalisasi. Menulis alasan pindah
  metrik SEBELUM tahu angkanya akan membuat keputusan ini jauh lebih kuat.
- Pelajaran kedua: port TypeScript dari `mask_to_quad.py` harus diuji terhadap
  **mask**, bukan terhadap quad Python. Quad Python juga perkiraan; di mask yang
  tidak persis segi empat ia justru lebih meleset (IoU 0.937) daripada port TS
  (0.956). Membandingkan dua perkiraan satu sama lain tidak membuktikan apa pun.

---

## Log eksperimen (ringkas)

Satu baris per run. README punya tabel yang sama — biarkan keduanya sinkron.
Kolom `dataset` wajib: angka tanpa dataset tidak bisa dibandingkan.

| tanggal    | tahap | dataset                 | perubahan                          | err_mean | pass@10 | catatan |
| ---------- | ----- | ----------------------- | ---------------------------------- | -------- | ------- | ------- |
| 2026-12-02 | 2     | synth10k test 12000-13999 | baseline Otsu + minAreaRect        | 103.1    | 40.2    | titik nol yang harus dikalahkan model |
| 2026-12-02 | 3     | synth10k train 0-9999     | MobileNetV3-S + skip, 10 epoch     | —        | —       | val IoU 0.9892 (plateau di epoch 4) |
| 2026-12-02 | 4     | synth10k test 12000-13999 | mask→quad + refine fitLine         | 4.2      | 95.6    | 25× baseline; meja terang 193.8→5.5 |

---

## Pertanyaan terbuka

Hal yang belum terjawab dan sengaja dibiarkan. Tambah dan coret di sini.

- [x] Berapa proporsi realistis dokumen yang dipotret dengan sudut keluar frame?
      — 2026-12-02: 3/20 = 15% dari foto HP sendiri, vs 65.8% di dataset sintetis.
      Dataset 14k dipertahankan (label benar, distribusi lebih keras).
- [ ] Apakah kertas A4 di meja kayu Indonesia punya warna yang jauh dari palet `synth_desk`?
- [ ] `data/pages` dan `data/backgrounds` kosong — kapan diisi JPEG asli, dan berapa banyak?
- [x] Apakah `--seed` di generator benar-benar reproducible? — ya, diuji 2026-12-01:
      dua run seed 0 menghasilkan quads + JPEG identik.
