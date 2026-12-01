# LOGBOOK

Catatan belajar per tahap. README menyimpan **rencana** dan tabel angka.
File ini menyimpan **apa yang benar-benar terjadi** dan **apa yang kamu pelajari**.

Aturan satu-satunya: setiap tahap diisi **sebelum** kamu mulai dan **setelah** selesai.
Kalau hanya diisi setelah selesai, isinya jadi cerita sukses, bukan pembelajaran.

---

## Ritual per tahap

Tiga langkah. Jangan dilewati, masing-masing butuh 5 menit.

**1. Sebelum mulai — tulis dugaan.**

Jawab pertanyaan tahap itu *tanpa* melihat hasil. Tulis angka tebakanmu.
Ini yang membuat kejutan terasa: kalau dugaanmu benar, kamu memang paham.
Kalau salah, kamu belajar sesuatu yang tidak akan kamu lupa.

**2. Setelah selesai — tulis angka apa adanya.**

Tempel command yang dijalankan, tempel output. Angka jelek tetap ditulis.
Kalau ada yang gagal, tulis gagalnya dan pesan error-nya, bukan versi yang sudah dibersihkan.

**3. Tutup — tulis satu pelajaran.**

Satu kalimat: *"Kalau mengulang tahap ini, saya akan ___ karena ___."*
Kalau kamu tidak bisa mengisi kalimat itu, tahapnya belum selesai walaupun angkanya bagus.

---

## Status tahap

| tahap | status | angka kunci | catatan |
|---|---|---|---|
| 0 Lingkungan | ⚠️ belum lengkap | — | `torch` belum terpasang |
| 1 Generator | ⚠️ data basi | rot p50 2.2° | `data/synth` dibuat versi lama kode |
| 2 Baseline | ⬜ belum | — | butuh dataset yang sudah final |
| 3 Model | ⬜ belum | — | butuh tahap 0 selesai |
| 4 Mask→quad | ⬜ belum | — | butuh tahap 3 |
| 5 Fine-tune | ⬜ belum | — | butuh foto asli |
| 6 ONNX | ⬜ belum | — | butuh tahap 3 |
| 7 Gerbang | ⬜ belum | — | butuh semua di atas |

---

## Fakta terukur (diperiksa 2026-12-01)

Bukan dari membaca kode, tapi dari mengukur file yang ada.
Cara reproduksi: `python tools/dataset_stats.py <folder>`.

| metrik | `data/synth` (200) | `runs/synth_check` (200) |
|---|---|---|
| rotasi p50 | 2.2° | 9.6° |
| rotasi p90 | 8.6° | 33.0° |
| sampel rotasi >30° | **0%** | 13% |
| luas kertas p50 | 0.79 | 0.50 |
| sampel keluar frame | **0%** | **67%** |
| ada distraktor | 24% | 28% |
| kekasaran kertas | 31.3 | 35.1 |
| ukuran JPEG p50 | 103 KB | 156 KB |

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
   - mask GT tetap benar (di-*clip* ke frame),
   - quad GT tidak bisa dicapai: model tidak bisa menebak koordinat piksel yang tidak ada,
   - `mask_to_quad` (tahap 4) **selalu** meleset di sampel itu, bukan karena model jelek.

   **Keputusan yang wajib kamu ambil sebelum tahap 2:** corner error dihitung untuk semua
   sudut, atau hanya sudut yang di dalam frame? Kalau semua, ada *error floor* yang tidak
   bisa diturunkan model. Saranku: **pisahkan** metrik jadi `in-frame` dan `off-frame`,
   jangan campur. Tanpa ini, kamu akan salah menyalahkan model di tahap 4.

3. **Distraktor digambar setelah kertas ditempel, di seluruh frame acak.**
   Hasil ukur: 70% objek distraktor menimpa kertas, median 50% piksel distraktor ada di atas
   kertas. Artinya cukup sering ada pulpen/kabel melintang kertas — bagus untuk latihan,
   tapi juga berarti *edge* kertas kadang terpotong objek. Catat dampaknya di metrik per kondisi.

4. **Meja cenderung dingin** (R−B ≈ −14). Palet `synth_desk` lebih banyak abu/biru daripada
   kayu hangat. Ini beda dari meja kayu di foto asli — calon *domain gap* di tahap 5.

5. **Urutan sudut GT dijamin oleh konstruksi** (q[0] selalu sudut TL halaman), bukan ditebak
   dengan sum-min. Ini penting: pada rotasi besar, aturan "sum-min = TL" bisa memilih sudut
   yang salah. Saya cek 3000 quad: 42 (1.4%) bergeser, terbesar pada rotasi 54°. Jadi saat
   mengevaluasi prediksi, **selalu coba 4 rotasi dan ambil error terkecil** (seperti yang
   sudah ditulis di README tahap 2). Kalau tidak, error-nya meledak palsu.

6. **Seed reproducible — sudah diuji, bukan dugaan.** `--seed 0` dua kali → `quads.jsonl`
   identik dan JPEG byte-identik. Artinya log eksperimenmu bisa diulang persis: dataset
   yang sama untuk baseline dan model. Ini modal untuk membandingkan angka dengan jujur.

---

## Tahap 0 — Lingkungan

**Tujuan:** Python + PyTorch jalan.

**Tulis sebelum mulai:** menurutmu, butuh berapa menit? GPU perlu atau tidak untuk 256×256?

### Isi

```
tanggal:
python -c "import torch, cv2, numpy; print(torch.__version__, cv2.__version__)"
hasil:
torch.cuda.is_available():
waktu aktual:
```

**Fakta terukur:** yang terpasang sekarang hanya `numpy 2.5.5`, `opencv-python 5.1.0`,
`pillow 13.0`. **`torch` dan `torchvision` belum ada.** Jadi tahap 0 belum selesai,
dan tahap 3 tidak bisa dimulai.

### Pelajaran

- Kalau mengulang tahap ini, saya akan ______________________ karena ______________________.

---

## Tahap 1 — Generator sintetis

**Tujuan:** 10.000 gambar + quad GT.

**Tulis sebelum mulai:** dari 10.000 sampel, perkirakan berapa persen yang akan *sulit*
(rotasi >30° atau kertas keluar frame)? Menurutmu cukup?

### Isi

```
tanggal:
command:
jumlah:
waktu total:
detik/sampel:
output dataset_stats:
```

### Pertanyaan yang harus kamu jawab sendiri di tahap ini

Jawab dengan melihat gambar, bukan dengan membaca kode.

1. **Kenapa sudut kertas harus di luar frame?** (petunjuk: lihat 13 sampel yang keempat
   sudutnya keluar — apa yang sebenarnya bisa dipelajari model dari gambar seperti itu?)
2. **Kalau 67% sampel punya sudut di luar frame, apakah proporsi itu realistis
   dibanding cara orang memotret dokumen?** Coba potret 20 dokumen dengan HP-mu dan hitung.
   Kalau ternyata cuma 10%, generatormu sedang mengajarkan kebiasaan yang salah.
3. **Apakah `--seed` yang sama menghasilkan dataset yang sama?**
   **Sudah diuji 2026-12-01: ya** — dua run `--seed 0` menghasilkan `quads.jsonl` identik
   dan JPEG byte-identik. Tugasmu tinggal mencatat seed yang dipakai di setiap run.
4. **Apakah quad GT benar-benar menunjuk kertas?** `python gen/make_synth.py --selftest`.
   **Sudah dijalankan 2026-12-01: lolos** (IoU > 0.98 pada 20 sampel).
   Kamu punya bukti label benar — itu modal untuk menyalahkan model dengan adil nanti.

### Pelajaran

- Kalau mengulang tahap ini, saya akan ______________________ karena ______________________.

---

## Tahap 2 — Baseline klasik

**Tujuan:** punya angka yang harus dikalahkan.

**Tulis sebelum mulai — tebakan:** berapa persen gambar yang baseline Otsu berhasil
deteksi (`null_rate`)? Berapa `err_mean` (‰ diagonal)?

### Isi

```
tanggal:
command:
dataset yang dipakai (harus sama dengan tahap 3):
           | err_mean | err_p90 | pass@5 | pass@10 | pass@20 | null_rate
semua      |
rotasi>30° |
area>90%   |
keluar frame (≥1 sudut) |
di dalam frame           |
meja terang |
meja gelap  |
ada distraktor |
```

**Catatan desain metrik:** baris `keluar frame` dan `di dalam frame` dipisah.
Baseline dan model dinilai dengan aturan yang sama. Kalau baseline bagus di `di dalam frame`
dan jelek di `keluar frame`, itu wajar dan bukan alasan menyerah.

### Jebakan yang sudah kelihatan

- **Ordering.** Prediksi harus diurutkan TL,TR,BR,BL sebelum dibandingkan. Lihat
  `order_quad` di README tahap 4; urutan harus sama dengan `order()` di `detect.ts:539`.
  Bandingkan dengan 4 rotasi, ambil terkecil. Tanpa ini, error 0.5% bisa terlihat 80%.
- **Jangan tuning di data yang sama dengan eval.** Buat split 80/10/10 dulu; baseline
  dievaluasi di split test saja, model juga.
- **Baseline harus dievaluasi di dataset yang dipakai latihan model.** Kalau `data/synth`
  basi dan `runs/synth_check` baru, semua angka tidak sebanding.

### Pelajaran

- Kalau mengulang tahap ini, saya akan ______________________ karena ______________________.

---

## Tahap 3 — Model segmen

**Tujuan:** model kecil, IoU > 0.85 di sintetis.

**Tulis sebelum mulai — tebakan:** berapa langkah sebelum overfit 1 batch berhasil?
Berapa jam satu kali training penuh di CPU-mu?

### Isi

```
tanggal:
arsitektur:              (default: MobileNetV3-Small + decoder)
loss:                    BCE + Dice
batch/lr/epoch:
--- overfit 1 batch ---
loss awal:               loss akhir:               langkah:
--- training penuh ---
val IoU:                 val loss:
train loss terakhir:
waktu:
checkpoint:
```

**Gerbang sebelum training panjang:** overfit 1 batch dulu. Kalau gagal, berhenti —
bug ada di data/loss/label, bukan di arsitektur. Tulis di sini apa yang kamu cek
saat overfit gagal (mask benar? loss turun? lr terlalu kecil?).

### Pelajaran

- Kalau mengulang tahap ini, saya akan ______________________ karena ______________________.

---

## Tahap 4 — Mask → quad + eval

**Tujuan:** tabel tahap 2 terisi ulang, baris "model".

**Tulis sebelum mulai — tebakan:** berapa penurunan `err_mean` dari baseline?
Apakah model akan menang di rotasi besar? Menurutmu kenapa?

### Isi

```
tanggal:
mask_to_quad:            (approxPolyDP? minAreaRect? refine klasik?)
refine dipakai?          (fitLine / cornerSubPix)
           | baseline err_mean | model err_mean | delta
semua      |
rotasi>30° |
area>90%   |
keluar frame |
di dalam frame |
ada distraktor |
```

### Pertanyaan untuk diri sendiri

- Kalau mask IoU 0.9 tapi corner error masih besar, salahnya di mana?
  (petunjuk: 256×256 vs gambar 900×1200 — berapa piksel per satu piksel mask?)
- Untuk sampel `keluar frame`, `mask_to_quad` tidak mungkin benar.
  Sudahkah metrikmu memisahkannya, atau kamu sedang menghukum model atas hal
  yang bukan salahnya?

### Pelajaran

- Kalau mengulang tahap ini, saya akan ______________________ karena ______________________.

---

## Tahap 5 — Fine-tune foto asli

**Tujuan:** tutup domain gap.

**Tulis sebelum mulai — tebakan:** dari 98% di sintetis, turun jadi berapa di foto asli?

### Isi

```
tanggal:
jumlah foto asli:
cara labeling:
rasio asli:sintetis:
lr:
val error (bukan loss) sebelum/ sesudah:
--- hard negative ---
jumlah:                  model bilang "tidak ada" berapa kali:
--- hasil di 100 foto uji ---
baseline (tahap 2) err_mean:
model err_mean:
```

**Cek wajib:** jalankan model *tanpa* fine-tune di foto asli dulu. Catat angkanya.
Itulah domain gap-mu, dan angka itu yang membuat tahap ini punya makna.
Kalau langsung fine-tune, kamu tidak akan pernah tahu seberapa besar jurangnya.

### Pelajaran

- Kalau mengulang tahap ini, saya akan ______________________ karena ______________________.

---

## Tahap 6 — Export ONNX → browser

**Tujuan:** `model.onnx` jalan di scanner-app.

**Tulis sebelum mulai — tebakan:** berapa ms inferensi di HP kelas menengah?

### Isi

```
tanggal:
ukuran model.onnx (fp32 / int8):
ms inferensi:            (HP mana?)
ukuran dist/:
waktu muat pertama:
fallback detectQuad() diuji? (matikan model, lihat apakah app tetap jalan):
```

### Pertanyaan

- Apakah hasil ONNX sama dengan hasil PyTorch? (bandingkan mask pada 5 gambar yang sama;
  kalau beda jauh, masalahnya di normalisasi input, bukan di model.)
- Kalau int8 mempercepat 2× tapi corner error naik, masih layak ship?

### Pelajaran

- Kalau mengulang tahap ini, saya akan ______________________ karena ______________________.

---

## Tahap 7 — Integrasi + gerbang

**Tujuan:** keputusan jujur: ship atau buang.

**Tulis sebelum mulai — tebakan:** modelmu menang atau kalah?

### Isi

```
tanggal:
fixture: scripts/qa-crop-real.mjs

| metrik      | detect.ts | model | delta |
| err_mean    |           |       |       |
| pass@10     |           |       |       |
| null_rate   |           |       |       |
| ms/deteksi  |           |       |       |
| ukuran bundle| 0        | +? MB |       |

keputusan: ship / buang
alasan:
```

**Aturan:** kalau kalah, jangan ship. Tulis alasan kalahnya di sini, lalu kembali ke
tahap 5. Keputusan "tidak ship" yang terdokumentasi lebih berharga dari model yang
dipaksa masuk.

### Pelajaran

- Kalau mengulang tahap ini, saya akan ______________________ karena ______________________.

---

## Log eksperimen (ringkas)

Satu baris per run. README punya tabel yang sama — biarkan keduanya sinkron.
Kolom `dataset` wajib: angka tanpa dataset tidak bisa dibandingkan.

| tanggal | tahap | dataset | perubahan | err_mean | pass@10 | catatan |
|---|---|---|---|---|---|---|
| | | | | | | |

---

## Pertanyaan terbuka

Hal yang belum terjawab dan sengaja dibiarkan. Tambah dan coret di sini.

- [ ] Berapa proporsi realistis dokumen yang dipotret dengan sudut keluar frame?
- [ ] Apakah kertas A4 di meja kayu Indonesia punya warna yang jauh dari palet `synth_desk`?
- [ ] `data/pages` dan `data/backgrounds` kosong — kapan diisi JPEG asli, dan berapa banyak?
- [x] Apakah `--seed` di generator benar-benar reproducible? — ya, diuji 2026-12-01:
      dua run seed 0 menghasilkan quads + JPEG identik.
