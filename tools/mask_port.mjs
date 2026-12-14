// Jalankan port TS `maskToQuad` pada mask buatan Python, lalu tulis hasilnya
// sebagai JSON. Dipasangkan dengan tools/check_mask_port.py. Berkas ini
// mengimpor hasil bundle (runs/_dm.mjs), bukan .ts, karena Node tidak bisa
// memuat impor bertipe tanpa resolver — bundle-nya dibuat oleh tes Python.
import { readFileSync, writeFileSync } from 'node:fs'
import { maskToQuad } from '../../scanner-app/runs/_dm.mjs'

const [, , inFile, outFile] = process.argv
const cases = JSON.parse(readFileSync(inFile, 'utf8'))

const res = {}
for (const c of cases) {
  const h = c.mask.length
  const w = c.mask[0].length
  // Mask 0/255 dari Python -> logits palsu: +6 di dalam, -6 di luar. Cukup untuk
  // melewati threshold dan menguji geometrinya, yang memang jadi bahan tes.
  const logits = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) logits[y * w + x] = c.mask[y][x] > 127 ? 6 : -6
  }
  const q = maskToQuad(logits, w, h)
  res[c.file] = q ? q.map((p) => [p.x, p.y]) : null
}
writeFileSync(outFile, JSON.stringify(res))
