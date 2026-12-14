// Ukur detect.ts pada foto berlabel yang sama dengan model, supaya bisa dibandingkan.
// Dua langkah, karena decode JPEG di Node butuh cv2 (sudah ada di project ini):
//
//   .venv\Scripts\python.exe tools\bench_detect.py --prepare
//   cd ..\scanner-app
//   npx esbuild ..\model-document-finder\tools\bench_detect.ts --bundle --format=esm ^
//     --platform=node --outfile=scripts\_bench_detect.mjs
//   node scripts\_bench_detect.mjs
//
// Kenapa quadFromLuma: detectQuad butuh canvas/ImageBitmap (DOM). quadFromLuma
// menerima field luma biasa dan itu inti geometrinya, jadi bisa diukur headless.
import fs from 'node:fs'
import path from 'node:path'
import { quadFromLuma } from '../../scanner-app/src/lib/detect'

const SRC = 'D:/data/real'
const WORK = 480

// Batas ukuran yang dipakai detect.ts.
type Pt = { x: number; y: number }
type Quad = [Pt, Pt, Pt, Pt]

/** Baca berkas .gray: uint32 LE lebar, uint32 LE tinggi, lalu w*h byte luma. */
function readGray(file: string): { data: Uint8Array; w: number; h: number } {
  const buf = fs.readFileSync(file)
  const w = buf.readUInt32LE(0)
  const h = buf.readUInt32LE(4)
  return { data: new Uint8Array(buf.buffer, buf.byteOffset + 8, w * h), w, h }
}

const rows = fs
  .readFileSync(path.join(SRC, 'quads.jsonl'), 'utf8')
  .split('\n')
  .filter(Boolean)
  .map((l) => JSON.parse(l))

/** Label JSON menyimpan sudut sebagai [[x,y],...], bukan {x,y}. */
const asQuad = (q: number[][]): Quad =>
  q.map(([x, y]) => ({ x, y })) as Quad

const diag = (w: number, h: number) => Math.hypot(w, h)

/** Corner error per-mille, 4 rotasi sudut, ambil terkecil — sama dengan eval/metrics.py. */
function cornerError(pred: Quad, gt: Quad, w: number, h: number): number {
  const variants: Quad[] = []
  for (const rev of [false, true]) {
    const base = rev ? ([...gt].reverse() as Quad) : gt
    for (let k = 0; k < 4; k++) {
      variants.push([...base.slice(k), ...base.slice(0, k)] as Quad)
    }
  }
  let best = Infinity
  for (const v of variants) {
    let s = 0
    for (let i = 0; i < 4; i++) s += Math.hypot(pred[i].x - v[i].x, pred[i].y - v[i].y)
    best = Math.min(best, s / 4)
  }
  return (best / diag(w, h)) * 1000
}

const errs: number[] = []
const perFile: { file: string; err: number | null }[] = []
let nulls = 0
for (const r of rows) {
  const grayFile = path.join(SRC, r.file + '.gray')
  if (!fs.existsSync(grayFile)) continue
  const { data, w, h } = readGray(grayFile)
  const q = quadFromLuma(data, w, h)
  if (!q) {
    nulls++
    perFile.push({ file: r.file, err: null })
    continue
  }
  // quad dari luma resolusi kerja → skala ke frame asli
  const sx = r.w / w
  const sy = r.h / h
  const scaled = q.map((p) => ({ x: p.x * sx, y: p.y * sy })) as Quad
  const e = cornerError(scaled, asQuad(r.quad), r.w, r.h)
  errs.push(e)
  perFile.push({ file: r.file, err: e })
}

// Dipakai tools/hybrid_probe.py untuk mengukur aturan "serahkan ke detect.ts".
// Ditulis ke path argumen; default relatif dari scanner-app (cwd saat menjalankan).
const outFile = path.resolve(process.cwd(), process.argv[2] ?? '../model-document-finder/runs/detect_ts.json')
fs.writeFileSync(outFile, JSON.stringify(perFile))
console.log(`  -> ${outFile}`)

errs.sort((a, b) => a - b)
const pct = (t: number) => ((100 * errs.filter((e) => e <= t).length) / rows.length).toFixed(1)
console.log(`detect.ts (quadFromLuma, kerja ${WORK}px) — ${rows.length} foto`)
console.log(`  null_rate ${((100 * nulls) / rows.length).toFixed(1)}%`)
console.log(`  err_p50   ${errs[Math.floor(errs.length / 2)].toFixed(1)}`)
console.log(`  pass@5    ${pct(5)}%   pass@10 ${pct(10)}%   pass@20 ${pct(20)}%`)
