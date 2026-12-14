---
title: Raise inference resolution before touching augmentation; val IoU on synthetic data does not predict real-photo accuracy
author: Diwanprnm
date: 2026-12-08
branch: main
cost: { minutes: 153, tokens: 2069025 }
id: l-6178b4b3
scope: repo
status: active
src: agent
touches:
  - runs/status-board.html
  - tools/status.py
  - gen/make_synth.py
  - train/dataset.py
  - tools/compare_ckpt.py
  - train/train.py
  - eval/mask_to_quad.py
---

## Decided
Keep the original augmentation (flip + brightness + noise + blur). The win came
from `INFER_W, INFER_H = 384, 512` in `eval/mask_to_quad.py` — a fully
convolutional model needs no retrain to infer at 2x training size.

Results on the same 45 labelled phone photos:
- 192x256 (old): pass@10 33.3%, pass@20 51.1%
- 384x512: pass@10 37.8%, pass@20 57.8%
- 480x640: no gain, 3x slower

Synthetic test also improved: err 4.2 -> 2.4 permille, pass@5 75.0 -> 92.1%.

Checkpoint selection in `train/train.py` now uses `validate_real()` (pass@10 on
labelled photos), not synthetic val IoU. Falls back to val IoU only when
`D:/data/real/quads.jsonl` is absent.
Merging a labelled folder into another: use `Copy-Item src\*.jpg src\*.jpeg -Destination dst\`,
never `robocopy ... /XL`. `/XL` means "exclude files that exist only in the source" — it
silently skipped all 18 new photos, so `quads.jsonl` had 63 rows while only 45 JPEGs
existed on disk.

`SynthDocs.__init__` now checks every `quads.jsonl` row against disk and raises
`SystemExit` with the missing filenames. Previously the DataLoader died mid-epoch on
`cv2.imread` returning None, discarding all progress in that epoch.
Before recommending a model be shipped or dropped, measure the model it must rival, on
the same photos, on the same machine. `detect.ts` in scanner-app reads like the stronger
engine (23 KB, three layered strategies, refuses to guess), but on 63 labelled phone
photos at the same working resolution it scores lower than the model.

Same 63 photos:
- detect.ts (`quadFromLuma`, 480px): null_rate 14.3%, err_p50 32.5, pass@5 15.9%,
  pass@10 27.0%, pass@20 36.5%
- model (`best_v1_baseline.pt`, inference 384x512): null_rate 1.6%, err_p50 19.5,
  pass@5 25.8%, pass@10 37.1%, pass@20 53.2%

`quadFromLuma` is exported separately from the DOM, so the geometry can be measured
headless with esbuild, with no dev server and no browser.
ONNX Runtime Web is vendored into the app's `public/ort/` and served by the app
itself, not fetched from jsDelivr. A phone on the same WiFi had no reliable route
to the CDN, and the pinned-version trick broke the moment the runtime and its
wasm diverged.

The model runs on WebGPU at **107 ms median on a mid-range Android phone**
(0.7 ms jitter across 10 runs), against an 800 ms gate. That number is what the
whole integration was justified on, and it was measured on the device.

## Tried and ruled out
Augmentation variants, each trained and measured on the same 45 photos:
- baseline augmentation: pass@10 33.3%
- + highlight blow-out (x1.25-2.4) + 12 deg rotation: 2.3%
- minus highlight, rotation kept: 9.1% (while synthetic val IoU was 0.9870)

Cause: brightness augmentation pushed paper pixels to pure white, so the model
rejected cream/coloured paper. Only 14 of 45 photos have neutral input; on the
31 coloured ones predicted mask area collapsed to 0.54x GT (0.00-0.18x on the
worst). Feeding grayscale made the broken model recover from 2.3% to 26.7%.
Rotation also hurts textured objects (lined notebooks).

Test-time flip averaging: no gain, and averaging 4 flipped quads gives 0.0%
because the corners do not line up. Do not add TTA.

30 failures on real photos: 26 are the model's own mask (IoU < 0.9), only 4 are
quad extraction. Do not spend time on `refine_corners` first.

Mask threshold sweep 0.3-0.7 moves nothing (pass@10 31-33%).
Diagnosing "file tidak terbaca" as corruption. The file was fine (`cv2.imread` on
`data/pages/282_png.jpg` returned 640x640x3); it simply had never been copied. Check
existence first: `pathlib.Path.exists()`, before blaming the decoder.
Judging `detect.ts` by file size and design intent. That produced a wrong conclusion
("the model has not been tested against a stronger rival") which had to be retracted
once measured. Read the code, but let the number decide.

Benchmarked with a Node esbuild bundle rather than the existing `qa-crop-real.mjs`,
because that fixture needs `page.evaluate` and a running dev server. `quadFromLuma`
avoids the DOM entirely. Reuse this pattern for any future detect.ts measurement.
- **Serving the runtime from a CDN.** Worked on the laptop, stalled on the phone.
  Vendoring removes the network from the equation.
- **Waiting for the model on the first capture.** The wasm alone is 28 MB and the
  capture UI locks while it downloads, which looks like a hang. Warm the load at
  app launch and fall back to the classic detector when it is not ready yet.
- **`crypto.randomUUID()` for document ids.** Only exists on a secure origin;
  opening the app from a phone at `http://192.168.x.x` is not one, so every "new
  document" threw. `crypto.getRandomValues` has no such restriction.

## Watch out
Synthetic val IoU is not a selection signal. A model with val IoU 0.9870 scored
pass@10 2.3% on real photos while a 0.9892 model scored 33.3%. Both read ~95%
on synthetic.

Training needs roughly 3 GB free commit. Two runs crashed with
`DefaultCPUAllocator: not enough memory` after trying to allocate only 32-48 MB,
because commit was full (15.4 GB RAM + 5.2 GB pagefile, C: nearly empty).
Check before starting, not after.

In the code:
- `eval/mask_to_quad.py`: `INFER_W, INFER_H = 384, 512`
- `train/train.py`: `REAL_SRC`, `validate_real()`, `--resume`, `--src`, `--init`
- `train/dataset.py`: reverted to original augmentation; LUT gamma helper removed
- `tools/compare_ckpt.py`: A/B two checkpoints on one shared set
- `runs/best_v1_baseline.pt`: the checkpoint to beat
`robocopy` needs each pattern as its own argument and does not glob like `Copy-Item`.
`/XL` is the inverse of "copy missing", which reads as if it meant that.

Appending labels twice silently doubles the row count. Verify the count after append:
63 expected, 81 means it ran twice.

- `train/dataset.py`: missing-file check in `SynthDocs.__init__`
- `D:/data/real/quads.jsonl`: 63 labels, needs 63 files beside it
`quadFromLuma` returns `{x,y}` points; the label files store `[[x,y],...]`. Passing the
JSON straight in produced every corner as `undefined`, so `err_p50` printed `NaN` and
every pass@ gave 0.0%. Convert before comparing, or a broken result looks like a real one.

Node has no JPEG decoder and scanner-app ships none; the benchmark takes `.gray` files
(struct uint32 w, uint32 h, then w*h bytes) produced by the Python helper.

`detect.ts` returning null is deliberate, not a defect: the caller keeps the full frame.
A model that always answers is not strictly better at the 14% where detect.ts abstains;
that comparison needs its own measurement.

- `tools/bench_detect.py --prepare`: writes `<photo>.gray` at 360x480 into D:/data/real
- `tools/bench_detect.ts`: measures `quadFromLuma`, prints null_rate/err_p50/pass@
- bundling: `node_modules/@esbuild/win32-x64/esbuild.exe ../model-document-finder/tools/bench_detect.ts --bundle --format=esm --platform=node --outfile=scripts/_bench_detect.mjs`
- import path from `model-document-finder/tools/` is `../../scanner-app/src/lib/detect`
Two traps cost most of a session and neither produces an honest error message.
Both are in the scanner-app sibling repo:

1. **The wasm file name is not guessable and the failure is silent.**
   `ort.webgpu.min.mjs` does not request the `jsep` build, it requests
   `ort-wasm-simd-threaded.asyncify.mjs`. Serve the wrong name and the static host
   answers with `index.html`, which the browser rejects as a module with
   *"Expected a JavaScript-or-Wasm module script but the server responded with a
   MIME type of text/html"*. Nothing in that message names the missing file. Read
   the real name out of the glue before vendoring:
   `grep -o 'ort-wasm[a-z0-9.-]*' node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs`

2. **Vite dev refuses to import anything that resolves into `public/`.**
   *"This file is in /public and will be copied as-is during build without going
   through the plugin transforms, and therefore should not be imported from source
   code."* An absolute **path** (`/ort/x.mjs`) is resolved and rejected. An
   absolute **URL with an origin** (`new URL('/ort/', location.origin).href`) is
   treated as external and passed to the browser untouched. Use the origin form so
   dev, `vite preview` and a deployed origin behave the same.

Consequence: `public/model-bench.html` cannot run under `npm run dev` — a static
page in `public/` importing a module from `public/` hits the same rule. It only
works under `npm run build && npm run preview`.

## In the code
This repo:

- `tools/check_mask_port.py` — compares the TypeScript mask→quad port against
  Python on real masks. **Compare quad against the mask, not against Python's
  quad**: Python's own quad is also an estimate, and on a non-quad mask it is the
  worse of the two. Measured: TS 0.956 IoU vs Python 0.937, TS better in 57/59.
- `eval/mask_to_quad.py` — its `approxPolyDP` is why the TS port cannot just
  reuse `extremes()`: `extremes` takes the farthest hull pair, and on a
  rectangular mask that pair is a diagonal, so the off-diagonal corners land
  mid-side. A max-area inscribed quad is the correct replacement.
- `train/model.py` `_match` — an `if` on tensor shapes is evaluated once at trace
  time and becomes a constant in the ONNX graph. Always `interpolate`.

Sibling repo `scanner-app`:

- `scripts/vendor-ort.ts` — `ORT_VERSION`, `FILES`; re-run `npm run vendor:ort`.
- `src/lib/detectModel.ts` — `wasmBase()` builds the origin URL, `modelReady()`
  gates the fallback.
- `src/lib/detectSheet.ts` — model first, `detectQuad` on null or not-ready.
- `src/lib/source.ts` — `newId()`.
- `vite.config.ts` — `resolve.conditions` forces the extern-wasm build;
  `globIgnores` keeps 32 MB out of the PWA precache.
