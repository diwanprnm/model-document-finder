---
title: Raise inference resolution before touching augmentation; val IoU on synthetic data does not predict real-photo accuracy
author: Diwanprnm
date: 2026-12-08
branch: main
cost: { minutes: 151, tokens: 2061083 }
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
