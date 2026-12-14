"""Uji metrik itu sendiri: quad GT harus menghasilkan error 0, termasuk saat
dibalik arah dan dirotasi. Ini penjaga supaya bug "arah putar" tidak kembali diam-diam.

    python eval/test_metrics.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.metrics import corner_error, corner_error_inframe, order_quad

W, H = 900, 1200
DIAG = float(np.hypot(W, H))
gt = np.float32([[100, 150], [700, 120], [820, 1000], [180, 1050]])

# 1. Quad identik -> 0, semua variasi urutan.
for k in range(4):
    for rev in (False, True):
        p = np.roll(gt[::-1] if rev else gt, k, axis=0)
        e = corner_error(p, gt, DIAG)
        assert e < 1e-3, (k, rev, e)

# 2. Geser 10 px horizontal -> error = 10/diag*1000 (bukan diagonal: geser 10 di x saja).
e = corner_error(gt + (10, 0), gt, DIAG)
assert abs(e - 10 / DIAG * 1000) < 1e-2, e

# 3. Sudut di luar frame dilewati: hanya 3 sudut dinilai.
gt_off = gt.copy()
gt_off[0] = (-50, 150)
e = corner_error_inframe(gt_off + (5, 0), gt_off, W, H)
assert abs(e - 5 / DIAG * 1000) < 1e-2, e

# 4. Semua sudut di luar frame -> None, bukan angka palsu.
assert corner_error_inframe(gt + 5000, gt + 5000, W, H) is None

# 5. Tidak mendeteksi -> None (bukan 0, bukan error besar).
assert corner_error(None, gt, DIAG) is None

# 6. order_quad idempoten pada GT yang sudah urut (TL,TR,BR,BL searah jarum jam).
assert np.allclose(order_quad(gt), gt), order_quad(gt).tolist()
# 7. order_quad tidak bergantung urutan masukan.
for k in range(4):
    assert np.allclose(order_quad(np.roll(gt, k, axis=0)), gt)

print("metrics ok: 7/7 cek lolos")
