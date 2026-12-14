"""Training DocFinder. Selalu mulai dari `--overfit` — kalau 1 batch tidak bisa dihafal,
semua angka sesudahnya tidak berarti.

    .venv\\Scripts\\python.exe train/train.py --overfit      # wajib dulu, ~1 menit
    .venv\\Scripts\\python.exe train/train.py --epochs 10    # training utuh

Split: train 0–9999, val 10000–11999. Test 12000–13999 **tidak disentuh** di sini.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import cv2
import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train.dataset import SynthDocs
from train.model import DocFinder, iou_from_logits, loss_fn

SRC = Path("D:/data/synth10k")
REAL_SRC = Path("D:/data/real")   # set pemilihan checkpoint: foto HP berlabel
TRAIN_RANGE, VAL_RANGE = (0, 10000), (10000, 12000)


def step(model, opt, x, y):
    model.train()
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()
    return loss.item()


@torch.no_grad()
def validate(model, loader) -> float:
    """IoU mask di data VALIDASI SINTETIS — bukan kriteria pemilihan checkpoint.

    Sudah terbukti menyesatkan: model dengan val IoU 0,9870 justru punya pass@10
    2,3% di foto asli, sedangkan baseline val IoU 0,9892 punya 33,3%. Di sintetis
    keduanya sama-sama ~95%, jadi angkanya tidak membedakan domain gap.
    """
    model.eval()
    ious = [iou_from_logits(model(x), y) for x, y in loader]
    return sum(ious) / max(1, len(ious))


@torch.no_grad()
def validate_real(model) -> dict | None:
    """Pilih checkpoint pakai foto asli berlabel, kalau ada.

    Kembalikan {"pass@10": float, "err_mean": float} atau None kalau tidak ada label.
    Mask yang menyusut tidak bisa menyamarkan diri di sini: pass@10 dihitung dari
    sudut di frame asli, jadi mask yang kolaps langsung menghukum modelnya.
    """
    src, index = Path(REAL_SRC), Path(REAL_SRC) / "quads.jsonl"
    if not index.exists():
        return None
    from eval.mask_to_quad import predict_mask, quad_from_mask
    from eval.metrics import corner_error_inframe

    rows = [json.loads(l) for l in index.open(encoding="utf-8") if l.strip()]
    errs, nulls = [], 0
    for r in rows:
        img = cv2.imread(str(src / r["file"]))
        if img is None:
            continue
        q = quad_from_mask(predict_mask(model, img))
        nulls += q is None
        e = corner_error_inframe(q, r["quad"], r["w"], r["h"])
        if e is not None:
            errs.append(e)
    if not errs:
        return None
    errs = np.array(errs)
    return {"pass@10": round(100 * float((errs <= 10).mean()), 1),
            "err_mean": round(float(errs.mean()), 1),
            "null_rate": round(100 * nulls / max(1, len(rows)), 1)}


def overfit() -> None:
    """Hafal 8 gambar. Target: loss < 0.15 dalam 200 langkah.

    Kalau gagal, yang salah hampir selalu data/label/loss — bukan model. Cek dulu
    `python train/dataset.py --check`.
    """
    torch.manual_seed(0)
    ds = SynthDocs(SRC, *TRAIN_RANGE, train=False)
    x = torch.stack([ds[i][0] for i in range(8)])
    y = torch.stack([ds[i][1] for i in range(8)])
    model = DocFinder(pretrained=False)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    t0 = time.time()
    losses = []
    for i in range(200):
        losses.append(step(model, opt, x, y))
        if (i + 1) % 40 == 0:
            print(f"  step {i + 1:3d}  loss {losses[-1]:.4f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
    with torch.no_grad():
        iou = iou_from_logits(model(x), y)
    print(f"overfit: loss {losses[0]:.3f} -> {losses[-1]:.3f}, IoU {iou:.3f}, "
          f"{time.time() - t0:.0f}s")
    assert losses[-1] < 0.15, "1 batch tidak bisa dihafal — cek dataset/loss dulu"
    assert iou > 0.9, f"IoU batch {iou:.3f} terlalu rendah"
    print("overfit ok: 2/2 cek lolos")


def train(epochs: int, batch: int, lr: float, out: Path, resume: bool = False,
          src: Path | None = None, init: Path | None = None) -> None:
    torch.manual_seed(0)
    src = src or SRC
    n = len([l for l in (src / "quads.jsonl").open(encoding="utf-8") if l.strip()])
    # Dataset kecil (foto asli) dibagi fraksi; dataset sintetis tetap pakai split
    # tetap 0-9999 / 10000-11999 supaya angka lama bisa dibandingkan.
    if src == SRC:
        tr_range, va_range = TRAIN_RANGE, VAL_RANGE
    else:
        cut = max(1, int(n * 0.8))
        tr_range, va_range = (0, cut), (cut, n)
    print(f"src={src}  train={tr_range[1]-tr_range[0]}  val={va_range[1]-va_range[0]}",
          flush=True)

    tr = DataLoader(SynthDocs(src, *tr_range, train=True), batch_size=batch,
                    shuffle=True, num_workers=0, drop_last=True)
    va = DataLoader(SynthDocs(src, *va_range, train=False), batch_size=batch,
                    num_workers=0)

    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "log.jsonl"
    ckpt_path = out / "best.pt"

    start_ep, best = 1, 0.0
    model = DocFinder(pretrained=True)
    if init:
        # Fine-tune: mulai dari checkpoint yang sudah ada, epoch baru dari 1.
        state = torch.load(init, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        print(f"init dari {init} (epoch {state.get('epoch')}, "
              f"real pass@10 {state.get('real_pass10')})", flush=True)
    if resume:
        if not ckpt_path.exists() or not log_path.exists():
            raise SystemExit(f"--resume butuh {ckpt_path} dan {log_path}")
        # Epoch terakhir diambil dari log, bukan dari checkpoint: checkpoint hanya
        # ditulis saat val_iou membaik, jadi epoch-nya bisa tertinggal.
        done = [json.loads(l) for l in log_path.open(encoding="utf-8") if l.strip()]
        start_ep = len(done) + 1
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        best = state.get("real_pass10", 0.0)
        print(f"resume dari epoch {len(done)} (real pass@10 {best:.1f}%), "
              f"lanjut ke {start_ep}..{epochs}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if start_ep > 1:
        # LR untuk epoch start_ep, dihitung langsung dari rumus cosine: step() yang
        # dipanggil berulang sebelum optimizer.step() memicu warning torch.
        factor = 0.5 * (1 + math.cos(math.pi * (start_ep - 1) / epochs))
        for g in opt.param_groups:
            g["lr"] = lr * factor
        sched.last_epoch = start_ep - 1

    log = log_path.open("a" if resume else "w", encoding="utf-8")

    for ep in range(start_ep, epochs + 1):
        t0, run_loss = time.time(), 0.0
        for i, (x, y) in enumerate(tr):
            run_loss += step(model, opt, x, y)
            if (i + 1) % 50 == 0:
                print(f"  ep {ep} {i + 1}/{len(tr)} loss {run_loss / (i + 1):.4f} "
                      f"{time.time() - t0:.0f}s", flush=True)
        sched.step()
        iou = validate(model, va)
        real = validate_real(model)
        rec = {"epoch": ep, "train_loss": round(run_loss / len(tr), 4),
               "val_iou": round(iou, 4), "sec": round(time.time() - t0)}
        if real:
            rec.update({"real_pass10": real["pass@10"], "real_err": real["err_mean"]})
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"EPOCH {ep}: {rec}", flush=True)

        # Kriteria: pass@10 di foto asli kalau ada label; val IoU sintetis hanya
        # fallback. Ini yang mencegah kejadian aug_v2: val IoU naik, foto asli hancur.
        score = real["pass@10"] if real else iou
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": ep,
                        "val_iou": iou, "real_pass10": score}, ckpt_path)
    log.close()
    unit = "pass@10 foto asli %" if Path(REAL_SRC, "quads.jsonl").exists() else "val_iou"
    print(f"selesai. {unit} terbaik {best:.4f} -> {ckpt_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--overfit", action="store_true", help="uji 1 batch dulu")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=Path, default=Path("runs/synth_model"))
    ap.add_argument("--resume", action="store_true",
                    help="lanjutkan dari <out>/best.pt + log.jsonl, jangan mulai dari nol")
    ap.add_argument("--src", type=Path, default=None,
                    help="folder dataset berlabel; default D:/data/synth10k. "
                         "Untuk folder lain, split 80/20 otomatis.")
    ap.add_argument("--init", type=Path, default=None,
                    help="mulai dari checkpoint ini (fine-tune), epoch tetap dari 1")
    args = ap.parse_args()

    if args.overfit:
        overfit()
    else:
        train(args.epochs, args.batch, args.lr, args.out, args.resume,
              args.src, args.init)
