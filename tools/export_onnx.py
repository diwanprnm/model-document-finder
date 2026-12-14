"""Export DocFinder ke ONNX dengan sumbu H/W dinamis + verifikasi hasilnya.

Sumbu H/W HARUS dinamis: model fully convolutional dan kemenangan terbesarnya
justru inferensi di 384x512, bukan 192x256. README tahap 6 menulis
`torch.randn(1,3,256,256)` — itu mengunci ukuran dan membuang keuntungan itu.

Verifikasi bukan sekadar "file-nya ada": mask ONNX dibandingkan dengan mask
PyTorch pada gambar asli yang sama. Kalau berbeda jauh, penyebabnya normalisasi
input (mean/std, BGR vs RGB), bukan modelnya.

    .venv\\Scripts\\python.exe tools\\export_onnx.py --ckpt runs\\best_v1_baseline.pt
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.mask_to_quad import predict_mask
from train.dataset import MEAN, STD
from train.model import DocFinder


def preprocess(img_bgr: np.ndarray, w: int, h: int) -> np.ndarray:
    """Sama persis dengan eval/mask_to_quad.predict_mask: BGR→RGB, /255, mean/std."""
    x = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)
    x = (x[:, :, ::-1].astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))[None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("runs/best_v1_baseline.pt"))
    ap.add_argument("--out", type=Path, default=Path("export/model.onnx"))
    ap.add_argument("--src", type=Path, default=Path("D:/data/real"))
    ap.add_argument("--nf", type=int, default=5, help="jumlah foto untuk cek kesamaan")
    args = ap.parse_args()

    model = DocFinder(pretrained=False)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 384, 512)
    torch.onnx.export(
        model, dummy, str(args.out),
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {2: "height", 3: "width"},
                      "logits": {2: "height", 3: "width"}},
        opset_version=17,
        # dynamo=False: exporter baru butuh paket onnxscript, tidak dipakai proyek ini.
        # Exporter lama (TorchScript) cukup untuk graf ini dan hasilnya sudah dicocokkan
        # dengan PyTorch di bawah.
        dynamo=False,
    )
    size_mb = args.out.stat().st_size / 1e6
    print(f"-> {args.out}  {size_mb:.2f} MB")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    files = sorted(f.name for f in args.src.iterdir()
                   if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))[:args.nf]
    print(f"\nkesamaan mask PyTorch vs ONNX ({len(files)} foto, {384}x{512}):")
    worst = 0.0
    for name in files:
        img = cv2.imread(str(args.src / name))
        if img is None:
            continue
        ref = predict_mask(model, img)          # probabilitas, skala asli
        x = preprocess(img, 384, 512)
        logits = sess.run(None, {in_name: x})[0]
        prob = 1 / (1 + np.exp(-logits))[0, 0]
        prob = cv2.resize(prob, (img.shape[1], img.shape[0]),
                          interpolation=cv2.INTER_LINEAR)
        diff = float(np.abs(prob - ref).mean())
        worst = max(worst, diff)
        print(f"  {name[:44]:44s} selisih rata2 {diff:.5f}")
    print(f"selisih terburuk {worst:.5f}" + ("  OK" if worst < 0.01 else "  CURIGA"))

    print("\nwaktu inferensi CPU (10x, ambil median):")
    for (h, w) in ((192, 256), (384, 512), (480, 640)):
        x = np.random.rand(1, 3, h, w).astype(np.float32)
        sess.run(None, {in_name: x})                    # pemanasan
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            sess.run(None, {in_name: x})
            ts.append((time.perf_counter() - t0) * 1000)
        print(f"  {w}x{h}: {np.median(ts):6.1f} ms")


if __name__ == "__main__":
    main()
