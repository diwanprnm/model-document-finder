"""DocFinder: MobileNetV3-Small (ImageNet) + decoder dengan skip connection.

Kenapa pretrained, bukan U-Net dari nol: dataset sintetis hanya 10k gambar dan
mesinnya CPU. Bobot ImageNet menghemat puluhan epoch.

Peta fitur MobileNetV3-Small untuk input 256×192 (diukur, `runs/probe_shapes.py`):
    e0: 128×96×16    e1: 64×48×24    e2: 32×24×40    e3: 8×6×576
Decoder README tahap 3 salah level (mengira 576 di /8) dan mencocokkan skip ke
tensor dengan ukuran berbeda. Di sini skip dicocokkan lewat `interpolate`
berdasarkan ukuran nyata, jadi tidak bergantung pembulatan versi torchvision.

    python train/model.py        # cek shape + jumlah parameter
"""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

IN_H, IN_W = 256, 192


class Up(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(cin, cout, 2, 2),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DocFinder(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        feats = mobilenet_v3_small(weights=weights).features
        self.e0 = feats[0:2]   # 16 ch, /2
        self.e1 = feats[2:4]   # 24 ch, /4
        self.e2 = feats[4:7]   # 40 ch, /8
        self.e3 = feats[7:]    # 576 ch, /16

        # Channel skip diambil tetap (16, 24, 40) — decoder keluarkan channel sama,
        # lalu disamakan ukurannya di forward.
        self.d3 = Up(576, 40)
        self.d2 = Up(40, 24)
        self.d1 = Up(24, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        f0 = self.e0(x)
        f1 = self.e1(f0)
        f2 = self.e2(f1)
        f3 = self.e3(f2)

        y = self._match(self.d3(f3), f2)
        y = self._match(self.d2(y), f1)
        y = self._match(self.d1(y), f0)
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(y)

    @staticmethod
    def _match(y, skip):
        """Samakan ukuran spasial lalu jumlahkan.

        SELALU interpolate, tanpa `if y.shape == skip.shape`. `if` itu dievaluasi
        saat tracing, jadi graf ONNX-nya menganggap ukuran selalu cocok dan operasi
        penyamaan tidak ikut terekspor — 300x400 gagal dengan
        "Attempting to broadcast an axis by a dimension other than 1. 25 by 26".
        Sisa pembagian yang tidak habis (mis. 25 vs 26 di /16) ditangani di sini,
        bukan dengan asumsi.
        """
        return F.interpolate(y, size=skip.shape[-2:], mode="bilinear",
                             align_corners=False) + skip


def loss_fn(logits, target):
    """BCE + Dice. BCE memberi gradien stabil di awal; Dice menangani piksel kertas
    yang biasanya <50% frame, jadi kelas minoritas tidak tenggelam."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def iou_from_logits(logits, target, thr: float = 0.5) -> float:
    p = (torch.sigmoid(logits) > thr).float()
    inter = (p * target).sum((1, 2, 3))
    union = (p + target - p * target).sum((1, 2, 3))
    return float((inter / union.clamp(min=1)).mean())


if __name__ == "__main__":
    m = DocFinder(pretrained=False)
    n = sum(p.numel() for p in m.parameters())
    y = m(torch.randn(2, 3, IN_H, IN_W))
    print(f"input (2,3,{IN_H},{IN_W}) -> output {tuple(y.shape)}, params {n / 1e6:.2f}M")
    assert y.shape == (2, 1, IN_H, IN_W), y.shape
    assert m(torch.randn(1, 3, 480, 640)).shape == (1, 1, 480, 640), "resolusi lain harus jalan"
    print("model ok: 2/2 cek lolos")
