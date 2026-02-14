# freqtrans.py
# PyTorch implementation skeleton for: FreqTrans (frequency-aware BUS classification)
# Based on the method description in the provided paper (Fourier preprocessing, FA, AFF, multi-scale Transformer, merge). :contentReference[oaicite:2]{index=2}

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Utils: FFT helpers
# -----------------------------
def fftshift2d(x: torch.Tensor) -> torch.Tensor:
    # Shift zero-freq to center for last 2 dims
    h, w = x.shape[-2], x.shape[-1]
    return torch.roll(torch.roll(x, shifts=h // 2, dims=-2), shifts=w // 2, dims=-1)

def ifftshift2d(x: torch.Tensor) -> torch.Tensor:
    h, w = x.shape[-2], x.shape[-1]
    return torch.roll(torch.roll(x, shifts=-(h // 2), dims=-2), shifts=-(w // 2), dims=-1)

def make_radial_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Return normalized radial distance grid r(u,v) in [0,1] with center at (h/2, w/2)
    """
    yy = torch.arange(h, device=device, dtype=dtype) - (h - 1) / 2.0
    xx = torch.arange(w, device=device, dtype=dtype) - (w - 1) / 2.0
    Y, X = torch.meshgrid(yy, xx, indexing="ij")
    r = torch.sqrt(Y**2 + X**2)
    r = r / (r.max().clamp_min(1e-8))
    return r  # (H,W)


# -----------------------------
# Fourier Preprocessing (overlapping masks)
# -----------------------------
class FourierPreprocess(nn.Module):
    """
    Construct low- and high-frequency spatial representations using overlapping circular masks.
    Paper uses rlow=0.7, rhigh=0.3 (large overlap) :contentReference[oaicite:3]{index=3}
    """
    def __init__(self, r_low: float = 0.7, r_high: float = 0.3):
        super().__init__()
        assert 0.0 <= r_high <= 1.0 and 0.0 <= r_low <= 1.0
        self.r_low = r_low
        self.r_high = r_high

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (B,C,H,W) real
        returns:
          x_low:  (B,C,H,W) real
          x_high: (B,C,H,W) real
          F_shift: (B,C,H,W) complex  (shifted spectrum, useful for FA)
        """
        B, C, H, W = x.shape
        # FFT per channel
        F_complex = torch.fft.fft2(x, dim=(-2, -1))                  # (B,C,H,W) complex
        F_shift = fftshift2d(F_complex)

        r = make_radial_grid(H, W, device=x.device, dtype=x.real.dtype)  # (H,W)
        M_low = (r <= self.r_low).to(F_shift.dtype)   # complex dtype ok
        M_high = (r >= self.r_high).to(F_shift.dtype)

        # broadcast to (B,C,H,W)
        M_low = M_low.view(1, 1, H, W)
        M_high = M_high.view(1, 1, H, W)

        F_low = F_shift * M_low
        F_high = F_shift * M_high

        # back to spatial (take real part)
        x_low = torch.fft.ifft2(ifftshift2d(F_low), dim=(-2, -1)).real
        x_high = torch.fft.ifft2(ifftshift2d(F_high), dim=(-2, -1)).real
        return x_low, x_high, F_shift


# -----------------------------
# Frequency-domain Attention (FA)
# -----------------------------
class FrequencyDomainAttention(nn.Module):
    """
    Compute channel-wise spectral energy stats on shifted spectrum |F_shift| and use MLP + sigmoid to obtain α_c. :contentReference[oaicite:4]{index=4}
    """
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, F_shift: torch.Tensor) -> torch.Tensor:
        """
        F_shift: (B,C,H,W) complex
        returns F_attn: (B,C,H,W) complex
        """
        mag = torch.abs(F_shift)                    # (B,C,H,W) real
        s = mag.mean(dim=(-2, -1))                  # (B,C)  eq. (5) :contentReference[oaicite:5]{index=5}
        alpha = self.mlp(s).type_as(F_shift)        # (B,C)
        alpha = alpha.view(alpha.size(0), alpha.size(1), 1, 1)
        return F_shift * alpha                      # eq. (6)


# -----------------------------
# Simple CNN stem for frequency maps
# -----------------------------
class ConvStem(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# -----------------------------
# Adaptive Frequency Fusion (AFF)
# -----------------------------
class AdaptiveFrequencyFusion(nn.Module):
    """
    Fuse Flow, Fhigh, Fattn with sample-adaptive weights w1,w2,w3 using GAP + gating network. :contentReference[oaicite:6]{index=6}
    """
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max((channels * 3) // reduction, 8)
        self.gate = nn.Sequential(
            nn.Linear(channels * 3, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 3 * channels),
            nn.Sigmoid(),
        )

    def forward(self, f_low: torch.Tensor, f_high: torch.Tensor, f_attn: torch.Tensor) -> torch.Tensor:
        """
        f_* : (B,C,H,W) real feature maps (already in spatial domain)
        returns f_fused: (B,C,H,W)
        """
        B, C, H, W = f_low.shape
        cat = torch.cat([f_low, f_high, f_attn], dim=1)             # (B,3C,H,W)
        g = cat.mean(dim=(-2, -1))                                  # (B,3C)
        w = self.gate(g).view(B, 3, C, 1, 1)                        # (B,3,C,1,1)
        w1, w2, w3 = w[:, 0], w[:, 1], w[:, 2]
        return w1 * f_low + w2 * f_high + w3 * f_attn               # eq. (7) :contentReference[oaicite:7]{index=7}


# -----------------------------
# Patch embedding + Transformer blocks (simple, readable)
# -----------------------------
class PatchEmbed(nn.Module):
    def __init__(self, in_ch: int, embed_dim: int, patch: int = 4):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch, stride=patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,C,H,W) -> (B, N, D)
        x = self.proj(x)                  # (B,D,H',W')
        B, D, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        return x, (H, W)

class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # eq. (8) style residual :contentReference[oaicite:8]{index=8}
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x

class SimpleMultiScaleTransformer(nn.Module):
    """
    A lightweight hierarchical transformer:
    stage0 on patch size 4, then downsample tokens (via reshaping) to stage1/2.
    This is a pragmatic stand-in for the paper’s multi-stage transformer branch. :contentReference[oaicite:9]{index=9}
    """
    def __init__(self, in_ch: int, embed_dim: int = 192, depths=(2, 2, 2), heads=(3, 6, 12), drop: float = 0.0):
        super().__init__()
        self.patch = PatchEmbed(in_ch, embed_dim, patch=4)

        self.stage0 = nn.Sequential(*[TransformerBlock(embed_dim, heads[0], drop=drop) for _ in range(depths[0])])
        self.down1 = nn.Linear(embed_dim, embed_dim * 2)
        self.stage1 = nn.Sequential(*[TransformerBlock(embed_dim * 2, heads[1], drop=drop) for _ in range(depths[1])])
        self.down2 = nn.Linear(embed_dim * 2, embed_dim * 4)
        self.stage2 = nn.Sequential(*[TransformerBlock(embed_dim * 4, heads[2], drop=drop) for _ in range(depths[2])])

        self.out_dim = embed_dim * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,C,H,W)
        tok, (H, W) = self.patch(x)   # (B,N,D)
        tok = self.stage0(tok)

        H1, W1 = tok_img.shape[-2], tok_img.shape[-1]
        tok = tok_img.flatten(2).transpose(1, 2)                      # (B,N1,D)
        tok = self.down1(tok)
        tok = self.stage1(tok)

        tok_img = tok.transpose(1, 2).reshape(tok.size(0), -1, H1, W1)
        tok_img = F.avg_pool2d(tok_img, kernel_size=2, stride=2)
        H2, W2 = tok_img.shape[-2], tok_img.shape[-1]
        tok = tok_img.flatten(2).transpose(1, 2)
        tok = self.down2(tok)
        tok = self.stage2(tok)

        # output feature map
        feat = tok.transpose(1, 2).reshape(tok.size(0), -1, H2, W2)  # (B,out_dim,H2,W2)
        return feat


# -----------------------------
# Merge + Classifier
# -----------------------------
class MergeHead(nn.Module):
    def __init__(self, in_ch: int, num_classes: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.mean(dim=(-2, -1))  # GAP :contentReference[oaicite:10]{index=10}
        return self.fc(x)


# -----------------------------
# Full FreqTrans
# -----------------------------
@dataclass
class FreqTransConfig:
    in_channels: int = 1
    num_classes: int = 3
    base_channels: int = 64
    r_low: float = 0.7
    r_high: float = 0.3

class FreqTrans(nn.Module):
    """
    Two-branch:
      - Frequency branch: Fourier preprocess -> FA -> (IFFT to spatial) -> Conv stems -> AFF
      - Spatial branch: Multi-scale Transformer
      - Merge -> classifier
    """
    def __init__(self, cfg: FreqTransConfig):
        super().__init__()
        self.cfg = cfg

        self.fp = FourierPreprocess(r_low=cfg.r_low, r_high=cfg.r_high)
        self.fa = FrequencyDomainAttention(channels=cfg.in_channels)

        # stems to lift freq maps to feature channels
        self.stem_low = ConvStem(cfg.in_channels, cfg.base_channels)
        self.stem_high = ConvStem(cfg.in_channels, cfg.base_channels)
        self.stem_attn = ConvStem(cfg.in_channels, cfg.base_channels)

        self.aff = AdaptiveFrequencyFusion(cfg.base_channels)

        # spatial branch (uses original x)
        self.ms_trans = SimpleMultiScaleTransformer(cfg.in_channels, embed_dim=192)
        # align resolutions & channels for merge
        self.align_freq = nn.Conv2d(cfg.base_channels, 256, 1)
        self.align_spat = nn.Conv2d(self.ms_trans.out_dim, 256, 1)

        self.head = MergeHead(in_ch=512, num_classes=cfg.num_classes)

    def extra_repr(self) -> str:
        # 让 print(model) 时带上可追溯信息
        return (
            f"version={self.__version__}, "
            f"in_channels={self.cfg.in_channels}, "
            f"num_classes={self.cfg.num_classes}, "
            f"base_channels={self.cfg.base_channels}, "
            f"r_low={self.cfg.r_low}, r_high={self.cfg.r_high}"
        )

    @torch.no_grad()
    def export_torchscript(self, out_path: str, img_size: int = 256, device: str = "cpu"):
        """
        Export a TorchScript model for protected deployment.
        """
        self.eval()
        self.to(device)
        example = torch.randn(1, self.cfg.in_channels, img_size, img_size, device=device)
        ts = torch.jit.trace(self, example)
        ts.save(out_path)
        return out_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fourier preprocess: x_low/x_high in spatial; F_shift in freq :contentReference[oaicite:11]{index=11}
        x_low, x_high, F_shift = self.fp(x)

        # FA on shifted spectrum, then bring back to spatial
        F_attn = self.fa(F_shift)
        x_attn = torch.fft.ifft2(ifftshift2d(F_attn), dim=(-2, -1)).real

        # Lift to feature maps
        f_low = self.stem_low(x_low)
        f_high = self.stem_high(x_high)
        f_attn = self.stem_attn(x_attn)

        # AFF fusion (frequency branch output Y1)
        y1 = self.aff(f_low, f_high, f_attn)

        # Spatial branch output Y2
        y2 = self.ms_trans(x)

        # Align spatial size: upsample transformer feat to match y1
        y2 = F.interpolate(y2, size=y1.shape[-2:], mode="bilinear", align_corners=False)

        y1 = self.align_freq(y1)
        y2 = self.align_spat(y2)

        out = torch.cat([y1, y2], dim=1)  # eq. (9) idea :contentReference[oaicite:12]{index=12}
        logits = self.head(out)           # eq. (10) :contentReference[oaicite:13]{index=13}
        return logits


# -----------------------------
# Quick sanity test
# -----------------------------
if __name__ == "__main__":
    model = FreqTrans(FreqTransConfig(in_channels=1, num_classes=2))
    x = torch.randn(2, 1, 256, 256)
    y = model(x)
    print("logits:", y.shape)  # (2,2)

# fabrfnet_model.py
# Runnable FABRF-Net-style segmentation skeleton with:
# - HWDM: Haar wavelet decomposition module
# - Dual stream: boundary & region
# - BRFM: boundary-region fusion module
# Based on the paper highlights/abstract. :contentReference[oaicite:6]{index=6}

from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


def haar_dwt2(x: torch.Tensor):
    """
    Simple 2D Haar DWT (one level) implemented via fixed filters.
    x: (B,C,H,W), H/W even
    returns LL, LH, HL, HH each (B,C,H/2,W/2)
    """
    # split
    x00 = x[..., 0::2, 0::2]
    x01 = x[..., 0::2, 1::2]
    x10 = x[..., 1::2, 0::2]
    x11 = x[..., 1::2, 1::2]

    ll = (x00 + x01 + x10 + x11) * 0.5
    lh = (x00 - x01 + x10 - x11) * 0.5
    hl = (x00 + x01 - x10 - x11) * 0.5
    hh = (x00 - x01 - x10 + x11) * 0.5
    return ll, lh, hl, hh


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)


class Encoder(nn.Module):
    def __init__(self, in_ch=1, base=32):
        super().__init__()
        self.e1 = nn.Sequential(ConvBNReLU(in_ch, base), ConvBNReLU(base, base))
        self.e2 = nn.Sequential(ConvBNReLU(base, base*2), ConvBNReLU(base*2, base*2))
        self.e3 = nn.Sequential(ConvBNReLU(base*2, base*4), ConvBNReLU(base*4, base*4))
        self.e4 = nn.Sequential(ConvBNReLU(base*4, base*8), ConvBNReLU(base*8, base*8))

    def forward(self, x):
        f1 = self.e1(x)                 # (B,base,H,W)
        f2 = self.e2(F.max_pool2d(f1,2))
        f3 = self.e3(F.max_pool2d(f2,2))
        f4 = self.e4(F.max_pool2d(f3,2))
        return f1, f2, f3, f4


class HWDM(nn.Module):
    """
    Haar Wavelet Decomposition Module:
    - Use Haar DWT on feature map to obtain LL (low-freq, region) and high-freq bands (LH/HL/HH, boundary/noise-sensitive).
    - Then project to boundary/region streams.
    """
    def __init__(self, ch: int):
        super().__init__()
        self.proj_region = ConvBNReLU(ch, ch, k=1, p=0)
        self.proj_boundary = ConvBNReLU(ch*3, ch, k=1, p=0)

    def forward(self, x):
        ll, lh, hl, hh = haar_dwt2(x)
        region = self.proj_region(ll)
        boundary = self.proj_boundary(torch.cat([lh, hl, hh], dim=1))
        return region, boundary


class BRFM(nn.Module):
    """
    Boundary-Region Fusion Module:
    - Cross guidance: use boundary to refine region, and region to suppress noisy boundary.
    - Adaptive fusion with learned gates.
    """
    def __init__(self, ch: int):
        super().__init__()
        self.gate_r = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, ch, 1), nn.Sigmoid())
        self.gate_b = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, ch, 1), nn.Sigmoid())
        self.fuse = nn.Sequential(ConvBNReLU(ch*2, ch), ConvBNReLU(ch, ch))

    def forward(self, region, boundary):
        gr = self.gate_r(boundary)   # boundary guides region
        gb = self.gate_b(region)     # region guides boundary
        region_ref = region + gr * boundary
        boundary_ref = boundary + gb * region
        out = self.fuse(torch.cat([region_ref, boundary_ref], dim=1))
        return out, region_ref, boundary_ref


class Decoder(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.up3 = ConvBNReLU(base*8, base*4, k=1, p=0)
        self.d3 = nn.Sequential(ConvBNReLU(base*8, base*4), ConvBNReLU(base*4, base*4))
        self.up2 = ConvBNReLU(base*4, base*2, k=1, p=0)
        self.d2 = nn.Sequential(ConvBNReLU(base*4, base*2), ConvBNReLU(base*2, base*2))
        self.up1 = ConvBNReLU(base*2, base, k=1, p=0)
        self.d1 = nn.Sequential(ConvBNReLU(base*2, base), ConvBNReLU(base, base))

    def forward(self, x4, f3, f2, f1):
        x = F.interpolate(x4, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up3(x)
        x = self.d3(torch.cat([x, f3], dim=1))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up2(x)
        x = self.d2(torch.cat([x, f2], dim=1))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up1(x)
        x = self.d1(torch.cat([x, f1], dim=1))
        return x


@dataclass
class FABRFNetCfg:
    in_ch: int = 1
    base: int = 32
    out_ch: int = 1  # binary mask


class FABRFNet(nn.Module):
    def __init__(self, cfg: FABRFNetCfg):
        super().__init__()
        self.enc = Encoder(cfg.in_ch, cfg.base)

        # apply HWDM on deepest feature
        self.hwdm = HWDM(cfg.base * 8)
        self.brfm = BRFM(cfg.base * 8)

        # decode fused feature
        self.dec = Decoder(cfg.base)

        # heads
        self.head_mask = nn.Conv2d(cfg.base, cfg.out_ch, 1)
        self.head_boundary = nn.Conv2d(cfg.base * 8, cfg.out_ch, 1)  # auxiliary
        self.head_region = nn.Conv2d(cfg.base * 8, cfg.out_ch, 1)    # auxiliary

    def forward(self, x):
        f1, f2, f3, f4 = self.enc(x)
        region, boundary = self.hwdm(f4)
        fused, region_ref, boundary_ref = self.brfm(region, boundary)

        # decode (note: fused is at H/16,W/16 due to pooling + DWT; upsample f3/f2/f1 match decoder assumptions)
        # Align: bring fused back to same scale as f4 (H/16). DWT already halves => fused is H/32.
        fused = F.interpolate(fused, size=f4.shape[-2:], mode="bilinear", align_corners=False)

        x_dec = self.dec(fused, f3, f2, f1)
        mask = self.head_mask(x_dec)

        # aux outputs (optional)
        b = self.head_boundary(boundary_ref)
        r = self.head_region(region_ref)
        # upsample aux to input size
        b = F.interpolate(b, size=x.shape[-2:], mode="bilinear", align_corners=False)
        r = F.interpolate(r, size=x.shape[-2:], mode="bilinear", align_corners=False)
        mask = F.interpolate(mask, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return mask, b, r


if __name__ == "__main__":
    m = FABRFNet(FABRFNetCfg(in_ch=1, out_ch=1))
    x = torch.randn(2, 1, 256, 256)
    y, b, r = m(x)
    print(y.shape, b.shape, r.shape)

# hovertrans_model.py
# A runnable HoVer-Trans-style classifier (ROI-free BUS classification)
# Key idea: patch embedding + horizontal/vertical strip embeddings + HoVer block + transformer stages + conv inductive bias.
# Reference: HoVer-Trans repo and arXiv paper. :contentReference[oaicite:2]{index=2}

from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    def __init__(self, in_ch: int, embed_dim: int, patch: int = 4):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch, stride=patch)

    def forward(self, x):
        x = self.proj(x)  # (B,D,H',W')
        B, D, H, W = x.shape
        tok = x.flatten(2).transpose(1, 2)  # (B,N,D)
        return tok, (H, W)


class StripEmbed(nn.Module):
    """
    Horizontal strips: pool along width => tokens per row (inter-layer)
    Vertical strips: pool along height => tokens per col (intra-layer)
    """
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, feat_map, mode: str):
        # feat_map: (B, D, H, W)
        B, D, H, W = feat_map.shape
        if mode == "h":  # horizontal strips: (B,H,D)
            x = feat_map.mean(dim=-1).transpose(1, 2)  # (B,H,D)
        elif mode == "v":  # vertical strips: (B,W,D)
            x = feat_map.mean(dim=-2).transpose(1, 2)  # (B,W,D)
        else:
            raise ValueError("mode must be 'h' or 'v'")
        return self.proj(x)  # (B, H_or_W, out_dim)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class HoVerBlock(nn.Module):
    """
    A simplified HoVer block:
    - token stream (patch tokens)
    - horizontal strip tokens (rows)
    - vertical strip tokens (cols)
    Fuse them with cross-attention-like mixing (implemented as concat + MLP for simplicity/runnability).
    """
    def __init__(self, dim: int):
        super().__init__()
        self.mix = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, patch_tok, h_tok, v_tok):
        # patch_tok: (B,N,D)
        B, N, D = patch_tok.shape
        # summarize h/v to global vectors, then broadcast (keeps code simple)
        h_g = h_tok.mean(dim=1, keepdim=True).expand(B, N, D)
        v_g = v_tok.mean(dim=1, keepdim=True).expand(B, N, D)
        x = torch.cat([patch_tok, h_g, v_g], dim=-1)  # (B,N,3D)
        return patch_tok + self.mix(x)


class Stage(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int):
        super().__init__()
        self.blocks = nn.Sequential(*[TransformerBlock(dim, heads=heads) for _ in range(depth)])
        self.hover = HoVerBlock(dim)

    def forward(self, patch_tok, feat_map):
        # feat_map: (B,D,H,W) for strip embeddings
        B, D, H, W = feat_map.shape
        h_tok = feat_map.mean(dim=-1).transpose(1, 2)  # (B,H,D)
        v_tok = feat_map.mean(dim=-2).transpose(1, 2)  # (B,W,D)
        patch_tok = self.hover(patch_tok, h_tok, v_tok)
        patch_tok = self.blocks(patch_tok)
        return patch_tok


@dataclass
class HoVerTransCfg:
    in_ch: int = 1
    num_classes: int = 2
    embed_dim: int = 192
    patch: int = 4
    depths: tuple = (2, 2, 2)
    heads: tuple = (3, 6, 12)


class HoVerTrans(nn.Module):
    def __init__(self, cfg: HoVerTransCfg):
        super().__init__()
        self.cfg = cfg
        self.patch = PatchEmbed(cfg.in_ch, cfg.embed_dim, patch=cfg.patch)

        # conv inductive bias between stages (paper mentions conv to join adjacent stages) :contentReference[oaicite:3]{index=3}
        self.stage0 = Stage(cfg.embed_dim, cfg.depths[0], cfg.heads[0])
        self.conv01 = nn.Conv2d(cfg.embed_dim, cfg.embed_dim * 2, 1)

        self.stage1 = Stage(cfg.embed_dim * 2, cfg.depths[1], cfg.heads[1])
        self.conv12 = nn.Conv2d(cfg.embed_dim * 2, cfg.embed_dim * 4, 1)

        self.stage2 = Stage(cfg.embed_dim * 4, cfg.depths[2], cfg.heads[2])

        self.norm = nn.LayerNorm(cfg.embed_dim * 4)
        self.fc = nn.Linear(cfg.embed_dim * 4, cfg.num_classes)

    def forward(self, x):
        tok, (H, W) = self.patch(x)  # (B,N,D0)
        # build feature map for strip pooling
        feat = tok.transpose(1, 2).reshape(tok.size(0), -1, H, W)  # (B,D0,H,W)

        tok = self.stage0(tok, feat)

        feat = self.conv01(feat)
        feat = F.avg_pool2d(feat, 2, 2)
        H1, W1 = feat.shape[-2], feat.shape[-1]
        tok = feat.flatten(2).transpose(1, 2)  # (B,N1,D1)
        tok = self.stage1(tok, feat)

        feat = self.conv12(feat)
        feat = F.avg_pool2d(feat, 2, 2)
        tok = feat.flatten(2).transpose(1, 2)  # (B,N2,D2)
        tok = self.stage2(tok, feat)

        # global pooling over tokens
        tok = self.norm(tok)
        g = tok.mean(dim=1)
        return self.fc(g)


if __name__ == "__main__":
    m = HoVerTrans(HoVerTransCfg(in_ch=1, num_classes=2))
    x = torch.randn(2, 1, 256, 256)
    y = m(x)
    print(y.shape)
