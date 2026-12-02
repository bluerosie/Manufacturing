"""patches.patch_stats 의 torch 판. 결과는 같고 GPU 에서 돌아 수십 배 빠름.

    patch_stats_torch(images, cell=8, extra=("hsv", "lbp"))   # numpy (n, 32, 32, d)

numpy 판(patches.py)이 정의이고, 이 파일은 같은 계산을 GPU 로 옮긴 것임.
둘이 같은지는 둘을 같은 이미지에 돌려 비교하면 됨 (차이 1e-5 이하).
"""

import numpy as np

from .patches import LBP_BINS


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _pool(x, cell):
    """(b, c, H, W) -> (b, c, H/cell, W/cell) 평균."""
    import torch.nn.functional as F

    return F.avg_pool2d(x, cell)


def _mean_std(x, cell):
    mean = _pool(x, cell)
    std = (_pool(x * x, cell) - mean * mean).clamp_min(0).sqrt()
    return [mean, std]


def _gradient(gray):
    """(b, H, W) -> (b, H, W). 가장자리 한 줄은 0 (numpy 판과 같음)."""
    import torch

    gy = torch.zeros_like(gray)
    gx = torch.zeros_like(gray)
    gy[:, 1:-1, :] = gray[:, 2:, :] - gray[:, :-2, :]
    gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
    return (gx * gx + gy * gy).sqrt()


def _hsv(x):
    """(b, 3, H, W) RGB -> (b, 4, H, W) [s·cos h, s·sin h, s, v]."""
    import torch

    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    v = x.max(dim=1).values
    c = v - x.min(dim=1).values
    s = torch.where(v > 1e-6, c / v.clamp_min(1e-6), torch.zeros_like(v))
    safe = c.clamp_min(1e-6)
    h = torch.where(v == r, torch.remainder((g - b) / safe, 6),
        torch.where(v == g, (b - r) / safe + 2, (r - g) / safe + 4)) / 6.0
    h = torch.where(c > 1e-6, h, torch.zeros_like(h)) * (2 * np.pi)
    return torch.stack([s * torch.cos(h), s * torch.sin(h), s, v], dim=1)


def _lbp(gray):
    """(b, H, W) -> (b, H, W) 회전 불변 uniform LBP 코드 0~9."""
    import torch
    import torch.nn.functional as F

    h, w = gray.shape[1:]
    p = F.pad(gray[:, None].float(), (1, 1, 1, 1), mode="replicate")[:, 0].to(gray.dtype)
    offs = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    bits = torch.stack([p[:, dy:dy + h, dx:dx + w] >= gray for dy, dx in offs], dim=-1)
    ones = bits.sum(-1)
    trans = (bits != torch.roll(bits, 1, dims=-1)).sum(-1)
    return torch.where(trans <= 2, ones, torch.full_like(ones, 9))


def patch_stats_torch(images, cell=8, extra=(), batch=64):
    """patches.patch_stats 와 같은 값. (n, 256, 256, 3) uint8 -> numpy (n, h, w, d) float32."""
    import torch

    extra = tuple(extra)
    unknown = set(extra) - {"hsv", "lbp"}
    if unknown:
        raise ValueError(f"extra 는 hsv / lbp 중에서: {sorted(unknown)}")
    dev = _device()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            raw = torch.from_numpy(np.ascontiguousarray(images[i:i + batch])).to(dev)
            x = (raw.float() / 255.0).permute(0, 3, 1, 2).contiguous()   # (b, 3, H, W)
            gray = x.mean(dim=1)
            parts = _mean_std(x, cell) + _mean_std(_gradient(gray)[:, None], cell)
            if "hsv" in extra:
                parts += _mean_std(_hsv(x), cell)
            if "lbp" in extra:
                codes = _lbp(raw.to(torch.int16).sum(dim=3))      # 정수 밝기 (numpy 판과 같음)
                onehot = torch.nn.functional.one_hot(codes.long(), LBP_BINS)
                parts.append(_pool(onehot.permute(0, 3, 1, 2).float(), cell))
            out.append(torch.cat(parts, dim=1).permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)
