"""GPU 에서 맵을 다루는 도구. patches.py 의 upsample / blur 와 같은 결과를 torch 로 냄.

    x = to_tensor(images)              (n, 256, 256, 3) uint8 -> (n, 3, 256, 256) [0, 1] (device 위)
    m = upsample(grid)                 (n, h, w) -> (n, 256, 256) bilinear
    m = gaussian_blur(m, sigma=4)      scipy.ndimage.gaussian_filter 와 같은 가장자리 처리

미분이 되므로 Integrated Gradients 처럼 입력까지 기울기를 흘려야 할 때 씀.
"""

import numpy as np


def device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(images, dev=None):
    """(n, H, W, 3) uint8 numpy -> (n, 3, H, W) float32 [0, 1] 텐서."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(images)).to(dev or device())
    return x.float().div_(255.0).permute(0, 3, 1, 2).contiguous()


def _kernel(sigma, truncate=4.0, dev=None):
    import torch

    r = int(truncate * sigma + 0.5)                       # scipy 와 같은 반경
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=dev)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum(), r


def _sym_pad(x, r, dim):
    """scipy 'reflect' (d c b a | a b c d) 와 같은 대칭 패딩."""
    import torch

    n = x.shape[dim]
    if r > n:
        raise ValueError(f"블러 반경 {r} 이 길이 {n} 보다 큼")
    head = x.narrow(dim, 0, r).flip(dim)
    tail = x.narrow(dim, n - r, r).flip(dim)
    return torch.cat([head, x, tail], dim=dim)


def gaussian_blur(x, sigma):
    """(..., H, W) 텐서에 분리형 가우시안 블러. sigma 가 0 이면 그대로."""
    import torch.nn.functional as F

    if not sigma:
        return x
    k, r = _kernel(sigma, dev=x.device)
    shape = x.shape
    y = x.reshape(-1, 1, shape[-2], shape[-1])
    y = F.conv2d(_sym_pad(y, r, 3), k.view(1, 1, 1, -1))
    y = F.conv2d(_sym_pad(y, r, 2), k.view(1, 1, -1, 1))
    return y.reshape(shape)


def upsample(grid, size=256):
    """(n, h, w) 텐서 -> (n, size, size) bilinear. patches.upsample(mode='bilinear') 와 같음."""
    import torch.nn.functional as F

    return F.interpolate(grid[:, None], size=(size, size), mode="bilinear",
                         align_corners=False)[:, 0]
