"""격자 단위 특징과 맵 되돌리기. numpy 만 씀.

    pool(x, k)              (n, H, W, c) -> (n, H/k, W/k, c) 평균 풀링
    patch_stats(images)     (n, 256, 256, 3) -> (n, 32, 32, 8) 칸마다 색·질감
                            extra=("hsv", "lbp") 로 HSV 색, LBP 질감을 더 붙임 (d = 26)
    upsample(grid)          (n, h, w) -> (n, 256, 256) 원본 해상도로
    blur(maps, sigma)       맵을 부드럽게

이상 맵은 격자 칸마다 점수를 매긴 뒤 원본 해상도로 되돌려 만듦.
공간 축을 유지하는 것이 핵심임. 전역 평균으로 뭉개면 위치 정보가 사라짐.
"""

import numpy as np


def pool(x, k):
    """(n, H, W, c) -> (n, H/k, W/k, c). k 칸씩 묶어 평균."""
    n, h, w, c = x.shape
    return x.reshape(n, h // k, k, w // k, k, c).mean(axis=(2, 4))


def gradient(gray):
    """(n, H, W) 밝기의 그래디언트 크기. 균열·스크래치는 대개 경계로 드러남."""
    gy = np.zeros_like(gray)
    gx = np.zeros_like(gray)
    gy[:, 1:-1, :] = gray[:, 2:, :] - gray[:, :-2, :]
    gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
    return np.sqrt(gx ** 2 + gy ** 2)


def _mean_std(x, cell):
    """(n, H, W, c) -> 칸마다 평균 (n, h, w, c) 과 표준편차 (n, h, w, c)."""
    mean = pool(x, cell)
    std = np.sqrt(np.maximum(pool(x ** 2, cell) - mean ** 2, 0))
    return mean, std


def hsv(x):
    """(n, H, W, 3) RGB [0, 1] -> (n, H, W, 4) [s·cos h, s·sin h, s, v].

    색상 h 는 0 과 1 이 같은 빨강인 원형 값이라 그대로 평균하면 깨짐.
    그래서 채도 s 를 반지름으로 한 (cos, sin) 좌표로 바꿈. 무채색(s≈0)은 원점에 모임.
    """
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    v = x.max(axis=-1)
    c = v - x.min(axis=-1)
    s = np.where(v > 1e-6, c / np.maximum(v, 1e-6), 0)
    safe = np.maximum(c, 1e-6)
    h = np.where(v == r, ((g - b) / safe) % 6,
        np.where(v == g, (b - r) / safe + 2, (r - g) / safe + 4)) / 6.0
    h = np.where(c > 1e-6, h, 0) * 2 * np.pi
    return np.stack([s * np.cos(h), s * np.sin(h), s, v], axis=-1).astype(np.float32)


LBP_BINS = 10


def lbp(gray):
    """(n, H, W) 밝기 -> (n, H, W) 회전 불변 uniform LBP 코드 (0~9).

    픽셀마다 이웃 8개가 가운데보다 밝은지(1) 어두운지(0)를 둘러 봄.
    0/1 이 바뀌는 횟수가 2 이하면 무늬가 단순한 것(점, 모서리, 선 끝)이라 1 의 개수(0~8)를,
    아니면 복잡한 잡무늬라 9 를 줌. 질감·표면 거칠기를 색과 상관없이 잼.
    """
    p = np.pad(gray, ((0, 0), (1, 1), (1, 1)), mode="edge")
    h, w = gray.shape[1:]
    offs = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]   # 시계 방향
    bits = np.stack([p[:, dy:dy + h, dx:dx + w] >= gray for dy, dx in offs], axis=-1)
    ones = bits.sum(-1)
    trans = (bits != np.roll(bits, 1, axis=-1)).sum(-1)
    return np.where(trans <= 2, ones, 9).astype(np.int8)


def patch_stats(images, cell=8, extra=(), batch=64):
    """칸마다 색과 질감을 잼. (n, 256, 256, 3) uint8 -> (n, 256/cell, 256/cell, d).

    기본 8개 (d = 8)

        0~2   RGB 평균          얼룩, 변색, 곰팡이
        3~5   RGB 표준편차      칸 안의 얼룩덜룩함
        6     그래디언트 평균    균열, 스크래치의 경계
        7     그래디언트 표준편차

    extra 에 넣으면 뒤에 이어붙임

        "hsv"   8개   [s·cos h, s·sin h, s, v] 의 평균과 표준편차. 밝기와 색을 나눠 봄.
                      "물체 전체가 조금 어두워짐", 변색처럼 RGB 로는 흐린 변화
        "lbp"  10개   칸 안의 LBP 코드 비율 (히스토그램). 표면 무늬, 거칠기

    cell 이 작을수록 작은 결함을 잡지만 잡음도 늘어남.
    """
    extra = tuple(extra)
    unknown = set(extra) - {"hsv", "lbp"}
    if unknown:
        raise ValueError(f"extra 는 hsv / lbp 중에서: {sorted(unknown)}")
    if len(images) > batch:      # 큰 배열을 한 번에 float 로 바꾸면 메모리가 모자람
        return np.concatenate([patch_stats(images[i:i + batch], cell, extra, batch)
                               for i in range(0, len(images), batch)])

    x = np.asarray(images, dtype=np.float32) / 255.0
    gray = x.mean(axis=3)
    grad = gradient(gray)[..., None]

    mean, std = _mean_std(x, cell)
    g_mean, g_std = _mean_std(grad, cell)
    out = [mean, std, g_mean, g_std]
    if "hsv" in extra:
        out += list(_mean_std(hsv(x), cell))
    if "lbp" in extra:
        # 밝기 비교는 정수(R+G+B)로 함. float 평균은 계산 순서에 따라 같은 값이 미세하게 달라져
        # 평평한 곳에서 >= 판정이 흔들림
        codes = lbp(np.asarray(images, dtype=np.int16).sum(axis=3))
        onehot = (codes[..., None] == np.arange(LBP_BINS)).astype(np.float32)
        out.append(pool(onehot, cell))
    return np.concatenate(out, axis=3)


def stats_dim(extra=()):
    """patch_stats 가 돌려주는 특징 수."""
    return 8 + 8 * ("hsv" in extra) + LBP_BINS * ("lbp" in extra)


def upsample(grid, size=256, mode="nearest"):
    """(n, h, w) 격자 점수 -> (n, size, size) 맵.

    nearest 는 칸을 그대로 펼침. 경계가 또렷해 작은 결함 위치가 잘 맞음.
    bilinear 는 부드럽지만 경계가 흐려짐. 둘 다 써 보고 AUPRO 로 비교할 것.
    """
    grid = np.asarray(grid, dtype=np.float32)
    n, h, w = grid.shape
    if size % h or size % w:
        raise ValueError(f"격자 {h}x{w} 를 {size} 로 정확히 되돌릴 수 없음")
    if mode == "nearest":
        return np.repeat(np.repeat(grid, size // h, axis=1), size // w, axis=2)
    if mode == "bilinear":
        import torch
        import torch.nn.functional as F

        t = torch.from_numpy(grid)[:, None]
        return F.interpolate(t, size=(size, size), mode="bilinear",
                             align_corners=False)[:, 0].numpy()
    raise ValueError(f"mode 는 nearest / bilinear 중 하나: {mode}")


def blur(maps, sigma=4):
    """(n, H, W) 맵에 가우시안 블러. 칸 하나짜리 잡음을 줄임."""
    from scipy.ndimage import gaussian_filter

    maps = np.asarray(maps, dtype=np.float32)
    return np.stack([gaussian_filter(m, sigma) for m in maps])
