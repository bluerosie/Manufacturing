"""정상 이미지에 가짜 결함을 합성함 (README 가 허용하는 방식). val 은 전혀 안 씀.

DRAEM (Zavrtanik et al., 2021) 방식을 외부 데이터 없이 씀.

    마스크    Perlin 노이즈를 문턱값으로 자른 얼룩. 물체(전경) 안으로 제한
    결함 내용  같은 카테고리의 다른 train 이미지를 강하게 변형한 것 (색 반전·채널 섞기·
              밝기·회전) 또는 이 이미지 자체를 조각내 섞은 것 (구조 결함)
    섞기      out = (1-m)*img + m*((1-b)*src + b*img),  b ~ U(0, 0.8)

    synth = Synthesizer(train_images, seed=0)
    x, m = synth(images)     # (n,256,256,3) uint8, (n,256,256) float32 0~1. 절반은 정상 그대로

나중에 SD 인페인팅으로 바꿀 때는 같은 (images) -> (x, m) 모양의 함수를 만들면 됨.
"""

import numpy as np

SIZE = 256


def perlin(shape, res, rng):
    """(h, w) Perlin 노이즈. res 는 각 축의 격자 수 (shape 를 나누어떨어지게)."""
    h, w = shape
    gy, gx = res
    angles = rng.uniform(0, 2 * np.pi, (gy + 1, gx + 1))
    grad = np.stack([np.cos(angles), np.sin(angles)], -1)
    ys, xs = np.linspace(0, gy, h, endpoint=False), np.linspace(0, gx, w, endpoint=False)
    yi, xi = ys.astype(int), xs.astype(int)
    yf, xf = (ys - yi)[:, None], (xs - xi)[None, :]

    def dot(dy, dx):
        g = grad[yi[:, None] + dy, xi[None, :] + dx]
        return g[..., 0] * (yf - dy) + g[..., 1] * (xf - dx)

    fade = lambda t: 6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3
    u, v = fade(xf), fade(yf)
    n0 = dot(0, 0) * (1 - u) + dot(0, 1) * u
    n1 = dot(1, 0) * (1 - u) + dot(1, 1) * u
    return np.sqrt(2) * (n0 * (1 - v) + n1 * v)


def foreground(img, thr=25):
    """물체 영역 (256,256) bool. 테두리 색에서 멀리 떨어진 픽셀.

    전체가 질감인 카테고리처럼 전경이 너무 작거나 크면 이미지 전체를 씀.
    """
    from scipy.ndimage import binary_dilation, binary_fill_holes

    x = img.astype(np.float32)
    border = np.concatenate([x[:8].reshape(-1, 3), x[-8:].reshape(-1, 3),
                             x[:, :8].reshape(-1, 3), x[:, -8:].reshape(-1, 3)])
    d = np.abs(x - np.median(border, 0)).max(-1)
    fg = binary_fill_holes(binary_dilation(d > thr, iterations=3))
    if not 0.05 < fg.mean() < 0.95:
        return np.ones(img.shape[:2], bool)
    return fg


class Synthesizer:
    def __init__(self, sources, p_anomaly=0.5, use_foreground=True, seed=0):
        self.sources = sources
        self.p, self.use_fg = p_anomaly, use_foreground
        self.rng = np.random.default_rng(seed)
        self._fg = {}

    def _mask(self, fg):
        r = self.rng
        for _ in range(10):
            sy, sx = 2 ** r.integers(0, 6), 2 ** r.integers(0, 6)
            n = perlin((SIZE, SIZE), (sy, sx), r)
            n = np.rot90(n, r.integers(4))
            m = (n > r.uniform(0.4, 0.6)) & fg
            if m.mean() > 0.002:
                return m
        return None

    def _source(self, img):
        r = self.rng
        if r.random() < 0.5:                       # 다른 정상 이미지를 변형
            s = self.sources[r.integers(len(self.sources))].copy()
            s = np.rot90(s, r.integers(4)).copy()
            ops = r.choice(6, size=3, replace=False)
            for op in ops:
                if op == 0:
                    s = 255 - s                                     # 색 반전
                elif op == 1:
                    s = s[..., r.permutation(3)]                    # 채널 섞기
                elif op == 2:
                    s = np.clip(s * r.uniform(0.3, 1.8), 0, 255)    # 밝기
                elif op == 3:
                    s = np.clip((s - 128) * r.uniform(0.3, 2.0) + 128, 0, 255)  # 대비
                elif op == 4:
                    t = r.uniform(32, 224)
                    s = np.where(s > t, 255 - s, s)                 # solarize
                else:
                    s = (s // 2 ** r.integers(3, 6)) * 2 ** r.integers(3, 6)  # posterize
            return s.astype(np.float32)
        # 구조 결함: 이미지 자체를 칸으로 잘라 섞음
        g = 8
        c = SIZE // g
        tiles = img.reshape(g, c, g, c, 3).transpose(0, 2, 1, 3, 4).reshape(g * g, c, c, 3)
        tiles = tiles[r.permutation(g * g)]
        tiles = np.stack([np.rot90(t, r.integers(4)) for t in tiles])
        return tiles.reshape(g, g, c, c, 3).transpose(0, 2, 1, 3, 4).reshape(SIZE, SIZE, 3).astype(np.float32)

    def one(self, img, key=None):
        if self.rng.random() >= self.p:
            return img, np.zeros(img.shape[:2], np.float32)
        if self.use_fg:
            if key is None or key not in self._fg:
                fg = foreground(img)
                if key is not None:
                    self._fg[key] = fg
            else:
                fg = self._fg[key]
        else:
            fg = np.ones(img.shape[:2], bool)
        m = self._mask(fg)
        if m is None:
            return img, np.zeros(img.shape[:2], np.float32)
        b = self.rng.uniform(0, 0.8)
        x = img.astype(np.float32)
        src = self._source(img)
        mm = m[..., None]
        out = np.where(mm, (1 - b) * src + b * x, x)
        return np.clip(out, 0, 255).astype(np.uint8), m.astype(np.float32)

    def __call__(self, images, keys=None):
        xs, ms = zip(*[self.one(im, None if keys is None else k)
                       for im, k in zip(images, keys if keys is not None else [None] * len(images))])
        return np.stack(xs), np.stack(ms)
