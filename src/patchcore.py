"""PatchCore (Roth et al., 2022). 팀원 코드 없이 example/sample_model.py 를 키워 만듦.

sample_model.py 는 칸마다 patch_stats(색·질감 8개)를 메모리뱅크에 모아 두고, 테스트 칸마다
가장 가까운 정상 칸까지의 거리를 점수로 씀. 2_modeling.ipynb 8장의 안내대로 이 특징을
ResNet 특징으로 바꾸고, 메모리뱅크를 coreset 으로 줄이면 PatchCore 가 됨.

    특징      ResNet18 layer2(128ch, 32x32) + layer3(256ch, 16x16 -> 32x32) = 384ch
              3x3 이웃 평균(locally aware patch). 칸 하나가 주변까지 담음
              + (선택) patch_stats 색·질감 특징 (features 설정 참고)
    메모리뱅크 정상 train 칸 전부 (카테고리당 약 100만 개) 에서 greedy coreset 으로 1만 개
    맵        칸마다 최근접 정상 칸까지의 거리 -> 256x256 bilinear -> 가우시안 블러(sigma=4)
    점수      맵 최댓값

PaDiM 과 달리 위치마다 따로 보지 않고 모든 위치의 정상 칸과 비교함. 그래서 물체의 위치나
방향이 제각각인 카테고리(커피콩 등)에서 유리할 수 있음.

특징 조합 (cnn, stats)

    cnn=True,  stats=None              원래 PatchCore
    cnn=False, stats=()                sample_model.py 와 같은 patch_stats 8개
    cnn=False, stats=("hsv", "lbp")    patch_stats + HSV 색 + LBP 질감 26개
    cnn=True,  stats=("hsv", "lbp")    ResNet 384 + 색·질감 26개

stats 는 train 기준으로 표준화한 뒤, cnn 과 같이 쓸 때는 블록 전체 분산이 cnn 블록의
stats_weight 배가 되도록 크기를 맞춤. 384 대 26 이라 그냥 붙이면 색·질감이 묻히고,
표준화만 하면 단위가 다른 두 블록이 거리에서 제멋대로 섞임.
"""

import json

import numpy as np

from .features.patches import blur, upsample
from .features.patches_torch import patch_stats_torch
from .padim import GRID, _net, device
from .paths import ARTIFACTS

FOLDER = ARTIFACTS / "patchcore"


def cnn_patches(images, agg=3, batch=64):
    """(n, 256, 256, 3) uint8 -> (n, 1024, 384) float32 torch 텐서 (device() 위).

    layer2 + layer3 를 32x32 로 맞춰 이어붙이고 agg x agg 이웃 평균을 냄.
    """
    import torch
    import torch.nn.functional as F

    from .features.backbone import MEAN, STD

    dev = device()
    net = _net()
    mean = torch.as_tensor(MEAN, device=dev)
    std = torch.as_tensor(STD, device=dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = torch.from_numpy(np.ascontiguousarray(images[i:i + batch])).to(dev)
            x = ((x.float() / 255.0 - mean) / std).permute(0, 3, 1, 2).contiguous()
            x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
            l2 = net.layer2(net.layer1(x))           # (b, 128, 32, 32)
            l3 = net.layer3(l2)                      # (b, 256, 16, 16)
            f = torch.cat([l2, F.interpolate(l3, size=(GRID, GRID), mode="bilinear",
                                             align_corners=False)], dim=1)
            if agg > 1:
                f = F.avg_pool2d(f, agg, stride=1, padding=agg // 2, count_include_pad=False)
            out.append(f.flatten(2).permute(0, 2, 1))   # (b, 1024, 384)
    return torch.cat(out)


def stats_patches(images, extra=()):
    """(n, 256, 256, 3) uint8 -> (n, 1024, d) float32 numpy. patch_stats 를 32x32 격자로.

    계산은 patch_stats 의 torch 판(GPU)으로 함. 값은 numpy 판과 같음.
    """
    f = patch_stats_torch(images, cell=256 // GRID, extra=extra)
    return f.reshape(len(f), GRID * GRID, -1).astype(np.float32)


def greedy_coreset(x, k, proj=128, candidates=200_000, seed=0):
    """x (N, d) 에서 k 개를 k-center greedy 로 고름. 고른 번호 (k,) 를 돌려줌.

    이미 고른 점들에서 가장 먼 점을 하나씩 더함. 정상 칸의 다양한 모양을 골고루 남김.
    속도 때문에
      - 무작위 사영으로 proj 차원에서 거리를 잼 (원 논문과 같음)
      - (선택) 후보를 무작위 candidates 개로 먼저 줄임. mech_04 에서 전부(0.825) 대비
        50만 개 0.815~0.819, 20만 개 0.769~0.794 로 떨어지고 시간 이득은 작아서 기본은 전부
      - 고른 번호를 GPU 에 둠. 한 번 고를 때마다 CPU 로 가져오면 그때마다 기다려서 느림
    """
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    pool = torch.arange(len(x))
    if candidates and len(x) > candidates:
        pool = torch.randperm(len(x), generator=g)[:candidates]
        x = x[pool.to(x.device)]
    if x.shape[1] > proj:
        w = torch.randn(x.shape[1], proj, generator=g).to(x.device, x.dtype) / proj ** 0.5
        x = x @ w
    n = len(x)
    k = min(k, n)
    picked = torch.empty(k, dtype=torch.long, device=x.device)
    cur = torch.randint(n, (1,), generator=g).to(x.device)[0]
    dist = torch.full((n,), float("inf"), device=x.device)
    for i in range(k):
        picked[i] = cur
        dist = torch.minimum(dist, ((x - x[cur]) ** 2).sum(1))
        cur = dist.argmax()
    return pool[picked.cpu()].numpy()


class PatchCore:
    """패치 메모리뱅크 + 최근접 이웃.

    Args:
        cnn: ResNet 특징을 쓸지.
        stats: None 이면 patch_stats 를 안 씀. () 이면 기본 8개, ("hsv", "lbp") 처럼 추가 가능.
        stats_weight: cnn 과 같이 쓸 때 stats 블록 분산 / cnn 블록 분산.
        agg: cnn 특징의 이웃 평균 크기. 1 이면 안 함.
        coreset: 메모리뱅크로 남길 비율.
        max_bank: 메모리뱅크 최대 크기.
        candidates: coreset 을 고를 후보 칸 수 (무작위). 0 이면 train 칸 전부.
        sigma: 맵 가우시안 블러 세기(px).
    """

    def __init__(self, cnn=True, stats=None, stats_weight=0.25, agg=3, coreset=0.01,
                 max_bank=20000, candidates=0, sigma=4.0, seed=0):
        if not cnn and stats is None:
            raise ValueError("cnn 과 stats 중 하나는 써야 함")
        self.cnn, self.stats, self.stats_weight = cnn, None if stats is None else tuple(stats), stats_weight
        self.agg, self.coreset, self.max_bank, self.sigma, self.seed = agg, coreset, max_bank, sigma, seed
        self.candidates = candidates
        self.threshold = None
        self._dev = None

    # ------------------------------------------------------------ 특징

    def _features(self, images, stats=None):
        """(n, 256, 256, 3) -> (n, 1024, D) torch 텐서. 표준화·크기 맞춤까지 함.

        stats 에 미리 계산한 stats_patches 결과를 넘기면 다시 계산하지 않음.
        """
        import torch

        parts = []
        if self.cnn:
            parts.append(cnn_patches(images, self.agg))
        if self.stats is not None:
            s = stats_patches(images, self.stats) if stats is None else stats
            s = torch.from_numpy(s).to(device())
            mu, scale = self._stats_norm()
            parts.append((s - mu) * scale)
        return torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]

    def _stats_norm(self):
        import torch

        dev = device()
        return (torch.from_numpy(self.s_mu).to(dev), torch.from_numpy(self.s_scale).to(dev))

    def fit(self, images):
        import torch

        stats = None
        if self.stats is not None:
            stats = stats_patches(images, self.stats)
            s = stats.reshape(-1, stats.shape[-1])
            self.s_mu = s.mean(0).astype(np.float32)
            sd = s.std(0) + 1e-6
            scale = 1.0 / sd
            if self.cnn:
                c = cnn_patches(images[:min(len(images), 200)], self.agg)
                cnn_var = float(c.reshape(-1, c.shape[-1]).var(0).sum())
                scale = scale * np.sqrt(self.stats_weight * cnn_var / s.shape[1])
                del c
            self.s_scale = scale.astype(np.float32)

        with torch.no_grad():
            f = self._features(images, stats)
            del stats
            f = f.reshape(-1, f.shape[-1])                       # (N, D)
            k = int(min(self.max_bank, max(1, round(len(f) * self.coreset))))
            idx = greedy_coreset(f, k, candidates=self.candidates, seed=self.seed)
            self.bank = f[torch.from_numpy(idx).to(f.device)].cpu().numpy().astype(np.float32)
        self._dev = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    # ------------------------------------------------------------ 점수

    def _bank(self):
        import torch

        if self._dev is None:
            self._dev = torch.from_numpy(self.bank).to(device())
        return self._dev

    def score_map(self, images, chunk=4096):
        import torch

        bank = self._bank()
        with torch.no_grad():
            f = self._features(images)
            n = f.shape[0]
            q = f.reshape(-1, f.shape[-1])
            d = torch.empty(len(q), device=q.device)
            for i in range(0, len(q), chunk):
                d[i:i + chunk] = torch.cdist(q[i:i + chunk], bank).min(1).values
            grid = d.reshape(n, GRID, GRID).cpu().numpy()
        maps = upsample(grid, mode="bilinear")
        return blur(maps, self.sigma) if self.sigma else maps

    def score(self, images):
        m = self.score_map(images)
        return m.reshape(len(m), -1).max(axis=1)

    # ------------------------------------------------------------ 저장과 불러오기

    def config(self):
        return {"cnn": self.cnn, "stats": None if self.stats is None else list(self.stats),
                "stats_weight": self.stats_weight, "agg": self.agg, "coreset": self.coreset,
                "max_bank": self.max_bank, "candidates": self.candidates, "sigma": self.sigma, "seed": self.seed}

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {"bank": self.bank.astype(np.float16)}
        if self.stats is not None:
            arrays.update(s_mu=self.s_mu, s_scale=self.s_scale)
        np.savez(folder / "patchcore.npz", **arrays)
        (folder / "config.json").write_text(json.dumps(self.config()))

    @classmethod
    def load(cls, folder):
        m = cls(**json.loads((folder / "config.json").read_text()))
        z = np.load(folder / "patchcore.npz")
        m.bank = z["bank"].astype(np.float32)
        if m.stats is not None:
            m.s_mu, m.s_scale = z["s_mu"], z["s_scale"]
        thr = folder / "threshold.json"
        if thr.exists():
            m.threshold = float(json.loads(thr.read_text())["threshold"])
        return m
