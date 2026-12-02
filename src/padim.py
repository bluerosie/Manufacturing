"""PaDiM (Defard et al., 2020) 베이스라인.

정상 이미지에서 사전학습 ResNet18 의 패치 특징을 뽑고, 격자 위치마다 다변량 가우시안
(평균 mu, 공분산 Sigma)을 맞춤. 테스트 패치가 같은 위치의 가우시안에서 얼마나 먼지를
마할라노비스 거리로 재서 이상 맵으로 씀.

    특징      layer1(64ch, 64x64 -> 32x32 평균풀링) + layer2(128ch, 32x32)
              + layer3(256ch, 16x16 -> 32x32 업샘플) = 448ch 중 무작위 d 개
    가우시안   위치(32x32 = 1024)마다 mu (d,), Sigma (d, d) + eps*I
    맵        sqrt(마할라노비스^2) -> 256x256 bilinear -> 가우시안 블러(sigma=4)
    점수      맵 최댓값

원 논문은 64x64 격자를 쓰지만 카테고리 38개 x 64*64*d*d 공분산은 저장 용량이 너무 커서
32x32 로 줄임. 정밀도 행렬(Sigma^-1)을 float16 으로 저장함 (d=100 이면 카테고리당 약 20MB).

학습은 역전파 없이 통계만 내므로 CPU 로 돌아감.
"""

import json

import numpy as np

from .features.backbone import MEAN, STD, resnet
from .features.patches import blur, upsample
from .paths import ARTIFACTS

FOLDER = ARTIFACTS / "padim"
CHANNELS = 64 + 128 + 256       # ResNet18 layer1 + layer2 + layer3
GRID = 32

_NET = None


def device():
    """GPU 가 있으면 cuda, 없으면 cpu. 채점 환경에 GPU 가 없어도 그대로 돌아감."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _net():
    """ResNet18 은 무거우니 한 번만 만들어 모든 카테고리가 같이 씀."""
    global _NET
    if _NET is None:
        _NET = resnet().to(device()).requires_grad_(False)   # IG 는 입력 기울기만 필요함
    return _NET


def features_torch(x, idx_t):
    """(n, 3, 256, 256) [0, 1] 텐서 -> (n, d, 32, 32). 미분이 됨 (IG 가 입력까지 기울기를 흘림)."""
    import torch
    import torch.nn.functional as F

    net = _net()
    mean = torch.as_tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.as_tensor(STD, device=x.device).view(1, 3, 1, 1)
    x = (x - mean) / std
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    l1 = net.layer1(x)                       # (b, 64, 64, 64)
    l2 = net.layer2(l1)                      # (b, 128, 32, 32)
    l3 = net.layer3(l2)                      # (b, 256, 16, 16)
    return torch.cat([
        F.avg_pool2d(l1, 2),
        l2,
        F.interpolate(l3, size=(GRID, GRID), mode="bilinear", align_corners=False),
    ], dim=1)[:, idx_t]                      # (b, d, 32, 32)


def extract(images, idx, batch=64):
    """(n, 256, 256, 3) uint8 -> (n, 1024, d) float32 torch 텐서 (device() 위).

    idx 는 448 채널 중 고를 채널. 정규화도 GPU 에서 함.
    """
    import torch

    from .features.torch_maps import to_tensor

    dev = device()
    idx_t = torch.as_tensor(idx, dtype=torch.long, device=dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            f = features_torch(to_tensor(images[i:i + batch], dev), idx_t)
            out.append(f.flatten(2).permute(0, 2, 1))   # (b, 1024, d)
    return torch.cat(out)


class PaDiM:
    """위치별 다변량 가우시안.

    Args:
        d: 448 채널 중 무작위로 남길 채널 수. 원 논문 R18 은 100.
        eps: 공분산 대각에 더하는 정칙화 값.
        sigma: 맵 가우시안 블러 세기(px).
        seed: 채널 선택 시드.
        stats: None 이면 ResNet 특징만 씀 (베이스라인). () 이면 patch_stats 8개를,
            ("hsv", "lbp") 처럼 주면 색·질감 특징을 더해 위치마다 d + 8~26 차원 가우시안을 맞춤.
            patch_stats(cell=8) 도 32x32 격자라 위치가 그대로 맞음. train 기준으로 표준화함
            (eps 정칙화가 단위에 영향을 받아서, 값이 작은 색 특징이 묻히지 않게).
    """

    def __init__(self, d=100, eps=0.01, sigma=4.0, seed=0, stats=None):
        self.d, self.eps, self.sigma, self.seed = d, eps, sigma, seed
        self.stats = None if stats is None else tuple(stats)
        self.idx = np.sort(np.random.default_rng(seed).choice(CHANNELS, d, replace=False))
        self.threshold = None
        self._dev = None                                        # GPU 에 올린 mu, prec

    def _features(self, images, stats=None):
        """(n, P, d) 또는 stats 를 쓰면 (n, P, d + ds). stats 는 미리 계산한 값을 넘겨도 됨."""
        import torch

        f = extract(images, self.idx)
        if self.stats is None:
            return f
        from .patchcore import stats_patches

        s = stats_patches(images, self.stats) if stats is None else stats
        s = (torch.from_numpy(s).to(f.device) - torch.from_numpy(self.s_mu).to(f.device))             / torch.from_numpy(self.s_sd).to(f.device)
        return torch.cat([f, s], dim=2)

    def fit(self, images, chunk=256):
        import torch

        stats = None
        if self.stats is not None:
            from .patchcore import stats_patches

            stats = stats_patches(images, self.stats)
            flat = stats.reshape(-1, stats.shape[-1])
            self.s_mu = flat.mean(0).astype(np.float32)
            self.s_sd = (flat.std(0) + 1e-6).astype(np.float32)

        with torch.no_grad():
            f = self._features(images, stats)                    # (n, P, D) on device
            del stats
            n, D = f.shape[0], f.shape[2]
            mu = f.mean(0)                                       # (P, D)
            # 공분산은 float64 로 조금씩 쌓음. 한 번에 하면 GPU 메모리가 모자람
            cov = torch.zeros(f.shape[1], D, D, dtype=torch.float64, device=f.device)
            for i in range(0, n, chunk):
                c = (f[i:i + chunk] - mu).double()
                cov += torch.einsum("npi,npj->pij", c, c)
            cov = cov / (n - 1) + self.eps * torch.eye(D, dtype=cov.dtype, device=f.device)
            self.mu = mu.cpu().numpy().astype(np.float32)
            self.prec = torch.linalg.inv(cov).float().cpu().numpy()  # (P, d, d)
        self._dev = None
        return self

    def _params(self):
        import torch

        if self._dev is None:
            dev = device()
            self._dev = (torch.from_numpy(self.mu).to(dev),
                         torch.from_numpy(self.prec.astype(np.float32)).to(dev))
        return self._dev

    def score_map(self, images):
        import torch

        mu, prec = self._params()
        with torch.no_grad():
            diff = self._features(images) - mu                   # (n, P, D)
            m = torch.einsum("npi,pij,npj->np", diff, prec, diff)   # 마할라노비스^2
            grid = m.clamp_min(0).sqrt().reshape(-1, GRID, GRID).cpu().numpy()
        maps = upsample(grid, mode="bilinear")
        return blur(maps, self.sigma) if self.sigma else maps

    def score(self, images):
        m = self.score_map(images)
        return m.reshape(len(m), -1).max(axis=1)

    # ------------------------------------------------------------ GPU 해석용 (미분 가능)

    def score_map_torch(self, x):
        """(n, 3, 256, 256) [0, 1] 텐서 -> (n, 256, 256) 텐서. score_map 과 같은 값이고 미분이 됨.

        occlusion 은 이걸로 가린 이미지를 GPU 에서 바로 채점하고, IG 는 입력까지 기울기를 흘림.
        """
        import torch

        from .features.torch_maps import gaussian_blur, upsample

        if self.stats is not None:
            raise NotImplementedError("stats 특징은 numpy 로 계산해서 미분 경로가 없음")
        mu, prec = self._params()
        idx_t = torch.as_tensor(self.idx, dtype=torch.long, device=x.device)
        f = features_torch(x, idx_t).flatten(2).permute(0, 2, 1)       # (n, P, d)
        diff = f - mu
        m = torch.einsum("npi,pij,npj->np", diff, prec, diff)
        # sqrt 는 0 에서 기울기가 무한대라 아주 작은 값을 더함
        grid = (m.clamp_min(0) + 1e-8).sqrt().reshape(-1, GRID, GRID)
        return gaussian_blur(upsample(grid), self.sigma)

    def score_torch(self, x):
        """(n,) 이미지 점수 텐서 = 맵 최댓값 (score 와 같음)."""
        return self.score_map_torch(x).flatten(1).amax(1)

    # ------------------------------------------------------------ 저장과 불러오기

    def config(self):
        cfg = {"d": self.d, "eps": self.eps, "sigma": self.sigma, "seed": self.seed}
        if self.stats is not None:
            cfg["stats"] = list(self.stats)
        return cfg

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        extra = {} if self.stats is None else {"s_mu": self.s_mu, "s_sd": self.s_sd}
        np.savez(folder / "padim.npz", mu=self.mu.astype(np.float16),
                 prec=self.prec.astype(np.float16), idx=self.idx, **extra)
        (folder / "config.json").write_text(json.dumps(self.config()))

    @classmethod
    def load(cls, folder):
        cfg = json.loads((folder / "config.json").read_text())
        m = cls(**cfg)
        z = np.load(folder / "padim.npz")
        m.mu = z["mu"].astype(np.float32)
        m.prec = z["prec"].astype(np.float32)
        m.idx = z["idx"]
        if m.stats is not None:
            m.s_mu, m.s_sd = z["s_mu"], z["s_sd"]
        thr = folder / "threshold.json"
        if thr.exists():
            m.threshold = float(json.loads(thr.read_text())["threshold"])
        return m


def best_f1_threshold(scores, labels):
    """val 점수에서 F1 이 가장 높은 임계값. 같은 F1 이면 가운데 값을 씀."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    cand = np.unique(scores)
    best, best_thr = -1.0, float(cand[-1])
    for t in cand:
        p = scores >= t
        tp = int((p & (labels == 1)).sum())
        f1 = 2 * tp / (p.sum() + labels.sum()) if tp else 0.0
        if f1 > best + 1e-12:
            best, best_thr = f1, float(t)
    # 경계에 딱 붙이지 않도록 바로 아래 점수와의 중간을 씀
    below = cand[cand < best_thr]
    thr = (best_thr + below[-1]) / 2 if len(below) else best_thr
    return float(thr), float(best)


def calibrate(category, data=None, batch=64):
    """val 점수로 F1 최대 임계값을 정해 artifacts/padim/<category>/threshold.json 에 저장.

    val 은 임계값을 정하는 데만 쓰고 가우시안에는 넣지 않음 (README 규칙).
    """
    from .data import Dataset
    from .evaluate import infer

    folder = FOLDER / category
    model = PaDiM.load(folder)
    cat = Dataset(data, [category]).category(category)
    scores = np.concatenate([infer(model, x, batch)[1] for _, x in cat.batches(cat.val, batch)])
    thr, f1 = best_f1_threshold(scores, cat.val.is_anomaly.to_numpy())
    (folder / "threshold.json").write_text(json.dumps({"threshold": thr, "val_f1": f1}))
    return thr, f1


if __name__ == "__main__":
    # python -m src.padim [--data src/Dataset] [--categories agri_01 ...]
    #   학습된 PaDiM 마다 val 로 F1 최대 임계값을 정해 저장함
    import argparse

    from .data import Dataset

    ap = argparse.ArgumentParser(description="PaDiM 임계값 보정 (val F1 최대)")
    ap.add_argument("--data")
    ap.add_argument("--categories", nargs="+")
    args = ap.parse_args()
    for name in args.categories or Dataset(args.data).categories:
        thr, f1 = calibrate(name, args.data)
        print(f"  {name:20} threshold {thr:.3f}  val F1 {f1:.3f}", flush=True)
