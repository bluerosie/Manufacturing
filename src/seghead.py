"""합성 결함으로 학습하는 분할 헤드.

고정한 ResNet18 layer2+3 특징 (PatchCore 와 같은 384ch, 32x32) 위에 작은 conv 헤드를 올리고
src/synth.py 가 만든 (가짜 불량, 마스크) 로 칸마다 결함 확률을 배움. 정상 이미지만 씀.

    head = SegHead().fit(train_images)
    maps = head.score_map(images)      # (n, 256, 256)  0~1
"""

import numpy as np

from .features.patches import blur, upsample
from .padim import GRID, device
from .patchcore import cnn_patches
from .synth import Synthesizer


def _head(c_in=384):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(c_in, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        nn.Conv2d(64, 1, 1))


class SegHead:
    def __init__(self, epochs=10, batch=32, lr=1e-3, sigma=4.0, use_foreground=True, seed=0,
                 synth=None):
        self.epochs, self.batch, self.lr, self.sigma = epochs, batch, lr, sigma
        self.use_fg, self.seed, self.synth = use_foreground, seed, synth
        self.net = None

    def _feats(self, images):
        f = cnn_patches(images, agg=3)                       # (n, 1024, 384)
        return f.permute(0, 2, 1).reshape(len(images), -1, GRID, GRID)

    def fit(self, images, log=print):
        import torch
        import torch.nn.functional as F

        torch.manual_seed(self.seed)
        dev = device()
        synth = self.synth or Synthesizer(images, use_foreground=self.use_fg, seed=self.seed)
        self.net = _head().to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        steps = self.epochs * int(np.ceil(len(images) / self.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps)
        rng = np.random.default_rng(self.seed)
        for ep in range(self.epochs):
            self.net.train()
            order = rng.permutation(len(images))
            total, n = 0.0, 0
            for i in range(0, len(order), self.batch):
                idx = order[i:i + self.batch]
                x, m = synth(images[idx], keys=idx)
                f = self._feats(x)
                t = torch.from_numpy(m).to(dev)[:, None]
                t = F.adaptive_avg_pool2d(t, GRID)           # 칸 안 결함 비율 (soft target)
                logit = self.net(f)
                p = torch.sigmoid(logit)
                bce = F.binary_cross_entropy_with_logits(logit, t, pos_weight=torch.tensor(4.0, device=dev))
                dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
                loss = bce + dice
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total, n = total + loss.item() * len(idx), n + len(idx)
            log(f"    seghead epoch {ep + 1}/{self.epochs} loss {total / n:.4f}")
        self.net.eval()
        return self

    def score_map(self, images, batch=64):
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(images), batch):
                p = torch.sigmoid(self.net(self._feats(images[i:i + batch])))[:, 0]
                out.append(p.cpu().numpy())
        maps = upsample(np.concatenate(out), mode="bilinear")
        return blur(maps, self.sigma) if self.sigma else maps

    def score(self, images):
        m = self.score_map(images)
        return m.reshape(len(m), -1).max(axis=1)


class Ensemble:
    """맵 여러 개를 train 에서 떼어 둔 정상 이미지 기준으로 표준화해 더함 (val 안 씀)."""

    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights or [1.0] * len(models)

    def calibrate(self, normal_images):
        self.stats = []
        for m in self.models:
            s = m.score_map(normal_images)
            self.stats.append((float(s.mean()), float(s.std() + 1e-8)))
        return self

    def score_map(self, images):
        total = 0
        for m, w, (mu, sd) in zip(self.models, self.weights, self.stats):
            total = total + w * (m.score_map(images) - mu) / sd
        return total

    def score(self, images):
        m = self.score_map(images)
        return m.reshape(len(m), -1).max(axis=1)
