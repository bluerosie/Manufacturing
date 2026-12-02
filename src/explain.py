"""해석을 만들고 검증하는 도구.

    show(image, mask, heatmap)            원본 / 정답 / 맵을 나란히
    occlusion(model, image, fill)         가려 가며 점수 변화를 재는 사후 해석 (perturbation)
    integrated_gradients(model, image)    기준 이미지에서 원본까지 기울기를 적분 (gradient)
    deletion(model, image, heatmap)       맵이 높은 픽셀부터 지울 때 점수가 얼마나 빨리 떨어지나
    agreement(heatmap, mask)              맵이 결함 위치를 짚었는지 (iou 등)
    nearest_normal(feat_fn, image, train) 가장 비슷한 정상 이미지

어떤 해석을 쓰든 정답 마스크와 대조해야 함. 그럴듯해 보이는 설명과
실제로 맞는 설명은 다름.

GPU 경로: model 에 score_torch((n, 3, 256, 256) [0, 1] 텐서 -> (n,) 텐서) 가 있으면
가린 이미지를 GPU 에서 만들어 바로 채점함 (예: WinCLIP). IG 와 deletion 은 이 경로가 필요함.
score_torch 가 없는 모델은 occlusion 만 numpy 경로로 돌아감.
"""

import numpy as np

from .metrics import localization_agreement as agreement


def show(image, mask=None, heatmap=None, title=None, ax=None):
    """원본, 정답 마스크, 이상 맵을 한 줄에 그림."""
    import matplotlib.pyplot as plt

    panels = [("원본", image, None)]
    if mask is not None:
        panels.append((f"정답 ({mask.mean() * 100:.1f}%)", mask, "gray"))
    if heatmap is not None:
        name = "이상 맵"
        if mask is not None and mask.any():
            name += f" (IoU {agreement(heatmap, mask)['iou']:.2f})"
        panels.append((name, heatmap, "inferno"))

    if ax is None:
        _, ax = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.6))
    for a, (name, img, cmap) in zip(np.atleast_1d(ax), panels):
        if cmap == "inferno":
            a.imshow(image)
            a.imshow(img, cmap=cmap, alpha=0.55)
        else:
            a.imshow(img, cmap=cmap)
        a.set_title(name, fontsize=10)
        a.axis("off")
    if title:
        plt.suptitle(title, fontsize=11)
    plt.tight_layout()
    return ax


def _fill_tensor(x, fill):
    """(1, 3, H, W) 텐서의 채우기 이미지. blur 는 sigma 8 (scipy 판과 같음).

    fill 에 (H, W, 3) uint8 이미지를 주면 그 이미지로 채움 (예: 가장 비슷한 정상 이미지로
    "고쳐 넣기". blur 자체가 이상으로 보이는 모델에서 deletion 을 잴 때 씀).
    """
    import torch

    from .features.torch_maps import gaussian_blur, to_tensor

    if isinstance(fill, np.ndarray):
        return to_tensor(fill[None], x.device)
    if fill == "blur":
        return gaussian_blur(x, 8)
    if fill == "mean":
        return x.mean(dim=(2, 3), keepdim=True).expand_as(x)
    if fill == "black":
        return torch.zeros_like(x)
    raise ValueError(f"fill 은 blur / mean / black 중 하나: {fill}")


def _torch_score(model):
    fn = getattr(model, "score_torch", None)
    if fn is None:
        raise TypeError(f"{type(model).__name__} 에 score_torch 가 없음 (GPU 해석 불가)")
    return fn


def occlusion(model, image, patch=32, stride=16, fill="blur", batch=32):
    """패치를 가려 가며 점수가 얼마나 떨어지는지 잼. (256, 256) 맵을 돌려줌.

    가렸을 때 점수가 크게 떨어지는 자리가 이상 판정을 만들던 곳임. 모델 내부를
    보지 않아 어떤 모델에나 붙음. 이미지 한 장에 수백 번 추론하니 소수에만 쓸 것.

    가린 자리를 무엇으로 채우느냐가 결과를 바꿈. 평균색으로 채우면 검은 배경 위의 회색 칸
    자체가 새 이상이 되어 점수를 올리기도 함. 그래서 기본은 흐린 사본으로 채움.
    보고서에는 어떤 채우기를 썼는지 적을 것.

    Args:
        model: score_torch 가 있는 모델이면 GPU 에서 가리고 채점함 (예: WinCLIP).
            아니면 (n, 256, 256, 3) -> (n,) numpy 점수 함수로 봄 (예전 방식, model.score).
        fill: "blur" (흐린 사본, 기본) / "mean" (이미지 평균색) / "black".
        batch: GPU 경로에서 한 번에 채점할 가린 이미지 수.
    """
    if hasattr(model, "score_torch"):
        return _occlusion_torch(model, image, patch, stride, fill, batch)

    from scipy.ndimage import gaussian_filter

    score_fn = model
    h, w = image.shape[:2]
    base = float(score_fn(image[None])[0])
    if fill == "blur":
        filler = gaussian_filter(image.astype(np.float32), sigma=(8, 8, 0)).astype(image.dtype)
    elif fill == "mean":
        filler = np.broadcast_to(image.mean(axis=(0, 1)).astype(image.dtype), image.shape)
    elif fill == "black":
        filler = np.zeros_like(image)
    else:
        raise ValueError(f"fill 은 blur / mean / black 중 하나: {fill}")

    batch, coords = [], []
    for y in range(0, h - patch + 1, stride):
        for x in range(0, w - patch + 1, stride):
            occluded = image.copy()
            occluded[y:y + patch, x:x + patch] = filler[y:y + patch, x:x + patch]
            batch.append(occluded)
            coords.append((y, x))

    scores = np.asarray(score_fn(np.stack(batch)), dtype=float)
    total, count = np.zeros((h, w)), np.zeros((h, w))
    for (y, x), s in zip(coords, scores):
        total[y:y + patch, x:x + patch] += base - s
        count[y:y + patch, x:x + patch] += 1
    return total / np.maximum(count, 1)


def _occlusion_torch(model, image, patch, stride, fill, batch):
    """occlusion 의 GPU 판. 가린 이미지 만들기, 채점, 맵 쌓기를 모두 GPU 에서 함."""
    import torch

    from .features.torch_maps import to_tensor

    fn = _torch_score(model)
    x = to_tensor(image[None])                                   # (1, 3, H, W)
    filler = _fill_tensor(x, fill)
    h, w = x.shape[2:]
    ys = torch.arange(0, h - patch + 1, stride, device=x.device)
    xs = torch.arange(0, w - patch + 1, stride, device=x.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    yy, xx = yy.flatten(), xx.flatten()                          # 가릴 자리 K 개

    r = torch.arange(h, device=x.device)
    c = torch.arange(w, device=x.device)
    total = torch.zeros(h, w, device=x.device)
    count = torch.zeros(h, w, device=x.device)
    with torch.no_grad():
        base = fn(x)[0]
        for i in range(0, len(yy), batch):
            y0, x0 = yy[i:i + batch, None], xx[i:i + batch, None]
            my = ((r >= y0) & (r < y0 + patch)).float()           # (b, H)
            mx = ((c >= x0) & (c < x0 + patch)).float()           # (b, W)
            m = my[:, :, None] * mx[:, None, :]                   # (b, H, W) 가린 자리 1
            occluded = x * (1 - m[:, None]) + filler * m[:, None]
            drop = base - fn(occluded)                            # (b,)
            total += (drop[:, None, None] * m).sum(0)
            count += m.sum(0)
    return (total / count.clamp_min(1)).cpu().numpy()


def integrated_gradients(model, image, baseline="blur", steps=32, batch=None, smooth=0,
                         return_delta=False):
    """Integrated Gradients (Sundararajan et al., 2017). (256, 256) 부호 있는 맵을 돌려줌.

    기준 이미지 b 에서 원본 x 까지 직선 위 steps 점에서 점수의 입력 기울기를 평균 내고
    (x - b) 를 곱함. 양수는 그 픽셀이 점수를 올린 쪽(= 이상 근거). 색 채널은 더함.

    기준 이미지가 결과를 정함. 검은 이미지를 쓰면 "검은 배경과 다른 곳 전부"가 근거가 되어
    물체 윤곽이 뜸. 그래서 occlusion 의 blur 채우기와 같은 흐린 사본을 기본으로 씀
    (= "흐리면 사라지는 무늬 중 무엇이 점수를 올렸나").

    Args:
        model: score_torch 가 있는 모델 (예: WinCLIP).
        baseline: "blur" / "mean" / "black".
        steps: 적분 구간 수 (중점 리만 합). 32~64 면 delta 가 작아짐.
        batch: 한 번에 같이 미분할 step 수. 생략하면 model.ig_batch, 없으면 8.
        smooth: 맵을 보기 좋게 가우시안으로 펴는 세기(px). 0 이면 원래 값.
        return_delta: True 면 (맵, delta). delta = 맵 합 - (f(x) - f(b)).
            완전성 공리상 0 에 가까워야 함. 크면 steps 를 늘릴 것.
    """
    import torch

    from .features.torch_maps import gaussian_blur, to_tensor

    fn = _torch_score(model)
    batch = batch or getattr(model, "ig_batch", 8)
    x = to_tensor(image[None])
    b = _fill_tensor(x, baseline)
    alphas = (torch.arange(steps, device=x.device, dtype=torch.float32) + 0.5) / steps

    grad_sum = torch.zeros_like(x)
    for i in range(0, steps, batch):
        a = alphas[i:i + batch].view(-1, 1, 1, 1)
        xs = (b + a * (x - b)).detach().requires_grad_(True)
        (g,) = torch.autograd.grad(fn(xs).sum(), xs)
        grad_sum += g.sum(0, keepdim=True)
    attr = ((x - b) * grad_sum / steps)[0].sum(0)                   # (H, W)
    out = gaussian_blur(attr, smooth) if smooth else attr

    if not return_delta:
        return out.detach().cpu().numpy()
    with torch.no_grad():
        delta = float(attr.sum() - (fn(x)[0] - fn(b)[0]))
    return out.detach().cpu().numpy(), delta


def deletion(model, image, heatmap, steps=20, fill="blur", batch=16, max_frac=1.0):
    """맵 값이 높은 픽셀부터 채우기로 지워 가며 점수를 잼. 해석이 모델에 충실한지 재는 잣대.

    맵이 정말 판정의 근거를 짚었다면 앞쪽 몇 % 만 지워도 점수가 빨리 떨어짐.
    맵끼리 비교할 때는 같은 모델·같은 채우기로 잴 것.

    끝까지(100%) 지우면 이미지가 조각보가 되어 그 자체가 이상으로 보임. 결함 크기쯤인
    max_frac=0.1 까지만 보는 게 이상 탐지 모델에는 더 맞음.

    Returns:
        fractions (steps+1,), scores (steps+1,) (원본 점수를 뺀 값. 첫 값은 0),
        auc (0~max_frac 구간 평균 점수 변화. 작을수록(더 음수일수록) 충실).
        점수가 음수일 수도 있어서(WinCLIP znorm) 나누지 않고 뺌.
    """
    import torch

    from .features.torch_maps import to_tensor

    fn = _torch_score(model)
    x = to_tensor(image[None])
    filler = _fill_tensor(x, fill)
    h, w = x.shape[2:]
    order = torch.argsort(torch.as_tensor(np.asarray(heatmap, np.float32).ravel(),
                                          device=x.device), descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=x.device)
    rank = rank.view(1, 1, h, w)
    fr = torch.linspace(0, max_frac, steps + 1, device=x.device)
    with torch.no_grad():
        s = []
        for i in range(0, len(fr), batch):
            m = (rank < (fr[i:i + batch] * h * w).view(-1, 1, 1, 1)).float()
            s.append(fn(x * (1 - m) + filler * m))
        s = torch.cat(s)
    s = (s - s[0]).cpu().numpy()
    f = fr.cpu().numpy()
    return f, s, float(np.trapezoid(s, f) / max_frac)


def nearest_normal(feat_fn, image, train_images, k=1):
    """학습셋에서 가장 비슷한 정상 이미지의 순번 k 개.

    "이건 정상 중 이것과 가장 닮았는데 여기가 다르다"는 식으로 나란히 보여 줄 때 씀.

    Args:
        feat_fn: (n, 256, 256, 3) -> (n, ...) 특징 함수. 전역 비교라 뭉개도 됨.
    """
    q = np.asarray(feat_fn(image[None]), dtype=np.float32).reshape(1, -1)
    bank = np.asarray(feat_fn(train_images), dtype=np.float32).reshape(len(train_images), -1)
    d = ((bank - q) ** 2).sum(axis=1)
    return np.argsort(d)[:k]
