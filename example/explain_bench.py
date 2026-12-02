"""해석 기법 점수 비교: 모델 맵 / occlusion / Integrated Gradients (+ 무작위 맵 바닥선). GPU 사용.

    uv run python example/explain_bench.py --data src/Dataset                 # 전체 카테고리
    uv run python example/explain_bench.py --data src/Dataset --categories med_04 --n 5

explain_compare.py 는 "잘 짚음 / 엉뚱한 곳" 처럼 골라 뽑은 사례라 평균을 내면 치우침.
여기서는 카테고리마다 결함 마스크가 있는 val 불량 이미지 n 장을 무작위(seed 0)로 뽑아
모든 모델·기법에 같은 이미지를 씀.

지표 (이미지마다 재서 평균)
    iou / hit_rate / mask_coverage   맵 상위 5% 와 정답 결함의 겹침 (metrics.localization_agreement)
    deletion                         맵이 높은 픽셀부터 blur 로 지울 때 점수 곡선 넓이 (작을수록 충실)
    del_normal                       맵이 높은 픽셀부터 가장 비슷한 정상(train) 이미지 픽셀로 바꿀 때
                                     0~10% 구간의 평균 점수 변화 (원본 = 0). 작을수록(음수일수록)
                                     맵이 판정 근거를 짚음
    del_blur                         같은데 blur 로 지움. WinCLIP 은 흐림 자체를 이상으로 봐서
                                     점수가 오르기도 함. 참고용
    sec                              기법 하나를 이미지 한 장에 쓰는 데 걸린 시간
끝까지(100%) 지우면 이미지가 조각보가 되어 그 자체로 이상해 보이므로 결함 크기쯤인 10% 까지만 봄.
무작위 맵(random)은 바닥선. 기법 맵과 같게 덩어리 진 모양(sigma 8 로 편 잡음)으로 만듦.
이것보다 못하면 그 해석은 의미가 없음.
IG 는 양수(점수를 올린 쪽)만 겹침에 씀.

모델: WinCLIP+ 는 artifacts/winclip/<category>/ (python -m src.winclip 로 저장).
이 저장소에서는 --models padim winclip 으로 PaDiM 도 같이 잴 수 있음

결과: artifacts/explain_bench/results.csv (이미지별), summary.csv (모델 x 기법)
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import Dataset  # noqa: E402
from src.explain import agreement, deletion, integrated_gradients, occlusion  # noqa: E402
from src.paths import ARTIFACTS  # noqa: E402

OUT = ARTIFACTS / "explain_bench"


def _sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_padim(name):
    """PaDiM 은 이 저장소에만 있음 (WinCLIP 인계 패키지에는 없음)."""
    try:
        from src.model import load_model
    except ImportError as e:
        raise SystemExit("PaDiM 코드가 없음. --models winclip 으로 돌릴 것") from e
    return load_model(name)


def load(kind, name):
    if kind == "padim":
        return load_padim(name)
    from src.winclip import FOLDER, WinCLIP

    folder = FOLDER / name
    if not (folder / "config.json").exists():
        raise FileNotFoundError(f"{folder} 가 없음. python -m src.winclip --categories {name} 먼저")
    return WinCLIP.load(folder)


def bench_image(model, image, mask, rng):
    """기법별 (맵, 걸린 시간). 맵은 '클수록 근거' 방향."""
    out = {}
    t = time.time()
    out["map"] = (model.score_map(image[None])[0], time.time() - t)
    t = time.time()
    occ = occlusion(model, image)
    _sync()
    out["occlusion"] = (occ, time.time() - t)
    t = time.time()
    ig = integrated_gradients(model, image, smooth=2)
    _sync()
    out["ig"] = (np.maximum(ig, 0), time.time() - t)
    from scipy.ndimage import gaussian_filter

    out["random"] = (gaussian_filter(rng.random(mask.shape).astype(np.float32), 8), 0.0)
    return out


def nearest_normal_pixels(images, train, size=64):
    """이미지마다 픽셀(64x64 축소)이 가장 가까운 train 정상 이미지."""
    import torch
    import torch.nn.functional as F

    from src.features.torch_maps import to_tensor

    def small(x):
        return torch.cat([F.adaptive_avg_pool2d(to_tensor(x[i:i + 64]), size).flatten(1)
                          for i in range(0, len(x), 64)])

    q, bank = small(images), small(train)
    return train[torch.cdist(q, bank).argmin(1).cpu().numpy()]


def main():
    ap = argparse.ArgumentParser(description="해석 기법 점수 비교 (GPU)")
    ap.add_argument("--data")
    ap.add_argument("--categories", nargs="+")
    ap.add_argument("--models", nargs="+", default=["winclip"], choices=["padim", "winclip"])
    ap.add_argument("--n", type=int, default=3, help="카테고리당 불량 이미지 수")
    args = ap.parse_args()

    ds = Dataset(args.data, args.categories)
    cats = args.categories or ds.categories
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in cats:
        t0 = time.time()
        cat = ds.category(name)
        bad = cat.val[(cat.val.is_anomaly == 1) & (cat.val.mask_area_pct > 0)]
        pick = bad.sample(min(args.n, len(bad)), random_state=0)
        images, masks = cat.images(pick), cat.masks(pick)
        refs = nearest_normal_pixels(images, cat.images("train"))
        for kind in args.models:
            model = load(kind, name)
            rng = np.random.default_rng(0)
            for j in range(len(pick)):
                score = float(model.score(images[j:j + 1])[0])
                for method, (m, sec) in bench_image(model, images[j], masks[j], rng).items():
                    a = agreement(m, masks[j])
                    rows.append({"model": kind, "category": name, "group": ds.group_of(name),
                                 "path": pick.path.iloc[j], "label": pick.label.iloc[j],
                                 "mask_area_pct": float(pick.mask_area_pct.iloc[j]),
                                 "score": score, "method": method, **a,
                                 "del_normal": deletion(model, images[j], m, steps=10,
                                                        fill=refs[j], max_frac=0.1)[2],
                                 "del_blur": deletion(model, images[j], m, steps=10,
                                                      max_frac=0.1)[2], "sec": sec})
            del model
        pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False, encoding="utf-8-sig")
        print(f"  {name:8} {time.time() - t0:.0f}초", flush=True)

    res = pd.DataFrame(rows)
    cols = ["iou", "hit_rate", "mask_coverage", "del_normal", "del_blur", "sec"]
    summary = res.groupby(["model", "method"], sort=False)[cols].mean()
    summary.to_csv(OUT / "summary.csv", encoding="utf-8-sig")
    print("\n모델 x 기법 평균 (iou·hit·coverage 는 클수록, del_normal 은 작을수록 좋음)")
    print(summary.round(3).to_string())
    print("\n도메인별 IoU")
    print(res.pivot_table(index=["model", "method"], columns="group", values="iou",
                          sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
