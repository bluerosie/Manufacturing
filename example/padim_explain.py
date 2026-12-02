"""PaDiM 해석 그림 만들기. src/explain.py 의 도구를 학습된 PaDiM 에 붙임.

    uv run python example/padim_explain.py --data src/Dataset
    uv run python example/padim_explain.py --data src/Dataset --categories agri_02 med_04

카테고리마다 val 에서 사례 4개를 골라 한 줄씩 그림.

    잘 짚음      불량 판정 + 맵과 정답의 IoU 가 가장 높음
    엉뚱한 곳    불량 판정했지만 IoU 가 가장 낮음 (맞힌 이유가 틀렸을 수 있음)
    놓침        정답은 불량인데 정상 판정. 결함 면적이 큰 것부터
    오탐        정답은 정상인데 점수가 가장 높음

한 줄은 원본 / 정답 / PaDiM 맵 / occlusion 맵 / 가장 비슷한 정상 이미지.
occlusion 은 모델 내부를 보지 않는 사후 해석이라, PaDiM 맵과 같은 곳을 짚는지 비교하면
맵이 실제로 판정을 만든 근거인지 검증할 수 있음. 채우기는 blur (src/explain.py 기본).

결과: artifacts/padim_explain/<category>.png, agreement.csv (사례별 IoU 비교)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import Dataset, load_model, predict
from src.evaluate import localization
from src.explain import agreement, nearest_normal, occlusion
from src.padim import extract
from src.paths import ARTIFACTS

OUT = ARTIFACTS / "padim_explain"
DEFAULT = ["agri_02", "groc_01", "med_04", "elec_02", "mech_09"]   # 약한 3 + 강한 2


def pick_cases(res, loc):
    """사례 4개의 (이름, res 순번)."""
    cases = []
    hit = loc[loc.pred == 1]
    if len(hit):
        cases.append(("잘 짚음", int(hit.loc[hit.iou.idxmax(), "i"])))
        cases.append(("엉뚱한 곳", int(hit.loc[hit.iou.idxmin(), "i"])))
    miss = res[(res.is_anomaly == 1) & (res.pred == 0)]
    if len(miss):
        cases.append(("놓침", int(np.flatnonzero(res.index == miss.mask_area_pct.idxmax())[0])))
    normal = res[res.is_anomaly == 0]
    if len(normal):
        top = normal.score.idxmax()
        kind = "오탐" if normal.pred[top] == 1 else "정상 중 최고점"
        cases.append((kind, int(np.flatnonzero(res.index == top)[0])))
    return cases


def explain_category(ds, name):
    import matplotlib.pyplot as plt

    model = load_model(name)
    cat = ds.category(name)
    res, maps, thr = predict(model, cat, "val")
    masks = cat.masks(res)
    loc = localization(res, maps, masks)
    cases = pick_cases(res, loc)

    train = cat.images("train")
    feat = lambda x: extract(x, model.idx).mean(1).cpu().numpy()   # 전역 평균 특징

    fig, axes = plt.subplots(len(cases), 5, figsize=(17, 3.5 * len(cases)), squeeze=False)
    rows = []
    for r, (kind, i) in enumerate(cases):
        image = cat.images(res.iloc[[i]])[0]
        mask, heat = masks[i], maps[i]
        occ = occlusion(model, image)          # score_torch 가 있어 GPU 에서 가리고 채점함
        nn = nearest_normal(feat, image, train)[0]

        a_map = agreement(heat, mask) if mask.any() else {}
        a_occ = agreement(occ, mask) if mask.any() else {}
        rows.append({"category": name, "case": kind, "path": res.path.iloc[i],
                     "label": res.label.iloc[i], "score": float(res.score.iloc[i]),
                     "threshold": thr, "pred": int(res.pred.iloc[i]),
                     "mask_area_pct": float(res.mask_area_pct.iloc[i]),
                     "iou_padim": a_map.get("iou", np.nan), "iou_occlusion": a_occ.get("iou", np.nan)})

        ax = axes[r]
        ax[0].imshow(image)
        ax[0].set_title(f"[{kind}] {res.label.iloc[i]}\n점수 {res.score.iloc[i]:.1f} / 임계값 {thr:.1f}",
                        fontsize=10)
        ax[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        ax[1].set_title(f"정답 ({mask.mean() * 100:.1f}%)", fontsize=10)
        ax[2].imshow(image)
        ax[2].imshow(heat, cmap="inferno", alpha=0.55)
        ax[2].set_title("PaDiM 맵" + (f" (IoU {a_map['iou']:.2f})" if a_map else ""), fontsize=10)
        ax[3].imshow(image)
        ax[3].imshow(np.maximum(occ, 0), cmap="inferno", alpha=0.55)
        ax[3].set_title("occlusion" + (f" (IoU {a_occ['iou']:.2f})" if a_occ else ""), fontsize=10)
        ax[4].imshow(train[nn])
        ax[4].set_title("가장 비슷한 정상 (train)", fontsize=10)
        for a in ax:
            a.axis("off")

    fig.suptitle(f"{name} · PaDiM", fontsize=13)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=90)
    plt.close(fig)
    return rows


def main():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    korean = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in have]
    if korean:                                   # 한글 제목이 깨지지 않게
        matplotlib.rcParams["font.family"] = korean[0]
    matplotlib.rcParams["axes.unicode_minus"] = False

    ap = argparse.ArgumentParser(description="PaDiM 해석 그림")
    ap.add_argument("--data")
    ap.add_argument("--categories", nargs="+", default=DEFAULT)
    args = ap.parse_args()

    ds = Dataset(args.data, args.categories)
    rows = []
    for name in args.categories:
        rows += explain_category(ds, name)
        print(f"  {name:12} -> {OUT / (name + '.png')}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "agreement.csv", index=False)
    print(table[["category", "case", "pred", "mask_area_pct", "iou_padim", "iou_occlusion"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
