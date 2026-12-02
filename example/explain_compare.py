"""WinCLIP+ 에 세 가지 해석(모델 맵 / occlusion / Integrated Gradients)을 GPU 로 붙여 그림으로 비교.
이 저장소에서는 --models padim winclip 으로 PaDiM 도 같이 그릴 수 있음.

    uv sync --group clip                                      # open_clip_torch 설치
    uv run python -m src.winclip --data src/Dataset --categories med_04 agri_02   # (선택) 미리 학습
    uv run python example/explain_compare.py --data src/Dataset
    uv run python example/explain_compare.py --data src/Dataset --categories med_04

카테고리·모델마다 val 에서 사례 4개(잘 짚음 / 엉뚱한 곳 / 놓침 / 오탐)를 골라 한 줄씩 그림.
한 줄은 원본 / 정답 / 모델 맵 / occlusion / IG.
WinCLIP 은 원본 위에 맵이 가장 높은 곳의 창을 상자로 그리고, 그 창이 가까운 결함 단어를 제목에 적음.

두 잣대로 해석을 비교함.
    IoU       맵 상위 5% 가 정답 결함과 겹치는 정도 (사람이 보기에 맞는 곳인가)
    deletion  맵이 높은 픽셀부터 지울 때 점수 곡선의 넓이. 작을수록 모델 판정에 충실함
              (모델이 실제로 그걸 보고 판정했나). 모두 같은 blur 채우기로 잼.
IG 맵은 양수(점수를 올린 쪽)만 IoU 에 씀.

WinCLIP 은 artifacts/winclip/<category>/ 가 있으면 읽고, 없으면 train 에서 정상 4 장을 골라
그 자리에서 만들고 val 로 임계값을 정함 (저장은 안 함).

결과: artifacts/explain_compare/<model>_<category>.png, agreement.csv
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import Dataset, predict  # noqa: E402
from src.evaluate import localization  # noqa: E402
from src.explain import agreement, deletion, integrated_gradients, occlusion  # noqa: E402
from src.paths import ARTIFACTS  # noqa: E402

OUT = ARTIFACTS / "explain_compare"
DEFAULT = ["agri_02", "groc_01", "med_04", "elec_02", "mech_09"]


def pick_cases(res, loc):
    """사례 4개의 (이름, res 순번): 잘 짚음 / 엉뚱한 곳 / 놓침 / 오탐(정상 중 최고점)."""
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


def load_padim(name):
    """PaDiM 은 이 저장소에만 있음 (WinCLIP 인계 패키지에는 없음)."""
    try:
        from src.model import load_model
    except ImportError as e:
        raise SystemExit("PaDiM 코드가 없음. --models winclip 으로 돌릴 것") from e
    return load_model(name)


def make_winclip(cat):
    from src.winclip import FOLDER, WinCLIP, calibrate

    folder = FOLDER / cat.name
    if (folder / "config.json").exists():
        return WinCLIP.load(folder)
    model = WinCLIP(cat.name).fit(cat.images("train"))
    model.threshold = calibrate(model, cat)[0]
    return model


def explain_category(ds, name, kind):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    cat = ds.category(name)
    model = load_padim(name) if kind == "padim" else make_winclip(cat)
    batch = 64 if kind == "padim" else 16
    res, maps, thr = predict(model, cat, "val", batch=batch)
    masks = cat.masks(res)
    cases = pick_cases(res, localization(res, maps, masks))
    label = {"padim": "PaDiM", "winclip": "WinCLIP+"}[kind]

    fig, axes = plt.subplots(len(cases), 5, figsize=(17, 3.6 * len(cases)), squeeze=False)
    rows = []
    for r, (case, i) in enumerate(cases):
        image = cat.images(res.iloc[[i]])[0]
        mask, heat = masks[i], maps[i]

        t0 = time.time()
        occ = occlusion(model, image)
        t_occ = time.time() - t0
        t0 = time.time()
        ig, delta = integrated_gradients(model, image, smooth=2, return_delta=True)
        t_ig = time.time() - t0
        ig_pos = np.maximum(ig, 0)

        has = bool(mask.any())
        iou = {k: agreement(m, mask)["iou"] if has else np.nan
               for k, m in (("map", heat), ("occ", occ), ("ig", ig_pos))}
        dele = {k: deletion(model, image, m)[2] for k, m in (("map", heat), ("occ", occ), ("ig", ig))}
        desc = model.describe(image) if kind == "winclip" else None

        rows.append({"model": kind, "category": name, "case": case, "path": res.path.iloc[i],
                     "label": res.label.iloc[i], "score": float(res.score.iloc[i]),
                     "threshold": thr, "pred": int(res.pred.iloc[i]),
                     "mask_area_pct": float(res.mask_area_pct.iloc[i]),
                     **{f"iou_{k}": v for k, v in iou.items()},
                     **{f"del_{k}": v for k, v in dele.items()},
                     "ig_delta": delta, "sec_occ": t_occ, "sec_ig": t_ig,
                     "words": "; ".join(f"{w} {p:.2f}" for w, p in desc["words"]) if desc else ""})

        ax = axes[r]
        ax[0].imshow(image)
        title = f"[{case}] {res.label.iloc[i]}\n점수 {res.score.iloc[i]:.3g} / 임계값 {thr:.3g}"
        if desc:
            y0, x0, y1, x1 = desc["box"]
            ax[0].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=2))
            title += "\nCLIP: " + ", ".join(w for w, _ in desc["words"][:2])
        ax[0].set_title(title, fontsize=9)
        ax[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        ax[1].set_title(f"정답 ({mask.mean() * 100:.1f}%)", fontsize=10)
        for a, m, nm, k in ((ax[2], heat, f"{label} 맵", "map"),
                            (ax[3], np.maximum(occ, 0), "occlusion", "occ"),
                            (ax[4], ig_pos, "Integrated Gradients", "ig")):
            a.imshow(image)
            a.imshow(m, cmap="inferno", alpha=0.55)
            sub = f"IoU {iou[k]:.2f} · " if has else ""
            a.set_title(f"{nm}\n{sub}deletion {dele[k]:.2f}", fontsize=10)
        for a in ax:
            a.axis("off")

    fig.suptitle(f"{name} · {label}", fontsize=13)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{kind}_{name}.png", dpi=90)
    plt.close(fig)
    return rows


def main():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    korean = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in have]
    if korean:
        matplotlib.rcParams["font.family"] = korean[0]
    matplotlib.rcParams["axes.unicode_minus"] = False

    ap = argparse.ArgumentParser(description="PaDiM / WinCLIP 해석 비교 (맵 / occlusion / IG)")
    ap.add_argument("--data")
    ap.add_argument("--categories", nargs="+", default=DEFAULT)
    ap.add_argument("--models", nargs="+", default=["winclip"], choices=["padim", "winclip"])
    args = ap.parse_args()

    ds = Dataset(args.data, args.categories)
    rows = []
    for name in args.categories:
        for kind in args.models:
            t0 = time.time()
            rows += explain_category(ds, name, kind)
            print(f"  {kind:8} {name:8} -> {OUT / f'{kind}_{name}.png'} ({time.time() - t0:.0f}초)",
                  flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "agreement.csv", index=False)
    cols = ["iou_map", "iou_occ", "iou_ig", "del_map", "del_occ", "del_ig", "sec_occ", "sec_ig"]
    print(table[["model", "category", "case"] + cols].round(3).to_string(index=False))
    print("\n모델별 평균 (IoU 는 클수록, deletion 은 작을수록 좋음)")
    print(table.groupby("model")[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
