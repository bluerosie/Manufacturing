"""특징 패치 바꾸기 실험. 같은 카테고리에서 패치 특징만 바꿔 가며 모델을 비교함.

    uv run python example/feature_compare.py --data src/Dataset
    uv run python example/feature_compare.py --data src/Dataset --categories agri_02 --runs padim patchcore

모델마다 train 으로 학습하고, val 로 F1 최대 임계값을 정해 AUROC / F1 / AUPRO 를 잼.
임계값 방식이 모두 같아서 서로 비교할 수 있음 (val 에서 고른 임계값이라 F1 은 낙관적임).

    run 이름             모델        패치 특징
    stats8              최근접      patch_stats 8개 (sample_model.py 와 같은 특징)
    stats26             최근접      patch_stats + HSV 색 + LBP 질감 26개
    patchcore           최근접      ResNet18 layer2+3 384ch, 3x3 이웃 평균
    patchcore+stats26   최근접      ResNet 384 + 색·질감 26
    padim               가우시안     ResNet18 layer1~3 중 100ch (베이스라인)
    padim+stats26       가우시안     ResNet 100 + 색·질감 26

결과: artifacts/feature_compare/results.csv (카테고리 x run), summary.md (run 별 평균)
학습한 모델은 저장하지 않음. 제출용은 따로 main.py train 으로 만듦.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.patchcore as pc
from src import Dataset
from src.evaluate import decide, infer, report
from src.padim import PaDiM, best_f1_threshold
from src.paths import ARTIFACTS

OUT = ARTIFACTS / "feature_compare"
WEAK = ["agri_02", "groc_01", "med_04", "elec_04", "mech_04"]   # PaDiM 점수가 낮은 5개

RUNS = {
    "stats8": lambda: pc.PatchCore(cnn=False, stats=()),
    "stats26": lambda: pc.PatchCore(cnn=False, stats=("hsv", "lbp")),
    "patchcore": lambda: pc.PatchCore(),
    "patchcore+stats26": lambda: pc.PatchCore(stats=("hsv", "lbp")),
    "padim": lambda: PaDiM(),
    "padim+stats26": lambda: PaDiM(stats=("hsv", "lbp")),
}

# patch_stats 는 CPU 라 1000장에 40초쯤 걸림. 같은 이미지 배열이면 run 끼리 한 번만 계산함.
# 26개를 한 번 만들고 앞의 8개를 잘라 쓰면 stats8 과 같음 (patch_stats 가 기본 8개를 앞에 둠).
_original = pc.stats_patches
_cache = {}


def cached_stats(images, extra=()):
    key = id(images)
    if key not in _cache:
        if len(_cache) >= 2:            # 지금 카테고리의 train 과 val 만 들고 있음
            _cache.pop(next(iter(_cache)))
        _cache[key] = (images, _original(images, ("hsv", "lbp")))
    full = _cache[key][1]
    if tuple(extra) == ("hsv", "lbp"):
        return full
    if tuple(extra) == ():
        return np.ascontiguousarray(full[..., :8])
    return _original(images, extra)


pc.stats_patches = cached_stats


def run_one(name, cat, train, val, masks):
    t0 = time.time()
    model = RUNS[name]().fit(train)
    t_fit = time.time() - t0
    maps, scores = infer(model, val)
    thr, _ = best_f1_threshold(scores, cat.val.is_anomaly.to_numpy())
    res = cat.val.copy()
    res["score"], res["pred"] = scores, decide(scores, thr)
    r = report(res, masks, maps)
    return {"category": cat.name, "run": name, "AUROC": r["image_auroc"], "F1": r["f1"],
            "AUPRO": r["pixel_aupro"], "fit_sec": round(t_fit, 1),
            "total_sec": round(time.time() - t0, 1)}


def markdown(table):
    """DataFrame -> 마크다운 표 (tabulate 없이)."""
    cols = [table.index.name or ""] + [str(c) for c in table.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in table.iterrows():
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def summarize(df):
    df = df.assign(평균=df[["AUROC", "F1", "AUPRO"]].mean(axis=1))
    summary = df.groupby("run")[["AUROC", "F1", "AUPRO", "평균", "fit_sec"]].mean()
    summary = summary.reindex([r for r in RUNS if r in summary.index])
    per_cat = df.pivot(index="category", columns="run", values="평균")
    per_cat = per_cat[[r for r in RUNS if r in per_cat.columns]]
    return summary, per_cat


def main():
    ap = argparse.ArgumentParser(description="패치 특징 비교")
    ap.add_argument("--data")
    ap.add_argument("--categories", nargs="+", default=WEAK)
    ap.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = Dataset(args.data, args.categories)
    rows = []
    for cname in args.categories:
        cat = ds.category(cname)
        train, val = cat.images("train"), cat.images(cat.val)
        masks = cat.masks(cat.val)
        for name in args.runs:
            r = run_one(name, cat, train, val, masks)
            rows.append(r)
            print(f"  {cname:9} {name:18} AUROC {r['AUROC']:.3f}  F1 {r['F1']:.3f}  "
                  f"AUPRO {r['AUPRO']:.3f}  ({r['total_sec']:.0f}초)", flush=True)
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
        del train, val, masks

    summary, per_cat = summarize(pd.DataFrame(rows))
    text = ("## run 별 평균\n\n" + markdown(summary) +
            "\n\n## 카테고리별 평균 점수 ((AUROC + F1 + AUPRO) / 3)\n\n" + markdown(per_cat) + "\n")
    (out / "summary.md").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
