"""WinCLIP+ 점수 합치는 방식 x 기억 장수 비교 (val).

    uv run python example/winclip_fusion.py --data src/Dataset [--categories ...] [--shots 4 16]

합치는 방식
    avg    지금 방식. (문장 점수 + 기억 점수) / 2
    znorm  두 점수를 train 정상(기억에 안 쓴 것)의 평균·표준편차로 눈금을 맞춘 뒤 평균.
           이미지 점수와 픽셀 맵 모두 같은 방식.

F1 은 python -m src.winclip 과 같이 val 에서 F1 최대 임계값 (낙관적).
결과: artifacts/winclip_fusion.csv
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import Dataset, metrics  # noqa: E402
from src.paths import ARTIFACTS  # noqa: E402
from src.winclip import WinCLIP, best_f1_threshold  # noqa: E402
from winclip_prompts import embed_all  # noqa: E402


def parts(model, cached):
    """(문장 맵, 기억 맵, 문장 점수, 기억 점수)."""
    import torch

    out = [[], [], [], []]
    with torch.no_grad():
        for img, patch, win in cached:
            for j, v in enumerate(model._parts(img, patch, win)):
                out[j].append(v.cpu().numpy())
    return [np.concatenate(o) for o in out]


def norm(x, ref):
    return (x - ref.mean()) / (ref.std() + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--categories", nargs="+")
    ap.add_argument("--shots", type=int, nargs="+", default=[4, 16])
    ap.add_argument("--held", type=int, default=60, help="눈금 맞출 train 정상 장수")
    ap.add_argument("--out", default=str(ARTIFACTS / "winclip_fusion.csv"))
    args = ap.parse_args()

    ds = Dataset(args.data, args.categories)
    rows = []
    for name in args.categories or ds.categories:
        t0 = time.time()
        cat = ds.category(name)
        tr = cat.images("train")
        va = cat.images("val")
        lab = cat.val.is_anomaly.to_numpy()
        masks = cat.masks("val")
        model = WinCLIP(name, shots=max(args.shots))
        cv = embed_all(model, va)
        used = set()                                      # fit 과 같은 seed 로 고른 기억 사진은 빼고
        for k in args.shots:
            used |= set(np.sort(np.random.default_rng(0).choice(len(tr), min(k, len(tr)), replace=False)).tolist())
        held = [i for i in range(len(tr) - 1, -1, -1) if i not in used][:args.held]
        ch = embed_all(model, tr[held])
        for k in args.shots:
            m = WinCLIP(name, shots=k, fusion="avg").fit(tr)
            vzm, vfm, vzs, vfs = parts(m, cv)
            hzm, hfm, hzs, hfs = parts(m, ch)
            setups = {
                "avg": ((vzm + vfm) / 2, (vzs + vfs) / 2),
                "znorm": ((norm(vzm, hzm) + norm(vfm, hfm)) / 2, (norm(vzs, hzs) + norm(vfs, hfs)) / 2),
            }
            for how, (maps, sc) in setups.items():
                r = {"category": name, "group": cat.val.group.iloc[0], "shots": k, "fusion": how,
                     "image_auroc": metrics.auroc(lab, sc), "f1": best_f1_threshold(sc, lab)[1],
                     "pixel_aupro": metrics.aupro(masks, maps)}
                r["final"] = np.nanmean([r["image_auroc"], r["f1"], r["pixel_aupro"]])
                rows.append(r)
        cur = pd.DataFrame([r for r in rows if r["category"] == name])
        print(f"{name:8} " + "  ".join(f"{s}/{f} {v:.3f}" for s, f, v in
                                         cur[["shots", "fusion", "final"]].itertuples(index=False))
              + f"  ({time.time() - t0:.0f}초)", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)

    t = pd.DataFrame(rows)
    print("\n" + t.groupby(["shots", "fusion"])[["image_auroc", "f1", "pixel_aupro", "final"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
