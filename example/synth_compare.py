"""합성 결함 + 분할 헤드가 PatchCore 에 보탬이 되는지 보는 실험.

    uv run python example/synth_compare.py --data src/Dataset --categories mech_04

카테고리마다 train 을 90% / 10% 로 나눔.
    90%  PatchCore 메모리뱅크, 분할 헤드 학습 (합성 결함)
    10%  앙상블할 때 두 맵을 표준화하는 기준 (정상만)
val 은 채점만 함. 임계값은 feature_compare.py 와 같이 val F1 최대 (비교용이라 낙관적).

결과: artifacts/synth_compare/results.csv, <카테고리>_samples.png (합성 결과 눈으로 확인)
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import Dataset
from src.evaluate import decide, infer, report
from src.padim import best_f1_threshold
from src.patchcore import PatchCore
from src.paths import ARTIFACTS
from src.seghead import Ensemble, SegHead
from src.synth import Synthesizer

OUT = ARTIFACTS / "synth_compare"


def save_samples(train, path, n=8, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = Synthesizer(train, p_anomaly=1.0, seed=seed)
    x, m = s(train[:n])
    fig, ax = plt.subplots(3, n, figsize=(2 * n, 6))
    for i in range(n):
        for r, im in enumerate([train[i], x[i], m[i]]):
            ax[r, i].imshow(im, cmap="gray" if r == 2 else None)
            ax[r, i].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def score(name, model, cat, val, masks):
    maps, scores = infer(model, val)
    thr, _ = best_f1_threshold(scores, cat.val.is_anomaly.to_numpy())
    res = cat.val.copy()
    res["score"], res["pred"] = scores, decide(scores, thr)
    r = report(res, masks, maps)
    row = {"category": cat.name, "run": name, "AUROC": r["image_auroc"], "F1": r["f1"],
           "AUPRO": r["pixel_aupro"]}
    row["평균"] = (row["AUROC"] + row["F1"] + row["AUPRO"]) / 3
    print(f"  {cat.name:9} {name:12} AUROC {row['AUROC']:.3f}  F1 {row['F1']:.3f}  "
          f"AUPRO {row['AUPRO']:.3f}  평균 {row['평균']:.3f}", flush=True)
    return row


KINDS = {   # 이름: 설명
    "draem": "DRAEM 식 Perlin 얼룩 + 변형한 다른 정상 이미지 (src/synth.py)",
    "real": "realistic_anomaly_generator 방식 procedural/texture (src/realsynth.py)",
    "sd": "SD 인페인팅 v1 캐시 (src/sdsynth.py)",
    "sdreal": "SD 인페인팅, 원본 스크립트 방식 캐시 (realsynth.diffusion_generate)",
    "realmix": "real 25% + sdreal 25% + 정상 50% (원본 스크립트의 'all' 에 해당)",
    "mix": "draem 25% + sd 25% + 정상 50%",
}


def make_synth(kind, cname, train, use_fg):
    from src import realsynth, sdsynth

    if kind == "draem":
        return None                                          # SegHead 기본값
    if kind == "real":
        return realsynth.RealisticSynth(cname)
    if kind == "sd":
        return sdsynth.CachedSynth(sdsynth.load(cname, "v1"), p_sd=0.5)
    if kind == "sdreal":
        return sdsynth.CachedSynth(sdsynth.load(cname, "real"), p_sd=0.5)
    if kind == "realmix":
        return sdsynth.CachedSynth(sdsynth.load(cname, "real"), realsynth.RealisticSynth(cname),
                                   p_sd=0.25, p_draem=0.25)
    return sdsynth.CachedSynth(sdsynth.load(cname, "v1"), Synthesizer(train, use_foreground=use_fg),
                               p_sd=0.25, p_draem=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--categories", nargs="+", default=["mech_04"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--no-foreground", action="store_true")
    ap.add_argument("--synth", nargs="+", default=["draem"], choices=list(KINDS),
                    help="sd* 는 example/sd_generate.py 로 만든 캐시가 필요함")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    ds = Dataset(args.data, args.categories)
    rows = []
    if (OUT / args.out).exists():                   # 끊겼다가 다시 돌릴 때: 끝난 카테고리는 건너뜀
        rows = pd.read_csv(OUT / args.out).to_dict("records")
    want = {"patchcore"} | {f"{p}_{k}" for k in args.synth for p in ("head", "ens")}
    for cname in args.categories:
        if want <= {r["run"] for r in rows if r["category"] == cname}:
            print(f"  {cname}: 결과 있음, 건너뜀", flush=True)
            continue
        rows = [r for r in rows if r["category"] != cname]
        cat = ds.category(cname)
        train_all = cat.images("train")
        rng = np.random.default_rng(0)
        order = rng.permutation(len(train_all))
        k = len(order) // 10
        hold, train = train_all[order[:k]], train_all[order[k:]]
        val, masks = cat.images(cat.val), cat.masks(cat.val)
        save_samples(train, OUT / f"{cname}_samples.png")

        t0 = time.time()
        pc = PatchCore().fit(train)
        print(f"  {cname} PatchCore 학습 {time.time() - t0:.0f}초", flush=True)
        rows.append(score("patchcore", pc, cat, val, masks))
        for kind in args.synth:
            try:
                synth = make_synth(kind, cname, train, not args.no_foreground)
            except FileNotFoundError:
                print(f"  {cname} {kind}: SD 캐시 없음, 건너뜀", flush=True)
                continue
            if getattr(synth, "x", [0]) is not None and len(getattr(synth, "x", [0])) == 0:
                print(f"  {cname} {kind}: SD 캐시가 비어 있음 (생성 통과 0장), 건너뜀", flush=True)
                continue
            t0 = time.time()
            head = SegHead(epochs=args.epochs, use_foreground=not args.no_foreground,
                           synth=synth).fit(train)
            print(f"  {cname} SegHead({kind}) 학습 {time.time() - t0:.0f}초", flush=True)
            ens = Ensemble([pc, head]).calibrate(hold)
            for name, model in [(f"head_{kind}", head), (f"ens_{kind}", ens)]:
                rows.append(score(name, model, cat, val, masks))
                pd.DataFrame(rows).to_csv(OUT / args.out, index=False)
        del train_all, train, hold, val, masks, pc

    df = pd.DataFrame(rows)
    print("\n" + df.pivot(index="category", columns="run", values="평균").round(3).to_string())
    print("\n" + df.groupby("run")[["AUROC", "F1", "AUPRO", "평균"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
