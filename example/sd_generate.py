"""SD 1.5 인페인팅으로 카테고리별 가짜 불량을 만들어 artifacts/sd_synth/ 에 캐시함.

    uv run --group gen python example/sd_generate.py --data src/Dataset --categories mech_04 --n 300

synth_compare.py 와 같은 90% train 분할만 씀 (10% 는 앙상블 표준화용으로 남겨 둠).
<category>_sd_samples.png 로 눈으로 확인할 것.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import Dataset
from src import sdsynth


def split(train_all):
    order = np.random.default_rng(0).permutation(len(train_all))
    k = len(order) // 10
    return train_all[order[:k]], train_all[order[k:]]


def save_samples(x, m, path, n=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n, len(x))
    fig, ax = plt.subplots(2, max(n, 1), figsize=(2 * max(n, 1), 4), squeeze=False)
    for i in range(n):
        ax[0, i].imshow(x[i]); ax[0, i].axis("off")
        ax[1, i].imshow(m[i], cmap="gray"); ax[1, i].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--style", nargs="+", default=["v1"], choices=["v1", "real"],
                    help="v1: sdsynth (큰 마스크, 결함 프롬프트). real: realsynth (원본 스크립트 방식)")
    args = ap.parse_args()

    ds = Dataset(args.data, args.categories)
    pipe = sdsynth.pipeline()
    for cname in args.categories:
        _, train = split(ds.category(cname).images("train"))
        for style in args.style:
            if (sdsynth.FOLDER / f"{cname}_{style}.npz").exists():
                print(f"  {cname} {style}: 캐시 있음, 건너뜀", flush=True)
                continue
            t0 = time.time()
            if style == "v1":
                x, m = sdsynth.generate(pipe, train, args.n)
            else:
                from src import realsynth
                x, m = realsynth.diffusion_generate(pipe, train, args.n, cname)
            sdsynth.save(cname, x, m, style)
            save_samples(x, m, sdsynth.FOLDER / f"{cname}_{style}_samples.png")
            print(f"  {cname} {style}: {len(x)}장, {time.time() - t0:.0f}초", flush=True)


if __name__ == "__main__":
    main()
