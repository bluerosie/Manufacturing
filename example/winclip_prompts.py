"""WinCLIP 문장 후보를 val 에서 빠르게 비교.

이미지 쪽 계산(창 임베딩)은 카테고리마다 한 번만 하고, 문장만 바꿔 가며 다시 채점함.
후보 하나에 몇 초면 끝남.

    # 물체 이름 후보 비교 (현재 prompts/winclip.json 설정이 항상 첫 줄로 같이 나옴)
    uv run python example/winclip_prompts.py --data src/Dataset --categories med_04 \
        --obj "pill" "white round tablet" "red round tablet" "coated tablet"

    # 이름 말고 다른 것까지 바꿔 보기: 후보를 json 으로 (목록. 각 항목은 파일의 카테고리 설정과 같은 키)
    uv run python example/winclip_prompts.py --data src/Dataset --categories med_04 \
        --variants prompts/my_variants.json

    my_variants.json 예:
    [
      {"name": "짧은 템플릿", "templates": ["a photo of a {}.", "a close-up photo of a {}."]},
      {"name": "결함 단어 추가", "anomaly": ["damaged {}", "{} with a crack", "{} with a stain"]},
      {"name": "통문장", "sentences": {"normal": ["a clean red pill."],
                                      "anomaly": ["a red pill with a white chip.", "a stained red pill."]}}
    ]

나오는 지표
    zs_auroc    zero-shot 이미지 AUROC. 문장 효과만 보임 (정상 사진 기억 없음)
    auroc       WinCLIP+ 이미지 AUROC (python -m src.winclip 이 내는 것과 같은 설정)
    aupro       WinCLIP+ 픽셀 AUPRO
    final       (auroc + aupro) / 2. F1 은 임계값을 같은 val 로 정하니 여기선 뺌

주의: val 로 문장을 고르면 val 점수는 낙관적으로 나옴 (val 을 두 번 씀). 차이가 0.01~0.02 면
우연일 수 있으니, 여러 카테고리에서 같은 방향인지 볼 것.
마음에 드는 걸 prompts/winclip.json 에 옮겨 적고 python -m src.winclip 으로 다시 저장할 것.

결과: artifacts/winclip_prompts/<category>.csv
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import Dataset  # noqa: E402
from src import metrics  # noqa: E402
from src.features.torch_maps import to_tensor  # noqa: E402
from src.paths import ARTIFACTS  # noqa: E402
from src.winclip import WinCLIP, resolve_prompts  # noqa: E402

OUT = ARTIFACTS / "winclip_prompts"


def embed_all(model, images, batch=16):
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            img, patch, win = model.embed(to_tensor(images[i:i + batch]))
            out.append((img.half(), patch.half(), {k: e.half() for k, e in win.items()}))
    return out


def score_all(model, cached, use_memory):
    import torch

    maps, scores = [], []
    with torch.no_grad():
        for img, patch, win in cached:
            m, s = model._score(img, patch, win, use_memory=use_memory)
            maps.append(m.cpu().numpy())
            scores.append(s.cpu().numpy())
    return np.concatenate(maps), np.concatenate(scores)


def compare(cat, variants, shots, aupro=True):
    t0 = time.time()
    model = WinCLIP(cat.name, shots=shots).fit(cat.images("train"))
    images = cat.images("val")
    labels = cat.val.is_anomaly.to_numpy()
    masks = cat.masks("val") if aupro else None
    cached = embed_all(model, images)
    print(f"\n{cat.name}: val {len(images)}장 임베딩 {time.time() - t0:.0f}초", flush=True)

    rows = []
    for name, override in variants:
        t1 = time.time()
        try:
            model.prompts = resolve_prompts(cat.name, override)
        except (KeyError, ValueError, IndexError) as e:
            print(f"  [{name}] 문장 설정 오류: {e!r}")
            continue
        model._text = None                                # 문장이 바뀌었으니 텍스트 임베딩을 다시
        _, zs = score_all(model, cached, use_memory=False)
        maps, s = score_all(model, cached, use_memory=True)
        r = {"category": cat.name, "variant": name, "obj": model.prompts["obj"],
             "n_normal": len(model.prompts["normal"]), "n_anomaly": len(model.prompts["anomaly"]),
             "zs_auroc": metrics.auroc(labels, zs), "auroc": metrics.auroc(labels, s)}
        if aupro:
            r["aupro"] = metrics.aupro(masks, maps)
            r["final"] = (r["auroc"] + r["aupro"]) / 2
        r["example_normal"] = model.prompts["normal"][0]
        r["example_anomaly"] = model.prompts["anomaly"][0]
        rows.append(r)
        extra = f"  AUPRO {r['aupro']:.3f}  final {r['final']:.3f}" if aupro else ""
        print(f"  [{name}] zero-shot AUROC {r['zs_auroc']:.3f}  WinCLIP+ AUROC {r['auroc']:.3f}"
              f"{extra}  ({time.time() - t1:.0f}초)", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="WinCLIP 문장 후보 비교 (val)")
    ap.add_argument("--data")
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--obj", nargs="+", default=[], help="물체 이름 후보")
    ap.add_argument("--variants", help="후보 목록 json 파일")
    ap.add_argument("--shots", type=int, default=16)
    ap.add_argument("--no-aupro", action="store_true", help="AUPRO 를 빼서 더 빠르게")
    args = ap.parse_args()

    variants = [("현재 파일", {})]
    variants += [(f"obj={o}", {"obj": o}) for o in args.obj]
    if args.variants:
        for i, v in enumerate(json.loads(Path(args.variants).read_text(encoding="utf-8"))):
            v = dict(v)
            variants.append((v.pop("name", f"후보 {i + 1}"), v))

    ds = Dataset(args.data, args.categories)
    OUT.mkdir(parents=True, exist_ok=True)
    tables = []
    for name in args.categories:
        t = compare(ds.category(name), variants, args.shots, aupro=not args.no_aupro)
        t.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        tables.append(t)

    table = pd.concat(tables)
    cols = ["zs_auroc", "auroc"] + ([] if args.no_aupro else ["aupro", "final"])
    print("\n" + table[["category", "variant"] + cols].round(3).to_string(index=False))
    if len(args.categories) > 1:
        print("\n후보별 평균")
        print(table.groupby("variant", sort=False)[cols].mean().round(3).to_string())
    print(f"\n저장 {OUT}")


if __name__ == "__main__":
    main()
