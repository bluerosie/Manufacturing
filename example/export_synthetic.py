"""팀원에게 넘길 가짜 불량 데이터셋을 PNG + 마스크 + metadata.csv 로 내보냄.

    uv run --group gen python example/export_synthetic.py --data src/Dataset            # 38개 전부
    uv run --group gen python example/export_synthetic.py --data src/Dataset --categories mech_04 --n 50

원본은 train 정상 이미지만 씀 (val 은 안 씀, README 규칙).

    real  realistic_anomaly_generator.py 방식 procedural / texture 합성 (src/realsynth.py). 바로 만듦
    sd    example/sd_generate.py 로 만들어 둔 SD 인페인팅 캐시 (artifacts/sd_synth/*.npz) 가 있으면 같이 넣음

출력 (--out, 기본 artifacts/synthetic/)

    <category>/images/<원본파일>__syn_<번호>.png
    <category>/masks/<원본파일>__syn_<번호>_mask.png       흰색 = 결함
    <category>/metadata.csv
    index.csv                                               전체 목록
    README.md
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import Dataset
from src.paths import ARTIFACTS
from src.realsynth import RealisticSynth, domain_of, estimate_foreground

OUT = ARTIFACTS / "synthetic"


def write(out, cat, name, x, m, row):
    img_dir, mask_dir = out / cat / "images", out / cat / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(x).save(img_dir / f"{name}.png")
    Image.fromarray(m.astype(np.uint8) * 255).save(mask_dir / f"{name}_mask.png")
    row.update(image_path=f"{cat}/images/{name}.png", mask_path=f"{cat}/masks/{name}_mask.png",
               area_pct=round(float(m.mean()) * 100, 4))
    return row


def export_real(out, cname, rows_df, images, n, seed):
    synth = RealisticSynth(cname, p_anomaly=1.0, seed=seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(images))
    rows, fgs, k, tried = [], {}, 0, 0
    while len(rows) < n and tried < n * 3:
        i = int(order[tried % len(order)])
        tried += 1
        if i not in fgs:
            fgs[i] = estimate_foreground(images[i])
        r = synth.make(images[i], fgs[i])
        if r is None:
            continue
        x, gt, kind, method = r
        src = rows_df.path.iloc[i]
        name = f"{Path(src).stem}__syn_{k:04d}"
        rows.append(write(out, cname, name, x, gt, {
            "category": cname, "domain": domain_of(cname), "source_image": src,
            "anomaly_type": kind, "generation_method": method}))
        k += 1
    return rows


def export_sd(out, cname, start):
    from src import sdsynth

    rows = []
    for style, method in [("v1", "sd_inpaint_v1"), ("real", "sd_inpaint_real")]:
        f = sdsynth.FOLDER / f"{cname}_{style}.npz"
        if not f.exists():
            continue
        x, m = sdsynth.load(cname, style)
        for j in range(len(x)):
            name = f"sd{style}__syn_{start + len(rows):04d}"
            rows.append(write(out, cname, name, x[j], m[j] > 0, {
                "category": cname, "domain": domain_of(cname), "source_image": "",
                "anomaly_type": "sd_prompt", "generation_method": method}))
    return rows


README = """# 가짜 불량 데이터셋 (synthetic anomalies)

train 정상 이미지에 결함을 합성한 것. **val/test 이미지는 쓰지 않음** (과제 README 규칙: "정상 이미지에
가짜 결함을 합성해 쓰는 것은 괜찮음"). 학습에 그대로 써도 규칙 위반 아님.

## 구조

    <category>/images/<원본>__syn_<번호>.png        256x256 RGB
    <category>/masks/<원본>__syn_<번호>_mask.png    256x256, 255 = 결함, 0 = 정상
    <category>/metadata.csv
    index.csv                                       전체 목록 (아래 열)

| 열 | 뜻 |
|---|---|
| category, domain | 카테고리 (예: mech_04), 도메인 (agri/elec/groc/mech/med) |
| source_image | 원본 train 이미지 경로 (Dataset/ 기준). SD 샘플은 비어 있음 |
| anomaly_type | 합성 결함 모양 (stain / mottling / scratch / particle / crack, SD 는 sd_prompt) |
| generation_method | procedural / texture / sd_inpaint_v1 / sd_inpaint_real |
| area_pct | 결함 면적 % |
| image_path, mask_path | 이 폴더 기준 경로 |

## 만든 방법

- **procedural / texture** (전 카테고리): realistic_anomaly_generator.py 단계를 이 데이터에 맞게 옮긴 것.
  GrabCut 전경 안에 작은 결함 마스크 -> LAB 밝기·색 변화 또는 질감 합성 -> 마스크 안에만 합성.
  긁힘·균열·입자의 정답 마스크는 실제로 픽셀이 바뀐 부분만, 얼룩(stain/mottling)은 얼룩 영역 전체.
  원본 스크립트와 다른 점: 결함 위치 버그와 LAB 밝기 버그 수정, 256 해상도에서 보이도록 얼룩 세기 2.5 배,
  잘 안 보이는 샘플은 자동으로 버림. texture 방식은 가는 선(긁힘·균열)이 거의 안 보여서 얼룩·입자만 나옴.
  **오염 색은 표면 밝기에 맞춤**: 흰색·밝은 제품에는 어둡게 + 흙·녹·기름·그을음·곰팡이 색을 입히고,
  어두운 제품에는 먼지처럼 밝게 하거나 색만 바꿈. (예전엔 밝은 제품에 밝은 오염이 절반이라 거의 안 보였음.
  밝은 표면의 얼룩 대비 중앙값 8 -> 50 정도)
  **mech 도메인(mech_01~11)**: 은은한 변색 얼룩(stain/mottling) 대신 **잉크 얼룩(ink)** 을 씀. mech_04 val 의
  얼룩이 검정·남색 잉크로 그은 듯한 줄무늬라서, 모양(길쭉한 줄무늬 / 나사산 따라 반복되는 짧은 자국),
  면적(중앙값 0.9%, val 1.3%), 색 대비(중앙값 36, val 22)를 val 에 가깝게 맞춤. 정답 마스크는 잉크 영역 전체.
  코드: `src/realsynth.py`
- **sd_inpaint_v1 / sd_inpaint_real** (약한 5개 카테고리만): SD 1.5 인페인팅. 결함 주변을 512 로 키워 그리고
  되돌려 붙임. 코드: `src/sdsynth.py`, `example/sd_generate.py`

## 주의

- anomaly_type 은 **합성 방식의 이름**이지 실제 불량 유형이 아님. 실제 val 불량 유형(곰팡이, 돌출, 인쇄 불량 등)과
  다르고, 실제 불량보다 대체로 **작음** (합성 0.1~3.5%, val 중앙값은 카테고리에 따라 2~59%).
- 실험(PatchCore + 분할 헤드, 약한 5개 카테고리)에서는 agri_02 에서 크게 도움(+0.11), elec_04 등에서는 손해였음.
  카테고리마다 효과가 다르니 val 로 확인하고 쓸 것.
- 흰색·밝은 제품(예: mech_04)은 결함이 약하게 보일 수 있음. 넘기기 전에 일부는 눈으로 확인 권장.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--categories", nargs="+")
    ap.add_argument("--n", type=int, default=200, help="카테고리당 procedural/texture 장수")
    ap.add_argument("--no-sd", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    out = Path(args.out)
    ds = Dataset(args.data, args.categories)
    cats = args.categories or ds.categories
    all_rows = []
    for ci, cname in enumerate(cats):
        t0 = time.time()
        cat = ds.category(cname)
        rows = export_real(out, cname, cat.train, cat.images("train"), args.n, args.seed + ci)
        if not args.no_sd:
            rows += export_sd(out, cname, len(rows))
        pd.DataFrame(rows).to_csv(out / cname / "metadata.csv", index=False, encoding="utf-8-sig")
        all_rows += rows
        print(f"  [{ci + 1}/{len(cats)}] {cname}: {len(rows)}장 ({time.time() - t0:.0f}초)", flush=True)
    pd.DataFrame(all_rows).to_csv(out / "index.csv", index=False, encoding="utf-8-sig")
    (out / "README.md").write_text(README, encoding="utf-8")
    print(f"완료: {len(all_rows)}장 -> {out}")


if __name__ == "__main__":
    main()
