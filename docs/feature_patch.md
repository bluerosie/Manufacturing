# 특징 패치 바꾸기

패치(32×32 격자의 칸 하나, 8×8 px)를 어떤 특징 벡터로 나타낼지 바꿔 가며 같은 조건에서 비교함.
`2_modeling.ipynb` 8장의 "`SampleModel._features` 를 `cnn_features` 로 바꾸면 PatchCore 에 가까워짐"을
실제로 해 보고, 손으로 만든 특징(`patch_stats`)에 색·질감을 더해 PaDiM·PatchCore 에도 붙여 봄.

**결론 (약한 카테고리 5개 평균)**

- ResNet 특징에 색·질감 26개를 붙이면 **PaDiM 0.636 → 0.676 (+0.040)**, PatchCore 0.734 → 0.742 (+0.008).
- **PatchCore 가 PaDiM 보다 0.1 가까이 높음** (0.734 vs 0.636). 위치가 제각각인 agri·groc 에서 차이가 큼.
- 색·질감 특징만 단독으로 쓰면 약함 (0.50~0.55). 보조 특징으로 쓸 것.

---

## 실행

```bash
uv run python example/feature_compare.py --data src/Dataset                       # 약한 5개 x 6가지
uv run python example/feature_compare.py --data src/Dataset --categories agri_01 --runs padim padim+stats26
```

결과는 `artifacts/feature_compare/results.csv` (카테고리 × run), `summary.md` (평균표).
RTX 3070 Ti 기준 카테고리당 약 5분 (PatchCore 2개가 대부분).

## 바꾼 것

| 파일 | 내용 |
|---|---|
| `src/features/patches.py` | `patch_stats(..., extra=("hsv", "lbp"))` 로 HSV 색 8개, LBP 질감 10개 추가 (기본 8개는 그대로) |
| `src/features/patches_torch.py` | 같은 계산의 GPU 판. numpy 판과 차이 2e-6 이하, 64장 2.7초 → 0.1초 |
| `src/patchcore.py` | PatchCore. 특징을 `cnn` / `stats` 로 골라 씀. 팀원 코드 대신 `sample_model.py` 를 키워 만듦 |
| `src/padim.py` | `PaDiM(stats=("hsv", "lbp"))` 옵션. 기본값(None)이면 베이스라인과 똑같음 |
| `example/feature_compare.py` | 비교 실험 |

### 패치 특징

| 이름 | 차원 | 내용 |
|---|---|---|
| stats8 | 8 | RGB 평균·표준편차, 그래디언트 평균·표준편차 (원래 `patch_stats`) |
| + HSV | 8 | [s·cos h, s·sin h, s, v] 의 평균·표준편차. 색상은 원형 값이라 채도를 반지름으로 한 좌표로 바꿈 |
| + LBP | 10 | 칸 안의 회전 불변 uniform LBP 코드 비율. 밝기 비교는 정수(R+G+B)로 함 |
| cnn (PatchCore) | 384 | ResNet18 layer2 + layer3, 3×3 이웃 평균 |
| cnn (PaDiM) | 100 | ResNet18 layer1~3 448ch 중 무작위 100 |

붙이는 방법

- **PaDiM:** 색·질감을 train 기준으로 표준화해서 위치별 가우시안에 같이 넣음 (100 + 26 = 126차원).
  표준화를 안 하면 공분산에 더하는 0.01·I 가 값이 작은 색 특징을 묻어 버림.
- **PatchCore:** 표준화한 뒤 색·질감 블록 전체의 분산이 ResNet 블록의 0.25배가 되도록 크기를 맞춤.
  384 대 26 이라 그냥 붙이면 색·질감이 묻히고, 표준화만 하면 단위가 다른 두 블록이 거리에서 마구 섞임.

### PatchCore 설정

| 항목 | 값 |
|---|---|
| 메모리뱅크 | train 칸 전부 (카테고리당 약 110만 개) 에서 k-center greedy coreset 으로 1만 개 (1%) |
| coreset 거리 | 128차원 무작위 사영 |
| 맵 / 점수 | 최근접 정상 칸 거리 → 256 bilinear → 블러 σ=4 / 맵 최댓값 |
| 임계값 | val F1 최대 (PaDiM 과 같음) |
| 저장 | 카테고리당 약 8MB (메모리뱅크 float16) |

coreset 후보를 무작위로 줄이면 빠르지만 점수가 떨어짐 (mech_04 AUROC).
그래서 기본은 전부 씀.

| 후보 | AUROC | 학습+추론 |
|---|---|---|
| 20만 | 0.769 / 0.794 (seed 0 / 1) | 약 50초 |
| 50만 | 0.819 / 0.815 | 약 150초 |
| 전부 (110만) | 0.825 | 약 180초 |

## 결과 (val, 약한 카테고리 5개)

모든 run 이 같은 임계값 방식(val F1 최대)이라 서로 비교할 수 있음. F1 은 val 에서 고른 임계값이라 낙관적임.
스크립트의 `padim` 은 베이스라인과 소수점까지 같은 점수가 나옴 (mech_04 0.711 / 0.614 / 0.753).

### run 별 평균

| run | AUROC | F1 | AUPRO | 평균 |
|---|---|---|---|---|
| stats8 (sample_model 특징) | 0.666 | 0.583 | 0.413 | 0.554 |
| stats26 (+HSV, LBP) | 0.624 | 0.547 | 0.331 | 0.501 |
| PatchCore | 0.801 | 0.684 | 0.717 | 0.734 |
| **PatchCore + 색·질감** | **0.804** | **0.689** | **0.734** | **0.742** |
| PaDiM (베이스라인) | 0.672 | 0.592 | 0.643 | 0.636 |
| PaDiM + 색·질감 | 0.729 | 0.626 | 0.674 | 0.676 |

### 카테고리별 평균 ((AUROC + F1 + AUPRO) / 3)

| category | stats8 | stats26 | PatchCore | PatchCore + 색·질감 | PaDiM | PaDiM + 색·질감 |
|---|---|---|---|---|---|---|
| agri_02 | 0.547 | 0.515 | 0.681 | **0.703** | 0.583 | 0.637 |
| groc_01 | 0.465 | 0.540 | 0.662 | **0.720** | 0.605 | 0.691 |
| med_04 | **0.688** | 0.487 | 0.671 | 0.653 | 0.646 | 0.659 |
| elec_04 | 0.507 | 0.522 | **0.864** | 0.836 | 0.652 | 0.696 |
| mech_04 | 0.562 | 0.440 | 0.792 | **0.798** | 0.693 | 0.697 |

## 해석

- **색·질감은 ResNet 이 놓치는 것을 채움.** groc_01 (+0.086 PaDiM, +0.058 PatchCore), agri_02 (+0.054, +0.022) 에서
  가장 많이 오름. PaDiM 베이스라인 분석에서 "물체 전체가 조금 어두워진" 결함(black bean 등)을 못 잡는다고 했는데,
  HSV 의 명도·채도 평균이 바로 그 변화를 잼.
- **단독으로는 약함.** 8개, 26개 모두 PaDiM 보다 낮음. 특히 26개(stats26)가 8개보다 낮은 카테고리가 많음.
  표준화하면 26개가 모두 같은 무게라 잡음이 많은 LBP 비율이 거리를 흔드는 것으로 보임.
- **med_04 는 예외.** stats8 만으로 AUROC 0.871 로 모든 run 중 가장 높음 (AUPRO 는 낮음).
  결함이 단순한 색 차이로 드러나는 카테고리라, 카테고리별로 특징을 고르면 더 오를 여지가 있음.
- **elec_04 는 PatchCore 가 압도적** (0.864, PaDiM 0.652). 색·질감을 붙이면 오히려 조금 내려감.
- **PatchCore > PaDiM.** 위치마다 따로 보는 PaDiM 과 달리 모든 위치의 정상 칸과 비교해서,
  위치·방향이 제각각인 카테고리에서 강함.

## 주의

- 약한 5개만 본 결과임. 38개 전체에서도 오르는지는 아직 확인 전.
- PatchCore 학습 시간 평균(fit_sec)이 2134초로 찍힌 건 agri_02 한 번이 3시간 걸려서임
  (그때 PC 절전이나 다른 GPU 작업과 겹친 것으로 보임). 보통은 80~90초.
- GPU 메모리 8GB 에서 PatchCore 가 약 6GB 를 씀. 다른 GPU 작업(STFPM, DRAEM, SD 생성)과 동시에 돌리면
  메모리가 넘쳐 수십 배 느려짐. 한 번에 하나씩 돌릴 것.

## 다음

- 38개 전체로 `padim+stats26`, `patchcore`, `patchcore+stats26` 을 돌려 베이스라인 0.791 과 비교
- 카테고리별로 특징을 고르는 방식 (val 로 고르면 낙관적이라 주의)
- stats26 에서 LBP 와 HSV 를 따로 빼 보기 (어느 쪽이 효과인지)
