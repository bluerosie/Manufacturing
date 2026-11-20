"""제출 파일.

필요한 건 두 가지임.

    load_model(category)    그 카테고리를 예측할 모델을 돌려줌
    Model.score_map(images) (n, 256, 256) 이상 맵. 클수록 이상

선택으로 둘 수 있는 것.

    Model.score(images)     (n,) 이미지 점수. 없으면 맵의 최댓값을 씀
    Model.threshold         판정 임계값 (float). 없으면 val 정상 점수의 상위 1% 를 씀.
                            load_model() 에서 artifacts 에 저장해 둔 값을 읽어 넣으면 됨

입력은 항상 (n, 256, 256, 3) uint8 원시 이미지임. 전처리는 모델 안에서 함.
그래야 학습과 추론에서 같은 처리가 보장됨.

학습 방법이나 장소에는 제약이 없음. 노트북, Colab, 대여 GPU 어디서 돌려도 되고
학습 결과를 `artifacts/` 에 저장해 두고 load_model() 에서 읽기만 하면 됨.
채점할 때는 학습을 다시 돌리지 않음.

    python main.py train     아래 train() 으로 전체 카테고리를 한 번에 학습해 저장

완성된 예시는 example/sample_model.py 에 있음.
"""

from .padim import FOLDER, PaDiM

# PaDiM 베이스라인 (src/padim.py). 원래 있던 평균영상 거리 모델 대신 씀.
Model = PaDiM


def train(category, images):
    """카테고리 하나를 학습해서 artifacts/padim/<category>/ 에 저장함. `main.py train` 이 부름."""
    PaDiM().fit(images).save(FOLDER / category)


def load_model(category):
    """artifacts/padim/<category>/ 에서 PaDiM 을 읽음. threshold.json 이 있으면 임계값도 씀.

    클래스를 pickle 하지 않고 배열(npz)과 설정(json)만 저장해 둠.
    """
    folder = FOLDER / category
    if not folder.exists():
        raise FileNotFoundError(f"{folder} 가 없음. 먼저 학습해서 저장할 것 (python main.py train)")
    return PaDiM.load(folder)
