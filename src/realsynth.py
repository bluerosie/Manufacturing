"""사실적인 가짜 결함 합성. realistic_anomaly_generator.py 의 단계를 이 프로젝트에 맞게 옮김.

원본 단계 (그대로 따름)
    1) 제품 전경 추정 (GrabCut)
    2) 전경 안에 작고 불규칙한 결함 마스크 (stain / mottling / scratch / particle / crack)
    3) 결함 모양 만들기: procedural (LAB 밝기·색 변화) / texture (다중 스케일 질감) / diffusion (SD)
    4) 마스크 안에만 합성 (가장자리 0.8px 페더)

이 프로젝트에 맞게 바꾼 것
    - 입력: 폴더의 jpg 가 아니라 (n, 256, 256, 3) uint8 배열. 256 정사각형이라 패딩 안 함
    - 출력: 파일이 아니라 (x, m) 배열. seghead 가 학습 중에 바로 받아 씀 (diffusion 은 캐시)
    - 재질/결함 종류 가중치: hazelnut/pill 대신 카테고리 도메인 (agri/elec/groc/mech/med)
    - SD 프롬프트의 제품 이름: 카테고리 이름 대신 도메인 설명
    - 버그 수정: 결함 중심을 xs, ys 에서 따로 뽑아 전경 밖이 될 수 있던 것 -> 같은 픽셀에서 뽑음
    - 버그 수정: OpenCV uint8 LAB 의 L 은 0~255 인데 100 으로 잘라 밝은 제품이 까맣게 되던 것
    - GrabCut 실패 시 가운데 타원 대신 synth.foreground (테두리 색 기준) 로 대체
    - 정답 마스크 = 마스크 중 실제로 바뀐 픽셀. 거의 안 바뀐 샘플은 버림 (원본은 사람이 눈으로 거름)
"""

import math

import numpy as np

from .synth import foreground as border_foreground

SIZE = 256

DOMAIN = {   # 제품 설명, 재질, 결함 종류 가중치 (stain, mottling, scratch, particle, crack, ink)
    "agri": ("agricultural produce", {"contrast": 0.18, "roughness": 0.75}, [0.25, 0.28, 0.22, 0.12, 0.13, 0.0]),
    "groc": ("packaged grocery product", {"contrast": 0.16, "roughness": 0.50}, [0.25, 0.25, 0.22, 0.15, 0.13, 0.0]),
    "elec": ("electronic component", {"contrast": 0.13, "roughness": 0.22}, [0.20, 0.08, 0.30, 0.22, 0.20, 0.0]),
    # mech 의 실제 얼룩은 은은한 변색이 아니라 검정·파랑 잉크로 그은 듯한 줄무늬 (mech_04 val 을 보고 정함)
    "mech": ("machined mechanical part", {"contrast": 0.14, "roughness": 0.30}, [0.0, 0.0, 0.30, 0.17, 0.23, 0.30]),
    "med": ("pharmaceutical product", {"contrast": 0.12, "roughness": 0.20}, [0.24, 0.12, 0.27, 0.17, 0.20, 0.0]),
}
KINDS = ["stain", "mottling", "scratch", "particle", "crack", "ink"]
INK = np.array([[15, 18, 24], [20, 28, 70], [30, 32, 38], [25, 40, 110]], np.float32)   # 검정·남색 계열


def domain_of(category):
    return category.split("_")[0]


def estimate_foreground(rgb):
    """GrabCut 전경 (256,256) uint8. 어색하면 테두리 색 기준 전경으로 대체."""
    import cv2

    h, w = rgb.shape[:2]
    gc = np.zeros((h, w), np.uint8)
    rect = (int(w * .04), int(h * .04), int(w * .92), int(h * .92))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
        fg = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
        if n > 1:
            fg = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        fg = cv2.erode(fg, np.ones((3, 3), np.uint8), iterations=1)
        if 0.02 < fg.mean() < 0.95:
            return fg
    except cv2.error:
        pass
    return border_foreground(rgb).astype(np.uint8)


def make_noise(h, w, rng, scales=(3, 9, 25)):
    import cv2

    out = np.zeros((h, w), np.float32)
    for s, wt in zip(scales, (0.55, 0.30, 0.15)):
        small = rng.normal(0, 1, (max(2, h // s), max(2, w // s))).astype(np.float32)
        layer = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        out += wt * (layer - layer.mean()) / (layer.std() + 1e-6)
    return (out - out.min()) / (out.max() - out.min() + 1e-6)


def sample_mask(fg, weights, rng, min_area=0.001, max_area=0.035, kind=None):
    import cv2

    h, w = fg.shape
    safe = cv2.erode(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    ys, xs = np.nonzero(safe)
    if len(xs) < 50:
        safe = fg.copy()
        ys, xs = np.nonzero(safe)
    kind = kind or str(rng.choice(KINDS, p=weights))
    area_target = rng.uniform(min_area, max_area) * max(1, int(fg.sum()))
    i = int(rng.integers(len(xs)))
    cx, cy = int(xs[i]), int(ys[i])                          # 같은 픽셀에서 (원본 버그 수정)
    mask = np.zeros((h, w), np.uint8)

    if kind in ("scratch", "crack"):
        length = int(rng.uniform(0.06, 0.25) * SIZE)          # 256 이라 원본 비율보다 조금 길게
        thick = int(rng.integers(1, 4 if kind == "scratch" else 3))
        a = rng.uniform(0, 2 * np.pi)
        x2, y2 = int(cx + math.cos(a) * length), int(cy + math.sin(a) * length)
        mx = (cx + x2) // 2 + int(rng.normal(0, length * .08))
        my = (cy + y2) // 2 + int(rng.normal(0, length * .08))
        cv2.polylines(mask, [np.array([[cx, cy], [mx, my], [x2, y2]], np.int32)], False, 1, thick)
        if kind == "crack":
            for _ in range(int(rng.integers(1, 4))):
                bx = int(rng.uniform(min(cx, x2), max(cx, x2) + 1))
                by = int(rng.uniform(min(cy, y2), max(cy, y2) + 1))
                cv2.line(mask, (bx, by), (bx + int(rng.normal(0, length * .12)),
                                          by + int(rng.normal(0, length * .12))), 1, 1)
    elif kind == "ink":
        a = rng.uniform(0, 2 * np.pi)
        if rng.random() < 0.35:
            # 짧은 자국이 한 줄로 반복 (나사산을 따라 묻은 모양)
            gap, k = rng.uniform(8, 16), int(rng.integers(3, 7))
            for j in range(k):
                px, py = cx + math.cos(a) * gap * j, cy + math.sin(a) * gap * j
                b = a + np.pi / 2 + rng.normal(0, 0.3)
                L = rng.uniform(5, 12)
                cv2.line(mask, (int(px - math.cos(b) * L), int(py - math.sin(b) * L)),
                         (int(px + math.cos(b) * L), int(py + math.sin(b) * L)), 1, int(rng.integers(3, 6)))
        else:
            # 길쭉하고 가장자리가 불규칙한 줄무늬. 굵기 4~12px, 길이 25~110px
            pts, x, y = [], float(cx), float(cy)
            for _ in range(int(rng.integers(2, 5))):
                pts.append([int(x), int(y)])
                a += rng.normal(0, 0.5)
                step = rng.uniform(0.05, 0.13) * SIZE
                x, y = x + math.cos(a) * step, y + math.sin(a) * step
            pts.append([int(x), int(y)])
            cv2.polylines(mask, [np.array(pts, np.int32)], False, 1, int(rng.integers(4, 13)))
        rough = make_noise(h, w, rng, scales=(2, 4, 8))
        soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.5)
        mask = ((soft + 0.7 * (rough - 0.5)) > 0.4).astype(np.uint8)
    elif kind == "particle":
        r = max(2, int(math.sqrt(area_target / math.pi) * rng.uniform(.45, .9)))
        cv2.ellipse(mask, (cx, cy), (r, max(2, int(r * rng.uniform(.5, 1.2)))),
                    float(rng.uniform(0, 180)), 0, 360, 1, -1)
    else:
        radius = max(3, int(math.sqrt(area_target / math.pi) * rng.uniform(.7, 1.2)))
        for _ in range(int(rng.integers(3, 8))):
            ox, oy = int(rng.normal(0, radius * .25)), int(rng.normal(0, radius * .25))
            cv2.ellipse(mask, (cx + ox, cy + oy),
                        (max(2, int(radius * rng.uniform(.35, .85))), max(2, int(radius * rng.uniform(.3, .8)))),
                        float(rng.uniform(0, 180)), 0, 360, 1, -1)
        mask = (cv2.GaussianBlur(mask.astype(np.float32), (0, 0), rng.uniform(1.0, 3.0)) > 0.18).astype(np.uint8)
    return (mask > 0).astype(np.uint8) * safe, kind


def ink_render(rgb, mask, rng):
    """어두운 색소를 칠함. 색소가 고르지 않게 묻은 느낌으로 진하기를 노이즈로 바꿈."""
    import cv2

    h, w = mask.shape
    color = np.clip(INK[rng.integers(len(INK))] + rng.normal(0, 6, 3), 0, 255)
    # 진하기: 가는 결 노이즈로 얼룩덜룩하게, 군데군데 거의 안 묻은 곳도 생기게
    blot = cv2.GaussianBlur(make_noise(h, w, rng, scales=(3, 6, 12)), (0, 0), 1.0)
    dens = np.clip((blot - 0.2) / 0.5, 0, 1) ** 1.2
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2) * dens * rng.uniform(0.4, 0.8)
    x = rgb.astype(np.float32)
    paint = x * (color / 255) * 0.5 + color * 0.5          # 곱하기 섞기: 밝은 표면일수록 진하게 보임
    return np.clip(x * (1 - alpha[..., None]) + paint * alpha[..., None], 0, 255).astype(np.uint8)


# 오염 색 (uint8 LAB 의 a, b 변화량. 128 이 무채색). 흙, 녹, 기름, 그을음, 곰팡이
DIRT = [((8, 18), (20, 40)), ((18, 30), (25, 40)), ((-2, 6), (25, 45)), ((-3, 3), (-3, 5)), ((-15, -5), (5, 20))]


def contamination(surface_L, rng):
    """주변 표면 밝기(uint8 LAB 의 L)에 맞춘 오염의 (dL, da, db).

    밝은 표면에 밝은 오염을 올리면 255 에 막혀 안 보임 (예전엔 절반이 그랬음). 그래서 밝으면 어둡게 +
    색을 입히고, 어두우면 먼지처럼 밝게 하거나 색만 바꿈.
    """
    (a0, a1), (b0, b1) = DIRT[rng.integers(len(DIRT))]
    da, db = rng.uniform(a0, a1), rng.uniform(b0, b1)
    if surface_L > 165:
        dL = -rng.uniform(40, 75)
    elif surface_L < 75:
        dL = rng.uniform(15, 40) if rng.random() < 0.6 else -rng.uniform(5, 15)
    else:
        dL = -rng.uniform(20, 50) if rng.random() < 0.7 else rng.uniform(15, 35)
    return dL, da, db


def _surface_L(lab, mask):
    if mask is None or not mask.any():
        return float(np.median(lab[..., 0]))
    return float(lab[..., 0][mask > 0].mean())


def _paint(lab, weight, dL, da, db):
    lab[..., 0] += weight * dL
    lab[..., 1] += weight * da
    lab[..., 2] += weight * db
    return lab


def procedural_render(rgb, kind, params, rng, mask=None):
    import cv2

    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    noise = make_noise(h, w, rng)
    out = lab.copy()
    L = 255 / 100                                              # 원본 값은 L 0~100 단위 -> uint8 LAB 로
    if kind in ("scratch", "crack"):
        sign = -1 if rng.random() < .75 else 1
        out[..., 0] += rng.uniform(12, 28) * sign * L
        out[..., 1:] += rng.normal(0, 1.5, (h, w, 2))
    else:
        dL, da, db = contamination(_surface_L(lab, mask), rng)
        if kind == "particle":
            weight = 0.65 + 0.35 * noise                       # 거의 고르게 묻은 이물
        elif kind == "stain":
            weight = 0.45 + 0.55 * noise                       # 가운데가 진하고 번진 얼룩
        else:
            weight = np.clip((noise - 0.25) / 0.6, 0, 1) ** 1.5  # mottling: 군데군데 얼룩덜룩
        out = _paint(out, weight * rng.uniform(0.6, 1.0), dL, da, db)
        if params["roughness"] > .5:
            out[..., 0] += rng.normal(0, 1.8, (h, w)) * params["roughness"] * L
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def texture_render(rgb, kind, params, rng, mask=None):
    """procedural 과 같은 오염 색을 쓰되, 진하기에 거친 결(질감)을 섞음."""
    import cv2

    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    noise = make_noise(h, w, rng)
    rough = params["roughness"]
    fine = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.7 if rough > .5 else 1.8)
    fine = (fine - fine.min()) / (fine.max() - fine.min() + 1e-6)
    dL, da, db = contamination(_surface_L(lab, mask), rng)
    grain = 0.5 if rough > .5 else 0.3                         # 거친 재질일수록 결이 많이 섞임
    weight = np.clip((1 - grain) * noise + grain * fine, 0, 1)
    if kind == "particle":
        weight = 0.6 + 0.4 * weight
    else:
        weight = np.clip((weight - 0.2) / 0.6, 0, 1)
    lab = _paint(lab, weight * rng.uniform(0.6, 1.0), dL, da, db)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def composite(base, gen, mask, feather=0.8):
    import cv2

    a = np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), feather), 0, 1)[..., None] \
        if feather > 0 else mask[..., None].astype(np.float32)
    return np.clip(base * (1 - a) + gen.astype(np.float32) * a, 0, 255).astype(np.uint8)


def changed(base, x, mask, thr=6.0):
    """정답 마스크: 원래 마스크 중 실제로 눈에 띄게 바뀐 픽셀."""
    d = np.abs(x.astype(np.float32) - base.astype(np.float32)).mean(-1)
    return (d > thr) & (mask > 0)


class RealisticSynth:
    """procedural / texture 합성을 학습 중에 바로 만듦. seghead 의 synth 로 넘겨 씀."""

    def __init__(self, category, p_anomaly=0.5, seed=0):
        self.noun, self.params, self.weights = DOMAIN[domain_of(category)]
        self.p = p_anomaly
        self.rng = np.random.default_rng(seed)
        self._fg = {}

    def one(self, img, key=None):
        none = img, np.zeros(img.shape[:2], np.float32)
        if self.rng.random() >= self.p:
            return none
        fg = self._fg.get(key) if key is not None else None
        if fg is None:
            fg = estimate_foreground(img)
            if key is not None:
                self._fg[key] = fg
        r = self.make(img, fg)
        return none if r is None else (r[0], r[1].astype(np.float32))

    def make(self, img, fg, tries=5):
        """가짜 불량 하나. (x, 정답 마스크 bool, 결함 종류, 방식) 또는 실패하면 None."""
        # 종류와 방식은 한 번 정하고 그 안에서만 다시 시도함. 매번 새로 뽑으면 잘 안 보이는
        # stain / mottling / texture 가 필터에서 계속 떨어져 긁힘·입자 쪽으로 쏠림.
        kind = str(self.rng.choice(KINDS, p=self.weights))
        if kind == "ink":
            for _ in range(tries * 2):
                mask, _ = sample_mask(fg, self.weights, self.rng, kind=kind)
                if 0.002 < mask.mean() < 0.05:
                    return ink_render(img, mask, self.rng), mask > 0, kind, "ink"
            return None
        method = "procedural" if self.rng.random() < .5 else "texture"
        render = procedural_render if method == "procedural" else texture_render
        thr = 5.0 if kind in ("stain", "mottling") else 6.0
        for _ in range(tries * 2):
            mask, _ = sample_mask(fg, self.weights, self.rng, kind=kind)
            if mask.sum() < 8:
                continue
            x = composite(img, render(img, kind, self.params, self.rng, mask), mask)
            if kind in ("stain", "mottling"):
                # 얼룩은 픽셀마다 바뀐 정도가 들쭉날쭉해 점처럼 잘림 -> 평균이 충분하면 얼룩 전체를 정답으로
                d = np.abs(x.astype(np.float32) - img.astype(np.float32)).mean(-1)[mask > 0]
                if d.mean() >= thr:
                    return x, mask > 0, kind, method
                continue
            gt = changed(img, x, mask, thr)
            if gt.sum() >= max(8, 0.3 * mask.sum()):
                return x, gt, kind, method
        return None

    def __call__(self, images, keys=None):
        keys = keys if keys is not None else [None] * len(images)
        xs, ms = zip(*[self.one(im, k) for im, k in zip(images, keys)])
        return np.stack(xs), np.stack(ms)


def diffusion_generate(pipe, images, n, category, seed=0, log=print):
    """원본의 diffusion 단계. 작은 마스크 + 제품 설명 프롬프트 + strength 0.85.

    결함 주변만 잘라 512 로 키워 그림 (sdsynth.inpaint_crop).
    """
    from .sdsynth import _stack, inpaint_crop

    noun, params, weights = DOMAIN[domain_of(category)]
    rng = np.random.default_rng(seed)
    neg = ("extra objects, changed product shape, duplicate product, text, watermark, "
           "cartoon, illustration, excessive damage, background change")
    xs, ms, tried, fgs = [], [], 0, {}
    while len(xs) < n and tried < n * 4:
        tried += 1
        i = int(rng.integers(len(images)))
        img = images[i]
        if i not in fgs:
            fgs[i] = estimate_foreground(img)
        mask, kind = sample_mask(fgs[i], weights, rng)
        if mask.sum() < 8:
            continue
        prompt = (f"photorealistic macro product photograph of a single {noun}, "
                  f"subtle realistic surface {kind}, physically plausible material texture, "
                  "same camera angle, same lighting, same product geometry, industrial quality inspection")
        gen = inpaint_crop(pipe, img, mask > 0, prompt, neg, rng.integers(2 ** 31),
                           strength=0.85, steps=25, guidance=6.0)
        x = composite(img, gen, mask)
        gt = changed(img, x, mask, thr=10.0)
        if gt.sum() < max(8, 0.3 * mask.sum()):
            continue
        xs.append(x)
        ms.append(gt.astype(np.uint8))
        if len(xs) % 50 == 0:
            log(f"    sd-real {len(xs)}/{n} (시도 {tried})")
    log(f"    sd-real 통과 {len(xs)}/{tried}")
    return _stack(xs, ms)
