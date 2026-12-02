"""SD 1.5 인페인팅으로 가짜 결함을 만들고 캐시함. train 정상 이미지만 씀.

    uv sync --group gen          # diffusers 등 (제출용 환경에는 필요 없음)
    uv run python example/sd_generate.py --data src/Dataset --categories mech_04 --n 300

흐름
    1. train 이미지 하나와 결함 마스크 (Perlin 얼룩 또는 긁힘 선) 를 고름. 물체 안으로 제한
    2. 512 로 키워 "scratch / crack / stain ..." 프롬프트로 마스크 안만 다시 그림
    3. 256 으로 되돌리고 마스크 밖은 원본 픽셀로 (가장자리는 살짝 흐리게 섞음)
    4. 정답 마스크 = 마스크 안에서 실제로 많이 바뀐 픽셀. SD 가 정상처럼 복원해 버린
       샘플(바뀐 면적이 작음)은 버림

결과: artifacts/sd_synth/<category>_<style>.npz  (x: (n,256,256,3) uint8, m: (n,256,256) uint8)
"""

import numpy as np

from .paths import ARTIFACTS
from .synth import SIZE, foreground, perlin

FOLDER = ARTIFACTS / "sd_synth"
MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"

DEFECTS = ["a deep scratch", "a crack", "a dark stain", "a dent", "a hole", "a chipped broken edge",
           "rust spots", "a burn mark", "contamination dirt", "a missing piece", "a tear",
           "a discolored spot", "a bubble", "a cut"]
NEGATIVE = "clean, perfect, flawless, blurry, cartoon, painting, text, watermark"


def pipeline():
    import torch
    from diffusers import StableDiffusionInpaintPipeline

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        MODEL, torch_dtype=torch.float16, variant="fp16", safety_checker=None,
        requires_safety_checker=False).to("cuda")
    pipe.set_progress_bar_config(disable=True)    # attention slicing 은 8GB 에서도 필요 없고 30% 느려짐
    return pipe


def inpaint_crop(pipe, img, mask, prompt, negative, seed, strength=1.0, steps=25, guidance=7.5,
                 min_crop=64, margin=16):
    """결함 주변만 잘라 512 로 키워 인페인팅하고 되돌려 붙임 (A1111 의 'only masked').

    SD 1.5 는 64x64 latent 에서 그림. 256 이미지 전체를 512 로 키우면 가는 긁힘 마스크가
    latent 한 칸도 안 돼서 SD 가 결함 대신 정상 표면으로 메워 버림. 64px 크롭을 512 로
    키우면 같은 결함이 latent 에서 8 배 크게 잡힘.

    Returns: (256,256,3) float32. 크롭 밖은 원본과 같음.
    """
    import torch
    from PIL import Image

    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    side = int(np.clip(max(np.ptp(ys), np.ptp(xs)) + 2 * margin, min_crop, SIZE))
    y0 = int(np.clip(cy - side // 2, 0, SIZE - side))
    x0 = int(np.clip(cx - side // 2, 0, SIZE - side))
    crop = img[y0:y0 + side, x0:x0 + side]
    mcrop = mask[y0:y0 + side, x0:x0 + side].astype(np.uint8) * 255
    out = pipe(prompt=prompt, negative_prompt=negative,
               image=Image.fromarray(crop).resize((512, 512), Image.BICUBIC),
               mask_image=Image.fromarray(mcrop).resize((512, 512), Image.NEAREST),
               strength=strength, num_inference_steps=steps, guidance_scale=guidance,
               generator=torch.Generator("cuda").manual_seed(int(seed))).images[0]
    gen = img.astype(np.float32).copy()
    gen[y0:y0 + side, x0:x0 + side] = np.asarray(out.resize((side, side), Image.LANCZOS))
    return gen


def defect_mask(fg, rng):
    """(256,256) bool. 큰 얼룩 하나 또는 긁힘 선. 면적 0.3~8%."""
    from scipy.ndimage import binary_dilation, label

    for _ in range(20):
        if rng.random() < 0.6:
            s = 2 ** rng.integers(1, 4)
            n = perlin((SIZE, SIZE), (s, s), rng)
            m = (n > rng.uniform(0.45, 0.65)) & fg
            lab, k = label(m)
            if k == 0:
                continue
            m = lab == rng.integers(1, k + 1)                       # 얼룩 하나만
        else:
            m = np.zeros((SIZE, SIZE), bool)
            ys, xs = np.nonzero(fg)
            i = rng.integers(len(ys))
            y, x = float(ys[i]), float(xs[i])
            a, L = rng.uniform(0, np.pi), rng.uniform(30, 120)
            curv = rng.normal(0, 0.01)
            for t in np.linspace(-L / 2, L / 2, 200):
                ang = a + curv * t
                yy, xx = int(y + t * np.sin(ang)), int(x + t * np.cos(ang))
                if 0 <= yy < SIZE and 0 <= xx < SIZE:
                    m[yy, xx] = True
            m = binary_dilation(m, iterations=int(rng.integers(1, 4))) & fg
        if 0.003 < m.mean() < 0.08:
            return m
    return None


def generate(pipe, images, n, seed=0, strength=1.0, steps=25, guidance=7.5, diff_thr=18.0,
             log=print):
    """images 에서 가짜 불량 n 장. (x, m) 돌려줌."""
    from scipy.ndimage import binary_closing, binary_opening, gaussian_filter

    rng = np.random.default_rng(seed)
    xs, ms, tried = [], [], 0
    fgs = {}
    while len(xs) < n and tried < n * 4:
        tried += 1
        i = int(rng.integers(len(images)))
        img = images[i]
        if i not in fgs:
            fgs[i] = foreground(img)
        m = defect_mask(fgs[i], rng)
        if m is None:
            continue
        prompt = f"close-up photo of {DEFECTS[rng.integers(len(DEFECTS))]} on the object surface, " \
                 "industrial defect, macro, sharp focus"
        # 마스크를 조금 넓혀서 그리게 함 (경계까지 자연스럽게)
        from scipy.ndimage import binary_dilation
        m_in = binary_dilation(m, iterations=2)
        gen = inpaint_crop(pipe, img, m_in, prompt, NEGATIVE, rng.integers(2 ** 31),
                           strength, steps, guidance)
        soft = gaussian_filter(m_in.astype(np.float32), 1.0)[..., None]
        x = img * (1 - soft) + gen * soft
        diff = np.abs(x - img).mean(-1)
        gt = binary_closing(binary_opening(diff > diff_thr), iterations=2) & m_in
        if gt.sum() < max(30, 0.3 * m.sum()):
            continue                                   # SD 가 정상처럼 복원함 -> 버림
        xs.append(np.clip(x, 0, 255).astype(np.uint8))
        ms.append(gt.astype(np.uint8))
        if len(xs) % 25 == 0:
            log(f"    sd {len(xs)}/{n} (시도 {tried})")
    log(f"    sd 통과 {len(xs)}/{tried}")
    return _stack(xs, ms)


def _stack(xs, ms):
    if not xs:
        return np.zeros((0, SIZE, SIZE, 3), np.uint8), np.zeros((0, SIZE, SIZE), np.uint8)
    return np.stack(xs), np.stack(ms)


def save(category, x, m, style="v1"):
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FOLDER / f"{category}_{style}.npz", x=x, m=m)


def load(category, style="v1"):
    z = np.load(FOLDER / f"{category}_{style}.npz")
    return z["x"], z["m"]


class CachedSynth:
    """seghead 학습용. 배치마다 p_sd 비율은 SD 캐시에서, p_draem 은 DRAEM 합성, 나머지는 정상."""

    def __init__(self, cache, draem=None, p_sd=0.5, p_draem=0.0, seed=0):
        self.x, self.m = cache
        self.draem, self.p_sd, self.p_draem = draem, p_sd, p_draem
        self.rng = np.random.default_rng(seed)

    def __call__(self, images, keys=None):
        xs, ms = [], []
        for j, img in enumerate(images):
            r = self.rng.random()
            if r < self.p_sd:
                k = self.rng.integers(len(self.x))
                x, m = self.x[k], self.m[k].astype(np.float32)
                if self.rng.random() < 0.5:
                    x, m = x[:, ::-1], m[:, ::-1]
                xs.append(np.ascontiguousarray(x))
                ms.append(np.ascontiguousarray(m))
            elif r < self.p_sd + self.p_draem:
                self.draem.p = 1.0
                x, m = self.draem.one(img, None if keys is None else keys[j])
                xs.append(x)
                ms.append(m)
            else:
                xs.append(img)
                ms.append(np.zeros(img.shape[:2], np.float32))
        return np.stack(xs), np.stack(ms)
