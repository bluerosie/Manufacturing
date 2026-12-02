"""WinCLIP / WinCLIP+ (Jeong et al., CVPR 2023). CLIP 이미지-텍스트 유사도로 이상을 찾음.

    zero-shot  "a photo of a flawless {물체}" 와 "a photo of a damaged {물체}" 중 어느 쪽에
               가까운지를 창(window)마다 재서 맵을 만듦. 학습이 없음.
    few-shot   (WinCLIP+) 정상 k 장의 창 임베딩을 기억해 두고, 테스트 창이 그중 가장 가까운
               것과 얼마나 먼지를 더함. k=0 이면 zero-shot 만 씀.

구성 (논문과 같게)
    백본      open_clip ViT-B-16-plus-240 (LAION-400M e32). 256 -> 240 으로 줄여 15x15 패치
    창        2x2 (small), 3x3 (mid) 패치, stride 1. 창 밖 토큰을 빼고 [CLS]+창 토큰만 통과시킴
    텍스트     상태 단어(정상 7, 이상 4) x 템플릿 22 개 임베딩의 평균 (compositional prompt ensemble)
    합치기     창 점수 -> 그 창들이 덮는 패치마다 조화평균. zero-shot 은 small/mid/이미지 점수를
              조화평균, few-shot 은 small/mid/전체 패치 토큰을 평균. 최종 맵은 둘의 평균
    점수      (zero-shot 이미지 확률 + few-shot 맵 최댓값) / 2

논문과 다른 점 (기본값, 38개 val 최종 점수 0.745 -> 0.810. example/winclip_fusion.py)
    shots=16  논문은 1/2/4 장. 미세한 결함(med_04 protrusion 등)은 4장으로 부족함
    fusion="znorm"  두 점수(문장 쪽, 기억 쪽)를 그냥 평균하지 않고, 기억에 안 쓴 train 정상
              held(60) 장의 평균·표준편차로 눈금을 맞춘 뒤 평균. 문장 쪽 점수가 퍼짐이 훨씬
              커서 그냥 평균하면 문장 쪽만 남는 문제(groc_01)를 막음. 이미지 점수와 맵 둘 다.
              학습은 아니지만 정상 사진을 shots + held 장 씀. fusion="avg" 면 논문 방식

모든 계산이 torch 로 이어져 있어 미분이 됨. score_torch 를 그대로 occlusion / IG 에 씀.
`describe()` 는 맵이 가장 높은 곳의 창이 어떤 결함 단어("scratch", "crack" ...)에 가까운지 말해 줌.
이게 WinCLIP 만의 해석임. 단, 결함 단어는 해석에만 쓰고 점수에는 넣지 않음.

문장은 전부 prompts/winclip.json 에 있음 (물체 이름, 템플릿, 상태 단어, 결함 단어).
카테고리 이름(agri_01 ...)은 CLIP 이 모르는 말이라 물체 이름을 거기 직접 적어 둠.
이름이 틀리면 zero-shot 이 크게 흔들리니 바꿀 때는 example/winclip_prompts.py 로 val 에서 비교할 것.
저장할 때 실제로 쓴 문장을 config.json 에 같이 적어 두고, 불러올 때는 그 문장을 씀
(임계값이 그 문장으로 정해졌으니까). 파일과 다르면 경고를 냄.

    uv sync --group clip                                     # open_clip_torch 설치
    uv run python -m src.winclip --data src/Dataset
"""

import json
import warnings
from pathlib import Path

import numpy as np

from .features.torch_maps import device, gaussian_blur, to_tensor, upsample
from .paths import ARTIFACTS, ROOT

FOLDER = ARTIFACTS / "winclip"
ARCH, PRETRAINED = "ViT-B-16-plus-240", "laion400m_e32"
SIZE, PATCH = 240, 16
GRID = SIZE // PATCH                                    # 15
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

PROMPTS = ROOT / "prompts" / "winclip.json"       # 문장은 전부 이 파일에 있음. 여기서 고칠 것
_KEYS = ("obj", "templates", "normal", "anomaly", "sentences",
         "describe_template", "describe_normal", "defect_words")


def load_prompts(path=PROMPTS):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_prompts(category, override=None, path=PROMPTS):
    """파일의 공통 설정 <- categories.<category> <- override 순으로 덮어써서 실제 문장을 만듦.

    Returns:
        {"obj", "normal": [문장...], "anomaly": [문장...], "describe_normal": 문장,
         "defects": {결함 이름: 문장}}  (저장·비교하기 쉬운 평평한 형태)
    """
    f = load_prompts(path)
    cfg = {k: f[k] for k in _KEYS if k in f}
    cfg.update(f.get("categories", {}).get(category, {}))
    cfg.update(override or {})
    obj = cfg.get("obj", "object")

    def compose(states):
        return [t.format(s.format(obj)) for s in states for t in cfg["templates"]]

    sent = cfg.get("sentences")
    normal = [s.format(obj) for s in sent["normal"]] if sent else compose(cfg["normal"])
    anomaly = [s.format(obj) for s in sent["anomaly"]] if sent else compose(cfg["anomaly"])
    if not normal or not anomaly:
        raise ValueError(f"{category}: 정상/이상 문장이 비어 있음")
    return {"obj": obj, "normal": normal, "anomaly": anomaly,
            "describe_normal": cfg["describe_normal"].format(obj=obj),
            "defects": {k: cfg["describe_template"].format(obj=obj, defect=v)
                        for k, v in cfg["defect_words"].items()}}


_CLIP = None


def _clip():
    """CLIP 은 무거우니 한 번만 만들어 모든 카테고리가 같이 씀."""
    global _CLIP
    if _CLIP is None:
        try:
            import open_clip
        except ImportError as e:
            raise ImportError("open_clip_torch 가 없음. uv sync --group clip 으로 설치할 것") from e
        model, _, _ = open_clip.create_model_and_transforms(ARCH, pretrained=PRETRAINED)
        model = model.to(device()).eval().requires_grad_(False)
        _CLIP = (model, open_clip.get_tokenizer(ARCH))
    return _CLIP


def torch_cat_chunks(fn, items, size=256):
    """문장이 많아도 메모리가 넘치지 않게 나눠서 인코딩."""
    import torch

    return torch.cat([fn(items[i:i + size]) for i in range(0, len(items), size)])


def _windows(k):
    """k x k 창의 패치 번호 (nW, k*k) 와 창 -> 패치 덮음 행렬 (nW, 225)."""
    idx = []
    for y in range(GRID - k + 1):
        for x in range(GRID - k + 1):
            idx.append([(y + dy) * GRID + (x + dx) for dy in range(k) for dx in range(k)])
    idx = np.array(idx)
    cover = np.zeros((len(idx), GRID * GRID), np.float32)
    np.put_along_axis(cover, idx, 1.0, axis=1)
    return idx, cover


class WinCLIP:
    """WinCLIP+ (shots > 0) 또는 WinCLIP zero-shot (shots = 0).

    Args:
        category: prompts/winclip.json 에서 문장을 찾을 카테고리.
        prompts: 파일 설정 위에 덮어쓸 값. {"obj": "white round tablet"} 처럼 일부만 줘도 됨.
            resolve_prompts 가 만든 평평한 형태({"normal": [...], "anomaly": [...], ...})를
            주면 파일을 보지 않고 그대로 씀 (불러올 때).
        shots: 기억해 둘 정상 이미지 수 (논문은 1/2/4, 기본 16).
        fusion: "znorm" (기본) 이면 두 점수를 train 정상 기준으로 눈금을 맞춘 뒤 평균,
            "avg" 면 논문처럼 그냥 평균. shots=0 이면 상관없음.
        held: znorm 눈금을 잴 train 정상 장수 (기억에 안 쓴 것).
        scales: 창 크기 (패치 단위).
        sigma: 맵 가우시안 블러 세기(px).
        chunk: 창 시퀀스를 한 번에 몇 개씩 통과시킬지. GPU 메모리에 맞춰 줄일 것.
        amp: 기울기가 없는 계산을 fp16 으로 (약 3배 빠름). 기억(memory)은 fp32 로 만듦.
    """

    ig_batch = 2          # IG 한 번에 몇 step 을 같이 미분할지. 창 수백 개라 메모리를 많이 씀

    def __init__(self, category=None, prompts=None, shots=16, fusion="znorm", held=60,
                 scales=(2, 3), sigma=4.0, seed=0, chunk=8192, amp=True):
        if fusion not in ("znorm", "avg"):
            raise ValueError(f"fusion 은 'znorm' 또는 'avg': {fusion!r}")
        self.category, self.shots, self.scales = category, shots, tuple(scales)
        self.fusion, self.held = fusion, held
        self.norm = None            # znorm 눈금 {"zs_img"|"few_img"|"zs_map"|"few_map": (평균, 표준편차)}
        self._held = None           # 눈금을 잰 train 정상의 임베딩 (문장이 바뀌면 다시 잼)
        self.amp = amp
        if prompts and "defects" in prompts:                 # 이미 풀어 놓은 문장
            self.prompts = prompts
        else:
            self.prompts = resolve_prompts(category, prompts)
        self.obj = self.prompts["obj"]
        self.sigma, self.seed, self.chunk = sigma, seed, chunk
        self.threshold = None
        self.memory = {}            # 이름("s2", "s3", "patch") -> (m, 640) float32
        self._text = None
        self._win = None

    # ------------------------------------------------------------ CLIP 부품

    def _encode_text(self, prompts):
        import torch

        model, tok = _clip()
        with torch.no_grad():
            e = model.encode_text(tok(prompts).to(device()))
        return e / e.norm(dim=-1, keepdim=True)

    def _class_text(self, sentences):
        e = torch_cat_chunks(self._encode_text, sentences).mean(0)
        return e / e.norm()

    def text(self):
        """(2, 640) [정상, 이상] 텍스트 임베딩. 문장 임베딩을 묶음마다 평균 냄."""
        import torch

        if self._text is None:
            self._text = torch.stack([self._class_text(self.prompts["normal"]),
                                      self._class_text(self.prompts["anomaly"])])
            if self._held is not None:
                self.norm = None    # 문장 쪽 점수가 바뀌니 눈금도 다시 (train 정상이 있을 때만)
        return self._text

    def _window_tensors(self):
        import torch

        if self._win is None:
            dev = device()
            self._win = {}
            for k in self.scales:
                idx, cover = _windows(k)
                self._win[k] = (torch.as_tensor(idx + 1, device=dev),        # +1: [CLS] 다음부터
                                torch.as_tensor(cover, device=dev))
        return self._win

    def _embed(self, x):
        """(n, 3, H, W) [0, 1] -> 이미지 임베딩 (n, 640), 패치 임베딩 (n, 225, 640),
        창 임베딩 {k: (n, nW, 640)}. 모두 L2 정규화."""
        import torch
        import torch.nn.functional as F

        model, _ = _clip()
        v = model.visual
        mean = torch.as_tensor(CLIP_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.as_tensor(CLIP_STD, device=x.device).view(1, 3, 1, 1)
        x = F.interpolate(x, size=(SIZE, SIZE), mode="bicubic", align_corners=False,
                          antialias=True)
        tokens = v._embeds((x - mean) / std)                    # (n, 226, D), ln_pre 까지

        def head(t):                                            # 트랜스포머 뒤 [CLS] -> 투영
            return v.ln_post(t) @ v.proj

        full = v.transformer(tokens)
        out_img = head(full[:, 0])
        out_patch = head(full[:, 1:])

        n, D = tokens.shape[0], tokens.shape[2]
        cls = tokens[:, :1]
        out_win = {}
        for k, (idx, _) in self._window_tensors().items():
            nw = idx.shape[0]
            seq = torch.cat([cls.unsqueeze(1).expand(n, nw, 1, D), tokens[:, idx]], dim=2)
            seq = seq.reshape(n * nw, -1, D)                    # (n*nW, 1+k*k, D)
            emb = [head(v.transformer(seq[i:i + self.chunk])[:, 0])
                   for i in range(0, len(seq), self.chunk)]
            out_win[k] = torch.cat(emb).reshape(n, nw, -1)

        norm = lambda e: e / e.norm(dim=-1, keepdim=True)
        return norm(out_img), norm(out_patch), {k: norm(e) for k, e in out_win.items()}

    # ------------------------------------------------------------ 학습 = 정상 k 장 기억

    def fit(self, images):
        import torch

        self.memory = {}
        if self.shots:
            pick = np.sort(np.random.default_rng(self.seed).choice(
                len(images), min(self.shots, len(images)), replace=False))
            self.shot_index = pick.tolist()
            with torch.no_grad():
                _, patch, win = self._embed(to_tensor(images[pick]))
            self.memory["patch"] = patch.reshape(-1, patch.shape[-1])
            for k, e in win.items():
                self.memory[f"s{k}"] = e.reshape(-1, e.shape[-1])
            if self.fusion == "znorm":
                used = set(pick.tolist())                    # 기억에 쓴 사진은 빼고 뒤에서부터
                rest = [i for i in range(len(images) - 1, -1, -1) if i not in used][:self.held]
                if len(rest) < 2:
                    raise ValueError(f"znorm 에 train 정상이 모자람 ({len(images)}장, shots {self.shots})")
                self._held = []
                with torch.no_grad():
                    for i in range(0, len(rest), 16):
                        img, patch, win = self.embed(to_tensor(images[rest[i:i + 16]]))
                        self._held.append((img.half(), patch.half(), {k: e.half() for k, e in win.items()}))
                self.norm = None
                self._norm_stats()
        return self

    def _norm_stats(self):
        """znorm 눈금: 기억에 안 쓴 train 정상에서 네 점수의 평균·표준편차."""
        import torch

        if self.norm is None:
            if self._held is None:
                raise RuntimeError("znorm 눈금이 없음. fit 으로 다시 만들 것")
            outs = []
            with torch.no_grad():
                for img, patch, win in self._held:
                    outs.append(self._parts(img, patch, win))
            names = ("zs_map", "few_map", "zs_img", "few_img")
            self.norm = {}
            for j, name in enumerate(names):
                v = torch.cat([o[j].reshape(-1) for o in outs]).float()
                self.norm[name] = (float(v.mean()), float(v.std(unbiased=False)) + 1e-8)
        return self.norm

    # ------------------------------------------------------------ 채점 (미분 가능)

    @staticmethod
    def _harmonic(win_scores, cover):
        """(n, nW) 창 점수 -> (n, 225) 패치 점수. 패치를 덮는 창들의 조화평균."""
        inv = 1.0 / win_scores.clamp_min(1e-6)
        return cover.sum(0) / (inv @ cover)

    def _forward(self, x):
        """(n, 3, 256, 256) [0, 1] -> 맵 (n, 256, 256), 점수 (n,).

        기울기가 필요 없을 때(채점, occlusion, deletion)는 CLIP 을 fp16 으로 돌림. IG 는 fp32.
        """
        import torch

        return self._score(*self.embed(x))

    def embed(self, x):
        """이미지 쪽 계산만. 문장을 바꿔 가며 비교할 때 이걸 한 번만 해 두고 _score 를 반복함."""
        import torch

        amp = self.amp and x.is_cuda and not torch.is_grad_enabled()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return self._embed(x)

    def _score(self, img, patch, win, use_memory=True):
        """임베딩 -> 맵 (n, 256, 256), 점수 (n,). use_memory=False 면 zero-shot 만."""
        zm, fm, zs, fs = self._parts(img, patch, win, use_memory)
        if fm is None:
            return zm, zs
        if self.fusion == "avg":
            return (zm + fm) / 2, (zs + fs) / 2
        st = self._norm_stats()
        z = lambda x, k: (x - st[k][0]) / st[k][1]
        return ((z(zm, "zs_map") + z(fm, "few_map")) / 2,
                (z(zs, "zs_img") + z(fs, "few_img")) / 2)

    def _parts(self, img, patch, win, use_memory=True):
        """문장 쪽 맵, 기억 쪽 맵 (n, 256, 256), 문장 쪽 점수, 기억 쪽 점수 (n,).
        기억이 없거나 use_memory=False 면 기억 쪽은 None."""
        import torch

        img, patch = img.float(), patch.float()
        win = {k: e.float() for k, e in win.items()}
        text = self.text()
        prob = lambda e: torch.softmax(100.0 * e @ text.T, dim=-1)[..., 1]   # 이상 확률

        n = img.shape[0]
        p_img = prob(img)                                                    # (n,)
        covers = {k: c for k, (_, c) in self._window_tensors().items()}

        zs = [self._harmonic(prob(win[k]), covers[k]) for k in self.scales]
        zs.append(p_img[:, None].expand(n, GRID * GRID))
        zs = torch.stack(zs)                                                 # (S, n, 225)
        zero = zs.shape[0] / (1.0 / zs.clamp_min(1e-6)).sum(0)               # 조화평균

        if self.memory and use_memory:
            fs = []
            for k in self.scales:
                m = self.memory[f"s{k}"]
                d = (1 - (win[k] @ m.T).amax(-1)) / 2                        # (n, nW)
                fs.append(self._harmonic(d.clamp_min(1e-6), covers[k]))
            fs.append((1 - (patch @ self.memory["patch"].T).amax(-1)) / 2)
            few = torch.stack(fs).mean(0)
        else:
            few = None

        to_map = lambda g: gaussian_blur(upsample(g.reshape(n, GRID, GRID)), self.sigma)
        if few is None:
            return to_map(zero), None, p_img, None
        return to_map(zero), to_map(few), p_img, few.amax(-1)

    def score_map_torch(self, x):
        return self._forward(x)[0]

    def score_torch(self, x):
        return self._forward(x)[1]

    def _run(self, images, batch=16):
        import torch

        maps, scores = [], []
        with torch.no_grad():
            for i in range(0, len(images), batch):
                m, s = self._forward(to_tensor(images[i:i + batch]))
                maps.append(m.cpu().numpy())
                scores.append(s.cpu().numpy())
        return np.concatenate(maps).astype(np.float32), np.concatenate(scores).astype(float)

    def score_map(self, images):
        return self._run(images)[0]

    def score(self, images):
        return self._run(images)[1]

    # ------------------------------------------------------------ 말로 하는 해석

    def describe(self, image, top=3):
        """맵이 가장 높은 곳의 창이 어떤 결함 문장에 가까운지.

        문장은 prompts/winclip.json 의 describe_template x defect_words + describe_normal.

        Returns:
            {"box": (y0, x0, y1, x1) 256 기준 px, "window": "s2"/"s3",
             "words": [(결함 이름, 확률), ...] 상위 top 개, "flawless": 정상 문장 확률}
        """
        import torch

        defects = self.prompts["defects"]
        names = list(defects)
        t = self._encode_text([defects[w] for w in names] + [self.prompts["describe_normal"]])

        # 맵이 가장 높은 곳을 가운데에 둔 가장 큰 창을 씀 (맵과 같은 곳을 설명하도록)
        x = to_tensor(image[None])
        with torch.no_grad():
            heat = self.score_map_torch(x)[0]
            _, _, win = self._embed(x)
        py, px = np.unravel_index(int(heat.argmax()), heat.shape)
        py, px = int(py * GRID / heat.shape[0]), int(px * GRID / heat.shape[1])
        k = max(self.scales)
        y0 = min(max(py - k // 2, 0), GRID - k)
        x0 = min(max(px - k // 2, 0), GRID - k)
        j = y0 * (GRID - k + 1) + x0                                         # _windows 의 순서
        with torch.no_grad():
            probs = torch.softmax(100.0 * win[k][0, j] @ t.T, -1).cpu().numpy()

        idx, _ = _windows(k)
        ys, xs = np.divmod(idx[j], GRID)
        s = 256 / GRID
        box = (int(ys.min() * s), int(xs.min() * s), int((ys.max() + 1) * s), int((xs.max() + 1) * s))
        order = np.argsort(-probs[:-1])[:top]
        return {"box": box, "window": f"s{k}",
                "words": [(names[i], float(probs[i])) for i in order],
                "flawless": float(probs[-1])}

    # ------------------------------------------------------------ 저장과 불러오기

    def config(self):
        return {"category": self.category, "shots": self.shots, "fusion": self.fusion,
                "held": self.held, "scales": list(self.scales), "sigma": self.sigma,
                "seed": self.seed, "prompts": self.prompts}

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "memory.npz",
                 **{k: v.cpu().numpy().astype(np.float16) for k, v in self.memory.items()})
        (folder / "config.json").write_text(json.dumps(self.config(), ensure_ascii=False, indent=1),
                                            encoding="utf-8")
        norm = folder / "norm.json"
        if self.memory and self.fusion == "znorm":
            norm.write_text(json.dumps(self._norm_stats(), indent=1))
        elif norm.exists():
            norm.unlink()

    @classmethod
    def load(cls, folder):
        """저장할 때 쓴 문장으로 불러옴. prompts/winclip.json 이 그 뒤에 바뀌었으면 경고."""
        import torch

        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if "prompts" not in cfg:                              # 문장을 저장하기 전 형식
            cfg["prompts"] = {"obj": cfg.pop("obj")} if "obj" in cfg else None
        elif cfg["prompts"] != resolve_prompts(cfg["category"]):
            warnings.warn(f"{folder.name}: prompts/winclip.json 이 저장 뒤에 바뀜. 저장된 문장을 씀. "
                          "새 문장을 쓰려면 python -m src.winclip 으로 다시 저장할 것 (임계값도 다시 정함)")
        cfg.setdefault("fusion", "avg")                       # 눈금 맞추기 전에 저장한 모델
        m = cls(**cfg)
        z = np.load(folder / "memory.npz")
        m.memory = {k: torch.from_numpy(z[k].astype(np.float32)).to(device()) for k in z.files}
        if m.memory and m.fusion == "znorm":
            m.norm = {k: tuple(v) for k, v in
                      json.loads((folder / "norm.json").read_text()).items()}
        thr = folder / "threshold.json"
        if thr.exists():
            m.threshold = float(json.loads(thr.read_text())["threshold"])
        return m


def best_f1_threshold(scores, labels):
    """val 점수에서 F1 이 가장 높은 임계값과 그 F1. 경계에 붙지 않게 바로 아래 점수와의 중간을 씀.

    WinCLIP 이 다른 모델 코드 없이 혼자 돌도록 여기 둠.
    """
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    cand = np.unique(scores)
    best, best_thr = -1.0, float(cand[-1])
    for t in cand:
        p = scores >= t
        tp = int((p & (labels == 1)).sum())
        f1 = 2 * tp / (p.sum() + labels.sum()) if tp else 0.0
        if f1 > best + 1e-12:
            best, best_thr = f1, float(t)
    below = cand[cand < best_thr]
    thr = (best_thr + below[-1]) / 2 if len(below) else best_thr
    return float(thr), float(best)


def calibrate(model, cat, batch=16):
    """val 점수로 F1 최대 임계값."""
    scores = np.concatenate([model.score(x) for _, x in cat.batches(cat.val, batch)])
    return best_f1_threshold(scores, cat.val.is_anomaly.to_numpy())


if __name__ == "__main__":
    # uv run python -m src.winclip --data src/Dataset [--categories agri_01 ...] [--shots 4]
    #   카테고리마다 정상 k 장 기억 -> 저장 -> val 로 임계값 -> val 채점
    import argparse
    import time

    import pandas as pd

    from .data import Dataset
    from .evaluate import predict, report

    ap = argparse.ArgumentParser(description="WinCLIP(+) 학습·보정·채점")
    ap.add_argument("--data")
    ap.add_argument("--categories", nargs="+")
    ap.add_argument("--shots", type=int, default=16, help="0 이면 zero-shot")
    ap.add_argument("--fusion", default="znorm", choices=["znorm", "avg"],
                    help="znorm: train 정상 기준으로 눈금을 맞춰 합침 (기본), avg: 논문처럼 평균")
    ap.add_argument("--limit", type=int, help="val 을 카테고리당 몇 장만 (빠르게 볼 때)")
    ap.add_argument("--table", help="카테고리별 지표 csv")
    args = ap.parse_args()

    ds = Dataset(args.data, args.categories)
    out = FOLDER if args.shots else FOLDER.with_name("winclip_zeroshot")
    rows = []
    for name in args.categories or ds.categories:
        t0 = time.time()
        cat = ds.category(name)
        model = WinCLIP(name, shots=args.shots, fusion=args.fusion).fit(cat.images("train"))
        thr, vf1 = calibrate(model, cat)
        model.threshold = thr
        model.save(out / name)
        (out / name / "threshold.json").write_text(json.dumps({"threshold": thr, "val_f1": vf1}))
        res, maps, _ = predict(model, cat, "val", args.limit, batch=16)
        r = report(res, cat.masks(res), maps)
        r["final"] = np.nanmean([r["image_auroc"], r["f1"], r["pixel_aupro"]])
        rows.append({"category": name, "obj": model.obj, **r})
        print(f"  {name:8} {model.obj:22} AUROC {r['image_auroc']:.3f}  F1 {r['f1']:.3f}  "
              f"AUPRO {r['pixel_aupro']:.3f}  -> {r['final']:.3f}  ({time.time() - t0:.0f}초)",
              flush=True)
    table = pd.DataFrame(rows).set_index("category")
    cols = ["image_auroc", "f1", "pixel_aupro", "final"]
    print("\n평균", table[cols].mean().round(3).to_dict())
    if args.table:
        table.to_csv(args.table)
