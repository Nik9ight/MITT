"""Procedural image-degradation augmentations for detector training (EXPERIMENT_PLAN v2 B1, RESEARCH_LOG step 30).

Inserted into Ultralytics' training pipeline just before Format (train_det.py --degrade), i.e. after mosaic / perspective /
HSV / flip, on the 640x640 BGR uint8 training image. Each enabled kind fires independently with probability p (default 0.25,
inside the plan's [0.15, 0.3]); boxes are only read (specular placement, smoke plume position), never changed.

  smoke    - 50% diffusion plume: fractal-noise alpha x Gaussian blob centred in / near a tool box (radius 10-35% of the image);
             50% ambient haze: global alpha 0.6 + 0.4 * low-frequency fractal noise. White-grey tint 190-245, alpha_max 0.2-0.7.
             (LSD3K masks are not available, so smoke is procedural; plan v2 §10.)
  specular - 1-6 saturated ellipses (semi-axes 3-25 px, Gaussian falloff), 60% placed inside tool boxes, 40% on tissue; the
             pixel is pushed towards white by the falloff mask.
  blur     - 70% linear motion blur (kernel 5-25 px, random angle), 30% defocus (disk radius 2-6 px).
  fouling  - 2-6 large low-frequency blurred blobs (radius 5-20% of the image; grey / brown / blood tint, alpha 0.2-0.6),
             3-15 droplets / smears (radius 5-30 px) where the image is replaced by a blurred copy, and a contrast loss
             (factor 0.7-0.95 towards the mean).
Randomness uses np.random, which Ultralytics seeds per dataloader worker, so runs are reproducible for a given seed.
"""
import cv2
import numpy as np

KINDS = ("smoke", "specular", "blur", "fouling")


def fractal_noise(h, w, octaves=5, base=3):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        g = base * 2 ** o
        out += amp * cv2.resize(np.random.random((g, g)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.5
    out /= tot
    lo, hi = float(out.min()), float(out.max())
    return (out - lo) / max(hi - lo, 1e-6)


def _blend(img, mask, colour, alpha):
    m = (alpha * mask)[..., None]
    return img * (1 - m) + np.asarray(colour, np.float32)[None, None, :] * m


def _point_in(box, h, w):
    x1, y1, x2, y2 = box
    return (np.clip(np.random.uniform(x1, x2), 0, w - 1), np.clip(np.random.uniform(y1, y2), 0, h - 1))


def smoke(img, boxes):
    h, w = img.shape[:2]
    alpha = np.random.uniform(0.2, 0.7)
    tint = np.random.uniform(190, 245) + np.random.uniform(-5, 5, 3)
    if np.random.random() < 0.5:  # diffusion plume near a tool
        cx, cy = _point_in(boxes[np.random.randint(len(boxes))], h, w) if len(boxes) else (np.random.uniform(0, w), np.random.uniform(0, h))
        r = np.random.uniform(0.10, 0.35) * max(h, w)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
        mask = blob * (0.4 + 0.6 * fractal_noise(h, w))
    else:  # ambient haze
        mask = 0.6 + 0.4 * fractal_noise(h, w, octaves=3, base=2)
    return _blend(img, mask, tint, alpha)


def specular(img, boxes):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    for _ in range(np.random.randint(1, 7)):
        if len(boxes) and np.random.random() < 0.6:
            cx, cy = _point_in(boxes[np.random.randint(len(boxes))], h, w)
        else:
            cx, cy = np.random.uniform(0, w), np.random.uniform(0, h)
        a = np.random.uniform(3, 25); b = a * np.random.uniform(0.3, 1.0)
        one = np.zeros((h, w), np.float32)
        cv2.ellipse(one, (int(cx), int(cy)), (max(int(a), 1), max(int(b), 1)), np.random.uniform(0, 180), 0, 360, 1.0, -1)
        one = cv2.GaussianBlur(one, (0, 0), max(0.5 * b, 1.0))
        one /= max(float(one.max()), 1e-6)
        mask = np.maximum(mask, one)
    return img + (255.0 - img) * mask[..., None]


def blur(img, boxes):
    if np.random.random() < 0.7:  # linear motion blur
        L = np.random.randint(5, 26)
        k = np.zeros((L, L), np.float32); k[L // 2, :] = 1.0
        R = cv2.getRotationMatrix2D(((L - 1) / 2, (L - 1) / 2), np.random.uniform(0, 180), 1.0)
        k = cv2.warpAffine(k, R, (L, L))
    else:  # defocus
        r = np.random.randint(2, 7)
        k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
        cv2.circle(k, (r, r), r, 1.0, -1)
    return cv2.filter2D(img, -1, k / max(float(k.sum()), 1e-6))


def fouling(img, boxes):
    h, w = img.shape[:2]
    colours = [(150, 150, 150), (60, 90, 130), (40, 40, 140)]  # BGR: grey, brown, blood
    blobs = np.zeros((h, w), np.float32)
    for _ in range(np.random.randint(2, 7)):
        r = np.random.uniform(0.05, 0.20) * max(h, w)
        cv2.circle(blobs, (int(np.random.uniform(0, w)), int(np.random.uniform(0, h))), int(r), 1.0, -1)
    blobs = cv2.GaussianBlur(blobs, (0, 0), 0.25 * max(h, w) * 0.2)
    blobs /= max(float(blobs.max()), 1e-6)
    out = _blend(img, blobs, colours[np.random.randint(len(colours))], np.random.uniform(0.2, 0.6))
    drops = np.zeros((h, w), np.float32)
    for _ in range(np.random.randint(3, 16)):
        cx, cy = int(np.random.uniform(0, w)), int(np.random.uniform(0, h))
        a = np.random.uniform(5, 30)
        cv2.ellipse(drops, (cx, cy), (int(a), max(int(a * np.random.uniform(0.3, 1.0)), 1)), np.random.uniform(0, 180), 0, 360, 1.0, -1)
    drops = cv2.GaussianBlur(drops, (0, 0), 2.0)[..., None]
    soft = cv2.GaussianBlur(out, (0, 0), np.random.uniform(5, 10))
    out = out * (1 - drops) + soft * drops
    mean = out.mean(axis=(0, 1), keepdims=True)
    return mean + (out - mean) * np.random.uniform(0.7, 0.95)


FN = dict(smoke=smoke, specular=specular, blur=blur, fouling=fouling)


def field_of_view(img, thr=12):
    """Soft mask of the endoscope's field of view: everything but the (near-)black border / letterbox padding."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    m = g > thr
    if img.ndim == 3:  # Ultralytics' mosaic / perspective padding is exactly (114, 114, 114): not part of any image either
        m &= ~np.all(img == 114, axis=2)
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3.0)


class DegradeAug:
    """Ultralytics-compatible transform: labels dict in, labels dict out (only labels["img"] changes)."""

    def __init__(self, kinds, p=0.25):
        assert kinds and all(k in KINDS for k in kinds), kinds
        self.kinds, self.p = [k for k in KINDS if k in kinds], p  # fixed order

    def __call__(self, labels):
        img = labels["img"]
        h, w = img.shape[:2]
        boxes = np.zeros((0, 4), np.float32)
        inst = labels.get("instances")
        if inst is not None and len(inst):
            inst.convert_bbox("xyxy")
            inst.denormalize(w, h)  # no-op if already in pixels; Format converts back
            boxes = inst.bboxes.copy()
        src = img.astype(np.float32)
        out, done = src, False
        for k in self.kinds:
            if np.random.random() < self.p:
                out, done = FN[k](out, boxes), True
        if done:
            fov = field_of_view(img)[..., None]  # degradations stay inside the endoscope's circular image
            labels["img"] = np.clip(src * (1 - fov) + out * fov, 0, 255).astype(np.uint8)
        return labels

    def __repr__(self):
        return f"DegradeAug(kinds={self.kinds}, p={self.p})"


def install(kinds, p=0.25):
    """Patch YOLODataset.build_transforms so every TRAINING dataset (also after close_mosaic rebuilds it) gets DegradeAug
    just before Format. Validation datasets (augment=False) are untouched. Must run before the trainer builds its loaders."""
    from ultralytics.data.dataset import YOLODataset
    orig = YOLODataset.build_transforms
    if getattr(orig, "_degrade", False):
        return

    def build_transforms(self, hyp=None):
        t = orig(self, hyp)
        if self.augment:
            t.insert(len(t.transforms) - 1, DegradeAug(kinds, p))
        return t

    build_transforms._degrade = True
    YOLODataset.build_transforms = build_transforms


def preview(out_png, kinds, n=8, seed=0):
    """Contact sheet of train frames with each kind forced on (p = 1), for visual inspection. Reads the YD2 symlinks."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paths
    np.random.seed(seed)
    imgs = sorted((paths.YOLO_DS / "YD2_remap" / "images" / "train").glob("*.png"))
    pick = [imgs[i] for i in np.random.choice(len(imgs), n, replace=False)]
    rows = []
    for pth in pick:
        im = cv2.resize(cv2.imread(str(pth)), (427, 240))
        lab = pth.parent.parent.parent / "labels" / "train" / (pth.stem + ".txt")
        bx = []
        for ln in open(lab):
            if ln.strip():
                _, cx, cy, bw, bh = map(float, ln.split())
                bx.append([(cx - bw / 2) * 427, (cy - bh / 2) * 240, (cx + bw / 2) * 427, (cy + bh / 2) * 240])
        bx = np.array(bx, np.float32).reshape(-1, 4)
        fov = field_of_view(im)[..., None]
        row = [im] + [np.clip(im * (1 - fov) + FN[k](im.astype(np.float32), bx) * fov, 0, 255).astype(np.uint8) for k in kinds]
        rows.append(np.concatenate(row, 1))
    cv2.imwrite(str(out_png), np.concatenate(rows, 0))
