"""Crop-space masks: feathered box, XSeg occlusion and BiSeNet face-parsing regions."""

from __future__ import annotations

import cv2
import numpy as np

from . import runtime

# CelebAMask-HQ label ids produced by the BiSeNet face parsers.
REGIONS = {
    "skin": 1,
    "left-eyebrow": 2,
    "right-eyebrow": 3,
    "left-eye": 4,
    "right-eye": 5,
    "glasses": 6,
    "nose": 10,
    "mouth": 11,
    "upper-lip": 12,
    "lower-lip": 13,
    "hair": 17,
}
DEFAULT_REGIONS = ["skin", "left-eyebrow", "right-eyebrow", "left-eye", "right-eye", "glasses", "nose", "mouth",
                   "upper-lip", "lower-lip"]


def _feather(mask: np.ndarray, sigma: float) -> np.ndarray:
    """Soft edge that stays at 1 inside the shape (blur, then re-stretch the upper half)."""
    if sigma <= 0:
        return mask.clip(0, 1)
    return ((cv2.GaussianBlur(mask.clip(0, 1), (0, 0), sigma).clip(0.5, 1) - 0.5) * 2).astype(np.float32)


def box_mask(size: int, blur: float = 0.3, padding: tuple[int, int, int, int] = (0, 0, 0, 0)) -> np.ndarray:
    """Rectangle covering the crop with feathered edges.

    blur: 0..1 fraction of half the crop used as feather; padding: top, right, bottom, left in percent.
    """
    blur_px = int(size * 0.5 * blur)
    edge = max(blur_px // 2, 1)
    m = np.ones((size, size), dtype=np.float32)
    t, r, b, lft = padding
    m[: max(edge, int(size * t / 100)), :] = 0
    m[-max(edge, int(size * b / 100)):, :] = 0
    m[:, : max(edge, int(size * lft / 100))] = 0
    m[:, -max(edge, int(size * r / 100)):] = 0
    if blur_px > 0:
        m = cv2.GaussianBlur(m, (0, 0), blur_px * 0.25)
    return m


def occlusion_mask(crop: np.ndarray, model: str = "xseg_1", progress=None) -> np.ndarray:
    """1 where the face is visible, 0 where hands, hair, objects cover it."""
    sess = runtime.session(model, progress)
    size = crop.shape[0]
    x = cv2.resize(crop.astype(np.float32), (256, 256))[:, :, ::-1] / 255.0  # XSeg expects BGR
    out = sess.run(None, {sess.get_inputs()[0].name: x[None].astype(np.float32)})[0][0]
    m = cv2.resize(out.reshape(256, 256).clip(0, 1).astype(np.float32), (size, size))
    return _feather(m, 5 * size / 256)


def parse(crop: np.ndarray, model: str = "bisenet_resnet_34", progress=None) -> np.ndarray:
    """Per-pixel CelebAMask label map at crop size."""
    sess = runtime.session(model, progress)
    size = crop.shape[0]
    x = cv2.resize(crop.astype(np.float32), (512, 512)) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    logits = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    labels = logits.argmax(0).astype(np.uint8)
    return cv2.resize(labels, (size, size), interpolation=cv2.INTER_NEAREST)


def region_mask(labels: np.ndarray, regions: list[str], dilate: int = 0) -> np.ndarray:
    ids = [REGIONS[r] for r in regions if r in REGIONS]
    m = np.isin(labels, ids).astype(np.float32)
    if dilate:
        k = abs(int(dilate))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        m = cv2.dilate(m, kernel) if dilate > 0 else cv2.erode(m, kernel)
    return _feather(m, 5 * labels.shape[0] / 256)


KEEP = ("eyes", "mouth", "markings", "relief", "accessories", "headwear")  # what of the picture a swap can leave as it is
KEEP_CROP = ("ffhq_512", 512)  # the crop the face parsers were trained on; also covers everything a restorer repaints
_ELLIPSE = {k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)) for k in range(1, 25)}
_NOT_FACE = (0, 9, 15, 16, 17, 18)  # background, earring, necklace, clothes, hair, hat: where horns end up


def keep_mask(crop: np.ndarray, labels: np.ndarray, keep, sensitivity: float = 0.5) -> np.ndarray:
    """1 where the picture itself should stay: its eyes, its markings, and what stands in front of or around the face.

    crop: the untouched target face in KEEP_CROP; labels: `parse` of it; sensitivity: 0..1, for the markings only.
    """
    out = np.zeros(labels.shape, dtype=np.float32)
    if "eyes" in keep:
        out = np.maximum(out, cv2.dilate(np.isin(labels, (4, 5)).astype(np.float32), _ELLIPSE[5]))
    if "mouth" in keep:  # with the lips: fangs and tusks lie over them
        out = np.maximum(out, cv2.dilate(np.isin(labels, (11, 12, 13)).astype(np.float32), _ELLIPSE[6]))
    if "headwear" in keep:
        out = np.maximum(out, np.isin(labels, _NOT_FACE).astype(np.float32))
    if "markings" in keep:
        out = np.maximum(out, _markings(crop, labels, sensitivity))
    if "accessories" in keep:
        out = np.maximum(out, cv2.dilate(np.isin(labels, (9, 15)).astype(np.float32), _ELLIPSE[3]))
        out = np.maximum(out, _glasses(crop, labels))
        out = np.maximum(out, _piercings(crop, labels, sensitivity))
    return cv2.GaussianBlur(out, (0, 0), 2.5).clip(0, 1)


def relief(crop: np.ndarray, new: np.ndarray, labels: np.ndarray, sigma: float = 14) -> tuple[np.ndarray, np.ndarray]:
    """`new` with the light and dark relief of `crop` on its skin: ridges, scales, raised scars and folds have the colour
    of the skin, so no colour test finds them. The features stay new. Returns (image, mask to paste it with)."""
    skin = (labels == 1).astype(np.float32)  # not the nose: its shape is a large part of who it is
    clear = 1 - cv2.dilate(1 - skin, _ELLIPSE[7], borderValue=0)  # away from eyes, brows, nose, mouth and hair
    weight = cv2.GaussianBlur(clear, (0, 0), sigma) + 1e-3

    def detail(image):  # light around each point, from skin only: a brow or a lip must not leave a halo
        light = cv2.cvtColor(image.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        return light - cv2.GaussianBlur(light * clear, (0, 0), sigma) / weight

    return (new.astype(np.float32) + (detail(crop) - detail(new))[..., None]).clip(0, 255), _feather(clear, 3)


def _markings(crop: np.ndarray, labels: np.ndarray, sensitivity: float) -> np.ndarray:
    """Skin whose colour stands out from the skin around it: tattoos, scars, paint, scales, an extra eye."""
    # features and the outline of the face have their own colours and shadows: stay clear of them
    skin = np.isin(labels, (1, 10)).astype(np.uint8)
    for ids, distance in (((4, 5), 22), ((2, 3), 9), ((11, 12, 13), 14), ((10,), 9), ((6,), 6), (_NOT_FACE + (14,), 14)):
        near = cv2.dilate(np.isin(labels, ids).astype(np.uint8), _ELLIPSE[distance])
        if ids == (10,):  # the bridge is plain skin, the nostrils are dark in every face
            rows = np.flatnonzero(near.any(1))
            if len(rows):
                near[:int(rows[0] + 0.6 * len(rows))] = 0
        skin[near > 0] = 0
    if skin.sum() < 500:
        return np.zeros(labels.shape, dtype=np.float32)
    limit = 40 - 28 * float(np.clip(sensitivity, 0, 1))
    colour, dark, _ = _off_colour(crop, skin, limit)
    return _spots((colour + dark > limit) & (skin > 0), 150)  # not every mole and pimple


def _glasses(crop: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The frame, and the lenses if they are dark or tinted. The parser marks clear lenses as glasses too, but the eyes
    seen through them belong to the swap."""
    glasses = (labels == 6).astype(np.uint8)
    if glasses.sum() < 200:
        return np.zeros(labels.shape, dtype=np.float32)
    whole = cv2.dilate(glasses, _ELLIPSE[3]).astype(np.float32)
    skin = np.isin(labels, (1, 10)).astype(np.uint8)
    if skin.sum() < 500:
        return whole
    colour, dark, _ = _off_colour(crop, skin, 26)
    found = ((colour + dark > 26) & (cv2.dilate(glasses, _ELLIPSE[8]) > 0)).astype(np.uint8)
    for x in (193, 319):  # the crop puts the eyes here
        eye = cv2.ellipse(np.zeros_like(found), (x, 240), (42, 24), 0, 0, 360, 1, -1) > 0
        if found[eye].mean() < 0.85:  # a clear lens
            found[eye] = 0
    _, parts, stats, _ = cv2.connectedComponentsWithStats(found)
    wide = np.flatnonzero(stats[:, cv2.CC_STAT_WIDTH] >= 80)  # not lashes and brow ends
    frame = np.isin(parts, wide[wide > 0]).astype(np.uint8)
    return cv2.dilate(frame, _ELLIPSE[2]).astype(np.float32) if frame.sum() >= 200 else whole


def _piercings(crop: np.ndarray, labels: np.ndarray, sensitivity: float) -> np.ndarray:
    """Studs and rings on the nose, the brows and around the lips, where `_markings` does not look. Metal has another
    colour than skin; nostrils and brow hairs are only darker, so here darkness does not count."""
    skin = np.isin(labels, (1, 10)).astype(np.uint8)
    for ids, distance in (((4, 5), 12), ((2, 3), 6), ((11, 12, 13), 10), (_NOT_FACE + (6, 14), 10)):
        skin[cv2.dilate(np.isin(labels, ids).astype(np.uint8), _ELLIPSE[distance]) > 0] = 0
    if skin.sum() < 500:
        return np.zeros(labels.shape, dtype=np.float32)
    where = np.isin(labels, (1, 2, 3, 10))
    for ids, distance in (((4, 5), 10), ((11, 12, 13), 3), (_NOT_FACE + (6, 14), 10)):
        where &= cv2.dilate(np.isin(labels, ids).astype(np.uint8), _ELLIPSE[distance]) == 0
    limit = 44 - 28 * float(np.clip(sensitivity, 0, 1))
    colour, _, red = _off_colour(crop, skin, limit)
    # the edge of the lips: they are redder than skin and metal is not. Their middle has highlights that look like metal
    lips = cv2.dilate(np.isin(labels, (11, 12, 13)).astype(np.uint8), _ELLIPSE[4])
    edge = (lips > 0) & (cv2.dilate(np.isin(labels, (1, 10)).astype(np.uint8), _ELLIPSE[6]) > 0) & (labels != 11)
    return _spots((colour > limit) & (where | (edge & (red < -0.3 * limit))), 40)


def _off_colour(crop: np.ndarray, skin: np.ndarray, limit: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each point against the plain skin around it: how far off its colour is, how much too dark it is for a fold,
    and how much redder it is."""
    rgb = cv2.GaussianBlur(crop.astype(np.float32), (0, 0), 1.5)
    # plain skin at each point: a wide average that leaves out what stands out
    middle = np.median(rgb[skin > 0], axis=0)
    away = np.abs(rgb - middle).sum(2)
    plain = skin * (away < np.percentile(away[skin > 0], 70)).astype(np.float32)
    for _ in range(3):
        weight = cv2.GaussianBlur(plain, (0, 0), 28) + 1e-4
        base = (cv2.GaussianBlur(rgb * plain[..., None], (0, 0), 28) + 1e-4 * middle) / weight[..., None]
        # light and folds make the same colour brighter or darker: only another colour counts, or one too dark for a fold
        shade = (rgb * base).sum(2) / ((base * base).sum(2) + 1e-6)
        rest = rgb - shade[..., None] * base
        colour = np.linalg.norm(rest, axis=2)
        dark = 160 * np.maximum(0.72 - shade, 0)
        plain = skin * (colour + dark < limit * 0.7).astype(np.float32)
    return colour, dark, rest[..., 0]


def _spots(found: np.ndarray, smallest: int) -> np.ndarray:
    """The found points as solid spots, without those under `smallest` pixels."""
    found = found.astype(np.uint8)
    _, parts, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(found, _ELLIPSE[3]))
    big = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= smallest + 60)
    found &= np.isin(parts, big[big > 0]).astype(np.uint8)
    return cv2.dilate(found, _ELLIPSE[3]).astype(np.float32)


def combine(masks: list[np.ndarray]) -> np.ndarray:
    if not masks:
        raise ValueError("no masks")
    return np.minimum.reduce([m.astype(np.float32) for m in masks]).clip(0, 1)
