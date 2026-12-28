"""Make the swapped face fit the style of the picture around it: skin colour, light, shading and amount of detail.

Swap models and restorers were trained on photos, so on a painting, a render or a cartoon the new face comes out with
photo skin. The face that was there before the swap shows how the picture draws one, so its colours, its shading steps
and its detail level are measured and given to the new face. The shapes, which carry who it is, stay new.
"""

from __future__ import annotations

import cv2
import numpy as np

GROUPS = ((2, 3), (4, 5), (12, 13), (11,), (7, 8))  # brows, eyes, lips, inner mouth, ears in the parser's labels
SKIN = (1, 10)
FACE = SKIN + tuple(i for ids in GROUPS for i in ids)
BANDS = (1.0, 2.0, 4.0, 8.0)  # px in the 512 px face crop: pores and grain up to brush strokes
_LINES = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))


def match(old: np.ndarray, new: np.ndarray, old_labels: np.ndarray, new_labels: np.ndarray, amount: float) -> np.ndarray:
    """`new` drawn more like `old`. Both are RGB face crops of the same place, 0..255; amount 0..1."""
    amount = float(np.clip(amount, 0, 1))
    skin_old, skin_new = _inside(old_labels, SKIN, 4), _inside(new_labels, SKIN, 4)
    if amount <= 0 or min(skin_old.sum(), skin_new.sum()) < 2000:
        return new
    a, b = _lab(old), _lab(new)
    out = _detail(a, b, skin_old, skin_new)
    soft = cv2.GaussianBlur(np.isin(new_labels, SKIN).astype(np.float32), (0, 0), 2.5)[..., None]
    out = _skin(a, out, skin_old, skin_new) * soft + out * (1 - soft)
    for ids in GROUPS:
        was, now = np.isin(old_labels, ids), np.isin(new_labels, ids)
        if min(was.sum(), now.sum()) < 60:
            continue
        weight = cv2.GaussianBlur(now.astype(np.float32), (0, 0), 2.5)[..., None]
        out = _tone(a[was], out, now) * weight + out * (1 - weight)
    rgb = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_LAB2RGB).clip(0, 1) * 255
    return new * (1 - amount) + rgb * amount


def _lab(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image.astype(np.float32).clip(0, 255) / 255, cv2.COLOR_RGB2LAB)


def _inside(labels: np.ndarray, ids, margin: int) -> np.ndarray:
    kernel = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
    return cv2.erode(np.isin(labels, ids).astype(np.uint8), kernel, borderValue=0) > 0


def _plain(skin: np.ndarray) -> np.ndarray:
    inner = cv2.erode(skin.astype(np.uint8), _LINES) > 0
    return inner if inner.sum() > 2000 else skin


def _bands(light: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    out, rest = [], light
    for sigma in BANDS:
        smooth = cv2.GaussianBlur(light, (0, 0), sigma)
        out.append(rest - smooth)
        rest = smooth
    return out, rest


def _detail(a: np.ndarray, b: np.ndarray, skin_a: np.ndarray, skin_b: np.ndarray) -> np.ndarray:
    """The new face with as much texture, size by size, as the old one had: less on flat colour, more on a grainy photo."""
    out = b.copy()
    soft = cv2.GaussianBlur(skin_b.astype(np.float32), (0, 0), 3)
    for c in range(3):
        old_bands, _ = _bands(a[..., c])
        new_bands, rest = _bands(b[..., c])
        for old_band, new_band in zip(old_bands, new_bands):
            # the middle of the distribution: a wrinkle or an outline must not count as texture
            gain = np.clip(_spread(old_band[skin_a]) / (_spread(new_band[skin_b]) + 0.05), 0.15, 2.0)
            rest = rest + new_band * (1 + (gain - 1) * soft)
        out[..., c] = rest
    return out


def _spread(values: np.ndarray) -> float:
    return float(np.percentile(np.abs(values), 70))


def _skin(a: np.ndarray, b: np.ndarray, skin_a: np.ndarray, skin_b: np.ndarray) -> np.ndarray:
    out = b.copy()
    # shading steps: the light of the skin gets the same distribution, so cel shading falls into its few tones again.
    # Drawn outlines are not shading: closing removes them, and the new face keeps its own lines on top
    shade_a, shade_b = (cv2.morphologyEx(x[..., 0], cv2.MORPH_CLOSE, _LINES) for x in (a, b))
    shade_b = cv2.bilateralFilter(shade_b, 0, 6, 5)
    # plain skin only, well clear of features: what is darker than that stays as dark as it is
    steps = np.linspace(20, 97, 78)
    skin_a, skin_b = _plain(skin_a), _plain(skin_b)
    curved = _curve(shade_b, np.percentile(shade_b[skin_b], steps), np.percentile(shade_a[skin_a], steps))
    out[..., 0] = b[..., 0] - shade_b + curved
    # colour and the direction of the light: from the same place on the old face
    for c, sigma, share in ((0, 24, 0.6), (1, 12, 1.0), (2, 12, 1.0)):
        out[..., c] += share * (_around(a[..., c], skin_a, sigma) - _around(out[..., c], skin_b, sigma))
    return out


def _curve(x: np.ndarray, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    old = np.maximum.accumulate(old + np.arange(len(old)) * 1e-4)
    return np.interp(x, old, new).astype(np.float32) + np.minimum(x - old[0], 0) + np.maximum(x - old[-1], 0)


def _around(values: np.ndarray, where: np.ndarray, sigma: float) -> np.ndarray:
    weight = where.astype(np.float32)
    middle = float(values[where].mean())
    return (cv2.GaussianBlur(values * weight, (0, 0), sigma) + 0.02 * middle) / (cv2.GaussianBlur(weight, (0, 0), sigma) + 0.02)


def _tone(old: np.ndarray, new: np.ndarray, now: np.ndarray) -> np.ndarray:
    """Mean and contrast of one feature."""
    mean, spread = new[now].mean(0), new[now].std(0) + 0.5
    gain = np.clip((old.std(0) + 0.5) / spread, 0.6, 1.3)
    return (new - mean) * gain + old.mean(0)
