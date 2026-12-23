"""Presets, quick fixes, setting names and pre-generate checks of the Visage Simple panel.

Plain data and functions: no Gradio and no Forge, so the tests can import it.
"""

from __future__ import annotations

import json
import os
import re

from . import analysis, hashes, masks, models

# Section -> settings always in view, settings behind "More"
SECTIONS = {
    "Source": (["source_indexes"], []),
    "Target": (["target_indexes", "sort_order", "gender", "swap_generated", "swap_init"],
               ["detector", "det_threshold", "det_size", "try_rotations", "min_face_size"]),
    "Swap": (["swapper", "pixel_boost", "strength", "color_match"], []),
    "Mask": (["mask_occlusion", "occluder", "keep_mouth", "mask_model", "mask_box", "mask_blur"],
             ["pad_top", "pad_right", "pad_bottom", "pad_left", "mask_region", "region_dilate", "regions"]),
    "Restore": (["restorer", "restorer_visibility", "codeformer_weight", "face_boost", "restore_guard"], []),
    "Refine": (["refine", "refine_denoise", "refine_prompt", "refine_reswap", "refine_texture", "refine_extend_down"],
               ["refine_steps", "refine_padding", "refine_sampler", "refine_scheduler", "refine_cfg", "refine_seed", "refine_negative"]),
}

LABELS = {
    "source_indexes": "Source face index(es)",
    "target_indexes": "Target face index(es)", "sort_order": "Face order", "gender": "Only gender",
    "swap_generated": "Swap in generated image", "swap_init": "Swap in img2img input before generation",
    "detector": "Detector", "det_threshold": "Confidence", "det_size": "Detection size",
    "try_rotations": "Detect rotated / lying faces", "min_face_size": "Ignore faces smaller than (px)",
    "swapper": "Swap model", "pixel_boost": "Pixel boost", "strength": "Identity strength", "color_match": "Match skin tone to target",
    "mask_occlusion": "Occlusion (hands, hair, objects)", "occluder": "Occlusion model", "keep_mouth": "Keep target mouth",
    "mask_model": "Swapper mask (HyperSwap)", "mask_box": "Feathered box", "mask_blur": "Box feather",
    "pad_top": "Pad top %", "pad_right": "Pad right %", "pad_bottom": "Pad bottom %", "pad_left": "Pad left %",
    "mask_region": "Face parsing regions", "region_dilate": "Grow / shrink regions (px)", "regions": "Regions to replace",
    "restorer": "Face restorer", "restorer_visibility": "Visibility", "codeformer_weight": "CodeFormer fidelity",
    "face_boost": "Face boost", "restore_guard": "Likeness guard",
    "refine": "Refine with checkpoint", "refine_denoise": "Denoise", "refine_prompt": "Refine prompt",
    "refine_reswap": "Swap again after refining", "refine_texture": "Keep skin texture", "refine_extend_down": "Extend below the jaw %",
    "refine_steps": "Steps", "refine_padding": "Context padding (px)", "refine_negative": "Refine negative prompt",
    "refine_sampler": "Sampler", "refine_scheduler": "Schedule type", "refine_cfg": "CFG scale", "refine_seed": "Seed",
}

HELP = {
    "source_indexes": "Which face of the source photo. '0,1' sends two people to target faces 0 and 1.",
    "target_indexes": "'0', '0,2', '1-3' or 'all'. Or click faces on the test image.",
    "det_threshold": "Lower it when a face is missed.",
    "pixel_boost": "Sharper face, slower. Matters most for 128 px models.",
    "strength": "0 keeps the target, 1 is the source, above 1 exaggerates the source.",
    "mask_region": "Swaps only the parts you tick.",
    "restorer_visibility": "How much of the restored face shows.",
    "face_boost": "Restores inside the swap crop. Sharper on big faces.",
    "restore_guard": "Eases the restorer when the face drifts from the source. 0 is off, 0.02-0.03 works well.",
    "refine": "One extra small img2img on the face.",
    "refine_denoise": "0.10-0.15 for turbo models, 0.2-0.3 for regular ones.",
    "refine_reswap": "Brings the likeness back and keeps the new light.",
    "refine_texture": "Pores and lashes from the refine. Use 1 with a denoise of 0.4-0.5.",
    "refine_extend_down": "For beards: 30-50, with the beard in the refine prompt.",
}

# What the panel opens with. Upstream's README calls this "Natural" and says it is the default.
BASE = {
    "swapper": "hyperswap_1a_256", "pixel_boost": "2x", "strength": 1.0, "color_match": False,
    "mask_occlusion": False, "occluder": "xseg_1", "keep_mouth": False, "mask_model": True, "mask_box": True, "mask_blur": 0.3,
    "pad_top": 0, "pad_right": 0, "pad_bottom": 0, "pad_left": 0,
    "mask_region": False, "region_dilate": 0, "regions": list(masks.DEFAULT_REGIONS),
    "restorer": "gfpgan_1.4", "restorer_visibility": 0.6, "codeformer_weight": 0.5, "face_boost": False, "restore_guard": 0.0,
    "refine": False, "refine_denoise": 0.15, "refine_reswap": True, "refine_texture": 0.0, "refine_extend_down": 0,
    "refine_steps": 0, "refine_padding": 48,
}
TEXT_KEYS = ["refine_prompt", "refine_negative"]  # yours to write: a preset only fills an empty one
PRESET_KEYS = list(BASE) + TEXT_KEYS
BEARD_PROMPT = "close-up photo of a man with a full beard, detailed beard hair"

# name -> (what it changes from BASE, one line for the panel)
PRESETS = {
    "Natural": ({}, "Cleanest skin and eyes, keeps the expression and the light. Start here."),
    "Likeness": ({"swapper": "inswapper_128"}, "Recognisable at once. Can leave small artefacts such as reddish eyelids."),
    "Older skin": ({"swapper": "hyperswap_1c_256"}, "Keeps wrinkles and stubble."),
    "Full beard": ({"swapper": "hyperswap_1c_256", "refine": True, "refine_denoise": 0.5, "refine_extend_down": 40,
                    "refine_prompt": BEARD_PROMPT},
                   "Swap models stop at the jaw, so your checkpoint draws the rest. Describe the beard in Refine prompt."),
    "Close-up": ({"pixel_boost": "4x", "restorer": "gpen_bfr_1024", "face_boost": True, "refine": True, "refine_denoise": 0.45,
                  "refine_texture": 1.0}, "For a face that fills the picture. Brings back pores and lashes. The slowest preset."),
    "Black and white": ({"color_match": True}, "Matches the tone of the picture. Also for strong colour grading."),
}

# what you see -> (settings it changes, what it did)
FIXES = {
    "It isn't recognisable": ({"swapper": "inswapper_128", "restore_guard": 0.02},
                              "Switched to inswapper 128, the strongest likeness of the usual models, and set the likeness guard to 0.02. "
                              "Three to five source photos of the person help as well."),
    "The face is soft or blurry": ({"pixel_boost": "4x", "restorer": "gpen_bfr_1024", "face_boost": True},
                                   "Pixel boost is now 4x, and GPEN-BFR 1024 runs before the face is pasted back."),
    "It looks pasted on": ({"refine": True, "refine_denoise": 0.25},
                           "Your checkpoint now repaints the face lightly to pick up the light and grain, at denoise 0.25. "
                           "With a turbo model, lower it to 0.10-0.15."),
    "A hand or hair got covered": ({"mask_occlusion": True}, "Hands, hair, glasses and microphones now stay in front of the face."),
    "The skin colour is off": ({"color_match": True}, "The new face now takes its tone from the picture."),
    "The mouth or teeth look odd": ({"keep_mouth": True}, "The mouth now stays as it was generated."),
}

GUIDES = {
    "Source": ["One sharp, front-facing photo is enough. Three to five photos of the same person hold the likeness better.",
               "Two people at once: use one photo that shows both and set the index to <code>0,1</code>. They go to the target faces in the order you list them."],
    "Target": ["Load a test image, then click the faces you want.",
               "<b>large-small</b> numbering can change from one seed to the next. <b>left-right</b> is steadier when people stand side by side.",
               "A face is missed: open More, lower Confidence or turn on rotated faces."],
    "Swap": ["<b>HyperSwap 1A / 1B / 1C</b>: natural, keeps expression and light. 1C keeps wrinkles and stubble.",
             "<b>inswapper 128</b>: strongest likeness, softer. Use boost 2x. <b>AlphaFace</b>: newest, strong likeness.",
             "<b>ReSwapper</b>: keeps more of the target. <b>HiFiFace</b>: keeps the face shape. <b>SimSwap</b>: older models.",
             "<b>GHOST 1 / 2 / 3</b>: the only swap models with a permissive licence."],
    "Mask": ["<b>Occlusion</b> keeps hands, hair, glasses and microphones in front of the face.",
             "<b>Keep target mouth</b> helps with open mouths, teeth and tongues.",
             "A visible edge around the face: raise Box feather."],
    "Restore": ["GFPGAN at 0.6 suits most pictures. GPEN-BFR 1024 with Face boost is sharper for close-ups.",
                "Restorers can make a face generic. A Likeness guard of 0.02-0.03 holds them back."],
    "Refine": ["Picks up the light, grain and style of the picture: denoise 0.2-0.3, or 0.10-0.15 with turbo models.",
               "Skin texture on close-ups: denoise 0.4-0.5 and Keep skin texture at 1.",
               "Full beard: denoise about 0.5, extend 30-50, and describe the beard in the refine prompt."],
}


def applies(key: str, v: dict) -> bool:
    """Whether a setting does anything with the other settings as they are; the panel hides it when not."""
    if key == "occluder":
        return bool(v.get("mask_occlusion"))
    if key == "mask_model":
        return str(v.get("swapper") or "").startswith("hyperswap")
    if key in ("mask_blur", "pad_top", "pad_right", "pad_bottom", "pad_left"):
        return bool(v.get("mask_box"))
    if key in ("region_dilate", "regions"):
        return bool(v.get("mask_region"))
    if key in ("restorer_visibility", "face_boost", "restore_guard"):
        return _has_restorer(v)
    if key == "codeformer_weight":
        return v.get("restorer") == "codeformer"
    if key == "refine_texture":
        return bool(v.get("refine") and v.get("refine_reswap"))
    if key.startswith("refine_"):
        return bool(v.get("refine"))
    return True


def matches(key: str, section: str, query: str) -> bool:
    q = (query or "").strip().lower()
    return not q or q in " ".join((LABELS.get(key, ""), HELP.get(key, ""), key, section)).lower()


def _has_restorer(v: dict) -> bool:
    return v.get("restorer") not in (None, "", "none")


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return set(a or []) == set(b or [])
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return a == b


def preset_values(name: str, user: dict | None = None) -> dict:
    """Every setting of a preset; an unknown name gives Natural."""
    diff = (user or {}).get(name) if name not in PRESETS else PRESETS[name][0]
    return {**BASE, **{k: v for k, v in (diff or {}).items() if k in PRESET_KEYS}}


def preset_note(name: str) -> str:
    return PRESETS[name][1] if name in PRESETS else "Your own preset."


def changed(v: dict, preset: dict) -> list[str]:
    return [k for k in BASE if k in v and not _same(v[k], preset[k])]


def apply_preset(v: dict, preset: dict) -> dict:
    out = {k: preset[k] for k in BASE}
    for k in TEXT_KEYS:
        current = v.get(k) or ""
        mine = current and current != BEARD_PROMPT
        out[k] = current if mine else preset.get(k, "")
    return out


def apply_fixes(selected: list[str], before: list[str], preset: dict) -> tuple[dict, str]:
    """Settings to change after the ticked fixes went from `before` to `selected`, and what to tell the person."""
    out, note = {}, ""
    for name in before or []:
        if name not in (selected or []):
            out.update({k: preset[k] for k in FIXES[name][0]})
            note = "Undone: the settings are back to the preset."
    active = [n for n in selected or [] if n in FIXES]
    for name in active:
        new = name not in (before or [])
        out.update({k: x for k, x in FIXES[name][0].items() if new or k in out})
        if new:
            note = FIXES[name][1]
    return out, note


def summaries(v: dict) -> dict[str, str]:
    mask = [text for on, text in (
        (v.get("mask_box"), "box"), (v.get("mask_model") and applies("mask_model", v), "HyperSwap mask"),
        (v.get("mask_occlusion"), "occlusion"), (v.get("keep_mouth"), "keep mouth"), (v.get("mask_region"), "regions")) if on]
    source = {"Multiple images": "several photos", "Face model": "face model"}.get(v.get("source_type"), "one photo")
    return {
        "Source": source,
        "Target": f"face {v.get('target_indexes')}, {v.get('sort_order')}",
        "Swap": f"{title(v.get('swapper'))}, {v.get('pixel_boost')}, strength {_num(v.get('strength'))}",
        "Mask": ", ".join(mask) or "none",
        "Restore": f"{title(v.get('restorer'))} at {_num(v.get('restorer_visibility'))}" if _has_restorer(v) else "off",
        "Refine": f"denoise {_num(v.get('refine_denoise'))}" if v.get("refine") else "off",
    }


def _num(x) -> str:
    try:
        return f"{float(x):g}"
    except (TypeError, ValueError):
        return str(x)


def title(key) -> str:
    spec = models.REGISTRY.get(key or "")
    return spec.title if spec else str(key)


def needed_models(v: dict, sfw: bool = False) -> list[str]:
    """Models the current settings load, in the order they run."""
    need = [v.get("detector") or "retinaface_10g"]
    if str(v.get("gender") or "any").lower() != "any":
        need.append("fairface")
    need.append("arcface_w600k_r50")
    if v.get("mode") != "Restore only":
        need.append(v.get("swapper"))
        spec = models.REGISTRY.get(v.get("swapper") or "")
        if spec and spec.extra.get("converter"):
            need.append(spec.extra["converter"])
        if v.get("mask_occlusion"):
            need.append(v.get("occluder") or "xseg_1")
        if v.get("mask_region") or v.get("keep_mouth"):
            need.append("bisenet_resnet_34")
    else:
        need.remove("arcface_w600k_r50")
    if _has_restorer(v):
        need.append(v["restorer"])
    if sfw:
        need += models.keys_of("safety")
    return [k for k in need if k in models.REGISTRY]


def size_text(num_bytes: int) -> str:
    mb = num_bytes / (1 << 20)
    return f"{mb / 1024:.1f} GB" if mb >= 1000 else f"{mb:.0f} MB"


def model_size(key: str) -> int:
    return hashes.MODEL_HASHES.get(key, ("", 0))[1]


def checks(v: dict, *, has_source: bool, face_count: int | None = None, original_installed: bool = False,
           auto_download: bool = True, sfw: bool = False) -> list[tuple[bool, str]]:
    """(ok, text) lines shown under the test image."""
    out = []
    restore_only = v.get("mode") == "Restore only"
    if not restore_only:
        if has_source:
            out.append((True, f"Source: {summaries(v)['Source']}."))
        else:
            out.append((False, "No source face yet, so nothing will be swapped. Add a photo or pick a face model in Source."))
    text = str(v.get("target_indexes") or "").strip()
    try:
        wanted = analysis.parse_indexes(text)  # empty means every face, as in the pipeline
    except ValueError:
        wanted = []
    if wanted is not None and not wanted:
        out.append((False, f"Target face index '{text}' is not a face number. Use 0, 0,2, 1-3 or all."))
    elif wanted is not None and face_count is not None and not any(i < face_count for i in wanted):
        out.append((False, f"The test image has {face_count} face(s), so face {text} is not there."))
    else:
        out.append((True, "Every face in the picture." if wanted is None else "Face " + ", ".join(map(str, wanted)) + "."))
    if restore_only and not _has_restorer(v):
        out.append((False, "Restore only needs a face restorer."))
    if not v.get("swap_generated", True) and not v.get("swap_init"):
        out.append((False, "Swap in generated image is off, so the result will not change."))
    if v.get("refine") and not restore_only:
        out.append((True, "Refine adds one small img2img per picture."))
        if float(v.get("refine_denoise") or 0) > 0.3 and not v.get("refine_reswap", True):
            out.append((False, "Denoise is high and Swap again is off, so the likeness will fade."))
    missing = [k for k in needed_models(v, sfw) if not models.is_downloaded(k)]
    if not missing:
        out.append((True, "All models for this setup are downloaded."))
    elif auto_download:
        out.append((True, f"First run downloads {size_text(sum(map(model_size, missing)))}: " + ", ".join(map(title, missing)) + "."))
    else:
        out.append((False, "Missing models and automatic download is off: " + ", ".join(map(title, missing)) + "."))
    if original_installed:
        out.append((True, "The original Visage is installed too. When both are on, Visage Simple stays out."))
    return out


def toggle_index(text, index: int, count: int) -> str:
    """Add or remove one face from an index list such as '0,2' or 'all'. The last face stays: an empty list means all."""
    try:
        wanted = analysis.parse_indexes(text)
    except ValueError:
        wanted = []
    current = list(range(count)) if wanted is None else [i for i in dict.fromkeys(wanted) if i < count]
    if index not in current:
        current.append(index)
    elif len(current) > 1:
        current.remove(index)
    return ",".join(map(str, current))


def face_at(boxes: list, x: float, y: float) -> int | None:
    """Index of the smallest box holding the point."""
    hits = [((b[2] - b[0]) * (b[3] - b[1]), i) for i, b in enumerate(boxes or []) if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
    return min(hits)[1] if hits else None


# --- presets saved by the user --------------------------------------------------------

def load_user(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return {str(k): v for k, v in data.items() if isinstance(v, dict) and k not in PRESETS} if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        print(f"[Visage Simple] could not read {path}: {e}")
        return {}


def store_user(path: str, presets: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def clean_name(name) -> str:
    return re.sub(r"\s+", " ", str(name or "")).strip()[:40]
