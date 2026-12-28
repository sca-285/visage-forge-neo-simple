"""Presets, quick fixes, setting names and pre-generate checks of the Visage Simple panel.

Plain data and functions: no Gradio and no Forge, so the tests can import it.
"""

from __future__ import annotations

import json
import os
import re

from . import analysis, hashes, masks, models

# Tab -> its settings. Each setting lives in one place; Main holds the ones most pictures need.
SECTIONS = {
    # These are the four tabs that contain settings. Fixes and model/preset management live in Tools.
    "Main": ["swapper", "pixel_boost", "strength", "match_style", "restorer", "restorer_visibility", "refine_denoise",
             "mask_occlusion", "keep_mouth", "color_match", "refine"],
    "Faces": ["source_indexes", "target_indexes", "sort_order", "gender", "swap_generated", "swap_init",
              "detector", "det_threshold", "det_size", "min_face_size", "try_rotations"],
    "Mask": ["keep", "keep_sensitivity", "mask_blur", "occluder", "mask_box", "mask_model", "pad_top", "pad_right", "pad_bottom", "pad_left",
             "mask_region", "region_dilate", "regions"],
    "Enhance": ["restore_guard", "codeformer_weight", "face_boost", "refine_prompt", "refine_negative", "refine_texture",
                "refine_extend_down", "refine_steps", "refine_padding", "refine_sampler", "refine_scheduler", "refine_cfg",
                "refine_seed", "refine_reswap"],
}

LABELS = {
    "source_indexes": "Source face index(es)",
    "target_indexes": "Target face index(es)", "sort_order": "Face order", "gender": "Only gender",
    "swap_generated": "Swap in generated image", "swap_init": "Swap in img2img input before generation",
    "detector": "Detector", "det_threshold": "Confidence", "det_size": "Detection size",
    "try_rotations": "Detect rotated / lying faces", "min_face_size": "Ignore faces smaller than (px)",
    "swapper": "Swap model", "pixel_boost": "Pixel boost", "strength": "Identity strength", "color_match": "Match skin tone to target",
    "match_style": "Match picture style",
    "mask_occlusion": "Occlusion (hands, hair, objects)", "occluder": "Occlusion model", "keep_mouth": "Keep target mouth",
    "mask_model": "Swapper mask (HyperSwap)", "mask_box": "Feathered box", "mask_blur": "Box feather",
    "pad_top": "Pad top %", "pad_right": "Pad right %", "pad_bottom": "Pad bottom %", "pad_left": "Pad left %",
    "mask_region": "Face parsing regions", "region_dilate": "Grow / shrink regions (px)", "regions": "Regions to replace",
    "keep": "Keep from the picture", "keep_sensitivity": "Marking sensitivity",
    "restorer": "Face restorer", "restorer_visibility": "Restorer visibility", "codeformer_weight": "CodeFormer fidelity",
    "face_boost": "Face boost", "restore_guard": "Likeness guard",
    "refine": "Refine with checkpoint (small extra img2img)", "refine_denoise": "Refine denoise", "refine_prompt": "Refine prompt",
    "refine_reswap": "Swap again after refining", "refine_texture": "Keep skin texture", "refine_extend_down": "Extend below the jaw %",
    "refine_steps": "Steps", "refine_padding": "Context padding (px)", "refine_negative": "Refine negative prompt",
    "refine_sampler": "Sampler", "refine_scheduler": "Schedule type", "refine_cfg": "CFG scale", "refine_seed": "Seed",
}

HELP = {
    "source_indexes": "Which face of the source photo. '0,1' sends two people to target faces 0 and 1.",
    "target_indexes": "'0', '0,2', '1-3' or 'all'. Or click faces on the test image.",
    "det_threshold": "Lower it when a face is missed.",
    "pixel_boost": "Sharper face, slower. Matters most for 128 px models.",
    "strength": "1 is the source face, lower keeps more of the target.",
    "match_style": "Skin colour, light, shading and grain from the picture. 1 for art, 0 for the swap as it is.",
    "mask_region": "Swaps only the parts you tick.",
    "keep": "What your prompt drew and the swap must not paint over. The more you keep, the less it looks like the source.",
    "keep_sensitivity": "Higher finds fainter markings and piercings. Too high keeps normal skin.",
    "restorer_visibility": "How much of the restored face shows.",
    "face_boost": "Restores inside the swap crop. Sharper on big faces.",
    "restore_guard": "Eases the restorer when the face drifts from the source. 0 is off, 0.02-0.03 works well.",
    "refine_denoise": "0.10-0.15 for turbo models, 0.2-0.3 for regular ones.",
    "refine_reswap": "Brings the likeness back and keeps the new light.",
    "refine_texture": "Pores and lashes from the refine. Use 1 with a denoise of 0.4-0.5.",
    "refine_extend_down": "For beards: 30-50, with the beard in the refine prompt.",
}

# What the panel opens with. Upstream's README calls this "Natural" and says it is the default.
BASE = {
    "swapper": "hyperswap_1a_256", "pixel_boost": "2x", "strength": 1.0, "match_style": 0.6, "color_match": False,
    "mask_occlusion": False, "occluder": "xseg_1", "keep_mouth": False, "mask_model": True, "mask_box": True, "mask_blur": 0.3,
    "pad_top": 0, "pad_right": 0, "pad_bottom": 0, "pad_left": 0,
    "keep": [], "keep_sensitivity": 0.5,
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
    "Art, anime": ({"match_style": 1.0, "restorer": "none", "refine": True, "refine_denoise": 0.4, "refine_reswap": False,
                    "refine_padding": 128}, "Your checkpoint redraws the new face in the style of the picture. "
                                            "Less likeness: lower Refine denoise to get more back."),
    "Fantasy": ({"keep": list(masks.KEEP)}, "Keeps what the prompt drew: eyes, fangs, tattoos, piercings, horns. "
                                            "Untick in Mask what you don't need, for more likeness."),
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
    "The style doesn't match (art, anime, 3D)": ({"match_style": 1.0, "refine": True, "refine_denoise": 0.4, "refine_reswap": False,
                                                  "refine_padding": 128},
                                                 "The face now takes its colours, shading and detail from the picture, and your checkpoint "
                                                 "redraws it at denoise 0.4. Raise it for a stronger style, lower it for more likeness."),
    "A hand or hair got covered": ({"mask_occlusion": True}, "Hands, hair, glasses and microphones now stay in front of the face."),
    "The skin colour is off": ({"color_match": True}, "The new face now takes its tone from the picture."),
    "Tattoos, fangs, horns or piercings vanished": ({"keep": list(masks.KEEP)},
                                         "Eyes, mouth, markings, ridges, jewellery and horns now stay as your prompt drew them. Untick in Mask what you don't need."),
    "The mouth or teeth look odd": ({"keep_mouth": True}, "The mouth now stays as it was generated."),
}

GUIDES = {
    "Main": ["<b>HyperSwap 1A / 1B</b>: natural. <b>1C</b>: keeps wrinkles and stubble. <b>inswapper 128</b>: strongest likeness, softer. "
             "<b>AlphaFace</b>: newest, strong likeness. <b>ReSwapper</b>: keeps more of the target. <b>HiFiFace</b>: keeps the face shape. "
             "<b>SimSwap</b>: older. <b>GHOST</b>: permissive licence.",
             "GFPGAN at 0.6 suits most pictures. GPEN-BFR 1024 with Face boost (Enhance tab) is sharper for close-ups.",
             "<b>Match picture style</b> works without the checkpoint: it fits the colours, shading and detail, not the shapes. "
             "For drawn eyes and lines use Refine too, at 0.35-0.5 with Swap again after refining off (Enhance).",
             "Refine picks up the light and grain of the picture: denoise 0.2-0.3, or 0.10-0.15 with turbo models."],
    "Faces": ["One sharp, front-facing source photo is enough. Three to five photos of the same person hold the likeness better.",
              "Two people at once: use one source photo that shows both and set Source face index to <code>0,1</code>. They go to target faces in the order you list them.",
              "<b>large-small</b> numbering can change from one seed to the next. <b>left-right</b> is steadier when people stand side by side.",
              "A target face is missed: lower Confidence or turn on rotated faces."],
    "Mask": ["Occlusion (Main) keeps hands, hair, glasses and microphones in front of the face.",
             "<b>Keep from the picture</b> is for fantasy faces. The restorer leaves those parts alone too. Fully blue or green skin: "
             "add Match skin tone (Main). A detail it misses: raise Marking sensitivity, or lower Identity strength (Main).",
             "A visible edge around the face: raise Box feather."],
    "Enhance": ["Restoration settings work when Face restorer in Main is on. Restorers can make a face generic; a Likeness guard of 0.02-0.03 holds them back.",
                "Refinement settings work when Refine with checkpoint in Main is on.",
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
    if key == "restorer_visibility":
        return _has_restorer(v)
    if key == "codeformer_weight":
        return v.get("restorer") == "codeformer"
    if key == "keep_sensitivity":
        return bool({"markings", "accessories"} & set(v.get("keep") or []))
    if key == "refine_denoise":
        return bool(v.get("refine"))
    return True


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


def preset_values(name: str, user: dict | None = None, base: dict | None = None) -> dict:
    """Every setting of a preset; an unknown name gives Natural.

    ``base`` lets the UI supply user-configured defaults (notably the default swapper)
    without making this module depend on Forge settings.
    """
    defaults = {**BASE, **(base or {})}
    diff = (user or {}).get(name) if name not in PRESETS else PRESETS[name][0]
    return {**defaults, **{k: v for k, v in (diff or {}).items() if k in PRESET_KEYS}}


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


def summary(v: dict) -> str:
    """The setup in one line."""
    if v.get("mode") == "Restore only":
        return f"{title(v.get('restorer'))} at {_num(v.get('restorer_visibility'))}"
    parts = [title(v.get("swapper")), str(v.get("pixel_boost"))]
    if _has_restorer(v):
        parts.append(f"{title(v['restorer'])} at {_num(v.get('restorer_visibility'))}")
    if v.get("refine"):
        parts.append(f"refine {_num(v.get('refine_denoise'))}")
    return ", ".join(parts)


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
        if v.get("mask_region") or v.get("keep_mouth") or v.get("keep") or float(v.get("match_style") or 0) > 0:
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
    """(ok, text) lines shown above the settings: one line when all is well, else what to fix and where."""
    warn, info = [], []
    restore_only = v.get("mode") == "Restore only"
    if not restore_only and not has_source:
        warn.append("Add a source face first, or nothing will be swapped.")
    text = str(v.get("target_indexes") or "").strip()
    try:
        wanted = analysis.parse_indexes(text)  # empty means every face, as in the pipeline
    except ValueError:
        wanted = []
    if wanted is not None and not wanted:
        warn.append(f"Target face index '{text}' is not a face number. Use 0, 0,2, 1-3 or all.")
    elif wanted is not None and face_count is not None:
        invalid = [i for i in wanted if i < 0 or i >= face_count]
        if invalid:
            numbers = ", ".join(map(str, invalid))
            warn.append(f"The test image has {face_count} face(s); target index(es) {numbers} are not there. Click a face on it.")
    if restore_only and not _has_restorer(v):
        warn.append("Restore only needs a face restorer.")
    if not v.get("swap_generated", True) and not v.get("swap_init"):
        warn.append("Swap in generated image is off, so nothing will be swapped. Turn it on in Faces.")
    if v.get("refine") and not restore_only and float(v.get("refine_denoise") or 0) > 0.3 and not v.get("refine_reswap", True) \
            and float(v.get("match_style") or 0) < 0.9:  # for art that is the point
        warn.append("Refine denoise is high and Swap again after refining is off, so the likeness will fade.")
    missing = [k for k in needed_models(v, sfw) if not models.is_downloaded(k)]
    if missing and auto_download:
        info.append(f"The first run downloads {size_text(sum(map(model_size, missing)))}: " + ", ".join(map(title, missing)) + ".")
    elif missing:
        warn.append("Missing models and automatic download is off: " + ", ".join(map(title, missing)) + ".")
    if original_installed:
        info.append("The original Visage is installed too. When both are on, Visage Simple stays out.")
    if not warn:
        faces = "every face" if wanted is None else "face " + ", ".join(map(str, wanted))
        info.insert(0, f"Ready: {faces}, {summary(v)}.")
    return [(False, t) for t in warn] + [(True, t) for t in info]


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
