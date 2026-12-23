"""Script arguments and settings shared by txt2img / img2img (scripts/visage_simple.py) and the Extras tab
(scripts/visage_simple_extras.py). The panel itself is in ui.py.

Forge glue like forge.py: imports `modules`, so only import it from inside Forge.
"""

from __future__ import annotations

import dataclasses

from . import hashes, masks, models, pipeline, runtime
from . import __version__
from . import forge as vf
from .refine_args import FROM_PICTURE

# Order of the values returned by VisageScript.ui(); process hooks receive them positionally.
# Part of the API: append new keys at the end only.
ARG_KEYS = [
    "enabled", "source_type", "source_image", "source_files", "face_model", "source_indexes",
    "target_indexes", "sort_order", "gender", "swap_generated", "swap_init",
    "swapper", "strength", "pixel_boost", "color_match",
    "detector", "det_threshold", "det_size", "try_rotations", "min_face_size",
    "mask_box", "mask_blur", "pad_top", "pad_right", "pad_bottom", "pad_left", "mask_model",
    "mask_occlusion", "occluder", "mask_region", "regions", "region_dilate", "keep_mouth",
    "restorer", "restorer_visibility", "codeformer_weight", "face_boost",
    "refine", "refine_denoise", "refine_steps", "refine_padding", "refine_prompt", "refine_negative",
    "refine_reswap", "refine_extend_down", "restore_guard", "refine_texture",
]

# txt2img / img2img only: the Extras picture is already the input and the output.
GENERATION_ONLY_KEYS = ("swap_generated", "swap_init")

# Extras only: there is no generation to borrow these from (see refine_args.py).
EXTRAS_KEYS = ["mode", "refine_sampler", "refine_scheduler", "refine_cfg", "refine_seed"]

# Extras keeps the defaults it always had: a finished picture, so all faces, sharper and restored.
EXTRAS_DEFAULTS = {"target_indexes": "all", "pixel_boost": "2x", "restorer": "gfpgan_1.4", "restorer_visibility": 0.8}


def build_options(s: dict) -> pipeline.Options:
    return pipeline.Options(
        swapper=s.get("swapper") or "hyperswap_1a_256",
        detector=s.get("detector") or "retinaface_10g",
        det_size=int(s.get("det_size") or 640),
        det_threshold=float(s.get("det_threshold") or 0.5),
        try_rotations=bool(s.get("try_rotations")),
        target_indexes=str(s.get("target_indexes") if s.get("target_indexes") is not None else "0"),
        sort_order=s.get("sort_order") or "large-small",
        gender=(s.get("gender") or "any").lower(),
        min_face_size=int(s.get("min_face_size") or 0),
        strength=float(s.get("strength") if s.get("strength") is not None else 1.0),
        pixel_boost=int(str(s.get("pixel_boost") or "1").rstrip("x")),
        color_match=bool(s.get("color_match")),
        mask_box=bool(s.get("mask_box", True)),
        mask_blur=float(s.get("mask_blur") if s.get("mask_blur") is not None else 0.3),
        mask_padding=(int(s.get("pad_top") or 0), int(s.get("pad_right") or 0), int(s.get("pad_bottom") or 0), int(s.get("pad_left") or 0)),
        mask_model=bool(s.get("mask_model", True)),
        mask_occlusion=bool(s.get("mask_occlusion")),
        occluder=s.get("occluder") or "xseg_1",
        mask_region=bool(s.get("mask_region")),
        regions=list(s.get("regions") or masks.DEFAULT_REGIONS),
        region_dilate=int(s.get("region_dilate") or 0),
        keep_mouth=bool(s.get("keep_mouth")),
        restorer=s.get("restorer") or "none",
        restorer_visibility=float(s.get("restorer_visibility") if s.get("restorer_visibility") is not None else 1.0),
        codeformer_weight=float(s.get("codeformer_weight") if s.get("codeformer_weight") is not None else 0.5),
        face_boost=bool(s.get("face_boost")),
        restore_guard=float(s.get("restore_guard") or 0),
        sfw=vf.sfw_mode(),
    )


def first_pass_options(opts: pipeline.Options, s: dict) -> pipeline.Options:
    """With "Keep the refine's skin texture", the swap before the refine skips the restorer: a restored face is
    smooth, and the refine keeps that smoothness instead of drawing skin texture. The second swap restores as usual."""
    texture = s.get("refine") and s.get("refine_reswap", True) and float(s.get("refine_texture") or 0) > 0
    if texture and opts.restorer not in (None, "", "none"):
        return dataclasses.replace(opts, restorer="none")
    return opts


def similarity_note(result) -> str:
    if not result.similarity:
        return ""
    return " · identity match " + ", ".join(f"{v:.2f}" for v in result.similarity)


def status_models() -> str:
    rows = []
    for kind in ("swapper", "detector", "restorer", "occluder", "parser", "recognizer", "classifier", "converter", "safety"):
        for key in models.keys_of(kind):
            spec = models.REGISTRY[key]
            size = f"{hashes.MODEL_HASHES[key][1] / (1 << 20):.0f} MB" if key in hashes.MODEL_HASHES else ""
            mark = "✅" if models.is_downloaded(key) else "⬇️"
            rows.append(f"| {mark} | {spec.title} | {kind} | {size} | {spec.license} |")
    providers = ", ".join(runtime.available_providers()) or "onnxruntime not available"
    note = vf.device_note()
    return (
        (f"ℹ️ {note}\n\n" if note else "")
        + f"**Visage Simple {__version__}** · models: `{models.models_dir()}` · runs on: {runtime.backend()} · "
        f"active provider: `{_safe_provider()}`\n\n"
        f"Available providers: {providers}\n\n"
        "| | Model | Kind | Size | License |\n|---|---|---|---|---|\n" + "\n".join(rows)
    )


def verify_models() -> str:
    ok, bad = [], []
    for key in models.REGISTRY:
        res = models.verify(key)
        if res is True:
            ok.append(key)
        elif res is False:
            bad.append(key)
    if bad:
        head = f"⚠️ {len(bad)} model(s) do not match their pinned SHA-256; delete and re-download: " + ", ".join(f"`{b}`" for b in bad)
    else:
        head = f"✅ Verified {len(ok)} downloaded model(s): all match their pinned SHA-256."
    return head + "\n\n" + status_models()


def _safe_provider() -> str:
    try:
        return runtime.active_provider()
    except Exception as e:
        return f"error: {e}"


def _sampler_choices() -> list[str]:
    try:
        from modules import sd_samplers

        return [FROM_PICTURE] + list(sd_samplers.visible_sampler_names())
    except Exception:
        return [FROM_PICTURE]


def _scheduler_choices() -> list[str]:
    try:
        from modules import sd_schedulers

        return [FROM_PICTURE] + [s.label for s in sd_schedulers.schedulers]
    except Exception:
        return [FROM_PICTURE]
