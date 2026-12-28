"""Visage Simple: face swap, face restore and refine for Forge Neo (txt2img / img2img)."""

import os
import sys
import traceback

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
from PIL import Image

from modules import images, script_callbacks, scripts, shared
from modules.ui_components import InputAccordion

from lib_visage_simple import masks, panel, pipeline, refine_args, runtime, ui
from lib_visage_simple import forge as vf

ARG_KEYS = panel.ARG_KEYS  # positional script args; see lib_visage_simple/panel.py
build_options = panel.build_options


def _settings(args) -> dict:
    return dict(zip(ARG_KEYS, args))


def infotext_params(opts: pipeline.Options, s: dict) -> dict:
    """Generation-info entries, read back by PNG Info / Send to (see paste_fields)."""
    params = {
        "Visage Simple": opts.swapper,
        "Visage Simple strength": f"{opts.strength:g}",
        "Visage Simple faces": opts.target_indexes,
    }
    if opts.pixel_boost > 1:
        params["Visage Simple boost"] = f"{opts.pixel_boost}x"
    if opts.restorer and opts.restorer != "none":
        params["Visage Simple restorer"] = opts.restorer
        params["Visage Simple restorer visibility"] = f"{opts.restorer_visibility:g}"
        if opts.restore_guard > 0:
            params["Visage Simple likeness guard"] = f"{opts.restore_guard:g}"
    if opts.match_style > 0:
        params["Visage Simple match style"] = f"{opts.match_style:g}"
    if opts.keep:
        params["Visage Simple keep"] = " ".join(opts.keep)
        if {"markings", "accessories"} & set(opts.keep):
            params["Visage Simple marking sensitivity"] = f"{opts.keep_sensitivity:g}"
    if s.get("refine"):
        params["Visage Simple refine"] = f"{float(s.get('refine_denoise') or 0.15):g}"
        if s.get("refine_extend_down"):
            params["Visage Simple refine extend"] = f"{float(s.get('refine_extend_down')):g}"
        if s.get("refine_reswap", True) and s.get("refine_texture"):
            params["Visage Simple refine texture"] = f"{float(s.get('refine_texture')):g}"
    return params


def paste_fields(c: dict) -> list:
    """(component, infotext key or callable) pairs: pasting an infotext restores the panel.

    Pictures made with the original Visage are read too, unless it is installed: then it reads them itself, and
    turning both on would swap twice.
    """
    legacy = not ui.original_installed()

    def used(d):
        return "Visage Simple" if "Visage Simple" in d else "Visage" if legacy and "Visage" in d else None

    def get(name, default=None):
        return lambda d: d.get(f"{used(d)} {name}", default) if used(d) else None

    return [
        (c["enabled"], lambda d: used(d) is not None),
        (c["swapper"], lambda d: d[used(d)] if used(d) and d[used(d)] in vf.SWAPPERS else None),
        (c["strength"], get("strength")),
        (c["target_indexes"], get("faces")),
        (c["pixel_boost"], get("boost", "1x")),
        (c["restorer"], get("restorer", "none")),
        (c["restorer_visibility"], get("restorer visibility")),
        (c["restore_guard"], get("likeness guard", 0)),
        (c["match_style"], get("match style", 0)),
        (c["keep"], lambda d: [k for k in str(d.get(f"{used(d)} keep", "")).split() if k in masks.KEEP] if used(d) else None),
        (c["keep_sensitivity"], get("marking sensitivity")),
        (c["refine"], lambda d: f"{used(d)} refine" in d if used(d) else None),
        (c["refine_denoise"], get("refine")),
        (c["refine_extend_down"], get("refine extend", 0)),
        (c["refine_texture"], get("refine texture", 0)),
    ]


_similarity_note = panel.similarity_note


class VisageScript(scripts.Script):
    sorting_priority = 20

    def title(self):
        return "Visage Simple"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    # --- UI -------------------------------------------------------------------------
    def ui(self, is_img2img):
        tab = "img2img" if is_img2img else "txt2img"
        eid = lambda name: f"visage_simple_{tab}_{name}"  # noqa: E731
        with InputAccordion(False, label="Visage Simple", elem_id=eid("enabled")) as enabled:
            c = {"enabled": enabled, **ui.build(eid, enabled=enabled, is_img2img=is_img2img)}

        self.infotext_fields = paste_fields(c)
        self.paste_field_names = [key for _, key in self.infotext_fields if isinstance(key, str)]

        missing = [k for k in ARG_KEYS if k not in c]
        assert not missing, f"Visage Simple UI is missing components: {missing}"
        return [c[k] for k in ARG_KEYS]

    # --- processing -------------------------------------------------------------
    def _prepare(self, p, s):
        vf.apply_settings()
        opts = build_options(s)
        idents, notes = vf.resolve_identities(s.get("source_type") or "Image", s.get("source_image"), s.get("source_files"),
                                              s.get("face_model"), s.get("source_indexes"), opts)
        for n in notes:
            print(f"[Visage Simple] {n}")
        return opts, idents

    def process(self, p, *args):
        if getattr(p, "_visage_simple_nested", False):
            return
        s = _settings(args)
        s.update(getattr(p, "_visage_simple_xyz", None) or {})  # X/Y/Z plot axes (scripts/visage_simple_xyz.py)
        self._job = None
        self._early = False
        if not s.get("enabled"):
            return
        if self._original_is_on(p):
            self._tell(p, "the original Visage is on too, so Visage Simple stays out of this one")
            return
        try:
            opts, idents = self._prepare(p, s)
            opts.report_similarity = bool(getattr(shared.opts, "visage_simple_report_similarity", True))
        except Exception as e:
            self._tell(p, f"disabled for this job: {e}")
            traceback.print_exc()
            return
        if not idents:
            self._tell(p, "no source face, so nothing was swapped. Add one in Source")
            return
        self._job = (opts, idents, s)
        p.extra_generation_params.update(infotext_params(opts, s))
        self._early = False
        try:
            self._early = self._swap_early(p)
            if self._early:
                print(f"[Visage Simple] swapping before {', '.join(self._enhancers_before(p))}, so it also improves the new face")
        except Exception as e:  # never let the ordering check break a generation
            print(f"[Visage Simple] could not check other extensions: {e}")

        if s.get("swap_init") and getattr(p, "init_images", None):
            swapped = []
            for img in p.init_images:
                try:
                    arr = np.array(img.convert("RGB"))
                    r = pipeline.process(arr, idents, opts)
                    print(f"[Visage Simple] input: {r.message}")
                    swapped.append(Image.fromarray(r.image))
                except Exception as e:
                    print(f"[Visage Simple] input swap failed: {e}")
                    swapped.append(img)
            p.init_images = swapped

    @staticmethod
    def _tell(p, text: str):
        """Say it in the console and under the generated picture."""
        print(f"[Visage Simple] {text}")
        if hasattr(p, "comment"):
            p.comment(f"Visage Simple: {text}.")

    @staticmethod
    def _original_is_on(p) -> bool:
        args = getattr(p, "script_args", None) or []
        for script in getattr(getattr(p, "scripts", None), "alwayson_scripts", None) or []:
            if os.path.basename(getattr(script, "filename", "") or "") == "visage.py":
                return bool(args[script.args_from:script.args_to][:1] == [True])
        return False

    def _enhancers_before(self, p) -> list[str]:
        """Enabled extensions that change the finished picture in postprocess_image_after_composite and run before
        Visage (Forge runs them in folder-name order). DLSS 5 is one: without care it enhances the image first and
        the swapped face is pasted onto it afterwards, untouched."""
        runner = getattr(p, "scripts", None)
        found = []
        for script in getattr(runner, "alwayson_scripts", None) or []:
            if script is self:
                break
            if type(script).postprocess_image_after_composite is scripts.Script.postprocess_image_after_composite:
                continue
            args = (getattr(p, "script_args", None) or [])[script.args_from:script.args_to]
            if args and args[0] is False:  # the usual enable checkbox / InputAccordion is off
                continue
            found.append(script.title())
        return found

    def _swap_early(self, p) -> bool:
        """Swap in postprocess_image, before those extensions, when the picture is already final there
        (no inpaint mask to composite). Otherwise keep the usual postprocess_image_after_composite."""
        if getattr(p, "image_mask", None) is not None or getattr(p, "paste_to", None) is not None:
            return False
        return bool(self._enhancers_before(p))

    def postprocess_image(self, p, pp, *args):
        if getattr(self, "_early", False):
            self._swap(p, pp)

    def postprocess_image_after_composite(self, p, pp, *args):
        if not getattr(self, "_early", False):
            self._swap(p, pp)

    def _swap(self, p, pp):
        if not getattr(p, "_visage_simple_nested", False):
            ui.last_image["img2img" if self.is_img2img else "txt2img"] = np.array(pp.image.convert("RGB"))
        job = getattr(self, "_job", None)
        if job is None or getattr(p, "_visage_simple_nested", False):
            return
        opts, idents, s = job
        if not s.get("swap_generated", True):
            return
        if shared.state.interrupted or shared.state.skipped:
            return
        try:
            original = pp.image
            arr = np.array(original.convert("RGB"))
            first = panel.first_pass_options(opts, s)
            result = pipeline.process(arr, idents, first)
            print(f"[Visage Simple] {result.message}{_similarity_note(result)}")
            if not result.swapped:
                self._tell(p, result.message)
                return
            refined = False
            if getattr(shared.opts, "visage_simple_save_original", False) and p.save_samples():
                try:
                    images.save_image(original, p.outpath_samples, "", p.all_seeds[refine_args.image_index(p, pp)] if p.all_seeds else p.seed,
                                      p.prompt, shared.opts.samples_format, p=p, suffix="-before-visage-simple")
                except Exception as e:
                    print(f"[Visage Simple] could not save the original: {e}")
            out = Image.fromarray(result.image)
            if s.get("refine") and result.face_mask is not None:
                try:
                    settings = vf.refine_settings_from_p(p, refine_args.image_index(p, pp), int(s.get("refine_steps") or 0),
                                                         s.get("refine_prompt") or "", s.get("refine_negative") or "")
                    out = vf.refine(settings, out, result.face_mask, s.get("refine_denoise") or 0.15,
                                    int(s.get("refine_padding") or 48), float(s.get("refine_extend_down") or 0) / 100)
                    if s.get("refine_reswap", True):
                        again = pipeline.process(np.array(out.convert("RGB")), idents, opts)
                        print(f"[Visage Simple] after refine: {again.message}{_similarity_note(again)}")
                        if again.swapped:
                            out = Image.fromarray(pipeline.keep_texture(again.image, np.array(out.convert("RGB")),
                                                                        again.face_mask, float(s.get("refine_texture") or 0)))
                    refined = True
                except Exception as e:
                    print(f"[Visage Simple] refine failed, keeping the plain swap: {e}")
                    traceback.print_exc()
                    # set before the generation (process); the picture's infotext is written after this: it should not
                    # say the face was refined
                    for key in ("Visage Simple refine", "Visage Simple refine extend", "Visage Simple refine texture"):
                        p.extra_generation_params.pop(key, None)
            if not refined and first is not opts:  # the first pass skipped the restorer for the refine
                out = Image.fromarray(pipeline.process(arr, idents, opts).image)
            out.info = dict(original.info)
            pp.image = out
        except Exception as e:
            print(f"[Visage Simple] swap failed: {e}")
            traceback.print_exc()

    def postprocess(self, p, processed, *args):
        if getattr(p, "_visage_simple_nested", False):
            return
        self._job = None
        self._early = False
        if getattr(shared.opts, "visage_simple_unload_after", False):
            runtime.unload()


def _startup_notice(*_):
    try:
        vf.apply_settings()
        note = runtime.note() if runtime.device == "GPU" else None  # the CPU default needs no warning
    except Exception:
        note = None
    if note:
        print(f"[Visage Simple] {note.removeprefix('Visage Simple: ')}")


script_callbacks.on_ui_settings(vf.register_settings)
script_callbacks.on_app_started(_startup_notice)
