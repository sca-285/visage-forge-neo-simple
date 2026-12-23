"""The Visage Simple panel: one column of sections in processing order next to a test image.

Every setting of the original panel is here, under the same name and with the same values. The names, presets,
fixes and checks are in looks.py; this file only builds the components and wires them.

Forge glue: imports Gradio and `modules`, so only import it from inside Forge.
"""

from __future__ import annotations

import os
import traceback

import cv2
import gradio as gr
import numpy as np

from modules import paths, scripts, shared

from . import analysis, facemodel, looks, masks, pipeline, runtime
from . import forge as vf
from .panel import ARG_KEYS, EXTRAS_DEFAULTS, build_options, similarity_note, status_models, verify_models
from .refine_args import FROM_PICTURE

PRESET_FILE = os.path.join(paths.data_path, "visage-simple-presets.json")

# "txt2img" / "img2img" -> the last generated picture, before any swap (set by scripts/visage_simple.py)
last_image: dict[str, np.ndarray] = {}


def original_installed() -> bool:
    """Whether the original Visage extension is loaded next to this one."""
    return any(os.path.basename(getattr(d, "path", "") or "") == "visage.py" for d in getattr(scripts, "scripts_data", []))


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


def _titled(keys) -> list[tuple[str, str]]:
    return [("None" if k == "none" else looks.title(k), k) for k in keys]


def _checks_html(rows) -> str:
    esc = lambda t: str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
    return "<ul class='vs-checks'>" + "".join(f"<li class='{'ok' if ok else 'warn'}'>{esc(text)}</li>" for ok, text in rows) + "</ul>"


def _guide(section: str) -> None:
    rows = "".join(f"<li>{line}</li>" for line in looks.GUIDES[section])
    gr.HTML(f"<details class='vs-guide'><summary>Guide: {section}</summary><ul>{rows}</ul></details>")


def _draw(img: np.ndarray, boxes: list, chosen: list[int]) -> np.ndarray:
    out = img.copy()
    thick = max(2, round(min(out.shape[:2]) / 250))
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        color = (64, 220, 120) if i in chosen else (190, 190, 190)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick * (2 if i in chosen else 1))
        scale = max(0.6, (x2 - x1) / 140)
        (tw, th), _ = cv2.getTextSize(str(i), cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = max(th + 4, y1 - 4)
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), color, -1)
        cv2.putText(out, str(i), (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    return out


def _chosen(text, count: int) -> list[int]:
    try:
        wanted = analysis.parse_indexes(text)
    except ValueError:
        return []
    return list(range(count)) if wanted is None else [i for i in wanted if i < count]


def _setting(key: str, eid, *, extras: bool, is_img2img: bool, swapper: str):
    """The component of one setting."""
    v = {**looks.BASE, "swapper": swapper, **(EXTRAS_DEFAULTS if extras else {})}
    kw = {"label": looks.LABELS[key], "elem_id": eid(key)}
    info = {"info": looks.HELP[key]} if key in looks.HELP else {}
    shown = {"visible": looks.applies(key, v)}

    def slider(lo, hi, step, value=None):
        return gr.Slider(lo, hi, v[key] if value is None else value, step=step, **kw, **info, **shown)

    def check(value=None, **more):
        return gr.Checkbox(v[key] if value is None else value, **kw, **info, **{**shown, **more})

    def choice(choices, value=None):
        return gr.Dropdown(choices, value=v[key] if value is None else value, **kw, **info, **shown)

    if key in ("source_indexes", "target_indexes"):
        return gr.Textbox(v.get(key, "0"), **kw, **info)
    if key == "sort_order":
        return choice(analysis.SORT_ORDERS, "large-small")
    if key == "gender":
        return choice(["Any", "Female", "Male"], "Any")
    if key == "swap_generated":
        return check(True)
    if key == "swap_init":
        return check(False, visible=is_img2img)
    if key == "detector":
        return choice(_titled(vf.DETECTORS), "retinaface_10g")
    if key == "det_threshold":
        return slider(0.1, 0.95, 0.05, 0.5)
    if key == "det_size":
        return choice([320, 480, 640, 800, 1024], 640)
    if key == "try_rotations":
        return check(False)
    if key == "min_face_size":
        return slider(0, 256, 8, 0)
    if key == "swapper":
        return choice(_titled(vf.SWAPPERS))
    if key == "pixel_boost":
        return gr.Radio(["1x", "2x", "4x"], value=v[key], **kw, **info)
    if key == "strength":
        return slider(0.0, 1.5, 0.05)
    if key == "occluder":
        return choice(_titled(vf.OCCLUDERS))
    if key == "regions":
        return gr.CheckboxGroup(list(masks.REGIONS), value=v[key], **kw, **shown)
    if key in ("pad_top", "pad_right", "pad_bottom", "pad_left"):
        return slider(0, 50, 1)
    if key == "region_dilate":
        return slider(-20, 20, 1)
    if key == "restorer":
        return choice(_titled(vf.RESTORERS))
    if key in ("mask_blur", "restorer_visibility", "codeformer_weight", "refine_texture"):
        return slider(0.0, 1.0, 0.05)
    if key == "restore_guard":
        return slider(0.0, 0.1, 0.01)
    if key == "refine_denoise":
        return slider(0.02, 0.6, 0.01)
    if key == "refine_extend_down":
        return slider(0, 60, 5)
    if key == "refine_padding":
        return slider(0, 256, 8)
    # empty refine fields come from the generation, or in Extras from the picture's PNG Info
    borrowed = "the picture's" if extras else "the generation's"
    if key == "refine_steps":
        return gr.Slider(0, 60, 0, step=1, **kw, info=f"0 = {borrowed}", **shown)
    if key == "refine_prompt":
        return gr.Textbox("", lines=2, **kw, info=f"Empty = {borrowed} prompt", **shown)
    if key == "refine_negative":
        return gr.Textbox("", lines=1, **kw, info=f"Empty = {borrowed} negative prompt", **shown)
    if key == "refine_sampler":
        return choice(_sampler_choices(), FROM_PICTURE)
    if key == "refine_scheduler":
        return choice(_scheduler_choices(), FROM_PICTURE)
    if key == "refine_cfg":
        return gr.Slider(0.0, 30.0, 0.0, step=0.5, **kw, info="0 = the picture's", **shown)
    if key == "refine_seed":
        return gr.Number(-1, precision=0, **kw, info="-1 = the picture's, or random", **shown)
    return check()


def build(eid, *, enabled=None, is_img2img: bool = False, extras: bool = False) -> dict:
    """Create the panel inside the caller's InputAccordion and wire it.

    Returns {key: component} for every key in ARG_KEYS except "enabled" (the caller's accordion),
    minus GENERATION_ONLY_KEYS in Extras, plus EXTRAS_KEYS in Extras.
    """
    tab = "img2img" if is_img2img else "txt2img"
    swapper = getattr(shared.opts, "visage_simple_default_swapper", "hyperswap_1a_256")
    if swapper not in vf.SWAPPERS:
        swapper = "hyperswap_1a_256"
    c, sections, more = {}, {}, {}
    user = looks.load_user(PRESET_FILE)
    start = {**looks.BASE, "swapper": swapper, "target_indexes": "0", "sort_order": "large-small", **(EXTRAS_DEFAULTS if extras else {})}

    with gr.Column(elem_classes="visage-simple"):
        if extras:
            c["mode"] = gr.Radio(["Swap", "Restore only"], value="Swap", label="Mode", elem_id=eid("mode"),
                                 info="Restore only runs the face restorer on the target faces, without a source")
        with gr.Group():
            preset = gr.Radio(list(looks.PRESETS) + list(user), value="Natural", label="Preset", elem_id=eid("preset"),
                              elem_classes="vs-presets")
            preset_note = gr.Markdown(looks.preset_note("Natural"), elem_classes="vs-note")
            changed = gr.Dropdown([], value=[], multiselect=True, visible=False, elem_id=eid("changed"),
                                  label="Changed from the preset (remove one to reset it)")
        with gr.Accordion("Save or delete a preset", open=False):
            with gr.Row():
                pname = gr.Textbox(label="Preset name", elem_id=eid("preset_name"))
                psave = gr.Button("Save current settings")
                pdelete = gr.Button("Delete this preset")
            pstatus = gr.Markdown("")

        with gr.Row(elem_classes="vs-main"):
            with gr.Column(scale=4, min_width=300):
                if not extras:
                    test_img = gr.Image(label="Test image", type="numpy", image_mode="RGB", height=220, elem_id=eid("test_image"))
                    with gr.Row():
                        last_btn = gr.Button("Use last generated", min_width=110)
                        find_btn = gr.Button("Find faces", min_width=90)
                        try_btn = gr.Button("Try swap", variant="primary", min_width=90)
                    view = gr.Image(label="Result (click a face to choose it)", interactive=False, height=260, elem_id=eid("test_view"))
                    shown = gr.Radio(["Faces", "Before", "After"], value="Faces", label="Show", elem_id=eid("test_show"))
                    test_md = gr.Markdown("", elem_classes="vs-note")
                gr.HTML("<b>Checks</b>")
                checks = gr.HTML(_checks_html(looks.checks(start, has_source=False)))
                with gr.Accordion("Fix a bad result", open=False):
                    fixes = gr.CheckboxGroup(list(looks.FIXES), label="What looks wrong?", elem_id=eid("fixes"), elem_classes="vs-fixes",
                                             info="Tick what you see: Visage Simple changes the settings and says which. Untick to undo.")
                    fix_md = gr.Markdown("", elem_classes="vs-note")

            with gr.Column(scale=6, min_width=360):
                with gr.Row():
                    query = gr.Textbox(label="Find a setting", elem_id=eid("find"), scale=4, min_width=160)
                    open_btn = gr.Button("Open all", size="sm", min_width=70, scale=1)
                    fold_btn = gr.Button("Fold all", size="sm", min_width=70, scale=1)
                texts = looks.summaries(start)
                for name, (main, extra) in looks.SECTIONS.items():
                    skip = ("swap_generated", "swap_init") if extras else ("refine_sampler", "refine_scheduler", "refine_cfg", "refine_seed")
                    main, extra = [k for k in main if k not in skip], [k for k in extra if k not in skip]
                    make = lambda k: _setting(k, eid, extras=extras, is_img2img=is_img2img, swapper=swapper)  # noqa: E731
                    with gr.Accordion(f"{name}: {texts[name]}", open=name not in ("Mask", "Refine"), elem_id=eid(f"section_{name.lower()}"),
                                      elem_classes="vs-section") as sections[name]:
                        _guide(name)
                        if name == "Source":
                            src = _source(c, eid)
                        with gr.Row(elem_classes="vs-grid"):
                            for k in main:
                                c[k] = make(k)
                        if extra:
                            with gr.Accordion({"Target": "More: detection", "Mask": "More: padding and face regions",
                                               "Refine": "More: steps, padding, negative prompt"}[name], open=False) as more[name]:
                                with gr.Row(elem_classes="vs-grid"):
                                    for k in extra:
                                        c[k] = make(k)
                        if name == "Source":
                            _face_models(c, src)

        with gr.Accordion("Models and memory", open=False):
            status = gr.Markdown(status_models)
            with gr.Row():
                gr.Button("Refresh").click(lambda: status_models(), None, status, show_progress=False)
                gr.Button("Unload models from memory").click(lambda: f"Unloaded {runtime.unload()} session(s).\n\n" + status_models(), None, status)
                gr.Button("Verify downloaded models (SHA-256)").click(verify_models, None, status)
        gr.Markdown("Only use faces you have the right to use. No non-consensual intimate images, no impersonation. "
                    "The optional SFW filter is in Settings, Visage Simple.", elem_classes="vs-note")

        has_source = gr.State(False)
        boxes = gr.State([])  # faces on the test image, numbered as the pipeline numbers them
        result = gr.State(None)  # the last test swap
        fixed = gr.State([])  # fixes ticked before the current click

    # --- live state: section titles, hidden settings, checks ----------------------------------
    setting_keys = [k for s in looks.SECTIONS.values() for part in s for k in part if k in c]
    live_keys = setting_keys + ["source_type"] + (["mode"] if extras else [])
    live = [c[k] for k in live_keys]
    preset_keys = [k for k in looks.PRESET_KEYS if k in c]
    preset_comps = [c[k] for k in preset_keys]
    toggled = [k for k in setting_keys if not looks.applies(k, {"swapper": "", "restorer": "none"})]  # the ones that ever hide
    section_of = {k: name for name, parts in looks.SECTIONS.items() for part in parts for k in part}

    def _visible(k, v, q):
        """A search also shows settings that are hidden because what they belong to is off."""
        on = looks.matches(k, section_of[k], q) if (q or "").strip() else looks.applies(k, v)
        return on and (k != "swap_init" or is_img2img)

    def _refresh(name, q, source_ok, found, *vals):
        v = dict(zip(live_keys, vals))
        titles = looks.summaries(v)
        diff = looks.changed(v, looks.preset_values(name, looks.load_user(PRESET_FILE)))
        names = [(f"{section_of[k]}: {looks.LABELS[k]}", k) for k in diff]
        rows = looks.checks(v, has_source=bool(source_ok), face_count=len(found) if found else None, original_installed=original_installed(),
                            auto_download=bool(getattr(shared.opts, "visage_simple_auto_download", True)), sfw=vf.sfw_mode() != "off")
        return ([gr.update(choices=names, value=diff, visible=bool(diff)), _checks_html(rows)]
                + [gr.update(label=f"{s}: {titles[s]}") for s in sections]
                + [gr.update(visible=_visible(k, v, q)) for k in toggled])

    triggers = [comp.change for comp in live + [preset, has_source, boxes]]
    if enabled is not None:
        triggers.append(enabled.change)
    gr.on(triggers, _refresh, [preset, query, has_source, boxes] + live, [changed, checks] + list(sections.values()) + [c[k] for k in toggled],
          show_progress="hidden", trigger_mode="always_last", queue=False)

    # --- presets --------------------------------------------------------------------------------
    def _values(out: dict):
        return [gr.update(value=out[k]) if k in out else gr.update() for k in preset_keys]

    def _apply_preset(name, *vals):
        v = dict(zip(preset_keys, vals))
        return [looks.preset_note(name), [], [], ""] + _values(looks.apply_preset(v, looks.preset_values(name, looks.load_user(PRESET_FILE))))

    preset.input(_apply_preset, [preset] + preset_comps, [preset_note, fixes, fixed, fix_md] + preset_comps, show_progress="hidden")

    def _reset_changed(keep, name, *vals):
        v, target = dict(zip(preset_keys, vals)), looks.preset_values(name, looks.load_user(PRESET_FILE))
        return _values({k: target[k] for k in looks.changed(v, target) if k not in (keep or [])})

    changed.input(_reset_changed, [changed, preset] + preset_comps, preset_comps, show_progress="hidden")

    def _apply_fixes(selected, before, name, *vals):
        out, note = looks.apply_fixes(selected, before, looks.preset_values(name, looks.load_user(PRESET_FILE)))
        return [selected or [], note] + _values(out)

    fixes.input(_apply_fixes, [fixes, fixed, preset] + preset_comps, [fixed, fix_md] + preset_comps, show_progress="hidden")

    def _save_preset(name, *vals):
        name = looks.clean_name(name)
        if not name:
            return gr.update(), "⚠️ type a name first", gr.update(), gr.update(), gr.update()
        if name in looks.PRESETS:
            return gr.update(), f"⚠️ {name} is a built-in preset, use another name", gr.update(), gr.update(), gr.update()
        try:
            saved = looks.load_user(PRESET_FILE)
            saved[name] = dict(zip(preset_keys, vals))
            looks.store_user(PRESET_FILE, saved)
        except OSError as e:
            return gr.update(), f"❌ {e}", gr.update(), gr.update(), gr.update()
        return gr.update(choices=list(looks.PRESETS) + list(saved), value=name), f"✅ Saved {name}", looks.preset_note(name), [], []

    psave.click(_save_preset, [pname] + preset_comps, [preset, pstatus, preset_note, fixes, fixed], show_progress="hidden")

    def _delete_preset(name):
        saved = looks.load_user(PRESET_FILE)
        if name not in saved:
            return gr.update(), "⚠️ choose one of your own presets first; the built-in ones stay", gr.update()
        del saved[name]
        try:
            looks.store_user(PRESET_FILE, saved)
        except OSError as e:
            return gr.update(), f"❌ {e}", gr.update()
        return gr.update(choices=list(looks.PRESETS) + list(saved), value="Natural"), f"Deleted {name}", looks.preset_note("Natural")

    pdelete.click(_delete_preset, preset, [preset, pstatus, preset_note], show_progress="hidden")

    # --- find, open and fold --------------------------------------------------------------------
    def _find(q, *vals):
        v = dict(zip(live_keys, vals))
        hits = {k: _visible(k, v, q) for k in setting_keys}
        some = {s for k, s in section_of.items() if hits.get(k)}
        if not (q or "").strip():
            acc = [gr.update(visible=True) for _ in sections]
            acc += [gr.update(visible=True, open=False) for _ in more]
        else:
            acc = [gr.update(visible=s in some, open=s in some) for s in sections]
            acc += [gr.update(visible=any(hits.get(k) for k in looks.SECTIONS[s][1]), open=True) for s in more]
        return acc + [gr.update(visible=hits[k]) for k in setting_keys]

    query.change(_find, [query] + live, list(sections.values()) + list(more.values()) + [c[k] for k in setting_keys],
                show_progress="hidden", trigger_mode="always_last")
    every = list(sections.values())
    open_btn.click(lambda: [gr.update(open=True) for _ in every], None, every, show_progress="hidden")
    fold_btn.click(lambda: [gr.update(open=False) for _ in every], None, every, show_progress="hidden")

    # --- source ---------------------------------------------------------------------------------
    src_inputs = [c["source_type"], c["source_image"], c["source_files"], c["face_model"]]

    def _has_source(kind, image, files, model):
        return bool(files) if kind == "Multiple images" else bool(model) if kind == "Face model" else image is not None

    gr.on([comp.change for comp in src_inputs], _has_source, src_inputs, has_source, show_progress="hidden", trigger_mode="always_last")

    if extras:
        return c

    # --- test image -----------------------------------------------------------------------------
    keys = [k for k in ARG_KEYS if k in c]
    inputs = [c[k] for k in keys]
    face_keys = ["target_indexes", "sort_order", "gender", "detector", "det_threshold", "det_size", "try_rotations", "min_face_size"]

    def _find_faces(img, *vals):
        img = vf.to_rgb(img)
        if img is None:
            return None, [], None, "Faces", "Add a test image, or generate one and press Use last generated."
        try:
            vf.apply_settings()
            opts = build_options(dict(zip(face_keys, vals)))
            faces, picked = pipeline.select_targets(img, opts)
            found = [[float(x) for x in f.bbox] for f in faces]
            note = f"{len(found)} face(s) found. Click one to add or remove it." if found else \
                "No face found. Open Target, More: lower Confidence or turn on rotated faces."
            return _draw(img, found, picked), found, None, "Faces", note
        except Exception as e:
            traceback.print_exc()
            return None, [], None, "Faces", f"❌ {e}"

    faces_out = [view, boxes, result, shown, test_md]
    face_inputs = [test_img] + [c[k] for k in face_keys]
    find_btn.click(_find_faces, face_inputs, faces_out)
    test_img.upload(_find_faces, face_inputs, faces_out)

    def _last():
        img = last_image.get(tab)
        return (gr.update(), "Nothing generated in this tab since the WebUI started.") if img is None else (img, "")

    last_btn.click(_last, None, [test_img, test_md]).then(_find_faces, face_inputs, faces_out)

    def _click(img, found, text, evt: gr.SelectData):
        img = vf.to_rgb(img)
        at = evt.index if isinstance(evt.index, (list, tuple)) and len(evt.index) == 2 else None
        hit = looks.face_at(found, *at) if at else None
        if img is None or hit is None:
            return gr.update(), gr.update(), gr.update(), gr.update()
        text = looks.toggle_index(text, hit, len(found))
        return text, _draw(img, found, _chosen(text, len(found))), "Faces", f"Visage Simple will swap face {text}."

    view.select(_click, [test_img, boxes, c["target_indexes"]], [c["target_indexes"], view, shown, test_md], show_progress="hidden")

    def _show(which, img, found, text, after):
        img = vf.to_rgb(img)
        if img is None:
            return None, gr.update()
        if which == "After":
            return (after, gr.update()) if after is not None else (gr.update(), "Press Try swap to make the After picture.")
        return (_draw(img, found, _chosen(text, len(found))) if which == "Faces" and found else img), gr.update()

    shown.input(_show, [shown, test_img, boxes, c["target_indexes"], result], [view, test_md], show_progress="hidden")

    def _try(img, *vals):
        st = dict(zip(keys, vals))
        img = vf.to_rgb(img)
        if img is None:
            return gr.update(), gr.update(), gr.update(), "⚠️ add a test image first"
        try:
            vf.apply_settings()
            opts = build_options(st)
            opts.report_similarity = True
            idents, notes = vf.resolve_identities(st.get("source_type") or "Image", st.get("source_image"), st.get("source_files"),
                                                  st.get("face_model"), st.get("source_indexes"), opts)
            if not idents:
                return gr.update(), gr.update(), gr.update(), "⚠️ " + ("; ".join(notes) or "no source identity")
            r = pipeline.process(img, idents, opts)
            text = f"{r.message}{similarity_note(r)}" + ("\n\n" + "; ".join(notes) if notes else "")
            if st.get("refine"):
                text += "\n\nRefine is not part of this test: it runs when you generate."
            return r.image, r.image, "After", text
        except Exception as e:
            traceback.print_exc()
            return gr.update(), gr.update(), gr.update(), f"❌ {e}"

    try_btn.click(_try, [test_img] + inputs, [view, result, shown, test_md])
    return c


def _source(c: dict, eid) -> dict:
    """Source picker. The values are the original's: "Image", "Multiple images" and "Face model"."""
    c["source_type"] = gr.Radio([("One photo", "Image"), ("Several photos", "Multiple images"), ("Face model", "Face model")],
                                value="Image", label="Source", elem_id=eid("source_type"))
    c["source_image"] = gr.Image(label="Source face", type="numpy", image_mode="RGB", height=220, elem_id=eid("source_image"))
    c["source_files"] = gr.File(label="Photos of the same person (averaged)", file_count="multiple", file_types=["image"],
                                type="filepath", visible=False, elem_id=eid("source_files"))
    with gr.Row():
        c["face_model"] = gr.Dropdown(vf.face_model_choices(), label="Face model", visible=False, elem_id=eid("face_model"))
        refresh = gr.Button("Refresh list", visible=False, scale=0, min_width=100)

    def _toggle(kind):
        return (gr.update(visible=kind == "Image"), gr.update(visible=kind == "Multiple images"),
                gr.update(visible=kind == "Face model"), gr.update(visible=kind == "Face model"))

    c["source_type"].change(_toggle, c["source_type"], [c["source_image"], c["source_files"], c["face_model"], refresh], show_progress="hidden")
    refresh.click(lambda: gr.update(choices=vf.face_model_choices()), None, c["face_model"], show_progress="hidden")
    return {"refresh": refresh}


def _face_models(c: dict, src: dict) -> None:
    """Show the source's faces; save the source as a face model; blend saved ones."""
    with gr.Accordion("More: check the source, save or blend face models", open=False):
        det_btn = gr.Button("Show the faces in the source photo")
        det_img = gr.Image(label="Source faces", interactive=False, height=240)
        with gr.Row():
            name = gr.Textbox(label="Face model name")
            save = gr.Button("Save source as face model")
        with gr.Row():
            blend = gr.Dropdown(vf.face_model_choices(), multiselect=True, label="Blend these face models")
            blend_name = gr.Textbox(label="Blend name")
            blend_btn = gr.Button("Blend")
        status = gr.Markdown("")

    source = [c["source_type"], c["source_image"], c["source_files"], c["face_model"], c["source_indexes"]]

    def _faces(img, indexes):
        img = vf.to_rgb(img)
        if img is None:
            return None, "⚠️ add a source photo first"
        try:
            vf.apply_settings()
            faces, _ = pipeline.select_targets(img, pipeline.Options())
            return _draw(img, [f.bbox for f in faces], _chosen(indexes or "0", len(faces))), f"{len(faces)} face(s) in the source photo."
        except Exception as e:
            return None, f"❌ {e}"

    det_btn.click(_faces, [c["source_image"], c["source_indexes"]], [det_img, status])

    def _store(ident, label):
        path = facemodel.save(ident, vf.faces_dir(), label)
        choices = vf.face_model_choices()
        return f"✅ Saved `{os.path.basename(path)}`", gr.update(choices=choices), gr.update(choices=choices)

    def _save(kind, image, files, model, indexes, label):
        try:
            vf.apply_settings()
            idents, notes = vf.resolve_identities(kind, image, files, model, indexes, pipeline.Options())
            if not idents:
                return "⚠️ " + ("; ".join(notes) or "no face found in the source"), gr.update(), gr.update()
            return _store(facemodel.average(idents, name=label), label)
        except Exception as e:
            return f"❌ {e}", gr.update(), gr.update()

    save.click(_save, source + [name], [status, c["face_model"], blend])

    def _blend(labels, label):
        try:
            if not labels or len(labels) < 2:
                return "⚠️ pick at least two face models", gr.update(), gr.update()
            return _store(facemodel.average([facemodel.load(vf.face_model_path(x)) for x in labels], name=label), label or "blend")
        except Exception as e:
            return f"❌ {e}", gr.update(), gr.update()

    blend_btn.click(_blend, [blend, blend_name], [status, c["face_model"], blend])
    src["refresh"].click(lambda: gr.update(choices=vf.face_model_choices()), None, blend, show_progress="hidden")
