"""Presets, fixes and checks of the panel (lib_visage_simple/looks.py)."""

import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib_visage_simple import looks, models  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _values(**over):
    return {**looks.BASE, "source_type": "Image", "target_indexes": "0", "sort_order": "large-small", "refine_prompt": "", **over}


def test_every_script_argument_is_in_the_panel():
    src = open(os.path.join(ROOT, "lib_visage_simple", "panel.py"), encoding="utf-8").read()
    keys = re.findall(r'"(\w+)"', re.search(r"ARG_KEYS = \[(.*?)\]", src, re.S).group(1))
    listed = [k for keys_ in looks.SECTIONS.values() for k in keys_]
    shown = set(listed)
    assert len(listed) == len(shown)  # one place each
    assert set(keys) - shown == {"enabled", "source_type", "source_image", "source_files", "face_model"}
    assert shown <= set(looks.LABELS)


def test_ui_uses_five_tabs_without_dropping_setting_sections():
    ui = open(os.path.join(ROOT, "lib_visage_simple", "ui.py"), encoding="utf-8").read()
    tabs = re.findall(r'with gr\.Tab\("([^"]+)"\)', ui)
    assert tabs == ["Main", "Faces", "Mask", "Enhance", "Tools"]
    assert set(looks.GUIDES) == {"Main", "Faces", "Mask", "Enhance"}


def test_presets_and_fixes_use_real_settings_and_models():
    for diff, _ in list(looks.PRESETS.values()) + list(looks.FIXES.values()):
        assert set(diff) <= set(looks.PRESET_KEYS)
        for key in ("swapper", "restorer"):
            assert diff.get(key, "hyperswap_1a_256") in models.REGISTRY or (key, diff[key]) == ("restorer", "none")


def test_natural_preset_respects_a_user_configured_default_swapper():
    natural = looks.preset_values("Natural", base={"swapper": "inswapper_128"})
    assert natural["swapper"] == "inswapper_128"
    assert looks.preset_values("Likeness", base={"swapper": "hyperswap_1a_256"})["swapper"] == "inswapper_128"


def test_preset_then_changes_are_listed():
    v = _values(**looks.apply_preset(_values(), looks.preset_values("Close-up")))
    assert v["pixel_boost"] == "4x" and looks.changed(v, looks.preset_values("Close-up")) == []
    v["restorer_visibility"] = 0.3
    assert looks.changed(v, looks.preset_values("Close-up")) == ["restorer_visibility"]


def test_preset_keeps_a_prompt_the_person_wrote():
    beard, natural = looks.preset_values("Full beard"), looks.preset_values("Natural")
    assert looks.apply_preset(_values(), beard)["refine_prompt"] == looks.BEARD_PROMPT
    assert looks.apply_preset(_values(refine_prompt=looks.BEARD_PROMPT), natural)["refine_prompt"] == ""
    assert looks.apply_preset(_values(refine_prompt="mine"), beard)["refine_prompt"] == "mine"


def test_fix_and_undo():
    names, natural = list(looks.FIXES), looks.preset_values("Natural")
    out, note = looks.apply_fixes([names[0]], [], natural)
    assert out == {"swapper": "inswapper_128", "restore_guard": 0.02} and "inswapper" in note
    out, _ = looks.apply_fixes([], [names[0]], natural)
    assert out == {"swapper": "hyperswap_1a_256", "restore_guard": 0.0}


def test_checks_warn_before_a_generation_that_would_do_nothing():
    warn = lambda rows: " ".join(t for ok, t in rows if not ok)  # noqa: E731
    assert "Add a source face" in warn(looks.checks(_values(), has_source=False))
    assert "not there" in warn(looks.checks(_values(target_indexes="7"), has_source=True, face_count=2))
    mixed = warn(looks.checks(_values(target_indexes="0,9"), has_source=True, face_count=2))
    assert "9" in mixed and "not there" in mixed
    assert "not a face number" in warn(looks.checks(_values(target_indexes="left one"), has_source=True))
    assert warn(looks.checks(_values(target_indexes=""), has_source=True)) == ""  # empty means every face


@pytest.mark.parametrize("text,index,count,expected", [("0", 2, 4, "0,2"), ("2,0", 1, 4, "2,0,1"), ("0,2", 0, 4, "2"),
                                                       ("2", 2, 4, "2"), ("all", 1, 3, "0,2"), ("junk", 1, 3, "1")])
def test_click_toggles_a_face(text, index, count, expected):
    assert looks.toggle_index(text, index, count) == expected


def test_face_at_picks_the_smaller_overlapping_box():
    boxes = [[0, 0, 100, 100], [40, 40, 60, 60]]
    assert (looks.face_at(boxes, 50, 50), looks.face_at(boxes, 10, 10), looks.face_at(boxes, 200, 5)) == (1, 0, None)


def test_user_presets_round_trip(tmp_path):
    path = str(tmp_path / "presets.json")
    assert looks.load_user(path) == {}
    looks.store_user(path, {"Mine": {"swapper": "inswapper_128"}, "Natural": {"swapper": "ghost_1_256"}})
    assert list(looks.load_user(path)) == ["Mine"]  # a built-in name cannot be replaced
    assert looks.preset_values("Mine", looks.load_user(path))["swapper"] == "inswapper_128"
    (tmp_path / "presets.json").write_text("{broken")
    assert looks.load_user(path) == {}
