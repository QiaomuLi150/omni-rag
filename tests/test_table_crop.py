"""Grounding replies, usable regions and cached crops (arm C), with synthetic images."""

import json

import pytest
from PIL import Image

from bench import table_crop as tc


def test_parse_json_and_tag_boxes_in_the_1000_frame():
    reply = '```json\n[{"bbox_2d": [100, 200, 900, 600], "label": "table"}]\n```'
    assert tc.parse_grounding(reply) == [(0.1, 0.2, 0.9, 0.6)]
    assert tc.parse_grounding("<|box_start|>(100,200),(900,600)<|box_end|>") == [(0.1, 0.2, 0.9, 0.6)]
    assert tc.parse_grounding("no boxes here") == [] and tc.parse_grounding("") == []


def test_boxes_are_ordered_clipped_and_empty_ones_dropped():
    assert tc.normalise([900, 600, 100, 200]) == (0.1, 0.2, 0.9, 0.6)
    assert tc.normalise([-50, 0, 1200, 500]) == (0.0, 0.0, 1.0, 0.5)
    assert tc.normalise([100, 100, 100, 500]) is None


def test_region_is_the_union_of_usable_pieces():
    pieces = [(0.1, 0.1, 0.9, 0.3), (0.1, 0.35, 0.9, 0.6), (0.5, 0.5, 0.51, 0.51)]    # the last is a speck
    assert tc.table_region(pieces) == (0.1, 0.1, 0.9, 0.6)
    assert tc.table_region([(0.0, 0.0, 1.0, 1.0)]) is None, "a whole-page box saves nothing"
    assert tc.table_region([]) is None


def test_crop_is_deterministic_cached_and_not_larger_than_the_page(tmp_path):
    img = tmp_path / "p.png"
    Image.new("RGB", (2000, 3000), "white").save(img)
    a = tc.crop_to_file(str(img), (0.1, 0.2, 0.9, 0.6), tmp_path / "c")
    b = tc.crop_to_file(str(img), (0.1, 0.2, 0.9, 0.6), tmp_path / "c")
    assert a == b and len(list((tmp_path / "c").iterdir())) == 1
    with Image.open(a) as crop:
        assert max(crop.size) <= tc.MAX_SIDE and crop.size[0] * crop.size[1] < 2000 * 3000
    other = tc.crop_to_file(str(img), (0.1, 0.2, 0.9, 0.7), tmp_path / "c")
    assert other != a
    assert tc.crop_to_file(str(img), (0.0, 0.0, 1.0, 1.0), tmp_path / "c") is None


def test_load_boxes_reads_cached_replies_per_case(tmp_path):
    path = tmp_path / "boxes.jsonl"
    rows = [
        {"case_id": "c1", "page_id": "7", "reply": '[{"bbox_2d": [100, 100, 900, 500]}]'},
        {"case_id": "c1", "page_id": "8", "reply": "I cannot find a table"},
        {"case_id": "c2", "page_id": "7", "reply": '[{"bbox_2d": [0, 0, 1000, 1000]}]'},
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    assert tc.load_boxes(path, "c1") == {"7": (0.1, 0.1, 0.9, 0.5)}
    assert tc.load_boxes(path, "c2") == {}
    assert tc.load_boxes(tmp_path / "missing.jsonl", "c1") == {}
