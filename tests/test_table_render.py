"""Deterministic table repair (arm B): synthetic damaged tables, the figure-conservation net, and a sweep of local pages."""

import json
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench import partitions, table_render as tr

SPAN_HEADER = """Interest rate contracts are shown below.
| Notes to consolidated financial statements | Notes to consolidated financial statements |  |  |  |  |  |  |
|  |  |  | 2024 |  |  |  | 2023 |
| December 31, (in millions) | December 31, (in millions) | Gross payables | Amounts netted | Net payables | Gross payables | Amounts netted | Net payables |
| Interest rate contracts: | Interest rate contracts: |  |  |  |  |  |  |
| OTC | OTC | 138,215 | (130,375) | 7,840 | $ 161,901 | $ (152,467) | 9,434 |
|  |  | 363 | (352) | 11 | 436 | (390) | 46 |
| Total | Total | 273,133 | (264,989) | 8,144 | 238,344 | (228,586) | 9,758 |
After the table the text continues."""

DETACHED = """| Year ended December 31, (in millions) | Year ended December 31, (in millions) | 2024 | 2023 | 2022 |
|  | Interest rate(a) | 3,631 $ | 5,607 | 3,010 |
|  | Credit(b) | 1,545 | 1,434 | 1,412 (c) |
|  | Private equity gains/(losses) | 67 | (94) | (45) |
|  | Principal transactions | $ 24,787 $ | 24,460 $ | 19,912 |"""

RATIOS = """| Ratio | 2024 | 2023 |
| CET1 | 15.7 % | 15.0 % |
| Tier 1 | 16.8 % | 16.6 % |
| Leverage | 6.1 % | 5.9 % |"""

PROSE_ROW = "| " + "A long sentence of prose that sits inside one cell of a multi-column page layout and goes on " * 2 + " | x |"


def test_span_header_is_assigned_to_column_groups():
    out = tr.render_page(SPAN_HEADER)
    assert out["conserved"] and out["blocks"][0]["rebuilt"]
    text = out["text"]
    assert "| Row | 2024 Gross payables | 2024 Amounts netted | 2024 Net payables | 2023 Gross payables | 2023 Amounts netted | 2023 Net payables |" in text
    assert "| OTC | 138,215 | (130,375) | 7,840 | 161,901 | (152,467) | 9,434 |" in text, "duplicate label merged, detached $ removed, figures untouched"
    assert "| (row label missing) | 363 | (352) | 11 | 436 | (390) | 46 |" in text, "an empty label is said to be missing, not guessed"
    assert "amounts as printed: in millions" in text and "parentheses mean negative" in text
    assert text.startswith("Interest rate contracts are shown below.") and text.endswith("After the table the text continues.")


def test_detached_dollar_signs_and_footnote_markers():
    text = tr.render_page(DETACHED)["text"]
    assert "| Interest rate(a) | 3,631 | 5,607 | 3,010 |" in text
    assert "| Credit(b) | 1,545 | 1,434 | 1,412 (c) |" in text
    assert "| Principal transactions | 24,787 | 24,460 | 19,912 |" in text
    assert "$" not in text


def test_percent_table_gets_no_invented_scale():
    out = tr.render_page("Amounts in the section above are in millions.\n" + RATIOS)
    assert out["blocks"][0]["rebuilt"]
    assert "in millions" not in out["text"].replace("Amounts in the section above are in millions.", "")
    money = DETACHED.replace("(in millions)", "")
    assert "amounts as printed: in millions" in tr.render_page("(in millions)\n" + money)["text"]


def test_a_table_that_cannot_be_mapped_is_left_exactly_as_it_was():
    cases = [
        # years over a span that does not divide the data columns evenly
        "|  | 2024 |  | 2023 |  |  |\n| Row | a | b | c | d | e |\n| One | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |\n| Two | 6,000 | 7,000 | 8,000 | 9,000 | 1,100 |",
        # no header at all
        "| Net income | 4,100 | 3,900 |\n| Revenue | 9,000 | 8,000 |",
        # one data column
        "| Item | 2024 |\n| Cash | 1,000 |\n| Debt | 2,000 |",
    ]
    for table in cases:
        out = tr.render_page(table)
        assert out["text"] == table and not any(b["rebuilt"] for b in out["blocks"]), table


def test_prose_rows_stay_in_the_page_and_split_the_table():
    page = DETACHED + "\n" + PROSE_ROW + "\n" + RATIOS
    out = tr.render_page(page)
    assert PROSE_ROW in out["text"] and out["conserved"]
    assert out["text"].index("Interest rate(a)") < out["text"].index("A long sentence") < out["text"].index("CET1")


def test_conservation_net_keeps_the_original_when_figures_change(monkeypatch):
    real = tr.render_block

    def lossy(block, near_scale=None):
        res = real(block, near_scale)
        res.text = res.text.replace("19,912", "19,91")
        return res

    monkeypatch.setattr(tr, "render_block", lossy)
    out = tr.render_page(DETACHED)
    assert out["text"] == DETACHED and out["blocks"][0]["reason"] == "figures changed; original kept" and not out["blocks"][0]["rebuilt"]


def test_figures_ignore_years_and_dates_but_count_everything_else():
    assert tr.figures("December 31, 2024 net income 4,100 and (94) at 15.7 % in 2023") == ["4,100", "94", "15.7"]
    assert tr.conserved("a 1,000 | 1,000", "1,000 and 1,000") and not tr.conserved("a 1,000", "a 1,00")


def test_rendering_is_deterministic_and_pages_without_tables_are_untouched():
    assert tr.render_page(SPAN_HEADER)["text"] == tr.render_page(SPAN_HEADER)["text"]
    prose = "Net income was 4,100 million in 2024.\nA second paragraph."
    assert tr.render_page(prose)["text"] == prose


def test_grid_lists_row_column_and_printed_cell():
    grid = tr.render_page(DETACHED)["grid"]
    assert ("Credit(b)", "2022", "1,412 (c)") in grid and ("Private equity gains/(losses)", "2023", "(94)") in grid


CHANGE_TABLE = """| In millions of dollars, except as otherwise noted | 2024 | 2023 | Change 2024 vs. 2023 |
| Revenues | 81,100 | 75,500 | 7 |
| Expenses | 54,200 | 52,000 | 4 |
| Net income | 14,300 | 12,100 | 18 |"""

MIXED_UNITS = """| (in millions, except per share data) | 2024 | 2023 |
| Net income | $ 14,300 | 12,100 |
| Diluted earnings per share | $ 5.95 | 4.04 |
| Return on equity | 15.7 % | 14.0 % |
| Average shares (in thousands) | 2,401 | 2,380 |"""


def _by_row(cells):
    return {(c["row"], c["column"]): c for c in cells}


def test_every_rebuilt_cell_points_at_its_source_line_and_column():
    out = tr.render_page(SPAN_HEADER, page_id="77")
    lines = SPAN_HEADER.split("\n")
    assert out["cells"] and all(c["page"] == "77" for c in out["cells"])
    assert tr.verify(lines, out["cells"]) == []
    cell = _by_row(out["cells"])[("OTC", "2023 Gross payables")]
    assert (cell["line"], cell["col"], cell["original"], cell["printed"]) == (5, 5, "$ 161,901", "161,901")
    assert cell["period"] == "2023" and cell["unit"] == "in millions" and cell["unit_from"] == "table header"
    block = out["blocks"][0]
    assert (block["start"], block["end"]) == (1, 8) and len(block["source_sha256"]) == 64 and block["rendered_sha256"] != block["source_sha256"]


def test_verify_catches_a_cell_moved_to_the_wrong_column_or_line():
    out = tr.render_page(DETACHED)
    lines = DETACHED.split("\n")
    bad = [dict(c) for c in out["cells"]]
    bad[0]["col"] += 1
    assert any("expected" in p for p in tr.verify(lines, bad))
    bad = [dict(c) for c in out["cells"]]
    bad[1]["line"] = 99
    assert any("outside the page" in p for p in tr.verify(lines, bad))
    bad = [dict(c) for c in out["cells"]]
    bad[2]["printed"] = "9,999"
    assert any("cleaned" in p for p in tr.verify(lines, bad))
    two = [dict(c) for c in out["cells"] if c["column"] == "2024"]
    two[1] = {**two[1], "col": two[1]["col"] + 1, "original": split_cell(lines, two[1], 1)}
    assert any("built from source columns" in p for p in tr.verify(lines, two))


def split_cell(lines, cell, shift):
    return tr.split_row(lines[cell["line"]])[cell["col"] + shift]


def test_a_block_whose_cells_fail_the_source_check_is_kept_as_it_was(monkeypatch):
    real = tr.render_block

    def corrupt(block, near_scale=None):
        res = real(block, near_scale)
        if res.rebuilt:
            res.cells[0] = {**res.cells[0], "printed": "1"}
        return res
    monkeypatch.setattr(tr, "render_block", corrupt)
    out = tr.render_page(DETACHED)
    assert out["text"] == DETACHED and not out["blocks"][0]["rebuilt"] and out["blocks"][0]["reason"].startswith("source check failed")
    assert out["cells"] == [] and out["grid"] == []


def test_change_columns_are_named_by_their_heading_and_periods_go_to_the_others():
    out = tr.render_page(CHANGE_TABLE)
    assert out["blocks"][0]["rebuilt"], out["blocks"][0]["reason"]
    assert "| Row | 2024 | 2023 | Change 2024 vs. 2023 |" in out["text"]
    cells = _by_row(out["cells"])
    assert cells[("Net income", "2024")]["period"] == "2024" and cells[("Net income", "Change 2024 vs. 2023")]["period"] is None
    assert cells[("Net income", "Change 2024 vs. 2023")]["printed"] == "18"
    assert "amounts as printed: in millions of dollars, except as otherwise noted" in out["text"]


def test_units_come_from_the_cell_then_the_row_then_the_table_and_say_where():
    out = tr.render_page(MIXED_UNITS)
    cells = _by_row(out["cells"])
    assert out["blocks"][0]["rebuilt"], out["blocks"][0]["reason"]
    assert (cells[("Net income", "2024")]["unit"], cells[("Net income", "2024")]["unit_from"]) == ("in millions", "table header")
    assert (cells[("Diluted earnings per share", "2024")]["unit"], cells[("Diluted earnings per share", "2024")]["unit_from"]) == ("per share", "row label")
    assert (cells[("Return on equity", "2024")]["unit"], cells[("Return on equity", "2024")]["unit_from"]) == ("%", "cell")
    assert (cells[("Average shares (in thousands)", "2024")]["unit"], cells[("Average shares (in thousands)", "2024")]["unit_from"]) == ("in thousands", "row label")
    assert "except per share data" in out["blocks"][0]["scale_phrase"]


def test_a_table_without_a_label_column_is_left_alone():
    page = "| 2024 | 2023 |\n| 1,000 | 900 |\n| 2,000 | 1,800 |"
    out = tr.render_page(page)
    assert out["text"] == page and out["blocks"][0]["reason"] == "no row-label column"


def test_not_meaningful_markers_hold_a_cells_place_and_are_kept():
    page = "| Item | 2024 | 2023 |\n| Alpha | 1,000 | n/m |\n| Beta | 2,000 | 1,800 |\n| Gamma | 3,000 | 2,500 |"
    out = tr.render_page(page)
    assert out["blocks"][0]["rebuilt"] and "| Alpha | 1,000 | n/m |" in out["text"]
    assert _by_row(out["cells"])[("Alpha", "2023")]["printed"] == "n/m"


def test_a_prose_fragment_with_the_word_change_is_not_a_change_column():
    page = ("| Topic | 2024 | We expect any change in rates to affect the book | \n| Alpha | 1,000 | 5 |\n| Beta | 2,000 | 6 |\n| Gamma | 3,000 | 7 |")
    out = tr.render_page(page)
    assert not out["blocks"][0]["rebuilt"], "a long heading containing 'change' is text, and the period/column counts do not agree"


def test_the_scale_phrase_stops_at_the_cell_boundary_and_never_carries_figures():
    page = ("| In millions of dollars, except as otherwise noted | Scenario 1 | Scenario 2 |\n| Alpha | 1,000 | 5 |\n| Beta | 2,000 | 6 |\n| Gamma | 3,000 | 7 |")
    out = tr.render_page(page)
    assert out["blocks"][0]["scale_phrase"] == "in millions of dollars, except as otherwise noted"
    assert out["conserved"] and out["blocks"][0]["rebuilt"]
    assert tr._scale_phrase("in millions | 2024 | 2023") == "in millions"
    assert tr._scale_phrase("in millions of 2024 dollars") is None, "a phrase with a figure in it is not a scale statement"


def _ev(cid, text, image=None):
    return SimpleNamespace(candidate_id=cid, text=text, image_path=image, metadata={"image_path": image} if image else {})


def test_arm_b_changes_only_the_text_of_each_page():
    evidence = [_ev("vidore_1", DETACHED, "/p/1.png"), _ev("vidore_2", "plain prose")]
    out, cites = tr.arm_b({}, evidence, ["c1", "c2"])
    assert [e.candidate_id for e in out] == ["vidore_1", "vidore_2"] and cites == ["c1", "c2"]
    assert out[0].image_path == "/p/1.png" and out[1].text == "plain prose"
    assert out[0].text != DETACHED and evidence[0].text == DETACHED, "the input evidence is not modified"


def test_arm_c_swaps_the_image_for_a_crop_and_reports_missing_boxes(tmp_path):
    from PIL import Image

    img = tmp_path / "page.png"
    Image.new("RGB", (1000, 1400), "white").save(img)
    evidence = [_ev("vidore_1", DETACHED, str(img)), _ev("vidore_2", "x", str(img))]
    case = {"boxes": {"1": (0.1, 0.2, 0.9, 0.6)}, "crop_dir": tmp_path / "crops"}
    out, _ = tr.arm_c(case, evidence, ["a", "b"])
    assert out[0].image_path != str(img) and Path(out[0].image_path).exists() and out[0].metadata["crop"] == [0.1, 0.2, 0.9, 0.6]
    assert out[1].image_path == str(img) and out[1].metadata["crop"] == "missing"
    with Image.open(out[0].image_path) as crop:
        assert crop.size[0] < 1000 and crop.size[1] < 1400


# -- sweep over real page text, development partition only ------------------------------------

def _rules_pages():
    import bench.page_qa as pq

    roles = json.loads(partitions.OUT.read_text())["roles"]["rules"]
    gold = {g for q in pq.questions() if q["case_id"] in set(roles) for g in q["gold"]}
    pages = {}
    for path in sorted(pq.glob.glob(str(pq.VIDORE / "corpus/*/*/*.arrow"))):
        t = pq._arrow(path).select(["corpus_id", "markdown"])
        for cid, md in zip(t.column("corpus_id").to_pylist(), t.column("markdown").to_pylist()):
            if str(cid) in gold:
                pages[str(cid)] = md
    return pages


@pytest.mark.skipif(not Path("/mnt/example/user/.cache/huggingface/datasets/vidore___vidore_v3_finance_en").exists(), reason="local ViDoRe cache not present")
def test_real_development_pages_keep_every_figure_and_do_not_grow():
    pages = _rules_pages()
    assert len(pages) > 50
    changed = 0
    for cid, md in pages.items():
        out = tr.render_page(md)
        assert out["conserved"], f"figures changed on page {cid}"
        assert len(out["text"]) <= 1.06 * len(md), f"page {cid} grew by more than 6%"
        assert tr.render_page(md)["text"] == out["text"]
        assert tr.verify(md.split("\n"), out["cells"]) == [], f"a rebuilt cell on page {cid} does not trace to its source"
        assert all(c["period"] is None or c["period"] in c["column"] for c in out["cells"]), f"period not in column name on page {cid}"
        changed += out["text"] != md
    assert 0 < changed < len(pages), "the renderer must act on some pages and leave others alone"
