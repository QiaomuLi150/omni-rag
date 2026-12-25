"""B2, query-focused table rendering: selection, periods, units, multi-level headers, provenance, fallback, and the absence of any oracle."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench import table_focus as tf
from bench import table_render as tr

PAYABLES = """Interest rate contracts are shown below.
| Notes to consolidated financial statements | Notes to consolidated financial statements |  |  |  |  |  |  |
|  |  |  | 2024 |  |  |  | 2023 |
| December 31, (in millions) | December 31, (in millions) | Gross payables | Amounts netted | Net payables | Gross payables | Amounts netted | Net payables |
| Interest rate contracts: | Interest rate contracts: |  |  |  |  |  |  |
| OTC | OTC | 138,215 | (130,375) | 7,840 | $ 161,901 | $ (152,467) | 9,434 |
| Exchange-traded | Exchange-traded | 363 | (352) | 11 | 436 | (390) | 46 |
| Foreign exchange contracts: | Foreign exchange contracts: |  |  |  |  |  |  |
| OTC | OTC | 91,000 | (80,000) | 11,000 | 88,000 | (70,000) | 18,000 |
| Total | Total | 273,133 | (264,989) | 8,144 | 238,344 | (228,586) | 9,758 |
After the table the text continues."""

INCOME = """| In millions of dollars, except as otherwise noted | 2024 | 2023 | Change 2024 vs. 2023 |
| Net interest income | 54,095 | 54,900 | (1) |
| Non-interest revenue | 27,044 | 23,562 | 15 |
| Total revenues, net of interest expense | 81,139 | 78,462 | 3 |
| Operating expenses | 53,000 | 51,000 | 4 |
| Provision for credit losses | 8,400 | 9,100 | (8) |
| Net income | 12,700 | 9,200 | 38 |"""

RATIOS = """| Capital ratios | 2024 | 2023 |
| CET1 capital ratio | 13.6 % | 13.3 % |
| Tier 1 capital ratio | 15.2 % | 14.9 % |
| Total capital ratio | 16.8 % | 16.1 % |
| Supplementary leverage ratio | 5.9 % | 5.8 % |"""


def lines_of(result):
    return [l for l in result["text"].split("\n") if " | " in l and "(" in l and l.count("|") == 2]


def test_the_asked_row_and_period_are_selected_with_value_unit_and_header_path():
    r = tf.focus_page(PAYABLES, "What were the net payables of OTC interest rate contracts in 2024?")
    assert r["excerpt"] is not None, r["fallback"]
    assert r["text"].startswith("[Relevant to the question")
    assert "Interest rate contracts: > OTC | 2024 > Net payables | 7,840 (in millions)" in r["text"]
    assert not any("2023" in l for l in r["excerpt"].text.split("\n")[1:]), "a year not asked for is not in the excerpt"
    assert r["text"].endswith(tr.render_page(PAYABLES)["text"]), "the complete rebuilt table follows unchanged"


def test_a_question_that_names_no_period_gets_every_period_column_of_the_row():
    r = tf.focus_page(INCOME, "What was the net income of the company?")
    assert r["excerpt"] is not None, r["fallback"]
    assert "Net income | 2024 | 12,700 (in millions of dollars, except as otherwise noted)" in r["text"] or "Net income | 2024 | 12,700" in r["text"]
    assert "Net income | 2023 | 9,200" in r["text"] and all("Change" not in l for l in r["excerpt"].text.split("\n")[1:])


def test_a_question_about_a_change_also_gets_the_change_column():
    r = tf.focus_page(INCOME, "By how much did net income change between 2023 and 2024?")
    texts = r["excerpt"].text
    assert "Net income | Change 2024 vs. 2023 | 38" in texts and "2024 | 12,700" in texts and "2023 | 9,200" in texts


def test_units_come_from_the_cell_and_are_said_to_be_missing_when_not_stated():
    r = tf.focus_page(RATIOS, "What was the CET1 ratio in 2024?")
    assert "CET1 capital ratio | 2024 | 13.6 % (%)" in r["text"]
    bare = "| Item | 2024 | 2023 |\n| Alpha widgets | 1,000 | 900 |\n| Beta gadgets | 2,000 | 1,800 |\n| Gamma | 3,000 | 2,500 |"
    r = tf.focus_page(bare, "How many alpha widgets in 2024?")
    assert "Alpha widgets | 2024 | 1,000 (unit not stated)" in r["text"]


def test_every_excerpt_value_is_traceable_to_its_source_cell_and_present_in_the_full_table():
    for page, q in ((PAYABLES, "net payables of OTC interest rate contracts in 2024"), (INCOME, "net income 2023"), (RATIOS, "Tier 1 capital ratio 2024")):
        r = tf.focus_page(page, q)
        assert r["excerpt"] is not None, (q, r["fallback"])
        assert tf.verify_excerpt(page, r) == []
        for c in r["excerpt"].cells:
            raw = tr.split_row(page.split("\n")[c["line"]])[c["col"]]
            assert raw == c["original"] and c["printed"] in raw.replace("$", "").replace("  ", " ").strip() or c["printed"] == tr.clean_cell(raw)


def test_a_generic_question_falls_back_to_b_exactly():
    r = tf.focus_page(PAYABLES, "What was the total in 2024?")
    assert r["excerpt"] is None and r["text"] == tr.render_page(PAYABLES)["text"]
    assert r["fallback"]


def test_a_period_the_table_lacks_falls_back():
    r = tf.focus_page(INCOME, "What was the net income in 2019?")
    assert r["excerpt"] is None and "period" in r["fallback"]


def test_many_matching_rows_or_a_wide_selection_fall_back():
    rows = "\n".join(f"| Interest income segment {i} | {i}00 | {i}10 |" for i in range(1, 12))
    page = "| Item | 2024 | 2023 |\n" + rows
    r = tf.focus_page(page, "What was interest income?")
    assert r["excerpt"] is None and ("too generic" in r["fallback"] or "confidence" in r["fallback"])


def test_unmatched_words_and_other_languages_do_not_create_a_selection():
    r = tf.focus_page(INCOME, "Wie hoch war der Nettogewinn im Jahr 2024?", glossary=False)
    assert r["excerpt"] is None, "no English word to match, no glossary and no translation: B's page is returned as it is"
    assert r["text"] == tr.render_page(INCOME)["text"]
    r = tf.focus_page(INCOME, "Wie hoch war der Nettogewinn im Jahr 2024?")
    assert r["excerpt"] is not None and "Net income | 2024 | 12,700" in r["text"] and r["profile"].translated_by_glossary
    r = tf.focus_page(INCOME, "Wie hoch war der Nettogewinn im Jahr 2024?", query_en="What was the net income in 2024?")
    assert r["excerpt"] is not None and "Net income | 2024 | 12,700" in r["text"]
    r = tf.focus_page(RATIOS, "Wie hoch war die CET1 capital ratio 2024?")
    assert r["excerpt"] is not None and "CET1 capital ratio | 2024 | 13.6 %" in r["text"], "English terms, an acronym and a year carry across languages"
    r = tf.focus_page(RATIOS, "Qual era il CET1 nel 2024?")
    assert r["excerpt"] is not None and "CET1 capital ratio | 2024 | 13.6 %" in r["text"], "with the glossary the filler is dropped and the acronym names the only matching row"
    r = tf.focus_page(RATIOS, "Qual era il CET1 nel 2024?", glossary=False)
    assert r["excerpt"] is None, "without it, the untranslated words count against every row"


def test_a_page_without_a_rebuilt_table_is_b_unchanged():
    prose = "Net income rose in 2024.\nThe firm grew."
    r = tf.focus_page(prose, "What was net income in 2024?")
    assert r["excerpt"] is None and r["text"] == prose


def test_the_window_scope_ignores_tables_the_reader_would_not_get_and_page_scope_reads_them():
    filler = "Narrative sentence about the quarter. " * 80            # about 3,000 characters
    page = filler + "\n" + INCOME
    narrow = tf.focus_page(page, "What was net income in 2024?", scope="window")
    wide = tf.focus_page(page, "What was net income in 2024?", scope="page")
    assert narrow["excerpt"] is None and "beyond the window" in narrow["fallback"]
    assert wide["excerpt"] is not None


def test_the_result_is_deterministic():
    a, b = tf.focus_page(PAYABLES, "net payables OTC 2024"), tf.focus_page(PAYABLES, "net payables OTC 2024")
    assert a["text"] == b["text"]


def test_section_context_separates_equally_named_rows():
    r = tf.focus_page(PAYABLES, "OTC net payables 2024")
    if r["excerpt"] is not None:
        assert "Interest rate contracts: > OTC" in r["excerpt"].text and "Foreign exchange contracts: > OTC" in r["excerpt"].text
    else:
        pytest.fail(r["fallback"])


def test_the_module_reads_no_reference_label_gold_flag_or_outcome():
    tree = ast.parse(Path(tf.__file__).read_text())
    banned = {"reference", "oracle", "gold", "ground_truth", "review_labels", "page_qa", "answer_score", "cells_oracle", "expected_value"}
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[-1] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {node.module.split(".")[-1]} | {a.name for a in node.names}
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.keyword) and node.arg:
            names.add(node.arg)
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            names.add(node.slice.value)
    assert not (names & banned), names & banned


def test_arm_b2_changes_only_page_text_and_records_why_a_page_fell_back():
    from bench import reader_replay

    ev = lambda cid, text, img=None: SimpleNamespace(candidate_id=cid, text=text, image_path=img, metadata={"image_path": img} if img else {})
    evidence = [ev("vidore_1", INCOME, "/p/1.png"), ev("vidore_2", "plain prose without any table")]
    out, cites = tf.arm_b2({"query": "What was the net income in 2024?"}, evidence, ["c1", "c2"])
    assert [e.candidate_id for e in out] == ["vidore_1", "vidore_2"] and cites == ["c1", "c2"] and out[0].image_path == "/p/1.png"
    assert out[0].metadata["b2"] == "excerpt" and out[1].metadata["b2"].startswith("fallback") and out[1].text == "plain prose without any table"
    assert evidence[0].text == INCOME, "the input is not modified"
    assert reader_replay.ARMS["B2"] and reader_replay.ARM_STATUS["B2"].startswith("draft")
    assert "B2" not in {a for a, s in reader_replay.ARM_STATUS.items() if s == "confirmatory"}


def test_names_are_not_content_but_only_in_text_that_is_clearly_english():
    assert tf.analyze_query("How much did JPMorgan Chase's total asset management fee increase from 2023 to 2024?").terms == ["total", "asset", "management", "fee"]
    assert "citigroup" not in tf.analyze_query("What was the amount of share repurchases of Citigroup in 2024?").terms
    assert "cet1" in tf.analyze_query("What was the CET1 ratio of the Firm?").terms and "roe" in tf.analyze_query("What was the ROE in 2024?").terms
    german = tf.analyze_query("Wie hoch war der Nettogewinn der Bank of America vs Citigroup 2024?", glossary=False)
    assert "nettogewinn" in german.terms, "German capitalises every noun; no word is dropped as a name there"
    assert "Revenue".lower() in tf.analyze_query("Revenue in 2024?").terms, "the first word of a sentence is not taken for a name"


def test_a_company_name_alone_cannot_choose_a_row():
    page = "| Item | 2024 | 2023 |\n| Citigroup's net income | 12,682 | 9,228 |\n| Dividends paid | 4,000 | 3,900 |\n| Interest paid | 1,000 | 900 |"
    r = tf.focus_page(page, "What was the amount of the share repurchase program of Citigroup in 2024?")
    assert r["excerpt"] is None, "the words that matter (share, repurchase) match no row; the name must not carry the selection"


def test_a_cell_holding_two_figures_is_a_doubtful_layout_and_causes_a_fallback():
    page = "| Item | 2024 | 2023 |\n| Investment banking fees | 24,460 6,519 | 6,686 |\n| Dividends paid | 4,000 | 3,900 |\n| Interest paid | 1,000 | 900 |"
    r = tf.focus_page(page, "What were the investment banking fees in 2024?")
    assert r["excerpt"] is None and "exactly one figure" in (r["fallback"] or "")


def test_the_glossary_reads_german_and_italian_without_a_model():
    from bench import fin_glossary as g

    assert g.fold("Rückkäufe") == "ruckkaufe" and g.fold("Größe") == "grosse" and g.fold("attività") == "attivita"
    assert g.translate_word("Aktienrückkäufe") == "share repurchase" and g.translate_word("utile") == "income"
    assert g.translate_word("Citigroup") == "" and g.translate_word("hoch") == "" and g.translate_word("der") == "", "entities, fillers and function words name no row"
    assert g.translate_word("xyzzy") is None
    assert "interest" in g.translate_word("Zinsüberschussquote").split() and "ratio" in g.translate_word("Zinsüberschussquote").split(), "a German compound is split by its listed parts"
    assert g.language_of(["Wie", "hoch", "war", "der", "Nettogewinn", "und", "die"]) == "de" and g.language_of(["Quali", "sono", "il", "capitale", "della", "banca"]) == "it"
    de = tf.analyze_query("Wie hoch war die Kapitalquote CET1 im Jahr 2024?")
    it = tf.analyze_query("Qual è il rapporto CET1 di Citigroup nel 2024?")
    assert set(de.terms) >= {"cet1", "equity", "ratio"} and de.language == "de" and de.translated_by_glossary
    assert set(it.terms) == {"cet1", "ratio"} and it.language == "it" and "citigroup" not in it.terms
    ch = tf.analyze_query("Um wie viel sind die Zinserträge 2024 gestiegen?")
    assert ch.wants_change and {"interest", "income"} <= set(ch.terms)


def test_a_translated_question_selects_the_same_cells_as_the_english_one():
    en = tf.focus_page(RATIOS, "What was the CET1 capital ratio in 2024?")
    de = tf.focus_page(RATIOS, "Wie hoch war die CET1 Kapitalquote 2024?")
    it = tf.focus_page(RATIOS, "Qual è il rapporto di capitale CET1 nel 2024?")
    assert en["excerpt"] is not None and de["excerpt"] is not None
    assert [c["printed"] for c in en["excerpt"].cells] == [c["printed"] for c in de["excerpt"].cells] == ["13.6 %"]


def test_every_fallback_has_a_code_for_the_audit():
    cases = [(PAYABLES, "What was the total in 2024?", "generic_only"), (INCOME, "What was the net income in 2019?", "period_absent"),
             ("plain prose", "What was net income in 2024?", "no_table_rebuilt"), (INCOME, "zzz qqq", "no_row_word")]
    for page, q, code in cases:
        r = tf.focus_page(page, q)
        assert r["fallback_code"] == code, (q, r["fallback"])
    rows = "\n".join(f"| Interest income segment {i} | {i}00 | {i}10 |" for i in range(1, 12))
    assert tf.focus_page("| Item | 2024 | 2023 |\n" + rows, "What was interest income segment?")["fallback_code"] in ("too_many_rows", "below_floor")
    codes = {c for _, c in tf.FALLBACK_CODES}
    assert len(codes) == len(tf.FALLBACK_CODES), "codes are unique"


def test_the_audit_can_relax_one_constant_at_a_time():
    q = "What was the net income in 2024?"
    strict = tf.focus_page(INCOME, q, params={"MAX_CELLS": 0})
    assert strict["excerpt"] is None and strict["fallback_code"] == "too_many_cells"
    assert tf.focus_page(INCOME, q)["excerpt"] is not None
