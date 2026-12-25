"""bench.b2_audit on invented pages: the funnel's categories, the causes, containment and the window."""

import pytest

from bench import b2_audit as au

INCOME = """| In millions of dollars | 2024 | 2023 |
| Net income | 12,700 | 9,200 |
| Operating expenses | 53,000 | 51,000 |
| Dividends paid | 4,000 | 3,900 |"""
UNNAMED = "| Item | 1,000 | 900 |\n| Alpha | 2,000 | 1,800 |\n| Beta | 3,000 | 2,500 |"


def pair(query, md, ref="Net income was $12,700 million.", case="c1", page="1"):
    return {"case_id": case, "query": query, "page": page, "markdown": md, "reference": ref}


def test_every_pair_ends_in_one_category_and_b_ineligible_is_told_from_a_b2_fallback():
    ps = [pair("What was the net income in 2024?", INCOME, page="1"), pair("What was the net income in 2024?", "prose only, 12,700 million", page="2"),
          pair("What was alpha?", UNNAMED, page="3"), pair("What was the net income in 2019?", INCOME, page="4")]
    out = au.audit_pairs(ps)
    t = out["terminal_categories"]["en"]
    assert t["B2 acted"] == 1 and t["page has no table"] == 1
    assert sum(n for k, n in t.items() if k.startswith("B-ineligible")) == 1 and t["B2 fallback: period_absent"] == 1
    assert out["stage_summary"]["en"] == {"page has no table": 1, "page has tables, none eligible for B": 1, "B-eligible page, B2 fell back": 1, "B2 acted": 1}
    assert out["cause_of_not_acting"]["en"]["table extraction"] >= 1 and out["cause_of_not_acting"]["en"]["row/period alignment"] >= 1


def test_german_questions_are_grouped_apart_and_the_glossary_effect_is_measured():
    out = au.audit_pairs([pair("Wie hoch war der Nettogewinn im Jahr 2024?", INCOME)])
    assert out["by_group"] == {"de/it": 1} and out["terminal_categories"]["de/it"] == {"B2 acted": 1}
    assert out["glossary_effect_on_b_eligible_pages_non_english"] == {"acts with glossary, not without": 1}


def test_a_relaxation_that_makes_b2_act_moves_the_blame_to_the_rules():
    md = "| Item | 2024 | 2023 |\n" + "\n".join(f"| Interest income segment {i} | {i}00 | {i}10 |" for i in range(1, 9))
    out = au.audit_pairs([pair("What was interest income?", md)])
    assert "B2 acted" not in out["terminal_categories"]["en"]
    code = next(k for k in out["terminal_categories"]["en"] if k.startswith("B2 fallback"))
    assert code in ("B2 fallback: too_many_rows", "B2 fallback: below_floor"), code
    assert out["cause_of_not_acting"]["en"].get("conservative rules") == 1 or out["cause_of_not_acting"]["en"].get("no match") == 1


def test_containment_checks_the_reference_figures_in_the_excerpt_across_scales():
    ps = [pair("What was the net income in 2024?", INCOME, ref="Net income was $12.7 billion in 2024.")]
    assert au.containment(ps)["rules as they are"] == {"acted": 1, "excerpt has all reference figures present on the page": 1}
    assert au.figure_in("12.7", "Net income | 2024 | 12,700") and not au.figure_in("99", "Net income | 2024 | 12,700")


def test_availability_separates_the_window_the_page_and_nowhere():
    filler = "Narrative sentence about the quarter. " * 80
    ps = [pair("q", "Revenue 5,000", ref="Revenue was 5,000."), pair("q", filler + " Revenue 7,000", ref="Revenue was 7,000."),
          pair("q", "Revenue 5,000", ref="Revenue was 9,999."), pair("q", "Revenue 5,000", ref="Revenue rose.")]
    a = au.availability(ps)
    assert a["all in the served window"] == 1 and a["on the page but beyond the window"] == 1 and a["not in the page text at all"] == 1 and a["reference has no figure"] == 1


def test_the_window_is_what_the_controller_keeps():
    assert au.windowed("x" * 3000).endswith("…[evidence_text_truncated]") and len(au.windowed("x" * 3000)) < 2450
    assert au.windowed("  short  ") == "short"


def test_tokens_are_counted_with_the_deployed_tokenizer_when_present():
    if not au.TOKENIZER.exists():
        pytest.skip("tokenizer file not present")
    tok = au.tokenizer()
    assert len(tok.encode("Net income was 12,700 million.").ids) > 5
