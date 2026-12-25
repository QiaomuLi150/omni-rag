"""B2: query-focused table rendering (DRAFT; not frozen; not part of any approved experiment).

B (``bench.table_render``) repairs every table it is confident about, whatever is asked.  B2 starts from B's rebuilt
tables and, for the question at hand, puts at the top of a page the few table cells that answer it, as one short
excerpt, and leaves the full rebuilt table below it untouched.  Nothing is removed from the page: the excerpt is an
addition, so a wrong selection costs reader attention, not information.

What the excerpt says, for each selected cell::

    <section > >row label> | <period > column heading> | <value as printed> <unit>

* **Metric and row:** the question's content words (after stemming and a small fixed synonym table) are matched to the
  row labels of the page's rebuilt tables.  A word that appears in no row label of the page is ignored (a company name,
  a verb); words that appear in many rows count for less.  A row is selected only if it covers most of the question's
  matchable weight *and* the label has little else in it.
* **Period:** years, quarters and dates named in the question select the columns whose period contains them; a
  question that names none gets every period column of the table; a question that asks for a change or a comparison
  also gets the table's change columns.
* **Unit:** each value carries the unit B recorded for it (``%`` in the cell, a unit named by the row, else the table's
  scale as printed), or says that none is stated.
* **Multi-level headers:** the column is written as its path, ``2024 > Net payables``, from the period and the heading
  B assigned, and the full table with all its header levels follows unchanged.
* **Provenance:** every excerpt cell keeps its page, table, source line and column and the raw source text
  (``Excerpt.cells``); ``table_render.verify`` checks them against the page.

**Fallback.** Whenever extraction is uncertain, the page is returned exactly as B returns it (and so, where B is not
confident either, exactly as served) and the reason is recorded.  Uncertain means any of: the question gives nothing to
match; no row reaches the confidence floor; more rows match than ``MAX_ROWS`` (the question is generic); the best rows
are in more than ``MAX_TABLES`` tables; the question names a period the table does not have; the selection would be
wider than ``MAX_CELLS`` cells; the excerpt would be longer than ``MAX_CHARS``.

**Language.** Row labels are English; the DEV questions are mostly German and Italian.  Matching uses ``query_en`` (the
English text of the question) when given, else the question as asked, whose acronyms, figures and English words still
match.  Producing ``query_en`` takes a model call (the production ``QueryTranslator``); this module makes none.

**No oracle.** The inputs are the page text and the question (and its translation).  No reference answer, reviewer
label, oracle cell, gold-page flag or outcome is read, and a test checks that this file mentions none.  The constants
below were fixed from general reading of financial statements and synthetic tables, not tuned on any label.

**Scope.** ``scope="window"`` (default) considers only tables that start inside the first ``window`` characters of the
page as the reader would get it, so the excerpt is a representation of what the reader already has; ``scope="page"``
also reads tables beyond the window, which adds information the served page does not deliver and must be reported as a
separate variant.
"""

from __future__ import annotations

import copy
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from bench import table_render as tr

# ---- fixed constants (not tuned on any label) ------------------------------------------------------
MAX_ROWS = 6              # more matching rows than this means the question is generic
MAX_TABLES = 2            # the selected rows may sit in at most this many tables
MAX_CELLS = 24            # selected values in the whole excerpt
MAX_CHARS = 900           # length of the excerpt
MIN_SCORE = 0.55          # confidence floor of a row (F-measure of label coverage and label precision, weighted)
SCORE_BAND = 0.15         # rows within this of the best score are kept together
MAX_PERIOD_COLUMNS = 8    # a question that names no period gets at most this many columns
WINDOW = 2400             # characters of a page the reader gets (the controller's per-page limit with five pages)
UNMATCHED_WEIGHT = 0.5    # weight of a question word that matches no row label and no column heading, counted against every row
MIN_COVERAGE = 0.6        # share of the question's (weighted) words the best row must account for
GENERIC_WEIGHT = 0.3      # weight of words that name a family of rows rather than one (total, net, other ...)

# message prefix -> code, for the coverage audit (the message carries the numbers, the code is what is counted)
FALLBACK_CODES = [
    ("the question gives no content word", "no_content_word"), ("no table was rebuilt", "no_table_rebuilt"), ("the rebuilt tables start beyond", "beyond_window"),
    ("no word of the question appears in any row label", "no_row_word"), ("no row label shares", "no_row_share"), ("only generic words", "generic_only"),
    ("no row reaches the confidence floor", "below_floor"), ("rows match: the question is too generic", "too_many_rows"), ("the matching rows are in", "too_many_tables"),
    ("the question names a period that", "period_absent"), ("no column heading of the matching table", "column_words_absent"), ("no period named and the table has more", "too_many_periods"),
    ("no column of the matching rows qualifies", "no_column"), ("values would be selected", "too_many_cells"), ("a selected cell does not hold exactly one figure", "doubtful_cell"),
    ("the excerpt would be", "too_long"),
]
DEFAULTS = {"MAX_ROWS": MAX_ROWS, "MAX_TABLES": MAX_TABLES, "MAX_CELLS": MAX_CELLS, "MAX_CHARS": MAX_CHARS, "MIN_SCORE": MIN_SCORE, "SCORE_BAND": SCORE_BAND,
            "MAX_PERIOD_COLUMNS": MAX_PERIOD_COLUMNS, "UNMATCHED_WEIGHT": UNMATCHED_WEIGHT, "MIN_COVERAGE": MIN_COVERAGE}   # the audit may override these to ask which one blocks a page

_STOP = set("""a an the of in on at to for from by with without and or but not no is are was were be been being do does did has have had
what which who whom whose when where why how many much more most less least than then that this these those it its their there
between among per as into over under about during after before above below within across also only both each other
company group firm bank banks bank's year years amount value level figure number total_ reported report reports according stated state
please provide give list describe explain identify compare calculate show tell find
""".split())
_GENERIC = {"total", "net", "other", "gross", "average", "adjusted", "reported", "consolidated"}
_CHANGE_WORDS = {"compare", "change", "changed", "changes", "increase", "increased", "decrease", "decreased", "grow", "grew", "growth", "rise", "rose", "fall", "fell",
                 "decline", "declined", "difference", "differ", "variance", "versus", "vs", "compared", "comparison", "yoy"}
# word groups that name the same line item in financial statements (canonical form first); lower case, stemmed form is applied after
_SYNONYMS = [
    ("revenue", "revenue", "sale", "turnover"),
    ("income", "income", "earning", "profit"),
    ("expense", "expense", "cost", "charge"),
    ("loan", "loan", "lending", "advance"),
    ("deposit", "deposit"),
    ("asset", "asset"),
    ("liability", "liability", "liabilitie", "obligation"),
    ("equity", "equity", "capital"),
    ("provision", "provision", "allowance"),
    ("nii", "nii"),
    ("eps", "eps"),
    ("roe", "roe"),
    ("rwa", "rwa"),
    ("cet1", "cet1"),
    ("share", "share", "stock"),
    ("dividend", "dividend", "payout"),
    ("tax", "tax", "taxe"),
]
_CANON = {w: group[0] for group in _SYNONYMS for w in group}
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_QUARTER = re.compile(r"\b(?:q([1-4])|([1-4])q)\b", re.I)
_WORD = re.compile(r"[^\W\d_][^\W_]*(?:['’][^\W\d_]+)?")


def _function_words() -> Set[str]:
    from src.gateway.query_language import _ENGLISH, _OTHER

    return set(_ENGLISH) | set(_OTHER)


_FUNCTION = _function_words()


def stem(word: str) -> str:
    w = word.lower().replace("’", "'")
    w = re.sub(r"'s$", "", w)
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("sses"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    return _CANON.get(w, w)


@dataclass
class QueryProfile:
    terms: List[str]                       # content stems, in order, without repeats
    years: Set[str] = field(default_factory=set)
    quarters: Set[str] = field(default_factory=set)
    wants_change: bool = False
    language_note: str = ""
    language: str = "en"                   # en | de | it | unknown (the language the words were read in)
    unknown: List[str] = field(default_factory=list)   # words of a non-English question the glossary could not translate
    translated_by_glossary: bool = False


def _clearly_english(text: str) -> bool:
    """English with no doubt: the translator's test says so and no word of another language, no accented letter, is present."""
    from src.gateway.query_language import _ACCENTED, _OTHER, looks_english

    words = {w.lower() for w in _WORD.findall(text)}
    return looks_english(text) and not (words & _OTHER) and not _ACCENTED.search(text)


def _is_entity(token: str, index: int, english: bool) -> bool:
    """A name (company, person, place) rather than a line item: in English text, a capitalised word that does not open the
    sentence, and an all-capitals token that is not a known metric acronym or does not contain a digit.  Not applied to
    text that is not English (German capitalises every noun)."""
    if not english or not token or index == 0:
        return False
    if token.isupper():
        return not (_CANON.get(token.lower(), token.lower()) in {g[0] for g in _SYNONYMS} or any(ch.isdigit() for ch in token))
    return token[0].isupper()


def analyze_query(query: str, query_en: Optional[str] = None, glossary: bool = True) -> QueryProfile:
    """The question as terms.  English text (given as ``query_en`` or clearly English as asked) is read as it is; German and Italian
    are read through the small deterministic glossary (``bench.fin_glossary``) unless ``glossary`` is false; words it cannot
    translate stay as they are (an English term inside the question, an acronym, still matches) and are counted."""
    from bench import fin_glossary

    text = query_en if query_en else query
    english = bool(query_en) or _clearly_english(query)
    years = set(_YEAR.findall(text)) | set(_YEAR.findall(query))   # the question as asked also contributes its years
    quarters = {a or b for a, b in _QUARTER.findall(text)}
    tokens = [m.group(0) for m in _WORD.finditer(text)]
    wants_change = any(w.lower() in _CHANGE_WORDS for w in tokens)
    terms: List[str] = []
    unknown: List[str] = []
    note, lang, used = "english text supplied" if query_en else ("english" if english else "question as asked, not English"), "en", False

    def add(word: str) -> None:
        nonlocal wants_change
        w = word.lower()
        if w in _CHANGE_WORDS:
            wants_change = True
            return
        if w in _STOP or w in _FUNCTION or _YEAR.fullmatch(w):
            return
        st = stem(w)
        if len(st) >= 2 and st not in terms:
            terms.append(st)

    if english or not glossary:
        for i, tok in enumerate(tokens):
            if not _is_entity(tok, i, english):
                add(tok)
    else:
        lang = fin_glossary.language_of([t for t in tokens])
        used = True
        for tok in tokens:
            tr_ = fin_glossary.translate_word(tok)
            if tr_ is None:
                unknown.append(tok)
                add(fin_glossary.fold(tok))
            else:
                for w in tr_.split():
                    add(w)
        note = f"glossary ({lang}): {len(unknown)} of {len(tokens)} words untranslated"
    return QueryProfile(terms, years, quarters, wants_change, note, lang, unknown, used)


def _label_terms(label: str) -> List[str]:
    out: List[str] = []
    for w in _WORD.findall(label.lower()):
        if w in _STOP:
            continue
        st = stem(w)
        if len(st) >= 2 and st not in out:
            out.append(st)
    return out


@dataclass
class Excerpt:
    text: str
    cells: List[Dict[str, Any]]
    rows: List[Dict[str, Any]]


def _sections(lines: Sequence[str], start: int, end: int, first_data_col: int) -> Dict[int, str]:
    """Section label in force at each line of a table block.

    Header rows (up to the last row before the first figure that has text over a data column) are not sections.  After
    them, a row whose only content lies left of the data columns names a group (``Interest rate contracts:``) for the
    figure rows that follow, until the next such row."""
    rows = [(n, tr.split_row(lines[n])) for n in range(start, end) if tr.is_table_line(lines[n]) and not re.match(r"^\s*\|?\s*:?-{3,}", lines[n])]
    first_figure = next((n for n, r in rows if any(tr.kind(c) in ("number", "dash") for c in r)), end)
    header_end = max((n for n, r in rows if n < first_figure and any(c.strip() for c in r[first_data_col:])), default=start - 1)
    section, out = "", {}
    for n, row in rows:
        left_only = not any(c.strip() for c in row[first_data_col:])
        text = " ".join(tr._dedupe([c for c in row[:first_data_col] if tr.kind(c) == "text"]))
        if n > header_end and left_only and text:
            section = text
        out[n] = "" if n <= header_end else section
    return out


def _column_path(cell: Dict[str, Any]) -> str:
    period, name = cell.get("period"), cell["column"]
    if period and name.startswith(period):
        rest = name[len(period):].strip()
        return f"{period} > {rest}" if rest else period
    return name


def _period_matches(cell: Dict[str, Any], profile: QueryProfile) -> bool:
    name = cell["column"]
    if profile.years and not any(y in name for y in profile.years):
        return False
    if profile.quarters and not any(re.search(rf"\bq{q}\b|\b{q}q\b", name, re.I) for q in profile.quarters):
        return False
    return True


def focus_page(markdown: str, query: str, query_en: Optional[str] = None, page_id: Optional[str] = None, window: int = WINDOW, scope: str = "window", glossary: bool = True,
               params: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """B's page text with, when confident, a query-focused excerpt on top.  Always returns ``text``, ``fallback`` (None or the reason), ``excerpt``."""
    P = {**DEFAULTS, **(params or {})}
    rendered = tr.render_page(markdown, page_id)
    base = {"text": rendered["text"], "page": page_id, "excerpt": None, "fallback": None, "b": rendered}

    def fall(reason: str) -> Dict[str, Any]:
        return {**base, "fallback": reason, "fallback_code": next((c for prefix, c in FALLBACK_CODES if prefix in reason), "other")}

    profile = analyze_query(query, query_en, glossary)
    if not profile.terms:
        return fall("the question gives no content word to match")
    cells = rendered["cells"]
    if not cells:
        return fall("no table was rebuilt on this page")
    lines = markdown.split("\n")
    blocks = {b["block"]: b for b in rendered["blocks"]}
    if scope == "window":
        cells = [c for c in cells if blocks[c["block"]]["offset"] < window]
        if not cells:
            return fall("the rebuilt tables start beyond the window")
    # rows of the page and the words that describe each: its label and the section it sits in
    sections: Dict[int, Dict[int, str]] = {}
    for blk in {c["block"] for c in cells}:
        sections[blk] = _sections(lines, blocks[blk]["start"], blocks[blk]["end"], min(x["col"] for x in rendered["cells"] if x["block"] == blk))
    rows: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    for c in cells:
        rows[(c["block"], c["line"])].append(c)
    section_of = {k: sections[k[0]].get(k[1], "") for k in rows}
    label_terms = {k: _label_terms(v[0]["row"]) for k, v in rows.items()}
    context_terms = {k: list(dict.fromkeys(label_terms[k] + _label_terms(section_of[k]))) for k in rows}
    df = Counter(t for ts in context_terms.values() for t in set(ts))
    headings = {c["column"]: set(_label_terms(c["column"][len(c["period"]):] if c.get("period") and c["column"].startswith(c["period"]) else c["column"])) for c in cells}
    heading_words = set().union(*headings.values()) if headings else set()
    row_terms = [t for t in profile.terms if df[t] > 0]
    column_terms = [t for t in profile.terms if df[t] == 0 and t in heading_words]          # "net payables": picks a column, not a row
    unmatched = [t for t in profile.terms if df[t] == 0 and t not in heading_words]
    if not row_terms:
        return fall("no word of the question appears in any row label")

    def weight(t: str) -> float:
        return (GENERIC_WEIGHT if t in _GENERIC else 1.0) / (1 + 0.25 * df[t])

    denominator = sum(weight(t) for t in row_terms) + P["UNMATCHED_WEIGHT"] * len(unmatched)         # words that matched nothing count against every row
    scored = []
    for key, ts in context_terms.items():
        hit = [t for t in ts if t in row_terms]
        if not hit:
            continue
        described = set(label_terms[key]) | set(hit)               # a section's words count for a row only where the question uses them
        coverage = sum(weight(t) for t in hit) / denominator
        precision = sum(weight(t) for t in hit) / sum(weight(t) for t in described)
        scored.append((2 * coverage * precision / (coverage + precision), coverage, key))
    if not scored:
        return fall("no row label shares a word with the question")
    best = max(x[0] for x in scored)
    top = [k for sc, _, k in scored if sc == best]
    if all(t in _GENERIC for k in top for t in context_terms[k] if t in row_terms):
        return fall("only generic words (total, net, other ...) matched")
    if best < P["MIN_SCORE"] or max(cv for sc, cv, _ in scored if sc == best) < P["MIN_COVERAGE"]:
        return fall(f"no row reaches the confidence floor (best score {best:.2f}, floor {P['MIN_SCORE']}; the question's other words match nothing or too little)")
    chosen = sorted((k for sc, _, k in scored if sc >= max(P["MIN_SCORE"], best - P["SCORE_BAND"])), key=lambda k: (k[0], k[1]))
    if len(chosen) > P["MAX_ROWS"]:
        return fall(f"{len(chosen)} rows match: the question is too generic (more than {P['MAX_ROWS']})")
    if len({k[0] for k in chosen}) > P["MAX_TABLES"]:
        return fall(f"the matching rows are in {len({k[0] for k in chosen})} tables (more than {P['MAX_TABLES']})")
    named = bool(profile.years or profile.quarters)
    picked: List[Dict[str, Any]] = []
    for key in chosen:
        row_cells = rows[key]
        period_cells = [c for c in row_cells if c.get("period")]
        wanted = [c for c in period_cells if _period_matches(c, profile)] if named else list(period_cells)
        if column_terms:
            wanted = [c for c in wanted if all(t in headings[c["column"]] for t in column_terms)]
        if profile.wants_change:
            wanted += [c for c in row_cells if not c.get("period") and tr._CHANGE.search(c["column"])]
        if named and not [c for c in period_cells if _period_matches(c, profile)]:
            return fall("the question names a period that the matching table does not have")
        if column_terms and not wanted:
            return fall("no column heading of the matching table carries the question's column words")
        if not named and len(period_cells) > P["MAX_PERIOD_COLUMNS"] and not column_terms:
            return fall(f"no period named and the table has more than {P['MAX_PERIOD_COLUMNS']} period columns")
        picked += sorted(wanted, key=lambda c: c["col"])
    if not picked:
        return fall("no column of the matching rows qualifies")
    if len(picked) > P["MAX_CELLS"]:
        return fall(f"{len(picked)} values would be selected (more than {P['MAX_CELLS']})")
    for c in picked:
        if len(tr.figures(c["printed"])) != 1 and not tr._DASH.match(c["printed"]):
            return fall(f"a selected cell does not hold exactly one figure ({c['printed']!r}): the source layout is doubtful")
    out_lines, out_cells = [], []
    for c in picked:
        sec = section_of[(c["block"], c["line"])]
        label = f"{sec} > {c['row']}" if sec and sec != c["row"] else c["row"]
        unit = c.get("unit") or "unit not stated"
        out_lines.append(f"{label} | {_column_path(c)} | {c['printed']} ({unit})")
        out_cells.append({**c, "section": sec, "column_path": _column_path(c)})
    head = "[Relevant to the question (rows chosen by matching its words; the complete table follows unchanged)]"
    excerpt_text = head + "\n" + "\n".join(out_lines)
    if len(excerpt_text) > P["MAX_CHARS"]:
        return fall(f"the excerpt would be {len(excerpt_text)} characters (more than {P['MAX_CHARS']})")
    score_of = {k: sc for sc, _, k in scored}
    ex = Excerpt(excerpt_text, out_cells, [{"block": k[0], "line": k[1], "label": rows[k][0]["row"], "section": section_of[k], "score": round(score_of[k], 3)} for k in chosen])
    return {**base, "text": excerpt_text + "\n\n" + rendered["text"], "excerpt": ex, "profile": profile}


def verify_excerpt(markdown: str, result: Dict[str, Any]) -> List[str]:
    """Every excerpt value must be a rebuilt cell of the page (traceable to its source) and appear verbatim in the full table below it."""
    ex = result.get("excerpt")
    if ex is None:
        return []
    problems = tr.verify(markdown.split("\n"), ex.cells)
    body = result["b"]["text"]
    for c in ex.cells:
        if c["printed"] not in body:
            problems.append(f"{c['printed']!r} is not in the rebuilt table")
    return problems


# ---------------------------------------------------------------------------
# Arm for bench.reader_replay (registered as a draft; never confirmatory)
# ---------------------------------------------------------------------------

def arm_b2(case: Dict[str, Any], evidence: list, citations: list):
    """All delivered pages as B renders them, each with its query-focused excerpt when B2 is confident; images, order and citations unchanged.

    ``case['query']`` is the question; ``case['query_en']`` its English text if one was produced."""
    out = []
    for e in evidence:
        e = copy.copy(e)
        res = focus_page(e.text or "", case["query"], case.get("query_en"), str(e.candidate_id).replace("vidore_", ""), glossary=case.get("glossary", True))
        e.text = res["text"]
        e.metadata = dict(e.metadata or {})
        e.metadata["b2"] = "excerpt" if res["excerpt"] else f"fallback: {res['fallback']}"
        out.append(e)
    return out, citations
