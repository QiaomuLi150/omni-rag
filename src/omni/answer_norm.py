"""Deterministic, task-specific, GOLD-BLIND answer extraction for document QA and chart QA (evaluation side; the model prompt and the raw answer are never changed).

The product reader answers in a sentence ("Reply with one short sentence"), while DocVQA's ANLS and ChartQA's relaxed accuracy compare an extracted value.  ``normalize_answer(task, question, answer)`` sees only the
QUESTION and the model's ANSWER -- no gold, no evidence, no model -- and returns the answer reduced to the part that is new relative to the question:

* strip ``[citation]`` tags, surrounding quotes and the final full stop of a sentence or a number (not an abbreviation in a short answer);
* a short answer (<= 4 words, or <= 3 for charts) is kept as written (``kept_short``);
* ``document_qa``: a single unambiguous run of answer words that do not occur in the question ('of', 'the', 'and' and similar may glue two such words together; a copula ends the run: "Jan. 19, 2017", "Executive Summary, cont.");
  a hyphenated word counts as new when any part of it is new ("Pepsi-Cola" is new, "caffeine-free" is not when the question says "caffeine free");
  when several candidate runs remain, or the question asks for a title/heading, the cleaned answer is preserved rather than dropping potentially meaningful words;
* ``chart_qa``: the numbers of the answer that are not numbers of the question (the last one if several), keeping their % / $ signs; with none, the document rule;
* if nothing in the answer is new the answer is kept (``no_new_span``).

Known limits (tested): an answer whose value repeats a word of the question may be kept whole; ambiguous multi-span answers are kept whole; a wrong answer stays wrong --
extraction cannot add information.  The function is deterministic and has no access to a label: the signature is the guarantee, and a test asserts it.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

TASKS = ("document_qa", "chart_qa")
_TAG = re.compile(r"\s*\[[^\]\n]{1,200}\]")
STOP = frozenset("""a an the is are was were be been being of in on at to for by with and or as that this these those it its from which who whom whose what when where how do does did not no yes there their
than then also into per about over under between among has have had can could would should may might will shall""".split())
GLUE = frozenset("of the and de for a an du von van".split())                  # may sit INSIDE a span ("Bank of America"); copulas and auxiliaries ("is", "was", "has") end it
_NUM = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?%?")
_TITLE_QUESTION = re.compile(
    r"^\s*(?:what\s+(?:is|was)\s+(?:the\s+)?(?:title|heading)\b|"
    r"heading\s+of\s+(?:the\s+)?(?:document|page)\b|"
    r"what\s+(?:is|was)\s+the\s+name\s+of\s+(?:the\s+)?(?:document|page)\b)",
    re.I,
)
_STRUCTURAL_BREAKS = frozenset("is are was were be been being has have had can could would should may might will shall".split())


def _clean(answer: Any) -> str:
    t = _TAG.sub("", str(answer or "")).strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    if t.endswith(".") and (len(t.split()) > 4 or t[-2:-1].isdigit()):          # a sentence's full stop or a number's; a short answer may END in an abbreviation ("Executive Summary, cont.")
        t = t[:-1].strip()
    return t


def _key(word: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def _parts(word: str) -> List[str]:
    return [k for k in (_key(p) for p in re.split(r"[-/]", word)) if k]


def _question_keys(question: str) -> set:
    return {k for w in str(question or "").split() for k in _parts(w)}


def _is_new(word: str, qkeys: set) -> bool:
    ps = _parts(word)
    return bool(ps) and any(p not in qkeys and p not in STOP for p in ps)


def _new_spans(question: str, text: str) -> List[Tuple[int, int]]:
    qkeys = _question_keys(question)
    words = text.split()
    new = [_is_new(w, qkeys) for w in words]
    spans: List[Tuple[int, int]] = []
    i = 0
    while i < len(words):
        if not new[i]:
            i += 1
            continue
        j = i
        while True:
            k = j + 1
            if k < len(words) and new[k]:
                j = k
            elif k + 1 < len(words) and not new[k] and _key(words[k]) in GLUE and new[k + 1]:       # one stop word between two new words ("Bank of America")
                j = k + 1
            else:
                break
        spans.append((i, j))
        i = j + 1
    return spans


def _longest_new_span(question: str, text: str) -> str:
    spans = _new_spans(question, text)
    if not spans:
        return ""
    words = text.split()
    if len(spans) != 1:
        # A trailing span after an answer-structure verb is still an
        # unambiguous value ("... is Bank of America"). Other multi-span
        # answers are deliberately preserved by the caller because choosing
        # one would discard a second clause without evidence.
        structural = []
        for previous, current in zip(spans, spans[1:]):
            between = words[previous[1] + 1 : current[0]]
            if any(_key(word) in _STRUCTURAL_BREAKS for word in between):
                structural.append(current)
        if len(structural) == 1 and structural[0] == spans[-1]:
            a, b = structural[0]
            return " ".join(words[a:b + 1]).strip(" ,;:")
        return ""
    a, b = max(spans, key=lambda s: len(" ".join(words[s[0]:s[1] + 1])))
    return " ".join(words[a:b + 1]).strip(" ,;:")


def normalize_answer(task: str, question: str, answer: str) -> Dict[str, Any]:
    """``{"text", "rule", "changed", "raw"}``.  ``rule`` names the branch that fired."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; one of {TASKS}")
    raw = str(answer or "")
    text = _clean(raw)
    n_words = len(text.split())
    if not text:
        return {"text": raw, "rule": "empty", "changed": False, "raw": raw}
    if n_words <= (3 if task == "chart_qa" else 4):
        return {"text": text, "rule": "kept_short", "changed": text != raw.strip(), "raw": raw}
    if task == "document_qa" and _TITLE_QUESTION.search(str(question or "")):
        return {"text": text, "rule": "title_answer_preserved", "changed": text != raw.strip(), "raw": raw}
    if task == "chart_qa":
        qnums = {n.replace(",", "").lstrip("+").rstrip("%").lstrip("$") for n in _NUM.findall(str(question or ""))}
        novel = [n for n in _NUM.findall(text) if n.replace(",", "").lstrip("+").rstrip("%").lstrip("$") not in qnums]
        if novel:
            return {"text": novel[-1], "rule": "chart_new_number" if len(novel) == 1 else "chart_last_new_number", "changed": True, "raw": raw}
    span = _longest_new_span(question, text)
    if span:
        return {"text": span, "rule": "new_span", "changed": span != text, "raw": raw}
    return {"text": text, "rule": "no_new_span", "changed": text != raw.strip(), "raw": raw}
