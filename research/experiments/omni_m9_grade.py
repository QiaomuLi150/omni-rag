"""M9 V2a: DETERMINISTIC grading against the benchmark's own gold labels.  No model grades anything (in particular Qwen3.5 does not grade its own answers).  The rules below are fixed BEFORE any V2a output exists;
the plan hash covers this file, so they cannot change between the plan and the run.

Verdict vocabulary (never merged into one score):
  correct            the benchmark label is matched by the stated rule
  incorrect          an explicit answer of the right kind that does not match (counts: a different integer)
  abstained          the response says it cannot determine / the evidence does not contain it
  unparseable        a response that gives no explicit answer of the asked kind (count: no usable numeral)
  ungraded           the rule cannot decide (an ambiguous numeral, a negated label, a near-synonym that is NOT an accepted alias, several different numerals)
  not_matched        (non-count audio QA) a content answer that contains neither an accepted alias nor a listed near-synonym: reported as 'not matched', NOT as 'wrong', because a lexical rule does not credit synonyms

Accepted aliases are morphological variants only (written below, once).  A near-synonym table exists only to route a response to ``ungraded`` instead of ``not_matched``; it never credits an answer.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

GRADER_VERSION = "m9-v2a-grader-3"
NUMBER_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
ABSTAIN = re.compile(r"does\s+not\s+support|do\s+not\s+support|cannot\s+(?:be\s+)?determine|can(?:no|')t\s+(?:be\s+)?(?:determine|tell|count)|does\s+not\s+(?:contain|provide|state|specify|mention)|do\s+not\s+(?:contain|provide)|not\s+(?:enough|sufficient)\s+(?:information|evidence)|"
                     r"unable\s+to|no\s+(?:information|evidence)|not\s+(?:audible|clear|possible|established)|insufficient|unclear|cannot\s+say|(?:is|are)\s+not\s+(?:stated|provided|available)", re.I)
NEGATION = re.compile(r"\b(?:not|no|never|neither|nor|without|isn't|aren't|doesn't|don't|didn't)\b", re.I)

# accepted aliases: the gold label and its inflections, fixed before the run (morphology only)
ALIASES: Dict[str, Set[str]] = {
    "stops": {"stop", "stops", "stopped", "stopping"}, "driving": {"drive", "drives", "driving", "drove", "driven"}, "walking": {"walk", "walks", "walking", "walked"},
    "talking": {"talk", "talks", "talking", "talked"}, "chirping": {"chirp", "chirps", "chirping", "chirped"}, "seagulls": {"seagull", "seagulls"}, "metal": {"metal", "metals"},
    "birds": {"bird", "birds"}, "flying": {"fly", "flies", "flying", "flew", "flown"}, "pullover": {"pullover", "pull over", "pulls over", "pulled over", "pulling over"}}
# near-synonyms: route to 'ungraded' (NOT credited, NOT counted wrong)
NEAR: Dict[str, Set[str]] = {
    "stops": {"halts", "halt", "brakes", "braking", "slows", "slowing", "parks", "parked", "arrives"}, "driving": {"moving", "moves", "traveling", "travelling", "passing", "passes", "goes", "going", "rides", "riding", "running", "approaching", "accelerating"},
    "walking": {"footsteps", "strolling", "stepping", "marching", "running"}, "talking": {"speaking", "speaks", "speak", "conversing", "conversation", "chatting", "chat", "voices", "discussing", "shouting"},
    "chirping": {"singing", "sing", "sings", "tweeting", "calling", "twittering", "cheeping"}, "seagulls": {"gulls", "gull", "birds", "seabirds"}, "metal": {"metallic", "steel", "iron", "aluminum", "aluminium", "tin"},
    "birds": {"seagulls", "gulls", "sparrows", "crows", "pigeons", "ducks", "chickens", "roosters", "geese", "owls"}, "flying": {"flight", "flap", "flapping", "soaring", "gliding", "wings"},
    "pullover": {"stop", "move aside", "yield", "pull aside", "move over", "slow down"}}


def norm(s: Any) -> str:
    return re.sub(r"[\s,$]+", " ", str(s or "").lower().replace("%", " %")).strip()


def words(s: str) -> List[str]:
    return re.findall(r"[a-z]+", s.lower())


def is_abstention(text: str) -> bool:
    return bool(ABSTAIN.search(text or ""))


# ---- counts ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def ref_int(label: Any) -> Optional[int]:
    t = str(label).strip().lower()
    return int(t) if t.isdigit() else NUMBER_WORDS.get(t)


_NUM = re.compile(r"(?<![\w.])(\d{1,3})(?![\w.]*\d)|\b(" + "|".join(w for w in NUMBER_WORDS if w != "one") + r")\b", re.I)
_ONE_EXPLICIT = re.compile(r"\b(?:only|exactly|just|a\s+single|single|precisely)\s+one\b|\bone\s+(?!of\b|can\b|could\b|is\b|may\b|might\b)(?:time|vehicle|person|people|engine|specie|species|animal|dog|bird|car|train|voice|speaker|sound|instance|occurrence|source|type|kind)\w*", re.I)
_ONE_ANY = re.compile(r"\bone\b", re.I)


_ONE_NOT_QTY = r"(?:of|observations?|items?|evidence|sources?|lines?|statements?|reports?|recordings?|clips?|can|could|may|might|would|must|should|moment|point|time\\s+(?:the|it))"
_ONE_STARTS = re.compile(r"(?:^|[.!?]\s+)\W*(?:there\s+(?:is|are|was|were)\s+|it\s+(?:is|was)\s+)?(?:(?:only|just|exactly)\s+)?one\b(?!\s+" + _ONE_NOT_QTY + r"\b)", re.I)
_ONE_THERE = re.compile(r"\bthere\s+(?:is|are|was|were)\s+(?:(?:only|just|exactly)\s+)?one\b(?!\s+" + _ONE_NOT_QTY + r"\b)", re.I)
_ONE_NEGATED = re.compile(r"\b(?:no|any|every|each|the|this|that|which|some)\s+one\b|\bone\s+(?:another|by\s+one)\b|\bone\s+or\s+(?:two|more)\b", re.I)


def one_answers_the_quantity(text: str, question: str) -> bool:
    """Grader 3: a bare 'one' is a count only where it clearly answers the requested quantity: the question asks 'how many ...' AND the response states it as a sentence-initial 'One ...' / 'There is one ...' / 'only one'
    that is not 'one of', 'one observation', 'no one', 'one or two', 'one by one'.  Anything else stays ambiguous (ungraded)."""
    if not re.search(r"\bhow\s+(?:many|often)\b", question or "", re.I):
        return False
    t = _NEG_STRIP(text)
    return bool(_ONE_STARTS.search(t) or _ONE_THERE.search(t))


def _NEG_STRIP(text: str) -> str:
    return _ONE_NEGATED.sub(" ", strip_identifiers(text))


_IDS = re.compile(r"\[[^\]]*\]|\b(?:obs|av|kf|fr):[\w:@.\-]+|\b[0-9a-f]{8,}\b|@\d+-\d+", re.I)


def strip_identifiers(text: str) -> str:
    """Citation brackets, observation/asset ids and long hex strings are identifiers, not observations.  (Added in grader 2: grader 1 read the ':1' / ':2' of '[obs:av:...:1]' as counts - disclosed in M9_V2A_REPORT.)"""
    return _IDS.sub(" ", text or "")


def count_candidates(text: str, exclude_text: str = "", question: str = "") -> Dict[str, Any]:
    """The explicit counts in ``text``: digits and number words, EXCLUDING numerals that occur in ``exclude_text`` (the question and the recording's metadata/title: those are given, not observed).  'one' is a count only
    in an explicit form ('only one', 'one vehicle', ...); a bare 'one' makes the response ambiguous."""
    banned: Set[int] = set()
    text = strip_identifiers(text)
    for m in _NUM.finditer(exclude_text or ""):
        banned.add(int(m.group(1)) if m.group(1) else NUMBER_WORDS[m.group(2).lower()])
    for m in re.finditer(r"\bone\b", exclude_text or "", re.I):
        banned.add(1)
    found: List[int] = []
    for m in _NUM.finditer(text or ""):
        v = int(m.group(1)) if m.group(1) else NUMBER_WORDS[m.group(2).lower()]
        if v not in banned and v <= 100:
            found.append(v)
    ambiguous_one = False
    if 1 not in banned:
        if _ONE_EXPLICIT.search(text or "") or re.search(r"(?<![\w.])1(?![\w.])", text or "") or one_answers_the_quantity(text or "", question):
            found.append(1)
        elif _ONE_ANY.search(text or ""):
            ambiguous_one = True
    if re.search(r"\bhow\s+(?:many\s+times|often)\b", question or "", re.I):                  # grader 3: 'once' / 'twice' / 'thrice' answer a how-many-times question
        for w, v in (("twice", 2), ("thrice", 3)):
            if re.search(r"\b" + w + r"\b", text or "", re.I) and v not in banned:
                found.append(v)
        if re.search(r"\bonce\b", text or "", re.I) and 1 not in banned and not re.search(r"\bonce\s+(?:the|a|an|it|they|he|she)\b", text or "", re.I):
            found.append(1)
    return {"values": sorted(set(found)), "ambiguous_one": ambiguous_one, "banned_numerals": sorted(banned)}


def grade_count(text: str, reference: Any, exclude_text: str = "", question: str = "") -> Dict[str, Any]:
    ref = ref_int(reference)
    if ref is None:
        return {"verdict": "ungraded", "why": f"reference {reference!r} is not an integer"}
    c = count_candidates(text, exclude_text, question)
    ab = is_abstention(text)
    if re.search(r"\bone\s+or\s+(?:two|more|three)\b|\b(?:two|three|four)\s+(?:or|to)\s+(?:three|four|five|more)\b", strip_identifiers(text), re.I):
        return {"verdict": "ungraded", "why": "a range, not a count", "values": c["values"], "reference": ref}
    if len(c["values"]) == 1:
        v = c["values"][0]
        # 'cannot determine' next to a numeral that is only a hedge: if the response abstains AND names a numeral, it is ungraded
        if ab:
            return {"verdict": "ungraded", "why": "the response both abstains and names a numeral", "values": c["values"], "reference": ref}
        return {"verdict": "correct" if v == ref else "incorrect", "reported": v, "reference": ref}
    if len(c["values"]) > 1:
        return {"verdict": "ungraded", "why": "several different numerals", "values": c["values"], "reference": ref}
    if c["ambiguous_one"] and ab:
        return {"verdict": "abstained", "why": "the response abstains; its bare 'one' is not a count (grader 3)", "reference": ref}
    if c["ambiguous_one"]:
        return {"verdict": "ungraded", "why": "a bare 'one' that is not an explicit count", "reference": ref}
    if ab:
        return {"verdict": "abstained", "reference": ref}
    return {"verdict": "unparseable", "reference": ref}


# ---- action / content labels -----------------------------------------------------------------------------------------------------------------------------------------------------
def grade_label(text: str, label: str, question: str = "") -> Dict[str, Any]:
    low = (text or "").lower()
    qwords = set(words(question))
    al = ALIASES.get(label.lower(), {label.lower()})
    # a hit counts only outside the words the question itself contains
    hits = [a for a in al if re.search(r"\b" + re.escape(a) + r"\b", low) and a not in qwords]
    if hits:
        window = [s for s in re.split(r"(?<=[.!?])\s+", text) if any(re.search(r"\b" + re.escape(a) + r"\b", s.lower()) for a in hits)]
        if any(NEGATION.search(s) for s in window):
            return {"verdict": "ungraded", "why": "the matching sentence contains a negation", "alias_hit": hits}
        return {"verdict": "correct", "alias_hit": hits}
    if is_abstention(text):
        return {"verdict": "abstained"}
    near = [n for n in NEAR.get(label.lower(), set()) if re.search(r"\b" + re.escape(n) + r"\b", low) and n not in qwords]
    if near:
        return {"verdict": "ungraded", "why": "a listed near-synonym, not an accepted alias", "near": near}
    return {"verdict": "not_matched"} if (text or "").strip() else {"verdict": "unparseable"}


# ---- documents -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
_FLOAT = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> List[float]:
    out = []
    for m in _FLOAT.finditer(text or ""):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            pass
    return out


def grade_number(text: str, gold: str, tol: float = 0.051) -> Dict[str, Any]:
    """A numeric gold with an optional unit (%, $).  The value must occur in the answer (absolute value, tolerance = half a unit of the gold's last printed digit plus 0.001) and, for a percent gold, the answer must say percent."""
    g = gold.strip()
    pct = g.endswith("%")
    gv = float(g.replace("%", "").replace(",", "").replace("$", ""))
    decimals = len(g.replace("%", "").split(".")[1]) if "." in g else 0
    t = 0.5 * 10 ** (-decimals) + 0.001
    vals = numbers_in(text)
    hit = [v for v in vals if abs(abs(v) - abs(gv)) <= t]
    if not (text or "").strip():
        return {"verdict": "unparseable"}
    if hit and (not pct or re.search(r"%|percent", text or "", re.I)):
        return {"verdict": "correct", "matched": hit[0], "gold": gv, "unit_ok": True}
    if hit:
        return {"verdict": "ungraded", "why": "value matches but the unit (percent) is absent", "gold": gv}
    if is_abstention(text) and not vals:
        return {"verdict": "abstained"}
    return {"verdict": "incorrect" if vals else "unparseable", "values_seen": vals[:6], "gold": gv}


def grade_spans(text: str, golds: Sequence[str]) -> Dict[str, Any]:
    n = norm(text)
    got = [g for g in golds if norm(g) in n]
    if not (text or "").strip():
        return {"verdict": "unparseable", "matched": 0, "of": len(golds)}
    v = "correct" if len(got) == len(golds) else "abstained" if (not got and is_abstention(text)) else "incorrect" if not got else "ungraded"
    return {"verdict": v, "matched": len(got), "of": len(golds), "why": "partial coverage" if v == "ungraded" else None}


def digits(s: str) -> str:
    return re.sub(r"\D", "", s or "")


def grade_string(text: str, gold: str) -> Dict[str, Any]:
    if not (text or "").strip():
        return {"verdict": "unparseable"}
    if norm(gold) in norm(text) or (digits(gold) and len(digits(gold)) >= 6 and digits(gold) in digits(text)):
        return {"verdict": "correct"}
    return {"verdict": "abstained"} if is_abstention(text) else {"verdict": "incorrect"}


def program_operands(program: str) -> List[float]:
    """The literal operands of a FinQA program ('subtract(2547, 2061), divide(#0, 2061)' -> 2547, 2061)."""
    return sorted({float(x.replace(",", "")) for x in re.findall(r"(?<![#\w.])-?\d[\d,]*(?:\.\d+)?", program or "")})


def operand_selection(answer: str, program: str) -> Dict[str, Any]:
    """Were the gold program's source operands stated in the answer?  (Selection, separate from arithmetic.)"""
    ops = program_operands(program)
    vals = set(numbers_in(answer))
    present = [o for o in ops if any(abs(abs(v) - abs(o)) < 1e-6 for v in vals)]
    return {"gold_operands": ops, "stated": present, "all_stated": bool(ops) and len(present) == len(ops)}


_STOP = set("a an the of and or in on at to is are was were be been being it its this that these those with without from by for as there their his her they them some any no not more most very can could may might number times time present heard sound sounds noise audible determined cannot".split())


def event_not_in_unconditioned_lines(raw_text: str) -> Optional[bool]:
    """A PROXY for question-induced content (added after the first V2a run, applied to the saved records): in a question-aware observation the first line describes the sound WITHOUT the question.  True when the asked-event
    line ('X is present but ...' / 'X is not audible') names content words that occur in none of the other 'Heard:' lines - i.e. the event is asserted only because the question named it.  None when the reply has no such line.
    It is lexical and can be wrong in both directions; it is a flag for a reviewer, not a verdict."""
    lines = [ln.split(":", 1)[1].strip() for ln in (raw_text or "").splitlines() if re.search(r"heard:", ln, re.I)]
    ev = next((ln for ln in lines if re.search(r"\bis\s+present\b|\bare\s+present\b|\boccurs?\b", ln, re.I)), None)
    if ev is None:
        return None
    subj = re.split(r"\bis\s+present\b|\bare\s+present\b|\boccurs?\b", ev, flags=re.I)[0]
    cw = {w for w in words(subj) if w not in _STOP and len(w) > 2}
    if not cw:
        return None
    others = " ".join(ln for ln in lines if ln is not ev).lower()
    stems = lambda w: w[:5]
    other_stems = {stems(w) for w in words(others)}
    return not any(stems(w) in other_stems for w in cw)
