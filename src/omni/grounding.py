"""The answer layer's deterministic grounding guard (M4.1): claim-to-evidence attribution and conservative handling of sentences the delivered evidence cannot back.

Why it exists.  M4's real-service smoke showed a reader answering a lecture-specific question with NO lecture evidence (the notes-only ablation C3, and C6 with the lecture not served): it wrote the lecture's fact
from its own knowledge, uncited, in an otherwise cited answer.  The prompt forbids outside knowledge, but a prompt is a request, not a guard.  Citation VALIDITY (the cited id was delivered) is also not support: this
module therefore never treats a valid citation as semantic verification (``semantic_verification: not_performed`` on every result).

What it does, per answer sentence (a trailing citation-only fragment belongs to the sentence before it):

    supported_by_group_citation  no citation of its own, but >= 60 % of its content words are in the text cited at the end of its passage     kept (lexical only)
    abstention          states that evidence is missing ("the evidence does not specify ...")                         kept
    supported_lexical   cites at least one DELIVERED evidence id, its figures occur in the cited delivered text        kept (attributed to those ids, channels and origins)
    temporal_binding_unproven  relates what is seen to what is said without a cited frame inside the seconds of the cited spoken line                    WITHHELD, with an explicit note
    weak_lexical_support cites delivered evidence but shares almost none of its words with it                                kept, flagged UNVERIFIED
    uncited             no citation and not an abstention                                                              WITHHELD
    modality_mismatch   a claim about what is SEEN citing only heard/text evidence (or about what is SAID citing only seen)   WITHHELD
    invalid_citation    cites only ids that were never delivered                                                       WITHHELD
    source_mismatch     names a source type ("the lecture clip", "the report") that none of its cited ids belongs to   WITHHELD
    figure_not_in_cited a figure that is in neither the cited delivered text nor the question                            WITHHELD

Withheld sentences are removed from the returned answer and listed, each with its reason; the reader's raw answer is returned unchanged beside them.  If nothing remains the answer is the fixed sentence
``UNAVAILABLE`` and the caller reports the outcome as unsupported.  Pure functions: no model, no service.  The word lists are deliberately small and conservative (a false withhold removes a sentence and
says so; a false keep is what the guard exists to reduce, never to eliminate).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.omni import citations as cit
from src.omni import derived as derived_mod
from src.omni.claims import OBSERVATION_LEVELS, SOURCE_METADATA, TEXT_LEVELS, evidence_level, find_conflicts
from src.omni.support import nums, words

UNAVAILABLE = "The requested information is not available in the retrieved evidence."
CITE = re.compile(r"\[([^\]\s]{3,})\]")
TIME_TAG = re.compile(r"\[t=[^\]]*\]")
LEADING_CITES = re.compile(r"^((?:\[[^\]\s]{3,}\]\s*)+)(.*)$", re.S)
GROUP_SHARE = 0.6                                           # an uncited sentence is attributed to the citation that ends its passage only if this share of its content words is in the cited text
ABSTAIN = re.compile(r"(does not|do not|doesn't|did not|is not|are not|not)\s+(explicitly\s+|clearly\s+|directly\s+)?(specif|state|provid|describ|say|address|contain|mention|demonstrat|support|cover|show|include|give)"
                     r"|not (provided|available|stated|given|mentioned|shown|included)|unavailable|no evidence|cannot be determined|no information|not supported by"
                     r"|\bno (single |one )?(observation|item|source|frame|evidence|recording|clip|excerpt|passage|text|transcript)s?\s+(\w+\s+)?(confirm|state|show|indicate|specify|mention|describe|establish|support|contain)"
                     r"|\b(cannot|can ?not|could not|unable to|does not|do not|did not) (be )?(confirm|verify|establish|determine|identify|tell|evaluat\w*|assess\w*|compar\w*|judg\w*|match|correspond\w*|agree)"
                     r"|\b(?:is|are) not (?:evidence|proof|a source)\b", re.I)
# M5-D: what a sentence may NOT assert about a recording's CONTENT from evidence that does not establish it.  Two small rules, applied to the sentence with its quoted spans removed (a title in quotes is a
# quotation, not a claim):  (a) a statement that the RECORDING lacks something ("the other recording ... does not contain bird sounds", "the clip is silent"): absence is never established by what a model did
# or did not report, nor by a title, nor by an unread file;  (b) a statement of what an UNREAD recording sounds like / shows / happens in it.  Statements about the EVIDENCE ("the evidence does not
# contain ...") are abstentions, not claims about the recording.
MEDIA_ABSENCE = re.compile(r"\b(?:the|this|that|other|first|second)\s+(?:\w+\s+){0,2}(?:recording|clip|video|audio|footage|track)\b[^.]{0,80}?\b(?:does not|doesn't|do not|did not|has no|have no|had no|contains? no|without|lacks?|never|is silent|silent)\b"
                           r"|\b(?:silence|no sound|no audio|nothing (?:was )?heard|nothing (?:can be )?heard)\b", re.I)
CONTENT_WORDS = re.compile(r"\b(?:hear|heard|hears|hearing|sound|sounds|audible|noise|beep|beeps|tone|hum|rumble|siren|voice|music|chirp\w*|see|seen|shows?|showing|shown|visible|appears?|appearing|happens?|occurs?|plays?|picture|frame|colou?r)\b", re.I)
ATTRIBUTION = re.compile(r"\b(?:titled|title|called|named|described|description|caption(?:ed)?|labell?ed|according to|states?|says?|reported)\b", re.I)
TIME_EXPR = re.compile(r"\b\d+(?:\.\d+)?\s*(?:s|sec|secs|seconds?|ms)\b|\b\d{1,2}:\d{2}\b|\b(?:at|between|from|until|by|after|before)\s+\d+(?:\.\d+)?\b", re.I)
VISUAL_TEMPORAL_MARK = " (visual-temporal reading: unverified)"
METADATA_MARK = " (source description only: not confirmed by listening or viewing)"
DERIVED_MARK = " (computed from figures in the cited text; the arithmetic was checked, the choice of figures was not)"
# M5-E: references are not content.  An identifier written in prose (an asset id, a segment id with its millisecond range, a frame id with its time, a hash) is a REFERENCE: its digits are not figures the answer
# asserts and its letters are not words.  Delivered ids are removed literally (longest first); any other identifier-shaped token is removed by shape.
ID_SHAPE = re.compile(r"@\d+-\d+(?::\d+)?|\b(?:[a-z][a-z_]*:)+[A-Za-z0-9_.\-]*[0-9a-f@][A-Za-z0-9_:.@\-]*|\b[0-9a-f]{10,}\b|@\d+(?:\.\d+)?s?\b|\b\d{6,}-\d{6,}\b", re.I)
# a sentence that ATTRIBUTES its content to the recording's metadata (title, description, keywords, uploader tags) must cite metadata; one that attributes it to a model's observation must cite an observation
META_ATTRIB = re.compile(r"\b(?:metadata|meta-data|uploader|keywords?|tags)\b|\b(?:title|description|caption)\s+(?:says|states|describes|lists|mentions|refers|notes|includes|calls|reads)\b|\b(?:the|its|their|source|asset|recording'?s?|clip'?s?|file'?s?)\s+(?:title|description)\b|\btitled\b", re.I)
OBS_ATTRIB = re.compile(r"\b(?:automatic model|the (?:audio |video )?observer|observed|(?:the |a )?model (?:reported|observed|heard|noted|saw|described|detected)|(?:was|were) (?:heard|observed|reported))\b", re.I)
# a title / description / keyword list "confirming" what is heard or seen, or a recording "containing" a sound because its description says so
PERCEPTION_FROM_METADATA = re.compile(r"\b(?:confirm\w*|verif\w*|prov(?:es?|ed|ing)|demonstrat\w*|establish\w*|can be heard|is audible|are audible|was heard|were heard|heard in|(?:recording|clip|audio|video|footage)\s+(?:contains?|features?|includes?|has|shows?|captures?|presents?))\b", re.I)
_NUMBER = re.compile(r"(\d+(?:\.\d+)?)")
TIME_VALUE = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d+(?:\.\d+)?\s*(?:ms|milliseconds?|seconds?|secs?|s)\b|\b(?:at|between|from|until|by|after|before)\s+\d+(?:\.\d+)?\b(?!:)", re.I)
_QUOTED = re.compile(r"\"[^\"]*\"|\u201c[^\u201d]*\u201d|\u2018[^\u2019]*\u2019")
DANGLING = re.compile(r"\[[^\]\s]*$")                       # a citation cut off by the reader's output limit: "[frame:av:...@00004" with no closing bracket
# source types a sentence can claim; each maps to the channels whose evidence may back it
LECTURE_WORDS = re.compile(r"\b(lectur\w*|speaker|narrat\w*|video|recording|footage|clip|audio|on[- ]screen|teacher|professor|instructor|presenter)\b", re.I)
# modality claims: a sentence about what is SEEN must rest on a seen observation, one about what is SAID/HEARD on a heard observation (or the lecture's own transcript).  ``description`` (M5-A): an av asset's own title or a
# curator's description is somebody's WORDS about what the recording shows or sounds like: a sentence that quotes it is attributed to it, whatever senses it mentions
VISUAL_WORDS = re.compile(r"\b(arrow|boxe?s?|colou?rs?|pictures?|on[- ]screen|screen|drawn|diagram|visible|pointing|points? at|appears? (as|to be)|labell?ed)\b", re.I)
AUDIO_WORDS = re.compile(r"\b(speaker|says|said|saying|spoken|heard|hears?|narrat\w*|voice|lecturer|mentions?d?)\b", re.I)
BINDING_WORDS = re.compile(r"\b(while|when|during|whilst|as the|at the same time|at that (moment|time)|as it is|as they)\b", re.I)
FRAME_SLACK_S = 0.75                                        # a frame belongs to a spoken line if its time lies within this many seconds of the caption cue that places the line
MEDIA_CHANNELS = frozenset({"lecture", "av", "query"})                # channels whose evidence is a recording: the same claim rules (what is seen / said / both at once) apply to a lecture moment and to an av segment
# M5-C (F6): a sentence whose SUBJECT is the user's own attached item.  What the item is, or shows, is established by the item itself; a retrieved source's title / description / transcript is somebody's
# words about THAT source and cannot establish the identity or the properties of the user's item.  Such a sentence must cite the item (a query id) or a picture comparison (frames), or it is withheld.
QUERY_SUBJECT = re.compile(r"\b(?:attached|uploaded|supplied|provided|submitted)\s+(?:image|picture|photo|photograph|audio|sound|recording|clip|video|file)\b|\b(?:your|the user'?s)\s+(?:own\s+)?(?:image|picture|photo|audio|sound|recording|clip|video)\b|\bquery\s+(?:image|picture|audio|video|clip)\b", re.I)
VISUAL_KINDS = frozenset({"seen", "frame", "description", "query_image", "query_video_frame", "page_image"})
DOCUMENT_WORDS = re.compile(r"\b(document\w*|report|runbook|manual|article|paper|handbook|page)\b", re.I)


def strip_identifiers(text: str, delivered_ids: Sequence[str] = ()) -> str:
    """The sentence with references removed: delivered ids literally (longest first), then identifier-shaped tokens by shape.  Used before figures and content words are extracted; the answer text itself is never rewritten."""
    out = text or ""
    for i in sorted((x for x in delivered_ids if len(x) >= 4), key=len, reverse=True):
        out = out.replace(i, " ")
    return re.sub(r"\s+", " ", ID_SHAPE.sub(" ", out)).strip()


def time_claims(text: str, ids: Sequence[str], delivered: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Each time expression of a sentence and where it comes from: ``application_time_of_cited_item`` if it equals the time the APPLICATION recorded for a cited item (a frame id's ``@12.5s``, a segment's start/end), else
    ``reader_estimate``.  Either way a time is not evidence that the event happened then; this only keeps the two sources apart."""
    app: List[float] = []
    for i in ids:
        m = re.search(r"@(\d+(?:\.\d+)?)s\b", i)
        if m:
            app.append(float(m.group(1)))
        d = delivered.get(i) or {}
        app += [float(d[k]) for k in ("t0", "t1") if d.get(k) is not None]
        if d.get("t0") is not None and d.get("t1") is not None:
            app.append((float(d["t0"]) + float(d["t1"])) / 2.0)
    out = []
    for m in TIME_VALUE.finditer(text or ""):
        raw = m.group(0)
        if re.search(r"\d{1,2}:\d{2}", raw):
            mm, ss = raw.split(":")[-2:]
            val = int(re.sub(r"\D", "", mm)[-2:] or 0) * 60 + int(ss)
        else:
            n = _NUMBER.search(raw)
            val = float(n.group(1)) / (1000.0 if re.search(r"\bms\b", raw) else 1.0) if n else None
        if val is None:
            continue
        out.append({"text": raw.strip(), "seconds": round(val, 3), "basis": "application_time_of_cited_item" if any(abs(val - a) <= 0.06 for a in app) else "reader_estimate"})
    return out


def _bound(delivered: Dict[str, Dict[str, Any]], frame_ids: List[str], heard_ids: List[str]) -> bool:
    """Is some cited frame within ``FRAME_SLACK_S`` of the caption-placed time of some cited spoken line?  The times are the application's (clip steps, captions), never a model's tags."""
    for h in heard_ids:
        d = delivered[h]
        if d.get("time_source") and "captions" in str(d["time_source"]) and d.get("t0") is not None:
            if any(delivered[f].get("t0") is not None and d["t0"] - FRAME_SLACK_S <= (delivered[f]["t0"] + delivered[f]["t1"]) / 2.0 <= d["t1"] + FRAME_SLACK_S for f in frame_ids):
                return True
    return False


def split_claims(answer: str) -> List[Dict[str, Any]]:
    """Sentences with their own citation ids.  A fragment made only of citation tags is attached to the sentence before it."""
    text = (answer or "").strip()
    parts: List[Tuple[str, str, int]] = []                   # (sentence text, separator that followed it, line number)
    for line_idx, line in enumerate(text.split("\n")):
        line = line.strip()
        if not line:
            continue
        pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[(\"'])", line)
        for k, piece in enumerate(pieces):
            parts.append((piece.strip(), " " if k < len(pieces) - 1 else "\n", line_idx))
    merged: List[List[Any]] = []
    for piece, sep, li in parts:
        lead = LEADING_CITES.match(piece)
        if lead and merged and not CITE.search(merged[-1][0]) and merged[-1][2] == li:     # "... sentence. [id] Next sentence": the tags belong to the sentence they follow
            merged[-1][0] += " " + lead.group(1).strip()
            piece = lead.group(2).strip()
            if not piece:
                merged[-1][1] = sep
                continue
        bare = CITE.sub("", TIME_TAG.sub("", piece)).strip(" .;,-")
        if merged and not bare:                              # a citation-only fragment cites the sentence before it
            merged[-1][0] += " " + piece
            merged[-1][1] = sep
        else:
            merged.append([piece, sep, li])
    return [{"text": t, "sep": s, "line": li, "cited_ids": [m for m in CITE.findall(TIME_TAG.sub("", t))]} for t, s, li in merged]


def _ids_in(text: str) -> List[str]:
    return CITE.findall(TIME_TAG.sub("", text))


def ground_answer(answer: Optional[str], question: str, delivered: Dict[str, Dict[str, Any]], derived: bool = False, typed_attribution: bool = False) -> Dict[str, Any]:
    """``delivered``: id -> {"text": what the final reader received for it, "channel": "document"|"lecture", "origin": "original"|"model_derived"}.  Returns the kept answer, the per-claim attribution and the
    withheld sentences."""
    base = {"semantic_verification": "not_performed", "raw_answer": answer, "guard": "src.omni.grounding (deterministic; valid citation is not semantic support)"}
    if not answer or not answer.strip():
        return {**base, "kept_answer": answer, "claims": [], "withheld": [], "n_kept": 0, "n_withheld": 0}
    answer, norm_log = cit.split_multi_citations(answer, delivered)         # M5-C (F1): "[id1, id2]" is two citations; the raw answer stays in ``raw_answer``
    base["citation_normalization"] = norm_log
    q_nums = set(nums(question))
    has_query = any(d.get("channel") == "query" for d in delivered.values())             # the rule below exists only for requests that carry an item of the requester's own
    claims: List[Dict[str, Any]] = []
    split = split_claims(answer)
    for pos, c in enumerate(split):
        sent = c["text"]
        bare0 = DANGLING.sub("", CITE.sub("", TIME_TAG.sub("", sent))).strip()        # a cut-off citation is not text of the sentence (its digits are not "figures")
        bare = strip_identifiers(bare0, list(delivered))                                # M5-E: nor is an identifier written in prose
        ids = c["cited_ids"]
        valid = [i for i in ids if i in delivered]
        channels = sorted({delivered[i]["channel"] for i in valid})
        origins = sorted({delivered[i]["origin"] for i in valid})
        frame_ids = [i for i in valid if delivered[i].get("kind") == "frame"]
        heard_ids = [i for i in valid if delivered[i].get("kind") == "heard"]
        levels = sorted({evidence_level(delivered[i]) for i in valid})
        kinds = sorted({delivered[i].get("kind") or ("transcript" if delivered[i]["channel"] in MEDIA_CHANNELS and delivered[i]["origin"] == "original" else None) for i in valid} - {None})
        row: Dict[str, Any] = {"sentence": sent, "text_without_citations": bare, "identifiers_in_prose": sorted(set(ID_SHAPE.findall(bare0)) | {i for i in delivered if len(i) >= 4 and i in bare0 and f"[{i}]" not in sent}), "cited_ids": ids, "valid_ids": valid, "channels": channels, "origins": origins, "kinds": kinds, "evidence_levels": levels, "figures": nums(bare), "visual": bool(VISUAL_WORDS.search(bare)) and bool({"seen", "frame", "query_image", "query_video_frame", "page_image"} & set(kinds))}
        if not valid and ids:
            row.update(status="invalid_citation", keep=False, reason=f"cites only ids that were never delivered: {ids}")
        elif ids and len(valid) != len(ids):
            unknown = [i for i in ids if i not in delivered]
            row.update(status="invalid_citation", keep=False, reason=f"includes citation ids that were not delivered: {unknown}")
        elif not valid:
            group = next((x for x in split[pos + 1:] if x["line"] == c["line"] and any(i in delivered for i in x["cited_ids"])), None)       # a citation at the end of the passage this sentence belongs to
            sw = words(bare)
            gtext = " ".join(delivered[i]["text"] for i in group["cited_ids"] if i in delivered) if group else ""
            gshare = round(sum(w in set(words(gtext)) for w in sw) / len(sw), 2) if (group and sw) else 0.0
            unq = _QUOTED.sub(" ", bare)
            if MEDIA_ABSENCE.search(unq):
                row.update(status="absence_not_established", keep=False, reason="asserts that a recording lacks something (or is silent) with no evidence: absence is not established by a model's report, a title or an unread file")
            elif ABSTAIN.search(bare):
                row.update(status="abstention", keep=True, reason="states that evidence is missing")
            elif group is not None and gshare >= GROUP_SHARE and not [n for n in nums(bare) if n not in set(nums(gtext)) and n not in q_nums]:
                ids_g = [i for i in group["cited_ids"] if i in delivered]
                row.update(status="supported_by_group_citation", keep=True, valid_ids=ids_g, channels=sorted({delivered[i]["channel"] for i in ids_g}), origins=sorted({delivered[i]["origin"] for i in ids_g}),
                           content_word_share=gshare, reason=f"no citation of its own; {int(gshare * 100)} % of its content words occur in the text cited by the later sentence of the same passage (lexical only)")
            else:
                dtext = set(words(" ".join(d["text"] for d in delivered.values() if d.get("kind") in ("heard", "seen", "transcript", "description") or d.get("origin") == "model_derived")))
                oshare = round(sum(w in dtext for w in sw) / len(sw), 2) if sw else 0.0
                if len(sw) >= 5 and oshare >= GROUP_SHARE and not [n for n in nums(bare) if n not in q_nums and n not in {x for d in delivered.values() for x in nums(d["text"])}]:
                    row.update(status="uncited_overlap", keep=True, content_word_share=oshare,
                               reason=f"no citation, but {int(oshare * 100)} % of its content words occur in the delivered readings of the recording (lexical only): kept, attributable to no particular item")
                else:
                    row.update(status="uncited", keep=False, reason="no citation; may come from the reader's own knowledge" + (f" (only {int(gshare * 100)} % of its words occur in the passage's cited text)" if group else ""))
        else:
            cited_text = " ".join(delivered[i]["text"] for i in valid)
            cited_nums = set(nums(cited_text))
            page_image = any(delivered[i].get("kind") == "page_image" for i in valid)          # M6: a value read off a page PICTURE cannot be found in any text; it is kept as an unverified visual reading, not withheld for being absent from a text that does not exist
            missing_fig = [] if page_image else [n for n in row["figures"] if n not in cited_nums and n not in q_nums]
            if derived and missing_fig:                                                  # M7 (opt-in): a figure the answer COMPUTED from operands it states and the cited text contains, verified deterministically (src.omni.derived)
                passage = " ".join(strip_identifiers(DANGLING.sub("", CITE.sub("", TIME_TAG.sub("", x["text"]))), list(delivered)) for x in split[max(0, pos - 2):pos + 1])
                found = derived_mod.verify_passage(missing_fig, bare, passage, cited_text, question)
                row["derived_figures"] = {k: v for k, v in found.items() if v}
                missing_fig = [k for k in missing_fig if not found.get(k)]
            media = bool(MEDIA_CHANNELS & set(channels))
            claims_lecture = bool(LECTURE_WORDS.search(bare))
            claims_doc = bool(DOCUMENT_WORDS.search(bare))
            unq = _QUOTED.sub(" ", bare)
            unread_ids = [i for i in valid if delivered[i].get("media_read") is False]
            only_unread = bool(valid) and len(unread_ids) == len(valid)
            # A page image is document evidence, even when the prose quotes a
            # chart title.  Metadata attribution rules are for audio/video
            # asset descriptions and uploader text; applying them to a
            # document page was the M8/M9 chart-title over-abstention defect.
            document_visual = "document" in channels or any(delivered[i].get("kind") == "page_image" for i in valid)
            if MEDIA_ABSENCE.search(unq) and "document" not in channels:
                row.update(status="absence_not_established", keep=False, reason="asserts that a recording lacks something (or is silent): absence is not established by a model's report (a reading that reports nothing is not silence), "
                                                                                 "by a title, or by a recording whose media was not read" + (f" (here unread: {unread_ids[:2]})" if unread_ids else ""))
            elif only_unread and CONTENT_WORDS.search(unq) and not ATTRIBUTION.search(unq) and not ABSTAIN.search(bare):
                row.update(status="unread_media_claim", keep=False, reason=f"states what an UNREAD recording contains ({unread_ids[:2]}); only its title/description/transcript was delivered, so nothing about its sounds or events is established")
            elif ABSTAIN.search(bare) and not row["figures"]:
                row.update(status="abstention", keep=True, reason="states that evidence is missing")
            elif META_ATTRIB.search(unq) and not ABSTAIN.search(bare) and set(levels) and set(levels) <= (OBSERVATION_LEVELS | {"source_frame", "query_asset"}) and (media or not typed_attribution) and not (typed_attribution and document_visual):
                row.update(status="attribution_mismatch", keep=False, reason=f"attributes the statement to the recording's metadata (title / description / keywords) but cites only {levels}: an observation is not the source's description, so the cited item cannot support this attribution")
            elif OBS_ATTRIB.search(unq) and not META_ATTRIB.search(unq) and set(levels) and set(levels) <= TEXT_LEVELS:
                row.update(status="attribution_mismatch", keep=False, reason=f"attributes the statement to a model's observation but cites only {levels}: somebody's words about the source are not an observation of its audio or video")
            elif has_query and QUERY_SUBJECT.search(bare) and "query" not in channels and not frame_ids:
                row.update(status="query_asset_unestablished", keep=False, reason=f"states what the user's attached item is or shows, but cites only retrieved-source evidence ({channels}, {kinds}): a source's title, description or "
                                                                                 "transcript does not establish the identity or properties of the user's own item")
            elif claims_lecture and not media:
                row.update(status="source_mismatch", keep=False, reason=f"names a lecture/recording source but cites only {channels} evidence")
            elif claims_doc and "document" not in channels:
                row.update(status="source_mismatch", keep=False, reason=f"names a document source but cites only {channels} evidence")
            elif VISUAL_WORDS.search(bare) and media and not claims_doc and kinds and not (VISUAL_KINDS & set(kinds)):
                row.update(status="modality_mismatch", keep=False, reason=f"makes a claim about what is seen but cites only {kinds or 'non-visual'} evidence")
            elif AUDIO_WORDS.search(bare) and media and not claims_doc and not ({"heard", "transcript", "description"} & set(kinds)) and kinds:
                row.update(status="modality_mismatch", keep=False, reason=f"makes a claim about what is said but cites only {kinds} evidence")
            elif (VISUAL_WORDS.search(bare) and AUDIO_WORDS.search(bare) and BINDING_WORDS.search(bare) and media and not claims_doc
                  and not _bound(delivered, frame_ids, heard_ids)):
                row.update(status="temporal_binding_unproven", keep=False, reason="relates what is seen to what is said, but no cited frame lies within the seconds in which the cited spoken line was said (or the "
                                                                                    "spoken line is not placed in time by the captions)")
            elif missing_fig:
                row.update(status="figure_not_in_cited", keep=False, reason=f"figure(s) {missing_fig} occur in neither the cited delivered text nor the question")
            else:
                share = None
                sw = words(bare)
                if sw:
                    cw = set(words(cited_text))
                    share = round(sum(w in cw for w in sw) / len(sw), 2)
                weak = share is not None and len(sw) >= 4 and share < 0.2 and not row["figures"]
                # Lexical consistency is not source verification, and a
                # model-derived observation must never acquire a truth-like
                # ``verified`` flag merely because its words overlap the
                # released claim.  Original source text retains the legacy
                # lexical marker; claims.assess still assigns model-derived
                # evidence ``model_observation`` with verification ``none``.
                lexical_verified = not weak and not any(origin != "original" for origin in origins)
                row.update(status="weak_lexical_support" if weak else "supported_lexical", keep=True, verified=lexical_verified, content_word_share=share,
                           reason=("cites delivered evidence but shares almost none of its words with it: UNVERIFIED (kept, flagged)" if weak else "cites delivered evidence; its figures occur in the cited text (lexical only)"))
        row["metadata_as_perception"] = bool(row.get("keep")) and row.get("status") in ("supported_lexical", "supported_by_group_citation", "weak_lexical_support") and bool(levels) and set(levels) == {SOURCE_METADATA} and bool(PERCEPTION_FROM_METADATA.search(_QUOTED.sub(" ", bare)))
        if row.get("keep") and row.get("status") in ("supported_lexical", "supported_by_group_citation", "weak_lexical_support"):
            clash = [(i, c) for i in row["valid_ids"] for d in [delivered[i]] if d.get("origin") == "original" and d.get("kind") != "frame" for c in find_conflicts(bare, d.get("text") or "")]
            if clash:                                        # the sentence disagrees with a source it CITES, in that source's own delivered words, on a figure / identifier / colour: withheld (not "false": the source is listed).  Uncited
                                                             # original text is never used: a sentence about 2022 is not contradicted by another page's 2021 figure
                row.update(status="contradicted_by_source", keep=False, conflicts=[{"against": i, **c} for i, c in clash],
                           reason="disagrees with delivered original text on " + "; ".join(f"{c['kind']} ({c['context']}): sentence {c['claim_values']} vs source {c['item_values']} in [{i}]" for i, c in clash[:2]))
        row["support_layers"] = {"identifier_valid": bool(valid) and len(valid) == len(ids), "quoted_text_support": row.get("content_word_share"), "semantic_support": "not_performed"}
        if row.get("derived_figures"):                                                  # M10: two different questions, kept apart - is the arithmetic consistent with the stated operands, and are those the right source quantities?
            row["support_layers"]["arithmetic_consistency"] = "verified"
            row["support_layers"]["operand_selection"] = "not_performed"
        if valid and row.get("keep") and not any(delivered[i].get("kind") in ("frame", "page_image", "query_image", "query_video_frame") for i in valid):          # a picture has no text to hold a name
            ctext = " ".join(delivered[i]["text"] for i in valid).lower()
            absent = sorted({w for w in re.findall(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{3,}|[A-Z]{3,})\b", bare) if w.lower() not in ctext and w.lower().rstrip("s") not in ctext})
            if absent:
                row["absent_names"] = absent
        row["visual_temporal"] = bool(row.get("keep")) and bool(TIME_EXPR.search(_QUOTED.sub(" ", bare))) and bool({"frame", "seen", "query_video_frame"} & set(kinds))
        row["time_claims"] = time_claims(_QUOTED.sub(" ", bare), valid, delivered) if row.get("keep") else []
        row["sep"] = c["sep"]
        claims.append(row)
    kept = "".join(r["sentence"] + (VISUAL_TEMPORAL_MARK if r.get("visual_temporal") else "") + (METADATA_MARK if r.get("metadata_as_perception") else "") + (DERIVED_MARK if r.get("derived_figures") else "") + r["sep"] for r in claims if r["keep"]).strip()       # a time-bearing visual reading is never left looking like an established fact
    kept = re.sub(r"[ ]+\n", "\n", kept)
    withheld = [{"sentence": r["sentence"], "status": r["status"], "reason": r["reason"]} for r in claims if not r["keep"]]
    unverified = [r["sentence"] for r in claims if r["keep"] and r["status"] == "weak_lexical_support"]
    visual_unverified = [r["sentence"] for r in claims if r["keep"] and r.get("visual")]       # a visual assertion resting on a delivered picture or a model's description: never "verified" (pixels are not checked)
    visual_withheld = [w for w in withheld if w["status"] in ("temporal_binding_unproven", "modality_mismatch") and VISUAL_WORDS.search(w["sentence"])]
    unread_w = [w for w in withheld if w["status"] in ("unread_media_claim", "absence_not_established")]
    note2 = (f"Not established: {len(unread_w)} statement(s) about what a recording contains or lacks were withheld (its media was not read, or a model reporting nothing does not show that nothing is there)." if unread_w else None)
    note = (f"Not established from the evidence: {len(visual_withheld)} statement(s) about what is seen (or what is seen while something is said) were withheld because the delivered evidence does not support them."
            if visual_withheld else None)
    if note2 and kept and kept != UNAVAILABLE:
        kept = kept + "\n" + note2
    if note and kept and kept != UNAVAILABLE:
        kept = kept + "\n" + note
    for r in claims:
        r.pop("sep", None)
    substantive = [r for r in claims if r["keep"] and r["status"] == "supported_lexical"]
    return {**base, "kept_answer": kept if kept else (UNAVAILABLE + ("\n" + note if note else "")), "claims": claims, "withheld": withheld, "n_kept": sum(r["keep"] for r in claims), "n_withheld": len(withheld),
            "n_supported": len(substantive), "unverified": unverified, "visual_claims_unverified": visual_unverified, "uncertainty_note": note, "unread_media_note": note2, "all_withheld": bool(claims) and not any(r["keep"] for r in claims)}
