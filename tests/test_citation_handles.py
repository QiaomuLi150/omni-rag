"""Short citation labels in reader prompts, and the canonical IDs behind them.

No service or model is used.  The controller cases run real requests with
stand-in readers, and assert on the prompt each reader receives and on what the
caller gets back.
"""

from __future__ import annotations

import re

import pytest

from src.gateway import answer_prompts
from src.gateway.citation_handles import CitationHandles, labels_in_use
from src.gateway.citations import parse_citations, strip_citations
from src.omni import recorder
from tests.av_offline_world import VOICE, Recogniser, World, cue, write_wav
from tests.test_reader_handoff import VISION, _controller as _wired_controller
from tests.test_release_evidence_boundary import TEXT_HINT, _Store, _page, _png, env  # noqa: F401

# Made-up IDs of the three shapes a reader has to copy.
SPEECH_A = "av:0f1e2d3c4b5a6978#speech00033520-00040336"
SPEECH_B = "av:0f1e2d3c4b5a6978#speech00040944-00051136"
TABLE = "table:0123456789abcdef0123456789abcdef"
IMAGE = "image:fedcba9876543210fedcba9876543210"
IDS = [SPEECH_A, SPEECH_B, TABLE]
QUESTION = "What is the berth number for Project Tern?"
IMAGE_HINT = {"p30c_task": "visual_document_qa"}


def _labels(ids=IDS, shown=()) -> CitationHandles:
    handles = CitationHandles.for_evidence(ids, shown)
    assert handles is not None
    return handles


def _verdict(reply: str, ids=IDS):
    """What the citation check makes of a reply, as the controller runs it."""
    parsed = parse_citations(reply, ids)
    if not parsed.attempted:
        return "NO_CITATIONS", parsed
    if not parsed.valid_ids or parsed.invalid_tokens:
        return "INVALID_CITATIONS", parsed
    return "VERIFIED", parsed


# -- the mapping ----------------------------------------------------------------------------------

def test_labels_follow_the_order_of_delivery_one_to_one():
    handles = _labels([SPEECH_B, SPEECH_A, SPEECH_B, TABLE])

    assert handles.labels == ["E1", "E2", "E3"]
    assert [handles.token(i) for i in (SPEECH_B, SPEECH_A, TABLE)] == ["[E1]", "[E2]", "[E3]"]
    assert handles.label("not_delivered") == "not_delivered"


@pytest.mark.parametrize("written, canonical", [
    ("Stated [E2].", [SPEECH_B]),
    ("Stated [E1] [E3].", [SPEECH_A, TABLE]),
    ("Stated [E3, E1].", [TABLE, SPEECH_A]),
    ("Stated [E1 and E2].", [SPEECH_A, SPEECH_B]),
    ("Stated 【E2】.", [SPEECH_B]),
    ("Stated [e3].", [TABLE]),
    ("Stated [Table E3].", [TABLE]),
    (f"Stated [E1] [{TABLE}].", [SPEECH_A, TABLE]),
    (f"Stated [{SPEECH_B}].", [SPEECH_B]),  # a canonical ID written out is still a citation
])
def test_an_offered_label_is_read_as_its_id(written, canonical):
    status, parsed = _verdict(_labels().restore(written))

    assert status == "VERIFIED"
    assert parsed.valid_ids == canonical
    assert not re.search(r"\[E\d+\]", parsed.cleaned_answer, re.IGNORECASE)


@pytest.mark.parametrize("written, status", [
    ("Stated [E4].", "INVALID_CITATIONS"),                  # a label that was not offered
    ("Stated [E0].", "INVALID_CITATIONS"),
    ("Stated [E1] [E9].", "INVALID_CITATIONS"),             # one good, one not
    ("Stated [E1, E9].", "INVALID_CITATIONS"),
    ("Stated [E1-E3].", "INVALID_CITATIONS"),               # no ranges
    (f"Stated [E1, {TABLE[:-1]}].", "INVALID_CITATIONS"),
    (f"Stated [{TABLE[:-1]}].", "INVALID_CITATIONS"),       # a mistyped ID is not repaired
    ("Stated E1.", "NO_CITATIONS"),                         # a label outside brackets is not a citation
    ("Stated [the first source].", "NO_CITATIONS"),
    ("Stated without a label.", "NO_CITATIONS"),
])
def test_nothing_else_is_accepted(written, status):
    assert _verdict(_labels().restore(written))[0] == status


@pytest.mark.parametrize("reply", [
    "See [the table above] and [2019 figures].",
    f"Stated [{SPEECH_A}].",
    "Stated [E7].",
    "Cell E1 holds the total.",
    "",
])
def test_a_reply_that_names_no_offered_label_is_left_as_written(reply):
    assert _labels().restore(reply) == reply


def test_the_tenth_label_is_not_the_first():
    ids = [f"text:{n:032x}" for n in range(1, 13)]

    assert _labels(ids).restore("A [E1] B [E10] C [E12].") == f"A [{ids[0]}] B [{ids[9]}] C [{ids[11]}]."


@pytest.mark.parametrize("ids, shown, first", [
    (IDS, ["The reagent is listed under [E1] in the appendix."], "EV1"),
    (IDS, ["What does footnote [e12] say?"], "EV1"),
    (IDS, ["Sources [1, E2] agree.", "See [EV3]."], "REF1"),
    (["E2", TABLE], [], "EV1"),
    (IDS, ["Grade E1 steel costs more.", "[see E section]"], "E1"),
])
def test_a_label_form_the_sources_already_use_is_not_taken(ids, shown, first):
    assert _labels(ids, shown).labels[0] == first


def test_without_a_free_label_form_the_canonical_ids_are_kept():
    assert CitationHandles.for_evidence(IDS, ["[E1] [EV1] [REF1]"]) is None


# -- what the readers are given, and what the caller gets back ------------------------------------

@pytest.fixture
def briefing(tmp_path, monkeypatch):
    """An audio corpus with two spoken passages, asked about with the audio reader."""
    world = World(tmp_path)
    source = tmp_path / "recordings"
    source.mkdir()
    write_wav(source / "briefing.wav", 12.0, VOICE)
    said = [cue(1.0, 4.0, "The loading dock closes at six in the evening"),
            cue(8.5, 11.0, "Visitors must sign in at the north desk")]
    world.build("proto_audio_site", "audio", source, Recogniser({"briefing.wav": said}))
    controller = world.controller(monkeypatch)

    def ask(reply=None):
        if reply is not None:
            monkeypatch.setattr(world.reader, "generate_audio",
                                lambda prompt, audio_path=None, **_: (world.reader.calls.append(
                                    {"prompt": prompt}) or {"text": reply}))
        return controller.execute(query="when does the loading dock close", corpus_scope="proto_audio_site")

    yield world, ask
    world.client.close()


def _offered(prompt: str) -> list[str]:
    listed = prompt.split("Allowed citation tokens: ")[1].split(". ")[0]
    return re.findall(r"\[([^\[\]\s]+)\]", listed)


def _blocks(prompt: str) -> list[dict]:
    return [dict(re.findall(r"^(citation_id|candidate_id|document|modality): (.*)$", block, flags=re.M))
            for block in re.findall(r"<EVIDENCE>.*?</EVIDENCE>", prompt, flags=re.S)]


def test_the_audio_reader_sees_labels_and_the_caller_sees_canonical_ids(briefing):
    world, ask = briefing

    response = ask()

    prompt = world.reader.calls[0]["prompt"]
    offered = _offered(prompt)
    assert offered == [f"E{n}" for n in range(1, len(offered) + 1)] and len(offered) >= 2
    assert not re.search(r"av:[0-9a-f]{16}[@#]", prompt)  # no ID left to mistype
    cited_as = re.search(r"cited as (\[[^\]]+\]):", prompt).group(1)
    assert cited_as.strip("[]") in offered
    # The stand-in cites the first label it is offered.
    (citation,) = response.citations
    assert citation.candidate_id.startswith("av:") and citation.citation_valid
    assert response.answer == f"A supported answer [{citation.candidate_id}]"


def test_each_label_stands_for_the_block_that_carries_it(briefing):
    world, ask = briefing
    first = ask()
    prompt = world.reader.calls[0]["prompt"]
    blocks = _blocks(prompt)
    assert [b["candidate_id"] for b in blocks] == _offered(prompt)
    assert all(b["citation_id"] == f"[{b['candidate_id']}]" for b in blocks)

    by_label = {}
    for label in _offered(prompt):
        (citation,) = ask(f"At six [{label}].").citations
        by_label[label] = citation.candidate_id

    assert len(set(by_label.values())) == len(by_label)
    assert first.citations[0].candidate_id == by_label["E1"]


@pytest.mark.parametrize("reply", [
    "The dock closes at six.",
    "The dock closes at six [E9].",
    "The dock closes at six [E1] [E9].",
    "The dock closes at six [av:0f1e2d3c4b5a6987#speech00001000-00004000].",  # a mistyped ID
])
def test_the_audio_answer_is_still_withheld_without_a_good_citation(briefing, reply):
    _, ask = briefing

    response = ask(reply)

    assert response.citations == [] and "six" not in response.answer


def _table_and_pages(env):
    pages = [_page(n, _png(env.approved / f"p{n}.png", colour), text="", item_id=item)
             for n, colour, item in ((2, "red", IMAGE), (3, "green", "image:" + "a" * 32))]
    rows = "Title | Year\nLast Stand 3 | 2011\nLast Stand 2 | 2008"
    return _Store([_page(1, None, text=rows, item_id=TABLE, modality="TABLE"), *pages])


def _ask_about_pages(env, reply=None, hint=IMAGE_HINT, store=None):
    controller, models = _wired_controller(env, store or _table_and_pages(env))
    if reply is not None:
        models.answer = lambda chat: reply
    response = controller.execute(query=QUESTION, filters=dict(hint), retrieval_k=5)
    return response, models


def test_the_vision_reader_is_offered_labels_and_reminded_to_use_one(env):
    response, models = _ask_about_pages(env)

    (chat,) = models.chats
    assert chat["url"] == VISION and chat["images"]
    offered = _offered(chat["prompt"])
    assert offered == [f"E{n}" for n in range(1, len(offered) + 1)] and len(offered) >= 2
    assert [block["candidate_id"] for block in _blocks(chat["prompt"])] == offered
    assert chat["prompt"].endswith(answer_prompts.IMAGE_LABEL_REMINDER)
    assert TABLE not in chat["prompt"] and IMAGE not in chat["prompt"]
    # The stand-in cites the first label; the caller gets the first item's ID.
    (citation,) = response.citations
    assert citation.candidate_id == response.evidence[0].candidate_id
    assert response.answer == f"Stated in the evidence [{citation.candidate_id}]."


def test_the_table_is_cited_by_the_label_of_its_block(env):
    _, first = _ask_about_pages(env)
    labels = _offered(first.chats[0]["prompt"])

    cited = {}
    for label in labels:
        response, _ = _ask_about_pages(env, reply=f"It came out in 2011 [{label}].")
        cited.update({citation.candidate_id: label for citation in response.citations})

    assert TABLE in cited and len(cited) == len(labels)


@pytest.mark.parametrize("reply", [
    "The latest title came out in 2011.",                                   # the label left off
    f"The latest title came out in 2011 [{TABLE[:-2]}].",                   # or the ID mistyped
    "The latest title came out in 2011 [table].",
])
def test_the_vision_answer_is_still_withheld_without_a_good_citation(env, reply):
    response, _ = _ask_about_pages(env, reply=reply)

    assert response.citations == [] and "2011" not in response.answer


def test_a_request_without_images_gets_labels_and_no_reminder(env):
    store = _Store([_page(1, None, text="The berth for Project Tern is 17.")])

    response, models = _ask_about_pages(env, hint=TEXT_HINT, store=store)

    (chat,) = models.chats
    assert not chat["images"] and _offered(chat["prompt"]) == ["E1"]
    assert answer_prompts.IMAGE_LABEL_REMINDER not in chat["prompt"]
    assert [citation.candidate_id for citation in response.citations] == ["doc_p1"]
    assert "[E1]" not in response.answer


def test_a_source_that_uses_the_labels_itself_is_not_read_as_cited(env):
    store = _Store([_page(1, None, text="Berth 17 is defined in clause [E1].")])

    response, models = _ask_about_pages(env, hint=TEXT_HINT, store=store,
                                        reply="Berth 17 follows clause [E1] [EV1].")

    assert _offered(models.chats[0]["prompt"]) == ["EV1"]
    assert response.citations == []  # [E1] is the source's own label, which is not evidence


@pytest.mark.parametrize("hint", [IMAGE_HINT, TEXT_HINT])
def test_labels_change_the_names_in_the_prompt_and_nothing_else(env, monkeypatch, hint):
    _, labelled = _ask_about_pages(env, hint=hint)
    monkeypatch.setattr(CitationHandles, "for_evidence", classmethod(lambda cls, *_: None))
    _, canonical = _ask_about_pages(env, hint=hint)

    (short,), (long,) = labelled.chats, canonical.chats
    assert (short["url"], short["images"], short["max_tokens"]) == (long["url"], long["images"], long["max_tokens"])
    renamed = short["prompt"].removesuffix("\n\n" + answer_prompts.IMAGE_LABEL_REMINDER)
    for label, block in zip(_offered(short["prompt"]), _blocks(long["prompt"])):
        renamed = renamed.replace(f"[{label}]", block["citation_id"])
        renamed = renamed.replace(f"candidate_id: {label}\n", f"candidate_id: {block['candidate_id']}\n")
    assert renamed == long["prompt"]


def test_an_item_with_no_document_of_its_own_does_not_show_its_id(env):
    store = _Store([_page(1, None, text="The berth for Project Tern is 17.", item_id=TABLE, source_id="")])

    response, models = _ask_about_pages(env, hint=TEXT_HINT, store=store)

    assert TABLE not in models.chats[0]["prompt"]
    assert [citation.candidate_id for citation in response.citations] == [response.evidence[0].candidate_id]


def test_labels_are_stripped_from_an_answer_that_declines():
    restored = _labels().restore("The evidence does not say when [E1].")

    assert strip_citations(restored) == "The evidence does not say when."


# -- the Omni request recorder reads IDs back out of the prompt ------------------------------------

def test_the_recorder_names_evidence_by_id_and_keeps_what_the_reader_wrote(env):
    controller, models = _wired_controller(env, _table_and_pages(env))
    hub = recorder.RecorderHub()
    hub._wrap(controller.gateway, "generate", "gateway", "reader", lambda: "reader",
              recorder._in_generate, recorder._out_generate)
    record = hub.begin("req_recorded")

    response = controller.execute(query=QUESTION, filters=dict(IMAGE_HINT), retrieval_k=5, request_id="req_recorded")
    delivered, reply = record.delivered_text(), record.reader_raw()
    (call,) = hub.end(record)["calls"]

    (cited,) = response.citations
    ids = call["evidence_ids_in_input"]
    assert cited.candidate_id in ids and set(ids) <= {item.candidate_id for item in response.evidence}
    assert [block["id"] for block in call["evidence_blocks"]] == ids and set(delivered) == set(ids)
    assert reply == f"Stated in the evidence [{cited.candidate_id}]."
    assert record.calls[0]["result"]["text"] == "Stated in the evidence [E1]."  # the local record is as written
    assert record.calls[0]["citation_labels"]["E1"] == cited.candidate_id
    assert labels_in_use() == {}


def test_the_recorder_does_the_same_for_the_audio_reader(briefing):
    world, ask = briefing
    hub = recorder.RecorderHub()
    hub._wrap_minicpm(world.reader, "minicpm", {"generate_audio": "reader"})
    record = hub.begin("req_recorded")

    response = ask()
    reply = record.reader_raw()
    (call,) = hub.end(record)["calls"]

    ids = call["evidence_ids_in_input"]
    assert ids and all(value.startswith("av:") for value in ids)
    assert reply == f"A supported answer [{response.citations[0].candidate_id}]"
