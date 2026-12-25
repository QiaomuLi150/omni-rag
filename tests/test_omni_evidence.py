"""WP1: lecture units as CanonicalEvidence, and both backends' output in one envelope that keeps provenance, gaps and the original output."""

import copy
import json

import pytest

from bench.omni_fakes import FakeController, fake_lecture_native
from src.agent.schemas import AgentOutcome
from src.gateway.citations import parse_citations
from src.lectures.schema import MODALITY, Kind, Unit, unit_id
from src.omni import evidence as ev


def _unit(kind: Kind, position: str, **kw) -> Unit:
    base = dict(item_id=unit_id("L1", kind, position), kind=kind, course_id="C", lecture_id="L1", source_id="src-1", acl_scope="course:C", asset_ids=["a1"], license_keys=["CC-BY-NC-SA-4.0"],
                provenance={"origin": "test"}, content_hash="h1")
    base.update(kw)
    return Unit(**base)


UNITS = [
    _unit(Kind.TRANSCRIPT_WINDOW, "000012345", text="hello", start_timestamp=12.345, end_timestamp=20.0, transcript_source="provided_captions"),
    _unit(Kind.KEYFRAME, "000020000", start_timestamp=20.0, end_timestamp=20.0, image_path="frames/a.jpg", ocr_text="slide text"),
    _unit(Kind.NOTES_SECTION, "p003s01", text="notes", page_number=3, section_title="Hashing"),
    _unit(Kind.SLIDE_PAGE, "p001s00", page_number=1, image_path="slides/1.png"),
    _unit(Kind.DOC_PAGE, "p002s00", page_number=2),
    _unit(Kind.DOC_PASSAGE, "p002s01", text="passage", page_number=2),
    _unit(Kind.IMAGE_ASSET, "0001", image_path="img/x.png"),
]


@pytest.mark.parametrize("u", UNITS, ids=lambda u: u.kind.value)
def test_every_unit_kind_keeps_identity_modality_and_provenance(u):
    c = ev.unit_to_canonical(u, ranks={"dense_text": 2}, scores={"dense_text": 0.7})
    assert c.candidate_id == u.item_id and c.citation_token == f"[{u.item_id}]"
    assert c.modality == MODALITY[u.kind].upper() and c.source_document_id == "src-1" and c.page_number == u.page_number
    md = c.metadata
    assert md["license_keys"] == ["CC-BY-NC-SA-4.0"] and md["asset_ids"] == ["a1"] and md["acl_scope"] == "course:C" and md["lecture_id"] == "L1" and md["provenance"] == {"origin": "test"}
    assert c.first_stage_ranks == {"dense_text": 2} and c.retrieval_tracks == ["dense_text"]
    json.dumps(c.to_dict())


def test_times_use_the_schemas_rounding_not_truncation():
    c = ev.unit_to_canonical(_unit(Kind.TRANSCRIPT_WINDOW, "000001001", start_timestamp=1.001, end_timestamp=2.29))
    assert (c.start_ms, c.end_ms) == (1001, 2290)             # int(1.001 * 1000) would be 1000
    assert ev.unit_to_canonical(UNITS[2]).start_ms is None


def test_citation_tokens_round_trip_through_the_gateway_parser():
    ids = [u.item_id for u in UNITS]
    tokens = " ".join(ev.unit_to_canonical(u).citation_token for u in UNITS)
    parsed = parse_citations(f"Answer {tokens}.", ids)
    assert parsed.valid_ids == ids and not parsed.invalid_tokens


# ------------------------------------------------------------------------------------------------- live
def _live(**kw):
    return FakeController(**kw).execute("a question", request_id="r1", corpus_scope="nfcorpus_dev").to_dict()


def test_live_ids_at_each_stage_citations_reader_and_native_are_kept():
    native = _live()
    u = ev.normalise_live_response(native, dispatch={"backend": "live"}, omni_timings={"dispatch_ms": 1.0})
    e = u.evidence
    assert len(e["candidate_ids"]) == 5 and len(e["selected_ids"]) == 2 and e["delivered_ids"] == e["selected_ids"]
    assert e["candidate_ids"][:2] == e["selected_ids"] and [i["candidate_id"] for i in e["items"]] == e["selected_ids"]
    assert u.ok and u.supported and u.outcome_class == ev.ANSWERED and u.backend == "live" and u.request_id == "r1"
    assert u.route["backend_route"] == "FAKE_ROUTE" and u.route["reader"] == "FAKE-reader" and u.route["corpus_configured"]["scope"] == "nfcorpus_dev"
    assert u.route["corpus_scope"] is None and u.route["retrieval_performed"] is False, "a configured scope is not a search: nothing in this response shows one"
    assert [c["id"] for c in u.citations] == e["selected_ids"][:1] and u.citations[0]["valid"] is True and u.citations[0]["delivered"] is True
    assert u.timings_ms == {"backend": native["metrics"]["timings"], "omni": {"dispatch_ms": 1.0}}
    assert u.native == native and u.native is not native                      # the original output, unchanged, and not aliased
    assert any(g.startswith("modalities delivered: not reported by the live controller") and "recorder is off" in g for g in u.provenance_gaps) and u.modalities["reported"] is False
    assert u.dispatch == {"backend": "live"}


def test_live_missing_provenance_is_none_and_named_never_filled_in():
    native = _live(ranked=0, deliver=False)
    u = ev.normalise_live_response(native)
    assert u.evidence["candidate_ids"] is None and u.evidence["delivered_ids"] is None
    assert u.evidence["selected_ids"], "selected ids come from the evidence list itself"
    gaps = " ".join(u.provenance_gaps)
    assert "no stage_ledger" in gaps and "NOT assumed to be delivered" in gaps
    assert u.citations[0]["delivered"] is None, "delivery of a citation is unknown when delivered ids are unknown"


def test_live_evidence_without_an_id_is_reported_not_invented():
    native = _live()
    native["evidence"][0].pop("candidate_id")
    u = ev.normalise_live_response(native)
    assert any("no persistent candidate_id" in g for g in u.provenance_gaps) and len(u.evidence["items"]) == 1


def test_live_outcomes_abstained_failed_and_unknown():
    a = ev.normalise_live_response(_live(outcome=AgentOutcome.ABSTAINED_NO_EVIDENCE))
    assert a.ok and a.abstained and not a.supported and a.outcome_class == ev.ABSTAINED
    f = ev.normalise_live_response(_live(outcome=AgentOutcome.FAILED, failure_reason="UNSUPPORTED_MEDIA"))
    assert not f.ok and f.outcome_class == ev.FAILED and f.errors == [{"source": "backend", "code": "UNSUPPORTED_MEDIA", "client_fault": True}] and f.failures == ["UNSUPPORTED_MEDIA"]
    f2 = ev.normalise_live_response(_live(outcome=AgentOutcome.FAILED, failure_reason="MODEL_ERROR"))
    assert f2.errors[0]["client_fault"] is False
    odd = _live()
    odd["outcome"] = "SOMETHING_NEW"
    u = ev.normalise_live_response(odd)
    assert u.outcome_class == ev.UNKNOWN and not u.ok, "an outcome the envelope does not know is never reported as success"


def test_live_search_response_body_shape_is_accepted_too():
    native = _live()
    body = {"request_id": "r9", "status": native["status"], "outcome": native["outcome"], "answer": native["answer"], "citations": native["citations"], "evidence": native["evidence"],
            "telemetry": native["metrics"], "timings_ms": {"total_server_ms": 5.0}}
    u = ev.normalise_live_response(body, native_format="SearchResponse")
    assert u.request_id == "r9" and len(u.evidence["candidate_ids"]) == 5 and u.native_format == "SearchResponse"


# ------------------------------------------------------------------------------------------------- lecture
def test_lecture_ids_delivery_reader_citations_and_gaps():
    native = fake_lecture_native("q", "L-1", with_image=True)
    u = ev.normalise_lecture_response(native, dispatch={"backend": "lecture"}, omni_timings={"queue_wait_ms": 0.5})
    e = u.evidence
    assert e["candidate_ids"] is None and e["selected_ids"] == ["fakelec@10-40", "fakelec@100-130", "fakelec:kf:000020000"]
    assert e["delivered_ids"] == ["fakelec:tw:000012000", "fakelec:ns:p003s01", "fakelec:kf:000020000"]
    kinds = {i["candidate_id"]: i["modality"] for i in e["items"]}
    assert kinds == {"fakelec:tw:000012000": "AUDIO_TRANSCRIPT", "fakelec:ns:p003s01": "TEXT", "fakelec:kf:000020000": "VIDEO_FRAME"}
    assert all(i["metadata"]["delivered_to_reader"] for i in e["items"])
    assert u.ok and u.supported and u.route["reader"] == "qwen_text_frames" and u.route["reader_model"] == "FAKE-reader"
    assert u.citations[0]["id"] == "fakelec@10-40" and u.citations[0]["id_kind"] == "moment_id" and u.citations[0]["delivered"] is True
    assert u.modalities["delivered"] == ["text", "frames"] and u.modalities["user_image"]["delivered_to_reader"]
    assert u.citation_issues["factual_correctness"] == "not assessed (human-only)"
    gaps = " ".join(u.provenance_gaps)
    assert "retrieval pool before moment assembly" in gaps and "licence keys" in gaps
    for item in e["items"]:                                    # the response names no asset, licence or ACL: none is made up
        assert "asset_ids" not in item["metadata"] and "license_keys" not in item["metadata"] and "acl_scope" not in item["metadata"]
    assert u.native == native and u.timings_ms["omni"] == {"queue_wait_ms": 0.5}


def test_lecture_native_av_delivers_the_clip_moment_not_units():
    native = fake_lecture_native("q", reader="native_av")
    native["delivered_evidence"].update({"units": [], "frames": [], "moments": ["fakelec@10-40"]})
    u = ev.normalise_lecture_response(native)
    assert u.evidence["delivered_ids"] == ["fakelec@10-40"]


def test_lecture_abstention_failures_and_unrecognised_outcomes():
    a = ev.normalise_lecture_response(fake_lecture_native("q", abstain=True))
    assert a.ok and a.abstained and not a.supported and a.evidence["delivered_ids"] == [] and a.citations == []
    w = ev.normalise_lecture_response(fake_lecture_native("q", outcome="ANSWERED_NO_VALID_CITATION"))
    assert w.ok and not w.supported and w.outcome_class == ev.ANSWERED_UNSUPPORTED
    fb = ev.normalise_lecture_response(fake_lecture_native("q", failures=["native AV request timed out"]))
    assert fb.failures == ["native AV request timed out"] and fb.errors[0]["code"] == "RECORDED_FAILURE"
    unk = ev.normalise_lecture_response(fake_lecture_native("q", outcome="SOMETHING_NEW"))
    assert not unk.ok and unk.outcome_class == ev.UNKNOWN


def test_envelope_is_deterministic_json_and_never_mutates_its_input():
    native = _live()
    before = copy.deepcopy(native)
    a, b = ev.normalise_live_response(native).to_dict(), ev.normalise_live_response(native).to_dict()
    assert ev.to_json(a) == ev.to_json(b) and native == before
    lec = fake_lecture_native("q")
    before = copy.deepcopy(lec)
    assert ev.to_json(ev.normalise_lecture_response(lec).to_dict()) == ev.to_json(ev.normalise_lecture_response(lec).to_dict()) and lec == before
    d = a
    assert d["schema"] == ev.SCHEMA and "one backend per request" in d["system"] and "two-channel" in d["system"] and d["supported"] is True


def test_retrieval_only_is_not_reported_as_a_supported_answer():
    """The live controller returns ANSWERED_SUPPORTED plus a canned sentence for retrieval_only although no reader ran and no citation was checked."""
    native = FakeController().execute("q", request_id="r", retrieval_only=True).to_dict()
    assert native["outcome"] == "ANSWERED_SUPPORTED" and native["answer"].startswith("Retrieved ") and native["metrics"]["evidence_candidate_ids"], "the backend's own output says otherwise"
    u = ev.normalise_live_response(native, retrieval_only=True)
    assert u.ok and not u.supported and u.outcome_class == ev.RETRIEVED and u.answer is None and not u.abstained
    assert u.evidence["delivered_ids"] == [] and u.route["reader"] is None and len(u.evidence["candidate_ids"]) == 5
    assert any("retrieval_only: no reader ran" in g for g in u.provenance_gaps) and u.native["answer"].startswith("Retrieved ")
