"""E2/E4 on the synthetic course (simulated vectors, labelled so): moment retrieval, deduplication, provenance, simulated reader and citation grounding."""

import numpy as np
import pytest

from bench.lecturebench.staging import StagingIndex
from src.lectures import reader as rd
from src.lectures import retriever as rt
from src.lectures import synth_course as sc
from src.lectures.packer import pack
from src.lectures.provenance import CorpusManifest
from src.lectures.schema import Kind, Unit
from src.security.principals import Principal

import json


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = sc.build(tmp_path_factory.mktemp("syn") / "c")
    units = [Unit.from_payload(json.loads(l)) for l in (root / "_derived/SYN1/units.jsonl").read_text().splitlines() if l.strip()]
    sim = sc.SimConcept()
    idx = StagingIndex.build_from_arrays(units, sim.vectors_for(units), tmp_path_factory.mktemp("idx") / "q")
    manifest = CorpusManifest.read(root / "manifest.json")
    return root, units, sim, idx, manifest, Principal("p", frozenset({sc.ACL_SCOPE}))


def retriever(world, label=rt.SYNTHETIC_OMNI, **kw):
    _, _, _, idx, manifest, _ = world
    return rt.MomentRetriever(idx, label, manifest, **kw)


def test_a_visual_question_retrieves_the_moment_with_its_board_frame_speech_and_notes(world):
    _, _, sim, _, _, principal = world
    q = "how many slots does the hash table drawn on the board have"
    res = retriever(world).search(q, sim.text(q, "q1"), principal)
    top = res.evidence[0]
    assert top["lecture_id"] == "SYN1" and top["t0"] <= 12 and top["t1"] >= 18, "the hash table segment (10-20 s)"
    kinds = set(top["kinds"])
    assert {"keyframe", "transcript_window"} <= kinds, "board frame and speech of the same stretch are linked into one moment"
    assert res.label == rt.SYNTHETIC_OMNI and "dense_image" in res.channels_used and any("SIMULATED" in c for c in res.caveats)
    first = top["units"][0]
    assert first["assets"][0]["license"] == "CC-BY-NC-SA-4.0" and first["assets"][0]["source_page"] and first["found_by"] is not None


def test_a_text_only_index_is_labelled_a_text_retriever_not_a_cross_modal_one(world, tmp_path):
    _, units, sim, _, manifest, principal = world
    text_units = [u for u in units if u.kind != Kind.KEYFRAME]
    idx = StagingIndex.build_from_arrays(text_units, sim.vectors_for(text_units), tmp_path / "t")
    res = rt.MomentRetriever(idx, rt.REAL_TEXT, manifest).search("merge sort levels", sim.text("merge sort levels", "q2"), principal)
    assert "dense_image" not in res.channels_used and any("not a cross-modal one" in c for c in res.caveats) and res.label == rt.REAL_TEXT
    assert res.evidence and "keyframe" not in res.evidence[0]["kinds"]
    idx.close()


def test_the_scope_filter_applies_and_a_lexical_only_search_works_without_a_vector(world):
    _, _, sim, _, _, principal = world
    other = Principal("x", frozenset({"course:other"}))
    assert retriever(world).search("hash table", sim.text("hash table", "q"), other).evidence == []
    lex = retriever(world, floor=0.5).search("push and pop at the top of a stack", None, principal)
    assert lex.channels_used == ["bm25"] and lex.evidence and lex.evidence[0]["t0"] >= 25 and any("lexical channel only" in c for c in lex.caveats)


def test_deduplication_removes_repeated_captions_and_near_identical_frames():
    def u(i, kind, **kw):
        return Unit(item_id=i, kind=kind, course_id="c", lecture_id="L", source_id="s", asset_ids=["a"], license_keys=["k"], acl_scope="course:c", **kw)

    a = u("L:tw:000000000", Kind.TRANSCRIPT_WINDOW, text="same", start_timestamp=0.0, end_timestamp=5.0, content_hash="h")
    b = u("L:tw:000005000", Kind.TRANSCRIPT_WINDOW, text="same", start_timestamp=5.0, end_timestamp=10.0, content_hash="h")
    f1 = u("L:kf:000001000", Kind.KEYFRAME, start_timestamp=1.0, end_timestamp=2.0, provenance={"dhash": "0000000000000000"})
    f2 = u("L:kf:000002000", Kind.KEYFRAME, start_timestamp=2.0, end_timestamp=3.0, provenance={"dhash": "0000000000000003"})
    f3 = u("L:kf:000003000", Kind.KEYFRAME, start_timestamp=3.0, end_timestamp=4.0, provenance={"dhash": "ffffffffffffffff"})
    kept, removed = rt.dedupe_units([a, b, f1, f2, f3])
    assert [k.item_id for k in kept] == [a.item_id, f1.item_id, f3.item_id] and {r["removed"] for r in removed} == {b.item_id, f2.item_id}


def test_the_simulated_reader_cites_retrieved_moments_and_grounding_verifies_every_citation(world):
    root, units, sim, _, _, principal = world
    q = "what is said about the load factor and chains in the hash table"
    res = retriever(world).search(q, sim.text(q, "q3"), principal)
    packed = pack(res.assembly)
    out = rd.SimulatedReader().read(q, res, packed)
    assert out.simulated and "no model was called" in out.notes[0]
    g = rd.ground(out.text, res, out.simulated, out.mode)
    assert g.grounded and g.citations and not g.invalid_citations and g.simulated
    c = g.citations[0]
    assert c["lecture_id"] == "SYN1" and "-" in c["time"] and c["sources"][0]["asset_ids"] and c["sources"][0]["source_page"] and c["sources"][0]["attribution"]
    assert "load factor" in out.text.lower()


def test_grounding_rejects_a_citation_that_was_not_retrieved_and_an_uncited_claim(world):
    _, _, sim, _, _, principal = world
    res = retriever(world).search("hash table slots", sim.text("hash table slots", "q4"), principal)
    real = res.evidence[0]["moment_id"]
    g = rd.ground(f"Chains are short [{real}]. Trees are deep [SYN1@0-9999]. The stack is fast.", res, True, "x")
    assert g.invalid_citations == ["SYN1@0-9999"] and "The stack is fast." in g.uncited_sentences and not g.grounded
    assert rd.ground(f"Fact [t=0:99]. [{real}]", res, True, "x").invalid_citations == ["t=1:39"]
    one = rd.ground(f"Chains are short. Keeping the load factor below one keeps every chain short [{real}].", res, True, "x")
    assert one.grounded and not one.uncited_sentences, "one citation at the end of a paragraph covers its sentences"
    tail = rd.ground(f"Chains are short [{real}]. Then something unrelated.", res, True, "x")
    assert tail.uncited_sentences == ["Then something unrelated."] and not tail.grounded, "a sentence after the last citation is not covered"
    ab = rd.ground(rd.ABSTAIN, res, True, "x")
    assert ab.abstained and ab.grounded and not ab.citations
    assert not rd.ground("A claim with no citation at all.", res, True, "x").grounded


def test_the_prompt_stays_inside_the_context_and_the_real_readers_use_the_provider(world):
    root, _, sim, _, _, principal = world
    q = "merge sort levels"
    res = retriever(world).search(q, sim.text(q, "q5"), principal)
    packed = pack(res.assembly)
    prompt = rd.build_prompt(q, packed)
    assert f"[{res.evidence[0]['moment_id']}]" in prompt and q in prompt and packed.total_tokens <= 8192
    assert f"like [{packed.blocks[0]['moment']}]" in prompt and "[lecture@10-20]" not in prompt, "the citation example is a real tag, not a placeholder the model can copy"

    class Stub:
        def __init__(self):
            self.calls = []

        def generate(self, prompt, media=None, max_tokens=160, **kw):
            self.calls.append((prompt, media))
            return type("G", (), {"text": "x", "model": "stub", "prompt_tokens": 10})()

    stub = Stub()
    rd.QwenTextReader(stub).read(q, res, packed)
    out = rd.QwenFramesReader(stub, root).read(q, res, packed)
    assert stub.calls[0][1] is None and out.mode == "TV" and not out.simulated


def test_a_citation_that_exists_does_not_verify_a_claim_the_evidence_does_not_contain(world):
    _, _, sim, _, _, principal = world
    q = "hash table chains"
    res = retriever(world).search(q, sim.text(q, "q9"), principal)
    mid = res.evidence[0]["moment_id"]
    good = rd.ground(f"Keeping the load factor below one keeps every chain short [{mid}].", res, False, "T")
    assert good.grounded and good.claims[0]["status"] == "supported" and not good.unsupported_claims and good.fully_text_supported
    fabricated = rd.ground(f"The hash table was invented by a famous mathematician in 1953 and used for sorting images [{mid}].", res, False, "T")
    assert fabricated.citations and not fabricated.invalid_citations and not fabricated.grounded, "a valid citation id does not make the claim verified"
    assert fabricated.claims[0]["status"] == "unsupported" and fabricated.unsupported_claims
    seen = rd.ground(f"The hash table was invented by a famous mathematician in 1953 and used for sorting images [{mid}].", res, False, "TV")
    assert seen.claims[0]["status"] == "unverified_visual" and not seen.fully_text_supported, "with frames delivered a claim only an image could confirm is reported as visual-unverified, never as text-supported"
    placeholder = rd.ground("The table has 5 slots [lecture@0:14].", res, False, "T")
    assert "lecture@0:14" in placeholder.invalid_citations and not placeholder.grounded, "a malformed or placeholder tag is an invalid citation, not silently ignored"
    mixed = rd.ground(f"Keeping the load factor below one keeps every chain short [{mid}]. The moon is made of cheese [{mid}].", res, False, "T")
    assert not mixed.grounded and mixed.claims[0]["status"] == "supported" and mixed.claims[1]["status"] != "supported"
