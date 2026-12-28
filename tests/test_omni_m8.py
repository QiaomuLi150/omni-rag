"""M8 CPU tests: candidate 2 and the preserved candidate 1, one context limit everywhere, the audited reader's records, token accounting in the request trace, the provider's handling of separate reasoning, the smoke's input
inventory and refusals, and the citation-repair invariants of the legacy agent with a stand-in gateway.  No service is called."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from serving_context import M6_CONTEXT, serving_context

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _git_has(ref: str) -> bool:
    return subprocess.run(["git", "rev-parse", "--verify", "-q", ref + "^{commit}"], cwd=ROOT, capture_output=True).returncode == 0


# ---- candidates and the migration
@pytest.mark.skipif(not _git_has("6fd802a"), reason="the historical snapshot commit is not in this repository")
def test_candidate_1_still_verifies_at_its_own_committed_snapshot_whatever_the_tree_has_become():
    from bench import eval_freeze as ef

    r = subprocess.run([PY, "-m", "bench.eval_freeze", "snapshot"], cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0 and "no drift" in r.stdout and ef.SNAPSHOT_1 in r.stdout, r.stdout + r.stderr


@pytest.mark.skipif(not _git_has("omni-candidate-2-qwen35"), reason="the candidate 2 tag is not in this repository")
def test_candidate_2_still_verifies_at_its_own_committed_snapshot():
    r = subprocess.run([PY, "-m", "bench.eval_freeze", "snapshot", "--candidate", "2"], cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0 and "no drift" in r.stdout, r.stdout + r.stderr


def test_the_manifests_of_candidates_1_and_2_keep_describing_their_own_stacks():
    from bench import eval_freeze as ef

    c1, c2 = json.loads(ef.MANIFEST.read_text()), json.loads(ef.MANIFEST_2.read_text())
    assert c1["defaults"]["service_provider"]["generation_model"] == "Qwen/Qwen3-VL-8B-Instruct" and c1["defaults"]["pack_config"]["context"] == 8192, "candidate 1 keeps describing the M6 stack"
    assert c2["defaults"]["service_provider"]["generation_model"] == "Qwen/Qwen3.5-9B" and c2["omni"]["deployment"]["max_model_len"] == 16384
    d = c2["declaration"]
    assert d["migration_commit"] and d["model_revision"] == "c202236235762e1c871ad0ccb60c8ee5ba337b9a" and d["vllm"] == "0.28.0" and d["serving"]["default_chat_template_kwargs"] == {"enable_thinking": False}
    assert c2["omni"]["deployment"]["reasoning_parser"] == "qwen3" and c2["omni"]["deployment"]["thinking"].startswith("off")
    assert set(c2["omni"]["experimental_options_defaults"].values()) <= {False, None}, "every experimental option is off in candidate 2"


@pytest.mark.skipif(not _git_has("qwen35-migration"), reason="the migration tag is not in this repository")
def test_the_migration_commit_equals_the_recorded_patch_and_touches_no_prompt_grounding_or_preprocessing_file():
    from research.experiments import omni_m7_migration as MG

    assert MG.check()
    files = subprocess.run(["git", "diff", "--name-only", "qwen35-migration^", "qwen35-migration"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert len(files) == 16 and not [f for f in files if f in ("src/omni/grounding.py", "src/omni/claims.py", "src/omni/derived.py") or "prompt" in f or "reader.py" in f]


def test_one_context_limit_everywhere():
    from src.gateway import production_controller as pc
    from src.omni.multichannel import MultiConfig

    ctx = serving_context()
    assert ctx == 16384 != M6_CONTEXT
    assert MultiConfig().context_tokens == ctx and pc.REASONER_CONTEXT_TOKENS == ctx
    from src.omni.qwen_reader import deployment_from_config

    assert deployment_from_config()["max_model_len"] == ctx


# ---- the audited reader
class _Provider:
    def __init__(self, **kw):
        self.kw = {"text": "It is 5 [p01].", "model": "Qwen/Qwen3.5-9B", "finish_reason": "stop", "prompt_tokens": 120, "completion_tokens": 9, "reasoning_content": None, "system_fingerprint": "fp-1", **kw}
        self.calls = []

    def generate(self, prompt, media=None, max_tokens=512, temperature=0.0):
        self.calls.append({"prompt": prompt, "max_tokens": max_tokens, "temperature": temperature})
        return SimpleNamespace(**self.kw)


DEP = {"model_id": "Qwen/Qwen3.5-9B", "model_revision": "c2022362", "thinking": "off (server default)", "max_model_len": 16384}


def test_the_reader_records_identity_fingerprint_thinking_tokens_and_both_texts():
    from src.omni.qwen_reader import AuditedQwenReader

    r = AuditedQwenReader(_Provider(), 420, DEP).read("p")
    assert r["text"] == "It is 5 [p01]." and r["raw_content"] == r["text"] and r["model"] == "Qwen/Qwen3.5-9B" and r["system_fingerprint"] == "fp-1"
    assert (r["prompt_tokens"], r["completion_tokens"], r["finish_reason"], r["max_tokens"]) == (120, 9, "stop", 420) and r["reader_flags"] == []
    assert r["deployment"]["model_revision"] == "c2022362" and r["thinking"] == {"requested_by_client": None, "effective": "off (server default)", "reasoning_seen": False}


def test_separate_reasoning_content_is_kept_in_the_record_and_never_in_the_answer():
    from src.omni.qwen_reader import AuditedQwenReader

    r = AuditedQwenReader(_Provider(reasoning_content="first I add the two numbers"), 420, DEP).read("p")
    assert r["text"] == "It is 5 [p01]." and "add the two" not in r["text"] and r["reasoning_content"] == "first I add the two numbers" and "separate_reasoning_content" in r["reader_flags"] and r["thinking"]["reasoning_seen"]


def test_every_odd_reply_shape_becomes_a_flag_not_a_crash():
    from src.omni.qwen_reader import AuditedQwenReader

    def flags(**kw):
        return AuditedQwenReader(_Provider(**kw), 420, DEP).read("p")

    assert "content_missing" in flags(text=None)["reader_flags"] and "empty_answer" in flags(text=None)["reader_flags"] and flags(text=None)["text"] == ""
    assert "output_truncated" in flags(finish_reason="length", completion_tokens=420, text="The val")["reader_flags"]
    assert "output_truncated" in flags(finish_reason="stop", completion_tokens=420)["reader_flags"], "the token count at the cap is flagged even if the server says stop"
    inline = flags(text="<think>hmm</think>Yes [p01].")
    assert inline["text"] == "Yes [p01]." and "reasoning_block_in_content" in inline["reader_flags"] and inline["reasoning_removed"].startswith("<think>")
    assert flags(text="   ")["reader_flags"][-1] == "empty_answer"
    cut = flags(text="<think>never ends")
    assert cut["text"] == "" and "unclosed_reasoning_block_in_content" in cut["reader_flags"] and "empty_answer" in cut["reader_flags"]


def test_the_client_sends_no_thinking_switch_and_the_provider_keeps_reasoning_apart(monkeypatch):
    from src.gateway.vllm_provider import VLLMProvider

    sent = {}

    class Resp:
        status_code = 200
        text = ""
        content = b""

        def json(self):
            return {"model": "Qwen/Qwen3.5-9B", "system_fingerprint": "fp-9", "choices": [{"finish_reason": "stop", "message": {"content": "Answer [a1b].", "reasoning_content": "private thoughts"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 4}}

    monkeypatch.delenv("GENERATION_MODEL_ID", raising=False)
    p = VLLMProvider(max_retries=0, resend_on_500=False)
    monkeypatch.setattr(p, "_post_with_retry", lambda endpoint, payload, rid: sent.update(payload=payload) or Resp())
    g = p.generate("q", max_tokens=420)
    assert g.text == "Answer [a1b]." and g.reasoning_content == "private thoughts" and g.system_fingerprint == "fp-9" and g.prompt_tokens == 50 and g.completion_tokens == 4
    assert set(sent["payload"]) == {"model", "messages", "max_tokens", "temperature"}, "no per-request thinking switch: the deployment's default applies"
    assert sent["payload"]["model"] == "Qwen/Qwen3.8-27B" and sent["payload"]["max_tokens"] == 420


def test_the_request_trace_carries_prompt_and_completion_tokens_and_the_reader_flags(tmp_path):
    from test_omni_m6 import _page, _page_png, _runner

    from src.omni.qwen_reader import AuditedQwenReader

    prov = _Provider(text="The value is 83 [DocVQA:pg].", prompt_tokens=777, completion_tokens=11)
    pages = [_page("DocVQA:pg", _page_png(tmp_path / "pg.png", 600, 800))]
    r = _runner(pages, tmp_path, AuditedQwenReader(prov, 420, DEP)).run("what?", [{"channel": "document", "corpus_scope": "pages"}], "rid", 60.0)
    call = next(c for c in r["reader_calls"] if c["stage"] == "final_reader")
    assert call["status"] == "ok" and call["model"] == "Qwen/Qwen3.5-9B" and call["prompt_tokens"] == 777 and call["completion_tokens"] == 11 and call["finish_reason"] == "stop"
    assert call["accounting"]["deployment"]["model_revision"] == "c2022362" and call["accounting"]["max_tokens"] == 420 and call["accounting"]["thinking"]["effective"] == "off (server default)" and call["reasoning_chars"] == 0


def test_the_plain_reader_still_reports_completion_tokens():
    from src.omni.multichannel import QwenFinalReader

    r = QwenFinalReader(_Provider(), 420).read("p")
    assert r["completion_tokens"] == 9 and r["prompt_tokens"] == 120


# ---- experimental options stay off
def test_experimental_guards_are_off_by_default():
    import inspect

    from src.omni.av_channel import AVChannel
    from src.omni.grounding import ground_answer
    from src.omni.multichannel import MultiConfig

    assert inspect.signature(ground_answer).parameters["derived"].default is False and inspect.signature(AVChannel.__init__).parameters["degenerate_space_range"].default is None
    assert MultiConfig().support_gate is False


# ---- the smoke
@pytest.mark.skipif(not (ROOT / "docs/sdd/omni/m6/real/records").exists(), reason="the saved M6 records are not present")
def test_the_smoke_inventory_equals_the_approved_one_and_the_plan_hash_is_the_authorised_one():
    from research.experiments import omni_m7_qwen35_smoke as SM

    assert SM.plan_hash() == "8123be1046da6e181e13af5bd835538eeb291fb3a1e17806afcc89d06bc1f28e"
    v = SM.verify_inventory()
    assert v["ok"] and v["changed"] == []
    inv = json.loads(SM.INVENTORY.read_text())
    assert len(inv["inputs"]) == 14 and sum(1 for i in inv["inputs"] if i["arm"] == "closed_book") == 2 and inv["plan_sha256"] == SM.plan_hash()


@pytest.mark.skipif(not (ROOT / "docs/sdd/omni/m6/real/records").exists(), reason="the saved M6 records are not present")
def test_a_changed_input_stops_the_run_before_any_call(tmp_path, monkeypatch):
    from research.experiments import omni_m7_qwen35_smoke as SM

    bad = json.loads(SM.INVENTORY.read_text())
    bad["inputs"][3]["prompt_sha256"] = "0" * 64
    f = tmp_path / "inv.json"
    f.write_text(json.dumps(bad))
    monkeypatch.setattr(SM, "INVENTORY", f)
    p = _Provider()
    with pytest.raises(SystemExit, match="differ from the approved inventory"):
        SM.execute(p, tmp_path / "out", SM.CEILINGS, False)
    assert p.calls == []


@pytest.mark.skipif(not (ROOT / "docs/sdd/omni/m6/real/records").exists(), reason="the saved M6 records are not present")
def test_the_first_service_error_stops_the_run_and_nothing_is_resent(tmp_path):
    from research.experiments import omni_m7_qwen35_smoke as SM

    class Dies:
        calls = 0

        def generate(self, prompt, media=None, max_tokens=512, temperature=0.0):
            Dies.calls += 1
            if Dies.calls == 3:
                raise RuntimeError("HTTP 500")
            return SimpleNamespace(text="ok [x1y].", model="Qwen/Qwen3.5-9B", finish_reason="stop", prompt_tokens=1, completion_tokens=2)

    rec = SM.execute(Dies(), tmp_path / "o", SM.CEILINGS, False, DEP)
    assert Dies.calls == 3 and rec["calls"] == {"qwen": 3} and rec["stopped"].endswith("RuntimeError") and len(rec["rows"]) == 3 and "error" in rec["rows"][-1]
    assert rec["deployment"]["model_revision"] == "c2022362" and rec["inventory"]["ok"]


def test_the_run_command_refuses_without_confirmation_or_with_another_plan():
    from research.experiments import omni_m7_qwen35_smoke as SM

    assert SM.main(["run", "--authorized-by", "x", "--plan-sha", SM.plan_hash()]) == 2
    assert SM.main(["run", "--authorized-by", "x", "--plan-sha", "1" * 64, "--confirm-ceilings"]) == 2


# ---- the legacy agent's citation validation, with a stand-in gateway
class _Repair:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate(self, prompt, max_tokens=512, temperature=0.0, **kw):
        self.prompts.append(prompt)
        return SimpleNamespace(text=self.reply)


def _cites():
    from src.agent.schemas import EvidenceCitation

    return [EvidenceCitation(citation_id="c1", evidence_id="ev_1", source_name="doc1.txt")]


def test_invalid_citation_cleanup_preserves_the_valid_citation_without_a_model_call():
    from src.agent.controller import AgentController

    gw = _Repair("Hypertension increases heart risk [c1] and causes stroke.")
    cleaned, active = AgentController(gateway=gw).validate_citations("Hypertension increases heart risk [c1] and causes stroke [c99].", _cites())
    assert "[c99]" not in cleaned and "[c1]" in cleaned and [c.citation_id for c in active] == ["c1"] and gw.prompts == []


def test_invalid_citation_cleanup_does_not_allow_a_gateway_to_drop_valid_markers():
    from src.agent.controller import AgentController

    gw = _Repair("Hypertension increases heart risk and causes stroke.")
    cleaned, active = AgentController(gateway=gw).validate_citations("Hypertension increases heart risk [c1] and causes stroke [c99].", _cites())
    assert "[c99]" not in cleaned and "[c1]" in cleaned and [c.citation_id for c in active] == ["c1"] and gw.prompts == []


def test_a_valid_only_answer_makes_no_model_call():
    from src.agent.controller import AgentController

    gw = _Repair("never used")
    cleaned, active = AgentController(gateway=gw).validate_citations("Hypertension raises risk [c1].", _cites())
    assert cleaned.endswith("[c1].") and gw.prompts == []
