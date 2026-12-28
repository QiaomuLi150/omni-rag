"""M17-A analysis invariants; no model/provider calls or new runtime policy."""
import copy
import inspect

from research.experiments.m17a_diagnostic_audit import anchor_action,bridge_action,wilson,digest,verification_fields
from research.experiments.m17a_live_preflight import CAPS
from src.gateway.production_controller import release_public_answer


def test_actions_use_only_observed_inference_fields_and_preserve_inputs():
    evidence=[{'candidate_id':'s1','metadata':{'source_name':'Alpha Person'},'text':'Alpha Person worked with Beta Person and Gamma City.'}]
    before=copy.deepcopy(evidence)
    action=bridge_action('Where did Alpha Person meet Delta Person?',evidence)
    assert action['trigger'] and action['anchors']==['Beta Person','Gamma City']
    assert action['query'].startswith('Where did Alpha Person') and evidence==before
    for fn in [anchor_action,bridge_action]:
        assert list(inspect.signature(fn).parameters)==['query','evidence']
        assert not any(s in inspect.getsource(fn) for s in ['gold_aliases','target_ids','supporting_context'])


def test_no_observed_evidence_cannot_invent_bridge():
    assert bridge_action('Where was Alpha Person born?',[])['anchors']==[]
    assert anchor_action('Which city?',[])['status']=='NO_OBSERVED_ANCHOR'


def test_wilson_bounds_and_stable_identity_are_not_independence_claims():
    lo,hi=wilson(47,100);assert lo<.47<hi and wilson(0,0) is None
    assert wilson(0,10)[0]>=0 and wilson(10,10)[1]<=1
    assert digest({'a':1,'b':2})==digest({'b':2,'a':1})


def test_public_release_needs_existing_typed_authority_not_a_gold_short_answer():
    raw='A verbose answer [s1]'
    assert release_public_answer(raw,{'enabled':False,'status':'answered'},'unapproved')==raw
    assert release_public_answer(raw,{'enabled':True,'status':'answered'},'existing typed value')=='existing typed value'
    assert release_public_answer(raw,{'enabled':True,'status':'insufficient_evidence'},'unapproved')==raw


def test_preflight_budget_includes_all_five_minicpm_stages():
    assert CAPS['minicpmo']==1+3+1
    assert CAPS['embedding']==8 and CAPS['reranker']==8 and CAPS['reasoner']==4


def test_structural_success_does_not_promote_semantic_support():
    got=verification_fields(True,True)
    assert got=={'source_authorization':'AUTHORIZED','citation_identity_check':'VERIFIED','factual_entailment':'UNVERIFIED'}
    assert verification_fields(True,True,False)['factual_entailment']=='NOT_APPLICABLE'


def test_cross_source_readiness_requires_gate_and_exact_scope_binding(monkeypatch):
    from src.gateway.production_controller import ProductionMultimodalController
    plan={'enabled':True,'requested_modalities':['text','visual'],'retrieval_channels':['text','visual'],
          'scopes':{'text':'m16s_mmqa_text','visual':'m16s_mmqa_visual'},'linkage_mode':'cross_source'}
    monkeypatch.delenv('MMR_M16J_EVAL',raising=False)
    assert ProductionMultimodalController._normalize_multimodal_plan(plan)[1]=='M16J_CROSS_SOURCE_EVAL_ONLY'
    monkeypatch.setenv('MMR_M16J_EVAL','1')
    assert ProductionMultimodalController._normalize_multimodal_plan(plan)[1]=='M15B_UNAUTHORIZED_SCOPE'
    monkeypatch.setenv('MMR_M16J_TEXT_SCOPE','m16s_mmqa_text');monkeypatch.setenv('MMR_M16J_VISUAL_SCOPE','m16s_mmqa_visual')
    normalized,error=ProductionMultimodalController._normalize_multimodal_plan(plan)
    assert error is None and normalized['scopes']==plan['scopes']
    plan['scopes']['text']='other_collection'
    assert ProductionMultimodalController._normalize_multimodal_plan(plan)[1]=='M15B_UNAUTHORIZED_SCOPE'
