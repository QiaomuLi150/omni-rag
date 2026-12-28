"""Adversarial safeguards for a fixed-evidence contract experiment."""
import copy
import json
import os

import pytest

from research.experiments.m17b_contract_parity import CaptureProvider, check_pair, controller, evidence, invoke, signature
from research.experiments.m16k_forensics import official_list_em, official_list_f1


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.setattr(os, 'environ', os.environ.copy())


def fixture():
    return {'case_id':'cpu_case','family':'hotpot','question':'Which city hosted the event?',
            'evidence':[{'evidence_id':'text:local1','candidate_id':'text:local1','source_id':'local1',
                         'source_name':'Local source','modality':'TEXT','text':'The event was held in Alpha City.',
                         'citation_token':'[text:local1]'}]}


def test_actual_production_prompt_pair_preserves_evidence_and_dispatch_budget():
    f=fixture();before=copy.deepcopy(f);caps=[];sigs=[]
    for arm in ['legacy','typed']:
        p=CaptureProvider();ctrl=controller(p)
        cap=ctrl._answer_tokens('grounded',[e.citation_token for e in evidence(f)]);caps.append(cap)
        result=invoke(f,arm,p,cap);assert len(p.payloads)==1
        sigs.append(signature(p.payloads[0]))
        assert result['ledger']['physical_dispatch_count']==1
        assert result['verified_citations']==['text:local1'] and not result['abstained']
        assert result['canonical_genuinely_present'] is (arm=='typed')
    check_pair(*sigs)
    assert f==before and caps[0]==caps[1]


@pytest.mark.parametrize('field,value',[
    ('image_sha256',['different_image']),('evidence_prefix_sha256','changed_source_text'),
    ('max_tokens',999),('temperature',.7),('model','different_model')])
def test_parity_refuses_media_text_or_model_setting_drift(field,value):
    a={'image_sha256':[],'evidence_prefix_sha256':'same','max_tokens':128,'temperature':0,'model':'same',
       'structured':False,'contract_suffix_sha256':'legacy'}
    b={**a,'structured':True,'contract_suffix_sha256':'typed',field:value}
    with pytest.raises(AssertionError):check_pair(a,b)


@pytest.mark.parametrize('raw',[
    {'answer':'Alpha City','status':'answered','citations':['text:forged']},
    {'answer':'','status':'insufficient_evidence','citations':[]},
])
def test_canonical_value_cannot_bypass_withholding(raw):
    class InvalidProvider(CaptureProvider):
        def _post_with_retry(self,url,payload,request_id,timeout=None):
            r=super()._post_with_retry(url,payload,request_id,timeout)
            body=r.json();body['choices'][0]['message']['content']=json.dumps(raw)
            class Response:
                status_code=200
                content=json.dumps(body).encode('utf-8')
                def json(self):return body
            return Response()
    result=invoke(fixture(),'typed',InvalidProvider(),128)
    assert result['abstained'] and result['public_answer']=='' and not result['verified_citations']
    assert result['ledger']['physical_dispatch_count']==1


def test_official_list_boundary_does_not_accept_one_of_two_required_answers():
    assert official_list_em(['Alpha'],['Alpha','Beta'])==0
    assert official_list_f1(['Alpha'],['Alpha','Beta'])==.5
    assert official_list_em(['Alpha','Beta'],['Alpha','Beta'])==1


def test_completion_length_repair_is_fenced_before_second_physical_post():
    from src.gateway.dispatch_fence import DispatchFenceError
    from research.experiments.m17b_contract_continue import bounded_release_failure
    class LengthProvider(CaptureProvider):
        def _post_with_retry(self,url,payload,request_id,timeout=None):
            r=super()._post_with_retry(url,payload,request_id,timeout)
            body=r.json();body['choices'][0]['finish_reason']='length'
            body['usage']['completion_tokens']=payload['max_tokens']
            self.response=body;self.posts=len(self.payloads)
            class Response:
                status_code=200
                content=json.dumps(body).encode('utf-8')
                def json(self):return body
            return Response()
    p=LengthProvider()
    with pytest.raises(DispatchFenceError) as exc:invoke(fixture(),'legacy',p,128)
    assert len(p.payloads)==p.posts==1 and bounded_release_failure(exc.value,p)
    p.posts=2
    assert not bounded_release_failure(exc.value,p)
