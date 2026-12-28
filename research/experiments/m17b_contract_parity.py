"""Fixed-evidence production-reader replay. No retrieval or production changes."""
import base64
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from research.experiments.m17b_contract_offline import DATA, OUT, S, read, write, filehash, digest
from research.experiments.m16r_gold_reader_packaging_validation import evidence_citations, safe_reader_metadata, evidence_hashes
from src.agent.schemas import SearchEvidence
from src.gateway.model_gateway import ModelGateway
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute, release_public_answer
from src.gateway.vllm_provider import VLLMProvider
from src.gateway.dispatch_fence import DispatchLedger
from src.gateway.citations import declines_to_answer

MODEL = 'Qwen/Qwen3.5-9B'
REVISION = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
ARMS = ['legacy', 'typed']
CODE = ['src/gateway/production_controller.py','src/gateway/answer_prompts.py','src/gateway/typed_answer_contract.py',
        'src/gateway/vllm_provider.py','src/gateway/dispatch_fence.py','src/gateway/citations.py',
        'config/runtime.env','config/model_services.yaml','config/corpus_registry.json']


def environment(arm):
    for k in ['MMR_NATIVE_MEDIA_GATE_FILE','MMR_READER_PRIVATE_RECORD_DIR']:
        os.environ.pop(k, None)
    os.environ.update(MMR_READER_TYPED_CONTRACT='typed_answer_citations_v1' if arm=='typed' else '',
        MMR_READER_ANSWER_CONTRACT='concise_v1' if arm=='typed' else '',
        MMR_M16O_NATIVE_EVIDENCE_PACKAGING='1', MMR_M16O_NATIVE_IMAGE_CAP='5',
        MMR_M16W_SOURCE_BINDING='0', MMR_READER_EVIDENCE_FORMAT='', MMR_M15K_MULTI_HOP_HINT='0',
        MMR_M15L_CANONICALIZE='0', MMR_PROVIDER_MAX_RETRIES='0', MMR_PROVIDER_RESEND_ON_500='0',
        MMR_READER_OBSERVABILITY='1', MMR_READER_FINGERPRINT_KEY='m17b-fixed-evidence',
        MMR_MEDIA_ROOTS=str(S/'frozen_v1/images'))


def evidence(fixture):
    allowed = {f.name for f in dataclasses.fields(SearchEvidence)}
    return [SearchEvidence(**{k:v for k,v in row.items() if k in allowed}) for row in fixture['evidence']]


def controller(provider, cap=256):
    class UnusedMiniCPM:
        base_url = 'm17b-no-native-reader'
    class UnusedSearchAgent:
        """No retrieval/client initialization is needed for a frozen reader replay."""
        def __getattr__(self, name):
            raise AssertionError('Frozen-evidence replay attempted retrieval: '+name)
    ctrl = ProductionMultimodalController(model_gateway=ModelGateway(provider=provider),minicpm_client=UnusedMiniCPM(),
        search_agent=UnusedSearchAgent(),max_evidence_segments=5,max_image_pages=5,max_generation_tokens=cap,max_model_calls=1,default_deadline_seconds=120)
    ctrl.citation_labels = False  # both contract arms must be given identical evidence, named by canonical ID
    return ctrl


def signature(payload):
    images=[]; texts=[]
    for msg in payload['messages']:
        for part in msg['content']:
            if part['type']=='text': texts.append(part['text'])
            elif part['type']=='image_url':
                uri=part['image_url']['url'];assert uri.startswith('data:image/')
                images.append(hashlib.sha256(base64.b64decode(uri.split(',',1)[1],validate=True)).hexdigest())
            else:raise AssertionError('Unexpected media part')
    assert len(texts)==1 and len(images)<=5
    prompt=texts[0];end=prompt.rfind('</EVIDENCE>')+len('</EVIDENCE>')
    assert end>=len('</EVIDENCE>')
    return {'payload_sha256':digest(payload),'prompt_sha256':digest(prompt), 'evidence_prefix_sha256':digest(prompt[:end]),
            'contract_suffix_sha256':digest(prompt[end:]),'image_sha256':images,
            'model':payload['model'],'max_tokens':payload['max_tokens'],'temperature':payload['temperature'],
            'structured':bool(payload.get('response_format')),'response_format_sha256':digest(payload.get('response_format'))}


def check_pair(a,b):
    for k in ['evidence_prefix_sha256','image_sha256','model','max_tokens','temperature']:
        if a[k]!=b[k]:raise AssertionError('Evidence/settings parity failure: '+k)
    assert not a['structured'] and b['structured']
    assert a['contract_suffix_sha256']!=b['contract_suffix_sha256']


class CaptureProvider(VLLMProvider):
    """Use the production serializer with an in-memory, gold-free response."""
    def __init__(self):
        super().__init__(generation_url='http://127.0.0.1:1',max_retries=0,resend_on_500=False)
        self.payloads=[]

    def _post_with_retry(self,url,payload,request_id,timeout=None):
        self.payloads.append(payload)
        allowed=re.findall(r'citation_id: \[([^\]]+)\]',payload['messages'][0]['content'][-1]['text'])
        if payload.get('response_format'):
            text=json.dumps({'answer':'diagnostic probe','status':'answered','citations':allowed[:1]})
        else:text='diagnostic probe ['+allowed[0]+']'
        response_body={'model':MODEL,'id':'offline-fake','choices':[{'message':{'content':text},'finish_reason':'stop'}],
                       'usage':{'prompt_tokens':1,'completion_tokens':1}}
        class Response:
            status_code=200
            content=json.dumps(response_body).encode('utf-8')
            def json(self):return response_body
        return Response()


def invoke(fixture,arm,provider,cap):
    environment(arm);ev=evidence(fixture);ctrl=controller(provider,cap)
    ledger=DispatchLedger('m17b_'+fixture['case_id']+'_'+arm,total_budget=1,deadline_at=time.monotonic()+120)
    observed={};started=time.perf_counter()
    internal,meta=ctrl._generate_answer(fixture['question'],ProductionRoute.QWEN_TEXT if fixture['family']=='hotpot' else ProductionRoute.QWEN_IMAGE,
        ev,120,dispatch_ledger=ledger,execution_observation=observed)
    supported,verified,reason,cleaned=ctrl._verify_answer(internal,evidence_citations(ev),ev)
    # Same release order as execute(): verifier cleanup, decline/withhold, canonical release.
    declined=ctrl.honor_model_abstention and declines_to_answer(cleaned)
    released=bool(supported and not declined)
    typed=meta.get('typed_contract') or {}
    public=release_public_answer(cleaned,typed,meta.get('_canonical_answer_for_release')) if released else ''
    return {'case_id':fixture['case_id'],'family':fixture['family'],'arm':arm,'public_answer':public,
            'internal_answer':internal,'canonical_answer':meta.get('_canonical_answer_for_release'),
            'canonical_genuinely_present':isinstance(meta.get('_canonical_answer_for_release'),str),
            'abstained':not released,'declined':bool(declined),'citation_reason':reason,
            'verified_citations':[c.candidate_id for c in verified],'typed_contract':typed,
            'selected':evidence_hashes(ev),'reader':safe_reader_metadata(meta,ledger),'execution':observed,
            'reader_boundary_elapsed_ms':1000*(time.perf_counter()-started),'ledger':ledger.snapshot()}


def prepare():
    assert not (DATA/'plan.json').exists(),'Plan already frozen'
    fixtures=read(DATA/'fixtures.json');inventory=read(OUT/'fixture_inventory.json')
    assert filehash(DATA/'fixtures.json')==inventory['fixture_sha256']
    expected={};caps={};payload_total=0;images={}
    for f in fixtures:
        ev=evidence(f);probe=CaptureProvider();ctrl=controller(probe)
        cap=ctrl._answer_tokens('grounded',[e.citation_token for e in ev]);caps[f['case_id']]=cap
        pair={}
        for arm in ARMS:
            p=CaptureProvider();r=invoke(f,arm,p,cap)
            assert len(p.payloads)==1 and r['ledger']['physical_dispatch_count']==1
            sig=signature(p.payloads[0]);assert sig['max_tokens']==cap and sig['temperature']==0 and sig['model']==MODEL
            expected[f['case_id']+'_'+arm]=sig;pair[arm]=sig;payload_total+=len(sig['image_sha256'])
        check_pair(pair['legacy'],pair['typed'])
        expected_images=[]
        for e in ev:
            if e.image_path:
                path=Path(e.image_path).resolve(strict=True)
                assert path.is_relative_to((S/'frozen_v1/images').resolve())
                h=filehash(path);assert h==(e.metadata or {})['source_hash_sha256']
                images[str(path)]=h;expected_images.append(h)
        assert expected_images==pair['legacy']['image_sha256']
    plan={'base_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
          'fixture_sha256':filehash(DATA/'fixtures.json'),'code_sha256':{p:filehash(REPO/p) for p in CODE},
          'runner_sha256':filehash(__file__),'offline_tool_sha256':filehash(REPO/'research/experiments/m17b_contract_offline.py'),
          'model':MODEL,'revision':REVISION,'cases':60,'canary_cases':4,'intended_qwen_generations':120,
          'physical_post_ceiling':120,'embedding':0,'reranker':0,'minicpm':0,'qdrant':0,'gateway_http':0,
          'max_concurrent_inferences':1,'request_deadline_s':120,'workload_deadline_s':1800,'automatic_retries':0,'resends':0,
          'packaging':'Existing M16-O cap-5 enabled identically; E0_CURRENT; five blocks/five images; binding and canonicalizer disabled',
          'generation_ceiling_per_case':caps,'native_attachment_ceiling':payload_total,'authorized_images':images,
          'reader_expected':expected,'candidate_pool_policy':'No new retrieval. Same frozen historical snapshot reference and selected blocks in both arms.',
          'transport':'Direct isolated production-reader harness, not full HTTP gateway; boundary timings exclude retrieval/admission.',
          'runtime_environment_keys':['MMR_READER_TYPED_CONTRACT','MMR_READER_ANSWER_CONTRACT','MMR_M16O_NATIVE_EVIDENCE_PACKAGING','MMR_M16O_NATIVE_IMAGE_CAP'],
          'canary_pass_required_before_remainder':True}
    write(DATA/'plan.json',plan,True);write(OUT/'plan.json',plan)
    print(json.dumps({'frozen_cases':60,'generations':120,'attachments':payload_total,'generation_caps':sorted(set(caps.values())),'offline_payload_parity_pairs':60}))


class LiveProvider(VLLMProvider):
    def __init__(self,f,arm,plan):
        super().__init__(generation_url='http://127.0.0.1:8003',timeout_sec=120,max_retries=0,resend_on_500=False)
        self.f=f;self.arm=arm;self.plan=plan;self.posts=0;self.wire=None;self.response=None

    def _post_with_retry(self,url,payload,request_id,timeout=None):
        import requests
        assert self.posts==0,'One physical POST per logical reader call'
        self.wire=signature(payload)
        assert self.wire==self.plan['reader_expected'][self.f['case_id']+'_'+self.arm], 'Actual payload differs from frozen offline construction'
        assert url=='http://127.0.0.1:8003/v1/chat/completions'
        self.posts+=1
        key=self.f['case_id']+'_'+self.arm
        write(DATA/'wire'/f'{key}_intent.json',{'request_id':request_id,'signature':self.wire,'forward_started':True},True)
        # No redirects, no retries, no fallback; production serialization/parser retained.
        response=requests.post(url,json=payload,headers={'X-Request-ID':request_id},timeout=120,allow_redirects=False)
        self.response=response.json()
        write(DATA/'wire'/f'{key}_response.json',{'http':response.status_code,'body':self.response},True)
        write(DATA/'prompts'/f'{key}.json',{'prompt':payload['messages'][0]['content'][-1]['text']},True)
        assert response.status_code==200,'Stop on provider failure, never resend'
        return response


def run(phase):
    import httpx
    plan=read(DATA/'plan.json');fixtures=read(DATA/'fixtures.json')
    assert plan['runner_sha256']==filehash(__file__)
    assert plan['fixture_sha256']==filehash(DATA/'fixtures.json')
    assert all(filehash(REPO/p)==h for p,h in plan['code_sha256'].items())
    assert all(filehash(p)==h for p,h in plan['authorized_images'].items())
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['base_head']
    if phase=='remainder':assert read(OUT/'canary.json')['passed'] is True
    selected=fixtures[:4] if phase=='canary' else fixtures[4:]
    with httpx.Client(timeout=10) as c:
        h=c.get('http://127.0.0.1:8003/health');h.raise_for_status()
        d=c.get('http://127.0.0.1:8003/v1/models');d.raise_for_status();models=d.json()
        assert any(m['id']==MODEL and Path(m.get('root','')).name==REVISION for m in models['data'])
    write(OUT/(phase+'_runtime.json'),{'pid':os.getpid(),'head':plan['base_head'],'code_sha256':plan['code_sha256'],
        'loaded_tool_sha256':filehash(__file__),'models':models,'health':h.status_code})
    t0=time.monotonic()
    for index,f in enumerate(selected):
        pair={}
        order=ARMS if (index+(0 if phase=='canary' else 4))%2==0 else list(reversed(ARMS))
        for arm in order:
            key=f['case_id']+'_'+arm;path=DATA/'cases'/f'{key}.json'
            assert not path.exists(),'Started/completed requests cannot be resent'
            assert len(list((DATA/'cases').glob('*.json'))) <120
            assert time.monotonic()-t0<plan['workload_deadline_s']
            write(path,{'state':'started','case_id':f['case_id'],'arm':arm,'fixture_sha256':plan['fixture_sha256']},True)
            provider=LiveProvider(f,arm,plan)
            try:
                r=invoke(f,arm,provider,plan['generation_ceiling_per_case'][f['case_id']])
                r.update(state='completed',wire=provider.wire,physical_posts=provider.posts,provider_response=provider.response)
                assert provider.posts==r['ledger']['physical_dispatch_count']==1
                assert r['reader']['reader_dispatches'][0]['provider_call_count']==1
                assert r['typed_contract'].get('enabled') is (arm=='typed')
                write(path,r,True);pair[arm]=r
            except BaseException as exc:
                write(path,{'state':'unresolved','case_id':f['case_id'],'arm':arm,'error':type(exc).__name__+': '+str(exc),
                            'physical_posts':provider.posts,'wire':provider.wire},True)
                raise
        check_pair(pair['legacy']['wire'],pair['typed']['wire'])
        assert pair['legacy']['selected']==pair['typed']['selected']
        for arm in ARMS:
            assert set(pair[arm]['verified_citations']) <= {e['candidate_id'] for e in f['evidence']}
        write(OUT/'pairs'/f"{f['case_id']}.json",{'case_id':f['case_id'],'family':f['family'],'passed':True,
            'same_selected':True,'same_evidence_prefix':True,'same_images_and_order':True,'same_generation_settings':True,
            'calls':2,'legacy':pair['legacy']['wire'],'typed':pair['typed']['wire']})
        print(json.dumps({'phase':phase,'pair_completed':index+1,'family':f['family'],'case_id':f['case_id']}),flush=True)
    if phase=='canary':write(OUT/'canary.json',{'passed':True,'pairs':4,'physical_qwen_posts':8,'no_resends':True,'exact_payload_parity':True})


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','canary','remainder']);a=p.parse_args()
    prepare() if a.phase=='prepare' else run(a.phase)
