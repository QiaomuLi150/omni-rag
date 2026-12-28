import base64
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from src.gateway.base import GenerationResult, ModelUnavailableError, encode_image_to_data_uri
from src.gateway.native_media_integrity import MediaIntegrityError, preflight, payload_identity, verify_wire
from src.gateway.production_controller import ProductionMultimodalController
from src.gateway.reader_accounting import public_usage


@pytest.fixture(autouse=True)
def _approve_fixture_media(monkeypatch, tmp_path):
    # Server media is read only from folders the operator names; these tests keep theirs in tmp_path.
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))


@pytest.fixture
def corpus(tmp_path):
    root=tmp_path/'images';root.mkdir();path=root/'one.jpg'
    Image.new('RGB',(4,3),'blue').save(path,format='PNG')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    row={'item_id':'image:one','source_id':'one','modality':'IMAGE','image_path':str(path),'source_hash_sha256':sha}
    manifest=tmp_path/'manifest.jsonl';manifest.write_text(json.dumps(row)+'\n')
    kwargs=dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        corpus_roots=[str(root)],configured_roots=[str(root)],intended_image_ids=['image:one'],
        authorized_source_ids=['image:one'],acl_scope='eval:test',authorized_acl_scopes=['eval:test'],
        native_reranker=True,native_reader=True,rerank_mode='all',reader_enabled=True,
        image_cap=5,maximum_images_per_request=5,model_pins={'http://model:8003':('reader','abc')},
        model_identities={'http://model:8003':{'data':[{'id':'reader','root':'/snapshots/abc'}]}},
        capabilities={'visual_embeddings':True,'reranker_native_images':True,'reader_native_images':True})
    return manifest,kwargs,path


def test_three_explicit_modes_and_correct_content_type(corpus):
    manifest,kw,path=corpus
    for rr,reader in [(False,False),(True,False),(False,True),(True,True)]:
        gate=preflight(manifest,**dict(kw,native_reranker=rr,native_reader=reader,rerank_mode='all' if rr else 'none'))
        assert gate['modes']['native_reranker']==rr
    # Filename is deliberately wrong; actual PNG bytes must be labeled PNG.
    uri=encode_image_to_data_uri(path)
    assert uri.startswith('data:image/png;base64,')
    observed=payload_identity({'messages':[{'content':[{'type':'image_url','image_url':{'url':uri}}]}]})
    assert verify_wire(['image:one'],observed,gate)['attachment_count']==1
    with pytest.raises(MediaIntegrityError,match='missing_or_reordered'):
        verify_wire(['image:one'],{'images':[]},gate)
    with pytest.raises(MediaIntegrityError,match='content_type'):
        payload_identity({'x':{'type':'image_url','image_url':{'url':uri.replace('image/png','image/jpeg')}}})


@pytest.mark.parametrize('changes,reason',[
    ({'manifest_sha256':'bad'},'manifest_hash'),
    ({'rerank_mode':'none'},'reranker_not_all'),
    ({'rerank_mode':'leaders'},'reranker_not_all'),
    ({'reader_enabled':False},'reader_disabled'),
    ({'maximum_images_per_request':6},'capacity'),
    ({'authorized_source_ids':[]},'unauthorized_source'),
    ({'authorized_acl_scopes':[]},'unauthorized_acl'),
    ({'model_identities':{}},'model_pin'),
    ({'model_pins':{}},'model_pins_undeclared'),
    ({'capabilities':{'visual_embeddings':True}},'capability'),
])
def test_declared_native_requirements_fail_closed(corpus,changes,reason):
    manifest,kw,_=corpus
    with pytest.raises(MediaIntegrityError,match=reason):preflight(manifest,**dict(kw,**changes))


def test_roots_cannot_expand_and_symlink_traversal_hash_corruption_fail(corpus,tmp_path):
    manifest,kw,path=corpus
    with pytest.raises(MediaIntegrityError,match='root_expansion'):
        preflight(manifest,**dict(kw,configured_roots=[str(tmp_path)]))
    original=path.read_bytes();outside=tmp_path/'outside.png';outside.write_bytes(original)
    path.unlink();path.symlink_to(outside)
    with pytest.raises(MediaIntegrityError,match='unauthorized_resolved'):
        preflight(manifest,**kw)
    path.unlink()
    with pytest.raises(MediaIntegrityError,match='missing_media'):preflight(manifest,**kw)
    path.write_bytes(b'not an image')
    with pytest.raises(MediaIntegrityError,match='undecodable'):preflight(manifest,**kw)
    Image.new('RGB',(4,3),'red').save(path,format='PNG')
    with pytest.raises(MediaIntegrityError,match='image_hash'):preflight(manifest,**kw)
    path.write_bytes(original)
    row=json.loads(manifest.read_text());row['image_path']=str(path.parent/'..'/'images'/path.name)
    manifest.write_text(json.dumps(row)+'\n');kw['manifest_sha256']=hashlib.sha256(manifest.read_bytes()).hexdigest()
    with pytest.raises(MediaIntegrityError,match='path_traversal'):preflight(manifest,**kw)


class Reader:
    def __init__(self,mode):self.mode=mode;self.calls=[]
    def generate(self,**kw):
        self.calls.append(kw)
        if self.mode=='transport':raise ModelUnavailableError('local fake transport failure')
        schema=kw['response_format']['json_schema']['schema']
        cid=schema['properties']['citations']['items']['enum'][0]
        text=json.dumps({'answer':'blue','citations':[cid],'status':'answered'})
        if self.mode in ['length','invalid']:text='not valid JSON'
        return GenerationResult(text,'fake-reader','fake','length' if self.mode=='length' else 'stop',
            123,kw['max_tokens'] if self.mode=='length' else 12,1.0,'fake-id',provider_status=200,
            usage_available=self.mode!='missing_usage')


@pytest.mark.parametrize('mode',['success','length','transport','invalid','missing_usage'])
def test_full_controller_failure_accounting_without_shared_services(monkeypatch,mode):
    monkeypatch.setenv('MMR_READER_TYPED_CONTRACT','typed_answer_citations_v1')
    monkeypatch.setenv('MMR_READER_ANSWER_CONTRACT','concise_v1')
    monkeypatch.setenv('MMR_EVAL_MAX_MODEL_CALLS','1')
    monkeypatch.delenv('MMR_READER_FINGERPRINT_KEY',raising=False)
    monkeypatch.setenv('MMR_READER_OBSERVABILITY','0')
    reader=Reader(mode)
    c=ProductionMultimodalController(model_gateway=reader,minicpm_client=SimpleNamespace(),max_generation_tokens=256)
    response=c.execute(query='What color is the sky?',source_context={'text':'The sky is blue.'})
    t=response.metrics
    assert len(reader.calls)==1
    assert t['inference_dispatches']['physical_dispatch_count']==1
    assert public_usage(t,response.metrics)['model_calls']==1
    accounting = public_usage(t,response.metrics)['inference_accounting']
    assert accounting['reader_dispatch_attempts'] == 1
    assert accounting['reader_invocations_started'] == 1
    assert accounting['provider_attempts_adapter_reported'] == (None if mode == 'transport' else 1)
    assert accounting['per_http_attempt_receipts'] == 'NOT_RETAINED'
    obs=t['reader_execution']
    assert obs['selected_evidence_ids']
    assert obs['dispatches'][0]['dispatch_started']
    if mode=='length':
        assert response.status.value=='TOOL_FAILURE'
        assert obs['completion_length_exhausted'] and obs['repair_requested'] and obs['repair_denied']
        assert obs['dispatches'][-1]['fence_reason']=='REQUEST_BUDGET_EXHAUSTED'
        assert obs['dispatches'][-1]['provider_call_count']==0
        assert t['tokens']['input_tokens']==123
        # Exercise the public route's real formatting contract with local fakes.
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api.routes import search
        app=FastAPI();app.include_router(search.router)
        app.dependency_overrides[search.get_search_agent]=lambda:object()
        monkeypatch.setattr(search,'_execute_agent_sync',lambda *args:response)
        with TestClient(app) as client:
            public=client.post('/v1/search',json={'query':'What color is the sky?'})
        assert public.status_code==200
        assert public.json()['status']=='TOOL_FAILURE'
        assert public.json()['usage']['model_calls']==1
        assert public.json()['usage']['input_tokens']==123
        assert public.json()['usage']['inference_accounting']['reader_dispatch_attempts']==1
        assert public.json()['usage']['inference_accounting']['reader_dispatches_returned']==1
    if mode in ['missing_usage','transport']:
        assert t['tokens']['input_tokens'] is None
        assert t['tokens']['usage_status']=='UNAVAILABLE'
    else:assert t['tokens']['usage_status']=='AVAILABLE'
    if mode=='invalid':assert t['typed_contract']['status']=='INVALID'
    if mode=='success':assert response.status.value=='ANSWERED'


def test_empty_query_is_a_zero_generation_fake_provider_control(monkeypatch):
    class NoDispatchProvider:
        def __init__(self):
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            raise AssertionError('empty query must not dispatch a provider')

    provider = NoDispatchProvider()
    from src.gateway import production_controller as controller_module
    monkeypatch.setattr("src.gateway.controller_retrieval.PersistentSearchEngine", lambda **_kwargs: object())
    monkeypatch.setattr(controller_module, 'HierarchicalRouter', lambda **_kwargs: None)
    controller = ProductionMultimodalController(
        model_gateway=provider,
        minicpm_client=SimpleNamespace(),
        max_generation_tokens=256,
    )
    response = controller.execute(query='   ')

    assert provider.calls == 0
    usage = public_usage(response.metrics, response.metrics)
    assert usage['model_calls'] == 0
    assert usage['model_calls_scope'] == 'reader_dispatch_attempts'
    assert usage['inference_accounting']['reader_dispatch_attempts'] == 0
    assert usage['inference_accounting']['reader_invocations_started'] == 0
    assert usage['inference_accounting']['provider_attempts_adapter_reported'] == 0
    assert usage['inference_accounting']['provider_attempts_exact'] is True
    assert usage['inference_accounting']['provider_attempts_status'] == 'NOT_DISPATCHED'

    # Exercise the actual route and controller on a retrieval-only request.
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.routes import search
    app = FastAPI()
    app.include_router(search.router)
    app.dependency_overrides[search.get_search_agent] = lambda: object()
    monkeypatch.setattr(
        search,
        '_execute_agent_sync',
        lambda _agent, request, *_args: controller.execute(
            query=request.query,
            source_context=request.source_context,
            retrieval_only=request.retrieval_only,
        ),
    )
    with TestClient(app) as client:
        public = client.post('/v1/search', json={
            'query': 'What color is the sky?',
            'source_context': {'text': 'The sky is blue.'},
            'retrieval_only': True,
        })
    assert public.status_code == 200
    assert public.json()['usage']['model_calls'] == 0
    assert public.json()['usage']['model_calls_scope'] == 'reader_dispatch_attempts'
    assert public.json()['usage']['inference_accounting']['provider_attempts_status'] == 'NOT_DISPATCHED'
    assert provider.calls == 0


def test_missing_file_never_reaches_provider_http(monkeypatch,tmp_path):
    from src.gateway.vllm_provider import VLLMProvider
    provider=VLLMProvider(max_retries=0,resend_on_500=False)
    monkeypatch.setattr(provider,'_post_with_retry',lambda *a,**k:pytest.fail('missing image must not dispatch HTTP'))
    with pytest.raises(FileNotFoundError):provider.generate('question',media=[str(tmp_path/'missing.png')])


def test_provider_status_missing_usage_and_explicit_resend_counts(monkeypatch):
    import requests
    from src.gateway.vllm_provider import VLLMProvider
    provider=VLLMProvider(max_retries=0,resend_on_500=True)
    def response(status,payload):
        r=requests.Response();r.status_code=status;r._content=json.dumps(payload).encode();return r
    responses=iter([response(500,{}),response(200,{'choices':[{'message':{'content':'answer'}}]})])
    monkeypatch.setattr(provider,'_post_with_retry',lambda *args:next(responses))
    result=provider.generate('q',media=[b'fake'])
    assert result.provider_status==200 and result.provider_call_count==2
    assert result.provider_call_count_exact and result.usage_available is False
    monkeypatch.setattr(provider,'_post_with_retry',lambda *args:response(503,{}))
    with pytest.raises(ModelUnavailableError) as error:provider.generate('q')
    assert error.value.provider_status==503 and error.value.provider_call_count==1


def test_native_failure_retains_ids_and_keyed_media_identity(monkeypatch,corpus):
    from src.agent.schemas import SearchEvidence
    from src.gateway.production_controller import ProductionRoute
    from src.gateway.dispatch_fence import DispatchLedger, DispatchFenceError
    _,_,path=corpus
    monkeypatch.setenv('MMR_READER_TYPED_CONTRACT','typed_answer_citations_v1')
    monkeypatch.setenv('MMR_READER_ANSWER_CONTRACT','concise_v1')
    monkeypatch.setenv('MMR_READER_FINGERPRINT_KEY','test-only-key')
    monkeypatch.setenv('MMR_M16O_NATIVE_EVIDENCE_PACKAGING','1')
    reader=Reader('length')
    c=ProductionMultimodalController.__new__(ProductionMultimodalController)
    c.gateway=reader;c.max_model_calls=1;c.max_image_pages=5;c.max_generation_tokens=256
    c.calculation_prompt='never';obs={}
    evidence=[SearchEvidence('image:one','image:one','one','image','IMAGE',text='',image_path=str(path),citation_token='[image:one]')]
    with pytest.raises(DispatchFenceError):
        c._generate_answer('What color?',ProductionRoute.QWEN_IMAGE,evidence,30,
                           dispatch_ledger=DispatchLedger('native-failure',total_budget=1),execution_observation=obs)
    assert len(reader.calls)==1
    assert obs['native_evidence_packaging']['candidate_ids']==['image:one']
    assert obs['dispatches'][0]['media'][0]['hmac_sha256']
    assert 'prompt' not in obs['dispatches'][0]
    assert obs['dispatches'][0]['provider_status']==200
    assert obs['repair_denied']


def test_runtime_gates_reject_missing_native_before_provider_dispatch(monkeypatch,corpus,tmp_path):
    from src.gateway.native_media_integrity import guard_reader_media
    from src.agent.schemas import SearchEvidence
    from src.gateway.vllm_provider import VLLMProvider
    manifest,kw,path=corpus
    gate=preflight(manifest,**kw);gate_path=tmp_path/'gate.json';gate_path.write_text(json.dumps(gate))
    monkeypatch.setenv('MMR_NATIVE_MEDIA_GATE_FILE',str(gate_path))
    monkeypatch.setenv('MMR_MEDIA_ROOTS',str(path.parent))
    monkeypatch.setenv('MMR_CORPUS_MEDIA_CHECK','1')
    evidence=[SearchEvidence('image:one','image:one','one','image','IMAGE',image_path=str(path))]
    guard_reader_media(evidence,[str(path)])
    with pytest.raises(MediaIntegrityError,match='missing_or_reordered'):
        guard_reader_media(evidence,[])
    provider=VLLMProvider(max_retries=0,resend_on_500=False)
    monkeypatch.setattr(provider,'_post_with_retry',lambda *a,**k:pytest.fail('integrity refusal must precede HTTP'))
    with pytest.raises(MediaIntegrityError,match='missing_or_reordered'):
        provider.rerank('q',[{'id':'image:one','modality':'IMAGE','text':'metadata only'}])
    with pytest.raises(MediaIntegrityError,match='required_native_payload'):
        provider.generate('q',media=[])
    # Explicit retrieval/metadata-only mode needs no native files at runtime.
    path.unlink()
    metadata_gate=preflight(manifest,**dict(kw,native_reranker=False,native_reader=False,
                                         rerank_mode='none',intended_image_ids=[]))
    assert metadata_gate['images']=={}
