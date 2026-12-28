"""Offline transport/error/scope tests. Every provider here is local or injected."""
import asyncio
import base64
import gzip
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
import threading
import time

import httpx
import pytest
from PIL import Image

from research.experiments.post_m16_corpus_transport import CorpusObserver, point_summary, sha
from src.gateway.native_audio import NativeAudioRetriever
from src.gateway.production_controller import ProductionMultimodalController
from src.search.corpus_registry import CorpusScopeError
from src.search.retrieval_errors import RetrievalUnavailableError


@pytest.mark.parametrize('encoding,body,status,observed', [
    ('identity', b'{"result":{"points":[]}}', 200, 'RECORDED'),
    ('gzip', gzip.compress(b'{"result":{"points":[]}}'), 200, 'RECORDED'),
    ('br', b'opaque-body', 200, 'UNAVAILABLE'),
    ('identity', b'not-json', 200, 'UNAVAILABLE'),
    ('gzip', b'not-gzip', 200, 'UNAVAILABLE'),
    ('identity', b'{"status":"backend_failed"}', 500, 'RECORDED'),
])
def test_observer_preserves_exact_response_and_query(encoding, body, status, observed):
    received=[]
    class Backend(BaseHTTPRequestHandler):
        def log_message(self,*a): pass
        def do_POST(self):
            received.append((self.path,self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Encoding',encoding)
            self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
    server=ThreadingHTTPServer(('127.0.0.1',0),Backend)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    proxy=CorpusObserver('qdrant',0,('127.0.0.1',server.server_port),1,read_only=True).start()
    request=b'{"query":[0.2],"filter":{"must":[]},"limit":2}'
    path='/collections/authorized/points/query?timeout=3'
    try:
        with httpx.Client() as c:
            with c.stream('POST',f'http://127.0.0.1:{proxy.port}'+path,content=request) as r:
                actual=b''.join(r.iter_raw())
                assert r.status_code==status
                assert r.headers['content-encoding']==encoding
                assert r.headers.get_list('content-length')==[str(len(body))]
        assert actual==body and received==[(path,request)]
        assert proxy.audits[0]['response_observation_status']==observed
        assert proxy.audits[0]['response_sha256']==sha(body)
    finally:
        proxy.stop();server.shutdown();server.server_close()


def test_observer_inspection_and_disk_errors_do_not_replace_success(monkeypatch):
    from bench.omni_pilot import PilotProxy
    body=gzip.compress(b'{"result":{"points":[]}}');headers={'Content-Encoding':'gzip'}
    monkeypatch.setattr(PilotProxy,'_forward',lambda *a:(200,body,headers))
    def fail(*a):raise RuntimeError('telemetry unavailable')
    monkeypatch.setattr('research.experiments.post_m16_corpus_transport.point_summary',fail)
    proxy=CorpusObserver('qdrant',0,None,1,on_record=fail)
    got=proxy._forward('POST',SimpleNamespace(path='/collections/safe/points/query'),b'{}')
    assert got==(200,body,headers)
    assert proxy.audits[0]['response_observation_status']=='UNAVAILABLE'
    assert proxy.audits[0]['recording_error']=='RuntimeError'


def test_genuine_upstream_timeout_is_transport_error_not_empty(monkeypatch):
    from bench.omni_pilot import PilotProxy
    def fail(*a):raise TimeoutError('backend stalled')
    monkeypatch.setattr(PilotProxy,'_forward',fail)
    proxy=CorpusObserver('qdrant',0,None,1)
    with pytest.raises(TimeoutError):proxy._forward('POST',SimpleNamespace(path='/collections/safe/points/query'),b'{}')
    assert proxy.audits[0]['transport_error']=='TimeoutError'
    assert 'points' not in proxy.audits[0]


def test_observer_never_reads_media_outside_authorized_roots(tmp_path,monkeypatch):
    approved=tmp_path/'approved';approved.mkdir()
    outside=tmp_path/'secret.png';outside.write_bytes(b'private')
    def fail(*a):pytest.fail('unauthorized source was read')
    monkeypatch.setattr('research.experiments.post_m16_corpus_transport.sha',fail)
    rows=point_summary({'id':1,'payload':{'image_path':str(outside)}},[approved])
    assert rows[0]['media'][0]['authorized'] is False
    assert rows[0]['media'][0]['sha256'] is None


def test_reranker_observation_omits_echoed_source_and_media():
    from research.experiments.post_m16_corpus_transport import reranker_summary
    value={'model':'pinned','results':[{'index':0,'relevance_score':.8,'document':{'text':'sensitive','multi_modal':'data:image/png;base64,secret'}}]}
    assert reranker_summary(value)=={'model':'pinned','results':[{'index':0,'relevance_score':.8}]}


def test_native_reranker_pixels_match_frozen_file_and_reject_unknown(monkeypatch,tmp_path):
    from bench.omni_pilot import PilotProxy
    im=io.BytesIO();Image.new('RGB',(8,8),'white').save(im,format='PNG');raw=im.getvalue()
    path=tmp_path/'source.png';path.write_bytes(raw)
    payload=json.dumps({'messages':[{'content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(raw).decode()}}]}]}).encode()
    calls=[]
    monkeypatch.setattr(PilotProxy,'_forward',lambda *a:(calls.append(a) or (200,b'{"scores":[0.9]}',{})))
    p=CorpusObserver('reranker',0,None,1,allowed_images={sha(raw):str(path)})
    p._forward('POST',SimpleNamespace(path='/v1/chat/completions'),payload)
    assert len(calls)==1 and p.audits[0]['native_images'][0]['sha256']==sha(path.read_bytes())
    p.allowed_images={}
    with pytest.raises(AssertionError,match='outside'):p._forward('POST',SimpleNamespace(path='/v1/chat/completions'),payload)
    assert len(calls)==1


def bare():
    ctrl=object.__new__(ProductionMultimodalController)
    ctrl.corpus_registry=SimpleNamespace(resolve=lambda scope:SimpleNamespace(
        modality='audio',collection_name='isolated',serving_role='prototype_ingested_corpus',
        dense_vector_name='audio_native',dense_dim=512,
        dense_model=NativeAudioRetriever.MODEL_ID,dense_revision=NativeAudioRetriever.MODEL_REVISION,
    ))
    ctrl.native_audio=SimpleNamespace(collection='isolated')
    ctrl._embed_query=lambda *a,**k:[0.1]
    return ctrl


@pytest.mark.parametrize('error',[RuntimeError('Qdrant 500'),TimeoutError('timed out')])
def test_successful_empty_is_not_backend_failure(error):
    ctrl=bare();ctrl._query_qdrant=lambda *a,**k:[]
    assert ctrl._retrieve_qdrant_media('q','authorized','video')==[]
    def fail(*a,**k):raise error
    ctrl._query_qdrant=fail
    with pytest.raises(RetrievalUnavailableError) as e:ctrl._retrieve_qdrant_media('q','authorized','video')
    assert e.value.timed_out==isinstance(error,TimeoutError)


@pytest.mark.parametrize('filtered',[False,True])
def test_explicit_audio_scope_never_falls_back_on_failure_or_filters(filtered):
    ctrl=bare()
    def fail(*a,**k):raise RuntimeError('native transport failed')
    ctrl.native_audio.search_text=fail
    ctrl._retrieve_qdrant_media=lambda *a,**k:pytest.fail('cross-scope fallback')
    with pytest.raises(CorpusScopeError if filtered else RetrievalUnavailableError):
        ctrl._retrieve_media_audio_channel('caption',corpus_scope='isolated',filters={'source_id':'s'} if filtered else None)


def test_legacy_unscoped_fallback_remains_explicitly_reported_and_filters_preserved():
    ctrl=bare()
    def fail(*a,**k):raise RuntimeError('native unavailable')
    ctrl.native_audio.search_text=fail
    calls=[]
    ctrl._retrieve_qdrant_media=lambda *a,**k:(calls.append((a,k)) or [])
    info={};assert ctrl._retrieve_media_audio_channel('caption',retrieval_info=info)==[]
    assert info['fallbacks']==['LEGACY_AUDIO_SCOPE_FALLBACK:p28f_audio']
    assert calls[0][0][1]=='p28f_audio'
    info={};ctrl._retrieve_media_audio_channel('caption',filters={'source_id':'s'},retrieval_info=info)
    assert calls[-1][1]['filters']=={'source_id':'s'}
    assert info['fallbacks']==['LEGACY_AUDIO_FILTERED_SCOPE:p28f_audio']


def test_failed_filtered_legacy_audio_dispatches_once():
    ctrl=bare();calls=[]
    def fail(*a,**k):calls.append(a);raise RetrievalUnavailableError('Qdrant','p28f_audio')
    ctrl._retrieve_qdrant_media=fail
    with pytest.raises(RetrievalUnavailableError):ctrl._retrieve_media_audio_channel('q',filters={'source_id':'s'})
    assert len(calls)==1


def test_multimodal_plan_propagates_typed_failure_and_selected_audio_scope():
    ctrl=bare();seen=[]
    def fail(*a,**k):seen.append(k);raise RetrievalUnavailableError('Qdrant','isolated')
    ctrl._retrieve_media_audio_channel=fail
    plan={'retrieval_channels':['audio'],'scopes':{'audio':'isolated'},'per_channel_k':5}
    with pytest.raises(RetrievalUnavailableError):ctrl._retrieve_multimodal_plan('q',plan,None,10)
    assert len(seen)==1 and seen[0]['corpus_scope']=='isolated'


@pytest.mark.parametrize('native',[False,True])
@pytest.mark.parametrize('timeout',[False,True])
def test_qdrant_query_failure_is_typed_for_document_video_and_native_audio(native,timeout):
    from src.gateway.native_audio import NativeAudioRetriever
    def fail(**kwargs):raise TimeoutError('service') if timeout else RuntimeError('HTTP 500')
    if native:
        ctrl=object.__new__(NativeAudioRetriever);ctrl.collection='isolated';ctrl._client=SimpleNamespace(query_points=fail)
        call=lambda:ctrl._query([.1],2)
    else:
        ctrl=bare();ctrl.document_search_engine=SimpleNamespace(client=SimpleNamespace(query_points=fail),_build_filter=lambda f:None)
        call=lambda:ctrl._query_qdrant('isolated',[.1],'dense',2,None,'visual')
    with pytest.raises(RetrievalUnavailableError) as e:call()
    assert e.value.dependency=='Qdrant' and e.value.timed_out==timeout


@pytest.mark.parametrize('allow',[False,True])
def test_document_fallback_requires_existing_scope_permission_and_cannot_hide_both_failures(allow):
    from src.search.corpus_registry import CorpusRegistry
    ctrl=bare();registry=CorpusRegistry.from_default()
    spec=registry.resolve(None if allow else 'nfcorpus_dev_p30c')
    ctrl.corpus_registry=SimpleNamespace(resolve=lambda s:spec)
    ctrl.max_retrieval_candidates=5
    def fail(*a,**k):raise RetrievalUnavailableError('Qdrant',spec.collection_name)
    ctrl._embed_query=fail;fallbacks=[]
    def fallback(**kwargs):fallbacks.append(kwargs);raise RuntimeError('fallback also failed')
    ctrl.document_search_engine=SimpleNamespace(search_hybrid=fallback)
    with pytest.raises(RetrievalUnavailableError):ctrl._retrieve_document_candidates('q',None,None,top_k=2)
    assert len(fallbacks)==int(allow)


@pytest.mark.parametrize('family',['search','omni'])
@pytest.mark.parametrize('timeout',[False,True])
def test_actual_routes_release_failure_as_503_or_504_and_zero_reader_calls(monkeypatch,family,timeout):
    from fastapi.testclient import TestClient
    from api.omni_app import create_app
    from api.routes.omni import LiveExecutor
    from api.routes.search import router
    from api.dependencies import get_search_agent
    from api.admission import global_admission_controller
    counts={'retrieval':0,'reader':0}
    class Controller:
        def execute(self,**kwargs):
            counts['retrieval']+=1
            raise RetrievalUnavailableError('Qdrant','isolated',timed_out=timeout)
        def run(self,**kwargs):return self.execute(**kwargs)
    ctrl=Controller();global_admission_controller.reset()
    app=create_app(executors={'live':LiveExecutor(lambda:ctrl)},load_env=False)
    app.include_router(router);app.dependency_overrides[get_search_agent]=lambda:ctrl
    with TestClient(app) as client:r=client.post('/v1/'+('search' if family=='search' else 'omni/ask'),json={'query':'consumed question'})
    assert r.status_code==(504 if timeout else 503),r.text
    assert r.json()['error_code']==('DEPENDENCY_TIMEOUT' if timeout else 'DEPENDENCY_UNAVAILABLE')
    details=r.json()['details']
    if family=='omni':details=details['backend_details']
    assert details['retrieval_status']=='FAILED'
    assert counts=={'retrieval':1,'reader':0}
    assert global_admission_controller.backend_executions_active==0
