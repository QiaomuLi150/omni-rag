"""CPU-only orchestration tests through the real MiniCPM client dispatch boundary."""
import threading
from types import SimpleNamespace
import numpy as np
import pytest

import src.audio as audio
from src.minicpmo_client import MiniCPMOClient, MiniCPMOBackendError, MiniCPMOProviderResponse, in_flight
from src.gateway.minicpm_budget import MiniCPMRequestBudget, MiniCPMWorkloadQuota, budget_scope
from src.gateway.dispatch_fence import DispatchFenceError
from src.gateway.reader_accounting import public_usage
from src.omni.execution import ExecutionContext, ExecutionStopped
from tests.test_attachment_evidence import _controller, _mp4, _wav, FakeGateway


def stack(monkeypatch,tmp_path,windows=0,fail=None):
    monkeypatch.setenv('MMR_ASR_BACKEND','minicpm')
    calls=[]
    def send(self,base,endpoint,payload):
        calls.append((endpoint,payload))
        if fail is not None and len(calls)==fail:
            raise MiniCPMOBackendError('HTTP 500 test fault')
        return MiniCPMOProviderResponse({'text':'Observed answer [user_video]' if endpoint=='/generate_video' else 'Yes [user_audio]' if payload.get('audio_path') else 'speech'})
    monkeypatch.setattr(MiniCPMOClient,'_post_to',send)
    monkeypatch.setattr(audio,'probe_speech',lambda p:{'duration':20.,'speech_seconds':15. if windows else 0.})
    monkeypatch.setattr(audio,'_decode_audio',lambda p:np.zeros(max(1,windows)*16000,dtype=np.float32))
    monkeypatch.setattr(audio,'_speech_spans',lambda *a:[(i*16000,(i+1)*16000) for i in range(windows)])
    ctrl=_controller(tmp_path,minicpm=MiniCPMOClient(base_url='http://fake:1'))
    return ctrl,calls


@pytest.mark.parametrize('windows',[0,1,3])
def test_video_reserves_all_vad_windows_and_native_reader(monkeypatch,tmp_path,windows):
    ctrl,calls=stack(monkeypatch,tmp_path,windows)
    response=ctrl.execute('What happens?',video=_mp4(tmp_path),request_id='video')
    b=response.metrics['minicpm_request_budget']
    assert response.status.value=='ANSWERED'
    assert len(calls)==windows+1==b['planned']==b['reserved']==b['attempted']==b['completed']
    assert b['outstanding_reserved']==b['denied']==b['cancelled_reservations']==0
    assert [x[0] for x in calls]==['/generate_audio']*windows+['/generate_video']
    assert {e.candidate_id for e in response.evidence}>={'user_video'}


def test_audio_only_has_one_native_generation(monkeypatch,tmp_path):
    ctrl,calls=stack(monkeypatch,tmp_path)
    response=ctrl.execute('Is there liquid?',audio=_wav(tmp_path),request_id='audio')
    b=response.metrics['minicpm_request_budget']
    assert len(calls)==b['attempted']==b['completed']==1
    assert b['stages'][0]['kind']=='native_reader'
    assert b['stages'][0]['usage_status']=='UNAVAILABLE'
    rows = response.metrics.get('reader_execution', {}).get('dispatches') or response.metrics.get('reader_dispatches')
    assert len(rows) == 1
    assert rows[0]['provider_call_count_source'] == 'provider_adapter_counter'
    assert rows[0]['provider_call_count'] == 1 and rows[0]['provider_call_count_exact'] is True
    usage = public_usage(response.metrics, response.metrics)
    assert usage['inference_accounting']['reader_invocations_started'] == 1
    assert usage['inference_accounting']['provider_attempts_adapter_reported'] == 1
    assert usage['inference_accounting']['provider_attempts_exact'] is True
    assert usage['inference_accounting']['provider_attempts_status'] == 'EXACT_ADAPTER_COUNT'
    assert usage['minicpm_provider_calls'] == 1


def test_insufficient_request_budget_fails_before_any_partial_execution(monkeypatch,tmp_path):
    monkeypatch.setenv('MMR_MINICPM_REQUEST_CALL_BUDGET','3')
    ctrl,calls=stack(monkeypatch,tmp_path,3)
    response=ctrl.execute('What happens?',video=_mp4(tmp_path),request_id='insufficient')
    b=response.metrics['minicpm_request_budget']
    assert response.outcome.value=='FAILED' and not calls
    assert b['planned']==4 and b['attempted']==0 and b['denied']==3
    assert b['cancelled_reservations']==1 and b['outstanding_reserved']==0


@pytest.mark.parametrize('failed_call,attempted,completed',[(1,1,0),(4,4,3)])
def test_asr_or_video_failure_preserves_partial_cost_without_fallback(monkeypatch,tmp_path,failed_call,attempted,completed):
    ctrl,calls=stack(monkeypatch,tmp_path,3,fail=failed_call)
    monkeypatch.setattr(audio,'_transcribe_with_whisper',lambda *a:pytest.fail('must not replace the reserved model'))
    response=ctrl.execute('What happens?',video=_mp4(tmp_path),request_id='failure')
    b=response.metrics['minicpm_request_budget']
    assert response.outcome.value=='FAILED'
    assert len(calls)==b['attempted']==attempted and b['completed']==completed and b['failed']==1
    assert b['outstanding_reserved']==0
    assert b['cancelled_reservations']==4-attempted


def test_workload_quota_reserves_complete_request_graph_atomically():
    quota=MiniCPMWorkloadQuota(4)
    first=MiniCPMRequestBudget('one',4,workload=quota)
    first.plan([(str(i),'/generate_audio','asr') for i in range(3)])
    first.final('/generate_video')
    denied=MiniCPMRequestBudget('two',1,workload=quota)
    with pytest.raises(DispatchFenceError,match='workload'):
        denied.final('/generate_audio')
    assert denied.snapshot()['attempted']==0 and quota.snapshot()['reserved']==4
    denied.close();first.close();first.close()
    assert quota.snapshot()['reserved']==quota.snapshot()['attempted']==0


def test_sent_failure_is_not_refunded_and_denial_cannot_charge_twice():
    quota=MiniCPMWorkloadQuota(1)
    with budget_scope('failed',limit=1,workload=quota) as budget:
        budget.final('/generate_audio')
        with pytest.raises(RuntimeError):budget.invoke('/generate_audio',lambda:(_ for _ in ()).throw(RuntimeError('sent')))
        with pytest.raises(DispatchFenceError):budget.invoke('/generate_audio',lambda:pytest.fail('replay'))
    assert quota.snapshot()==dict(limit=1,reserved=0,attempted=1,scope='process_local_cooperating_requests')
    with budget_scope('blocked',limit=1,workload=quota) as denied:
        for _ in range(2):
            with pytest.raises(DispatchFenceError):denied.final('/generate_audio')
    assert denied.snapshot()['denied']==1 and quota.attempted==1


def test_cancellation_between_stages_releases_only_unsent_capacity():
    execution=ExecutionContext('cancel',10)
    quota=MiniCPMWorkloadQuota(2)
    calls=[]
    with budget_scope('cancel',limit=2,workload=quota,execution=execution) as budget:
        budget.final('/generate_video');budget.plan([('asr','/generate_audio','asr_window')])
        with budget.stage('asr'):budget.invoke('/generate_audio',lambda:calls.append('asr'))
        execution.cancel('client_disconnect')
        with pytest.raises(ExecutionStopped):budget.invoke('/generate_video',lambda:calls.append('video'))
    assert calls==['asr'] and quota.attempted==1 and quota.reserved==0
    assert budget.snapshot()['cancelled_reservations']==1
    assert execution.snapshot()['outstanding_local_calls']==0


def test_deadline_while_executing_keeps_sent_call_and_available_partial_usage():
    now=[0.]
    budget=MiniCPMRequestBudget('deadline',2,deadline_at=1.,clock=lambda:now[0])
    budget.final('/generate_video');budget.plan([('asr','/generate_audio','asr_window')])
    def slow():
        now[0]=2.
        return {'text':'late','usage':{'input_tokens':7}}
    with budget.stage('asr'):
        with pytest.raises(DispatchFenceError):budget.invoke('/generate_audio',slow)
    budget.close();s=budget.snapshot()
    assert s['attempted']==s['failed']==1 and s['cancelled_reservations']==1
    assert s['stages'][1]['usage_status']=='AVAILABLE' and s['stages'][1]['usage']['input_tokens']==7
    assert s['remote_cancellation']=='unconfirmed'


def test_concurrent_requests_have_independent_budgets_and_no_service_permit_leak(monkeypatch):
    barrier=threading.Barrier(2);out=[];quota=MiniCPMWorkloadQuota(2)
    monkeypatch.setattr('src.minicpmo_client._IN_FLIGHT',{})
    def send(*a):barrier.wait(timeout=3);return MiniCPMOProviderResponse({'text':'ok'})
    monkeypatch.setattr(MiniCPMOClient,'_post_to',send)
    def work(name):
        with budget_scope(name,limit=1,workload=quota) as b:
            MiniCPMOClient(base_url='http://fake:1').generate_audio('q',audio_base64='eA==')
        out.append(b.snapshot())
    threads=[threading.Thread(target=work,args=(str(i),)) for i in range(2)]
    for t in threads:t.start()
    for t in threads:t.join(5)
    assert len(out)==2 and all(x['attempted']==x['completed']==1 for x in out)
    assert quota.attempted==2 and quota.reserved==0 and in_flight()=={'http://fake:1':0}


def test_nested_worker_threads_preserve_the_same_budget():
    from src.omni.multichannel import call_with_timeout
    from src.gateway.minicpm_budget import current_budget
    with budget_scope('worker',limit=0) as budget:
        status,value=call_with_timeout(lambda:current_budget(),1.)
        assert status=='ok' and value is budget


def test_omni_live_route_exposes_whole_request_calls_without_recorder(monkeypatch,tmp_path):
    from api.omni_app import create_app
    from api.routes.omni import LiveExecutor
    from fastapi.testclient import TestClient
    ctrl,calls=stack(monkeypatch,tmp_path,3)
    monkeypatch.setenv('MMR_MEDIA_ROOTS',str(tmp_path))
    with TestClient(create_app(executors={'live':LiveExecutor(lambda:ctrl)},load_env=False)) as client:
        response=client.post('/v1/omni/ask',json={'query':'What happens?','video':_mp4(tmp_path)})
    assert response.status_code==200,response.text
    data=response.json()
    assert data['model_calls']['minicpm_provider_calls']==4==len(calls)
    assert data['model_calls']['minicpm_stage_budget']['outstanding_reserved']==0
    assert all(c['valid'] for c in data['citations'])


def test_existing_asr_subcap_is_checked_before_the_first_window(monkeypatch,tmp_path):
    from src.omni.av_wiring import SrcAudioTranscriber
    ctrl,calls=stack(monkeypatch,tmp_path,3)
    with budget_scope('asr-subcap',limit=4) as budget:
        budget.final('/generate_video')
        with pytest.raises(DispatchFenceError) as error:
            SrcAudioTranscriber(max_model_calls=2).transcribe(_wav(tmp_path))
        assert error.value.code=='MINICPM_ASR_STAGE_BUDGET_EXHAUSTED'
    assert not calls and budget.snapshot()['attempted']==0
    assert budget.snapshot()['outstanding_reserved']==0


def test_empty_asr_cannot_spend_conditional_native_fallback(monkeypatch,tmp_path):
    ctrl,calls=stack(monkeypatch,tmp_path,3)
    monkeypatch.setenv('MMR_MINICPM_REQUEST_CALL_BUDGET','3')
    monkeypatch.setattr(audio,'probe_speech',lambda p:{'duration':50.,'speech_seconds':40.})
    response=ctrl.execute('What did the speaker explain?',audio=_wav(tmp_path),request_id='long-speech')
    assert response.outcome.value=='FAILED' and not calls
    assert response.metrics['minicpm_request_budget']['stages'][0]['kind']=='conditional_native_fallback'


def test_multichannel_observer_capacity_is_not_spent_by_query_asr():
    quota=MiniCPMWorkloadQuota(2)
    with budget_scope('multichannel',limit=4,workload=quota) as budget:
        budget.reserve_native_observers(1)
        with pytest.raises(DispatchFenceError):
            budget.plan([('asr0','/generate_audio','asr_window'),('asr1','/generate_audio','asr_window')])
    assert budget.snapshot()['attempted']==0 and quota.reserved==0 and quota.attempted==0


def test_multichannel_native_slots_and_asr_share_one_ledger(monkeypatch):
    monkeypatch.setattr(MiniCPMOClient,'_post_to',lambda *a:{'text':'ok'})
    client=MiniCPMOClient(base_url='http://fake:1')
    with budget_scope('multi-slots',limit=3) as b:
        b.reserve_native_observers(2);b.plan([('asr','/generate_audio','asr_window')])
        with b.stage('asr'):client.generate_audio('transcribe',audio_base64='eA==')
        for _ in range(2):client.generate_audio('observe',audio_base64='eA==')
    s=b.snapshot()
    assert s['planned']==s['attempted']==s['completed']==3 and s['cancelled_reservations']==0
    assert len({r['stage_id'] for r in s['dispatches']['physical_dispatches']})==3


def test_raw_joint_transport_is_budgeted_inside_observer_worker(monkeypatch):
    import requests
    from src.lectures.avsync import HttpTransport
    from src.omni.multichannel import call_with_timeout
    calls=[]
    monkeypatch.setattr(requests,'post',lambda *a,**k:(calls.append(a),SimpleNamespace(status_code=200,json=lambda:{'choices':[]}))[1])
    transport=HttpTransport('http://127.0.0.1:18204')
    with budget_scope('joint-blocked',limit=0) as b:
        status,error=call_with_timeout(lambda:transport.post({'messages':[]}),1.)
    assert status=='error' and not calls and b.snapshot()['attempted']==0
    with budget_scope('joint-ok',limit=1) as b:
        b.reserve_native_observers(1)
        status,result=call_with_timeout(lambda:transport.post({'messages':[]}),1.)
    assert status=='ok' and len(calls)==1 and b.snapshot()['completed']==1


def test_transport_timeout_is_sent_usage_unavailable_without_retry(monkeypatch):
    from src.minicpmo_client import MiniCPMOTimeoutError
    calls=[]
    def fail(*a):calls.append(a);raise MiniCPMOTimeoutError('test timeout')
    monkeypatch.setattr(MiniCPMOClient,'_post_to',fail)
    with budget_scope('transport-timeout',limit=1) as b:
        with pytest.raises(MiniCPMOTimeoutError):MiniCPMOClient(base_url='http://one:1,http://two:2').generate_audio('q',audio_base64='eA==')
    s=b.snapshot()
    assert len(calls)==s['attempted']==1 and s['stages'][0]['state']=='TIMED_OUT'
    assert s['stages'][0]['usage_status']=='UNAVAILABLE'
    assert s['remote_cancellation']=='unconfirmed'


def test_duplicate_denial_is_visible_without_consuming_another_slot():
    with budget_scope('duplicate-accounting',limit=2) as b:
        b.final('/generate_audio');b.invoke('/generate_audio',lambda:{'text':'ok'})
        with pytest.raises(DispatchFenceError):b.invoke('/generate_audio',lambda:pytest.fail('must not resend'))
    assert b.snapshot()['attempted']==1 and b.snapshot()['denied_dispatches']==1
