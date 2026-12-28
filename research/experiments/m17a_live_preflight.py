"""Seven-family M17-A smoke only; no diagnostic expansion or production changes."""
import base64
import csv
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import zipfile

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.m17a_diagnostic_audit import DATA,OUT,EVAL,read,rows,digest,filehash,write
from research.experiments.post_m16_operational_closeout import FrameObserver
from research.experiments.post_m16_final_acceptance import PINS

CAPS=dict(embedding=8,reranker=8,reasoner=4,minicpmo=5,qdrant=40)
PORTS=dict(embedding=18601,reranker=18602,reasoner=18603,minicpmo=18604,qdrant=16344)
LIVE=dict(embedding=8001,reranker=8002,reasoner=8003,minicpmo=8004,qdrant=6333)


def prepare():
    assert not (DATA/'preflight_plan.json').exists(),'Already prepared'
    inventory=read(DATA/'inventory.json');requests=[];gold_refs={}
    def add(cid,family,body,endpoint='search',**extra):
        requests.append({'id':cid,'family':family,'body':body,'endpoint':endpoint,'request_id':'m17a_preflight_v1_'+cid,'request_sha256':digest(body),**extra})
    hp=next(r for r in inventory['rows'] if r['family']=='text_multihop')
    state=next(read(p) for p in (REPO/'data/m15_i_a/runtime/m15_i_m_state').glob('request_*.json') if read(p)['case_id']==hp['case_id'])
    add('text_qa','text_multihop',state['request']);gold_refs['text_qa']={'case_id':hp['case_id'],'path':str(REPO/'data/m15_i_a/runtime/private_evaluator_records.json')}
    ss=rows(EVAL/'m16s/frozen_v1/frozen_requests.jsonl')
    for family,mods in [('image_text',{'image','text'}),('image_table',{'image','table'})]:
        q=next(r for r in ss if set(r['required_modalities'])==mods)
        body={'query':q['question'],'corpus_scope':'m16s_mmqa_unified','retrieval_only':False,
              'request_options':{'retrieval_k':20,'max_evidence_segments':5,'include_trace':True,'include_evidence':True,
               'multi_modal_plan':{'enabled':True,'requested_modalities':['text','visual'],'retrieval_channels':['text','visual'],
                 'scopes':{'text':'m16s_mmqa_text','visual':'m16s_mmqa_visual'},'source_filters':{},'per_channel_k':10,
                 'max_candidates':12,'reader_evidence_budget':5,'require_all_modalities':True,'linkage_mode':'cross_source','rerank':True}}}
        add(family,family,body);gold_refs[family]={'qid':q['qid'],'path':str(EVAL/'m16s/frozen_v1/frozen_evaluator.jsonl')}
    old=read(REPO/'docs/sdd/omni/post_m16_final_acceptance/plan.json');old={r['id']:r for r in old['requests']}
    add('audio_retrieval','audio_caption_retrieval',old['audio_retrieval_0']['body'])
    gold_refs['audio_retrieval']={'path':str(REPO/'docs/sdd/omni/m16_b/frozen_workload_manifest.json'),'query_index':1}
    # One already-consumed, rights-cleared AQA waveform from the local archive.
    aq=read(REPO/'docs/sdd/omni/m14/m14_x/execution_manifest.json')['cases'][0]
    assert aq['rights_eligible'] and 'model_processing' in aq['rights']['allowed_uses']
    from research.experiments.omni_m14_x import AUDIO_ARCHIVE
    audio=DATA/'media'/aq['source_filename'];audio.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(AUDIO_ARCHIVE) as z:
        members=[n for n in z.namelist() if Path(n).name==aq['archive_member']];assert len(members)==1
        raw=z.read(members[0]);assert __import__('hashlib').sha256(raw).hexdigest()==aq['source_sha256'];audio.write_bytes(raw)
    add('audio_qa','audio_qa',{'query':aq['question'],'audio':str(audio)},endpoint='omni/ask',expected_mini=1)
    gold_refs['audio_qa']={'case':aq,'annotation_path':'/tmp/m14_v_source/raw/clotho_aqa_test.csv','policy':'Look up only this consumed question after response persistence.'}
    add('video_retrieval','video_caption_retrieval',old['video_retrieval']['body'])
    add('video_qa','video_qa',old['video_qa']['body'],endpoint='omni/ask',expected_mini=4)
    gold_refs['video_qa']={'path':str(EVAL/'m16g/evaluator_manifest.json'),'video_id':'2574374895','qid':'8'}
    registry=read(REPO/'config/corpus_registry.json');registry['scopes'].update(read(REPO/'config/m16b_audio_eval_registry.json')['scopes'])
    registry['scopes'].update(read(EVAL/'m16s/m16s_corpus_registry_v1.json')['scopes']);write(DATA/'registry.json',registry)
    prior=read(REPO/'docs/sdd/omni/post_m16_operational_closeout/plan.json');roots=prior['roots']+[str(EVAL/'m16s/frozen_v1/images'),str(DATA/'media')]
    image_rows=[r for r in rows(EVAL/'m16s/frozen_v1/corpus_manifest.jsonl') if r.get('image_path')]
    allowed={}
    from PIL import Image
    for r in image_rows:
        p=Path(r['image_path']).resolve(strict=True)
        assert p.is_relative_to((EVAL/'m16s/frozen_v1/images').resolve())
        with Image.open(p) as im:im.verify()
        allowed[filehash(p)]=str(p)
    frame_inventory=read(REPO/'docs/sdd/omni/post_m16_operational_closeout/frame_preflight.json')['frames']
    for r in frame_inventory:assert filehash(r['frame_path'])==r['sha256'];allowed[r['sha256']]=r['frame_path']
    # Plan the entire video ASR+reader workload before any MiniCPM dispatch.
    from src.audio import _decode_audio,_speech_spans,AsrSettings,SAMPLE_RATE
    samples=_decode_audio(old['video_qa']['body']['video']);settings=AsrSettings.from_env()
    spans=[(s,e) for s,e in _speech_spans(samples,settings.window_seconds,settings.merge_gap_seconds) if e-s>=int(.3*SAMPLE_RATE)]
    assert len(spans)==3,'Do not infer cost from one final video-reader call'
    assets={}
    for r in requests:
        for k in ['image','audio','video']:
            if r['body'].get(k):assets[r['body'][k]]=filehash(r['body'][k])
    plan={'base_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),'requests':requests,
          'gateway_posts':7,'gateway_metadata_gets':2,'gateway_http_ceiling':9,'post_caps':CAPS,'mini_request_budget':4,'mini_workload_budget':5,
          'planned_mini_stages':{'given_audio':1,'video_asr':3,'video_final':1},'clap_text_calls':1,
          'native_serialized_image_payload_ceiling':64,'mini_video_reported_frame_ceiling':16,
          'per_request_deadline_s':120,'workload_deadline_s':900,'maximum_concurrent_inferences':1,'automatic_retries':0,'resends':0,
          'media_roots':roots,'attached_media_sha256':assets,'video_asr_windows_s':[[s/SAMPLE_RATE,e/SAMPLE_RATE] for s,e in spans],
          'current_profile':'legacy production reader prompts/release and E0 evidence; all optimization flags off; diagnostic isolated scopes only',
          'historical_metrics_not_pooled_with_live':True,'inventory_sha256':inventory['inventory_sha256'],
          'code_sha256':{p:filehash(REPO/p) for p in ['src/gateway/production_controller.py','src/gateway/typed_answer_contract.py','src/gateway/answer_canonicalizer.py','api/routes/search.py','api/routes/omni.py','api/observability.py','src/gateway/minicpm_budget.py','config/runtime.env','config/model_services.yaml','config/corpus_registry.json']}}
    write(DATA/'allowed_images.json',allowed);write(DATA/'frame_inventory.json',frame_inventory);write(DATA/'gold_references_only.json',gold_refs)
    write(DATA/'preflight_plan.json',plan);write(OUT/'preflight_plan.json',plan)
    print(json.dumps({'posts':7,'caps':CAPS,'planned_mini':5,'authorized_image_hashes':len(allowed)}))


def freeze():
    import xml.etree.ElementTree as ET
    assert not (DATA/'live_plan.json').exists(),'Already frozen'
    suites=list(ET.parse(DATA/'cpu.xml').getroot().iter('testsuite'))
    assert suites and all(int(s.get(k,0))==0 for s in suites for k in ['failures','errors'])
    p=read(DATA/'preflight_plan.json');p['runner_sha256']=filehash(__file__);p['frozen_after_cpu_pass']=True
    p['cpu_xml_sha256']=filehash(DATA/'cpu.xml');write(DATA/'live_plan.json',p);write(OUT/'live_plan.json',p)


def acceptance_app():
    from api.omni_app import create_app
    from api.routes.search import router
    from api.security import require_api_key
    from fastapi import Depends
    app=create_app();app.include_router(router,dependencies=[Depends(require_api_key)])
    plan=read(DATA/'live_plan.json')
    from src.gateway.production_controller import get_production_controller
    ctrl=get_production_controller()
    write(DATA/'loaded_app.json',{'pid':os.getpid(),'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        'runner_sha256':filehash(__file__),'code_sha256':{p:filehash(REPO/p) for p in plan['code_sha256']},
        'max_generation_tokens':ctrl.max_generation_tokens,'reader_grounded_base_tokens':ctrl._answer_tokens('grounded',[]),
        'environment':{k:v for k,v in os.environ.items() if k.startswith('MMR_') and not any(x in k for x in ['KEY','SECRET','TOKEN'])}})
    return app


def run():
    import httpx
    import threading
    from bench.omni_pilot import app_env
    from research.experiments.post_m16_operational_acceptance import media_identity
    plan=read(DATA/'live_plan.json');assert plan['runner_sha256']==filehash(__file__)
    assert not (DATA/'started.json').exists(),'Consumed allocation: never resend'
    assert all(filehash(REPO/p)==h for p,h in plan['code_sha256'].items())
    assert all(filehash(p)==h for p,h in plan['attached_media_sha256'].items())
    health={}
    with httpx.Client(timeout=10) as c:
        for port,(model,rev) in PINS.items():
            r=c.get(f'http://127.0.0.1:{port}/v1/models');r.raise_for_status();d=r.json()
            assert any(m['id']==model and Path(m.get('root','')).name==rev for m in d['data']);health[str(port)]=d
        r=c.get('http://127.0.0.1:8004/health');r.raise_for_status();health['8004']=r.json()
        assert health['8004']['status']=='healthy' and health['8004']['revision']=='503e754207c94da6bb26850b4469f367c9ea3582'
        registry=read(DATA/'registry.json');health['corpora']={}
        for scope in ['m15i_hotpotqa_dev','m16s_mmqa_unified','m16s_mmqa_text','m16s_mmqa_visual','m16b_audio_eval','msrvtt_dev']:
            spec=registry['scopes'][scope];r=c.get('http://127.0.0.1:6333/collections/'+spec['collection_name']);r.raise_for_status()
            assert r.json()['result']['config']['params']['vectors'][spec['dense_vector_name']]['size']==spec['dense_dim']
            health['corpora'][scope]={'collection':spec['collection_name'],'points':r.json()['result']['points_count'],'dimension':spec['dense_dim']}
    write(OUT/'model_corpus_preflight.json',health)
    current=['metadata'];serialized=[0];lock=threading.Lock()
    class Observed(FrameObserver):
        def _forward(self,method,h,body):
            if method=='POST' and self.name!='qdrant':
                payload=json.loads(body)
                # Authorize paths before metadata hashing or provider dispatch.
                for key in ['audio_path','video_path']:
                    if payload.get(key):assert any(Path(payload[key]).resolve().is_relative_to(Path(root).resolve()) for root in plan['media_roots'])
                def count_images(v):
                    if isinstance(v,dict):return int(v.get('type')=='image_url')+sum(count_images(x) for x in v.values())
                    if isinstance(v,list):return sum(count_images(x) for x in v)
                    return 0
                with lock:
                    serialized[0]+=count_images(payload);assert serialized[0]<=64,'Native payload workload ceiling'
            status,raw,headers=super()._forward(method,h,body)
            if method=='POST' and self.name in {'reasoner','minicpmo'}:
                try:
                    self.audits[-1]['native_media']=media_identity(payload)
                    self.audits[-1]['generation_parameters']={k:payload.get(k) for k in ['model','max_tokens','max_new_tokens','max_frames']}
                    write(OUT/'wire'/f'{self.name}.json',self.audits)
                except Exception as exc:self.audits[-1]['extra_observation_error']=type(exc).__name__
            return status,raw,headers
    inventory=read(DATA/'frame_inventory.json');allowed=read(DATA/'allowed_images.json')
    proxies={n:Observed(n,p,('127.0.0.1',LIVE[n]),CAPS[n]+32,read_only=n=='qdrant',roots=plan['media_roots'],
        allowed_images=allowed,inventory=inventory,case=lambda:current[0],on_record=lambda rows,n=n:write(OUT/'wire'/f'{n}.json',rows),timeout=130) for n,p in PORTS.items()}
    def expected():
        records=[r for r in proxies['qdrant'].audits if r['case']=='video_retrieval' and r.get('points')]
        return [p['identities'].get('candidate_id') or p['identities']['item_id'] for p in records[-1]['points']]
    proxies['reranker'].expected_segments=expected
    results=[];http_count=0;posts=0;proc=None;log=None;t_work=time.monotonic()
    def call(method,path,**kwargs):
        nonlocal http_count
        assert http_count<9 and time.monotonic()-t_work<900
        http_count+=1
        with httpx.Client(timeout=130) as c:return c.request(method,'http://127.0.0.1:18610'+path,**kwargs)
    try:
        for n,p in proxies.items():p.caps['POST']=CAPS[n];p.caps['GET']=32;p.start()
        write(DATA/'started.json',{'plan_sha256':filehash(DATA/'live_plan.json'),'no_resends':True})
        env=app_env('m17a-local-preflight',[Path(p) for p in plan['media_roots']],DATA,production_parity=True)
        for k,n in [('EMBEDDING_SERVICE_URL','embedding'),('RERANKER_SERVICE_URL','reranker'),('GENERATION_SERVICE_URL','reasoner'),('MMR_MINICPMO_BASE_URL','minicpmo'),('QDRANT_URL','qdrant')]:env[k]=f'http://127.0.0.1:{PORTS[n]}'
        env.update(MMR_OUTBOUND_ALLOW_PORTS=','.join(map(str,PORTS.values())),MMR_CORPUS_REGISTRY=str(DATA/'registry.json'),
            MMR_NATIVE_AUDIO_COLLECTION='m16b_clotho_audio_eval_v1',MMR_CORPUS_MEDIA_CHECK='1',MMR_MINICPM_REQUEST_CALL_BUDGET='4',
            MMR_MINICPM_WORKLOAD_CALL_BUDGET='5',MMR_MINICPM_WORKLOAD_ID='m17a-preflight',MMR_EVAL_MAX_MODEL_CALLS='1',
            MMR_PROVIDER_MAX_RETRIES='0',MMR_PROVIDER_RESEND_ON_500='0',MMR_READER_OBSERVABILITY='1',MMR_READER_FINGERPRINT_KEY='m17a',
            MMR_OMNI_MULTI_ENABLED='0',MMR_RERANK_IMAGES='none',MMR_READER_TYPED_CONTRACT='',MMR_READER_ANSWER_CONTRACT='',
            MMR_M15L_CANONICALIZE='0',MMR_M16O_NATIVE_EVIDENCE_PACKAGING='0',MMR_M16W_SOURCE_BINDING='0',
            MMR_M16P_MODALITY_AWARE_RETRIEVAL='0',MMR_M16P_SOURCE_AWARE_SELECTOR='0',MMR_M16T_CROSS_SOURCE_SELECTOR='0',
            MMR_M15K_MULTI_HOP_HINT='0',MMR_TEMPORAL_VIDEO_HANDOFF='0',MMR_NATIVE_JOINT_AV='0')
        for k in ['MMR_NATIVE_MEDIA_GATE_FILE','MMR_READER_PRIVATE_RECORD_DIR','MMR_OMNI_RECORD_DIR']:env.pop(k,None)
        write(OUT/'effective.json',{k:v for k,v in env.items() if k.startswith('MMR_') and not any(x in k for x in ['KEY','SECRET','TOKEN'])})
        with socket.socket() as s:assert s.connect_ex(('127.0.0.1',18610))!=0,'Occupied isolated port'
        log=open(DATA/'app.log','w');proc=subprocess.Popen([sys.executable,'-m','uvicorn','research.experiments.m17a_live_preflight:acceptance_app','--factory','--host','127.0.0.1','--port','18610'],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        for _ in range(160):
            assert proc.poll() is None,'Startup failed'
            with socket.socket() as s:
                s.settimeout(.2)
                if s.connect_ex(('127.0.0.1',18610))==0:break
            time.sleep(.5)
        else:raise RuntimeError('Startup timeout')
        loaded=read(DATA/'loaded_app.json');assert loaded['pid']==proc.pid and loaded['head']==plan['base_head'] and loaded['code_sha256']==plan['code_sha256'];write(OUT/'loaded_app.json',loaded)
        headers={'Authorization':'Bearer m17a-local-preflight'}
        r=call('GET','/v1/omni/capabilities',headers=headers);r.raise_for_status();write(OUT/'capabilities.json',r.json())
        for case in plan['requests']:
            assert posts<7;posts+=1;current[0]=case['id'];offsets={n:len(p.audits) for n,p in proxies.items()}
            row={'id':case['id'],'family':case['family'],'request_id':case['request_id'],'state':'started'};write(OUT/'cases'/f"{case['id']}.json",row)
            t0=time.monotonic()
            try:
                r=call('POST','/v1/'+case['endpoint'],json=case['body'],headers={**headers,'X-Request-ID':case['request_id'],'X-Request-Timeout':'120'})
                b=r.json();write(DATA/'responses'/f"{case['id']}.json",b)
                row.update(state='completed',http=r.status_code,status=b.get('status'),outcome=b.get('outcome'),answer=b.get('answer'),citations=b.get('citations'))
            except Exception as exc:row.update(state='unresolved',error=type(exc).__name__+': '+str(exc))
            row.update(elapsed_ms=1000*(time.monotonic()-t0),provider_calls={n:p.audits[offsets[n]:] for n,p in proxies.items()})
            write(OUT/'cases'/f"{case['id']}.json",row);results.append(row)
            print(json.dumps({k:row.get(k) for k in ['id','http','status','elapsed_ms']}),flush=True)
            assert not any(p.breach.is_set() for p in proxies.values()),'Hard ceiling; stop, no resends'
        r=call('GET','/metrics',headers=headers);r.raise_for_status();(OUT/'metrics.txt').write_text(r.text)
    finally:
        if proc is not None and proc.poll() is None:proc.terminate();proc.wait(timeout=20)
        if log:log.close()
        for n,p in proxies.items():write(OUT/'proxies'/f'{n}.json',p.snapshot());p.stop()
        write(OUT/'frame_checks.json',proxies['reranker'].frame_checks)
        write(OUT/'live_results.json',results);write(OUT/'live_accounting.json',{'gateway_posts':posts,'gateway_http':http_count,'serialized_image_payloads':serialized[0],'post_caps':CAPS,'expansion_executed':False})


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','freeze','run']);a=p.parse_args();{'prepare':prepare,'freeze':freeze,'run':run}[a.phase]()
