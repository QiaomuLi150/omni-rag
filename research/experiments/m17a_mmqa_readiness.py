"""Explicit two-request evaluation-gate amendment; no replay of gated cases."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.m17a_diagnostic_audit import DATA as BASE_DATA,OUT as BASE_OUT,EVAL,read,rows,digest,filehash,write
from research.experiments.m17a_live_preflight import CAPS as TOTAL_CAPS,PINS
from research.experiments.post_m16_corpus_transport import CorpusObserver

DATA=BASE_DATA/'mmqa_readiness';OUT=BASE_OUT/'mmqa_readiness'
PORTS=dict(embedding=18701,reranker=18702,reasoner=18703,minicpmo=18704,qdrant=16345)
LIVE=dict(embedding=8001,reranker=8002,reasoner=8003,minicpmo=8004,qdrant=6333)


def prepare():
    assert not (DATA/'plan.json').exists(),'Already frozen'
    original=read(BASE_DATA/'live_plan.json');done=read(BASE_OUT/'live_results.json')
    spent={n:sum(sum(c['method']=='POST' and c.get('forward_started',False) for c in r['provider_calls'][n]) for r in done) for n in TOTAL_CAPS}
    remaining={n:TOTAL_CAPS[n]-spent[n] for n in TOTAL_CAPS};remaining['minicpmo']=0
    allowed=[r for r in original['requests'] if r['id'] in {'image_text','image_table'}];new=[];refs={}
    for c in allowed:
        q=next(r for r in rows(EVAL/'m16s/frozen_v1/frozen_requests.jsonl') if r['required_modalities']==(['image','text'] if c['id']=='image_text' else ['image','table']) and r['question']!=c['body']['query'])
        body=json.loads(json.dumps(c['body']));body['query']=q['question']
        new.append({'id':c['id']+'_eval_ready','family':c['family'],'request_id':'m17a_readiness_v1_'+c['id'],'body':body,'request_sha256':digest(body),'qid':q['qid']})
        refs[c['id']+'_eval_ready']={'qid':q['qid'],'path':str(EVAL/'m16s/frozen_v1/frozen_evaluator.jsonl')}
    assert len(new)==2 and all(r['body']['query'] not in {p['body']['query'] for p in allowed} for r in new)
    p={'requests':new,'base_head':original['base_head'],'post_caps_remaining':remaining,'original_global_caps':TOTAL_CAPS,
       'previous_physical_posts':spent,'gateway_post_ceiling':2,'cumulative_gateway_post_ceiling':9,'cumulative_gateway_http_ceiling':11,
       'serialized_image_remaining':64-read(BASE_OUT/'live_accounting.json')['serialized_image_payloads'],
       'per_request_deadline_s':120,'workload_deadline_s':300,'concurrency':1,'resends':0,
       'reason':'Original normal-profile cross-source requests were correctly gated. Enable only existing evaluation gate/scope bindings, on two different consumed questions; preserve initial records and original global model ceilings.',
       'gate_environment':{'MMR_M16J_EVAL':'1','MMR_M16J_TEXT_SCOPE':'m16s_mmqa_text','MMR_M16J_VISUAL_SCOPE':'m16s_mmqa_visual'},
       'code_sha256':original['code_sha256'],'roots':original['media_roots']}
    write(DATA/'plan.json',p);write(OUT/'plan.json',p);write(DATA/'gold_refs.json',refs)


def acceptance_app():
    from api.omni_app import create_app
    from api.routes.search import router
    from api.security import require_api_key
    from fastapi import Depends
    from src.gateway.production_controller import ProductionMultimodalController
    app=create_app();app.include_router(router,dependencies=[Depends(require_api_key)])
    plan=read(DATA/'plan.json')
    for q in plan['requests']:
        normalized,error=ProductionMultimodalController._normalize_multimodal_plan(q['body']['request_options']['multi_modal_plan'])
        assert error is None and normalized['scopes']==q['body']['request_options']['multi_modal_plan']['scopes']
    write(DATA/'loaded_app.json',{'pid':os.getpid(),'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        'runner_sha256':filehash(__file__),'code_sha256':{p:filehash(REPO/p) for p in plan['code_sha256']},
        'gate_environment':{k:os.environ[k] for k in plan['gate_environment']},'normalizer_pre_dispatch_check':'VERIFIED'})
    return app


def run():
    import httpx
    from bench.omni_pilot import app_env
    p=read(DATA/'plan.json');assert not (DATA/'started.json').exists(),'Never resend amendment'
    assert all(filehash(REPO/k)==h for k,h in p['code_sha256'].items())
    with httpx.Client(timeout=10) as c:
        health={}
        for port,(model,rev) in PINS.items():
            r=c.get(f'http://127.0.0.1:{port}/v1/models');r.raise_for_status();health[str(port)]=r.json()
            assert any(m['id']==model and Path(m.get('root','')).name==rev for m in r.json()['data'])
        write(OUT/'model_preflight.json',health)
    current=['metadata'];image_count=[0];allowed=read(BASE_DATA/'allowed_images.json')
    class Observed(CorpusObserver):
        def _forward(self,method,h,body):
            if method=='POST' and self.name!='qdrant':
                def count(v):
                    if isinstance(v,dict):return int(v.get('type')=='image_url')+sum(count(x) for x in v.values())
                    if isinstance(v,list):return sum(count(x) for x in v)
                    return 0
                image_count[0]+=count(json.loads(body));assert image_count[0]<=p['serialized_image_remaining']
            return super()._forward(method,h,body)
    proxies={n:Observed(n,port,('127.0.0.1',LIVE[n]) if n!='minicpmo' else None,p['post_caps_remaining'][n]+24,
        read_only=n=='qdrant',roots=p['roots'],allowed_images=allowed,case=lambda:current[0],on_record=lambda rs,n=n:write(OUT/'wire'/f'{n}.json',rs),timeout=120) for n,port in PORTS.items()}
    results=[];posts=0;proc=None;log=None;t_work=time.monotonic()
    try:
        for n,pr in proxies.items():pr.caps['POST']=p['post_caps_remaining'][n];pr.caps['GET']=24;pr.start()
        write(DATA/'started.json',{'plan_sha256':filehash(DATA/'plan.json'),'runner_sha256':filehash(__file__),'no_resends':True})
        env=app_env('m17a-mmqa-readiness',[Path(r) for r in p['roots']],DATA,production_parity=True)
        previous=read(BASE_OUT/'effective.json')
        for k in ['MMR_RERANK_IMAGES','MMR_READER_TYPED_CONTRACT','MMR_READER_ANSWER_CONTRACT','MMR_M15L_CANONICALIZE','MMR_M16O_NATIVE_EVIDENCE_PACKAGING','MMR_M16W_SOURCE_BINDING','MMR_M16P_MODALITY_AWARE_RETRIEVAL','MMR_M16P_SOURCE_AWARE_SELECTOR','MMR_M16T_CROSS_SOURCE_SELECTOR','MMR_M15K_MULTI_HOP_HINT']:
            env[k]=previous.get(k,'0')
        for k,n in [('EMBEDDING_SERVICE_URL','embedding'),('RERANKER_SERVICE_URL','reranker'),('GENERATION_SERVICE_URL','reasoner'),('MMR_MINICPMO_BASE_URL','minicpmo'),('QDRANT_URL','qdrant')]:env[k]=f'http://127.0.0.1:{PORTS[n]}'
        env.update(p['gate_environment']);env.update(MMR_CORPUS_REGISTRY=str(BASE_DATA/'registry.json'),MMR_OUTBOUND_ALLOW_PORTS=','.join(map(str,PORTS.values())),
            MMR_CORPUS_MEDIA_CHECK='1',MMR_MINICPM_REQUEST_CALL_BUDGET='0',MMR_MINICPM_WORKLOAD_CALL_BUDGET='0',MMR_EVAL_MAX_MODEL_CALLS='1',
            MMR_PROVIDER_MAX_RETRIES='0',MMR_PROVIDER_RESEND_ON_500='0',MMR_OMNI_MULTI_ENABLED='0',MMR_READER_OBSERVABILITY='1',MMR_READER_FINGERPRINT_KEY='m17a-readiness')
        for k in ['MMR_NATIVE_MEDIA_GATE_FILE','MMR_READER_PRIVATE_RECORD_DIR','MMR_OMNI_RECORD_DIR']:env.pop(k,None)
        write(OUT/'effective.json',{k:v for k,v in env.items() if k.startswith('MMR_') and not any(t in k for t in ['KEY','SECRET','TOKEN'])})
        with socket.socket() as s:assert s.connect_ex(('127.0.0.1',18710))!=0,'Occupied isolated port'
        log=open(DATA/'app.log','w');proc=subprocess.Popen([sys.executable,'-m','uvicorn','research.experiments.m17a_mmqa_readiness:acceptance_app','--factory','--host','127.0.0.1','--port','18710'],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        for _ in range(160):
            assert proc.poll() is None,'Startup/normalizer check failed'
            with socket.socket() as s:
                s.settimeout(.2)
                if s.connect_ex(('127.0.0.1',18710))==0:break
            time.sleep(.5)
        else:raise RuntimeError('Startup timeout')
        loaded=read(DATA/'loaded_app.json');assert loaded['pid']==proc.pid and loaded['head']==p['base_head'];write(OUT/'loaded_app.json',loaded)
        for case in p['requests']:
            assert posts<2 and time.monotonic()-t_work<300
            posts+=1;current[0]=case['id'];offsets={n:len(pr.audits) for n,pr in proxies.items()}
            row={k:case[k] for k in ['id','request_id','family','qid']};row['state']='started';write(OUT/'cases'/f"{case['id']}.json",row);t0=time.monotonic()
            try:
                with httpx.Client(timeout=130) as c:r=c.post('http://127.0.0.1:18710/v1/search',json=case['body'],headers={'Authorization':'Bearer m17a-mmqa-readiness','X-Request-ID':case['request_id'],'X-Request-Timeout':'120'})
                b=r.json();write(DATA/'responses'/f"{case['id']}.json",b)
                row.update(state='completed',http=r.status_code,status=b.get('status'),outcome=b.get('outcome'),answer=b.get('answer'),citations=b.get('citations'))
            except Exception as e:row.update(state='unresolved',error=type(e).__name__+': '+str(e))
            row.update(elapsed_ms=1000*(time.monotonic()-t0),provider_calls={n:pr.audits[offsets[n]:] for n,pr in proxies.items()});results.append(row);write(OUT/'cases'/f"{case['id']}.json",row)
            print(json.dumps({k:row.get(k) for k in ['id','http','status','elapsed_ms']}),flush=True)
            assert not any(pr.breach.is_set() for pr in proxies.values()),'Hard cap, no resends'
    finally:
        if proc is not None and proc.poll() is None:proc.terminate();proc.wait(timeout=20)
        if log:log.close()
        for n,pr in proxies.items():write(OUT/'proxies'/f'{n}.json',pr.snapshot());pr.stop()
        write(OUT/'live_results.json',results);write(OUT/'accounting.json',{'gateway_posts':posts,'serialized_image_payloads':image_count[0],'expansion_executed':False})


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','run']);a=p.parse_args();prepare() if a.phase=='prepare' else run()
