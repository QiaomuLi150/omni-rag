"""Frozen <=8-call acceptance for request-wide MiniCPM stage budgeting.

prepare derives the stage counts with CPU VAD only. run sends each declared
request once, through actual search/Omni handlers sharing one process quota.
"""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.post_m16_operational_acceptance import media_identity,write,sha,identity,PYTHON
DATA = eval_data_root(REPO) / 'post_m16_request_budget'
OUT=REPO/'docs/sdd/omni/post_m16_request_budget'
PORTS=dict(embedding=18201,reranker=18202,reasoner=18203,minicpmo=18204,qdrant=16340)


def acceptance_app():
    from api.omni_app import create_app
    from api.routes.search import router
    from api.security import require_api_key
    from fastapi import Depends
    app=create_app()
    app.include_router(router,dependencies=[Depends(require_api_key)])
    return app


def prepare():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',MMR_ASR_BACKEND='minicpm')
    from bench import omni_smoke as sm, dev_bench as db
    import src.audio as audio
    old=json.loads((eval_data_root(REPO)/'post_m16_recovery/plan.json').read_text())
    rows=[]
    for name,family in [('audio_canary','search'),('video_canary','omni')]:
        item=next(r for r in old['requests'] if r['id']==name)
        rows.append(dict(id='budget_'+name,family=family,body=item['body']))
    cv=sm.select('Common Voice',0,1)[0]
    extra=dict(id='budget_transcription',family='search',body=db.build_request(cv,'production'))
    plans=[]
    for row in rows+[extra]:
        key='video' if 'video' in row['body'] else 'audio';path=row['body'][key]
        samples=audio._decode_audio(path);settings=audio.AsrSettings.from_env()
        spans=audio._speech_spans(samples,settings.window_seconds,settings.merge_gap_seconds) if len(samples) else []
        duration=len(samples)/audio.SAMPLE_RATE;speech=sum(e-s for s,e in spans)/audio.SAMPLE_RATE
        transcription=row['id']=='budget_transcription'
        # Mirror the existing recording inspection contract; no model inference.
        from src.gateway.request_media import speech_dominates
        needs_asr=transcription or (speech_dominates(duration,speech) and (key=='video' or duration>30.))
        if needs_asr and not spans and transcription and len(samples):
            spans=audio._fixed_spans(len(samples),int(settings.window_seconds*audio.SAMPLE_RATE))
        windows=[(s,e) for s,e in spans if e-s>=int(.3*audio.SAMPLE_RATE)] if needs_asr else []
        row.update(expected_asr_windows=len(windows),expected_native_final=0 if transcription else 1,
                   expected_calls=len(windows)+(0 if transcription else 1),request_sha256=identity(row['body']),
                   source={'path':path,'sha256':sha(path),'duration_s':duration},vad_windows_s=[[s/audio.SAMPLE_RATE,e/audio.SAMPLE_RATE] for s,e in windows])
        plans.append(row)
    if sum(r['expected_calls'] for r in plans)<=8:
        rows.append(extra)
    rows.append(dict(plans[1],id='budget_insufficient_workload',expected_failure=True,expected_provider_calls=0))
    plan=dict(base_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
              request_limit=4,workload_limit=8,physical_proxy_ceiling=8,requests=rows,
              expected_valid_generations=sum(r['expected_calls'] for r in rows if not r.get('expected_failure')),
              extra_case_included=extra in rows,concurrency=1,retries=0,
              code_hashes={p:sha(REPO/p) for p in ['src/gateway/minicpm_budget.py','src/audio.py','src/minicpmo_client.py','src/gateway/production_controller.py','api/routes/omni.py','api/routes/search.py','src/omni/evidence.py','src/omni/multichannel.py','src/lectures/avsync.py','src/omni/av_wiring.py']})
    assert all(r['expected_calls']<=4 for r in rows if not r.get('expected_failure'))
    assert plan['expected_valid_generations']<=8
    assert (8-plan['expected_valid_generations']) < plans[1]['expected_calls'], 'negative control would fit; refuse accidental extra generations'
    if (DATA/'plan.json').exists():raise RuntimeError('Do not replace frozen plan')
    write(DATA/'plan.json',plan);write(OUT/'plan.json',plan);write(DATA/'transcription_gold_evaluator_only.json',cv)
    print(json.dumps({'requests':len(rows),'expected_calls':[r['expected_calls'] for r in rows], 'valid_generation_total':plan['expected_valid_generations']},indent=2))


def run():
    import httpx
    from bench.omni_pilot import PilotProxy,response_text,app_env
    plan=json.loads((DATA/'plan.json').read_text())
    assert not (DATA/'started.json').exists(),'Never resend this workload'
    for p,h in plan['code_hashes'].items():assert sha(REPO/p)==h,p
    def health():
        with httpx.Client(timeout=5) as c:
            r=c.get('http://127.0.0.1:8004/health');r.raise_for_status();body=r.json()
        assert body['model_id']=='openbmb/MiniCPM-o-4_5' and body['revision']=='503e754207c94da6bb26850b4469f367c9ea3582'
        return body
    write(OUT/'health_before.json',health())
    write(OUT/'gpu_before.json',{'snapshot':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.free,utilization.gpu','--format=csv'],text=True)})
    current=[None]
    class Audit(PilotProxy):
        def _forward(self,method,handler,body):
            row=dict(state='started',case=current[0],method=method,path=handler.path,request_sha256=hashlib.sha256(body).hexdigest())
            if method=='POST' and self.name=='minicpmo':row['media']=media_identity(json.loads(body))
            self.audits.append(row);write(OUT/'wire'/f'{self.name}.json',self.audits)
            t=time.monotonic()
            try:
                status,data,headers=super()._forward(method,handler,body)
                row.update(state='completed',http=status,elapsed_ms=1000*(time.monotonic()-t))
                if method=='POST' and self.name=='minicpmo':row.update(raw_answer=response_text(data),provider_response=json.loads(data))
                return status,data,headers
            finally:write(OUT/'wire'/f'{self.name}.json',self.audits)
    proxies={n:Audit(n,p,('127.0.0.1',8004 if n=='minicpmo' else 6333) if n in {'minicpmo','qdrant'} else None,32,read_only=n=='qdrant',audit=False,timeout=150) for n,p in PORTS.items()}
    for name,p in proxies.items():p.caps['POST']=plan['physical_proxy_ceiling'] if name=='minicpmo' else 0;p.start()
    proc=None;log=None;results=[]
    try:
        key='request-budget-local-acceptance'
        roots=sorted({str(Path(r['source']['path']).parent) for r in plan['requests']})
        env=app_env(key,[Path(p) for p in roots],DATA,production_parity=True)
        for k,n in [('EMBEDDING_SERVICE_URL','embedding'),('RERANKER_SERVICE_URL','reranker'),('GENERATION_SERVICE_URL','reasoner'),('MMR_MINICPMO_BASE_URL','minicpmo'),('QDRANT_URL','qdrant')]:env[k]=f'http://127.0.0.1:{PORTS[n]}'
        env.update(MMR_OUTBOUND_ALLOW_PORTS=','.join(str(p) for p in PORTS.values()),
                   MMR_MINICPM_REQUEST_CALL_BUDGET=str(plan['request_limit']),MMR_MINICPM_WORKLOAD_CALL_BUDGET=str(plan['workload_limit']),MMR_MINICPM_WORKLOAD_ID='post-m16-request-budget-live',
                   MMR_EVAL_MAX_MODEL_CALLS='1',MMR_PROVIDER_MAX_RETRIES='0',MMR_PROVIDER_RESEND_ON_500='0',MMR_OMNI_ASR_FAIL_CLOSED='1',MMR_OMNI_MULTI_ENABLED='0')
        log=open(DATA/'app.log','w')
        proc=subprocess.Popen([str(PYTHON),'-m','uvicorn','research.experiments.post_m16_request_budget_live:acceptance_app','--factory','--host','127.0.0.1','--port','18210'],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        with httpx.Client(timeout=2) as c:
            for _ in range(120):
                if proc.poll() is not None:raise RuntimeError('isolated app exited')
                try:
                    if c.get('http://127.0.0.1:18210/openapi.json').status_code==200:break
                except httpx.HTTPError:pass
                time.sleep(.5)
            else:raise RuntimeError('isolated app startup timeout')
        write(DATA/'started.json',{'plan_sha256':sha(DATA/'plan.json'),'replays_permitted':False})
        for item in plan['requests']:
            current[0]=item['id'];path=OUT/'cases'/f"{item['id']}.json"
            assert not path.exists()
            row={'state':'started','id':item['id'],'request_sha256':item['request_sha256']};write(path,row)
            before=len(proxies['minicpmo'].audits);t=time.monotonic()
            with httpx.Client(timeout=150) as c:
                r=c.post('http://127.0.0.1:18210/v1/'+('search' if item['family']=='search' else 'omni/ask'),json=item['body'],headers={'Authorization':f'Bearer {key}','X-Request-ID':item['id'],'X-Request-Timeout':'120'})
            raw=r.json();write(DATA/'responses'/f"{item['id']}.json",raw)
            envelope=raw.get('details') if r.status_code!=200 else raw;envelope=envelope if isinstance(envelope,dict) else raw
            native=envelope.get('native') or envelope;metrics=native.get('telemetry') or native.get('metrics') or {}
            budget=metrics.get('minicpm_request_budget') or (envelope.get('model_calls') or {}).get('minicpm_stage_budget')
            calls=[x for x in proxies['minicpmo'].audits[before:] if x['method']=='POST']
            row.update(state='completed',http=r.status_code,elapsed_ms=1000*(time.monotonic()-t),status=envelope.get('status'),error_code=raw.get('error_code'),answer=envelope.get('answer'),route=metrics.get('route_selected'),budget=budget,actual_provider_calls=len(calls),provider_calls=calls,usage=native.get('usage'),public_model_calls=envelope.get('model_calls'),citations=envelope.get('citations'))
            row['health_after']=health();write(path,row);results.append(row)
            assert budget is not None and budget['attempted']==len(calls), 'provider accounting mismatch'
            if item.get('expected_failure'):
                assert len(calls)==0 and envelope.get('outcome')=='FAILED', 'quota exhaustion was not pre-dispatch'
            else:
                assert r.status_code==200 and len(calls)==item['expected_calls'] and budget['completed']==len(calls), 'valid stage plan failed'
            assert budget['outstanding_reserved']==0 and budget['workload']['reserved']==0
            assert not any(p.breach.is_set() for p in proxies.values()),'external proxy had to refuse a call'
            print(json.dumps({'id':item['id'],'http':r.status_code,'calls':len(calls),'planned':budget['planned'],'denied':budget['denied']}),flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        if log:log.close()
        for n,p in proxies.items():write(OUT/'proxies'/f'{n}.json',p.snapshot());p.stop()
        write(OUT/'live_results.json',results)
        try:write(OUT/'health_after.json',health())
        except Exception as e:write(OUT/'health_after.json',{'error':str(e)})
        write(OUT/'gpu_after.json',{'snapshot':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.free,utilization.gpu','--format=csv'],text=True)})


def confirm():
    """One post-change canary and a zero-call control, within the original eight."""
    global DATA, OUT
    import xml.etree.ElementTree as ET
    suites=ET.parse(DATA/'strict_cpu.xml').getroot().findall('testsuite')
    assert sum(int(s.get('tests',0)) for s in suites)==381
    assert all(int(s.get('failures',0))+int(s.get('errors',0))+int(s.get('skipped',0))==0 for s in suites)
    original=json.loads((DATA/'plan.json').read_text())
    old_results=json.loads((OUT/'live_results.json').read_text())
    assert sum(r['actual_provider_calls'] for r in old_results)==6
    first=dict(original['requests'][0],id='budget_final_audio')
    denied=dict(original['requests'][-1],id='budget_final_insufficient_workload')
    code_hashes={p:sha(REPO/p) for p in original['code_hashes']}
    amendment=dict(original_live_generations=6,reason='Observer reservation and denial-telemetry closure after the first live segment; no original request is replayed or repaired',
                   remaining_authorized_ceiling=2,expected_new_generations=1,combined_expected_generations=7,
                   changes={p:{'initial':original['code_hashes'][p],'final':h} for p,h in code_hashes.items() if h!=original['code_hashes'][p]})
    write(OUT/'final_code_confirmation_amendment.json',amendment)
    DATA=DATA/'final_confirmation';OUT=OUT/'final_confirmation'
    DATA.mkdir(parents=True,exist_ok=True)
    plan=dict(original,requests=[first,denied],workload_limit=2,physical_proxy_ceiling=2,expected_valid_generations=1,
              code_hashes=code_hashes,parent_generations_already_used=6)
    assert not (DATA/'plan.json').exists(),'Final confirmation is single-attempt only'
    write(DATA/'plan.json',plan);write(OUT/'plan.json',plan)
    run()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','run','confirm']);a=p.parse_args()
    {'prepare':prepare,'run':run,'confirm':confirm}[a.phase]()
