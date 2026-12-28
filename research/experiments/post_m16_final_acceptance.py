"""Validation-only final modality matrix. No production changes or resends.

prepare freezes consumed requests/media/configuration. run uses existing real
handlers and hard-capped providers. Offline reconciliation is a separate script.
"""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.post_m16_operational_acceptance import write,sha,identity,media_identity,PYTHON
DATA = eval_data_root(REPO) / 'post_m16_final_acceptance'
OUT=REPO/'docs/sdd/omni/post_m16_final_acceptance'
PORTS=dict(embedding=18301,reranker=18302,reasoner=18303,minicpmo=18304,qdrant=16341)
LIVE=dict(embedding=8001,reranker=8002,reasoner=8003,minicpmo=8004,qdrant=6333)
CAPS=dict(embedding=12,reranker=12,reasoner=8,minicpmo=8,qdrant=80)
PINS={8001:('Qwen/Qwen3-VL-Embedding-2B','9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda'),8002:('Qwen/Qwen3-VL-Reranker-2B','4bd860ac4f15ad1897a214615cccc700f8f71818'),8003:('Qwen/Qwen3.5-9B','c202236235762e1c871ad0ccb60c8ee5ba337b9a')}


def observe_response_json(row, data, headers, inspect):
    """Inspect a decoded copy; observers cannot turn valid replies into errors.

    The caller still forwards the original compressed bytes and headers. Native
    payload authorization remains a separate fail-closed pre-forward gate.
    """
    try:
        encoding=next((v for k,v in headers.items() if k.lower()=='content-encoding'),'identity').lower()
        if encoding=='gzip':
            import gzip
            decoded=gzip.decompress(data)
        elif encoding in {'','identity'}:
            decoded=data
        else:
            raise ValueError('Unsupported observation encoding: '+encoding)
        inspect(json.loads(decoded))
    except Exception as exc:
        row['response_observation_error']=type(exc).__name__+': '+str(exc)
        row['response_observation_status']='UNAVAILABLE'
    else:
        row['response_observation_status']='RECORDED'


def acceptance_app():
    from api.omni_app import create_app
    from api.routes.search import router
    from api.security import require_api_key
    from fastapi import Depends
    from src.gateway.minicpm_budget import budget_scope,MiniCPMRequestBudget
    import inspect
    app=create_app();app.include_router(router,dependencies=[Depends(require_api_key)])
    write(DATA/('loaded_'+os.environ['FINAL_ACCEPTANCE_PROFILE']+'.json'),{
        'pid':os.getpid(),'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        'budget_module_file':inspect.getsourcefile(MiniCPMRequestBudget),
        'budget_module_sha256':sha(inspect.getsourcefile(MiniCPMRequestBudget)),
        'budget_scope_bytecode_sha256':hashlib.sha256(budget_scope.__wrapped__.__code__.co_code).hexdigest(),
        'environment':{k:v for k,v in os.environ.items() if k in {'MMR_MINICPM_REQUEST_CALL_BUDGET','MMR_MINICPM_WORKLOAD_CALL_BUDGET','MAX_ACTIVE_REQUESTS','MAX_QUEUED_REQUESTS','REQUEST_DEADLINE_SECONDS','MMR_RERANK_IMAGES','MMR_MEDIA_ROOTS','MMR_CORPUS_MEDIA_CHECK','MMR_READER_TYPED_CONTRACT','MMR_READER_ANSWER_CONTRACT','MMR_CORPUS_REGISTRY'}}})
    return app


def prepare():
    from bench import dev_bench as db, omni_smoke as sm
    from PIL import Image
    from src.audio import _decode_audio,_speech_spans,AsrSettings,SAMPLE_RATE
    original=json.loads((eval_data_root(REPO)/'post_m16_recovery/plan.json').read_text())
    old={r['id']:r for r in original['requests']}
    labels=json.loads((eval_data_root(REPO)/'post_m16_recovery/labels_evaluator_only.json').read_text())
    rows=[];gold={}
    def add(name,body,family='search',profile='default',label=None,**extra):
        rows.append(dict(id=name,body=body,family=family,profile=profile,request_sha256=identity(body),**extra))
        if label is not None:gold[name]=label
    add('text_retrieval',old['text_retrieval']['body'],label=labels['text_retrieval'])
    body=dict(old['text_retrieval']['body'],retrieval_only=False)
    add('text_corpus_answer',body)
    for name in ['text_qa','omni_text_qa']:add(name,old[name]['body'],family=old[name]['family'],label=labels[name])
    irrelevant=dict(old['text_retrieval']['body'],query=old['image_qa']['body']['query'],retrieval_only=False)
    add('irrelevant_corpus_query',irrelevant,control='cross_domain_query',label={'note':'Existing DocVQA question over NFCorpus, no invented answer gold'})
    for name in ['image_retrieval','image_qa','omni_image_qa']:
        add(name,old[name]['body'],family=old[name]['family'],label=labels[name])
    for name in ['audio_retrieval_0','audio_retrieval_1','audio_canary','omni_audio_qa']:
        add(name,old[name]['body'],family=old[name]['family'],label=labels[name],expected_mini=1 if name in {'audio_canary','omni_audio_qa'} else 0)
    cv=sm.select('Common Voice',0,1)[0]
    add('speech_transcription',db.build_request(cv,'production'),label=cv,expected_mini=1)
    add('video_retrieval',old['video_retrieval']['body'],label=labels['video_retrieval'])
    add('video_qa',old['video_canary']['body'],family='omni',label=labels['video_canary'],expected_mini=4)
    add('budget_denied_video',old['video_canary']['body'],family='omni',expected_mini=0,control='workload_budget')
    add('deadline_control',old['deadline_control']['body'],deadline='0.001',control='deadline',expected_mini=0)
    add('empty_evidence_control',old['empty_evidence_control']['body'],control='no_evidence',expected_mini=0)
    add('joint_unsupported',old['omni_joint_unsupported_control']['body'],family='omni',control='unsupported_joint',expected_mini=0)
    # Existing documented mode only; a functional transport check, not a policy optimization/comparison.
    add('native_image_rerank',old['image_retrieval']['body'],profile='native_rerank',label=labels['image_retrieval'],expected_mini=0,requires_native_rerank=True)
    assert len(rows)==20
    manifest=[];roots=set();seen=set();bad=[]
    for row in rows:
        for kind in ['image','audio','video']:
            path=row['body'].get(kind)
            if not path:continue
            p=Path(path).resolve(strict=True);roots.add(str(p.parent))
            if str(p) not in seen:manifest.append(dict(path=str(p),kind=kind,sha256=sha(p),bytes=p.stat().st_size));seen.add(str(p))
    image_root=(REPO.parent/'data/vidore_cache/images').resolve();roots.add(str(image_root))
    for p in sorted(image_root.glob('*')):
        if not p.is_file():continue
        try:
            with Image.open(p) as im:im.verify()
            manifest.append(dict(path=str(p),kind='corpus_image',id=p.stem,sha256=sha(p),bytes=p.stat().st_size))
        except Exception as e:bad.append(dict(path=str(p),error=type(e).__name__))
    # Existing corpus source/frame roots, never an unrestricted ancestor.
    for root in [(REPO.parent/'eval/benchmarks/msrvtt_p7_9/frames').resolve(),(REPO.parent/'eval/benchmarks/msrvtt_p7_9/videos').resolve()]:
        assert root.is_dir();roots.add(str(root))
    video=next(m for m in manifest if m['kind']=='video');os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['HF_HUB_OFFLINE']='1'
    samples=_decode_audio(video['path']);settings=AsrSettings.from_env();spans=_speech_spans(samples,settings.window_seconds,settings.merge_gap_seconds)
    spans=[(s,e) for s,e in spans if e-s>=int(.3*SAMPLE_RATE)]
    assert len(spans)==3,'Frozen video plan changed; do not infer a four-call plan blindly'
    registry=json.loads((REPO/'config/corpus_registry.json').read_text());registry['scopes'].update(json.loads((REPO/'config/m16b_audio_eval_registry.json').read_text())['scopes'])
    assert not (DATA/'plan.json').exists(),'Frozen plan already exists'
    write(DATA/'registry.json',registry);write(DATA/'media_manifest.json',manifest);write(DATA/'gold_evaluator_only.json',gold)
    sources=['src/gateway/minicpm_budget.py','src/gateway/production_controller.py','src/audio.py','src/minicpmo_client.py','api/routes/omni.py','api/routes/search.py','config/runtime.env','config/corpus_registry.json','config/model_services.yaml']
    plan=dict(base_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),requests=rows,
              gateway_http_ceiling=24,workload_posts=20,metadata_gets=4,call_caps=CAPS,
              mini_request_limit=4,mini_workload_limit=8,expected_mini_generations=7,
              media_roots=sorted(roots),media_manifest_sha256=sha(DATA/'media_manifest.json'),
              video_vad_windows_s=[[s/SAMPLE_RATE,e/SAMPLE_RATE] for s,e in spans],
              default_profile={'MMR_RERANK_IMAGES':'none','reader_policy':'unchanged deployment defaults'},
              native_profile={'MMR_RERANK_IMAGES':'all','purpose':'existing opt-in native reranker transport only; retrieval-only; MiniCPM quota zero'},
              code_configuration_sha256={p:sha(REPO/p) for p in sources},concurrency=1,retries=0,shared_qdrant_writes=0)
    write(DATA/'plan.json',plan);write(OUT/'plan.json',plan)
    write(OUT/'media_preflight.json',{'files':len(manifest),'corpus_images':sum(x['kind']=='corpus_image' for x in manifest),'bytes':sum(x['bytes'] for x in manifest),'invalid_excluded':bad,'manifest_sha256':plan['media_manifest_sha256'],'requested_assets':[m for m in manifest if m['kind']!='corpus_image'],'native_image_validation':'Full actual image decode before proxy forwarding; any undeclared/corrupt image fails the whole request'})
    print(json.dumps({'workload_posts':20,'metadata_gets':4,'caps':CAPS,'media_files':len(manifest)},indent=2))


def run():
    import httpx
    from bench.omni_pilot import PilotProxy,app_env,response_text
    from src.gateway.native_media_integrity import image_identity
    plan=json.loads((DATA/'plan.json').read_text());assert not (DATA/'started.json').exists(),'Never resend this workload'
    for p,h in plan['code_configuration_sha256'].items():assert sha(REPO/p)==h,p
    assert sha(DATA/'media_manifest.json')==plan['media_manifest_sha256']
    media=json.loads((DATA/'media_manifest.json').read_text());allowed={m['sha256']:m for m in media if m['kind'] in {'image','corpus_image'}}
    with httpx.Client(timeout=5) as c:
        identities={}
        for port,(model,rev) in PINS.items():
            response=c.get(f'http://127.0.0.1:{port}/v1/models');response.raise_for_status();d=response.json()
            assert any(x['id']==model and Path(x.get('root','')).name==rev for x in d['data']);identities[str(port)]=d
        r=c.get('http://127.0.0.1:8004/health');r.raise_for_status();mini_before=r.json()
        assert mini_before['model_id']=='openbmb/MiniCPM-o-4_5' and mini_before['revision']=='503e754207c94da6bb26850b4469f367c9ea3582' and mini_before['physical_gpu']==5
        r=c.get('http://127.0.0.1:6333/healthz');r.raise_for_status()
        registry=json.loads((DATA/'registry.json').read_text());corpora={}
        for scope,dimension in [('nfcorpus_dev_p30c',2048),('vidore_dev',2048),('msrvtt_dev',2048),('m16b_audio_eval',512)]:
            spec=registry['scopes'][scope];assert spec['request_selectable']
            r=c.get('http://127.0.0.1:6333/collections/'+spec['collection_name']);r.raise_for_status();info=r.json()['result']
            assert info['config']['params']['vectors'][spec['dense_vector_name']]['size']==dimension
            corpora[scope]={'collection':spec['collection_name'],'dimension':dimension,'points_count':info['points_count'],'authorization_mode':spec['authorization_mode']}
        write(OUT/'corpus_preflight.json',corpora)
    write(OUT/'model_preflight.json',identities | {'8004':mini_before})
    current=[None];profile_now=[None]
    class Audit(PilotProxy):
        def _forward(self,method,handler,body):
            row=dict(state='started',case=current[0],profile=profile_now[0],method=method,path=handler.path,request_sha256=hashlib.sha256(body).hexdigest(),forward_started=False)
            try:
                if method=='POST' and self.name!='qdrant':
                    payload=json.loads(body);row.update(media=media_identity(payload),model=payload.get('model'))
                    imgs=[]
                    def walk(v):
                        if isinstance(v,dict):
                            if v.get('type')=='image_url':
                                uri=v['image_url']['url'];assert uri.startswith('data:image/')
                                ident=image_identity(base64.b64decode(uri.split(',',1)[1],validate=True));assert ident['sha256'] in allowed,'Unauthorized native image'
                                ident['authorized_source_id']=allowed[ident['sha256']].get('id');imgs.append(ident)
                            for x in v.values():walk(x)
                        elif isinstance(v,list):
                            for x in v:walk(x)
                    walk(payload);row['native_images']=imgs
                    if current[0]=='native_image_rerank' and self.name=='reranker':assert imgs,'Required native reranker pixels missing'
                self.audits.append(row);write(OUT/'wire'/f'{self.name}.json',self.audits)
                row['forward_started']=True;t=time.monotonic();status,data,headers=super()._forward(method,handler,body)
                row.update(state='completed',http=status,elapsed_ms=1000*(time.monotonic()-t))
                if self.name in {'reasoner','minicpmo'} and method=='POST':
                    observe_response_json(row,data,headers,lambda parsed:row.update(raw_answer=response_text(json.dumps(parsed).encode()),provider_response=parsed))
                if self.name=='qdrant' and method=='POST':
                    # Retain source identity/locator hashes, never source text or vectors.
                    def inspect_qdrant(decoded):
                        entries=[]
                        def points(v):
                            if isinstance(v,dict):
                                if isinstance(v.get('payload'),dict):
                                    p=v['payload'];entry={'point_id':v.get('id'),'payload_identity':{k:p.get(k) for k in ['item_id','candidate_id','video_id','source_id','parent_id','start_timestamp','end_timestamp'] if p.get(k)is not None},'media':[]}
                                    for k in ['image_path','frame_paths','video_path']:
                                        values=p.get(k) or [];values=values if isinstance(values,list) else [values]
                                        for value in values:
                                            if not isinstance(value,str):continue
                                            f=Path(value).resolve()
                                            if any(f.is_relative_to(Path(root)) for root in plan['media_roots']) and f.is_file():
                                                entry['media'].append(dict(field=k,path=value,sha256=sha(f)))
                                    entries.append(entry)
                                for x in v.values():points(x)
                            elif isinstance(v,list):
                                for x in v:points(x)
                        points(decoded);row['returned_identities']=entries
                    observe_response_json(row,data,headers,inspect_qdrant)
                return status,data,headers
            except Exception as e:
                row.update(state='unresolved' if row['forward_started'] else 'blocked_before_forward',error=type(e).__name__+': '+str(e));raise
            finally:
                if row not in self.audits:self.audits.append(row)
                write(OUT/'wire'/f'{self.name}.json',self.audits)
    proxies={n:Audit(n,p,('127.0.0.1',LIVE[n]),CAPS[n]+48,read_only=n=='qdrant',audit=False,timeout=150) for n,p in PORTS.items()}
    for n,p in proxies.items():p.caps['POST']=CAPS[n];p.caps['GET']=48;p.start()
    total_http=[0];results=[];proc=None;log=None
    def call(method,path,**kwargs):
        assert total_http[0]<24,'Gateway HTTP ceiling';total_http[0]+=1
        with httpx.Client(timeout=150) as c:return c.request(method,'http://127.0.0.1:18310'+path,**kwargs)
    try:
        write(DATA/'started.json',{'plan_sha256':sha(DATA/'plan.json'),'no_replays':True})
        for profile in ['default','native_rerank']:
            profile_now[0]=profile;key='final-modality-local-acceptance';headers={'Authorization':f'Bearer {key}'}
            env=app_env(key,[Path(p) for p in plan['media_roots']],DATA,production_parity=True)
            for k,n in [('EMBEDDING_SERVICE_URL','embedding'),('RERANKER_SERVICE_URL','reranker'),('GENERATION_SERVICE_URL','reasoner'),('MMR_MINICPMO_BASE_URL','minicpmo'),('QDRANT_URL','qdrant')]:env[k]=f'http://127.0.0.1:{PORTS[n]}'
            env.update(FINAL_ACCEPTANCE_PROFILE=profile,MMR_OUTBOUND_ALLOW_PORTS=','.join(str(p) for p in PORTS.values()),MMR_CORPUS_REGISTRY=str(DATA/'registry.json'),MMR_NATIVE_AUDIO_COLLECTION='m16b_clotho_audio_eval_v1',
                MMR_CORPUS_MEDIA_CHECK='1',MMR_MINICPM_REQUEST_CALL_BUDGET='4',MMR_MINICPM_WORKLOAD_CALL_BUDGET='8' if profile=='default' else '0',MMR_MINICPM_WORKLOAD_ID='final-four-modality',
                MMR_EVAL_MAX_MODEL_CALLS='1',MMR_PROVIDER_MAX_RETRIES='0',MMR_PROVIDER_RESEND_ON_500='0',MMR_OMNI_ASR_FAIL_CLOSED='1',MMR_OMNI_MULTI_ENABLED='0',MMR_READER_OBSERVABILITY='1',MMR_READER_FINGERPRINT_KEY='final-four-modality')
            # Preserve the declared existing frames-plus-ASR and public reader policies;
            # do not inherit unrelated evaluator dump/gate settings.
            for name in ['MMR_NATIVE_MEDIA_GATE_FILE','MMR_READER_PRIVATE_RECORD_DIR','MMR_OMNI_RECORD_DIR']:
                env.pop(name,None)
            env.update(MMR_NATIVE_JOINT_AV='0',MMR_TEMPORAL_VIDEO_HANDOFF='0')
            if profile=='native_rerank':env['MMR_RERANK_IMAGES']='all'
            for row in media:
                if row['kind']!='corpus_image':assert sha(row['path'])==row['sha256'],'Requested native media changed'
            write(OUT/('effective_'+profile+'.json'),{k:v for k,v in env.items() if k.startswith('MMR_') and not any(s in k for s in ['KEY','TOKEN','SECRET'])} | {'profile':profile,'ports':PORTS})
            import socket
            with socket.socket() as sock:
                sock.settimeout(.2);assert sock.connect_ex(('127.0.0.1',18310))!=0,'Isolated gateway port is occupied; never interrupt its owner'
            log=open(DATA/(profile+'_app.log'),'w');proc=subprocess.Popen([str(PYTHON),'-m','uvicorn','research.experiments.post_m16_final_acceptance:acceptance_app','--factory','--host','127.0.0.1','--port','18310'],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            import socket
            for _ in range(160):
                assert proc.poll() is None,'Gateway startup exited'
                with socket.socket() as s:
                    s.settimeout(.2)
                    if s.connect_ex(('127.0.0.1',18310))==0:break
                time.sleep(.5)
            else:raise RuntimeError('Gateway startup timeout')
            loaded=json.loads((DATA/('loaded_'+profile+'.json')).read_text());assert loaded['pid']==proc.pid
            listener=subprocess.check_output(['ss','-ltnp','( sport = :18310 )'],text=True);assert ('pid='+str(proc.pid)+',') in listener
            write(OUT/('loaded_'+profile+'.json'),loaded | {'listener':listener})
            r=call('GET','/openapi.json');r.raise_for_status()
            if profile=='default':
                r=call('GET','/v1/omni/capabilities',headers=headers);write(OUT/'capabilities.json',r.json());r.raise_for_status()
            for item in [r for r in plan['requests'] if r['profile']==profile]:
                current[0]=item['id'];path=OUT/'cases'/f"{item['id']}.json";assert not path.exists()
                offsets={n:len(p.audits) for n,p in proxies.items()};row=dict(id=item['id'],state='started',family=item['family'],profile=profile,request_sha256=item['request_sha256']);write(path,row)
                t=time.monotonic()
                try:
                    response=call('POST','/v1/'+('search' if item['family']=='search' else 'omni/ask'),json=item['body'],headers=dict(headers,**{'X-Request-ID':'final_'+item['id'],'X-Request-Timeout':item.get('deadline','120')}))
                    raw=response.json();write(DATA/'responses'/f"{item['id']}.json",raw);row.update(state='completed',http=response.status_code,elapsed_ms=1000*(time.monotonic()-t))
                except Exception as e:row.update(state='unresolved',error=type(e).__name__+': '+str(e))
                row['provider_calls']={n:[x for x in p.audits[offsets[n]:] if x['method']=='POST'] for n,p in proxies.items()}
                write(path,row);results.append(row);print(json.dumps({'id':item['id'],'http':row.get('http'),'calls':{n:len(c) for n,c in row['provider_calls'].items()}}),flush=True)
                if row['provider_calls']['minicpmo']:
                    with httpx.Client(timeout=5) as c:
                        h=c.get('http://127.0.0.1:8004/health');write(OUT/('mini_after_'+item['id']+'.json'),{'http':h.status_code,'body':h.json() if h.status_code==200 else None});h.raise_for_status()
                assert not any(p.breach.is_set() for p in proxies.values()),'Provider ceiling or read-only guard reached; stop without resends'
            if profile=='default':
                r=call('GET','/metrics',headers=headers);r.raise_for_status();(OUT/'admission_metrics.txt').write_text(r.text)
            proc.terminate();proc.wait(timeout=20);proc=None;log.close();log=None
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        if log:log.close()
        for n,p in proxies.items():write(OUT/'proxies'/f'{n}.json',p.snapshot());p.stop()
        write(OUT/'live_results.json',results);write(OUT/'gateway_accounting.json',{'completed_or_attempted_http':total_http[0],'ceiling':24,'workload_cases':len(results)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','run']);a=p.parse_args();prepare() if a.phase=='prepare' else run()
