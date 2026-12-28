"""Bounded corpus correctness acceptance; observer is reusable by offline tests."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import base64
import hashlib
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bench.omni_pilot import PilotProxy
from research.experiments.post_m16_final_acceptance import observe_response_json

OUT = REPO / 'docs/sdd/omni/post_m16_corpus_transport'
DATA = eval_data_root(REPO) / 'post_m16_corpus_transport'
CAPS = dict(embedding=10, reranker=8, reasoner=2, minicpmo=0, qdrant=40)
PORTS = dict(embedding=18401, reranker=18402, reasoner=18403, minicpmo=18404, qdrant=16342)
LIVE = dict(embedding=8001, reranker=8002, reasoner=8003, minicpmo=8004, qdrant=6333)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n')


def point_summary(value, roots):
    """No source text/vectors. Read media files only inside approved roots."""
    rows = []
    def walk(v):
        if isinstance(v, dict):
            if isinstance(v.get('payload'), dict):
                p = v['payload']
                row = dict(point_id=v.get('id'), score=v.get('score'), identities={k:p[k] for k in ['item_id','candidate_id','source_id','video_id','asset_filename','start_timestamp','end_timestamp','p30c_scope'] if k in p}, media=[])
                for key in ['image_path','asset_path','frame_paths','video_path']:
                    paths = p.get(key) or []
                    for s in paths if isinstance(paths, list) else [paths]:
                        if not isinstance(s, str):
                            continue
                        path = Path(s).resolve()
                        allowed = any(path.is_relative_to(Path(root).resolve()) for root in roots)
                        row['media'].append(dict(field=key, path=s, authorized=allowed, sha256=sha(path.read_bytes()) if allowed and path.is_file() else None))
                rows.append(row)
            for child in v.values():
                walk(child)
        elif isinstance(v, list):
            for child in v:
                walk(child)
    walk(value)
    return rows


def reranker_summary(value):
    """vLLM may echo documents and base64 images; keep scores/indices only."""
    return {k:value[k] for k in ['id','model','usage'] if k in value} | {
        'results':[{k:r[k] for k in ['index','relevance_score','score'] if k in r}
                   for r in value.get('results',value.get('data',[]))]}


class CorpusObserver(PilotProxy):
    def __init__(self, *args, roots=(), allowed_images=None, on_record=None, case=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.roots = roots
        self.allowed_images = allowed_images or {}
        self.on_record = on_record
        self.case = case or (lambda: 'metadata')

    def _forward(self, method, handler, body):
        row = dict(case=self.case(), method=method, path=handler.path,
                   request_sha256=sha(body), forward_started=False)
        if method=='POST':
            if self.name=='qdrant':
                try:
                    payload=json.loads(body)
                    row['query_parameters']={k:v for k,v in payload.items() if k not in {'query','vector'}}
                except (ValueError,AttributeError):
                    row['request_observation_status']='UNAVAILABLE'
            elif self.name=='reranker':
                payload=json.loads(body)
                documents=payload.get('documents',payload.get('text_2',[]))
                row['request_summary']={'model':payload.get('model'),'top_n':payload.get('top_n'),
                    'query_sha256':sha(str(payload.get('query',payload.get('text_1'))).encode()),
                    'documents':[{'index':i,'sha256':sha(json.dumps(d,sort_keys=True).encode()),'representation':'native_parts' if isinstance(d,dict) else 'text'} for i,d in enumerate(documents)]}
        # Security gate is before dispatch; unlike response observation it may refuse.
        if method == 'POST' and self.name != 'qdrant':
            from src.gateway.native_media_integrity import image_identity
            row['native_images'] = []
            def walk(value):
                if isinstance(value, dict):
                    if value.get('type') == 'image_url':
                        uri = value['image_url']['url']
                        assert uri.startswith('data:image/'), 'Only frozen data-image payloads permitted'
                        image = image_identity(base64.b64decode(uri.split(',', 1)[1], validate=True))
                        assert image['sha256'] in self.allowed_images, 'Image outside frozen authorized corpus'
                        image['source_file'] = self.allowed_images[image['sha256']]
                        row['native_images'].append(image)
                    for v in value.values(): walk(v)
                elif isinstance(value, list):
                    for v in value: walk(v)
            walk(json.loads(body))
        self.audits.append(row)
        t0 = time.monotonic()
        try:
            row['forward_started'] = True
            status, raw, headers = super()._forward(method, handler, body)
        except Exception as exc:
            row.update(transport_error=type(exc).__name__, elapsed_ms=1000*(time.monotonic()-t0))
            if self.on_record: self.on_record(self.audits)
            raise
        row.update(upstream_http=status, returned_http=status, response_sha256=sha(raw),
                   response_bytes=len(raw), content_encoding=next((v for k,v in headers.items() if k.lower()=='content-encoding'),None),
                   forwarded_content_length=len(raw), elapsed_ms=1000*(time.monotonic()-t0))
        def inspect(value):
            if self.name == 'qdrant':
                row['points'] = point_summary(value, self.roots)
            elif self.name == 'reranker':
                row['scores'] = reranker_summary(value)
            elif self.name == 'reasoner':
                row['usage'] = value.get('usage')
                row['provider_response_id'] = value.get('id')
        observe_response_json(row, raw, headers, inspect)
        if self.on_record:
            try:
                self.on_record(self.audits)
            except Exception as exc:
                row['recording_error'] = type(exc).__name__
        return status, raw, headers


def acceptance_app():
    from api.omni_app import create_app
    from api.routes.search import router
    from api.security import require_api_key
    from fastapi import Depends
    import os
    app=create_app();app.include_router(router,dependencies=[Depends(require_api_key)])
    write(DATA/'loaded_app.json',{'pid':os.getpid(),'profile':os.environ['CORPUS_PROFILE'],
                                'code_sha256':{p:sha((REPO/p).read_bytes()) for p in ['src/gateway/production_controller.py','src/gateway/native_audio.py','src/search/retrieval_errors.py','research/experiments/post_m16_corpus_transport.py']}})
    return app


def prepare():
    import subprocess
    old=REPO/'docs/sdd/omni/post_m16_final_acceptance'
    previous=json.loads((old/'plan.json').read_text());cases={c['id']:c for c in previous['requests']}
    requested=[]
    for name,profile in [('text_retrieval','default'),('text_corpus_answer','default'),('image_retrieval','default'),
                         ('native_image_rerank','native'),('audio_retrieval_0','default'),('video_retrieval','default'),
                         ('empty_evidence_control','default'),('audio_scope_failure_control','default')]:
        body=cases['audio_retrieval_0' if name=='audio_scope_failure_control' else name]['body']
        requested.append(dict(id=name,request_id='corpus_transport_v1_'+name,profile=profile,body=body,request_sha256=sha(json.dumps(body,sort_keys=True).encode()),
                              injected_fault='isolated_audio_qdrant_503' if name=='audio_scope_failure_control' else None))
    roots=previous['media_roots']
    manifest=json.loads((DATA.parent/'post_m16_final_acceptance/media_manifest.json').read_text())
    allowed={m['sha256']:m['path'] for m in manifest if m['kind']=='corpus_image'}
    for h,p in allowed.items():assert sha(Path(p).read_bytes())==h
    assert not (DATA/'plan.json').exists(),'Plan already frozen; no resends'
    registry=json.loads((REPO/'config/corpus_registry.json').read_text())
    registry['scopes'].update(json.loads((REPO/'config/m16b_audio_eval_registry.json').read_text())['scopes'])
    write(DATA/'registry.json',registry);write(DATA/'allowed_images.json',allowed)
    plan=dict(base_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),requests=requested,post_caps=CAPS,
              gateway_post_ceiling=8,mini_generations=0,clap_text_encoding_ceiling=2,media_roots=roots,
              profiles={'default':{'MMR_RERANK_IMAGES':'none'},'native':{'MMR_RERANK_IMAGES':'all'}},
              configuration_sha256={p:sha((REPO/p).read_bytes()) for p in ['config/runtime.env','config/corpus_registry.json','config/model_services.yaml']},
              historical_original_plan_sha256=sha((old/'plan.json').read_bytes()),retries=0,qdrant_writes=0)
    write(DATA/'plan.json',plan);write(OUT/'plan.json',plan)
    print('Frozen 8 new POSTs; caps '+json.dumps(CAPS)+'; zero MiniCPM, two bounded CPU CLAP encodings')


def metadata_gate():
    """One compressed read through the exact corrected observer, no inference."""
    import http.client
    import gzip
    assert not (DATA/'metadata_started.json').exists(),'Metadata probe already consumed'
    write(DATA/'metadata_started.json',{'started':True})
    p=CorpusObserver('qdrant',0,('127.0.0.1',6333),1,read_only=True).start()
    try:
        c=http.client.HTTPConnection('127.0.0.1',p.port,timeout=10)
        c.request('GET','/collections',headers={'Accept-Encoding':'gzip'})
        r=c.getresponse();raw=r.read();headers=dict(r.getheaders());c.close()
        row=p.audits[0]
        assert r.status==row['upstream_http']==200
        assert r.getheader('Content-Encoding')=='gzip'
        assert r.getheader('Content-Length')==str(len(raw))
        assert sha(raw)==row['response_sha256']
        assert row['response_observation_status']=='RECORDED'
        assert isinstance(json.loads(gzip.decompress(raw))['result']['collections'],list)
        write(OUT/'metadata_gate.json',dict(passed=True,model_calls=0,http=r.status,headers=headers,observer=row,wire_sha256=sha(raw),raw_magic=raw[:2].hex()))
        print('Compressed metadata passthrough PASS; zero inference')
    finally:p.stop()


def run():
    import os
    import socket
    import subprocess
    import httpx
    from bench.omni_pilot import app_env
    from research.experiments.post_m16_final_acceptance import PINS
    plan=json.loads((DATA/'plan.json').read_text())
    assert json.loads((OUT/'metadata_gate.json').read_text())['passed']
    assert not (DATA/'started.json').exists(),'Do not resend this allocation'
    for p,h in plan['configuration_sha256'].items():assert sha((REPO/p).read_bytes())==h
    # Read-only pinned identity and availability probes before model-bearing work.
    health={}
    with httpx.Client(timeout=10) as c:
        for port,(model,revision) in PINS.items():
            r=c.get(f'http://127.0.0.1:{port}/v1/models');r.raise_for_status();d=r.json()
            assert any(m['id']==model and Path(m.get('root','')).name==revision for m in d['data'])
            health[str(port)]=d
        r=c.get('http://127.0.0.1:8004/health');r.raise_for_status();health['8004']=r.json()
        r=c.get('http://127.0.0.1:6333/healthz');r.raise_for_status();health['6333']=r.text
    write(OUT/'model_preflight.json',health)
    allowed=json.loads((DATA/'allowed_images.json').read_text());current=['metadata']
    proxies={n:CorpusObserver(n,p,('127.0.0.1',LIVE[n]) if CAPS[n] else None,CAPS[n]+32,
                read_only=n=='qdrant',roots=plan['media_roots'],allowed_images=allowed,
                case=lambda:current[0],on_record=lambda rows,n=n:write(OUT/'wire'/f'{n}.json',rows),timeout=100) for n,p in PORTS.items()}
    results=[];proc=None;log=None;posts=0
    try:
        for n,p in proxies.items():p.caps['POST']=CAPS[n];p.caps['GET']=32;p.start()
        write(DATA/'started.json',{'plan_sha256':sha((DATA/'plan.json').read_bytes()),'retries':0})
        for profile in ['default','native']:
            env=app_env('corpus-transport-isolated',[Path(p) for p in plan['media_roots']],DATA,production_parity=True)
            for key,n in [('EMBEDDING_SERVICE_URL','embedding'),('RERANKER_SERVICE_URL','reranker'),('GENERATION_SERVICE_URL','reasoner'),('MMR_MINICPMO_BASE_URL','minicpmo'),('QDRANT_URL','qdrant')]:env[key]=f'http://127.0.0.1:{PORTS[n]}'
            env.update(CORPUS_PROFILE=profile,MMR_OUTBOUND_ALLOW_PORTS=','.join(map(str,PORTS.values())),
                       MMR_CORPUS_REGISTRY=str(DATA/'registry.json'),MMR_NATIVE_AUDIO_COLLECTION='m16b_clotho_audio_eval_v1',
                       MMR_CORPUS_MEDIA_CHECK='1',MMR_MINICPM_REQUEST_CALL_BUDGET='0',MMR_MINICPM_WORKLOAD_CALL_BUDGET='0',
                       MMR_EVAL_MAX_MODEL_CALLS='1',MMR_PROVIDER_MAX_RETRIES='0',MMR_PROVIDER_RESEND_ON_500='0',
                       MMR_OMNI_MULTI_ENABLED='0',MMR_READER_OBSERVABILITY='1',MMR_READER_FINGERPRINT_KEY='corpus-transport',
                       MMR_RERANK_IMAGES='all' if profile=='native' else 'none',MMR_CLAP_DEVICE='cpu')
            for k in ['MMR_NATIVE_MEDIA_GATE_FILE','MMR_READER_PRIVATE_RECORD_DIR','MMR_OMNI_RECORD_DIR']:env.pop(k,None)
            write(OUT/f'effective_{profile}.json',{k:v for k,v in env.items() if k.startswith('MMR_') and not any(x in k for x in ['KEY','SECRET','TOKEN'])})
            with socket.socket() as s:assert s.connect_ex(('127.0.0.1',18410))!=0,'Occupied isolated gateway port'
            log=open(DATA/f'{profile}_app.log','w')
            proc=subprocess.Popen([sys.executable,'-m','uvicorn','research.experiments.post_m16_corpus_transport:acceptance_app','--factory','--host','127.0.0.1','--port','18410'],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            for _ in range(160):
                assert proc.poll() is None,'Gateway failed startup'
                with socket.socket() as s:
                    s.settimeout(.2)
                    if s.connect_ex(('127.0.0.1',18410))==0:break
                time.sleep(.5)
            else:raise RuntimeError('Startup deadline')
            loaded=json.loads((DATA/'loaded_app.json').read_text());assert loaded['pid']==proc.pid;write(OUT/f'loaded_{profile}.json',loaded)
            for case in [r for r in plan['requests'] if r['profile']==profile]:
                assert posts<8;current[0]=case['id'];offsets={n:len(p.audits) for n,p in proxies.items()}
                if case['injected_fault']:
                    proxies['qdrant'].inject(1,503,path_contains='m16b_clotho_audio_eval_v1/points/query',method='POST')
                posts+=1;t0=time.monotonic()
                row=dict(id=case['id'],request_id=case['request_id'],state='started',injected_fault=case['injected_fault'])
                write(OUT/'cases'/f"{case['id']}.json",row)
                try:
                    with httpx.Client(timeout=130) as c:
                        r=c.post('http://127.0.0.1:18410/v1/search',json=case['body'],headers={'Authorization':'Bearer corpus-transport-isolated','X-Request-ID':case['request_id'],'X-Request-Timeout':'120'})
                    response=r.json();write(DATA/'responses'/f"{case['id']}.json",response)
                    row.update(state='completed',http=r.status_code,application_status=response.get('status'),outcome=response.get('outcome'),error_code=response.get('error_code'),
                               answer=response.get('answer'),citations=response.get('citations'),evidence_ids=[e.get('candidate_id') for e in response.get('evidence',[])],
                               telemetry=response.get('telemetry'),usage=response.get('usage'))
                except Exception as exc:row.update(state='unresolved',error=type(exc).__name__+': '+str(exc))
                row.update(elapsed_ms=1000*(time.monotonic()-t0),provider_calls={n:p.audits[offsets[n]:] for n,p in proxies.items()})
                write(OUT/'cases'/f"{case['id']}.json",row);results.append(row)
                print(json.dumps({k:row.get(k) for k in ['id','http','application_status','error_code','elapsed_ms']}),flush=True)
                assert not any(p.breach.is_set() for p in proxies.values()),'Hard cap/read-only gate reached; stop without resends'
            proc.terminate();proc.wait(timeout=20);proc=None;log.close();log=None
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate();proc.wait(timeout=20)
        if log:log.close()
        for n,p in proxies.items():write(OUT/'proxies'/f'{n}.json',p.snapshot());p.stop()
        write(OUT/'live_results.json',results);write(OUT/'gateway_accounting.json',{'posts':posts,'ceiling':8,'resends':0})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','metadata','run']);args=parser.parse_args()
    {'prepare':prepare,'metadata':metadata_gate,'run':run}[args.phase]()
