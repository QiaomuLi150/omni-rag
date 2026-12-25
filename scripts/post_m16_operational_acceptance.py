"""Bounded operational acceptance, using consumed examples and existing routes.

prepare is offline. run requires the recovered MiniCPM health gate and never
replays any existing started/completed case. No shared Qdrant writes are allowed.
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DATA = eval_data_root(REPO) / 'post_m16_recovery'
OUT = REPO / 'docs/sdd/omni/post_m16_recovery'
PYTHON = python_bin()
PORTS = dict(embedding=18101, reranker=18102, reasoner=18103, minicpmo=18104, qdrant=16339)
LIVE = dict(embedding=8001, reranker=8002, reasoner=8003, minicpmo=8004, qdrant=6333)
CAPS = dict(embedding=16, reranker=16, reasoner=12, minicpmo=8, qdrant=80)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def media_identity(payload):
    """Retain identities only; never store native bytes or full prompts."""
    result = []
    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if isinstance(x, str) and x and k in {'image_path', 'audio_path', 'video_path'}:
                    p = Path(x)
                    result.append({'kind': k, 'path': x, 'sha256': sha(p), 'bytes': p.stat().st_size})
                elif isinstance(x, str) and x.startswith('data:') and ';base64,' in x:
                    b = base64.b64decode(x.split(',', 1)[1], validate=True)
                    result.append({'kind': k, 'sha256': hashlib.sha256(b).hexdigest(), 'bytes': len(b)})
                elif isinstance(x, str) and x and k in {'audio_base64', 'image_base64'}:
                    b = base64.b64decode(x, validate=True)
                    result.append({'kind': k, 'sha256': hashlib.sha256(b).hexdigest(), 'bytes': len(b)})
                else:
                    walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(payload)
    return result


def prepare():
    from bench import dev_bench as db, omni_smoke as sm
    prior = json.loads((REPO / 'docs/sdd/omni/m16_a/frozen_workload_manifest.json').read_text())
    all_cases = {c['case_id']: c for c in db.load_cases(('FinQA', 'DocVQA', 'Clotho', 'NFCorpus', 'ViDoRe', 'MSR-VTT'), 0)}
    by_group = {g: next(all_cases[r['case_id']] for r in prior['cases'] if r['matrix_id'] == g) for g in ['TXT-QA-FIN', 'IMG-QA-DOC', 'AUD-QA-CLO', 'VID-RET-MSR']}
    requests = []; labels = {}
    def add(name, family, body, case=None, **extra):
        row = {'id': name, 'family': family, 'body': body, **extra}
        if case:
            row['case_id'] = case['case_id']; labels[name] = case
        row['request_sha256'] = identity(body)
        row['media'] = [{ 'kind': k, 'path': body[k], 'sha256': sha(body[k])} for k in ['image', 'audio', 'video'] if body.get(k)]
        requests.append(row)
    audio = by_group['AUD-QA-CLO']; audio_body = db.build_request(audio, 'production')
    add('audio_canary', 'search', audio_body, audio, needs_minicpm=True)
    # Reuse the exact video/question previously run in M16-G's first pair.
    old = json.loads((eval_data_root(REPO) / 'm16g/paired_results/case_001_8/handoff.json').read_text())
    inference = json.loads((eval_data_root(REPO) / 'm16g/inference_manifest_available.json').read_text())
    video = next(r for r in inference['sources'] if r['video_id'] == old['video_id'])
    question = video['question'] + '\n\nAnswer using one of these options:\n' + '\n'.join(f'{chr(65+i)}. {v}' for i,v in enumerate(video['options']))
    add('video_canary', 'search', {'query': question, 'video': video['source_path']}, needs_minicpm=True)
    labels['video_canary'] = {'dataset_name': 'NExT-GQA', **video}
    for group, name in [('TXT-QA-FIN','text_qa'), ('IMG-QA-DOC','image_qa')]:
        case = by_group[group]; body = db.build_request(case, 'production')
        add(name, 'search', body, case)
        add('omni_' + name, 'omni', body, case)
    # These first cases were already consumed by the M2 pilot.
    for dataset, name in [('NFCorpus','text_retrieval'), ('ViDoRe','image_retrieval')]:
        case = sm.select(dataset, 0, 1)[0]
        add(name, 'search', db.build_request(case, 'benchmark'), case)
    video_ret = by_group['VID-RET-MSR']
    add('video_retrieval', 'search', db.build_request(video_ret, 'benchmark'), video_ret)
    add('omni_audio_qa', 'omni', audio_body, audio, needs_minicpm=True)
    add('omni_video_qa', 'omni', {'query': question, 'video': video['source_path']}, needs_minicpm=True)
    labels['omni_video_qa'] = labels['video_canary']
    captions = json.loads((REPO / 'docs/sdd/omni/m16_b/frozen_workload_manifest.json').read_text())
    for i, row in enumerate(captions['queries'][:2]):
        add(f'audio_retrieval_{i}', 'search', {'query': row['query_text'], 'corpus_scope': 'm16b_audio_eval', 'filters': {'p30c_task':'native_audio_retrieval'}, 'retrieval_only': True, 'request_options': {'retrieval_k':20}})
        labels[f'audio_retrieval_{i}'] = row
    text = db.build_request(by_group['TXT-QA-FIN'], 'production')
    add('deadline_control', 'search', text, deadline='0.001')
    # Empty authorized result set must abstain, without calling a reader.
    retrieval = db.build_request(sm.select('NFCorpus',0,1)[0], 'benchmark')
    retrieval.update(retrieval_only=False, document_ids=['post_m16_nonexistent_control'])
    add('empty_evidence_control', 'search', retrieval)
    add('omni_joint_unsupported_control', 'omni', {'query':question, 'video':video['source_path'], 'answer_mode':'av'}, expected_http=503)
    registry = json.loads((REPO/'config/corpus_registry.json').read_text())
    registry['scopes'].update(json.loads((REPO/'config/m16b_audio_eval_registry.json').read_text())['scopes'])
    write(DATA/'registry.json', registry)
    roots = sorted({str(Path(m['path']).resolve().parent) for r in requests for m in r['media']})
    plan = {'base_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(), 'gateway_ceiling':24, 'planned_requests':len(requests), 'model_post_ceilings':CAPS, 'requests':requests, 'media_roots':roots, 'no_retries':True, 'configuration_sha256':{p:sha(REPO/p) for p in ['config/runtime.env','config/model_services.yaml','deploy/minicpmo45/server.py']}}
    assert len(requests)<=24
    if (DATA/'plan.json').exists():
        assert json.loads((DATA/'plan.json').read_text()) == plan, 'refuse to replace existing plan'
    write(DATA/'plan.json',plan);write(DATA/'labels_evaluator_only.json',labels)
    write(OUT/'plan_summary.json',{k:v for k,v in plan.items() if k!='requests'} | {'requests':[{k:v for k,v in r.items() if k!='body'} for r in requests], 'plan_sha256':sha(DATA/'plan.json')})
    print(json.dumps({'requests':len(requests),'media_roots':roots,'caps':CAPS},indent=2))


def run(resume_unstarted=False):
    import httpx
    from bench.omni_pilot import PilotProxy, response_text, app_env
    plan=json.loads((DATA/'plan.json').read_text())
    if (DATA/'run_started.json').exists() and not resume_unstarted:
        raise RuntimeError('This single-attempt workload has already started; inspect records without replaying it')
    def health():
        with httpx.Client(timeout=5) as c:
            r=c.get('http://127.0.0.1:8004/health');r.raise_for_status();d=r.json()
        assert d['model_id']=='openbmb/MiniCPM-o-4_5' and d['revision']=='503e754207c94da6bb26850b4469f367c9ea3582'
        return d
    before=health();write(OUT/'health_recovered.json',before)
    class AuditProxy(PilotProxy):
        def _forward(self, method, handler, body):
            row={'state':'started','method':method,'path':handler.path,'request_sha256':hashlib.sha256(body).hexdigest()}
            if method=='POST' and self.name!='qdrant':
                payload=json.loads(body);row.update(media=media_identity(payload),model=payload.get('model'),max_tokens=payload.get('max_tokens',payload.get('max_new_tokens')))
            self.audits.append(row);write(OUT/'wire'/f'{self.name}.json',self.audits)
            t=time.monotonic()
            try:
                status,data,headers=super()._forward(method,handler,body)
                row.update(state='completed',http=status,ms=1000*(time.monotonic()-t))
                if method=='POST' and self.name in {'reasoner','minicpmo'}:
                    parsed=json.loads(data);row.update(raw_answer=response_text(data),usage=parsed.get('usage'),provider_metadata={k:v for k,v in parsed.items() if k not in {'text','choices','response','answer','usage'}})
                return status,data,headers
            except Exception as e:
                row.update(state='unresolved',error=type(e).__name__);raise
            finally:
                write(OUT/'wire'/f'{self.name}.json',self.audits)
    proxies={n:AuditProxy(n,PORTS[n],('127.0.0.1',LIVE[n]),CAPS[n]+40,read_only=n=='qdrant',audit=False,timeout=150) for n in PORTS}
    for n,p in proxies.items():
        p.caps['POST']=CAPS[n];p.caps['GET']=40
        if resume_unstarted:
            prior=json.loads((OUT/'proxies'/f'{n}.json').read_text())
            p.attempts=prior['attempts'];p.log=prior['log'];p.refused=prior['refused_over_cap']
            p.reserved=sum(p.attempts.values());p.audits=json.loads((OUT/'wire'/f'{n}.json').read_text())
        p.start()
    processes=[]; logs=[]; results=[]; mini_safe=True
    try:
        key='post-m16-isolated-local-acceptance'
        env=app_env(key,[Path(p) for p in plan['media_roots']],DATA,production_parity=True)
        env.update({k:f'http://127.0.0.1:{PORTS[n]}' for k,n in [('EMBEDDING_SERVICE_URL','embedding'),('RERANKER_SERVICE_URL','reranker'),('GENERATION_SERVICE_URL','reasoner'),('MMR_MINICPMO_BASE_URL','minicpmo'),('QDRANT_URL','qdrant')]})
        env.update(MMR_OUTBOUND_ALLOW_PORTS=','.join(str(p) for p in PORTS.values()),MMR_CORPUS_REGISTRY=str(DATA/'registry.json'),MMR_NATIVE_AUDIO_COLLECTION='m16b_clotho_audio_eval_v1',MMR_EVAL_MAX_MODEL_CALLS='1',MMR_PROVIDER_MAX_RETRIES='0',MMR_PROVIDER_RESEND_ON_500='0',MMR_OMNI_ASR_FAIL_CLOSED='1',MMR_READER_OBSERVABILITY='1',MMR_READER_FINGERPRINT_KEY='post-m16-ops',MMR_RETRIEVAL_TRACE='1',MMR_OMNI_MULTI_ENABLED='0')
        # Unchanged production answer policies, recorded in config_record.json.
        write(OUT/'effective_config.json',{k:v for k,v in env.items() if k.startswith('MMR_') and not any(x in k for x in ['KEY','TOKEN','SECRET'])} | {'endpoint_ports':PORTS})
        for family,port,target,factory in [('search',18110,'api.main:app',False),('omni',18111,'api.omni_app:create_app',True)]:
            log=open(DATA/f'{family}_app.log','w');logs.append(log)
            cmd=[str(PYTHON),'-m','uvicorn',target,'--host','127.0.0.1','--port',str(port)] + (['--factory'] if factory else [])
            proc=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT);processes.append(proc)
            with httpx.Client(timeout=2) as c:
                for _ in range(120):
                    if proc.poll() is not None:raise RuntimeError(f'{family} startup exited')
                    try:
                        r=c.get(f'http://127.0.0.1:{port}/openapi.json')
                        if r.status_code==200:break
                    except httpx.HTTPError:pass
                    time.sleep(.5)
                else:raise RuntimeError(f'{family} startup timeout')
        marker='unstarted_completion_started.json' if resume_unstarted else 'run_started.json'
        write(DATA/marker,{'time':time.time(),'plan_sha256':sha(DATA/'plan.json'),'replay_existing_permitted':False})
        for item in plan['requests']:
            existing=OUT/'cases'/f"{item['id']}.json"
            if existing.exists():
                saved=json.loads(existing.read_text())
                if saved['state']=='started':
                    saved.update(state='unresolved',reason='started request is never replayed');write(existing,saved)
                results.append(saved);continue
            if item.get('needs_minicpm') and not mini_safe:
                row={'id':item['id'],'state':'blocked','reason':'MiniCPM health/canary failed'};results.append(row);write(OUT/'cases'/f"{item['id']}.json",row);continue
            row={k:v for k,v in item.items() if k!='body'};row.update(state='started',provider_offsets={n:len(p.audits) for n,p in proxies.items()});path=OUT/'cases'/f"{item['id']}.json";write(path,row)
            url=f"http://127.0.0.1:{18110 if item['family']=='search' else 18111}/v1/"+('search' if item['family']=='search' else 'omni/ask')
            t=time.monotonic()
            try:
                with httpx.Client(timeout=150) as c:
                    r=c.post(url,json=item['body'],headers={'Authorization':f'Bearer {key}','X-Request-ID':'post_m16_'+item['id'],'X-Request-Timeout':item.get('deadline','120')})
                row.update(state='completed',http=r.status_code,elapsed_ms=1000*(time.monotonic()-t))
                payload=r.json();write(DATA/'responses'/f"{item['id']}.json",payload)
                native=payload.get('native') or payload
                if not isinstance(native,dict):native=payload
                row.update(answer=payload.get('answer'),status=payload.get('status'),outcome=payload.get('outcome'),abstained=payload.get('abstained'),citations=payload.get('citations'),telemetry=native.get('telemetry'),usage=native.get('usage'),error=payload.get('error'))
            except Exception as e:row.update(state='unresolved',elapsed_ms=1000*(time.monotonic()-t),error=type(e).__name__+': '+str(e))
            row['provider_calls']={n:[a for a in p.audits[row['provider_offsets'][n]:] if a['method']=='POST'] for n,p in proxies.items()}
            if row['provider_calls']['minicpmo']:
                try:
                    h=health();row['minicpm_health_after']=h
                    if any(a.get('http')!=200 for a in row['provider_calls']['minicpmo']):mini_safe=False
                except Exception as e:mini_safe=False;row['minicpm_health_failure']=str(e)
            write(path,row);results.append(row);print(json.dumps({'id':row['id'],'http':row.get('http'),'mini_safe':mini_safe,'posts':{n:len(v) for n,v in row['provider_calls'].items()}}),flush=True)
            if any(p.breach.is_set() for p in proxies.values()):break
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        for log in logs:log.close()
        for n,p in proxies.items():
            write(OUT/'proxies'/f'{n}.json',p.snapshot());p.stop()
        write(OUT/'live_results.json',results)
        try:write(OUT/'health_after.json',health())
        except Exception as e:write(OUT/'health_after.json',{'error':str(e)})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','run','resume-unstarted']);args=parser.parse_args()
    prepare() if args.phase=='prepare' else run(resume_unstarted=args.phase=='resume-unstarted')
