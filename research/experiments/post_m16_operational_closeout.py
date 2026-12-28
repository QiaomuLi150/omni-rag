"""Final bounded confirmation. No service restarts, index writes or resends."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import base64
import hashlib
import io
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.post_m16_corpus_transport import CorpusObserver,sha,write

OUT=REPO/'docs/sdd/omni/post_m16_operational_closeout'
DATA = eval_data_root(REPO) / 'post_m16_operational_closeout'
CAPS=dict(embedding=3,reranker=3,reasoner=2,minicpmo=0,qdrant=20)
PORTS=dict(embedding=18501,reranker=18502,reasoner=18503,minicpmo=18504,qdrant=16343)
LIVE=dict(embedding=8001,reranker=8002,reasoner=8003,minicpmo=8004,qdrant=6333)


def build_frame_inventory(video_path,frame_root,regen_root,allowed_roots):
    """Use the actual segmenter and match original JPEG bytes; no filename trust."""
    import cv2
    from src.video_segmenter import VideoSegmenter
    video_path=Path(video_path).resolve(strict=True);frame_root=Path(frame_root).resolve(strict=True)
    roots=[Path(r).resolve(strict=True) for r in allowed_roots]
    assert any(video_path.is_relative_to(r) for r in roots),'Unauthorized parent video'
    assert any(frame_root.is_relative_to(r) for r in roots),'Unauthorized frame root'
    parent_sha=sha(video_path.read_bytes())
    cap=cv2.VideoCapture(str(video_path));fps=cap.get(cv2.CAP_PROP_FPS);total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
    segmenter=VideoSegmenter(str(regen_root),5.,1.,4)
    units=segmenter.segment_video(video_path,video_id=video_path.stem)
    rows=[]
    for u in units:
        assert len(u.frame_paths)==4,'Missing regenerated frame'
        start=int(u.start_timestamp*fps)
        end=min(total-1,int(min(total/fps,u.start_timestamp+5.)*fps))
        for order,generated in enumerate(u.frame_paths):
            actual=(frame_root/Path(generated).name).resolve(strict=True)
            assert actual.is_relative_to(frame_root),'Frame symlink/path escape'
            h=sha(Path(generated).read_bytes())
            assert sha(actual.read_bytes())==h,'Indexed frame bytes differ from authorized parent sampler'
            index=int(round(start+order*(end-start)/3))
            rows.append(dict(parent_video=str(video_path),parent_sha256=parent_sha,segment_id=u.item_id,
                             segment_start_s=u.start_timestamp,segment_end_s=u.end_timestamp,
                             frame_path=str(actual),order=order,frame_index=index,timestamp_s=index/fps,
                             sha256=h,sampler='src.video_segmenter.VideoSegmenter:5s/1s_overlap/4frames/JPEG85',
                             sampler_sha256=sha((REPO/'src/video_segmenter.py').read_bytes())))
    return rows


def validate_frame_payload(payload,inventory):
    """Each frame-backed document must be an exact ordered authorized segment."""
    by_hash={}
    groups={}
    for row in inventory:
        by_hash.setdefault(row['sha256'],[]).append(row)
        groups.setdefault(row['segment_id'],[]).append(row)
    accepted=[]
    documents=payload.get('documents',payload.get('text_2',[]))
    for document_index,doc in enumerate(documents):
        parts=doc.get('content',[]) if isinstance(doc,dict) else []
        images=[p for p in parts if p.get('type')=='image_url']
        # This profile requires frames for every video candidate, never text fallback.
        assert images,'Missing native frame attachments'
        hashes=[]
        for part in images:
            uri=part['image_url']['url'];assert uri.startswith('data:image/')
            raw=base64.b64decode(uri.split(',',1)[1],validate=True);h=sha(raw)
            assert h in by_hash,'Unauthorized or hash-mismatched frame'
            hashes.append(h)
        matches=[rows for rows in groups.values() if [r['sha256'] for r in sorted(rows,key=lambda r:r['order'])]==hashes]
        assert matches,'Missing, reordered or mixed-source frame payloads'
        # Duplicated/static frames can make a segment mapping ambiguous; preserve all matches.
        accepted.append({'document_index':document_index,'frame_sha256_order':hashes,
                         'matching_segment_ids':[r[0]['segment_id'] for r in matches],
                         'frame_provenance_matches':matches})
    assert accepted,'No native documents'
    return accepted


class FrameObserver(CorpusObserver):
    def __init__(self,*args,inventory=(),expected_segments=None,**kwargs):
        super().__init__(*args,**kwargs);self.inventory=inventory;self.frame_checks=[];self.expected_segments=expected_segments

    def _forward(self,method,handler,body):
        if self.name=='reranker' and method=='POST' and self.case()=='video_retrieval':
            payload=json.loads(body)
            check=validate_frame_payload(payload,self.inventory)
            if self.expected_segments is not None:
                expected=self.expected_segments()
                assert len(expected)==len(check),'Missing/reordered candidate documents'
                assert all(cid in item['matching_segment_ids'] for cid,item in zip(expected,check)),'Candidate/frame source or ordering mismatch'
            self.frame_checks.append({'request_sha256':sha(body),'documents':check})
        return super()._forward(method,handler,body)


def prepare():
    import subprocess
    from research.experiments.omni_m15_i_a import PRIVATE_RECORDS
    old=REPO/'docs/sdd/omni/post_m16_corpus_transport/plan.json'
    prior=json.loads(old.read_text());video=next(r['body'] for r in prior['requests'] if r['id']=='video_retrieval')
    assert not (DATA/'preflight_plan.json').exists(),'Preflight already recorded'
    # Stable first previously executed smoke case, not a new benchmark cohort.
    evaluator=json.loads(PRIVATE_RECORDS.read_text())['records'][0]
    assert evaluator['cohort']=='smoke'
    ledger=json.loads((REPO/'docs/sdd/omni/m15/m15_i_a/canary_per_case_failure_ledger.json').read_text())['cases']
    assert any(r['case_id']==evaluator['case_id'] for r in ledger)
    qa=evaluator['request'];assert not any(k in qa for k in ['source_context','document_ids','evidence_replay_ids'])
    # Prove source membership offline; never send these targets in inference requests.
    corpus=REPO/'data/m15_i_a/runtime/corpus/m15i_hotpotqa_dev.jsonl'
    corpus_ids={json.loads(line)['id'] for line in corpus.read_text().splitlines()}
    assert all(cid.split(':',1)[1].split('#')[0] in corpus_ids for cid in evaluator['target_ids'])
    write(DATA/'gold_evaluator_only.json',{'case_id':evaluator['case_id'],'gold_aliases':evaluator['gold_aliases'],
        'target_ids':evaluator['target_ids'],'support_hashes':evaluator['support_hashes'],'original_evaluator_sha256':sha(PRIVATE_RECORDS.read_bytes())})
    previous_roots=prior['media_roots']
    frames=REPO.parent/'eval/benchmarks/msrvtt_p7_9/frames';videos=frames.parent/'videos'
    scope_manifest=REPO.parent/'reports/P30C_test_evidence/msrvtt_authorized_corpus_build.json'
    parents=json.loads(scope_manifest.read_text())['parent_ids'];inventory=[];excluded=[]
    for parent in parents:
        path=videos/(parent+'.mp4')
        if not path.is_file():excluded.append(parent);continue
        inventory.extend(build_frame_inventory(path,frames,DATA/'regenerated'/parent,previous_roots))
    assert inventory
    write(DATA/'frame_inventory.json',inventory)
    from src.gateway.production_controller import LONG_REPLY_TOKENS
    plan={'base_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
          'requests':[{'id':'video_retrieval','request_id':'post_m16_operational_v1_video','body':video},
                      {'id':'corpus_qa','request_id':'post_m16_operational_v1_qa','body':qa}],
          'gateway_ceiling':3,'planned_gateway_posts':2,'post_caps':CAPS,'retries':0,'mini_generations':0,
          'reader_initial_ceiling':LONG_REPLY_TOKENS,'reader_primary_call_limit':1,
          'ceiling_note':'Isolated acceptance uses existing LONG_REPLY_TOKENS (384) as initial ceiling; prompts and production defaults unchanged; repair remains fenced, no resends.',
          'roots':previous_roots,'frame_inventory_sha256':sha((DATA/'frame_inventory.json').read_bytes()),
          'frame_count':len(inventory),'authorized_parent_count':len({r['parent_video'] for r in inventory}),
          'excluded_parents_outside_existing_roots':excluded,'qa_case_id':evaluator['case_id'],
          'qa_corpus_sha256':sha(corpus.read_bytes()),'qa_corpus_path':str(corpus),
          'qa_scope':'m15i_hotpotqa_dev','scope_manifest_sha256':sha(scope_manifest.read_bytes()),
          'configuration_sha256':{p:sha((REPO/p).read_bytes()) for p in ['config/runtime.env','config/model_services.yaml','config/corpus_registry.json','src/gateway/answer_prompts.py','src/video_segmenter.py']}}
    write(DATA/'preflight_plan.json',plan);write(OUT/'preflight_plan.json',plan)
    write(OUT/'frame_preflight.json',{'frames':inventory,'excluded_parents_outside_existing_roots':excluded,'scope_manifest':str(scope_manifest)})
    print(json.dumps({'frames':len(inventory),'parents':plan['authorized_parent_count'],'posts':2,'caps':CAPS,'qa_case':evaluator['case_id']}))


def freeze():
    import xml.etree.ElementTree as ET
    assert not (DATA/'plan.json').exists(),'Already frozen'
    suites=list(ET.parse(DATA/'cpu.xml').getroot().iter('testsuite'))
    assert suites and all(int(s.get(k,0))==0 for s in suites for k in ['failures','errors','skipped'])
    plan=json.loads((DATA/'preflight_plan.json').read_text())
    assert sha((DATA/'frame_inventory.json').read_bytes())==plan['frame_inventory_sha256']
    for p,h in plan['configuration_sha256'].items():assert sha((REPO/p).read_bytes())==h
    plan['frozen_after_cpu_pass']=True;plan['cpu_xml_sha256']=sha((DATA/'cpu.xml').read_bytes())
    plan['runner_sha256']=sha(Path(__file__).read_bytes())
    write(DATA/'plan.json',plan);write(OUT/'plan.json',plan)


def configure_acceptance_ceiling(ctrl):
    from types import MethodType
    from src.gateway.production_controller import LONG_REPLY_TOKENS
    ctrl.max_generation_tokens=LONG_REPLY_TOKENS
    ctrl._answer_tokens=MethodType(lambda self,kind,citations:LONG_REPLY_TOKENS,ctrl)


def acceptance_app():
    """Isolated generation ceiling only; production prompts/files unchanged."""
    import os
    from api.omni_app import create_app
    from api.routes.search import router
    from api.security import require_api_key
    from fastapi import Depends
    app=create_app();app.include_router(router,dependencies=[Depends(require_api_key)])
    from src.gateway.production_controller import get_production_controller,LONG_REPLY_TOKENS
    ctrl=get_production_controller()
    configure_acceptance_ceiling(ctrl)
    from src.gateway import answer_prompts
    write(DATA/'loaded_app.json',{'pid':os.getpid(),'reader_initial_ceiling':LONG_REPLY_TOKENS,
                                'runner_sha256':sha(Path(__file__).read_bytes()),
                                'production_prompt_caps_unchanged':dict(answer_prompts.MAX_TOKENS),
                                'histogram_source_sha256':sha((REPO/'api/observability.py').read_bytes()),
                                'controller_source_sha256':sha((REPO/'src/gateway/production_controller.py').read_bytes())})
    return app


def run():
    import httpx
    import socket
    import subprocess
    import time
    from bench.omni_pilot import app_env
    from research.experiments.post_m16_final_acceptance import PINS
    plan=json.loads((DATA/'plan.json').read_text());assert plan['frozen_after_cpu_pass']
    assert len(plan['requests'])==2,'Two POSTs plus one metrics GET is the full three-request allocation'
    assert sha(Path(__file__).read_bytes())==plan['runner_sha256']
    assert not (DATA/'started.json').exists(),'Never resend this allocation'
    for p,h in plan['configuration_sha256'].items():assert sha((REPO/p).read_bytes())==h
    inventory=json.loads((DATA/'frame_inventory.json').read_text())
    assert sha((DATA/'frame_inventory.json').read_bytes())==plan['frame_inventory_sha256']
    for row in inventory:
        assert sha(Path(row['frame_path']).read_bytes())==row['sha256']
    health={}
    with httpx.Client(timeout=10) as c:
        for port,(model,rev) in PINS.items():
            r=c.get(f'http://127.0.0.1:{port}/v1/models');r.raise_for_status();d=r.json()
            assert any(m['id']==model and Path(m.get('root','')).name==rev for m in d['data']);health[str(port)]=d
        r=c.get('http://127.0.0.1:8004/health');r.raise_for_status();health['8004']=r.json()
        registry=json.loads((REPO/'config/corpus_registry.json').read_text())
        for scope in ['m15i_hotpotqa_dev','msrvtt_dev']:
            name=registry['scopes'][scope]['collection_name'];r=c.get(f'http://127.0.0.1:6333/collections/{name}');r.raise_for_status();health[scope]=r.json()
            info=r.json()['result'];assert info['points_count']>0
            assert info['config']['params']['vectors']['dense_multimodal']['size']==2048
    write(OUT/'model_corpus_preflight.json',health)
    current=['metadata'];allowed={r['sha256']:r['frame_path'] for r in inventory}
    proxies={n:FrameObserver(n,port,('127.0.0.1',LIVE[n]) if CAPS[n] else None,CAPS[n]+24,
                read_only=n=='qdrant',roots=plan['roots'],allowed_images=allowed,inventory=inventory,
                case=lambda:current[0],on_record=lambda rows,n=n:write(OUT/'wire'/f'{n}.json',rows),timeout=100) for n,port in PORTS.items()}
    def expected_segments():
        queries=[r for r in proxies['qdrant'].audits if r['case']=='video_retrieval' and r['method']=='POST' and r.get('points')]
        return [p['identities'].get('candidate_id') or p['identities']['item_id'] for p in queries[-1]['points']]
    proxies['reranker'].expected_segments=expected_segments
    rows=[];posts=0;proc=None;log=None
    try:
        for n,p in proxies.items():p.caps['POST']=CAPS[n];p.caps['GET']=24;p.start()
        write(DATA/'started.json',{'plan_sha256':sha((DATA/'plan.json').read_bytes()),'no_resends':True})
        env=app_env('operational-closeout-local',[Path(p) for p in plan['roots']],DATA,production_parity=True)
        for k,n in [('EMBEDDING_SERVICE_URL','embedding'),('RERANKER_SERVICE_URL','reranker'),('GENERATION_SERVICE_URL','reasoner'),('MMR_MINICPMO_BASE_URL','minicpmo'),('QDRANT_URL','qdrant')]:env[k]=f'http://127.0.0.1:{PORTS[n]}'
        env.update(MMR_OUTBOUND_ALLOW_PORTS=','.join(map(str,PORTS.values())),MMR_CORPUS_MEDIA_CHECK='1',
                   MMR_MINICPM_REQUEST_CALL_BUDGET='0',MMR_MINICPM_WORKLOAD_CALL_BUDGET='0',MMR_EVAL_MAX_MODEL_CALLS='1',
                   MMR_PROVIDER_MAX_RETRIES='0',MMR_PROVIDER_RESEND_ON_500='0',MMR_RERANK_IMAGES='none',
                   MMR_READER_OBSERVABILITY='1',MMR_READER_FINGERPRINT_KEY='operational-closeout',MMR_OMNI_MULTI_ENABLED='0')
        for k in ['MMR_NATIVE_MEDIA_GATE_FILE','MMR_READER_PRIVATE_RECORD_DIR','MMR_OMNI_RECORD_DIR']:env.pop(k,None)
        write(OUT/'effective.json',{k:v for k,v in env.items() if k.startswith('MMR_') and not any(x in k for x in ['KEY','SECRET','TOKEN'])})
        with socket.socket() as s:assert s.connect_ex(('127.0.0.1',18510))!=0,'Occupied isolated gateway'
        log=open(DATA/'app.log','w')
        proc=subprocess.Popen([sys.executable,'-m','uvicorn','research.experiments.post_m16_operational_closeout:acceptance_app','--factory','--host','127.0.0.1','--port','18510'],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        for _ in range(160):
            assert proc.poll() is None,'Startup failed'
            with socket.socket() as s:
                s.settimeout(.2)
                if s.connect_ex(('127.0.0.1',18510))==0:break
            time.sleep(.5)
        else:raise RuntimeError('Startup deadline')
        loaded=json.loads((DATA/'loaded_app.json').read_text());assert loaded['pid']==proc.pid;write(OUT/'loaded_app.json',loaded)
        for case in plan['requests']:
            assert posts<3;current[0]=case['id'];offsets={n:len(p.audits) for n,p in proxies.items()}
            row={'id':case['id'],'request_id':case['request_id'],'state':'started'};write(OUT/'cases'/f"{case['id']}.json",row)
            posts+=1;t0=time.monotonic()
            try:
                with httpx.Client(timeout=130) as c:r=c.post('http://127.0.0.1:18510/v1/search',json=case['body'],headers={'Authorization':'Bearer operational-closeout-local','X-Request-ID':case['request_id'],'X-Request-Timeout':'120'})
                body=r.json();write(DATA/'responses'/f"{case['id']}.json",body)
                row.update(state='completed',http=r.status_code,status=body.get('status'),outcome=body.get('outcome'),answer=body.get('answer'),
                           citations=body.get('citations'),selected=[e.get('candidate_id') for e in body.get('evidence',[])],telemetry=body.get('telemetry'),usage=body.get('usage'))
            except Exception as exc:row.update(state='unresolved',error=type(exc).__name__+': '+str(exc))
            row.update(elapsed_ms=1000*(time.monotonic()-t0),provider_calls={n:p.audits[offsets[n]:] for n,p in proxies.items()})
            write(OUT/'cases'/f"{case['id']}.json",row);rows.append(row)
            print(json.dumps({k:row.get(k) for k in ['id','http','status','elapsed_ms']}),flush=True)
            assert not any(p.breach.is_set() for p in proxies.values()),'Hard budget gate; stop without resends'
        # Metadata does not dispatch a model; capture the corrected isolated exporter.
        with httpx.Client(timeout=10) as c:r=c.get('http://127.0.0.1:18510/metrics',headers={'Authorization':'Bearer operational-closeout-local'});r.raise_for_status();(OUT/'metrics.txt').write_text(r.text)
    finally:
        if proc is not None and proc.poll() is None:proc.terminate();proc.wait(timeout=20)
        if log:log.close()
        for n,p in proxies.items():write(OUT/'proxies'/f'{n}.json',p.snapshot());p.stop()
        write(OUT/'frame_provider_checks.json',proxies['reranker'].frame_checks)
        write(OUT/'results.json',rows);write(OUT/'gateway_accounting.json',{'posts':posts,'metadata_gets':1 if len(rows)==2 else 0,'all_http_ceiling':3,'post_ceiling':3,'resends':0})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','freeze','run']);args=parser.parse_args()
    {'prepare':prepare,'freeze':freeze,'run':run}[args.phase]()
