"""Bounded native-path smoke, exact-payload recorder and evaluator-only audits."""
import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.experiments.m16x_acceptance import ROOT,materials,PINS,body
from research.experiments.m16v_analysis import cases,paired
from research.experiments.m16t_cross_source_selection import write_json,digest,percentile
from research.experiments.m16t_live_reader_canary import score,run_case
from scripts._paths import python_bin
from research.experiments.m16r_gold_reader_packaging_validation import set_reader_environment,build_controller
BASE=ROOT/'m16y';REPO=Path(__file__).resolve().parents[2]
PYTHON = python_bin()

def audit():
    from PIL import Image
    req,gold,manifest=materials();old=cases(ROOT/'m16x/reader','bound')
    wrong=[q for q in sorted(req,key=digest) if old[q].get('physical_support_complete') and not old[q].get('official_em')]
    controls=[q for q in sorted(req,key=digest) if old[q].get('physical_support_complete') and old[q].get('official_em')][:8]
    assert len(wrong)==17
    rows=[]
    for q in wrong+controls:
        r=old[q];sources=[]
        for cid in r['selected_ids']:
            item=manifest[cid];src=dict(item)
            if item.get('image_path'):
                with Image.open(item['image_path']) as img:src['dimensions']=list(img.size)
            sources.append(src)
        rows.append({'qid':q,'question':req[q]['question'],'gold':gold[q]['answers'],'question_type':gold[q].get('question_type'),'required':gold[q]['supporting_context'],'sources':sources,'old':r,'control':q in controls,'classification':'pending visual/table inspection'})
    write_json(BASE/'failure_audit.json',rows)
    write_json(BASE/'diagnostic_plan.json',{'qids':wrong+controls,'criteria':'all 17 historical wrong-complete plus first 8 hash-sorted correct-complete controls','selected_ids':{q:old[q]['selected_ids'] for q in wrong+controls},'arms':['native','no_images'],'source_binding':False,'primary_ceiling':50,'repairs':0,'gold_separated':True})
    smoke=sorted(req,key=digest)[:12]
    write_json(BASE/'smoke_plan.json',{'qids':smoke,'criteria':'first 12 SHA256-sorted consumed M16-X question IDs','gateway_request_ceiling':12,'reader_ceiling':12,'reranker_http_ceiling':24})
    for r in rows:
        if not r['control']:
            print(json.dumps({'qid':r['qid'],'question':r['question'],'gold':r['gold'],'answer':r['old']['public_answer'],'required':r['required'],'images':[{k:s.get(k) for k in ['item_id','source_name','image_path','dimensions']} for s in r['sources'] if s['modality']=='IMAGE']},ensure_ascii=False))

class Recorder:
    def __init__(self,port,target,label,ceiling,hash_ids,*,output_dir=None,validator=None):
        self.records=[];self.lock=threading.Lock();owner=self
        output_dir=output_dir or BASE/'wire'
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*a):pass
            def do_POST(self):
                import httpx
                raw=self.rfile.read(int(self.headers.get('Content-Length','0')))
                payload=json.loads(raw);images=[];types=[]
                def walk(v):
                    if isinstance(v,dict):
                        if 'type' in v:types.append(v['type'])
                        if v.get('type')=='image_url':
                            uri=v['image_url']['url'];data=base64.b64decode(uri.split(',',1)[1],validate=True)
                            h=hashlib.sha256(data).hexdigest();images.append({'sha256':h,'bytes':len(data),'candidate_ids':hash_ids.get(h,[])})
                        for x in v.values():walk(x)
                    elif isinstance(v,list):
                        for x in v:walk(x)
                walk(payload)
                validation_error=None;validated={}
                if validator is not None:
                    try:validated=validator(payload)
                    except ValueError as exc:validation_error=str(exc)
                with owner.lock:
                    if len(owner.records)>=ceiling:self.send_error(429,'bounded proxy ceiling reached');return
                    row={'ordinal':len(owner.records),'state':'started','path':self.path,'request_sha256':hashlib.sha256(raw).hexdigest(),'model':payload.get('model'),'payload_types':types,'images':images}
                    row.update(validated)
                    owner.records.append(row)
                    write_json(output_dir/f'{label}.json',owner.records)
                if validation_error:
                    row.update(state='blocked_before_forward',status=422,reason=validation_error)
                    write_json(output_dir/f'{label}.json',owner.records)
                    self.send_error(422,'native integrity gate rejected payload');return
                try:
                    start=time.perf_counter()
                    with httpx.Client(timeout=180) as client:r=client.post(target+self.path,content=raw,headers={'Content-Type':'application/json'})
                    row.update(state='completed',status=r.status_code,elapsed_ms=(time.perf_counter()-start)*1000)
                    self.send_response(r.status_code);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(r.content)
                except Exception as exc:
                    row.update(state='unresolved',error=type(exc).__name__);self.send_error(502)
                finally:write_json(output_dir/f'{label}.json',owner.records)
        self.server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
    def start(self):self.thread.start()
    def close(self):self.server.shutdown();self.server.server_close()

def smoke():
    import httpx
    req,gold,manifest=materials();plan=json.loads((BASE/'smoke_plan.json').read_text());hash_ids={}
    for cid,item in manifest.items():
        if item.get('image_path'):hash_ids.setdefault(item['source_hash_sha256'],[]).append(cid)
    with httpx.Client(timeout=10) as client:
        identities={}
        for port,(model,rev) in PINS.items():
            r=client.get(f'http://127.0.0.1:{port}/v1/models');r.raise_for_status();identities[str(port)]=r.json()
            assert any(x['id']==model and rev in str(x) for x in r.json()['data'])
    write_json(BASE/'model_identity.json',identities)
    env=os.environ.copy();env.update(MMR_GATEWAY_PORT='18044',MMR_MEDIA_ROOTS=str(ROOT/'m16x/frozen_v1/images'),MMR_CORPUS_MEDIA_CHECK='1',MMR_CORPUS_REGISTRY=str(ROOT/'m16x/corpus_registry.json'),MMR_RETRIEVAL_TRACE='1',MMR_M15F_VISUAL_RETRIEVAL='1',MMR_M16P_MODALITY_AWARE_RETRIEVAL='1',MMR_M16J_EVAL='1',MMR_M16J_TEXT_SCOPE='m16x_mmqa_text',MMR_M16J_VISUAL_SCOPE='m16x_mmqa_visual',MMR_M16T_EVAL='1',MMR_M16T_CROSS_SOURCE_SELECTOR='1',MMR_M16O_NATIVE_EVIDENCE_PACKAGING='1',MMR_M16O_NATIVE_IMAGE_CAP='5',MMR_M16W_SOURCE_BINDING='0',MMR_READER_TYPED_CONTRACT='typed_answer_citations_v1',MMR_READER_ANSWER_CONTRACT='concise_v1',MMR_EVAL_MAX_MODEL_CALLS='1',MMR_PROVIDER_MAX_RETRIES='0',MMR_PROVIDER_RESEND_ON_500='0',MMR_READER_OBSERVABILITY='1',MMR_READER_FINGERPRINT_KEY='m16y-smoke',MMR_RERANK_IMAGES='all',RERANKER_SERVICE_URL='http://127.0.0.1:18061',GENERATION_SERVICE_URL='http://127.0.0.1:18062')
    write_json(BASE/'isolated_profile.json',{k:v for k,v in env.items() if k.startswith('MMR_') and k not in ['MMR_API_KEYS','MMR_API_KEYS_FILE']})
    reranker=Recorder(18061,'http://127.0.0.1:8002','reranker',24,hash_ids);reader=Recorder(18062,'http://127.0.0.1:8003','reader',12,hash_ids)
    reranker.start();reader.start()
    try:
        subprocess.run([str(PYTHON),'scripts/service_manager.py','start'],cwd=REPO,env=env,check=True)
        with httpx.Client(timeout=180) as client:
            for q in plan['qids']:
                path=BASE/'smoke/cases'/f'{q}.json'
                if path.exists():raise ValueError('smoke attempt exists; refusing resend')
                request=body(req[q]);request['retrieval_only']=False
                write_json(path,{'state':'started','qid':q,'request_sha256':digest(request)})
                before=[len(reranker.records),len(reader.records)];start=time.perf_counter()
                r=client.post('http://127.0.0.1:18044/v1/search',json=request,headers={'X-Request-ID':'m16y_'+q});p=r.json()
                em,f1=score(p.get('answer','') if not p.get('abstained') else '',gold[q])
                record={'state':'completed','qid':q,'http_status':r.status_code,'elapsed_ms':(time.perf_counter()-start)*1000,'response':p,'official_em':em,'official_f1':f1,'wire_indices':{'reranker':list(range(before[0],len(reranker.records))),'reader':list(range(before[1],len(reader.records)))}}
                write_json(path,record)
                print(json.dumps({'smoke':q,'status':r.status_code,'em':em,'reranker_calls':len(reranker.records),'reader_calls':len(reader.records)}),flush=True)
                if r.status_code!=200:raise ValueError('gateway smoke failed; stop')
    finally:
        subprocess.run([str(PYTHON),'scripts/service_manager.py','stop'],cwd=REPO,env=env)
        reranker.close();reader.close()

def diagnostic():
    import httpx
    req,gold,manifest=materials();plan=json.loads((BASE/'diagnostic_plan.json').read_text());assert len(plan['qids'])*2<=60
    set_reader_environment(native_packaging=True,fingerprint_key='m16y-diagnostic');os.environ['MMR_M16W_SOURCE_BINDING']='0'
    c=build_controller('http://127.0.0.1:8003',180)
    removed={cid:dict(item,image_path=None) if item['modality']=='IMAGE' else item for cid,item in manifest.items()}
    from research.experiments.m16w_reader_reliability import reconstruct
    parity=[]
    for q in plan['qids']:
        actual,_=reconstruct(req[q]['question'],plan['selected_ids'][q],manifest,False)
        ablated,_=reconstruct(req[q]['question'],plan['selected_ids'][q],removed,False)
        assert actual['prompt']==ablated['prompt'] and actual['max_tokens']==ablated['max_tokens']
        assert actual['media'] and not ablated['media']
        parity.append({'qid':q,'same_prompt_sha256':hashlib.sha256(actual['prompt'].encode()).hexdigest(),'same_generation':True,'native_media_count':len(actual['media']),'ablated_media_count':0})
    write_json(BASE/'diagnostic_parity_preflight.json',parity)
    for i,q in enumerate(plan['qids']):
        for arm in (['native','no_images'] if i%2==0 else ['no_images','native']):
            r=run_case(controller=c,qid=q,request=req[q],gold=gold[q],manifest=manifest if arm=='native' else removed,selected_ids=plan['selected_ids'][q],arm=arm,output_dir=BASE/'diagnostic',ordinal=i,physical_budget=0,dispatch_budget=1)
            if r['state']=='started':raise ValueError('uncertain diagnostic; no resend')
        print(json.dumps({'diagnostic_pair':i+1,'total':len(plan['qids'])}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['audit','smoke','diagnostic']);a=p.parse_args();{'audit':audit,'smoke':smoke,'diagnostic':diagnostic}[a.phase]()
