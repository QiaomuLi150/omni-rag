"""Predeclared four-question consumed-data smoke; no retries or reindexing."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.experiments.m16y_visual_path import ROOT,REPO,PYTHON,Recorder,materials,PINS,body,write_json,digest
from src.gateway.native_media_integrity import preflight,payload_identity,verify_wire,require

BASE=ROOT/'m16z'
ARCHIVE=REPO/'docs/sdd/omni/m16z'
MANIFEST=ROOT/'m16x/frozen_v1/corpus_manifest.jsonl'
IMAGE_ROOT=ROOT/'m16x/frozen_v1/images'


def prepare():
    old=json.loads((ROOT/'m16y/smoke_plan.json').read_text())
    qids=old['qids'][:3]+['434acca533fbefb0654c6fcb0fa8f742']
    require(len(set(qids))==4,'duplicate smoke case')
    value={'qids':qids,'sampling':'first three M16-Y smoke IDs plus its completion-length failure',
           'gateway_ceiling':4,'reader_ceiling':4,'reranker_ceiling':4,
           'automatic_retries':0,'resends':0,'manifest_sha256':hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
           'corpus_roots':[str(IMAGE_ROOT)],'acl_scope':'m16j:official_mmqa',
           'native_reranker_required':True,'native_reader_required':True,
           'rerank_mode':'all','image_cap':5,'maximum_images_per_request':5,
           'model_pins':{f'http://127.0.0.1:{p}':list(pin) for p,pin in PINS.items()},
           'capabilities':{'visual_embeddings':True,'embedding_dimension':2048,
                           'reranker_native_images':True,'reader_native_images':True,'reader_context_length':16384}}
    if BASE.name=='confirmation':
        value.update(runtime_gate_active=True,combined_gateway_ceiling=8,combined_reader_ceiling=8)
    path=BASE/'plan.json'
    if path.exists():require(json.loads(path.read_text())==value,'existing_plan_mismatch')
    else:write_json(path,value)
    write_json(ARCHIVE/'plan.json',value)
    return value


def run():
    import httpx
    plan=prepare()
    require(not (BASE/'attempt_started.json').exists(),'existing_attempt_refuse_resend')
    req,_,manifest=materials()
    identities={}
    with httpx.Client(timeout=15) as client:
        for endpoint in plan['model_pins']:
            r=client.get(endpoint+'/v1/models');r.raise_for_status();identities[endpoint]=r.json()
    reg=json.loads((ROOT/'m16x/corpus_registry.json').read_text())
    for scope in reg['scopes'].values():
        require(scope['authorization_mode']=='explicit_evaluation_scope','registry_authorization')
        require(scope['dense_revision']==PINS[8001][1] and scope['dense_dim']==2048,'registry_encoder_pin')
    gate=preflight(MANIFEST,manifest_sha256=plan['manifest_sha256'],corpus_roots=plan['corpus_roots'],
        configured_roots=[str(IMAGE_ROOT)],intended_image_ids=[cid for cid in manifest if cid.startswith('image:')],
        authorized_source_ids=list(manifest),acl_scope=plan['acl_scope'],authorized_acl_scopes=['m16j:official_mmqa'],
        native_reranker=plan['native_reranker_required'],native_reader=plan['native_reader_required'],
        rerank_mode=plan['rerank_mode'],reader_enabled=True,image_cap=plan['image_cap'],
        maximum_images_per_request=plan['maximum_images_per_request'],
        model_pins=plan['model_pins'],model_identities=identities,capabilities=plan['capabilities'])
    write_json(BASE/'preflight.json',gate)
    write_json(ARCHIVE/'preflight_summary.json',{k:v for k,v in gate.items() if k!='images'} | {
        'image_count':len(gate['images']),'image_identity_inventory_sha256':digest(gate['images']),
        'model_identities':identities})
    allowed={r['sha256'] for r in gate['images'].values()}
    def validator(payload):
        observation=payload_identity(payload)
        require(bool(observation['images']),'required_native_payload_missing')
        require(all(r['sha256'] in allowed for r in observation['images']),'unauthorized_payload_hash')
        return observation
    hash_ids={}
    for cid,value in gate['images'].items():hash_ids.setdefault(value['sha256'],[]).append(cid)
    env=os.environ.copy()
    env.update(MMR_GATEWAY_PORT='18045',MMR_MEDIA_ROOTS=str(IMAGE_ROOT),MMR_CORPUS_MEDIA_CHECK='1',
        MMR_CORPUS_REGISTRY=str(ROOT/'m16x/corpus_registry.json'),MMR_RETRIEVAL_TRACE='1',
        MMR_M15F_VISUAL_RETRIEVAL='1',MMR_M16P_MODALITY_AWARE_RETRIEVAL='1',MMR_M16J_EVAL='1',
        MMR_M16J_TEXT_SCOPE='m16x_mmqa_text',MMR_M16J_VISUAL_SCOPE='m16x_mmqa_visual',
        MMR_M16T_EVAL='1',MMR_M16T_CROSS_SOURCE_SELECTOR='1',MMR_M16O_NATIVE_EVIDENCE_PACKAGING='1',
        MMR_M16O_NATIVE_IMAGE_CAP='5',MMR_M16W_SOURCE_BINDING='0',
        MMR_READER_TYPED_CONTRACT='typed_answer_citations_v1',MMR_READER_ANSWER_CONTRACT='concise_v1',
        MMR_EVAL_MAX_MODEL_CALLS='1',MMR_PROVIDER_MAX_RETRIES='0',MMR_PROVIDER_RESEND_ON_500='0',
        MMR_READER_OBSERVABILITY='1',MMR_READER_FINGERPRINT_KEY='m16z-consumed-smoke',MMR_RERANK_IMAGES='all',
        RERANKER_SERVICE_URL='http://127.0.0.1:18063',GENERATION_SERVICE_URL='http://127.0.0.1:18064')
    env['MMR_NATIVE_MEDIA_GATE_FILE']=str(BASE/'preflight.json')
    # Gate actual child configuration, not an unrelated declared profile.
    require(env['MMR_MEDIA_ROOTS'].split(os.pathsep)==gate['roots'],'launch_root_mismatch')
    require(env['MMR_CORPUS_MEDIA_CHECK']=='1' and env['MMR_RERANK_IMAGES']==gate['rerank_mode'],'launch_mode_mismatch')
    rr=Recorder(18063,'http://127.0.0.1:8002','reranker',4,hash_ids,output_dir=BASE/'wire',validator=validator)
    rd=Recorder(18064,'http://127.0.0.1:8003','reader',4,hash_ids,output_dir=BASE/'wire',validator=validator)
    rr.start();rd.start()
    write_json(BASE/'attempt_started.json',{'plan_sha256':digest(plan),'resend_permitted':False})
    rows=[]
    try:
        subprocess.run([str(PYTHON),'scripts/service_manager.py','start'],cwd=REPO,env=env,check=True)
        with httpx.Client(timeout=180) as client:
            for q in plan['qids']:
                path=BASE/'cases'/f'{q}.json';request=body(req[q]);request['retrieval_only']=False
                write_json(path,{'state':'started','request_id':q,'request_sha256':digest(request)})
                before=(len(rr.records),len(rd.records));start=time.perf_counter()
                response=client.post('http://127.0.0.1:18045/v1/search',json=request,headers={'X-Request-ID':'m16z_'+q})
                p=response.json();t=p['telemetry']
                require(len(rr.records)==before[0]+1 and len(rd.records)==before[1]+1,'unexpected_provider_call_count')
                require(t['rerank_status']=='APPLIED','reranker_fallback')
                rr_ids=[cid for cid in t['retrieval_trace']['reranker']['input_candidate_ids'] if cid.startswith('image:')]
                native=t['native_evidence_packaging']['candidate_ids']
                checks={'reranker':verify_wire(rr_ids,rr.records[-1],gate),'reader':verify_wire(native,rd.records[-1],gate)}
                require(rr.records[-1]['status']==rd.records[-1]['status']==200,'provider_not_accepted')
                require(t['reader_physical_dispatch_count']==p['usage']['model_calls']==1,'erased_dispatch_accounting')
                require(t['reader_provider_call_count']==1,'erased_provider_accounting')
                row={'state':'completed','request_id':q,'http_status':response.status_code,'application_status':p['status'],
                    'elapsed_ms':(time.perf_counter()-start)*1000,'checks':checks,
                    'image_retrieval_succeeded':bool(t['retrieval_trace']['channels'].get('visual')),
                    'selected_ids':t['evidence_candidate_ids'],'usage':p['usage'],
                    'native_payload_available':True,'providers_accepted':True,'provider_consumption':'UNOBSERVABLE',
                    'answer_release':t.get('answer_release'),'typed_contract':t.get('typed_contract'),
                    'citation_verifier_status':t['citation_verifier_status'],'fallbacks':t['fallbacks'],
                    'reader_execution':t['reader_execution'],'inference_dispatches':t['inference_dispatches']}
                write_json(path,row);rows.append(row)
                print(json.dumps({'qid':q,'status':p['status'],'calls':p['usage']['model_calls'],'native':len(native)}),flush=True)
    finally:
        subprocess.run([str(PYTHON),'scripts/service_manager.py','stop'],cwd=REPO,env=env)
        rr.close();rd.close()
        for name,records in [('reranker',rr.records),('reader',rd.records)]:write_json(ARCHIVE/'wire'/f'{name}.json',records)
        write_json(ARCHIVE/'smoke.json',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','run','confirm']);a=p.parse_args()
    if a.phase=='confirm':
        require(len(json.loads((ARCHIVE/'smoke.json').read_text()))==4,'initial_smoke_incomplete')
        BASE=BASE/'confirmation';ARCHIVE=ARCHIVE/'confirmation'
    prepare() if a.phase=='prepare' else run()
