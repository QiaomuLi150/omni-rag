"""Independent frozen-pool acceptance; selector implementation is imported unchanged."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import hashlib
import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.experiments.m16t_cross_source_selection import read_jsonl,write_json,digest,candidate_pool,support_ids,stage_sets,percentile
from research.experiments.m16r_gold_reader_packaging_validation import set_reader_environment,build_controller
from research.experiments.m16t_live_reader_canary import run_case,summarize
from research.experiments.m16j_run_paired_eval import _request_body
from src.gateway.evidence_selectors import select_cross_source
from src.gateway.production_controller import ProductionMultimodalController,_m16t_cross_source_selector_flag
from src.search.corpus_registry import CorpusRegistry
ROOT = eval_data_root(repo_root(__file__))
BASE=ROOT/'m16x'
PINS={8001:('Qwen/Qwen3-VL-Embedding-2B','9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda'),8002:('Qwen/Qwen3-VL-Reranker-2B','4bd860ac4f15ad1897a214615cccc700f8f71818'),8003:('Qwen/Qwen3.5-9B','c202236235762e1c871ad0ccb60c8ee5ba337b9a')}

def materials():
    f=BASE/'frozen_v1'
    return ({r['qid']:r for r in read_jsonl(f/'frozen_requests.jsonl')},{r['qid']:r for r in read_jsonl(f/'frozen_evaluator.jsonl')},{r['item_id']:r for r in read_jsonl(f/'corpus_manifest.jsonl')})

def body(row):
    r=_request_body(row,'cross_source','m16x_mmqa');r['request_options']['retrieval_only']=True
    # retrieval_only is a top-level API option.
    r['request_options'].pop('retrieval_only');r['retrieval_only']=True
    return r

def registry():
    src=ROOT/'m16t/m16t_corpus_registry_v1.json'
    value=json.loads(src.read_text().replace('m16t','m16x'))
    write_json(BASE/'corpus_registry.json',value)

def require_unseen_support(gold,prior_ids):
    exposed=[q for q,row in gold.items() if set(support_ids(row)) & prior_ids]
    if exposed:
        raise ValueError(f'Independent preflight rejected {len(exposed)} questions with prior corpus support exposure; no live workload started')

def preflight(live=False):
    import os
    req,gold,manifest=materials();reg=CorpusRegistry.from_file(BASE/'corpus_registry.json')
    if not 0<len(req)<=200 or req.keys()!=gold.keys():raise ValueError('cohort mismatch')
    if live:
        prior_ids=set()
        for path in ROOT.glob('m16*/**/corpus_manifest.jsonl'):
            if 'm16x' not in path.parts:prior_ids.update(r.get('item_id','') for r in read_jsonl(path))
        require_unseen_support(gold,prior_ids)
    for k in ['text','visual','unified']:
        spec=reg.resolve('m16x_mmqa_'+k)
        if spec.dense_revision!=PINS[8001][1] or spec.dense_dim!=2048:raise ValueError('encoder mismatch')
    os.environ.update(MMR_M16J_EVAL='1',MMR_M16J_TEXT_SCOPE='m16x_mmqa_text',MMR_M16J_VISUAL_SCOPE='m16x_mmqa_visual')
    for row in req.values():
        plan,error=ProductionMultimodalController._normalize_multimodal_plan(body(row)['request_options']['multi_modal_plan'])
        if error:raise ValueError(error)
    for r in manifest.values():
        content=Path(r['image_path']).read_bytes() if r.get('image_path') else r['content'].encode()
        if hashlib.sha256(content).hexdigest()!=r['source_hash_sha256']:raise ValueError('payload identity mismatch')
    set_reader_environment(native_packaging=True,fingerprint_key='m16x-reader-v1')
    os.environ.update(MMR_M16T_EVAL='0',MMR_M16T_CROSS_SOURCE_SELECTOR='0')
    if _m16t_cross_source_selector_flag():raise ValueError('baseline selector active')
    os.environ.update(MMR_M16T_EVAL='1',MMR_M16T_CROSS_SOURCE_SELECTOR='1')
    if not _m16t_cross_source_selector_flag():raise ValueError('candidate flag inactive')
    os.environ.update(MMR_M16T_EVAL='0',MMR_M16T_CROSS_SOURCE_SELECTOR='0')
    ids={}
    if live:
        import httpx
        with httpx.Client(timeout=15) as client:
            for port,(model,revision) in PINS.items():
                r=client.get(f'http://127.0.0.1:{port}/v1/models');r.raise_for_status();ids[str(port)]=r.json()
                if not any(x['id']==model and revision in str(x) for x in r.json()['data']):raise ValueError('model pin mismatch')
            for spec in reg.scopes().values():
                r=client.get('http://127.0.0.1:6333/collections/'+spec.collection_name);r.raise_for_status()
    record={'questions':len(req),'primary_budget':2*len(req),'aa_budget':4,'repair_budget':0,'physical_ceiling':2*len(req)+4,'identities':ids,'typed':'typed_answer_citations_v1','answer':'concise_v1','native_cap':5,'evidence_cap':5,'max_generation_tokens':256,'dataset':json.loads((BASE/'frozen_v1/freeze_summary.json').read_text()),'code_hashes':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/gateway/source_binding.py','src/gateway/production_controller.py','src/gateway/evidence_selectors.py','research/experiments/m16k_forensics.py','research/experiments/m16x_acceptance.py']}}
    write_json(BASE/'preflight.json',record)
    return req,gold,manifest

def retrieve(endpoint):
    import httpx
    req,gold,manifest=preflight(True)
    with httpx.Client(timeout=180) as client:
        for q,row in sorted(req.items()):
            path=BASE/'retrieval/cases'/f'{q}.json'
            if path.exists():
                prior=json.loads(path.read_text())
                if prior['state']!='completed':raise RuntimeError('uncertain retrieval; refusing resend')
                continue
            write_json(path,{'state':'started','request_sha256':digest(body(row))})
            start=time.perf_counter();r=client.post(endpoint+'/v1/search',json=body(row),headers={'X-Request-ID':'m16x_retrieve_'+q});r.raise_for_status();p=r.json();t=p['telemetry']
            write_json(path,{'state':'completed','qid':q,'elapsed_ms':(time.perf_counter()-start)*1000,'response':p})
            if t.get('rerank_status') not in ['APPLIED','APPLIED_PARTIAL']:raise RuntimeError('reranking not applied: stop')
            if (t.get('inference_dispatches') or {}).get('physical_dispatch_count',0):raise RuntimeError('retrieval triggered reader')
            print(json.dumps({'retrieved':q}),flush=True)

def plans():
    req,gold,manifest=materials();result={}
    for q,row in req.items():
        r=json.loads((BASE/'retrieval/cases'/f'{q}.json').read_text());t=r['response']['telemetry'];trace=t['retrieval_trace']
        pool=candidate_pool(trace,manifest)
        start=time.perf_counter();selected,diag=select_cross_source(pool,query=row['question'],limit=5,required_modalities={'text','visual'},native_image_limit=5)
        result[q]={'vanilla':[r['candidate_id'] for r in pool[:5]],'cross':[r['candidate_id'] for r in selected],'upstream_sha256':digest(pool),'stages':{k:sorted(v) for k,v in stage_sets(trace).items()},'selector_ms':(time.perf_counter()-start)*1000,'diagnostics':diag}
    return result

def read():
    import os
    from research.experiments.m16w_reader_reliability import reconstruct
    from research.experiments.m16t_live_reader_canary import score
    req,gold,manifest=preflight(True);path=BASE/'plans.json'
    if path.exists(): plan=json.loads(path.read_text())
    else:plan=plans();write_json(path,plan)
    controller=build_controller('http://127.0.0.1:8003',180);order=sorted(req,key=digest)
    if len(order)*2>400:raise ValueError('primary ceiling exceeded')
    def check(q):
        rows={arm:json.loads((BASE/'reader/cases'/arm/(q+'.json')).read_text()) for arm in ['current','bound']}
        if any(r['state']!='completed' for r in rows.values()):raise ValueError('canary observation incomplete; stop expansion')
        for arm,r in rows.items():
            if not r.get('typed_contract',{}).get('enabled'):raise ValueError('typed contract not active')
            if r['selected_ids']!=plan[q]['cross']:raise ValueError('selection mismatch')
            if score(r['public_answer'],gold[q])!=(r['official_em'],r['official_f1']):raise ValueError('scoring mismatch')
        a,b=rows['current'],rows['bound']
        if a['native_image_ids']!=b['native_image_ids']:raise ValueError('native IDs differ')
        if a['native_payload_agreement']!=b['native_payload_agreement']:raise ValueError('native hashes differ')
        old,_=reconstruct(req[q]['question'],plan[q]['cross'],manifest,False)
        new,_=reconstruct(req[q]['question'],plan[q]['cross'],manifest,True)
        if old['media']!=new['media'] or not new['prompt'].startswith(old['prompt']):raise ValueError('representation escaped intervention')
        for arm,call in [('current',old),('bound',new)]:
            d=rows[arm]['reader_metadata']['reader_dispatches'][0]
            if hashlib.sha256(call['prompt'].encode()).hexdigest()!=d['prompt_sha256']:raise ValueError('live prompt hash mismatch')
        return {'qid':q,'parity':True,'scoring':True}
    for i,q in enumerate(order):
        for arm in (['current','bound'] if i%2==0 else ['bound','current']):
            os.environ['MMR_M16W_SOURCE_BINDING']='1' if arm=='bound' else '0'
            r=run_case(controller=controller,qid=q,request=req[q],gold=gold[q],manifest=manifest,selected_ids=plan[q]['cross'],arm=arm,output_dir=BASE/'reader',ordinal=i,physical_budget=0,dispatch_budget=1)
            if r['state']=='started':raise RuntimeError('uncertain primary; no resend')
        print(json.dumps({'pair':i+1,'total':len(order)}),flush=True)
        if i==3:write_json(BASE/'canary_integrity.json',[check(k) for k in order[:4]])
    for i,q in enumerate(order[:2]):
        for arm in ['aa1','aa2']:
            os.environ['MMR_M16W_SOURCE_BINDING']='0'
            r=run_case(controller=controller,qid=q,request=req[q],gold=gold[q],manifest=manifest,selected_ids=plan[q]['cross'],arm=arm,output_dir=BASE/'reader',ordinal=i,physical_budget=0,dispatch_budget=1)
            if r['state']=='started':raise RuntimeError('uncertain AA; no resend')

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['registry','preflight','retrieve','read']);p.add_argument('--endpoint',default='http://127.0.0.1:18040');a=p.parse_args()
    if a.phase=='registry':registry()
    elif a.phase=='preflight':preflight(True)
    elif a.phase=='retrieve':retrieve(a.endpoint)
    else:read()
if __name__=='__main__':main()

