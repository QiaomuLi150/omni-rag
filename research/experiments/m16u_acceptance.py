"""Fixed-upstream M16-U reader comparison with offline preflight and durable dispatches."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.experiments.m16t_cross_source_selection import candidate_pool, read_jsonl, write_json, digest
from research.experiments.m16t_live_reader_canary import run_case, summarize
from research.experiments.m16r_gold_reader_packaging_validation import set_reader_environment, build_controller
from src.gateway.evidence_selectors import select_cross_source
from src.search.corpus_registry import CorpusRegistry
ROOT = eval_data_root(repo_root(__file__))

def preflight():
    base=ROOT/'m16t'; frozen=base/'frozen_v1'
    registry=CorpusRegistry.from_file(base/'m16t_corpus_registry_v1.json')
    for name in ['unified','text','visual']:
        spec=registry.resolve('m16t_mmqa_'+name)
        assert spec.dense_revision=='9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda'
        assert spec.dense_dim==2048
        if spec.bm25_path: assert spec.bm25_path.is_file()
    req={r['qid']:r for r in read_jsonl(frozen/'frozen_requests.jsonl')}
    gold={r['qid']:r for r in read_jsonl(frozen/'frozen_evaluator.jsonl')}
    manifest={r['item_id']:r for r in read_jsonl(frozen/'corpus_manifest.jsonl')}
    assert len(req)==100 and req.keys()==gold.keys()
    plans={}
    for p in sorted((base/'live_full_v1_cross/cases').glob('*.json')):
        r=json.loads(p.read_text()); t=r['response']['telemetry']; q=r['qid']
        assert r['http_status']==200 and t['multimodal_plan']['linkage_mode']=='cross_source'
        assert t['multimodal_plan']['scopes']=={'text':'m16t_mmqa_text','visual':'m16t_mmqa_visual'}
        assert t['rerank_status'] in ['APPLIED','APPLIED_PARTIAL']
        pool=candidate_pool(t['retrieval_trace'],manifest)
        assert pool
        for item in pool:
            assert item['candidate_id'] in manifest
            if str(item['modality']).upper()=='IMAGE': assert Path(item['image_path']).is_file()
        selected,diag=select_cross_source(pool,query=req[q]['question'],limit=5,required_modalities={'text','visual'},native_image_limit=5)
        plans[q]={'vanilla':[x['candidate_id'] for x in pool[:5]],'cross':[x['candidate_id'] for x in selected], 'upstream_sha256':digest(pool),'diagnostics':diag}
    assert plans.keys()==req.keys()
    return req,gold,manifest,plans

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--live',action='store_true'); a=ap.parse_args()
    req,gold,manifest,plans=preflight(); out=ROOT/'m16u/matched_v1'
    write_json(out/'preflight.json',{'questions':100,'plans':plans,'http_workload':0,'primary_ceiling':200,'aa_ceiling':0,'repair_ceiling':0,'physical_ceiling':200,'gold_blind_order':'ascending SHA256(qid), first 20 canary','fresh':False,'reader_typed_contract':'typed_answer_citations_v1','reader_answer_contract':'concise_v1','native_image_cap':5,'evidence_cap':5,'max_generation_tokens':256,'dataset_freeze':json.loads((ROOT/'m16t/frozen_v1/freeze_summary.json').read_text())})
    if not a.live: print('offline preflight passed'); return
    import httpx
    with httpx.Client(timeout=10) as client:
        models=client.get('http://127.0.0.1:8003/v1/models'); models.raise_for_status(); identity=models.json()
    assert any(x.get('id')=='Qwen/Qwen3.5-9B' and 'c202236235762e1c871ad0ccb60c8ee5ba337b9a' in str(x) for x in identity['data'])
    write_json(out/'model_identity.json',identity)
    set_reader_environment(native_packaging=True,fingerprint_key='m16u-reader-v1')
    controller=build_controller('http://127.0.0.1:8003',180)
    order=sorted(req,key=lambda q:digest(q)); records={'vanilla':[],'cross':[]}; calls=0
    for i,q in enumerate(order):
        for arm in (['vanilla','cross'] if i%2==0 else ['cross','vanilla']):
            # The reused case writer supplies crash-safe started records and a
            # one-dispatch ledger. No completion repairs are authorized.
            r=run_case(controller=controller,qid=q,request=req[q],gold=gold[q],manifest=manifest,selected_ids=plans[q][arm],arm=arm,output_dir=out,ordinal=i,physical_budget=0,dispatch_budget=1)
            records[arm].append(r); calls+=int(r.get('reader_call_count',0))
            assert calls<=200
            # Preserve an exhausted/uncertain request without resending it;
            # its paired outcome remains missing in the comparison.
        result={'arms':{k:summarize(v) for k,v in records.items()},'physical_calls':calls,'http_workload':0,'primary_attempts':sum(map(len,records.values())),'repairs':0,'aa':0}
        pairs=list(zip(records['vanilla'],records['cross']))
        delta=[int(bool(b.get('official_em')))-int(bool(a.get('official_em'))) for a,b in pairs]
        rng=random.Random(16); boot=sorted(sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(2000))
        result['paired']={'em_gains':delta.count(1),'em_losses':delta.count(-1),'em_delta_ci95':[boot[50],boot[1949]],'missing_as_failure_for_ci':True,'physical_gains':sum(not x.get('physical_support_complete') and bool(y.get('physical_support_complete')) for x,y in pairs),'physical_losses':sum(bool(x.get('physical_support_complete')) and not y.get('physical_support_complete') for x,y in pairs)}
        write_json(out/'summary.json',result)
        print(json.dumps({'pairs':i+1,'calls':calls,'em':[result['arms'][k]['official_em'] for k in ['vanilla','cross']]}),flush=True)
        if i==19 and all(result['arms'][k]['official_em']==0 for k in records):
            print('Zero-EM canary stop: no expansion'); break

if __name__=='__main__':main()
