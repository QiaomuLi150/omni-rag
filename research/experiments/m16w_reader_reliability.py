"""Offline evidence audit and bounded consumed-data source-binding comparison."""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.experiments.m16v_acceptance import ROOT,BASE as V,materials,PINS
from research.experiments.m16v_analysis import cases,paired
from research.experiments.m16t_cross_source_selection import write_json,digest,percentile
from research.experiments.m16r_gold_reader_packaging_validation import evidence_from_manifest,set_reader_environment,build_controller
from research.experiments.m16t_live_reader_canary import run_case
from src.gateway.production_controller import ProductionMultimodalController,ProductionRoute
BASE=ROOT/'m16w'

class Capture:
    def __init__(self):self.calls=[]
    def generate(self,**kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=json.dumps({'answer':'','status':'insufficient_evidence','citations':[]}),finish_reason='stop',prompt_tokens=100,completion_tokens=20,model='offline-fake')

def reconstruct(query,ids,manifest,binding):
    os.environ['MMR_M16W_SOURCE_BINDING']='1' if binding else '0'
    reader=Capture();c=ProductionMultimodalController.__new__(ProductionMultimodalController)
    c.gateway=reader;c.max_image_pages=10;c.max_generation_tokens=256;c.max_model_calls=1;c.attachment_prompt_enabled=True;c.calculation_prompt='auto'
    evidence=[evidence_from_manifest(cid,manifest,assembly='m16w_offline') for cid in ids]
    _,meta=c._generate_answer(query,ProductionRoute.QWEN_IMAGE,evidence,180)
    return reader.calls[0],meta

def audit():
    req,gold,manifest=materials();a=cases(V/'reader','vanilla');b=cases(V/'reader','cross');set_reader_environment(native_packaging=True,fingerprint_key='m16w')
    wrong=[q for q in req if b[q].get('physical_support_complete') and not b[q].get('official_em')]
    emloss=[q for q in req if a[q].get('official_em') and not b[q].get('official_em')]
    physical_loss=[q for q in req if a[q].get('physical_support_complete') and not b[q].get('physical_support_complete')]
    correct=[q for q in sorted(req,key=digest) if b[q].get('physical_support_complete') and b[q].get('official_em')][:8]
    audit_ids=sorted(set(wrong+emloss+physical_loss+correct));rows=[]
    for q in audit_ids:
        old=b[q];original,meta=reconstruct(req[q]['question'],old['selected_ids'],manifest,False)
        bound,_=reconstruct(req[q]['question'],old['selected_ids'],manifest,True)
        dispatches=old.get('reader_metadata',{}).get('reader_dispatches',[])
        saved_hash=dispatches[0].get('prompt_sha256') if dispatches else None
        blocks=old.get('reader_metadata',{}).get('evidence_pack_observation',{}).get('blocks',[])
        details=[]
        for cid in old['selected_ids']:
            item=manifest[cid];table=item.get('table') or {};indices=[i for ans in gold[q]['answers'] for i in ans.get('table_indices',[]) if isinstance(ans,dict)]
            details.append({'candidate_id':cid,'title':item['source_name'],'modality':item['modality'],'source_hash':item['source_hash_sha256'],'table_headers':table.get('header'),'gold_referenced_table_cells_evaluator_only':indices,'table_rows':table.get('table_rows'),'native_path':item.get('image_path')})
        native=old.get('native_image_ids',[])
        title_missing=[cid for cid in native if manifest[cid]['source_name'] not in original['prompt']]
        labels=['missing_explicit_native_title_binding'] if title_missing else []
        if q in physical_loss:labels.append('missing_physical_evidence_selection_displacement')
        if old.get('abstained'):labels.append('abstention_on_answerable_benchmark')
        if (old.get('typed_contract') or {}).get('status')=='INVALID':labels.append('invalid_typed_output')
        if any(x.get('truncated') for x in blocks):labels.append('observed_block_truncation')
        if not old.get('official_em'):labels.append('semantic_grounding_step_unverified')
        from PIL import Image
        dimensions={}
        for cid in native:
            with Image.open(manifest[cid]['image_path']) as img:dimensions[cid]=list(img.size)
        rows.append({'qid':q,'question':req[q]['question'],'gold':gold[q]['answers'],'answer_types':[x.get('type') for x in gold[q]['answers']],'required_supports':gold[q]['supporting_context'],'groups':{'wrong_complete':q in wrong,'em_regression':q in emloss,'physical_regression':q in physical_loss,'correct_control':q in correct},'selected_ids':old['selected_ids'],'native_ids':native,'native_dimensions':dimensions,'sources':details,'blocks':blocks,'baseline_prompt':original['prompt'],'bound_prompt':bound['prompt'],'historical_prompt_hash_matches_reconstruction':saved_hash==hashlib.sha256(original['prompt'].encode()).hexdigest(),'native_titles_missing_from_prompt':title_missing,'media_parity':original['media']==bound['media'],'base_prompt_is_exact_prefix':bound['prompt'].startswith(original['prompt']),'historical_answer':old.get('public_answer'),'typed':old.get('typed_contract'),'citation_valid':old.get('structural_citation_valid'),'em':old.get('official_em'),'f1':old.get('official_f1'),'direct_observations':labels,'hypotheses':['visual_entity_or_cross_source_association_error'] if q in wrong else [],'provider_image_consumption':'UNOBSERVABLE'})
    write_json(BASE/'audit.json',rows)
    summary={'wrong_complete':len(wrong),'em_regressions':len(emloss),'physical_regressions':len(physical_loss),'correct_controls':len(correct),'unique_audited':len(rows),'taxonomy':dict(Counter(label for r in rows for label in r['direct_observations'])),'prompt_hash_matches':sum(r['historical_prompt_hash_matches_reconstruction'] for r in rows),'title_binding_defect_cases':sum(bool(r['native_titles_missing_from_prompt']) for r in rows)}
    write_json(BASE/'audit_summary.json',summary)
    # Freeze selection using only historical strata; no new reader outputs exist.
    selected=list(dict.fromkeys(sorted(wrong,key=digest)+sorted(emloss,key=digest)+sorted(physical_loss,key=digest)+correct))
    for kind in ['table','text']:
        options=[q for q in sorted(req,key=digest) if kind in req[q]['required_modalities'] and not b[q].get('official_em') and not b[q].get('physical_support_complete')]
        selected=list(dict.fromkeys(selected+options[:4]))
    if not 40<=len(selected)<=60:raise ValueError(f'invalid diagnostic size {len(selected)}')
    canary=[]
    for kind in ['table','text']:canary += [q for q in selected if kind in req[q]['required_modalities']][:2]
    order=list(dict.fromkeys(canary+selected))
    write_json(BASE/'plan.json',{'qids':order,'canary':canary,'criteria':'all historical wrong-complete and regressions; 8 correct-complete controls; first four hash-sorted wrong-incomplete per modality; canary 2 per modality','primary_ceiling':2*len(order),'repair_budget':0,'new_independent_questions':0,'selected_ids':{q:b[q]['selected_ids'] for q in order},'strata':dict(Counter('+'.join(req[q]['required_modalities']) for q in order)),'audit_summary':summary})
    print(json.dumps(summary,indent=2));print('evaluation questions',len(order))

def live():
    import httpx
    plan=json.loads((BASE/'plan.json').read_text());req,gold,manifest=materials()
    with httpx.Client(timeout=10) as client:
        r=client.get('http://127.0.0.1:8003/v1/models');r.raise_for_status()
        if not any(x['id']==PINS[8003][0] and PINS[8003][1] in str(x) for x in r.json()['data']):raise ValueError('reader pin mismatch')
        write_json(BASE/'model_identity.json',r.json())
    set_reader_environment(native_packaging=True,fingerprint_key='m16w-live')
    c=build_controller('http://127.0.0.1:8003',180)
    for i,q in enumerate(plan['qids']):
        for arm in (['current','bound'] if i%2==0 else ['bound','current']):
            os.environ['MMR_M16W_SOURCE_BINDING']='1' if arm=='bound' else '0'
            r=run_case(controller=c,qid=q,request=req[q],gold=gold[q],manifest=manifest,selected_ids=plan['selected_ids'][q],arm=arm,output_dir=BASE/'reader',ordinal=i,physical_budget=0,dispatch_budget=1)
            if r['state']=='started':raise RuntimeError('uncertain request: no resend')
        print(json.dumps({'pair':i+1,'total':len(plan['qids'])}),flush=True)

def analyze():
    plan=json.loads((BASE/'plan.json').read_text());a=cases(BASE/'reader','current');b=cases(BASE/'reader','bound');qs=plan['qids'];req,gold,manifest=materials()
    if set(a)!=set(qs) or set(b)!=set(qs):raise ValueError('incomplete run')
    result={'paired':paired(a,b,qs),'arms':{},'selected_parity':sum(a[q]['selected_ids']==b[q]['selected_ids'] for q in qs),'native_parity':sum(a[q].get('native_image_ids')==b[q].get('native_image_ids') for q in qs if a[q]['state']==b[q]['state']=='completed')}
    for arm,records in [('current',a),('bound',b)]:
        done=[r for r in records.values() if r['state']=='completed']
        result['arms'][arm]={'completed':len(done),'missing':len(qs)-len(done),'status':dict(Counter(r.get('typed_contract',{}).get('status','missing') for r in records.values())),'physical_complete':sum(r['physical_support_complete'] for r in done),'correct_complete':sum(r['official_em'] and r['physical_support_complete'] for r in done),'citations_valid':sum(r['structural_citation_valid'] for r in done),'canonical_valid':sum(r['canonical_release_valid'] for r in done),'calls':sum(r.get('reader_call_count',0) for r in records.values()),'provider_calls':sum(r.get('provider_call_count',0) for r in records.values()),'latency_ms':{k:percentile([r['reader_latency_ms'] for r in done],v) for k,v in [('p50',.5),('p95',.95)]},'tokens':{k:sum(r['reader_metadata'].get(k) or 0 for r in done) for k in ['input_tokens','output_tokens']},'native_bytes':sum(v['byte_length'] for r in done for v in r['native_payload_agreement']['checked'])}
    result['abstention_transitions']=dict(Counter(str(a[q].get('abstained'))+'->'+str(b[q].get('abstained')) for q in qs))
    result['joint']=paired(a,b,[q for q in qs if a[q]['state']==b[q]['state']=='completed'])
    set_reader_environment(native_packaging=True,fingerprint_key='m16w-offline-parity')
    parity=[]
    for q in qs:
        current,_=reconstruct(req[q]['question'],plan['selected_ids'][q],manifest,False)
        bound,_=reconstruct(req[q]['question'],plan['selected_ids'][q],manifest,True)
        matches={}
        for arm,call,records in [('current',current,a),('bound',bound,b)]:
            dispatches=records[q].get('reader_metadata',{}).get('reader_dispatches',[])
            matches[arm]=bool(dispatches) and dispatches[0].get('prompt_sha256')==hashlib.sha256(call['prompt'].encode()).hexdigest()
        parity.append({'qid':q,'live_prompt_hash_matches':matches,'prefix_only_change':bound['prompt'].startswith(current['prompt']),'media_equal':bound['media']==current['media'],'generation_equal':bound['max_tokens']==current['max_tokens'] and bound['temperature']==current['temperature'],'pack_observation_equal':a[q].get('reader_metadata',{}).get('evidence_pack_observation')==b[q].get('reader_metadata',{}).get('evidence_pack_observation')})
    write_json(BASE/'representation_parity.json',parity)
    result['representation_parity']={k:sum(r[k] for r in parity) for k in ['prefix_only_change','media_equal','generation_equal','pack_observation_equal']}
    result['representation_parity']['live_hash_match_both']=sum(all(r['live_prompt_hash_matches'].values()) for r in parity)
    write_json(BASE/'summary.json',result);print(json.dumps(result,indent=2))
    write_json(BASE/'paired_cases.json',[{'qid':q,'question':req[q]['question'],'gold':gold[q]['answers'],'current':a[q],'bound':b[q]} for q in qs])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['audit','live','analyze']);args=p.parse_args()
    {'audit':audit,'live':live,'analyze':analyze}[args.phase]()
