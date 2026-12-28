"""Frozen, evaluator-only M16 scope closeout. No retrieval or production changes."""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.experiments.m16x_acceptance import ROOT,PINS,materials
from research.experiments.m16t_cross_source_selection import write_json,digest,support_ids,percentile
from research.experiments.m16v_analysis import cases
from research.experiments.m16w_reader_reliability import reconstruct
from research.experiments.m16r_gold_reader_packaging_validation import set_reader_environment,build_controller,evidence_from_manifest
from research.experiments.m16t_live_reader_canary import score,gold_answers
from src.gateway.typed_answer_contract import CONTRACT_ANSWER_ONLY,response_format,parse,canonical_answer_for_release
from src.gateway.native_media_integrity import preflight,payload_identity,verify_wire,require
from src.gateway.dispatch_fence import DispatchLedger
from src.gateway.production_controller import ProductionRoute
from research.experiments.m16y_visual_path import Recorder

REPO=Path(__file__).resolve().parents[2]
BASE=ROOT/'m16_final'
ARCHIVE=REPO/'docs/sdd/omni/m16_final'
FROZEN=ROOT/'m16x/frozen_v1'
CLOSED_PROTOCOL=('Answer the question concisely. Return only the shortest answer value; do not explain your reasoning. '
                 'Return JSON with exactly answer and status. Use status answered with a nonempty answer, '
                 'or status insufficient_evidence with an empty answer.\nQuestion: ')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    set_reader_environment(native_packaging=True,fingerprint_key='m16-final-consumed')
    os.environ.update(MMR_M16W_SOURCE_BINDING='0',MMR_MEDIA_ROOTS=str(FROZEN/'images'),MMR_CORPUS_MEDIA_CHECK='1')
    os.environ.pop('MMR_NATIVE_MEDIA_GATE_FILE',None)
    os.environ.pop('MMR_READER_PRIVATE_RECORD_DIR',None)


def table_audit(gold,ids,manifest,prompt):
    result=[]
    # Coordinates are used solely to audit usability, never to choose/repair rows.
    indices=[]
    for answer in gold['answers']+[a for group in gold.get('intermediate_answers',[]) for a in group]:
        indices.extend(answer.get('table_indices',[]))
    for cid in ids:
        item=manifest[cid]
        if item['modality']!='TABLE':continue
        table=item.get('table') or {};headers=[h['column_name'] for h in table.get('header',[])]
        rows=table.get('table_rows',[]);checks=[]
        for pair in indices:
            ri,ci=pair
            valid=0<=ri<len(rows) and 0<=ci<len(headers)
            row=' | '.join(str(c.get('text','')) for c in rows[ri]) if valid else ''
            checks.append({'row':ri,'column':ci,'coordinate_valid':valid,
                           'whole_row_in_prompt':bool(row) and row in prompt})
        result.append({'candidate_id':cid,'header_count':len(headers),'row_count':len(rows),
                       'headers_present':bool(headers) and all(h in prompt for h in headers),
                       'row_checks':checks,'table_hash':digest(table),
                       'usable':bool(headers) and bool(rows) and all(h in prompt for h in headers)
                                and all(c['coordinate_valid'] and c['whole_row_in_prompt'] for c in checks)})
    return result


def prepare():
    req,gold,manifest=materials();old=cases(ROOT/'m16x/reader','current');bound=cases(ROOT/'m16x/reader','bound')
    require(len(req)==len(old)==len(bound)==200,'cohort mismatch')
    environment();rows={}
    for q in sorted(req,key=digest):
        required=support_ids(gold[q]);selected=required[:5]
        call,meta=reconstruct(req[q]['question'],selected,manifest,False)
        tables=table_audit(gold[q],selected,manifest,call['prompt'])
        native=(meta.get('native_evidence_packaging') or {})['candidate_ids']
        source_complete=set(required).issubset(set(selected))
        physical_complete=source_complete and all(cid in native for cid in required if cid.startswith('image:'))
        titles=[manifest[cid]['source_name'] for cid in required if cid.startswith('image:')]
        answers=gold_answers(gold[q])
        rows[q]={'required_ids':required,'selected_ids':selected,'native_ids':native,
            'source_complete':source_complete,'physical_complete_planned':physical_complete,
            'usable_complete_planned':physical_complete and all(t['usable'] for t in tables),
            'block_capacity_limited':len(required)>5,'image_capacity_limited':sum(cid.startswith('image:') for cid in required)>5,
            'table_audit':tables,'pack_observation':meta['evidence_pack_observation'],
            'gold_prompt_sha256':hashlib.sha256(call['prompt'].encode()).hexdigest(),
            'max_tokens':call['max_tokens'],'temperature':call['temperature'],
            'closed_prompt_sha256':hashlib.sha256((CLOSED_PROTOCOL+req[q]['question']).encode()).hexdigest(),
            'baseline_complete':bool(old[q].get('physical_support_complete')),
            'answer_string_in_image_title':any(a.strip().casefold() in t.casefold() for a in answers for t in titles if a.strip()),
            'title_in_gold_prompt':any(t in call['prompt'] for t in titles if t),
            'baseline_parameters':(old[q].get('reader_metadata',{}).get('reader_dispatches') or [{}])[0].get('generation')}
    require(sum(r['baseline_complete'] for r in rows.values())==41,'historical support denominator changed')
    historical_panel=json.loads((REPO/'docs/sdd/omni/m16y/historical_case_audit.json').read_text())
    exclude={'3e75d8d1d559779c7fb813f40f0f2d24','280f2aa2719ffaa86694ecc075a1f554',
             '25c60290ed9e72efbc04c19e325c5edc','44123fa5c6e06cbba8d03512a9e3c9af'}
    panel=[r['qid'] for r in historical_panel if r['qid'] not in exclude and
           (r['control'] or r['observed_discrepancy']!='original_source_question_ambiguity')]
    config={'starting_commit':'a3e6d5b861634727363e52819ea0a2b02fe74b0b',
        'population':'all 200 consumed M16-X image+table questions; no new independent claims',
        'qids':list(rows),'initial_reader_generations':400,'absolute_reader_ceiling':1200,
        'concurrency':1,'retries':0,'resends':0,'repair_generations':0,
        'block_cap':5,'image_cap':5,'temperature':0.0,'max_tokens':'per-question captured existing production answer cap, identical in new arms',
        'seed':'not exposed by existing VLLMProvider adapter; not supplied',
        'binding':False,'answer_contract':'concise_v1','gold_contract':'typed_answer_citations_v1',
        'closed_contract':CONTRACT_ANSWER_ONLY,'closed_protocol':CLOSED_PROTOCOL,
        'gold_answers_in_requests':False,'gold_source_selection':'evaluator-only annotated sources; original order; no answer-dependent row edits',
        'model_pins':{f'http://127.0.0.1:{p}':list(pin) for p,pin in PINS.items()},
        'source_hashes':{name:sha(FROZEN/name) for name in ['corpus_manifest.jsonl','frozen_requests.jsonl','frozen_evaluator.jsonl']},
        'implementation_hashes':{name:sha(REPO/name) for name in ['research/experiments/m16_final_study.py','src/gateway/production_controller.py','src/gateway/base.py','src/gateway/typed_answer_contract.py','research/experiments/m16k_forensics.py']},
        'repetition_rule':'After repetition 0, run repetitions 1 and 2 only if any paired question/source-cluster 95% CI for gold minus baseline or gold minus closed on all/159 cases contains 0 or +0.10, or gold EM is in [0.35,0.50], or invalid/unresolved outputs exceed 5%. Repetitions are clustered within questions, never independent samples.',
        'decision_rule':{'integrity_min_usable_gold_fraction':0.90,'material_em_gain':0.10,
            'coverage':'gold minus baseline AND gold minus closed >=0.10 on 159 cases, with question AND source-cluster CI lower bounds >0; >=15 recovered baseline-wrong questions',
            'reader':'gold usable EM <0.50 plus >=5 manually verified non-format clear wrong-with-complete cases in the frozen panel (>=10 usable panel cases); <0.35 signals low ceiling but is not sufficient alone',
            'outcome':'coverage only -> COVERAGE_PRIORITY; coverage plus substantial clear residual -> MIXED_BOTTLENECK; limited coverage benefit plus substantial clear residual -> READER_PRIORITY; ambiguous/unstable integrity -> INCONCLUSIVE',
            'thresholds_guidance_only':[0.35,0.50]},
        'clear_error_audit_panel':panel,
        'panel_scope':'purposive previously inspected M16-Y clear cases and controls, excluding known annotation ambiguities, protected-attribute identification and answer-granularity-only error; not a population semantic-error estimator',
        'capacity_policy':'All 200 remain denominators. Bounded/truncated gold packages are explicitly incomplete; no answer-dependent repairs or cohort exclusions.'}
    path=BASE/'plan.json'
    if path.exists() and json.loads(path.read_text())!=config:
        require(not list(BASE.glob('repetition_*_started.json')),'cannot revise plan after generation')
        previous=json.loads(path.read_text());write_json(BASE/'pre_generation_drafts'/f'{digest(previous)}.json',previous)
    write_json(path,config)
    write_json(BASE/'feasibility.json',rows)
    write_json(ARCHIVE/'plan.json',config)
    summary={'n':200,'historical_complete':41,'historical_incomplete':159,
        **{k:sum(bool(r[k]) for r in rows.values()) for k in ['physical_complete_planned','usable_complete_planned','block_capacity_limited','image_capacity_limited','answer_string_in_image_title','title_in_gold_prompt']},
        'required_block_counts':dict(Counter(len(r['required_ids']) for r in rows.values()))}
    write_json(ARCHIVE/'feasibility_summary.json',summary)
    print(json.dumps(summary,indent=2))


def live(repetition,resume=False):
    import httpx
    plan=json.loads((BASE/'plan.json').read_text());feas=json.loads((BASE/'feasibility.json').read_text())
    require(repetition in [0,1,2],'invalid repetition')
    if repetition:
        authorization=json.loads((BASE/'repetition_decision.json').read_text())
        require(authorization['repeat_required'],'repetition not required by frozen rule')
    require(all(sha(FROZEN/name)==value for name,value in plan['source_hashes'].items()),'freeze changed')
    expected=dict(plan['implementation_hashes'])
    amendment=BASE/'implementation_amendment.json'
    if amendment.exists():
        correction=json.loads(amendment.read_text())
        require(correction['original_hash']==expected['research/experiments/m16_final_study.py'],'amendment original hash mismatch')
        expected['research/experiments/m16_final_study.py']=correction['corrected_hash']
    require(all(sha(REPO/name)==value for name,value in expected.items()),'frozen implementation changed')
    require(resume or not (BASE/f'repetition_{repetition}_started.json').exists(),'existing repetition refused; use --resume for undispatched cases')
    environment();req,gold,manifest=materials();identities={}
    with httpx.Client(timeout=15) as client:
        for endpoint in plan['model_pins']:
            r=client.get(endpoint+'/v1/models');r.raise_for_status();identities[endpoint]=r.json()
    gate=preflight(FROZEN/'corpus_manifest.jsonl',manifest_sha256=plan['source_hashes']['corpus_manifest.jsonl'],
        corpus_roots=[str(FROZEN/'images')],configured_roots=os.environ['MMR_MEDIA_ROOTS'].split(os.pathsep),
        intended_image_ids=[cid for cid in manifest if cid.startswith('image:')],authorized_source_ids=list(manifest),
        acl_scope='m16j:official_mmqa',authorized_acl_scopes=['m16j:official_mmqa'],native_reranker=False,
        native_reader=True,rerank_mode='none',reader_enabled=True,image_cap=5,maximum_images_per_request=5,
        model_pins=plan['model_pins'],model_identities=identities,
        capabilities={'visual_embeddings':True,'reader_native_images':True})
    gate_path=BASE/f'gate_{repetition}.json';write_json(gate_path,gate)
    write_json(ARCHIVE/f'preflight_{repetition}.json',{k:v for k,v in gate.items() if k!='images'}|{'images_checked':len(gate['images']),'inventory_sha256':digest(gate['images']),'identities':identities})
    pending={}
    def validate(payload):
        observation=payload_identity(payload)
        checked=verify_wire(pending['native_ids'],observation,gate,required=pending['arm']=='gold_only')
        return observation|{'request_id':pending['request_id'],'identity_check':checked}
    proxy=Recorder(18066,'http://127.0.0.1:8003',f'reader_{repetition}',400,{},output_dir=BASE/'wire',validator=validate)
    old_wire=BASE/'wire'/f'reader_{repetition}.json'
    if resume and old_wire.exists():proxy.records=json.loads(old_wire.read_text())
    proxy.start();c=build_controller('http://127.0.0.1:18066',180)
    if not (BASE/f'repetition_{repetition}_started.json').exists():
        write_json(BASE/f'repetition_{repetition}_started.json',{'plan_sha256':digest(plan),'no_resend':True})
    try:
        for i,q in enumerate(plan['qids']):
            for arm in (['gold_only','closed_book'] if (i+repetition)%2==0 else ['closed_book','gold_only']):
                path=BASE/'cases'/str(repetition)/arm/f'{q}.json'
                if path.exists():
                    require(resume,'existing request refused')
                    continue  # Never resend a started, failed, or completed request.
                pending.update(arm=arm,native_ids=feas[q]['native_ids'] if arm=='gold_only' else [],request_id=f'm16final_{repetition}_{arm}_{q}')
                write_json(path,{'state':'started','qid':q,'arm':arm,'repetition':repetition,'automatic_resend':False})
                ledger=DispatchLedger(pending['request_id'],total_budget=1);obs={};start=time.perf_counter();before=len(proxy.records)
                record={'qid':q,'arm':arm,'repetition':repetition,'state':'completed'}
                try:
                    if arm=='gold_only':
                        os.environ['MMR_NATIVE_MEDIA_GATE_FILE']=str(gate_path)
                        evidence=[evidence_from_manifest(cid,manifest,assembly='m16_final_oracle') for cid in feas[q]['selected_ids']]
                        internal,meta=c._generate_answer(req[q]['question'],ProductionRoute.QWEN_IMAGE,evidence,180,
                            dispatch_ledger=ledger,execution_observation=obs)
                        answer=meta.get('_canonical_answer_for_release') or ''
                        typed=meta.get('typed_contract') or {}
                        record.update(typed_contract=typed,canonical_release_valid=typed.get('status') in ['answered','insufficient_evidence'])
                        record['citation_valid']=bool(c._verify_answer(internal,__import__('research.experiments.m16r_gold_reader_packaging_validation',fromlist=['evidence_citations']).evidence_citations(evidence),evidence)[1])
                    else:
                        os.environ.pop('MMR_NATIVE_MEDIA_GATE_FILE',None)
                        ledger.authorize('closed_book','QWEN_TEXT','primary_answer',reason='authorized_closed_book')
                        result,_=ledger.invoke('closed_book','QWEN_TEXT','primary_answer',lambda:c.gateway.generate(
                            prompt=CLOSED_PROTOCOL+req[q]['question'],media=[],max_tokens=feas[q]['max_tokens'],temperature=0.0,
                            response_format=response_format(CONTRACT_ANSWER_ONLY)),reason='authorized_closed_book')
                        record.update(usage={'input_tokens':result.prompt_tokens if result.usage_available else None,'output_tokens':result.completion_tokens if result.usage_available else None},
                            finish_reason=result.finish_reason,provider_status=result.provider_status)
                        typed=parse(result.text,CONTRACT_ANSWER_ONLY);answer=canonical_answer_for_release(typed)
                        record.update(typed_contract={'enabled':True,'status':typed.status,'contract':CONTRACT_ANSWER_ONLY},canonical_release_valid=True)
                    record.update(public_answer=answer,abstained=not bool(answer))
                except Exception as exc:
                    record.update(state='unresolved',error_type=type(exc).__name__,error_code=getattr(exc,'code',None),public_answer='',abstained=True,canonical_release_valid=False)
                record.update(official_em=score(record['public_answer'],gold[q])[0],official_f1=score(record['public_answer'],gold[q])[1],
                    elapsed_ms=(time.perf_counter()-start)*1000,dispatch_ledger=ledger.snapshot(),reader_execution=obs,
                    physical_complete=arm=='gold_only' and feas[q]['physical_complete_planned'],
                    usable_complete=arm=='gold_only' and feas[q]['usable_complete_planned'])
                if arm=='gold_only' and obs.get('dispatches'):
                    require(obs['dispatches'][0]['prompt_sha256']==feas[q]['gold_prompt_sha256'],'gold prompt differs from frozen payload')
                if len(proxy.records)>before:
                    require(len(proxy.records)==before+1,'unexpected extra provider calls')
                    record['wire']=proxy.records[-1]
                    require(record['wire']['state']=='completed' and record['wire']['status']==200,'provider/wire failure; stop without resend')
                else:record['physical_complete']=record['usable_complete']=False
                write_json(path,record)
                if record['state']=='unresolved' and record['error_type'] not in ['DispatchFenceError','TypedContractError']:
                    raise RuntimeError('unexpected failure; preserve records and stop')
            if i%10==0:print(json.dumps({'repetition':repetition,'questions_completed':i+1,'reader_calls':len(proxy.records)}),flush=True)
    finally:
        proxy.close();os.environ.pop('MMR_NATIVE_MEDIA_GATE_FILE',None)
        write_json(ARCHIVE/'wire'/f'reader_{repetition}.json',proxy.records)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','live']);p.add_argument('--repetition',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    prepare() if a.phase=='prepare' else live(a.repetition,a.resume)
