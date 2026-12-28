"""Score persisted M17-B reader results; never constructs model requests."""
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
from collections import Counter

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.m17b_contract_offline import DATA,OUT,HP,read,rows,write,filehash,digest
from research.experiments.m17b_contract_parity import check_pair
from research.experiments.omni_m15_i_a import hotpot_grade
from research.experiments.omni_m15_i_b import _strip_known_citations
from research.experiments.m16k_forensics import official_list_em,official_list_f1


def grade(answer,g,family):
    if family=='hotpot':return hotpot_grade(answer,g['gold_aliases'])
    answers=[str(a['answer']) for a in g['answers']]
    return {'em':bool(official_list_em([answer],answers)),'f1':official_list_f1([answer],answers)}


def percentiles(values):
    values=sorted(values)
    return {'n':len(values),'p50':statistics.median(values) if values else None,
            'p95_nearest_rank':values[math.ceil(.95*len(values))-1] if values else None}


def summarize(records):
    scores={}
    for name in ['raw_public','citation_stripped','canonical']:
        subset=[r for r in records if r['grades'][name] is not None]
        scores[name]={'applicable':len(subset),'em':sum(r['grades'][name]['em'] for r in subset),
                      'f1_mean':statistics.mean(r['grades'][name]['f1'] for r in subset) if subset else None}
    tokens={k:{'total':sum(r[k] for r in records),'mean':statistics.mean(r[k] for r in records),**percentiles([r[k] for r in records])} for k in ['input_tokens','output_tokens']}
    return {'n':len(records),'grades':scores,'answered':sum(not r['abstained'] for r in records),'abstained':sum(r['abstained'] for r in records),
            'invalid_typed':sum(r['typed_status'] in {'INVALID','INVALID_COMPLETION_LENGTH'} for r in records),'missing_public_answer':sum(not r['public_answer'] for r in records),
            'primary_completed_release_failed':sum(r['operational_failure'] for r in records),
            'citation_failures':dict(Counter(r['citation_reason'] for r in records)),
            'complete_support_dispatched':sum(r['support_complete'] for r in records),'physical_qwen_posts':sum(r['physical_posts'] for r in records),
            'reader_latency_ms':percentiles([r['reader_latency_ms'] for r in records if r['reader_latency_ms'] is not None]),
            'reader_replay_boundary_ms':percentiles([r['boundary_ms'] for r in records if r['boundary_ms'] is not None]),'tokens':tokens}


def boundary_metrics(scored,fixtures):
    by_id={}
    for r in scored:by_id.setdefault(r['case_id'],{})[r['arm']]=r
    matched={};transitions=Counter();controls={}
    for family in ['all','hotpot','image_text','image_table']:
        ps=[d for d in by_id.values() if (family=='all' or d['legacy']['family']==family)
            and all(d[a]['boundary_ms'] is not None for a in ['legacy','typed'])]
        matched[family]={a:{'reader_ms':percentiles([d[a]['reader_latency_ms'] for d in ps]),
                           'boundary_ms':percentiles([d[a]['boundary_ms'] for d in ps])} for a in ['legacy','typed']}
        matched[family]['boundary_p95_change_pct']=100*(matched[family]['typed']['boundary_ms']['p95_nearest_rank']/matched[family]['legacy']['boundary_ms']['p95_nearest_rank']-1)
    for f in fixtures:
        a,b=[by_id[f['case_id']][arm] for arm in ['legacy','typed']]
        transitions['legacy_withheld_to_typed_answered']+=a['abstained'] and not b['abstained']
        transitions['legacy_answered_to_typed_withheld']+=not a['abstained'] and b['abstained']
        transitions['newly_answered_wrong_official']+=a['abstained'] and not b['abstained'] and not b['grades']['raw_public']['em']
        if f['historical_stratum']=='already_canonical_correct':
            controls[f['case_id']]={'typed_exact':b['grades']['raw_public']['em'],'source_complete':b['support_complete']}
    token_totals={a:sum(r['output_tokens'] for r in scored if r['arm']==a) for a in ['legacy','typed']}
    return {'matched_completed_pairs_latency':matched,'public_response_transitions':dict(transitions),
            'historical_canonical_controls':controls,'output_token_reduction_pct':100*(1-token_totals['typed']/token_totals['legacy']),
            'full_pipeline_latency':'UNMEASURED','p95_convention':'nearest rank; missing failure timings not reconstructed'}


def analyze(canary=False):
    fixtures=read(DATA/'fixtures.json');plan=read(DATA/'plan.json')
    if canary:fixtures=fixtures[:4]
    gold_hp={g['case_id']:g for g in read(HP/'private_evaluator_records.json')['records'] if g['case_id'] in {f['case_id'] for f in fixtures if f['family']=='hotpot'}}
    gold_s={g['qid']:g for g in rows(DATA.parent/'m16s/frozen_v1/frozen_evaluator.jsonl') if g['qid'] in {f['case_id'] for f in fixtures if f['family']!='hotpot'}}
    assessment=read(DATA/'semantic_assessments.json') if (DATA/'semantic_assessments.json').exists() else {}
    scored=[];pairs=[]
    for f in fixtures:
        g=(gold_hp if f['family']=='hotpot' else gold_s)[f['case_id']]
        required=set(g['target_ids']) if f['family']=='hotpot' else {s['doc_part']+':'+s['doc_id'] for s in g['supporting_context']}
        arm_rows={}
        for arm in ['legacy','typed']:
            r=read(DATA/'cases'/f"{f['case_id']}_{arm}.json")
            failed=r['state']!='completed'
            assert r['physical_posts']==1
            assert r['wire']==plan['reader_expected'][f['case_id']+'_'+arm]
            if failed:
                receipt=read(DATA/'wire'/f"{f['case_id']}_{arm}_response.json")
                assert receipt['http']==200 and receipt['body']['choices'][0]['finish_reason']=='length'
                assert r['error'].startswith('DispatchFenceError:') and 'model dispatch budget' in r['error']
                # No salvaged public answer or invented application telemetry.
                # Delivery is attested by the *actual* frozen wire-body hash,
                # not by reconstructing a successful execute()/release result.
                r={**r,'provider_response':receipt['body'],'public_answer':'','verified_citations':[],
                   'canonical_genuinely_present':False,'abstained':True,'citation_reason':'PRIMARY_COMPLETED_RELEASE_FAILED_FENCE',
                   'typed_contract':{'status':'INVALID_COMPLETION_LENGTH' if arm=='typed' else 'NOT_APPLICABLE'},
                   'reader':{'generation_latency_ms':None},'reader_boundary_elapsed_ms':None}
                delivered=[e['candidate_id'] for e in f['evidence']]
                native=[e['candidate_id'] for e in f['evidence'] if e.get('image_path')]
                delivery_provenance='ACTUAL_WIRE_HASH_MATCHES_FROZEN_PAYLOAD; execution telemetry unavailable'
            else:
                assert r['ledger']['physical_dispatch_count']==1
                dispatch=r['execution']['dispatches'];assert len(dispatch)==1 and dispatch[0]['dispatch_started']
                delivered=dispatch[0]['evidence_contract']['delivered_canonical_evidence_ids']
                native=r['execution']['native_evidence_packaging']['candidate_ids']
                delivery_provenance='APPLICATION_DISPATCH_AND_ACTUAL_WIRE_HASH'
            physical={cid for cid in delivered if not cid.startswith('image:')}|set(native)
            allowed={e['candidate_id'] for e in f['evidence']}
            assert set(r['verified_citations'])<=allowed and set(delivered)<=allowed
            response=r['provider_response'];usage=response['usage']
            assert isinstance(usage['prompt_tokens'],int) and isinstance(usage['completion_tokens'],int)
            stripped=_strip_known_citations(r['public_answer'],r['verified_citations'])
            row={'case_id':f['case_id'],'family':f['family'],'arm':arm,
                 'public_answer':r['public_answer'],'public_answer_sha256':digest(r['public_answer']),
                 'grades':{'raw_public':grade(r['public_answer'],g,f['family']),
                           'citation_stripped':grade(stripped,g,f['family']),
                           'canonical':grade(r['canonical_answer'],g,f['family']) if r['canonical_genuinely_present'] else None},
                 'abstained':r['abstained'],'typed_status':r['typed_contract']['status'],
                 'operational_failure':failed,'delivery_provenance':delivery_provenance,
                 'citation_reason':r['citation_reason'],'authorized_citations':True,'factual_entailment':'UNVERIFIED',
                 'abstention_correctness':'UNVERIFIED' if r['abstained'] else 'NOT_APPLICABLE',
                 'support_complete':required<=physical,'selected_complete':required<=allowed,
                 'native_ids':native,'delivered_ids':delivered,'input_tokens':usage['prompt_tokens'],'output_tokens':usage['completion_tokens'],
                 'finish_reason':response['choices'][0]['finish_reason'],'physical_posts':r['physical_posts'],
                 'reader_latency_ms':r['reader']['generation_latency_ms'],'boundary_ms':r['reader_boundary_elapsed_ms']}
            scored.append(row);arm_rows[arm]=row
        a=read(DATA/'cases'/f"{f['case_id']}_legacy.json");b=read(DATA/'cases'/f"{f['case_id']}_typed.json")
        check_pair(a['wire'],b['wire'])
        if a['state']==b['state']=='completed':assert a['selected']==b['selected']
        assert arm_rows['legacy']['delivered_ids']==arm_rows['typed']['delivered_ids']
        assert arm_rows['legacy']['native_ids']==arm_rows['typed']['native_ids']
        ga,gb=[arm_rows[arm]['grades']['citation_stripped']['em'] for arm in ['legacy','typed']]
        ann=assessment.get(f['case_id'],{'category':'UNVERIFIED','reason':'No independent semantic adjudication; EM/substring alone cannot distinguish factual and format changes.'})
        assert ann['category'] in {'FORMAT_ONLY','SUBSTANTIVE_GAIN','SUBSTANTIVE_REGRESSION','UNVERIFIED','NO_CHANGE'}
        pairs.append({'case_id':f['case_id'],'family':f['family'],'em_legacy':ga,'em_typed':gb,
                      'official_transition':'GAIN' if gb and not ga else 'REGRESSION' if ga and not gb else 'TIE',
                      'semantic_category':ann['category'],'semantic_reason':ann['reason'],'evidence_parity':True})
    grouped={family:{arm:summarize([r for r in scored if r['arm']==arm and (family=='all' or r['family']==family)])
                    for arm in ['legacy','typed']} for family in ['all','hotpot','image_text','image_table']}
    diffs=[int(p['em_typed'])-int(p['em_legacy']) for p in pairs];rng=random.Random(20261116)
    boot=sorted(sum(rng.choice(diffs) for _ in diffs)/len(diffs) for _ in range(10000))
    summary={'canary_only':canary,'n_pairs':len(pairs),'paired_official_transitions':dict(Counter(p['official_transition'] for p in pairs)),
             'semantic_categories':dict(Counter(p['semantic_category'] for p in pairs)),
             'citation_stripped_em_difference':statistics.mean(diffs),'descriptive_paired_case_bootstrap_ci95':[boot[249],boot[9749]],
             'independence_claim':False,'task_profiles':grouped,'physical_qwen_posts':sum(r['physical_posts'] for r in scored),
             'native_attachment_count':sum(len(read(DATA/'cases'/f"{f['case_id']}_{arm}.json")['wire']['image_sha256']) for f in fixtures for arm in ['legacy','typed']),
             'other_model_calls':0,'retrieval_queries':0,'gateway_requests':0,'all_pairs_evidence_parity':True,
             'length_finishes':sum(r['finish_reason']=='length' for r in scored),
             'full_pipeline_gateway_latency':'UNMEASURED; frozen reader replay excludes retrieval and HTTP admission'}
    prefix='canary_' if canary else ''
    write(OUT/(prefix+'summary.json'),summary)
    write(OUT/(prefix+'case_scores.json'),scored);write(OUT/(prefix+'paired_results.json'),pairs)
    if not canary:write(OUT/'boundary_statistics.json',boundary_metrics(scored,fixtures))
    print(json.dumps({k:v for k,v in summary.items() if k!='task_profiles'}))


if __name__=='__main__':analyze('--canary' in sys.argv)
