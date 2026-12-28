"""Post-persistence M17-A scoring/accounting and preservation checks only."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.m17a_diagnostic_audit import DATA,OUT,EVAL,read,rows,digest,filehash,write,verification_fields
from research.experiments.m17a_live_preflight import CAPS


def native_response(raw):
    raw=raw.get('details') or raw
    native=raw.get('native',raw)
    return raw,native,native.get('metrics',native.get('telemetry',{}))


def main():
    from research.experiments.omni_m15_i_a import hotpot_grade
    from research.experiments.omni_m15_i_b import _strip_known_citations
    from bench.omni_smoke import yes_no_correct
    from research.experiments.m16g_score_videoqa import _answer_grade
    from research.experiments.m16k_forensics import official_list_em,official_list_f1
    plan=read(DATA/'live_plan.json');live=read(OUT/'live_results.json');amend=read(OUT/'mmqa_readiness/live_results.json')
    assert len(live)==7 and len(amend)==2
    all_cases=[(r,DATA) for r in live]+[(r,DATA/'mmqa_readiness') for r in amend]
    totals={n:0 for n in CAPS};mini_matches=0;scored=[]
    for r,root in all_cases:
        raw=read(root/'responses'/f"{r['id']}.json");public,native,t=native_response(raw)
        calls={n:[c for c in cs if c['method']=='POST' and c.get('forward_started')] for n,cs in r['provider_calls'].items()}
        for n,cs in calls.items():totals[n]+=len(cs)
        for c in calls['qdrant']:assert c['upstream_http']==c['returned_http']==200
        budget=t.get('minicpm_request_budget') or {}
        if budget:
            stages=[s for s in budget['stages'] if s.get('attempted')]
            assert sorted(s['request_sha256'] for s in stages)==sorted(c['request_sha256'] for c in calls['minicpmo'])
            assert budget['outstanding_reserved']==0;mini_matches+=len(stages)
        citations=native.get('citations') or []
        cids=[c.get('citation_id') or c.get('evidence_id') for c in citations]
        answer=str(public.get('answer') or '')
        stripped=_strip_known_citations(answer,cids)
        evidence=native.get('evidence') or [];selected={str(e.get('candidate_id') or e.get('evidence_id')) for e in evidence}
        dispatch=(t.get('reader_execution') or {}).get('dispatches') or []
        delivered=set(c for d in dispatch if d.get('dispatch_started') for c in d.get('evidence_contract',{}).get('delivered_canonical_evidence_ids',[]))
        native_ids=(t.get('reader_execution') or {}).get('native_evidence_packaging',{}).get('candidate_ids',[])
        scalar_text={cid for cid in delivered if not cid.startswith('image:')}
        physical=scalar_text|set(native_ids)
        scores=None;coverage=None
        if r['id']=='text_qa':
            ref=read(DATA/'gold_references_only.json')['text_qa'];g=next(g for g in read(ref['path'])['records'] if g['case_id']==ref['case_id'])
            scores={'raw_public':hotpot_grade(answer,g['gold_aliases']),'known_citation_stripped':hotpot_grade(stripped,g['gold_aliases'])}
            coverage={'selected_complete':set(g['target_ids'])<=selected,'reader_delivered_complete':set(g['target_ids'])<=delivered}
        elif r['id'] in {'image_text_eval_ready','image_table_eval_ready'}:
            ref=read(DATA/'mmqa_readiness/gold_refs.json')[r['id']];g=next(g for g in rows(ref['path']) if g['qid']==ref['qid'])
            gold=[str(a['answer']) for a in g['answers']]
            scores={'raw_public_em':official_list_em([answer],gold),'raw_public_f1':official_list_f1([answer],gold),
                    'known_citation_stripped_em':official_list_em([stripped],gold),'known_citation_stripped_f1':official_list_f1([stripped],gold),
                    'gold_answer_count':len(gold),'semantic_grade':'UNVERIFIED'}
            required={s['doc_part']+':'+s['doc_id'] for s in g['supporting_context']}
            stats=t.get('multimodal_channel_stats') or {};union={v for ch in ['text','visual'] for v in stats.get(ch,{}).get('candidate_ids',[])}
            fused=set(stats.get('_fusion',{}).get('candidate_ids',[]))
            coverage={'required_count':len(required),'channel_union_complete':required<=union,'fusion_complete':required<=fused,
                      'selected_complete':required<=selected,'physically_delivered_complete':required<=physical,
                      'physical_status_note':'Application dispatch identity only; provider attention is unobservable'}
        elif r['id']=='audio_retrieval':
            frozen=read(REPO/'docs/sdd/omni/m16_b/frozen_workload_manifest.json')
            request=next(q for q in plan['requests'] if q['id']==r['id'])
            q=next(q for q in frozen['queries'] if q['query_text']==request['body']['query'])
            gold=next(g for g in frozen['qrels'] if g['query_id']==q['query_id'])['gold_candidate_id']
            ledger=t.get('stage_ledger') or [];rank=next((i+1 for i,e in enumerate(ledger) if e['candidate_id']==gold),None)
            scores={'gold_rank':rank,'hit1':int(rank==1),'hit5':int(rank is not None and rank<=5),'hit20':int(rank is not None and rank<=20)}
        elif r['id']=='audio_qa':
            ref=read(DATA/'gold_references_only.json')['audio_qa'];case=ref['case']
            # Load only the consumed case's labels, after its response exists.
            from src.omni.audio_qa_grading import normalize_answer
            values=[]
            with Path(ref['annotation_path']).open(newline='') as f:
                for q in csv.DictReader(f):
                    if q['file_name'].strip()==case['archive_member'] and q['QuestionText'].strip()==case['question']:
                        values.append(normalize_answer(q['answer']))
            counts=Counter(values);top=max(counts.values());aliases=sorted(v for v,n in counts.items() if n==top)
            assert len(aliases)==1 and hashlib.sha256(json.dumps(aliases,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()==case['gold_alias_hash']
            scores={'task':case['task_type'],'explicit_yes_no_correct':yes_no_correct(aliases[0],stripped),'annotators':len(values),'gold_hash_verified':True,'event_perception_entailment':'UNVERIFIED'}
        elif r['id']=='video_retrieval':
            ledger=t.get('stage_ledger') or [];scores={'gold_parent':'video7013','hit_at_1':int(bool(ledger) and ledger[0]['candidate_id'].startswith('video7013_seg_')),
                                                     'hit_at_5':int(any(e['candidate_id'].startswith('video7013_seg_') for e in ledger[:5]))}
        elif r['id']=='video_qa':
            ref=read(DATA/'gold_references_only.json')['video_qa'];g=next(g for g in read(ref['path'])['sources'] if g['video_id']==ref['video_id'] and str(g['qid'])==ref['qid'])
            scores={'frozen_option_grade':_answer_grade(answer,g['options'],int(g['gold_answer_index'])),'semantic_grade':'UNVERIFIED',
                    'temporal_localization':'NOT_APPLICABLE_FULL_SOURCE_PREFLIGHT'}
        else:
            assert t.get('routing_reason')=='M16J_CROSS_SOURCE_EVAL_ONLY'
            assert not any(calls[n] for n in ['embedding','reranker','reasoner','minicpmo'])
        answered=native.get('outcome')=='ANSWERED_SUPPORTED' and bool(dispatch or calls['minicpmo'])
        structural=bool(citations) and all(c.get('citation_valid',True) for c in citations) and set(cids)<=selected
        scored.append({'id':r['id'],'family':r['family'],'request_id':r['request_id'],'http':r['http'],'application_status':native.get('status'),
                       'outcome':native.get('outcome'),'route':t.get('route_selected'),'routing_reason':t.get('routing_reason'),
                       'answer':answer,'scores':scores,'support_coverage':coverage,'selected_ids':sorted(selected),'reader_delivered_ids':sorted(delivered),
                       'native_image_ids':native_ids,'citation_ids':cids,'verification':verification_fields(bool(selected),structural,answered),
                       'reader_typed_contract':t.get('typed_contract'),'primary_failure_reason':t.get('primary_failure_reason'),
                       'rerank_status':t.get('rerank_status'),'physical_posts':{n:len(v) for n,v in calls.items()},'elapsed_ms':r['elapsed_ms'],
                       'provider_elapsed_ms':{n:sum(c['elapsed_ms'] for c in cs) for n,cs in calls.items()},'minicpm_budget':budget or None})
    assert all(totals[n]<=CAPS[n] for n in CAPS);assert totals['minicpmo']==mini_matches==5
    assert read(OUT/'live_accounting.json')['gateway_http']==9
    assert read(OUT/'mmqa_readiness/accounting.json')['gateway_posts']==2
    serialized=read(OUT/'live_accounting.json')['serialized_image_payloads']+read(OUT/'mmqa_readiness/accounting.json')['serialized_image_payloads']
    assert serialized<=64
    inv=read(DATA/'inventory.json');assert all(filehash(p)==h for p,h in inv['inputs_sha256'].items())
    assert all(filehash(REPO/p)==h for p,h in plan['code_sha256'].items())
    suites=list(ET.parse(DATA/'cpu.xml').getroot().iter('testsuite'));cpu={k:sum(int(s.get(k,0)) for s in suites) for k in ['tests','failures','errors','skipped']}
    assert cpu=={'tests':117,'failures':0,'errors':0,'skipped':0}
    # A strict option-letter parser hazard is reported, never used to regrade.
    nextgqa=read(EVAL/'m16g/scored_results.json');alerts=[]
    for c in nextgqa['cases']:
        for arm in ['baseline','handoff']:
            a=c[arm];g=a['answer_grade']
            if g.get('match_method')=='explicit_letter' and not re.match(r'^\s*(?:Answer\s*:\s*)?[A-E](?:[.)\]:]|\s*$)',a.get('answer',''),re.I):
                alerts.append({'video_id':c.get('video_id'),'arm':arm,'existing_grade':g,'note':'Explicit-letter regex can match ordinary article a after uppercasing; not a semantic regrade.'})
    write(OUT/'scorer_boundary_audit.json',{'nextgqa_existing_parser_alerts':alerts,'historical_results_regraded':False,
        'synthetic_parser_boundary_demonstration':_answer_grade('A child is lying down.',['clap proudly','sits','lay on floor','picks cup','crawl'],2),
        'canonicalizer_independent_changes':0,'semantic_classes_not_manufactured':True})
    write(OUT/'preflight_reconciled.json',{'cases':scored,'physical_posts':totals,'gateway_posts':9,'gateway_metadata_gets':2,'gateway_http':11,
        'serialized_image_payloads':serialized,'minicpm_stage_hash_matches':mini_matches,'cpu':cpu,
        'original_ceiling_preserved_except_explicit_gateway_readiness_amendment':True,'diagnostic_expansion_executed':False})
    # Preserve all prior closeout files; no historical scorer/tool is rerun.
    preservation=[]
    for name in ['post_m16_final_acceptance','post_m16_corpus_transport','post_m16_operational_closeout']:
        root=REPO/'docs/sdd/omni'/name
        files=subprocess.check_output(['git','ls-tree','-r','--name-only',plan['base_head'],str(root.relative_to(REPO))],cwd=REPO,text=True).splitlines()
        for f in files:assert hashlib.sha256(subprocess.check_output(['git','show',plan['base_head']+':'+f],cwd=REPO)).hexdigest()==filehash(REPO/f)
        ip=root/('external_evidence_inventory.json' if name=='post_m16_final_acceptance' else 'external_inventory.json');history=read(ip)
        histroot=Path(history.get('root') or history['external_root'])
        for f in history['files']:assert filehash(histroot/f['path'])==f['sha256']
        preservation.append({'archive':name,'committed_files':len(files),'external_files':len(history['files']),'mismatches':0})
    write(OUT/'preservation.json',{'prior_closeouts':preservation,'historical_input_files':len(inv['inputs_sha256']),'input_mismatches':0})
    write(OUT/'external_inventory.json',{'root':str(DATA),'files':[{'path':str(p.relative_to(DATA)),'bytes':p.stat().st_size,'sha256':filehash(p)} for p in sorted(DATA.rglob('*')) if p.is_file()]})
    print(json.dumps({'physical_posts':totals,'serialized_images':serialized,'cpu':cpu,'scores':{r['id']:r['scores'] for r in scored}}))


if __name__=='__main__':main()
