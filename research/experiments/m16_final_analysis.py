"""Offline decision analysis, source-cluster uncertainty and join feasibility."""
import argparse
import hashlib
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import unquote,urlparse
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.experiments.m16_final_study import BASE,ARCHIVE,FROZEN,materials,cases,ROOT,write_json,digest,support_ids,percentile,gold_answers
from research.experiments.m16t_cross_source_selection import stage_sets


def normalize(value):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',str(value)).casefold()))


def aliases(item):
    out=[item.get('source_name','')]
    url=item.get('source_url','')
    if '/wiki/' in url:out.append(unquote(urlparse(url).path.split('/wiki/',1)[1]).replace('_',' '))
    out.extend(item.get('aliases') or [])
    if item.get('caption'):out.append(item['caption'])
    return sorted(set(x.strip() for x in out if isinstance(x,str) and x.strip()))


def row_index(manifest,normalized):
    index=defaultdict(set);availability={}
    for cid,item in manifest.items():
        if item['modality']!='TABLE':continue
        table=item.get('table') or {};headers=table.get('header',[]);rows=table.get('table_rows',[])
        columns=[i for i,h in enumerate(headers) if any(h.get('metadata',{}).get(k) for k in ['image_associated_column','entities_column','is_key_column'])]
        fallback=not columns
        if fallback and headers:columns=[0]
        availability[cid]={'headers':len(headers),'rows':len(rows),'label_columns':columns,'fallback_first_column':fallback}
        for ri,row in enumerate(rows):
            for ci in columns:
                if ci>=len(row):continue
                cell=row[ci];names=[cell.get('text','')]
                names += [link.get('wiki_title','') for link in cell.get('links',[])]
                for name in names:
                    key=normalize(name) if normalized else name.strip()
                    if key:index[key].add((cid,ri,ci))
    return index,availability


def gold_rows(g):
    answers=g['answers']+[a for group in g.get('intermediate_answers',[]) for a in group]
    return set(p[0] for a in answers for p in a.get('table_indices',[]))


def audit_row_whitespace(feas,manifest):
    """Correct a measurement false-negative; never change a reader payload."""
    verified={};corrections=[]
    for q,row in feas.items():
        valid=row['usable_complete_planned']
        if row['physical_complete_planned'] and not valid:
            checks=[]
            for table in row['table_audit']:
                item=manifest[table['candidate_id']];content=item['content'].strip()
                pack=next(p for p in row['pack_observation']['blocks'] if p['candidate_id']==table['candidate_id'])
                rows=item['table']['table_rows']
                present=all(c['coordinate_valid'] and
                    ' | '.join(v['text'] for v in rows[c['row']]).rstrip() in content for c in table['row_checks'])
                checks.append(table['headers_present'] and not pack['truncated'] and present)
            valid=bool(checks) and all(checks)
            if valid:corrections.append(q)
        verified[q]=valid
    result={'frozen_usable_count':sum(r['usable_complete_planned'] for r in feas.values()),
            'verified_usable_count':sum(verified.values()),'corrected_qids':corrections,
            'reason':'Original complete-row substring included trailing whitespace in final empty cells. Existing production serializer strips trailing whitespace; rows/cells were delivered, with no truncation.',
            'payloads_changed':False,'gold_labels_changed':False,'frozen_classifications_preserved':True}
    write_json(ARCHIVE/'row_usability_audit_correction.json',result)
    return verified


def offline():
    req,gold,manifest=materials();plan=json.loads((BASE/'plan.json').read_text())
    feas=json.loads((BASE/'feasibility.json').read_text());old=cases(ROOT/'m16x/reader','current')
    indices={mode:row_index(manifest,mode=='normalized') for mode in ['exact','normalized']}
    # Construct every alias-to-row match before consulting any per-question gold.
    matches={mode:{} for mode in indices}
    for mode,(index,_) in indices.items():
        for cid,item in manifest.items():
            if item['modality']!='IMAGE':continue
            hit=set()
            for alias in aliases(item):hit.update(index.get(normalize(alias) if mode=='normalized' else alias.strip(),set()))
            by_table=defaultdict(list)
            for table,row,column in sorted(hit):by_table[table].append({'row':row,'column':column})
            matches[mode][cid]=dict(by_table)
    join_cases=[];stages=[]
    for q in plan['qids']:
        trace=json.loads((ROOT/'m16x/retrieval/cases'/f'{q}.json').read_text())['response']['telemetry']['retrieval_trace']
        sets=stage_sets(trace);required=set(support_ids(gold[q]));source_rows=gold_rows(gold[q])
        rr=trace['reranker']['output_candidate_ids'];old_selected=old[q]['selected_ids']
        record={'qid':q,'required_ids':sorted(required),'baseline_selected_complete':required.issubset(old_selected),
            'stages':{k:required.issubset(v) for k,v in sets.items()},
            'fusion_lost':required.issubset(sets['channel_union']) and not required.issubset(sets['fusion']),
            'missing_from_fusion':sorted(required-sets['fusion']),
            'budgets':{}}
        for k in [5,8,10]:
            oracle=required.issubset(sets['fusion']) and len(required)<=k
            feasible=oracle and sum(cid.startswith('image:') for cid in required)<=5
            record['budgets'][str(k)]={'reranked_prefix_complete':required.issubset(rr[:k]),
                'source_oracle_complete':oracle,'image_cap5_oracle_complete':feasible,
                'recoverable_incomplete_selection':feasible and not required.issubset(old_selected)}
        stages.append(record)
        for mode in indices:
            for image in sorted(cid for cid in required if cid.startswith('image:')):
                for table in sorted(cid for cid in required if cid.startswith('table:')):
                    hit=matches[mode][image].get(table,[]);rows=sorted(set(x['row'] for x in hit));columns=sorted(set(x['column'] for x in hit))
                    label='unique' if len(rows)==1 else 'multiple' if rows else 'none'
                    join_cases.append({'qid':q,'mode':mode,'image_id':image,'table_id':table,'rows':rows,'columns':columns,'class':label,
                        'annotated_rows':sorted(source_rows),'annotated_row_compatible':bool(rows) and set(rows).issubset(source_rows),
                        'unique_row_not_annotated':len(rows)==1 and rows[0] not in source_rows,
                        'association_tokens_estimated':math.ceil(len(f'Image {image} corresponds to table {table} row {rows[0] if rows else "?"}.')/4) if rows else None})
        # Realistic candidate-pair burden, without using gold to construct matches.
        for image in sorted(cid for cid in sets['fusion'] if cid.startswith('image:')):
            for table in sorted(cid for cid in sets['fusion'] if cid.startswith('table:')):
                rows=sorted(set(x['row'] for x in matches['normalized'][image].get(table,[])))
                if rows:
                    join_cases.append({'qid':q,'mode':'fused_candidate_pairs','image_id':image,'table_id':table,'rows':rows,
                        'class':'unique' if len(rows)==1 else 'multiple',
                        'pair_annotated_support':image in required and table in required,
                        'annotated_row_compatible':image in required and table in required and set(rows).issubset(source_rows)})
    summary={'n':200,'stages':{s:sum(r['stages'][s] for r in stages) for s in ['channel_union','fusion','reranked']},
        'retrieval_trace_selected_complete':sum(r['stages']['selected'] for r in stages),
        'matched_baseline_source_selected_complete':sum(r['baseline_selected_complete'] for r in stages),
        'matched_baseline_physical_complete':sum(feas[q]['baseline_complete'] for q in plan['qids']),
        'fusion_loss_questions':sum(r['fusion_lost'] for r in stages),'budgets':{},'join':{}}
    for k in ['5','8','10']:
        summary['budgets'][k]={key:sum(r['budgets'][k][key] for r in stages) for key in stages[0]['budgets'][k]}
    for mode in ['exact','normalized','fused_candidate_pairs']:
        data=[r for r in join_cases if r['mode']==mode]
        summary['join'][mode]={'pairs':len(data),'classes':dict(Counter(r['class'] for r in data)),
            'annotated_row_compatible':sum(r['annotated_row_compatible'] for r in data),
            'unique_rows_not_annotated':sum(r.get('unique_row_not_annotated',False) for r in data),
            'column_ambiguous':sum(len(r.get('columns',[]))>1 for r in data),
            'nonannotated_pairs':sum(not r.get('pair_annotated_support',True) for r in data)}
    # Direct-title answer exposure is audited after the inference payloads froze.
    exposures=[]
    for q in plan['qids']:
        required=feas[q]['required_ids'];answers=gold_answers(gold[q]);titles=[manifest[c]['source_name'] for c in required if c.startswith('image:')]
        direct=[t for t in titles if any((' '+normalize(a)+' ') in (' '+normalize(t)+' ') for a in answers if normalize(a))]
        exposures.append({'qid':q,'answer_bearing_image_titles_evaluator_only':direct,
            'literal_substring_flag':feas[q]['answer_string_in_image_title'],
            'token_bounded_title_flag':bool(direct),'any_image_title_in_prompt':feas[q]['title_in_gold_prompt']})
    summary['title_exposure']={'literal_substring_questions':sum(r['literal_substring_flag'] for r in exposures),
        'token_bounded_questions':sum(r['token_bounded_title_flag'] for r in exposures),
        'any_image_title_in_gold_prompt':sum(r['any_image_title_in_prompt'] for r in exposures),
        'interpretation':'Metadata/title co-occurrence is not evidence that evaluator answers were injected; no new title binding is enabled.'}
    write_json(BASE/'join_cases.json',join_cases);write_json(BASE/'retrieval_headroom_cases.json',stages)
    write_json(BASE/'title_exposure.json',exposures);write_json(BASE/'table_availability.json',indices['exact'][1])
    write_json(ARCHIVE/'offline_summary.json',summary);print(json.dumps(summary,indent=2))


def source_clusters(gold,qids):
    parent={q:q for q in qids}
    def find(q):
        while parent[q]!=q:q=parent[q]
        return q
    owner={}
    for q in qids:
        for cid in support_ids(gold[q]):
            if cid in owner:parent[find(q)]=find(owner[cid])
            else:owner[cid]=q
    groups=defaultdict(list)
    for q in qids:groups[find(q)].append(q)
    return list(groups.values())


def intervals(delta,gold,qids):
    def bootstrap(groups):
        rng=random.Random(20261115);values=[]
        for _ in range(5000):
            selected=[q for group in rng.choices(groups,k=len(groups)) for q in group]
            values.append(sum(delta[q] for q in selected)/len(selected))
        values.sort();return [values[124],values[4874]]
    clusters=source_clusters(gold,qids)
    return {'question_ci95':bootstrap([[q] for q in qids]),'source_cluster_ci95':bootstrap(clusters),
            'source_clusters':len(clusters),'largest_cluster':max(map(len,clusters))}


def analyze():
    req,gold,manifest=materials();plan=json.loads((BASE/'plan.json').read_text());feas=json.loads((BASE/'feasibility.json').read_text())
    qids=plan['qids'];base=cases(ROOT/'m16x/reader','current');bound=cases(ROOT/'m16x/reader','bound')
    verified_usable=audit_row_whitespace(feas,manifest)
    reps=[];data={}
    for rep in range(3):
        root=BASE/'cases'/str(rep)
        if not root.exists():continue
        a={
            arm:{p.stem:json.loads(p.read_text()) for p in (root/arm).glob('*.json')} for arm in ['gold_only','closed_book']}
        if any(len(a[arm])!=200 for arm in a):raise ValueError('repetition incomplete; never impute final metrics')
        reps.append(rep);data[rep]=a
    require_reps=bool(reps)
    if not require_reps:raise ValueError('no completed repetition')
    names=['baseline','binding_secondary','gold_only','closed_book'];allarms={}
    for name in names:
        records=[base] if name=='baseline' else [bound] if name=='binding_secondary' else [data[r][name] for r in reps]
        allarms[name]=records
    subsets={'all':qids,'previously_incomplete_159':[q for q in qids if not feas[q]['baseline_complete']],
             'previously_complete_41':[q for q in qids if feas[q]['baseline_complete']],
             'usable_gold':[q for q in qids if feas[q]['usable_complete_planned']]}
    subsets['verified_usable_gold']=[q for q in qids if verified_usable[q]]
    result={'repetitions':reps,'arms':{},'comparisons':{},'repetition_results':{},'question_results':{}}
    means={}
    for name,records in allarms.items():
        mean={q:sum(bool(r[q].get('official_em')) for r in records)/len(records) for q in qids};means[name]=mean
        result['arms'][name]={'repetitions':len(records),'subsets':{}}
        for label,qs in subsets.items():
            result['arms'][name]['subsets'][label]={'n_questions':len(qs),'n_observations':len(qs)*len(records),
                'correct_observations':sum(bool(r[q].get('official_em')) for q in qs for r in records),
                'em':sum(mean[q] for q in qs)/len(qs),
                'f1':sum(r[q].get('official_f1',0) for q in qs for r in records)/(len(qs)*len(records))}
        if name in ['gold_only','closed_book']:
            rows=[r[q] for r in records for q in qids];done=[r for r in rows if r['state']=='completed']
            def usage(row,key):
                if name=='closed_book':return (row.get('usage') or {}).get(key)
                dispatches=(row.get('reader_execution') or {}).get('dispatches',[])
                available=[r for r in dispatches if r.get('dispatch_started') and r.get('usage_available')]
                return sum(r.get(key) or 0 for r in available) if available else None
            result['arms'][name].update(calls=sum((r.get('dispatch_ledger') or {}).get('physical_dispatch_count',0) for r in rows),
                wire_calls=sum('wire' in r for r in rows),native_images=sum(len(r.get('wire',{}).get('images',[])) for r in rows),
                answered=sum(bool(r.get('public_answer')) for r in rows),abstained=sum(r.get('typed_contract',{}).get('status')=='insufficient_evidence' for r in rows),
                invalid=sum(r.get('typed_contract',{}).get('status')=='INVALID' or r.get('error_type')=='TypedContractError' for r in rows),
                unresolved=sum(r['state']!='completed' for r in rows),canonical_valid=sum(r.get('canonical_release_valid',False) for r in rows),
                correct_complete=sum(bool(r.get('official_em')) and bool(r.get('usable_complete')) for r in rows),
                wrong_complete=sum(r['state']=='completed' and not r.get('official_em') and bool(r.get('usable_complete')) for r in rows),
                unresolved_complete=sum(r['state']!='completed' and bool(r.get('usable_complete')) for r in rows),
                answer_unavailable=sum(bool(r.get('answer_unavailable')) for r in rows),
                physical_complete=sum(bool(r.get('physical_complete')) for r in rows),usable_complete=sum(bool(r.get('usable_complete')) for r in rows),
                verified_usable_complete=sum(name=='gold_only' and verified_usable[r['qid']] and 'wire' in r for r in rows),
                verified_correct_complete=sum(name=='gold_only' and verified_usable[r['qid']] and bool(r.get('official_em')) for r in rows),
                verified_wrong_complete=sum(name=='gold_only' and verified_usable[r['qid']] and r['state']=='completed' and not r.get('official_em') for r in rows),
                verified_unresolved_complete=sum(name=='gold_only' and verified_usable[r['qid']] and r['state']!='completed' for r in rows),
                latency_ms={k:percentile([r['elapsed_ms'] for r in rows if 'elapsed_ms' in r and not r.get('answer_unavailable')],p) for k,p in [('p50',.5),('p95',.95)]},
                wrapper_latency_observations=sum('elapsed_ms' in r and not r.get('answer_unavailable') for r in rows),
                provider_latency_ms={k:percentile([r['wire']['elapsed_ms'] for r in rows if 'wire' in r],p) for k,p in [('p50',.5),('p95',.95)]},
                usage={k:sum(usage(r,k) or 0 for r in rows) for k in ['input_tokens','output_tokens']},
                missing_usage=sum(usage(r,'input_tokens') is None for r in rows),
                variable_questions=sum(len({(r[q].get('public_answer'),r[q].get('official_em')) for r in records})>1 for q in qids) if len(records)>1 else None)
    for rep in reps:
        result['repetition_results'][str(rep)]={arm:{'em':sum(bool(r.get('official_em')) for r in data[rep][arm].values())/200,
            'f1':sum(r.get('official_f1',0) for r in data[rep][arm].values())/200} for arm in ['gold_only','closed_book']}
    for a,b in [('baseline','gold_only'),('closed_book','gold_only'),('binding_secondary','gold_only')]:
        comparison={}
        for label,qs in subsets.items():
            delta={q:means[b][q]-means[a][q] for q in qs}
            comparison[label]={'n':len(qs),'em_delta':sum(delta.values())/len(qs),'gains':sum(x>0 for x in delta.values()),
                'regressions':sum(x<0 for x in delta.values()),'ties':sum(x==0 for x in delta.values()),**intervals(delta,gold,qs)}
        result['comparisons'][a+'_to_'+b]=comparison
    for q in qids:
        result['question_results'][q]={'baseline_em':base[q].get('official_em'),
            'baseline_physical_complete':feas[q]['baseline_complete'],'gold_usable':feas[q]['usable_complete_planned'],
            'gold_em':[data[r]['gold_only'][q].get('official_em',False) for r in reps],
            'closed_em':[data[r]['closed_book'][q].get('official_em',False) for r in reps],
            'gold_answers':[data[r]['gold_only'][q].get('public_answer') for r in reps],
            'closed_answers':[data[r]['closed_book'][q].get('public_answer') for r in reps]}
    result['answered_partial_evidence_baseline']={
        'correct':sum(bool(base[q].get('official_em')) and not feas[q]['baseline_complete'] for q in qids),
        'total_incomplete':159,'definition':'Source-level supporting set incomplete, not a claim the answer has no support.'}
    stages={r['qid']:r for r in json.loads((BASE/'retrieval_headroom_cases.json').read_text())}
    recoveries=[q for q in qids if not base[q].get('official_em') and means['gold_only'][q]>.5]
    closed_wins=[q for q in qids if means['closed_book'][q]>.5 and means['gold_only'][q]<.5]
    result['recovered_wrong_answers']={'n':len(recoveries),
        'baseline_incomplete':sum(not feas[q]['baseline_complete'] for q in recoveries),
        'required_in_fused_pool':sum(stages[q]['stages']['fusion'] for q in recoveries),
        'required_missing_in_channel_union':sum(not stages[q]['stages']['channel_union'] for q in recoveries),
        'required_lost_at_fusion':sum(stages[q]['fusion_lost'] for q in recoveries),
        'selection_oracle_recoverable_k5':sum(stages[q]['budgets']['5']['recoverable_incomplete_selection'] for q in recoveries)}
    def details(q):
        return {'qid':q,'question':req[q]['question'],'gold_evaluator_only':gold_answers(gold[q]),
            'baseline_answer':base[q].get('public_answer'),'required_ids':support_ids(gold[q]),
            'baseline_selected_ids':base[q].get('selected_ids'),'gold_only_selected_ids':feas[q]['selected_ids'],
            'gold_verified_usable':verified_usable[q],'headroom':stages[q],**result['question_results'][q]}
    write_json(BASE/'case_comparisons.json',{'gold_success_pipeline_failure':[details(q) for q in recoveries],
        'closed_success_gold_failure':[details(q) for q in closed_wins],
        'frozen_clear_panel':[details(q) for q in plan['clear_error_audit_panel']]})
    repeat_reasons=[]
    if reps==[0]:
        for comparison_key in ['baseline_to_gold_only','closed_book_to_gold_only']:
            comparison=result['comparisons'][comparison_key]
            for label in ['all','previously_incomplete_159']:
                for key in ['question_ci95','source_cluster_ci95']:
                    lo,hi=comparison[label][key]
                    if lo<=0<=hi or lo<=.10<=hi:repeat_reasons.append(f'{label}:{key} overlaps 0 or .10')
        if .35<=result['arms']['gold_only']['subsets']['all']['em']<=.50:repeat_reasons.append('gold EM within frozen .35-.50 band')
        if any((result['arms'][a]['invalid']+result['arms'][a]['unresolved'])/200>.05 for a in ['gold_only','closed_book']):repeat_reasons.append('invalid/unresolved >5%')
        write_json(BASE/'repetition_decision.json',{'repeat_required':bool(repeat_reasons),'repetitions_authorized':[1,2] if repeat_reasons else [],'reasons':sorted(set(repeat_reasons)),'frozen_rule':plan['repetition_rule']})
        write_json(ARCHIVE/'repetition_decision.json',json.loads((BASE/'repetition_decision.json').read_text()))
    write_json(BASE/'summary.json',result);write_json(ARCHIVE/'reader_summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='question_results'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['offline','analyze']);args=p.parse_args()
    offline() if args.phase=='offline' else analyze()
