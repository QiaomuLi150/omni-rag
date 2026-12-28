"""Evaluator-only paired analysis and preserved M16-U qualification audit."""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.experiments.m16v_acceptance import ROOT,BASE,materials
from research.experiments.m16t_cross_source_selection import write_json,read_jsonl,support_ids,percentile

def cases(root,arm):return {p.stem:json.loads(p.read_text()) for p in (root/'cases'/arm).glob('*.json')}
def flags(a,b):
    displaced=sorted(set(a.get('selected_ids',[]))-set(b.get('selected_ids',[])))
    added=sorted(set(b.get('selected_ids',[]))-set(a.get('selected_ids',[])))
    return {'displaced':displaced,'added':added,'classification':('output_contract_failure' if b.get('state')!='completed' or (b.get('typed_contract') or {}).get('status')=='INVALID' else ('selection_changed_reader_outcome' if displaced else 'reader_variability_identical_selection')),'semantic_reasoning_cause':'unobserved; no raw chain of thought or model verifier'}

def qualification():
    root=ROOT/'m16u/matched_v1';a=cases(root,'vanilla');b=cases(root,'cross');joint=[q for q in a if a[q]['state']==b[q]['state']=='completed']
    emloss=[q for q in a if a[q].get('official_em') and not b[q].get('official_em')]
    evloss=[q for q in a if a[q].get('physical_support_complete') and not b[q].get('physical_support_complete')]
    rows={q:{'em_regression':q in emloss,'evidence_regression':q in evloss,'baseline':a[q],'candidate':b[q],**flags(a[q],b[q])} for q in sorted(set(emloss+evloss))}
    missing={q:r for q,r in a.items() if r['state']!='completed'};invalid={q:r for q,r in b.items() if r.get('typed_contract',{}).get('status')=='INVALID'}
    result={'joint_n':len(joint),'joint_em':[sum(bool(x[q].get('official_em')) for q in joint) for x in [a,b]],'missing':missing,'invalid':invalid,'regressions':rows,'primary_raw_output_persisted':False,'one_dispatch_both_arms':all((r.get('reader_metadata',{}).get('dispatch_ledger') or r.get('dispatch_ledger') or {}).get('total_budget')==1 for x in [a,b] for r in x.values())}
    write_json(BASE/'m16u_qualification.json',result);return result

def paired(a,b,qids):
    delta=[int(bool(b[q].get('official_em')))-int(bool(a[q].get('official_em'))) for q in qids]
    rng=random.Random(16);boot=sorted(sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(5000));gain=delta.count(1);loss=delta.count(-1);n=gain+loss
    return {'n':len(qids),'em':[sum(bool(x[q].get('official_em')) for q in qids) for x in [a,b]],'f1':[sum(r[q].get('official_f1',0) for q in qids)/len(qids) for r in [a,b]],'gains':gain,'losses':loss,'ties':delta.count(0),'delta_ci95':[boot[125],boot[4874]],'exact_mcnemar_p':min(1,2*sum(math.comb(n,i) for i in range(min(gain,loss)+1))/2**n) if n else 1}

def main():
    qualification();req,gold,manifest=materials();a=cases(BASE/'reader','vanilla');b=cases(BASE/'reader','cross')
    if set(a)!=set(req) or set(b)!=set(req):print('qualification saved; reader comparison not complete');return
    plan=json.loads((BASE/'plans.json').read_text());result={'intent':paired(a,b,sorted(req))};joint=[q for q in req if a[q]['state']==b[q]['state']=='completed'];result['joint']=paired(a,b,joint)
    old_corpus=set()
    for path in ROOT.glob('m16*/**/corpus_manifest.jsonl'):
        if 'm16v' not in path.parts:
            old_corpus.update(r.get('item_id','') for r in read_jsonl(path))
    clean=[q for q in req if not set(support_ids(gold[q])) & old_corpus]
    excluded=[q for q in req if q not in clean]
    result['strict_independent']={'intent':paired(a,b,clean),'joint':paired(a,b,[q for q in clean if q in joint]),'qids':sorted(clean),'excluded_prior_corpus_qids':sorted(excluded),'evidence':{name:sum(bool(records[q].get('physical_support_complete')) for q in clean) for name,records in [('vanilla',a),('cross',b)]}}
    result['arms']={}
    for name,records in [('vanilla',a),('cross',b)]:
        done=[r for r in records.values() if r['state']=='completed']
        result['arms'][name]={'completed':len(done),'missing':len(req)-len(done),'typed_status':dict(Counter(r.get('typed_contract',{}).get('status','unresolved') for r in records.values())),'physical_complete':sum(r.get('physical_support_complete',False) for r in done),'selected_complete_all_attempts':sum(set(support_ids(gold[q])).issubset(set(r.get('selected_ids',[]))) for q,r in records.items()),'correct_complete':sum(bool(r['official_em']) and r['physical_support_complete'] for r in done),'wrong_complete':sum(not r['official_em'] and r['physical_support_complete'] for r in done),'correct_incomplete':sum(bool(r['official_em']) and not r['physical_support_complete'] for r in done),'structural_citations':sum(bool(r['structural_citation_valid']) for r in done),'canonical_valid':sum(bool(r['canonical_release_valid']) for r in done),'native_hashes_all_match':all(r['native_payload_agreement']['all_hashes_match'] for r in done),'image_payload_count':sum(r['payload_count'] for r in done),'image_bytes':sum(v['byte_length'] for r in done for v in r['native_payload_agreement']['checked']),'primary_dispatches':sum(r.get('reader_call_count',0) for r in records.values()),'provider_calls':sum(r.get('provider_call_count',0) for r in records.values()),'latency_ms':{k:percentile([r['reader_latency_ms'] for r in done],v) for k,v in [('p50',.5),('p95',.95)]},'reader_ms':{k:percentile([r['reader_metadata']['generation_latency_ms'] for r in done],v) for k,v in [('p50',.5),('p95',.95)]},'tokens':{k:sum(int(r['reader_metadata'].get(k) or 0) for r in done) for k in ['input_tokens','output_tokens']},'modality_support_recall':{kind:sum(len(set(x for x in support_ids(gold[q]) if x.startswith(kind+':')) & set(r.get('physically_delivered_support_ids',[]))) for q,r in records.items())/max(1,sum(sum(x.startswith(kind+':') for x in support_ids(gold[q])) for q in req)) for kind in ['image','table','text']}}
    for name,records in [('vanilla',a),('cross',b)]:
        done=[r for r in records.values() if r['state']=='completed']
        result['arms'][name]['citation_reasons']=dict(Counter(r['citation_verifier_reason'] for r in done))
        result['arms'][name]['complete_without_support_text_truncation']=sum(r.get('physical_support_complete',False) and not any(block.get('truncated') and block['candidate_id'] in support_ids(gold[r['qid']]) for block in r['reader_metadata']['evidence_pack_observation'].get('blocks',[])) for r in done)
        result['arms'][name]['truncated_blocks']=sum(bool(block.get('truncated')) for r in done for block in r['reader_metadata']['evidence_pack_observation'].get('blocks',[]))
        result['arms'][name]['errors']={q:{'type':r.get('error_type'),'message':r.get('error')} for q,r in records.items() if r['state']!='completed'}
    result['selection_exclusion_reasons']=dict(Counter(r['reason'] for q in plan for r in plan[q]['diagnostics']['excluded']))
    result['stages']={k:sum(set(support_ids(gold[q])).issubset(set(plan[q]['stages'][k])) for q in req) for k in ['channel_union','fusion','reranked']}
    result['evidence_pairs']={'gains':sum(not a[q].get('physical_support_complete') and bool(b[q].get('physical_support_complete')) for q in req),'losses':sum(bool(a[q].get('physical_support_complete')) and not b[q].get('physical_support_complete') for q in req)}
    traces=[json.loads(p.read_text()) for p in (BASE/'retrieval/cases').glob('*.json')]
    result['timings']={stage:{k:percentile([t['response']['telemetry']['timings'].get(stage,0) for t in traces],v) for k,v in [('p50',.5),('p95',.95)]} for stage in ['retrieval_total_ms','reranking_ms','evidence_assembly_ms']}
    result['selector_ms']={k:percentile([plan[q]['selector_ms'] for q in req],v) for k,v in [('p50',.5),('p95',.95)]}
    rows=[]
    for q in sorted(req):
        if a[q].get('official_em') and not b[q].get('official_em') or a[q].get('physical_support_complete') and not b[q].get('physical_support_complete'):
            rows.append({'qid':q,'em_loss':bool(a[q].get('official_em')) and not b[q].get('official_em'),'physical_loss':bool(a[q].get('physical_support_complete')) and not b[q].get('physical_support_complete'),**flags(a[q],b[q]),'baseline':a[q],'candidate':b[q],'selection_reasons':plan[q]['diagnostics']})
    write_json(BASE/'regressions.json',rows)
    wrong=[q for q in sorted(req) if b[q].get('physical_support_complete') and not b[q].get('official_em')][:8]
    recovered=[q for q in sorted(req) if not a[q].get('physical_support_complete') and b[q].get('physical_support_complete') and a[q].get('public_answer')!=b[q].get('public_answer')][:8]
    write_json(BASE/'bounded_error_sample.json',{k:[{'qid':q,'question':req[q]['question'],'gold':gold[q]['answers'],'baseline':a[q],'candidate':b[q]} for q in qs] for k,qs in [('wrong_complete',wrong),('recovered_answer_changed',recovered)]})
    aa=[r for arm in ['aa1','aa2'] for r in cases(BASE/'reader',arm).values()];result['aa']={'dispatches':sum(r.get('reader_call_count',0) for r in aa),'records':len(aa)}
    aa1=cases(BASE/'reader','aa1');aa2=cases(BASE/'reader','aa2')
    result['aa']['same_selected']=sum(aa1[q].get('selected_ids')==aa2[q].get('selected_ids') for q in aa1)
    result['aa']['same_answer']=sum(aa1[q].get('public_answer')==aa2[q].get('public_answer') for q in aa1)
    parent={q:q for q in req}
    def find(q):
        while parent[q]!=q:q=parent[q]
        return q
    sources={}
    for q in req:
        for source in support_ids(gold[q]):
            if source in sources:parent[find(q)]=find(sources[source])
            else:sources[source]=q
    groups={}
    for q in req:groups.setdefault(find(q),[]).append(q)
    rng=random.Random(17);clusters=list(groups.values());boot=[]
    for _ in range(5000):
        draw=[q for cluster in rng.choices(clusters,k=len(clusters)) for q in cluster]
        boot.append(sum(int(bool(b[q].get('official_em')))-int(bool(a[q].get('official_em'))) for q in draw)/len(draw))
    boot.sort();result['source_cluster_uncertainty']={'clusters':len(clusters),'largest_cluster':max(map(len,clusters)),'delta_ci95':[boot[125],boot[4874]]}
    strict_clusters=[[q for q in group if q in clean] for group in clusters]
    strict_clusters=[group for group in strict_clusters if group]
    boot=[]
    for _ in range(5000):
        draw=[q for group in rng.choices(strict_clusters,k=len(strict_clusters)) for q in group]
        boot.append(sum(int(bool(b[q].get('official_em')))-int(bool(a[q].get('official_em'))) for q in draw)/len(draw))
    boot.sort();result['strict_independent']['cluster_ci95']=[boot[125],boot[4874]]
    result['strict_independent']['stages']={k:sum(set(support_ids(gold[q])).issubset(set(plan[q]['stages'][k])) for q in clean) for k in ['channel_union','fusion','reranked']}
    result['regression_classes']=dict(Counter(r['classification'] for r in rows))
    write_json(BASE/'summary.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
