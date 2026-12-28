"""Offline reconciliation of the bounded operational run; no inference."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.post_m16_operational_acceptance import DATA,OUT,write,sha
from bench import omni_smoke as sm, dev_bench as db
from research.experiments.m16g_score_videoqa import _answer_grade
from bench.omni_pilot import QDRANT_READ_SUFFIXES


def main():
    plan=json.loads((DATA/'plan.json').read_text());labels=json.loads((DATA/'labels_evaluator_only.json').read_text())
    rows=[]
    evaluator=json.loads((eval_data_root(REPO)/'m16g/evaluator_manifest_available.json').read_text())
    for item in plan['requests']:
        row=json.loads((OUT/'cases'/f"{item['id']}.json").read_text())
        raw=json.loads((DATA/'responses'/f"{item['id']}.json").read_text())
        envelope=raw.get('details') if row.get('http')==502 else raw
        envelope=envelope if isinstance(envelope,dict) else raw
        native=envelope.get('native') or envelope
        metrics=native.get('telemetry') or native.get('metrics') or {}
        signals=native.get('signals') or metrics
        evidence=native.get('evidence') or []
        citations=native.get('citations') or []
        answer=raw.get('answer') or ''
        out={'id':item['id'],'http':row.get('http'),'status':raw.get('status'),
             'error_code':raw.get('error_code'),'elapsed_ms':row.get('elapsed_ms'),
             'route':metrics.get('route_selected') or raw.get('route'),'answer':answer,
             'abstained':raw.get('abstained'),'outcome':raw.get('outcome'),
             'evidence':[{'id':e.get('candidate_id') or e.get('evidence_id'),'source_id':e.get('source_id'),'modality':e.get('modality'),'start':e.get('start_timestamp'),'end':e.get('end_timestamp'),'frame_reference_count':len(e.get('frame_references') or [])} for e in evidence],
             'citations':citations,'citation_verifier':metrics.get('citation_verifier_status'),
             'typed_contract':metrics.get('typed_contract') or signals.get('typed_contract'),
             'canonical_release':metrics.get('answer_release') or signals.get('answer_release'),
             'rerank_status':metrics.get('rerank_status'),'fallbacks':metrics.get('fallbacks'),
             'reported_reader_calls':(native.get('usage') or {}).get('model_calls'),
             'reader_dispatches':signals.get('reader_dispatches'),
             'actual_provider_posts':{n:len(v) for n,v in row['provider_calls'].items()},
             'native_media':[m for n in ['reasoner','minicpmo'] for call in row['provider_calls'][n] for m in call.get('media',[])],
             'public_model_calls':raw.get('model_calls'),
             'score':None}
        if metrics.get('inference_dispatches'):
            out['dispatch_ledger']=metrics['inference_dispatches']
        case=labels.get(item['id'])
        if case and case.get('dataset_name') in ['FinQA','DocVQA','Clotho']:
            out['score']=sm.score_answer(case,answer)
            out['score_convention']='Existing dataset-specific benchmark scorer; citation tags stripped, no answer extraction or semantic regrading'
            out['gold']=case['ground_truth']
        elif case and case.get('dataset_name')=='NExT-GQA':
            ref=next(r for r in evaluator['sources'] if r['video_id']==case['video_id'] and r['qid']==case['qid'])
            out['score']=_answer_grade(answer,ref['options'],int(ref['gold_answer_index'])) if row.get('http')==200 else {'grade':'unresolved'}
            out['gold']=ref['gold_answer'];out['score_convention']='Historical M16-G strict option/letter mapping; missing semantic paraphrase labels remain unresolved'
        elif case and case.get('dataset_name'):
            ids=[str(e.get('candidate_id') or e.get('evidence_id')) for e in evidence]
            out['score']=db.retrieval_metrics(case,ids)
            out['score_convention']='Delivered evidence prefix only; five items do not establish full top-10/20 metrics'
        elif case and item['id'].startswith('audio_retrieval'):
            ledger=metrics.get('stage_ledger') or []
            gold=case['gold_candidate_id']
            ranks=[int(e['first_stage_rank']) for e in ledger if e.get('candidate_id')==gold and e.get('first_stage_rank') is not None]
            out['score']={'gold_first_stage_rank':min(ranks) if ranks else None,'ledger_items':len(ledger),'delivered_gold':gold in [e.get('candidate_id') for e in evidence]}
            out['gold']=gold;out['score_convention']='Identity Hit@K from first-stage ledger; caption query never includes gold clip ID'
        rows.append(out)
    counts={};wire_latency={}
    for name in ['embedding','reranker','reasoner','minicpmo','qdrant']:
        p=json.loads((OUT/'proxies'/f'{name}.json').read_text())
        counts[name]={'forwarded_posts':sum(r['method']=='POST' and r['outcome']=='forwarded' for r in p['log']),
                      'forwarded_gets':sum(r['method']=='GET' and r['outcome']=='forwarded' for r in p['log']),
                      'refused':p['refused_over_cap'],'write_attempts_forwarded':sum(r['method'] in ['PUT','PATCH','DELETE'] and r['outcome']=='forwarded' for r in p['log'])}
        if name=='qdrant':
            assert all(r['path'].endswith(QDRANT_READ_SUFFIXES) for r in p['log'] if r['method']=='POST' and r['outcome']=='forwarded')
        times=sorted(r['ms'] for r in p['log'] if r['method']=='POST' and r['outcome']=='forwarded')
        if times:
            import math,statistics
            wire_latency[name]={'n':len(times),'p50_ms':statistics.median(times),'p95_nearest_rank_ms':times[math.ceil(.95*len(times))-1],'interpretation':'Small operational sample; different tasks and ASR stages are not a throughput/QA latency benchmark'}
    assert len(rows)==len({r['id'] for r in rows})==16 and counts['minicpmo']['forwarded_posts']==8
    for service,limit in plan['model_post_ceilings'].items():
        assert counts[service]['forwarded_posts']<=limit
    assert all(not c['write_attempts_forwarded'] for c in counts.values())
    regression={}
    for name in ['regression','safety_regression']:
        suites=ET.parse(DATA/f'{name}.xml').getroot().findall('testsuite')
        regression[name]={k:sum(int(s.get(k,0)) for s in suites) for k in ['tests','errors','failures','skipped']}
    write(OUT/'reconciled_matrix.json',rows)
    write(OUT/'acceptance_summary.json',{'gateway_requests':len(rows),'http_counts':{str(s):sum(r['http']==s for r in rows) for s in sorted({r['http'] for r in rows})},'provider_accounting':counts,'provider_wire_latency':wire_latency,'regression':regression,'service_recovery':'PASS bounded native audio/video; original CUDA origin unestablished','overall':'PARTIAL','next_priority':'Request-wide pre-dispatch budgeting/accounting for ASR and native reader stages, including the Omni envelope; preserve provider caps and unsupported-joint refusal'})
    inventory=[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for root in [OUT,DATA] for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifact_inventory.json']
    write(OUT/'artifact_inventory.json',inventory)
    print(json.dumps({'provider_accounting':counts,'regression':regression},indent=2))


if __name__=='__main__':main()
