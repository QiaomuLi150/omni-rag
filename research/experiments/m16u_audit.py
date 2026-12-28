"""Offline audit of preserved M16-T responses; never cleans predictions using gold."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.experiments.m16k_forensics import official_list_em, official_list_f1
from research.experiments.m16t_cross_source_selection import read_jsonl, write_json, write_jsonl, support_ids

ROOT = eval_data_root(repo_root(__file__))


def answers(gold):
    values = []
    for item in gold['answers']:
        value = item.get('answer') if isinstance(item, dict) else item
        values.extend(value if isinstance(value, list) else [str(value)])
    return values


def score(value, gold):
    return {'em': official_list_em(value, answers(gold)), 'f1': official_list_f1(value, answers(gold))}


def main():
    out = ROOT / 'm16u/offline_v1'
    gold = {r['qid']: r for r in read_jsonl(ROOT/'m16t/frozen_v1/frozen_evaluator.jsonl')}
    queries = {r['qid']: r for r in read_jsonl(ROOT/'m16t/frozen_v1/frozen_requests.jsonl')}
    rows = []
    for arm, pattern in [('unified', 'live_full_v1/cases/*production_registryfix.json'), ('cross', 'live_full_v1_cross/cases/*cross_source.json')]:
        for path in sorted((ROOT/'m16t').glob(pattern)):
            r = json.loads(path.read_text()); p = r['response']; t = p['telemetry']; q = r['qid']
            value = p.get('answer', ''); selected = t.get('evidence_candidate_ids', [])
            native = t.get('context_image_candidate_ids', [])
            required = support_ids(gold[q]); ledger = t.get('inference_dispatches') or {}
            physical = all(cid in (native if cid.startswith('image:') else selected) for cid in required)
            typed = t.get('typed_contract') or {}
            flags = {
                'empty_or_pre_reader': not value or not ledger.get('physical_dispatch_count'),
                'post_dispatch_abstention': bool(p.get('abstained') and ledger.get('physical_dispatch_count')),
                'invalid_typed': typed.get('enabled') is True and typed.get('status') not in ['answered', 'insufficient_evidence'],
                'citation_contamination': bool(re.search(r'\[[^\]]+\]', value)),
                'gold_contained_noncanonical': any(str(a).lower() in value.lower() for a in answers(gold[q])) and not score(value, gold[q])['em'],
                'missing_annotated_physical_support': not physical,
                'wrong_despite_complete_support': physical and not score(value, gold[q])['em'],
            }
            rows.append(dict(qid=q, arm=arm, query=queries[q]['question'], question_type=gold[q].get('question_type'), route=p.get('route'), selected_ids=selected, native_image_ids=native, text_table_ids=[x for x in selected if not x.startswith('image:')], dispatch=ledger, reader_output=value, raw_reader_output_availability='unavailable: persisted public value only', typed=typed, canonical_release=t.get('answer_release'), public_answer=value, exact_scorer_input=value, gold=answers(gold[q]), citation_status=t.get('citation_verifier_status'), official=score(value,gold[q]), flags=flags, physical_complete=physical))
    historical = []
    sg = {r['qid']: r for r in read_jsonl(ROOT/'m16s/frozen_v1/frozen_evaluator.jsonl')}
    for path in sorted((ROOT/'m16s/live_acceptance_v1/reader/cases').glob('*/*.json')):
        r=json.loads(path.read_text())
        if r.get('state')!='completed': continue
        value=r.get('public_answer', '')
        s=score(value,sg[r['qid']])
        historical.append(dict(arm=path.parent.name,qid=r['qid'],saved_em=r.get('official_em'),saved_f1=r.get('official_f1'),rescored=s,legacy_singleton_em=any(official_list_em(value,[a]) for a in answers(sg[r['qid']]))))
    summary={'arms': {}, 'historical': {}}
    for arm in ['unified','cross']:
        subset=[r for r in rows if r['arm']==arm]
        summary['arms'][arm]=dict(n=len(subset),em=sum(r['official']['em'] for r in subset),f1=sum(r['official']['f1'] for r in subset)/len(subset),typed_enabled=sum(r['typed'].get('enabled') is True for r in subset),flags=dict(Counter(k for r in subset for k,v in r['flags'].items() if v)))
    for arm in sorted({r['arm'] for r in historical}):
        subset=[r for r in historical if r['arm']==arm]
        summary['historical'][arm]=dict(n=len(subset),saved_em=sum(bool(r['saved_em']) for r in subset),legacy_singleton_em=sum(r['legacy_singleton_em'] for r in subset),rescored_em=sum(r['rescored']['em'] for r in subset),f1_divergences=sum(abs(float(r['saved_f1'] or 0)-r['rescored']['f1'])>.0001 for r in subset))
    write_jsonl(out/'cases.jsonl',rows); write_jsonl(out/'historical.jsonl',historical); write_json(out/'summary.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
