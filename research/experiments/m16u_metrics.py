"""Evaluator-only attribution for the fixed upstream development comparison."""
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.experiments.m16u_acceptance import ROOT
from research.experiments.m16t_cross_source_selection import read_jsonl, write_json, support_ids, percentile

def main():
    root=ROOT/'m16u/matched_v1'
    gold={r['qid']:r for r in read_jsonl(ROOT/'m16t/frozen_v1/frozen_evaluator.jsonl')}
    plans=json.loads((root/'preflight.json').read_text())['plans']
    result={}
    for arm in ['vanilla','cross']:
        rows=[json.loads(p.read_text()) for p in (root/'cases'/arm).glob('*.json')]
        done=[r for r in rows if r['state']=='completed']
        result[arm]={
            'records':len(rows),'completed':len(done),'unresolved':len(rows)-len(done),
            'official_em_over_intended':sum(bool(r.get('official_em')) for r in rows)/100,
            'official_f1_over_intended':sum(float(r.get('official_f1',0)) for r in rows)/100,
            'correct_complete':sum(bool(r['official_em']) and r['physical_support_complete'] for r in done),
            'wrong_complete':sum(not r['official_em'] and r['physical_support_complete'] for r in done),
            'correct_incomplete':sum(bool(r['official_em']) and not r['physical_support_complete'] for r in done),
            'typed_status':dict(Counter((r.get('typed_contract') or {}).get('status','unresolved') for r in rows)),
            'strict_canonical_valid':sum((r.get('typed_contract') or {}).get('status') in ['answered','insufficient_evidence'] and bool(r['public_answer'])==((r.get('typed_contract') or {}).get('status')=='answered') for r in done),
            'payload_bytes':sum(v['byte_length'] for r in done for v in r['native_payload_agreement']['checked']),
            'all_completed_payload_identity_match':all(r['native_payload_agreement']['all_hashes_match'] for r in done),
            'reader_latency_ms':{p:percentile([r['reader_metadata']['generation_latency_ms'] for r in done],v) for p,v in [('p50',.5),('p95',.95)]},
            'required_image_complete':sum(all(x in r['native_image_ids'] for x in support_ids(gold[r['qid']]) if x.startswith('image:')) for r in done),
            'text_table_presence':dict(Counter(x.split(':')[0] for r in done for x in r['packaged_ids'])),
            'truncated_blocks':sum(bool(b.get('truncated')) for r in done for b in r['reader_metadata']['evidence_pack_observation'].get('blocks',[])),
            'factual_correct_abstentions':'not adjudicated: benchmark questions answerable; insufficient evidence is a reader status',
        }
    fused=reranked=0
    for p in (ROOT/'m16t/live_full_v1_cross/cases').glob('*.json'):
        r=json.loads(p.read_text()); q=r['qid']; t=r['response']['telemetry']; required=set(support_ids(gold[q]))
        fused+=required.issubset(set(t['multimodal_channel_stats']['_fusion']['candidate_ids']))
        reranked+=required.issubset(set(t['retrieval_trace']['reranker']['output_candidate_ids']))
    result['upstream']={'fusion_complete':fused,'reranked_complete':reranked,'same_snapshot_per_pair':True}
    write_json(root/'attribution.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
