"""Offline saved-result reconciliation; no provider calls or query replays."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.post_m16_corpus_transport import OUT,DATA,CAPS,sha,write
from bench.dev_bench import scored_identity,retrieval_metrics


def load(path):return json.loads(path.read_text())


def analyze():
    rows=load(OUT/'live_results.json');plan=load(OUT/'plan.json')
    assert len(rows)==len(plan['requests'])==8
    assert load(OUT/'gateway_accounting.json')['posts']==8
    gold=load(DATA.parent/'post_m16_final_acceptance/gold_evaluator_only.json')
    report=[];physical={n:0 for n in CAPS};native_matches=[]
    for row in rows:
        name=row['id'];t=row.get('telemetry') or {};calls=row['provider_calls']
        forwarded={n:[x for x in cs if x['method']=='POST' and x.get('forward_started')] for n,cs in calls.items()}
        for n,cs in forwarded.items():physical[n]+=len(cs)
        q=forwarded['qdrant']
        assert all(c['upstream_http']==c['returned_http']==200 and c['response_observation_status']=='RECORDED' for c in q)
        ranked=[r['candidate_id'] for r in t.get('stage_ledger') or []]
        diagnostic=None
        if name in gold and ranked:
            g=gold[name]
            if name=='audio_retrieval_0':
                rank=next((i+1 for i,cid in enumerate(ranked) if cid==g['gold_candidate_id']),None)
                diagnostic={'target_rank':rank,'hit_at_1':int(rank==1),'hit_at_20':int(rank is not None)}
            elif g.get('ground_truth_type')=='relevant_corpus_scores':
                metrics=retrieval_metrics(g,[scored_identity(cid,g['dataset_name']) for cid in ranked])
                diagnostic={k:v for k,v in metrics.items() if k.startswith('hit@') and int(k.split('@')[1])<=len(ranked)}
                diagnostic['observed_candidate_count']=len(ranked)
        reader=t.get('reader_execution') or {}
        dispatches=reader.get('dispatches') or []
        delivered=[d.get('evidence_contract',{}).get('delivered_canonical_evidence_ids',[]) for d in dispatches if d.get('dispatch_started')]
        for c in row.get('citations') or []:
            assert c['candidate_id'] in row['evidence_ids']
        if name=='native_image_rerank':
            rr=forwarded['reranker'];assert len(rr)==1 and rr[0]['upstream_http']==200
            images=rr[0]['native_images'];assert len(images)==5
            for image in images:
                assert sha(Path(image['source_file']).read_bytes())==image['sha256']
                assert any(m.get('sha256')==image['sha256'] for c in q for p in c['points'] for m in p['media'])
                native_matches.append({'sha256':image['sha256'],'source_file':image['source_file']})
        report.append(dict(id=name,request_id=row['request_id'],http=row['http'],status=row['application_status'],
            error_code=row['error_code'],outcome=row['outcome'],scope=t.get('corpus_scope'),collection=t.get('corpus_collection'),
            route=t.get('route_selected'),rerank_status=t.get('rerank_status'),ranked=ranked,
            retrieval_diagnostic=diagnostic,selected=row['evidence_ids'],reader_delivered=delivered,
            public_citations=row['citations'],physical_posts={n:len(cs) for n,cs in forwarded.items()},
            provider_elapsed_ms={n:round(sum(c['elapsed_ms'] for c in cs),3) for n,cs in forwarded.items()},
            elapsed_ms=round(row['elapsed_ms'],3),qdrant_query_statuses=[{'upstream':c['upstream_http'],'forwarded':c['returned_http'],'encoding':c['content_encoding'],'body_sha256':c['response_sha256']} for c in q],
            primary_failure_reason=t.get('primary_failure_reason'),fallbacks=t.get('fallbacks'),
            completion_length_exhausted=reader.get('completion_length_exhausted'),repair_denied=reader.get('repair_denied')))
    assert physical==dict(embedding=4,reranker=4,reasoner=1,minicpmo=0,qdrant=10)
    proxies={n:load(OUT/'proxies'/f'{n}.json') for n in CAPS}
    assert all(proxies[n]['attempts'].get('POST',0)<=CAPS[n] for n in CAPS)
    rejected=[r for r in proxies['reranker']['log'] if r.get('note')]
    assert len(rejected)==2 and all('Image outside frozen' in r['note'] for r in rejected)
    qdrant=proxies['qdrant']['log']
    assert len([r for r in qdrant if r['method']=='POST' and r['status']==200])==10
    assert proxies['qdrant']['injected_faults']==1
    assert not any('p28f_audio' in r['path'] for r in qdrant)
    assert not any(r['method'] not in {'GET','POST'} for r in qdrant)
    raw_failure=load(DATA/'responses/audio_scope_failure_control.json')
    assert raw_failure['details']['retrieval_status']=='FAILED'
    raw_empty=load(DATA/'responses/empty_evidence_control.json')
    assert raw_empty['outcome']=='ABSTAINED_NO_EVIDENCE' and raw_empty['telemetry']['primary_failure_reason']=='RETRIEVAL_EMPTY'
    cpu=ET.parse(DATA/'cpu.xml').getroot()
    totals={k:sum(int(s.get(k,0)) for s in cpu.iter('testsuite')) for k in ['tests','failures','errors','skipped']}
    assert totals['failures']==totals['errors']==totals['skipped']==0
    write(OUT/'reconciled.json',dict(decision='PARTIAL',transport='VALIDATED',physical_posts=physical,
        gateway_posts=8,reranker_proxy_attempts=6,reranker_pre_upstream_blocks=2,qdrant_proxy_query_attempts=11,qdrant_injected_failures=1,
        native_rerank_pixel_matches=native_matches,rows=report,cpu=totals,
        limitation='Corpus QA repair fenced after one length-exhausted generation; video reranker images absent from frozen allowlist, no service dispatch. No reruns.'))
    # Reproduce histogram defect without any gateway or provider request.
    from api.observability import MetricsRegistry
    metrics=MetricsRegistry();hist=metrics.request_latency_histogram;hist.observe(.02);hist.observe(.2)
    emitted=[l for l in metrics.to_prometheus_text().splitlines() if l.startswith(hist.name+'_bucket') or l.startswith(hist.name+'_count')]
    proof={'cause':'Histogram.observe already increments cumulative <= buckets; exporter adds cumulative counts a second time.',
           'source':'api/observability.py:Histogram.observe and MetricsRegistry.to_prometheus_text',
           'samples_seconds':[.02,.2],'stored_cumulative_buckets':hist.bucket_counts,'exported_lines':emitted,
           'production_code_changed':False,'historical_percentiles_reconstructed':False}
    assert max(hist.bucket_counts.values())==hist.count==2
    write(OUT/'histogram_offline_review.json',proof)
    # Verify committed historical files and prior external inventories.
    import subprocess
    preserved=[]
    historical=REPO/'docs/sdd/omni/post_m16_final_acceptance'
    paths=subprocess.check_output(['git','ls-tree','-r','--name-only',plan['base_head'],str(historical.relative_to(REPO))],cwd=REPO,text=True).splitlines()
    for p in paths:
        original=subprocess.check_output(['git','show',plan['base_head']+':'+p],cwd=REPO)
        assert sha((REPO/p).read_bytes())==sha(original),p
    previous_external=load(historical/'external_evidence_inventory.json')
    for r in previous_external['files']:
        assert sha((Path(previous_external['external_root'])/r['path']).read_bytes())==r['sha256'],r['path']
    for dirname in ['post_m16_request_budget','post_m16_recovery']:
        inventory=load(REPO/'docs/sdd/omni'/dirname/'artifact_inventory.json')
        assert all(sha(Path(r['path']).read_bytes())==r['sha256'] for r in inventory)
        preserved.append({'inventory':dirname,'files':len(inventory),'mismatches':0})
    write(OUT/'preservation.json',{'prior_acceptance_committed_files':len(paths),'prior_acceptance_external_files':len(previous_external['files']),
                                  'mismatches':0,'prior_external_inventories':preserved})
    write(OUT/'external_inventory.json',{'root':str(DATA),'files':[{'path':str(p.relative_to(DATA)),'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())} for p in sorted(DATA.rglob('*')) if p.is_file()],
        'post_run_tool_sha256':sha((REPO/'research/experiments/post_m16_corpus_transport.py').read_bytes()),
        'post_run_change':'Privacy-only score projection drops vLLM echoed document/media bodies, preserving response SHA/length, indices and scores; no live rerun.'})
    print(json.dumps({'physical_posts':physical,'cpu':totals,'rows':len(report),'decision':'PARTIAL'}))


if __name__=='__main__':analyze()
