"""Offline final closeout reconciliation; never dispatch inference."""
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.post_m16_operational_closeout import OUT,DATA,CAPS,sha,write
from research.experiments.omni_m15_i_a import hotpot_grade
from bench.omni_smoke import strip_citation_tags


def read(path):return json.loads(path.read_text())


def analyze():
    plan=read(OUT/'plan.json');rows=read(OUT/'results.json');gold=read(DATA/'gold_evaluator_only.json')
    assert len(rows)==2 and read(OUT/'gateway_accounting.json')['posts']==2
    assert sha((DATA/'frame_inventory.json').read_bytes())==plan['frame_inventory_sha256']
    assert sha((REPO/'research/experiments/post_m16_operational_closeout.py').read_bytes())==plan['runner_sha256']
    assert all(sha((REPO/p).read_bytes())==h for p,h in plan['configuration_sha256'].items())
    assert all(r['http']==200 and r['status']=='ANSWERED' for r in rows)
    totals={n:0 for n in CAPS};summaries=[]
    for r in rows:
        calls={n:[c for c in cs if c['method']=='POST' and c.get('forward_started')] for n,cs in r['provider_calls'].items()}
        for n,cs in calls.items():totals[n]+=len(cs)
        for c in calls['qdrant']:
            assert c['upstream_http']==c['returned_http']==200 and c['response_observation_status']=='RECORDED'
        t=r['telemetry'];reader=t.get('reader_execution') or {}
        summaries.append({'id':r['id'],'request_id':r['request_id'],'scope':t['corpus_scope'],'route':t['route_selected'],
                          'rerank_status':t['rerank_status'],'selected_ids':r['selected'],'http':r['http'],'application_status':r['status'],
                          'physical_posts':{n:len(cs) for n,cs in calls.items()},'elapsed_ms':r['elapsed_ms'],
                          'provider_elapsed_ms':{n:sum(c['elapsed_ms'] for c in cs) for n,cs in calls.items()},
                          'reader_dispatches':reader.get('dispatches',[]),'qdrant_query_reply_count':len(calls['qdrant'])})
    assert totals==dict(embedding=2,reranker=2,reasoner=1,minicpmo=0,qdrant=3)
    assert all(totals[n]<=cap for n,cap in CAPS.items())
    for n in CAPS:
        proxy=read(OUT/'proxies'/f'{n}.json')
        assert proxy['attempts'].get('POST',0)==totals[n]
        assert proxy['refused_over_cap']==proxy['injected_faults']==0
    frames=read(OUT/'frame_provider_checks.json');assert len(frames)==1
    assert len(frames[0]['documents'])==5
    assert sum(len(d['frame_sha256_order']) for d in frames[0]['documents'])==20
    video=next(r for r in rows if r['id']=='video_retrieval')
    assert video['telemetry']['rerank_status']=='APPLIED'
    assert len(video['provider_calls']['reranker'][0]['native_images'])==20
    previous=read(REPO/'docs/sdd/omni/post_m16_corpus_transport/proxies/reranker.json')
    assert any(r.get('req_sha256')==frames[0]['request_sha256'][:16] and r['status']==502 for r in previous['log'])
    qa=next(r for r in rows if r['id']=='corpus_qa');t=qa['telemetry'];reader=t['reader_execution']
    dispatches=reader['dispatches'];assert len(dispatches)==1 and dispatches[0]['finish_reason']=='stop'
    assert dispatches[0]['generation']['max_tokens']==384
    assert not reader['repair_requested'] and not reader['completion_length_exhausted']
    delivered=dispatches[0]['evidence_contract']['delivered_canonical_evidence_ids']
    assert set(gold['target_ids'])<=set(delivered)
    cited=[c['candidate_id'] for c in qa['citations']]
    assert len(cited)==2 and all(c['citation_valid'] for c in qa['citations'])
    assert set(cited)<=set(delivered)
    corpus={r['id']:r for r in [json.loads(line) for line in Path(plan['qa_corpus_path']).read_text().splitlines()]}
    sources=[]
    for cid in cited:
        source=corpus[cid.split(':',1)[1].split('#')[0]]
        sources.append({'id':cid,'title':source['title'],'text_sha256':sha(source['text'].encode())})
    qa_review={'case_id':gold['case_id'],'public_answer':qa['answer'],'gold_aliases':gold['gold_aliases'],
               'public_answer_grade':hotpot_grade(qa['answer'],gold['gold_aliases']),
               'citation_stripped_grade':hotpot_grade(strip_citation_tags(qa['answer']),gold['gold_aliases']),
               'grade_provenance':'Unmodified research.experiments.omni_m15_i_a.hotpot_grade; repository diagnostic, not a fresh official benchmark run.',
               'manual_factual_review':'Answer identifies the Yoruba and the Ida as a sword; both facts and the geographic context match the two cited, delivered sources and authentic gold. Structural citation verification alone is not entailment.',
               'cited_sources':sources,'complete_support_delivered':True,'reader_usage':qa['usage']}
    # Validate actual live exporter, without inferring population percentiles.
    lines=(OUT/'metrics.txt').read_text().splitlines();histograms={}
    for family in ['request_latency_seconds','queue_wait_seconds']:
        samples=[]
        for line in lines:
            match=re.fullmatch(re.escape(family)+r'_bucket\{le="([^"]+)"\} (\d+)',line)
            if match:samples.append((float(match[1]),int(match[2])))
        count=int(next(l for l in lines if l.startswith(family+'_count ')).split()[-1])
        assert count==2 and samples[-1]==(float('inf'),count)
        assert [n for b,n in samples]==sorted(n for b,n in samples)
        assert all(n<=count for b,n in samples)
        histograms[family]={'count':count,'buckets':[{'le':str(b),'count':n} for b,n in samples],
                            'sum':float(next(l for l in lines if l.startswith(family+'_sum ')).split()[-1])}
    cpu=ET.parse(DATA/'cpu.xml').getroot();counts={k:sum(int(s.get(k,0)) for s in cpu.iter('testsuite')) for k in ['tests','failures','errors','skipped']}
    assert counts==dict(tests=186,failures=0,errors=0,skipped=0)
    decision={'corpus_transport':'PASS','video_native_frame_reranking':'PASS','corpus_grounded_text_qa':'PASS',
              'histogram_reliability':'PASS','shared_gateway_candidate_activation':'UNVERIFIED'}
    write(OUT/'reconciled.json',{'decisions':decision,'verdict':'NARROW_ISOLATED_OPERATIONAL_ACCEPTANCE_PASS; post-M16 acceptance cycle closed',
        'physical_posts':totals,'gateway_posts':2,'gateway_metadata_gets':1,'cpu':counts,'cases':summaries,
        'qa_review':qa_review,'histograms':histograms,'provider_internal_visual_consumption':'UNOBSERVABLE'})
    # Historical files are checked in place; no old analysis/tool is rerun.
    preserved=[]
    for name in ['post_m16_final_acceptance','post_m16_corpus_transport']:
        root=REPO/'docs/sdd/omni'/name
        paths=subprocess.check_output(['git','ls-tree','-r','--name-only',plan['base_head'],str(root.relative_to(REPO))],cwd=REPO,text=True).splitlines()
        for p in paths:
            original=subprocess.check_output(['git','show',plan['base_head']+':'+p],cwd=REPO)
            assert sha((REPO/p).read_bytes())==sha(original),p
        inv=read(root/('external_inventory.json' if name=='post_m16_corpus_transport' else 'external_evidence_inventory.json'))
        external=Path(inv.get('root') or inv['external_root'])
        for r in inv['files']:assert sha((external/r['path']).read_bytes())==r['sha256'],r['path']
        preserved.append({'archive':name,'committed_files':len(paths),'external_files':len(inv['files']),'mismatches':0})
    write(OUT/'historical_preservation.json',preserved)
    write(OUT/'external_inventory.json',{'root':str(DATA),'files':[{'path':str(p.relative_to(DATA)),'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())} for p in sorted(DATA.rglob('*')) if p.is_file()]})
    print(json.dumps({'decisions':decision,'calls':totals,'qa_grades':{'public':qa_review['public_answer_grade'],'citation_stripped':qa_review['citation_stripped_grade']},'cpu':counts}))


if __name__=='__main__':analyze()
