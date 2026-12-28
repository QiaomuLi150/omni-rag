"""M17-A inventory and saved-trace audit. No inference or production policies."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from collections import Counter,defaultdict

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
DATA = eval_data_root(REPO) / 'm17a'
OUT=REPO/'docs/sdd/omni/m17_a'
EVAL=DATA.parent


def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def filehash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')


def wilson(k,n):
    if not n:return None
    z=1.959963984540054;p=k/n;d=1+z*z/n
    c=(p+z*z/(2*n))/d;r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0.,c-r),min(1.,c+r)]


def verification_fields(authorized,structural_checked,answer_applicable=True):
    return {'source_authorization':'AUTHORIZED' if authorized else 'UNVERIFIED',
            'citation_identity_check':('VERIFIED' if structural_checked else 'UNVERIFIED') if answer_applicable else 'NOT_APPLICABLE',
            'factual_entailment':'UNVERIFIED' if answer_applicable else 'NOT_APPLICABLE'}


def anchor_action(query,evidence):
    """Gold-blind audit proposal, never a production retrieval call.

    Use a named source in the actual first-pass evidence, with a proper-name
    fallback only from that returned text. No evaluator/manifest lookup.
    """
    candidates=[]
    for ev in evidence:
        title=str((ev.get('metadata') or {}).get('source_name') or '')
        text=str(ev.get('text') or '')
        if title and not title.startswith(('hotpot_source_','request_')):
            candidates.append((title,'returned_source_name'))
        else:
            candidates.extend((v,'returned_text_capitalized_span') for v in re.findall(r'\b[A-Z][a-z]+(?:[ -][A-Z][a-z]+){1,3}\b',text[:1200]))
    blocked={'Source Title','The United States','The New York'}
    candidates=[(v,k) for v,k in candidates if len(v)>=4 and len(v)<=100 and v not in blocked]
    if not candidates:return {'status':'NO_OBSERVED_ANCHOR','query':None,'trigger':False}
    # First evidence rank is fixed by the recorded inference, not label success.
    anchor,origin=candidates[0]
    return {'status':'DRAFT_ONLY','anchor':anchor,'origin':origin,'query':query+' '+anchor,
            'trigger':len(evidence)<2,'trigger_basis':'fewer_than_two_returned_blocks; proxy for multi-source coverage only'}


def exact_source_ids(items):
    return {str(x.get('candidate_id') or x.get('evidence_id')) for x in items}


def bridge_action(query,evidence):
    """A second gold-blind draft: new named mentions, not a source-title echo."""
    names=[];titles={str((e.get('metadata') or {}).get('source_name','')).casefold() for e in evidence}
    combined=' '.join(str(e.get('text') or '') for e in evidence)
    query_mentions=re.findall(r'\b[A-Z][a-z]+(?:[ -][A-Z][a-z]+){1,3}\b',query)
    missing_query_mentions=[v for v in query_mentions if v.casefold() not in combined.casefold()]
    for ev in evidence:
        for v in re.findall(r'\b[A-Z][a-z]+(?:[ -][A-Z][a-z]+){1,3}\b',str(ev.get('text') or '')[:1800]):
            if v.casefold() in query.casefold() or v.casefold() in titles:continue
            if v.startswith(('The ','Source ','In ')) or v in names:continue
            names.append(v)
    names=names[:3]
    return {'status':'DRAFT_ONLY' if names else 'NO_OBSERVED_ANCHOR','anchors':names,
            'query':query+' '+' '.join(names) if names else None,
            'trigger':not evidence or bool(missing_query_mentions),'missing_query_mentions':missing_query_mentions,
            'trigger_basis':'returned-text lexical coverage of proper-name spans; not semantic sufficiency'}


def recovery_v2():
    inv=read(DATA/'inventory.json');assert all(filehash(p)==h for p,h in inv['inputs_sha256'].items())
    states=[]
    valid={r['case_id'] for r in inv['rows'] if r['family']=='text_multihop'}
    for path in sorted((REPO/'data/m15_i_a/runtime/m15_i_m_state').glob('request_*.json')):
        s=read(path)
        if s['case_id'] in valid:states.append(s)
    drafts=[{'case_id':s['case_id'],**bridge_action(s['request']['query'],s['response']['body'].get('evidence',[]))} for s in states]
    write(DATA/'gold_blind_bridge_actions_v2.json',drafts)
    # Labels are consulted only after the action file is persisted.
    labels={r['case_id']:r for r in read(REPO/'data/m15_i_a/runtime/private_evaluator_records.json')['records'] if r['case_id'] in valid}
    corpus=rows(REPO/'data/m15_i_a/runtime/corpus/m15i_hotpotqa_dev.jsonl');result=[];confusion=Counter()
    from research.experiments.omni_m15_i_a import hotpot_grade
    from research.experiments.omni_m15_i_b import _strip_known_citations
    for s,draft in zip(states,drafts):
        b=s['response']['body'];g=labels[s['case_id']];selected=exact_source_ids(b.get('evidence',[]));missing=set(g['target_ids'])-selected
        potential=[r for r in corpus if any(a.casefold() in r['title'].casefold() for a in draft['anchors'])][:10]
        required={v.split(':',1)[-1].split('#')[0] for v in missing};recovered=required&{r['id'] for r in potential}
        cids=[c['candidate_id'] for c in b.get('citations',[])];em=hotpot_grade(_strip_known_citations(b.get('answer',''),cids),g['gold_aliases'])['em']
        fired=draft['trigger'];bad=bool(missing);confusion['TP' if fired and bad else 'FP' if fired else 'FN' if bad else 'TN']+=1
        result.append({'case_id':s['case_id'],'action':draft,'missing_support_count':len(missing),'potential_candidate_ids':[r['id'] for r in potential],
                       'potential_missing_source_count':len(recovered),'potential_complete_recovery':bool(missing) and recovered==required,'baseline_em':em,
                       'actual_second_hop_calls':0,'realized_answer_gain':None})
    write(OUT/'recovery_feasibility_v2.json',{'n':len(result),'action_sha256':filehash(DATA/'gold_blind_bridge_actions_v2.json'),
        'trigger_confusion':dict(confusion),'anchors_available':sum(bool(r['action']['anchors']) for r in result),
        'potential_missing_source_cases':sum(r['potential_missing_source_count']>0 for r in result),
        'potential_full_recoveries':sum(r['potential_complete_recovery'] for r in result),
        'wrong_and_potential_recovery':sum(not r['baseline_em'] and r['potential_missing_source_count']>0 for r in result),
        'triggered_potential_recoveries':sum(r['action']['trigger'] and r['potential_missing_source_count']>0 for r in result),
        'no_new_retrieval_or_generation':True,'semantic_sufficiency':'UNVERIFIED','rows':result})
    print(json.dumps({k:v for k,v in read(OUT/'recovery_feasibility_v2.json').items() if k!='rows'}))


def inventory_and_audit():
    assert not (DATA/'inventory.json').exists(),'Inventory is frozen; do not rebuild'
    inventory=[];inputs={};summary={};contracts={};feas=[]
    def record(path):inputs[str(path)]=filehash(path);return path
    def add(family,cid,query,sources,artifact,**extra):
        inventory.append(dict(family=family,case_id=str(cid),query_sha256=digest(query),source_ids=sorted(set(map(str,sources))),
                              exposure='CONSUMED_DEVELOPMENT',acceptance_eligible=False,prior_artifact=str(artifact),**extra))
    # Actual executed HotpotQA state only; the unconsumed remainder is excluded.
    hp_ledger=record(REPO/'docs/sdd/omni/m15/m15_i_m/live_case_ledger.json')
    hp_public=read(hp_ledger)['cases'];executed={r['case_id']:r for r in hp_public}
    private=read(REPO/'data/m15_i_a/runtime/private_evaluator_records.json')['records']
    hp_gold={r['case_id']:r for r in private if r['case_id'] in executed}
    states=[]
    for path in sorted((REPO/'data/m15_i_a/runtime/m15_i_m_state').glob('request_*.json')):
        state=read(path)
        if state['case_id'] not in executed:continue
        body=(state.get('response') or {}).get('body') or {}
        if not body:continue
        record(path);states.append((state,body))
    assert len(states)==100
    from research.experiments.omni_m15_i_a import hotpot_grade
    from research.experiments.omni_m15_i_b import _strip_known_citations
    counts=Counter();format_pairs=[]
    # Write action drafts before reading per-case answer/support labels below.
    drafts=[{'case_id':s['case_id'],**anchor_action(s['request']['query'],b.get('evidence',[]))} for s,b in states]
    write(DATA/'gold_blind_action_drafts.json',drafts);draft_sha=filehash(DATA/'gold_blind_action_drafts.json')
    corpus=rows(REPO/'data/m15_i_a/runtime/corpus/m15i_hotpotqa_dev.jsonl')
    for (state,body),draft in zip(states,drafts):
        cid=state['case_id'];gold=hp_gold[cid];evidence=body.get('evidence') or []
        add('text_multihop',cid,state['request']['query'],gold['source_ids'],hp_ledger)
        raw=str(body.get('answer') or '');citations=[str(c.get('citation_id') or c.get('candidate_id')) for c in body.get('citations',[])]
        cleaned=_strip_known_citations(raw,citations)
        g0=hotpot_grade(raw,gold['gold_aliases']);g1=hotpot_grade(cleaned,gold['gold_aliases'])
        counts['raw_public_em']+=int(g0['em']);counts['citation_stripped_em']+=int(g1['em'])
        counts['answered']+=int(body.get('outcome')=='ANSWERED_SUPPORTED');counts['abstained']+=int(bool(body.get('abstained')))
        counts['correct_after_strip_with_complete_evidence']+=int(g1['em'] and set(gold['target_ids'])<=exact_source_ids(evidence))
        complete=set(gold['target_ids'])<=exact_source_ids(evidence)
        counts['selected_complete']+=int(complete)
        if not g1['em']:counts['wrong_complete' if complete else 'wrong_incomplete']+=1
        format_pairs.append({'case_id':cid,'raw_public_em':g0['em'],'citation_stripped_em':g1['em'],
                             'raw_f1':g0['f1'],'citation_stripped_f1':g1['f1'],'selected_complete':complete,'status':body.get('outcome')})
        # Offline lexical candidate availability is not second-hop rank or EM.
        anchor=draft.get('anchor','').casefold()
        hits=[r for r in corpus if anchor and anchor in str(r.get('title','')).casefold()][:10]
        missing=set(gold['target_ids'])-exact_source_ids(evidence)
        missing_base={v.split(':',1)[-1].split('#')[0] for v in missing}
        recovered=missing_base&{r['id'] for r in hits}
        feas.append({'case_id':cid,'action':draft,'first_pass_complete':complete,'missing_support_count':len(missing),
                     'offline_title_lookup_candidate_ids':[r['id'] for r in hits],'offline_missing_sources_available':len(recovered),
                     'offline_all_missing_available':bool(missing) and len(recovered)==len(missing_base),
                     'baseline_em':g1['em'],'actual_second_hop_calls':0,'realized_answer_gain':None})
    summary['hotpot_typed_historical']={'n':100,**counts,'em_ci95':wilson(counts['citation_stripped_em'],100),
        'f1':sum(r['citation_stripped_f1'] for r in format_pairs)/100,'configuration':'M15-I-N typed, before M16-N public canonical boundary; not current legacy production default'}
    contracts['hotpot_saved_public_vs_known_citation_strip']={'n':100,**counts,'pairs':format_pairs,
        'normalizer_independent_change_count':sum(bool(r['candidate']['changed']) for r in hp_public),
        'gain_kind':'format_only; no generation, no semantic short-answer extraction, no new factual correctness'}
    # M16-S 150 executed queries, kept as separate modality and packaging strata.
    sroot=EVAL/'m16s';eval_path=record(sroot/'frozen_v1/frozen_evaluator.jsonl');sgold={r['qid']:r for r in rows(eval_path)}
    reader_path=record(sroot/'live_acceptance_v1/reader_records.jsonl');reader=rows(reader_path)
    snap_path=record(sroot/'live_acceptance_v1/retrieval_snapshot.jsonl');snap=rows(snap_path)
    for qid,r in sorted(sgold.items()):
        family='image_table' if set(r['required_modalities'])=={'image','table'} else 'image_text'
        add(family,qid,r['question'],[f"{s['doc_part']}:{s['doc_id']}" for s in r['supporting_context']],eval_path)
    mmqa={}
    for arm in ['legacy_single_image','m16o_cap5']:
        for family,mods in [('image_table',{'image','table'}),('image_text',{'image','text'})]:
            subset=[r for r in reader if r['arm']==arm and set(r['required_modalities'])==mods]
            completed=[r for r in subset if r['state']=='completed']
            if not completed:completed=[r for r in subset if r.get('official_em') is not None]
            n=len(completed);em=sum(bool(r['official_em']) for r in completed)
            mmqa[arm+'/'+family]={'assigned':len(subset),'n_completed':n,'em_correct':em,'em_ci95':wilson(em,n),
                'f1':sum(r['official_f1'] for r in completed)/n if n else None,
                'abstained':sum(r['abstained'] for r in completed),'physical_complete':sum(r['physical_support_complete'] for r in completed),
                'wrong_despite_physical_complete':sum(not r['official_em'] and r['physical_support_complete'] for r in completed),
                'wrong_with_incomplete_physical':sum(not r['official_em'] and not r['physical_support_complete'] for r in completed),
                'typed_valid':sum(r['typed_contract_valid'] for r in completed),'public_citation_free':sum(r['public_answer_is_citation_free'] for r in completed),
                'provider_calls':sum(r.get('provider_call_count',0) for r in completed)}
    summary['mmqa_historical']=mmqa
    losses=Counter()
    for r in snap:
        st=r['stage_summary'];loss=next((k for k in ['channel_union','fusion','reranked','selected'] if not st[k]['complete']),'COMPLETE_SELECTED')
        losses[loss]+=1
    summary['mmqa_first_loss_150']=dict(losses)
    contracts['mmqa_typed_release']={'n_completed':sum(len([r for r in reader if r['arm']==a and r.get('official_em') is not None]) for a in ['legacy_single_image','m16o_cap5']),
        'non_citation_free':sum(not r['public_answer_is_citation_free'] for r in reader if r.get('official_em') is not None),
        'note':'Canonical public answers already saved; do not extract new answers from gold. Unsupported factual entailment remains UNVERIFIED.'}
    # Caption retrieval is separate from AQA. Both old halves are consumed now.
    cm_path=record(REPO/'docs/sdd/omni/m16_b/frozen_workload_manifest.json');cm=read(cm_path)
    cr=[read(p) for p in (REPO/'docs/sdd/omni/m16_b/live_rows').glob('*.json')];cr_by={r['query_id']:r for r in cr}
    for q in cm['queries']:
        add('audio_caption_retrieval',q['query_id'],q['query_text'],[q['gold_audio_sha256']],cm_path,historical_partition=q['partition'])
    summary['clotho_caption']={'n':len(cr),'hit_at_1':sum(r.get('gold_rank')==1 for r in cr),'hit_at_5':sum(bool(r.get('gold_rank')) and r['gold_rank']<=5 for r in cr),
        'hit_at_20':sum(bool(r.get('gold_rank')) for r in cr),'top20_miss':sum(not r.get('gold_rank') for r in cr),'model_generations':0,
        'hit20_ci95':wilson(sum(bool(r.get('gold_rank')) for r in cr),len(cr))}
    aq_path=record(REPO/'docs/sdd/omni/m14/m14_x/execution_manifest.json');aq=read(aq_path)['cases']
    aq_ledger_path=record(REPO/'docs/sdd/omni/m14/m14_x/live_ledger.json');aq_ledger=read(aq_ledger_path)
    for q in aq[:100]:
        add('audio_qa',q['case_id'],q['question'],[q['source_sha256']],aq_path,task_type=q['task_type'],rights=q['rights']['status'])
    summary['clotho_aqa_historical']={'total_executed':len(aq_ledger['cases']),'summaries':aq_ledger['summaries'],'paired_supported':aq_ledger['paired_supported'],
        'configuration':'M14-X source-bound native-direct vs guided Qwen; NOT the current attached-audio path'}
    # MSR-VTT candidate captions may be new questions on consumed parent sources.
    manifest=read(REPO.parent/'reports/P30C_test_evidence/msrvtt_authorized_corpus_build.json')
    source_records={}
    for folder in ['msrvtt_p7_9','msrvtt_p7_10']:
        p=REPO.parent/'eval/benchmarks'/folder/'corpus.jsonl'
        if p.exists():source_records.update({r['video_id']:r for r in rows(record(p))})
    for parent in manifest['parent_ids']:
        r=source_records[parent]
        for i,caption in enumerate(r['captions'][:2]):
            add('video_caption_retrieval',f'{parent}:caption_{i}',caption,[parent],REPO.parent/'reports/P30C_test_evidence/msrvtt_authorized_corpus_build.json',
                exposure_detail='Existing authorized indexed parent; caption may be unexecuted. No untouched-source claim.',media_available=Path(r['video_path']).is_file())
    ng_path=record(EVAL/'m16g/scored_results.json');ng=read(ng_path)
    inf=read(EVAL/'m16g/inference_manifest_available.json')['sources'];byvideo={r['video_id']:r for r in inf}
    for c in ng['cases']:
        # Actual 25 executed pairs only; available but unexecuted sources excluded.
        vid=str(c.get('video_id') or c.get('source',{}).get('video_id'));r=byvideo.get(vid)
        if r is None:
            qid=str(c.get('qid'));r=next((x for x in inf if str(x.get('qid'))==qid and x.get('cohort')=='independent'),None)
        assert r is not None,c.keys()
        add('video_qa',r['video_id']+':'+str(r['qid']),r['question'],[r['video_id']],ng_path,media_available=Path(r['source_path']).is_file())
    summary['nextgqa_historical']=ng['aggregates']
    summary['nextgqa_temporal']=ng['mean_selected_temporal_coverage']
    # Gold-only ceiling is an oracle upper-bound diagnostic, not deployable retrieval.
    ceiling=read(record(REPO/'docs/sdd/omni/m16_final/reader_summary.json'))
    summary['mmqa_reader_ceiling']={'arms':{k:v['subsets']['all'] for k,v in ceiling['arms'].items()},
        'baseline_to_gold':ceiling['comparisons']['baseline_to_gold_only']['all'],'recovered_wrong_answers':ceiling['recovered_wrong_answers']}
    # Trigger scoring is against annotated support completeness only, never entailment.
    confusion=Counter()
    for r in feas:
        trigger=r['action']['trigger'];incomplete=not r['first_pass_complete']
        confusion['TP' if trigger and incomplete else 'FP' if trigger else 'FN' if incomplete else 'TN']+=1
    feasible={'cases':len(feas),'action_drafts_sha256':draft_sha,'drafts_written_before_label_join':True,'trigger_confusion':dict(confusion),
        'observed_anchor_cases':sum(r['action']['status']=='DRAFT_ONLY' for r in feas),
        'offline_missing_source_available_cases':sum(r['offline_missing_sources_available']>0 for r in feas),
        'offline_all_missing_available_cases':sum(r['offline_all_missing_available'] for r in feas),
        'wrong_baseline_and_offline_missing_available':sum(not r['baseline_em'] and r['offline_missing_sources_available']>0 for r in feas),
        'triggered_offline_recoveries':sum(r['action']['trigger'] and r['offline_missing_sources_available']>0 for r in feas),
        'actual_second_hop_calls':0,'realized_answer_gain':None,'rows':feas,
        'limitation':'Exact title lookup only, not embedding retrieval or measured answer recovery. Selected-source title can just retrieve itself. No semantic entailment/sufficiency labels invented.'}
    counts_inventory=Counter(r['family'] for r in inventory)
    sources_by_family={f:set(s for r in inventory if r['family']==f for s in r['source_ids']) for f in counts_inventory}
    overlap={a+' / '+b:len(sources_by_family[a]&sources_by_family[b]) for a in counts_inventory for b in counts_inventory if a<b}
    frozen={'base_head':__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        'counts':dict(counts_inventory),'rows':inventory,'sources_per_family':{k:len(v) for k,v in sources_by_family.items()},
        'cross_family_source_overlap':overlap,'untouched_acceptance':[],
        'eligibility':'No clean acceptance claim. All evaluated questions are consumed; unexecuted MSR captions share existing corpus parents. Re-audit all historical source exposure before any independent acceptance.',
        'inputs_sha256':inputs,'inventory_sha256':digest(inventory)}
    write(DATA/'inventory.json',frozen);write(OUT/'inventory.json',frozen)
    write(OUT/'historical_task_metrics.json',summary);write(OUT/'answer_contract_offline.json',contracts);write(OUT/'recovery_feasibility.json',feasible)
    print(json.dumps({'inventory':dict(counts_inventory),'hotpot':summary['hotpot_typed_historical'],'feasibility':{k:v for k,v in feasible.items() if k!='rows'}}))


if __name__=='__main__':
    recovery_v2() if '--recovery-v2' in sys.argv else inventory_and_audit()
