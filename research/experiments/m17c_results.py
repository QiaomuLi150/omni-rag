"""Post-persistence, task-specific M17-C scoring and funnel audit; no inference."""
import json,csv,sys,hashlib,math,statistics,subprocess
from pathlib import Path
from collections import Counter,defaultdict
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R))
from research.experiments.m17a_diagnostic_audit import EVAL,read,rows,digest,filehash,write
from research.experiments.m17a_results import native_response
from research.experiments.omni_m15_i_a import hotpot_grade
from research.experiments.omni_m15_i_b import _strip_known_citations
from research.experiments.m16k_forensics import official_list_em,official_list_f1
from research.experiments.m16g_score_videoqa import _answer_grade
from src.omni.audio_qa_grading import grade_audio_answer,normalize_answer
D=EVAL/'m17c';O=R/'docs/sdd/omni/m17_c'

def stats(v):
 v=sorted(v);return {'n':len(v),'p50_ms':statistics.median(v) if v else None,'p95_nearest_rank_ms':v[math.ceil(.95*len(v))-1] if v else None}

def main():
 plan=read(D/'live_plan.json');new=read(O/'live_results.json');refs=read(D/'grader_refs.json');reuse=read(O/'reuse.json')
 source_case_ids={q['id']:q['case_id'] for q in plan['requests']};source_case_ids.update({q['id']:q['case_id'] for q in reuse})
 allcases=[(r,D/'responses'/f"{r['id']}.json",False) for r in new]+[({**r['result'],'id':r['id'],'case_id':r['case_id'],'family':r['family']},Path(r['response_path']),True) for r in reuse]
 output=[];actual=Counter();prior=Counter();mini_hash_matches=0
 for r,path,reused in allcases:
  posts={n:[c for c in calls if c['method']=='POST' and c.get('forward_started')] for n,calls in r['provider_calls'].items()}
  for n,cs in posts.items():(prior if reused else actual)[n]+=len(cs)
  if not path.exists():output.append({'id':r['id'],'family':r['family'],'execution':'UNRESOLVED','error':r.get('error'),'reused':reused});continue
  pub,nat,t=native_response(read(path));answer=str(pub.get('answer') or '');cites=nat.get('citations') or [];cids=[str(c.get('citation_id') or c.get('evidence_id')) for c in cites];clean=_strip_known_citations(answer,cids)
  ev=nat.get('evidence') or [];selected={str(e.get('candidate_id') or e.get('evidence_id')) for e in ev}
  audit=t.get('reader_execution') or {};selected=set(audit.get('selected_evidence_ids') or selected);dispatch=audit.get('dispatches',[]);delivered=set(c for d in dispatch if d.get('dispatch_started') for c in d.get('evidence_contract',{}).get('delivered_canonical_evidence_ids',[]));native=(t.get('reader_execution') or {}).get('native_evidence_packaging',{}).get('candidate_ids',[]);physical={x for x in delivered if not x.startswith('image:')}|set(native)
  ref=refs[r['id']];fam=r['family'];score={};funnel={};required=None
  if fam=='text_multihop':
   g=next(g for g in read(ref['path'])['records'] if g['case_id']==ref['case_id']);required=set(g['target_ids']);score={'raw':hotpot_grade(answer,g['gold_aliases']),'citation_stripped':hotpot_grade(clean,g['gold_aliases'])}
  elif fam in ['image_text','image_table']:
   g=next(g for g in rows(ref['path']) if g['qid']==ref['qid']);gold=[str(a['answer']) for a in g['answers']];required={s['doc_part']+':'+s['doc_id'] for s in g['supporting_context']};score={'raw':{'em':official_list_em([answer],gold),'f1':official_list_f1([answer],gold)},'citation_stripped':{'em':official_list_em([clean],gold),'f1':official_list_f1([clean],gold)}}
   ch=t.get('multimodal_channel_stats') or {};union={c for n in ['text','visual'] for c in ch.get(n,{}).get('candidate_ids',[])};fused=set(ch.get('_fusion',{}).get('candidate_ids',[]));funnel.update(channel_union_complete=required<=union if ch else 'UNVERIFIED',fusion_complete=required<=fused if ch.get('_fusion') else 'UNVERIFIED',reranked_complete='UNVERIFIED')
  elif fam=='audio_caption_retrieval':
   manifest=read(ref['path']);gold=next(g for g in manifest['qrels'] if g['query_id']==ref['query_id'])['gold_candidate_id'];ids=[e['candidate_id'] for e in t.get('stage_ledger',[])];score={'delivered_hit1':int(bool(ids) and ids[0]==gold),'delivered_hit5':int(gold in ids[:5]),'first_stage_hit20':'UNVERIFIED'}
   for c in posts['qdrant']:
    points=c.get('points') or [];pool=[p.get('identities',{}).get('candidate_id') or p.get('identities',{}).get('item_id') for p in points]
    if pool:score['first_stage_hit20']=int(gold in pool[:20])
  elif fam=='audio_qa':
   q=ref['case'];values=[]
   with Path(ref['annotation_path']).open(newline='') as f:
    for v in csv.DictReader(f):
     if v['file_name'].strip()==q['archive_member'] and v['QuestionText'].strip()==q['question']:values.append(normalize_answer(v['answer']))
   counts=Counter(values);top=max(counts.values());aliases=sorted(k for k,v in counts.items() if v==top)
   assert hashlib.sha256(json.dumps(aliases,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()==q['gold_alias_hash']
   score={'task_type':q['task_type'],'grade':grade_audio_answer(q['task_type'],clean,aliases),'native_perception_entailment':'UNVERIFIED','source_sha256':q['source_sha256']}
  elif fam=='video_caption_retrieval':
   ids=[e['candidate_id'] for e in t.get('stage_ledger',[])];score={'parent_hit1':int(bool(ids) and ids[0].startswith(ref['parent']+'_seg_')),'parent_hit5':int(any(i.startswith(ref['parent']+'_seg_') for i in ids[:5]))}
  else:
   g=next(g for g in read(ref['path'])['sources'] if g['video_id']==ref['video_id'] and str(g['qid'])==ref['qid']);score={'option_grade':_answer_grade(answer,g['options'],int(g['gold_answer_index'])),'temporal_accuracy':'UNVERIFIED; full-source attached-video route, not a temporal localization test'}
  if required is not None and fam in ['image_text','image_table']:
   ledger_ids={v['candidate_id'] for v in t.get('stage_ledger',[])}
   if ledger_ids and ledger_ids==fused:funnel['reranked_complete']=required<=ledger_ids
  if required is not None:funnel.update(selected_complete=required<=selected if selected else 'UNVERIFIED',packaged_complete=required<=delivered if delivered else 'UNVERIFIED',physical_complete=required<=physical,required_count=len(required))
  budget=t.get('minicpm_request_budget') or {}
  if budget:
   stages=[s for s in budget['stages'] if s.get('attempted')];assert sorted(s['request_sha256'] for s in stages)==sorted(c['request_sha256'] for c in posts['minicpmo']);assert budget['outstanding_reserved']==0
   if not reused:mini_hash_matches+=len(stages)
  tokens=t.get('tokens') or {};status=nat.get('status');loss=next((k for k in ['channel_union_complete','fusion_complete','reranked_complete','selected_complete','packaged_complete','physical_complete'] if funnel.get(k) is False),None)
  output.append({'id':r['id'],'case_id':source_case_ids[r['id']],'family':fam,'reused':reused,'http':r['http'],'application_status':status,'outcome':nat.get('outcome'),'route':t.get('route_selected'),'rerank_status':t.get('rerank_status'),'answer':answer,'scores':score,'funnel':funnel,'first_observed_loss':loss or 'UNVERIFIED_OR_NO_OBSERVED_LOSS','selected_ids':sorted(selected),'native_image_ids':native,'reader_delivered_ids':sorted(delivered),'reader_dispatches':len([d for d in dispatch if d.get('dispatch_started')]),'minicpm_budget':budget,'tokens':tokens,'citation_ids':cids,'citation_authorization':'AUTHORIZED' if cids and set(cids)<=selected else 'UNVERIFIED_OR_NOT_APPLICABLE','factual_entailment':'UNVERIFIED','abstention_correctness':'UNVERIFIED','elapsed_ms':r['elapsed_ms'],'physical_posts':{n:len(cs) for n,cs in posts.items()},'primary_failure_reason':t.get('primary_failure_reason')})
 for n,cap in plan['post_caps'].items():assert actual[n]<=cap
 assert actual['minicpmo']==mini_hash_matches
 groups={}
 for fam in sorted({r['family'] for r in output}):
  rs=[r for r in output if r['family']==fam];summary={'n':len(rs),'new':sum(not r['reused'] for r in rs),'reused':sum(r['reused'] for r in rs),'latency':stats([r['elapsed_ms'] for r in rs if 'elapsed_ms'in r]),'outcomes':dict(Counter(r.get('outcome','UNRESOLVED') for r in rs)),'losses':dict(Counter(r.get('first_observed_loss','UNRESOLVED') for r in rs))}
  scored=[r for r in rs if r.get('scores',{}).get('citation_stripped')]
  if scored:summary.update(raw_em=sum(r['scores']['raw']['em'] for r in scored),raw_f1=statistics.mean(r['scores']['raw']['f1'] for r in scored),stripped_em=sum(r['scores']['citation_stripped']['em'] for r in scored),stripped_f1=statistics.mean(r['scores']['citation_stripped']['f1'] for r in scored),physical_complete=sum(r['funnel'].get('physical_complete') is True for r in scored))
  if fam=='audio_qa':summary['task_grades']=dict(Counter(r['scores']['task_type']+'/'+r['scores']['grade']['verdict'] for r in rs if r.get('scores')))
  if fam=='video_qa':summary['option_grades']=dict(Counter(r['scores']['option_grade']['grade'] for r in rs if r.get('scores')))
  for name in ['delivered_hit1','delivered_hit5','parent_hit1','parent_hit5','first_stage_hit20']:
   vals=[r['scores'][name] for r in rs if isinstance(r.get('scores',{}).get(name),int)]
   if vals:summary[name]={'hits':sum(vals),'gradable':len(vals)}
  summary['new_latency']=stats([r['elapsed_ms'] for r in rs if not r['reused'] and 'elapsed_ms' in r]);summary['reused_latency']=stats([r['elapsed_ms'] for r in rs if r['reused'] and 'elapsed_ms' in r]);groups[fam]=summary
 summary={'families':groups,'new_physical_posts':dict(actual),'reused_historical_posts_not_charged':dict(prior),'new_gateway_posts':len(new),'matching_observations':len(output),'excluded':read(O/'exclusions.json'),'mini_stage_hash_matches':mini_hash_matches,'decision':'MIXED_OR_INCONCLUSIVE','avqa':'UNVERIFIED; no authorized executable media','exposure':'Consumed/exposed-source development only; no independent acceptance claim.'}
 write(O/'case_scores.json',output);write(O/'summary.json',summary)
 assert all(filehash(R/p)==h for p,h in plan['code_sha256'].items())
 write(O/'external_inventory.json',{'root':str(D),'files':[{'path':str(p.relative_to(D)),'sha256':filehash(p),'bytes':p.stat().st_size} for p in sorted(D.rglob('*')) if p.is_file()]})
 print(json.dumps(summary))
if __name__=='__main__':main()
