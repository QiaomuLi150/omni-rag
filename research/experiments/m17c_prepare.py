"""Frozen balanced M17-C request construction; no inference."""
import json,sys,copy,zipfile,hashlib,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R))
from research.experiments.m17a_diagnostic_audit import EVAL,read,rows,digest,filehash,write
D=EVAL/'m17c';O=R/'docs/sdd/omni/m17_c'

def main():
 assert not (D/'live_plan.json').exists()
 selected=read(O/'selection_and_budget_proposal.json')['cases'];old=read(R/'docs/sdd/omni/m17_a/live_plan.json');templates={r['id']:r for r in old['requests']}
 requests=[];excluded=[];reused=[];refs={};assets={};roots=list(old['media_roots']);roots.append(str(D/'media'));mini=0
 hp={read(p)['case_id']:read(p) for p in (R/'data/m15_i_a/runtime/m15_i_m_state').glob('request_*.json')}
 sq={r['qid']:r for r in rows(EVAL/'m16s/frozen_v1/frozen_requests.jsonl')};aq={r['case_id']:r for r in read(R/'docs/sdd/omni/m14/m14_x/execution_manifest.json')['cases']}
 cq={r['query_id']:r for r in read(R/'docs/sdd/omni/m16_b/frozen_workload_manifest.json')['queries']}
 videos={str(r['video_id'])+':'+str(r['qid']):r for r in read(EVAL/'m16g/inference_manifest_available.json')['sources']}
 ms={}
 for folder in ['msrvtt_p7_9','msrvtt_p7_10']:
  for r in rows(R.parent/'eval/benchmarks'/folder/'corpus.jsonl'):ms[r['video_id']]=r
 from src.audio import _decode_audio,_speech_spans,AsrSettings,SAMPLE_RATE
 from research.experiments.omni_m14_x import AUDIO_ARCHIVE
 # Reuse only exact body and effective route settings, never merely matching question IDs.
 prior=[]
 for path,root in [(R/'docs/sdd/omni/m17_a/live_results.json',EVAL/'m17a'),(R/'docs/sdd/omni/m17_a/mmqa_readiness/live_results.json',EVAL/'m17a/mmqa_readiness')]:
  pp=read(root/('live_plan.json' if root.name=='m17a' else 'plan.json'))
  for rr in read(path):
   q=next(q for q in pp['requests'] if q['id']==rr['id'])
   if rr['id'] in ['image_text','image_table']:continue
   prior.append((q,rr,root))
 for n,row in enumerate(selected):
  fam=row['family'];cid=row['case_id'];body=None;endpoint='search';extra={}
  if fam=='text_multihop':body=hp[cid]['request'];ref={'family':fam,'case_id':cid,'path':str(R/'data/m15_i_a/runtime/private_evaluator_records.json')}
  elif fam in ['image_text','image_table']:
   body=copy.deepcopy(templates[fam]['body']);body['query']=sq[cid]['question'];ref={'family':fam,'qid':cid,'path':str(EVAL/'m16s/frozen_v1/frozen_evaluator.jsonl')}
  elif fam=='audio_caption_retrieval':
   body=copy.deepcopy(templates['audio_retrieval']['body']);body['query']=cq[cid]['query_text'];ref={'family':fam,'query_id':cid,'path':str(R/'docs/sdd/omni/m16_b/frozen_workload_manifest.json')}
  elif fam=='audio_qa':
   q=aq[cid];assert q['rights_eligible'] and 'model_processing' in q['rights']['allowed_uses']
   if q['duration_s']>30:excluded.append({'case_id':cid,'reason':'Native-audio duration exceeds frozen direct-path bound'});continue
   dest=D/'media'/q['source_filename'];dest.parent.mkdir(parents=True,exist_ok=True)
   with zipfile.ZipFile(AUDIO_ARCHIVE) as z:
    key=next(k for k in z.namelist() if Path(k).name==q['archive_member']);data=z.read(key)
   assert hashlib.sha256(data).hexdigest()==q['source_sha256'];dest.write_bytes(data)
   body={'query':q['question'],'audio':str(dest)};endpoint='omni/ask';extra={'planned_mini':1};ref={'family':fam,'case':q,'annotation_path':'/tmp/m14_v_source/raw/clotho_aqa_test.csv'}
  elif fam=='video_caption_retrieval':
   parent,caption=cid.split(':');q=ms[parent];body=copy.deepcopy(templates['video_retrieval']['body']);body['query']=q['captions'][int(caption.split('_')[1])];ref={'family':fam,'parent':parent}
  else:
   q=videos[cid];samples=_decode_audio(q['source_path']);settings=AsrSettings.from_env();spans=[(s,e) for s,e in _speech_spans(samples,settings.window_seconds,settings.merge_gap_seconds) if e-s>=int(.3*SAMPLE_RATE)]
   if len(spans)>3:excluded.append({'case_id':cid,'reason':'More than three planned video ASR stages','asr_stages':len(spans)});continue
   roots.append(str(Path(q['source_path']).parent));body={'query':q['question']+'\n\nAnswer using one of these options:\n'+'\n'.join(chr(65+i)+'. '+v for i,v in enumerate(q['options'])),'video':q['source_path']};endpoint='omni/ask';extra={'planned_mini':len(spans)+1,'asr_windows_s':[[s/SAMPLE_RATE,e/SAMPLE_RATE] for s,e in spans]};ref={'family':fam,'video_id':q['video_id'],'qid':str(q['qid']),'path':str(EVAL/'m16g/evaluator_manifest.json')}
  rid=f'c{n:02}_{fam}';refs[rid]=ref
  matches=[]
  for pq,rr,root in prior:
   pb=copy.deepcopy(pq['body']);nb=copy.deepcopy(body)
   if 'audio' in nb and 'audio' in pb:
    if filehash(nb['audio'])==filehash(pb['audio']):nb['audio']=pb['audio']
   if nb==pb:matches.append((pq,rr,root))
  if matches:
   pq,rr,root=matches[0];reused.append({'id':rid,'case_id':cid,'family':fam,'prior_id':rr['id'],'response_path':str(root/'responses'/f"{rr['id']}.json"),'result':rr});continue
  mini+=extra.get('planned_mini',0)
  requests.append({'id':rid,'case_id':cid,'family':fam,'body':body,'endpoint':endpoint,'request_id':'m17c_v1_'+rid,'request_sha256':digest(body),**extra})
  for k in ['audio','video']:
   if body.get(k):assets[body[k]]=filehash(body[k])
 assert len(requests)<=56 and mini<=40
 for f in ['registry.json','allowed_images.json','frame_inventory.json']:
  (D/f).write_bytes((EVAL/'m17a'/f).read_bytes())
 plan={**old,'base_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),'requests':requests,'media_roots':list(dict.fromkeys(roots)),
       'attached_media_sha256':assets,'runner_sha256':filehash(R/'research/experiments/m17c_live.py'),'post_caps':{'embedding':64,'reranker':64,'reasoner':24,'minicpmo':40,'qdrant':256},
       'gateway_posts':len(requests),'gateway_http_ceiling':len(requests)+2,'planned_mini_stages_total':mini,'native_serialized_image_payload_ceiling':640,'mini_video_reported_frame_ceiling':128,
       'workload_deadline_s':7200,'reuse_count':len(reused),'target_profile':'Legacy M17-A plus isolated MMQA evaluation gate; all optimization flags off','owner_authorized':True}
 write(D/'live_plan.json',plan);write(O/'live_plan.json',plan);write(D/'grader_refs.json',refs);write(O/'reuse.json',reused);write(O/'exclusions.json',excluded)
 print(json.dumps({'new_requests':len(requests),'reused':len(reused),'excluded':len(excluded),'planned_mini':mini}))
if __name__=='__main__':main()
