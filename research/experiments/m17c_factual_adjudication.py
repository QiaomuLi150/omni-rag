"""Offline fixed 16-case source review. No model/network calls authorized."""
import json,hashlib,sys,subprocess
from pathlib import Path
from collections import Counter
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R))
from research.experiments.m17a_diagnostic_audit import EVAL,read,rows,filehash,write,digest
from research.experiments.omni_m15_i_b import _strip_known_citations
from research.experiments.m16k_forensics import official_list_em,official_list_f1
O=R/'docs/sdd/omni/m17_c_adjudication';D=EVAL/'m17c';S=EVAL/'m16s/frozen_v1'
RULES={
'c08_image_table':('AMBIGUOUS_OR_UNVERIFIED','facial-hair noun','Abstention; annotated portrait absent from retrieval/delivery. No independent proof that every alternative delivered source is insufficient.'),
'c09_image_table':('FACTUALLY_CORRECT_FORMAT_MISMATCH','player name','Table explicitly gives Donald 1,856 and Choi 1,601. The answer states the correct comparison but not a bare entity. Visual person association is not independently verified.'),
'c10_image_table':('WRONG_OR_NONRESPONSIVE_WITH_INSUFFICIENT_EVIDENCE','opponent name','Official expected opponent is Plymouth Argyle; table lists it at Match 8 and Rangers at Match 9. Answer asserts 1 versus 0 matches without a supporting count column. Boat-logo identification is missing, and question wording higher Friendlies match is ambiguous; do not infer an oracle fix.'),
'c11_image_table':('OBJECTIVELY_WRONG_ANSWER','logo object','Answer asserts letter K in the middle. Annotated logo visibly has a central crown under KORONA, with KIELCE below. Required image entered the fused/reranked pool but was discarded at selection.'),
'c12_image_table':('AMBIGUOUS_OR_UNVERIFIED','player name','Abstention; missing annotated logo. Existence of the gold source elsewhere does not prove reader-side sufficiency or correct abstention.'),
'c13_image_table':('FACTUALLY_CORRECT_FORMAT_MISMATCH','away-team name','Delivered Oldham crest visibly contains an owl; delivered second-round table row 2 says Oldham Athletic, 2-0, Rotherham United. Released prose answers the requested away team correctly.'),
'c14_image_table':('AMBIGUOUS_OR_UNVERIFIED','ear ornament','Abstention; required portrait existed in candidates but was not selected. Insufficiency or recoverable correctness has not been independently established.'),
'c15_image_table':('AMBIGUOUS_OR_UNVERIFIED','weapon noun','Abstention; required statue image absent from candidate union. No conclusion that the reader should have inferred a weapon from the host-city text.'),
'c16_image_text':('AMBIGUOUS_OR_UNVERIFIED','shirt color','Abstention; required composer photo absent from candidate union. No independent sufficiency proof for alternative images.'),
'c17_image_text':('WRONG_OR_NONRESPONSIVE_WITH_INSUFFICIENT_EVIDENCE','recipient name','Answer repeats a question descriptor instead of naming the recipient. Required Louie poster/text absent at retrieval; an authorized table citation does not supply the missing identity.'),
'c18_image_text':('AMBIGUOUS_OR_UNVERIFIED','surface gravity value','Abstention; required planet evidence absent at retrieval. No verified inappropriate abstention; do not force Mars from evaluator-only labels.'),
'c19_image_text':('WRONG_OR_NONRESPONSIVE_WITH_INSUFFICIENT_EVIDENCE','integer stripe count','Released text says the country cannot be identified and gives no stripe count. Gold sources absent from channel union; this is public nonresponsiveness, not a verified wrong numeric answer.'),
'c20_image_text':('FACTUALLY_CORRECT_FORMAT_MISMATCH','relocation time','Delivered North Stars passage explicitly says the franchise moved to Dallas in the fall of 1993; released prose gives that date. Statue-to-city binding remains unverified because required image was not delivered.'),
'c21_image_text':('OBJECTIVELY_WRONG_ANSWER','team name','Answer chooses Royal Challengers Bangalore rather than the benchmark Deccan Chargers and explicitly calls 19 lower than 18. The numeric inequality is objectively false independent of visual interpretation. Missing annotated sources does not establish the cause.'),
'c22_image_text':('OBJECTIVELY_WRONG_ANSWER','headwear noun','Answer says white visor. Annotated portrait visibly shows a flat black/white headband with no visor brim. Required portrait was selected but not physically sent.'),
'c23_image_text':('OBJECTIVELY_WRONG_ANSWER','integer boat count','Answer says no boats. Annotated Boston waterfront image visibly has one prominent foreground boat at the left. Required photo was selected but another image was dispatched; tiny distant vessels are not used to invent a new gold count.'),
}

def main():
 source=R/'docs/sdd/omni/m17_c/case_scores.json';records=[r for r in read(source) if r['family'] in ['image_text','image_table']];assert len(records)==16 and {r['id'] for r in records}==set(RULES)
 gold={g['qid']:g for g in rows(S/'frozen_evaluator.jsonl')};manifest={g['item_id']:g for g in rows(S/'corpus_manifest.jsonl')}
 plan=read(D/'live_plan.json');reuse={r['id']:r for r in read(R/'docs/sdd/omni/m17_c/reuse.json')};inputs={str(source):filehash(source),str(S/'frozen_evaluator.jsonl'):filehash(S/'frozen_evaluator.jsonl'),str(S/'corpus_manifest.jsonl'):filehash(S/'corpus_manifest.jsonl')};out=[];replays=[]
 for r in sorted(records,key=lambda r:r['id']):
  cid=r['case_id'];g=gold[cid];category,answer_type,reason=RULES[r['id']];expected=[str(a['answer']) for a in g['answers']]
  assert official_list_em([r['answer']],expected)==r['scores']['raw']['em']==0
  assert official_list_f1([r['answer']],expected)==r['scores']['raw']['f1']
  if r['reused']:resp=Path(reuse[r['id']]['response_path']);origin=reuse[r['id']]['prior_id'];root=resp.parent.parent
  else:resp=D/'responses'/f"{r['id']}.json";origin=r['id'];root=D
  inputs[str(resp)]=filehash(resp);raw=read(resp);raw=raw.get('details') or raw;n=raw.get('native',raw);t=n.get('metrics',n.get('telemetry',{}));assert str(raw.get('answer')or'')==r['answer']
  ch=t.get('multimodal_channel_stats')or{};stage_sets={'retrieved':{c for k in ['text','visual'] for c in ch.get(k,{}).get('candidate_ids',[])},'fused':set(ch.get('_fusion',{}).get('candidate_ids',[])),'reranked':{v['candidate_id'] for v in t.get('stage_ledger',[])},'selected':set(r['selected_ids']),'physically_delivered':set(r['reader_delivered_ids'])-{c for c in r['reader_delivered_ids'] if c.startswith('image:')}|set(r['native_image_ids'])}
  required=[v['doc_part']+':'+v['doc_id'] for v in g['supporting_context']];sources=[]
  for sid in required:
   m=manifest[sid];p=Path(m['image_path']) if m.get('image_path') else None
   h=filehash(p) if p else hashlib.sha256(m.get('content','').encode()).hexdigest();assert h==m['source_hash_sha256']
   if p:inputs[str(p)]=h
   sources.append({'id':sid,'source_name':m.get('source_name'),'image_path':str(p) if p else None,'source_sha256':h,'stage_presence':{k:sid in v for k,v in stage_sets.items()}})
  # Source binding is evaluated against actual outgoing image byte hashes, not metadata-only IDs.
  rr=next(x for x in read((R/'docs/sdd/omni/m17_a/mmqa_readiness/live_results.json') if r['reused'] else (R/'docs/sdd/omni/m17_c/live_results.json')) if x['id']==origin)
  calls=[c for c in rr['provider_calls']['reasoner'] if c['method']=='POST' and c.get('forward_started')]
  wire_root=R/'docs/sdd/omni'/('m17_a/mmqa_readiness' if r['reused'] else 'm17_c')/'wire/reasoner.json'
  wire=[x for x in read(wire_root) if x.get('case')==origin]
  inputs[str(wire_root)]=filehash(wire_root)
  serialized=[]
  for w in wire:
   media=w.get('native_media')or{};serialized.append({'native_images':w.get('native_images',[]),'native_media':media,'request_sha256':w.get('request_sha256')})
  native_sources=[{'id':sid,'image_sha256':filehash(Path(manifest[sid]['image_path']))} for sid in r['native_image_ids']]
  assert len(wire)==len(calls)==1
  assert [x['sha256'] for x in wire[0]['native_images']]==[x['image_sha256'] for x in native_sources]
  selected_order=(t.get('reader_execution') or {}).get('selected_evidence_ids') or [x.get('candidate_id') or x['evidence_id'] for x in n.get('evidence',[])]
  assert set(selected_order)==set(r['selected_ids'])
  entry={'id':r['id'],'case_id':cid,'family':r['family'],'question':g['question'],'requested_answer_type':answer_type,'original_public_answer':r['answer'],'original_public_answer_sha256':digest(r['answer']),'official_gold_answers':expected,'official_scores_unchanged':r['scores'],'required_sources':sources,'stage_ids':{k:sorted(v) for k,v in stage_sets.items()},'native_sources':native_sources,'physical_reader_posts':len(calls),'wire_artifact':str(wire_root.relative_to(R)),'native_wire_observation':serialized,'classification':category,'reason':reason,'confidence':'OBJECTIVE_NUMERIC_CONTRADICTION' if r['id']=='c21_image_text' else 'STRONG_SOURCE_REVIEW_NOT_INDEPENDENT' if category=='OBJECTIVELY_WRONG_ANSWER' else 'EXPLICIT_TEXT_RELATION' if category=='FACTUALLY_CORRECT_FORMAT_MISMATCH' else 'UNVERIFIED','assessor':'Codex offline source review; no independent human/LLM verifier','responsive':False if category=='WRONG_OR_NONRESPONSIVE_WITH_INSUFFICIENT_EVIDENCE' else None if category=='AMBIGUOUS_OR_UNVERIFIED' else True,'abstained':r['outcome']!='ANSWERED_SUPPORTED','abstention_appropriateness':'UNVERIFIED' if r['outcome']!='ANSWERED_SUPPORTED' else 'NOT_APPLICABLE','citation_authorization':r['citation_authorization'],'claim_entailment':'UNVERIFIED unless the explicitly described text relation is checked; authorization alone is insufficient','evidence_loss_stage':r['first_observed_loss'],'physical_support_complete':r['funnel']['physical_complete'],'oracle_support_exists_in_corpus':True,'demonstrated_answer_recovery':False,'inference_visible_mechanism':None}
  entailment={
   'c09_image_table':'Cited table supports 1856 > 1601; Asian-person binding is not established by that table alone.',
   'c10_image_table':'Cited table has both Plymouth (match 8) and Rangers (match 9); no count column supports the asserted 1 versus 0.',
   'c11_image_table':'Cited text/table supports team identity, not the claimed central letter K in the annotated logo.',
   'c13_image_table':'Cited second-round table supports Oldham versus Rotherham; the delivered crest supplies the owl bridge.',
   'c17_image_text':'Authorized table citation does not name the answer recipient or replace missing source identity.',
   'c19_image_text':'Cited Croatian-flag text does not establish the target shark-attack-leading country; no requested stripe count is given.',
   'c20_image_text':'Cited North Stars passage supports fall 1993; statue-to-city binding remains unverified.',
   'c21_image_text':'No cited source can entail the stated false inequality 19 < 18.',
   'c22_image_text':'Delivered distractor photo visibly shows a white visor, but cited text alone does not establish target headwear. Annotated required portrait shows a headband. Wrong target association need not be bad visual perception.',
   'c23_image_text':'Delivered distractor harbor photo has no obvious foreground boat; annotated required Boston photo has one prominent foreground boat. Citation to the distractor does not establish the target-photo count.'}
  entry['claim_entailment']=entailment.get(r['id'],'NOT_APPLICABLE_NO_RELEASED_CITATION; abstention sufficiency remains UNVERIFIED')
  if r['id']=='c10_image_table':entry['responsive']=True
  for sid in r['native_image_ids']:inputs[manifest[sid]['image_path']]=filehash(Path(manifest[sid]['image_path']))
  if r['id'] in ['c22_image_text','c23_image_text']:
   # Reuse existing production packager with an in-memory provider only.
   from research.experiments.m17b_contract_parity import CaptureProvider,invoke,signature
   from research.experiments.m16r_gold_reader_packaging_validation import evidence_from_manifest
   original={x.get('candidate_id') or x['evidence_id']:x for x in n['evidence']}
   evidence=[dict(original[sid]) for sid in selected_order]
   for e in evidence:
    m=manifest[e['candidate_id']]
    if m.get('image_path'):e['image_path']=m['image_path']
   historical_query=next(q['body']['query'] for q in plan['requests'] if q['id']==r['id'])
   assert historical_query==g['question']
   f={'case_id':cid,'family':'image_text','question':historical_query,'evidence':evidence};p=CaptureProvider();result=invoke(f,'legacy',p,256);assert len(p.payloads)==1
   sig=signature(p.payloads[0]);wanted=[x['source_sha256'] for x in sources if x['image_path']];assert all(h in sig['image_sha256'] for h in wanted)
   replays.append({'case_id':cid,'selected_ids':selected_order,'baseline_native_ids':r['native_image_ids'],'existing_cap5_offline_image_hashes':sig['image_sha256'],'required_image_would_be_delivered':True,'physical_provider_calls':0,'answer_accuracy_measured':False,'selection_order_note':'Exact original reader_execution selected-evidence order preserved.', 'path_resolution':'For this proposed-payload construction only, resolve every selected image path from the authenticated corpus manifest because public responses redact paths. No historical payload is modified.'})
   entry['inference_visible_mechanism']='Existing cap-5 packaging can include all already-selected unique image assets within the five-block/five-image limits, without gold IDs or another retrieval pass.'
  out.append(entry)
 counts=Counter(x['classification'] for x in out);summary={'n':16,'official_em_unchanged':0,'classifications':dict(counts),'objectively_wrong_or_strongly_source_supported':4,'strict_numeric_contradictions':1,'strong_visual_source_disagreements':3,'wrong_with_incomplete_evidence':4,'wrong_despite_complete_evidence':0,'verified_correct_abstentions':0,'verified_incorrect_abstentions':0,'plausible_inference_visible_delivery_mechanisms':2,'wrong_cases_without_demonstrated_deployable_fix':2,'actual_answer_recoveries':0,'model_calls':0,'decision':'EVIDENCE_RECOVERY_WARRANTS_TESTING','scope':'Existing selected-image delivery only; not second-hop retrieval or default promotion.'}
 write(O/'cases.json',out);write(O/'summary.json',summary);write(O/'offline_packaging.json',replays);write(O/'input_hashes.json',inputs);print(json.dumps(summary))
if __name__=='__main__':main()
