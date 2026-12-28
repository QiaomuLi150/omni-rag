"""Offline scoring/preservation for the consumed four-call delivery diagnostic."""
import json,sys,hashlib,subprocess,statistics,math,shutil,xml.etree.ElementTree as ET
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R))
from research.experiments.m17c_delivery_causal import D,O,IDS
from research.experiments.m17a_diagnostic_audit import read,rows,filehash,write
from research.experiments.m16k_forensics import official_list_em,official_list_f1
from research.experiments.omni_m15_i_b import _strip_known_citations

def main():
 p=read(D/'plan.json');fixtures=read(D/'fixtures.json');gold={r['qid']:r for r in rows(D.parent/'m16s/frozen_v1/frozen_evaluator.jsonl')};adjud={r['case_id']:r for r in read(R/'docs/sdd/omni/m17_c_adjudication/cases.json')};records=[]
 assert len(list((D/'cases').glob('*.json')))==4
 for f in fixtures:
  target=next(s['id'] for s in adjud[f['case_id']]['required_sources'] if s['image_path'])
  for arm in ['A','B']:
   key=f['case_id']+'_'+arm;r=read(D/'cases'/f'{key}.json');intent=read(D/'wire'/f'{key}_intent.json');resp=read(D/'wire'/f'{key}_response.json')
   assert r['state']=='completed' and r['physical_posts']==r['ledger']['physical_dispatch_count']==1
   assert resp['http']==200 and intent['payload_signature']==p['expected'][key]
   assert resp['body']['usage']['prompt_tokens']==p['context_fit'][key]['processor_input_tokens']
   assert resp['body']['model']==p['model']
   assert resp['body']==r['provider_response'];native=r['execution']['native_evidence_packaging']['candidate_ids'];expected_images=p['expected'][key]['image_sha256']
   assert len(native)==len(expected_images)
   assert (target in native)==(arm=='B')
   answers=[str(x['answer']) for x in gold[f['case_id']]['answers']];a=r['public_answer'];clean=_strip_known_citations(a,r['verified_citations']);usage=r['provider_response']['usage']
   rec={'case_id':f['case_id'],'arm':arm,'public_answer':a,'original_historical_answer':p['historical'][f['case_id']]['original_public_answer'],
        'native_ids':native,'image_sha256':expected_images,'payload_sha256':p['expected'][key]['payload_sha256'],'prompt_sha256':p['expected'][key]['prompt_sha256'],
        'target_image_id':target,'target_at_provider_boundary':target in native,'verified_citation_ids':r['verified_citations'],'target_cited':target in r['verified_citations'],
        'raw_em':official_list_em([a],answers),'raw_f1':official_list_f1([a],answers),'citation_stripped_em':official_list_em([clean],answers),'citation_stripped_f1':official_list_f1([clean],answers),
        'usage':usage,'provider_ms':r['provider_elapsed_ms'],'reader_boundary_ms':r['boundary_ms'],'physical_posts':1,'citation_reason':r['citation_reason'],
        'internal_image_use':'UNVERIFIED','effective_generation_ceiling':p['expected'][key]['max_tokens'],'temperature':p['expected'][key]['temperature']}
   if f['case_id']==IDS[0]:
    rec['factual_review']='Wrong for annotated target; consistent with dispatched visor distractor.' if arm=='A' else 'Headband answer is source-consistent with restored target portrait; exact target citation is present. Internal visual use remains UNVERIFIED.'
   else:
    rec['factual_review']='Wrong target-photo count; consistent with the different dispatched harbor photo.' if arm=='A' else 'One-boat answer agrees with target/gold, but image citation names distractor 97ca..., not target 74ee.... The target is indeed the second dispatched image, but the citation names the first distractor. This is an observed source-attribution defect/new unsupported image association, not proven grounded recovery.'
   records.append(rec)
 for cid in IDS:
  a,b=[r for r in records if r['case_id']==cid]
  assert a['prompt_sha256']==b['prompt_sha256'] and a['effective_generation_ceiling']==b['effective_generation_ceiling'] and a['temperature']==b['temperature']
 assert sum(r['physical_posts'] for r in records)==4 and sum(len(r['native_ids']) for r in records)==9
 assert all(filehash(R/f)==h for f,h in p['code_sha256'].items()) and filehash(R/'research/experiments/m17c_delivery_causal.py')==p['runner_sha256']
 historical=[]
 for folder in ['m17_a','m17_b','m17_c']:
  inv=read(R/'docs/sdd/omni'/folder/'external_inventory.json');assert all(filehash(Path(inv['root'])/x['path'])==x['sha256'] for x in inv['files']);historical.append({'archive':folder,'external_files':len(inv['files']),'mismatches':0})
 archive=R/'docs/sdd/omni/m17_c_adjudication';names=subprocess.check_output(['git','ls-tree','-r','--name-only',p['base_head'],str(archive.relative_to(R))],cwd=R,text=True).splitlines()
 assert all(hashlib.sha256(subprocess.check_output(['git','show',p['base_head']+':'+n],cwd=R)).hexdigest()==filehash(R/n) for n in names)
 shutil.copyfile('/tmp/m17c_delivery_causal_cpu.xml',O/'cpu.xml');suites=list(ET.parse(O/'cpu.xml').getroot().iter('testsuite'));cpu={k:sum(int(s.get(k,0)) for s in suites) for k in ['tests','failures','errors','skipped']}
 summary={'decision':'PARTIAL_RECOVERY','physical_qwen_posts':4,'images':9,'headwear_source_consistent_recovery':True,'boat_answer_agreement':True,'boat_source_attribution_defect':True,'internal_image_use':'UNVERIFIED','other_model_retrieval_calls':0,'repairs_retries_resends':0,'cpu':cpu,'historical_preservation':historical,'historical_adjudication_files_unchanged':len(names)}
 write(O/'results.json',records);write(O/'summary.json',summary)
 lines=['# M17-C final addendum — Native evidence delivery causal check','',f"Execution base: `{p['base_head']}`. **Decision: PARTIAL_RECOVERY.** Exactly four intended primary Qwen generations completed; no further calls were run.",'',
 'Cap-5 restored both previously omitted, already-selected target images. Headwear changed from visor to headband with the correct target-image citation. Boat count changed from none to one, but the answer cites the distractor image while referring to the second image. The latter is benchmark-answer agreement with an observed attribution defect, not full source-grounded recovery. No default promotion or generalizable accuracy gain is justified.','',
 '## Frozen design and integrity','',
 'Exactly the two consumed cases were used. Arm A retained legacy single-image packaging; Arm B enabled the existing M16-O cap-5 packager. Question, original five selected blocks, ordering, text/table content, metadata, legacy prompts/release, model revision and effective settings were unchanged. Public-response image paths were resolved for all selected images from the authenticated existing manifest; no gold-selected source was inserted.','',
 'The pinned reader was `Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, context 16,384. Both arms used temperature 0 and effective max_tokens **146**. The full prompt hashes match across arms and the historical raw prompt hashes. All four actual provider-bound payload signatures matched their frozen private payloads before dispatch. Source/image identities and order are in [results](m17_c_delivery_causal/results.json), with full expected payload hashes in [plan](m17_c_delivery_causal/plan.json).','',
 'Local CPU preprocessing/tokenization used the pinned snapshot’s `AutoProcessor`, existing image settings and `enable_thinking=false`, without loading model weights. Input-plus-generation budgets were 1,599/3,132 tokens for headwear A/B and 1,793/2,863 for boats A/B, all below 16,384. The measured provider input-token counts matched the CPU preflight counts in all four calls. Existing processor resizing remained unchanged; no custom resizing, truncation, source selection, prompt adjustment or serving change was introduced to obtain fit. Existing per-request image constraints were respected: 1/4 and 1/3 images, **nine attachments total**.','',
 'Execution order was headwear A→B, then boats B→A, concurrency one, request deadline 120 seconds, workload deadline 600 seconds. Each request had one ledger-authorized generation and a one-POST transport guard, redirects/retries/resends disabled. Other shared model/retrieval service ports were blocked. All four provider responses were HTTP 200 and completed public release. No repairs were attempted or sent.','',
 'The first launch attempt was not executed because automatic approval review encountered a usage-limit failure; the user requested continuation, and the identical frozen command later passed review. No payloads or inference ceilings changed, and the durable allocation had not started before that successful launch.','',
 '## Paired answers, official scores and cost','',
 '| Case / arm | Target at provider boundary | Raw EM / F1 | Citation-stripped EM / F1 | Provider ms | Input / output tokens |','|---|---|---|---|---|---|']
 for r in records:
  u=r['usage'];lines.append(f"| {r['case_id']} / {r['arm']} | {r['target_at_provider_boundary']} | {r['raw_em']:g} / {r['raw_f1']:.2f} | {r['citation_stripped_em']:g} / {r['citation_stripped_f1']:.2f} | {r['provider_ms']:.2f} | {u['prompt_tokens']} / {u['completion_tokens']} |")
 lines += ['',
 'Official scoring uses unchanged MultiModalQA list EM/F1 wrappers on the actual public string, with only known returned citation handles removed for the separate stripped boundary. No canonical short answer, synonym credit or benchmark label was manufactured. Both B answer values agree with the expected content, but whole legacy prose remains an official exact-match failure. Historical answers and official scores were not overwritten.','',
 '## Factual and attribution review','',
 'Headwear target `image:c59a9435d6c2a4b2b995cb7568334af2` shows a flat black/white headband. The A distractor `image:f97313ecf8da674669a5d0f21738c9a3` shows a white visor. B explicitly answers headband and cites the target portrait. This is source-consistent observed recovery at the answer/citation boundary; **which pixels the model internally used remains UNVERIFIED**.','',
 'Boat target `image:74ee114f86c8e57d286979c397367047` shows one prominent foreground boat. A sends/cites `image:97ca0f1ebe31c7319a2e65be2fc4aab0`, a different harbor view, and answers none. B sends all three selected images, including the target, and answers one. However, B correctly calls it the second image, which is the target in the frozen order, but attaches the citation for the first/distractor image. The count is source-consistent with the added target, but the released citation does not establish that association. This is a new observable unsupported image association; internal target use is UNVERIFIED.','',
 'All released citation IDs are structurally authorized. Authorization is not claim entailment: the boat B result demonstrates the distinction. There was no new wrong headwear/count value, invalid release or operational failure; nevertheless the new attribution defect prevents DELIVERY_RECOVERY_OBSERVED. We choose PARTIAL_RECOVERY for one cleanly source-consistent answer/citation improvement plus unresolved/incorrect attribution in the other case, and explicitly flag that regression in source association. It is not hidden by a positive benchmark-content score.','',
 'This is a single observation per arm per consumed case. No repeated runs, representative acceptance, unrelated optimization or follow-up verifier was executed. Prior source-image inspection was by Codex, not an independent human panel; ambiguous visual inferences and provider-internal attention are not certified.','',
 '## Exact outputs and physical identities','']
 for r in records:
  lines += [f"### {r['case_id']} — Arm {r['arm']}",'','Exact public answer:','```json',json.dumps(r['public_answer'],ensure_ascii=False),'```','',f"Payload SHA-256: `{r['payload_sha256']}`. Prompt SHA-256: `{r['prompt_sha256']}`.",'',f"Native source IDs in order: `{json.dumps(r['native_ids'])}`.",f"Native image byte hashes in order: `{json.dumps(r['image_sha256'])}`.",f"Released citation IDs: `{json.dumps(r['verified_citation_ids'])}`.",'',r['factual_review'],'',f"Measured reader replay boundary: {r['reader_boundary_ms']:.2f} ms; physical provider calls: 1. Provider usage: `{json.dumps(r['usage'])}`.",'']
 lines += ['## Descriptive latency and limits','']
 for arm in ['A','B']:
  v=sorted(r['provider_ms'] for r in records if r['arm']==arm);lines.append(f"- Arm {arm}, n=2: provider P50 {statistics.median(v):.2f} ms; nearest-rank P95 {max(v):.2f} ms. These are descriptive sample statistics, not a tail-latency estimate or production SLA.")
 totals={arm:{k:sum(r['usage'][k] for r in records if r['arm']==arm) for k in ['prompt_tokens','completion_tokens']} for arm in ['A','B']}
 lines += ['',f"Token totals by arm: `{json.dumps(totals)}`. More images raised measured input token cost; no general latency conclusion follows from two cases or shared-service conditions.",'',
 f"Focused CPU regressions: **{cpu['tests']} passed, {cpu['failures']} failed, {cpu['errors']} errors, {cpu['skipped']} skipped**. Shared endpoints were blocked for tests/preparation. Historical archives and production hashes were verified unchanged; [summary](m17_c_delivery_causal/summary.json) records preservation. Raw payloads/response bodies remain external under `evaluation-data/m17c_delivery_causal/`, hashed in [external inventory](m17_c_delivery_causal/external_inventory.json). No raw media is committed.",'',
 '**Final accounting: four Qwen primary calls, nine image attachments, zero embedding/reranker/MiniCPM/retrieval calls, zero repairs/retries/resends.** Production defaults and shared processes were unchanged. Stop here; no independent acceptance or next optimization has begun.']
 (R/'docs/sdd/omni/M17_C_NATIVE_DELIVERY_CAUSAL_CHECK.md').write_text('\n'.join(lines).rstrip()+'\n')
 write(O/'external_inventory.json',{'root':str(D),'files':[{'path':str(f.relative_to(D)),'bytes':f.stat().st_size,'sha256':filehash(f)} for f in sorted(D.rglob('*')) if f.is_file()]})
 print(json.dumps(summary))
if __name__=='__main__':main()
