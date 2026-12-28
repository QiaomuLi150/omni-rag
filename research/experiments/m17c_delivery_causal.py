"""Exactly two frozen cases, four primary reader calls; packaging only."""
import os,json,sys,time,hashlib,subprocess,dataclasses,base64
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R))
from research.experiments.m17a_diagnostic_audit import EVAL,read,rows,filehash,digest,write
from research.experiments.m17b_contract_parity import CaptureProvider,controller,evidence,environment,signature,MODEL,REVISION,CODE
from research.experiments.m16r_gold_reader_packaging_validation import evidence_citations,safe_reader_metadata,evidence_hashes
from src.gateway.production_controller import ProductionRoute,release_public_answer
from src.gateway.dispatch_fence import DispatchLedger
import os
from src.gateway.citations import declines_to_answer
D=EVAL/'m17c_delivery_causal';O=R/'docs/sdd/omni/m17_c_delivery_causal'
IDS=['3e2e6a30c7b58aed04ff43920fd5f3b1','3e68eacbb58685bb5c82ac7e551bb8f7']
SNAP = Path(os.environ.get("OMNIRAG_QWEN35_SNAPSHOT", str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots" / REVISION)))

def private(path,value):
 from research.experiments.m17b_contract_offline import write as w
 w(path,value,True)

def invoke(f,arm,p):
 environment('legacy');os.environ['MMR_M16O_NATIVE_EVIDENCE_PACKAGING']='0' if arm=='A' else '1'
 ev=evidence(f);c=controller(p,256);ledger=DispatchLedger('m17c_causal_'+f['case_id']+'_'+arm,total_budget=1,deadline_at=time.monotonic()+120);observed={};start=time.perf_counter()
 internal,meta=c._generate_answer(f['question'],ProductionRoute.QWEN_IMAGE,ev,120,dispatch_ledger=ledger,execution_observation=observed)
 supported,citations,reason,cleaned=c._verify_answer(internal,evidence_citations(ev),ev)
 released=supported and not (c.honor_model_abstention and declines_to_answer(cleaned))
 public=release_public_answer(cleaned,meta.get('typed_contract')or{},meta.get('_canonical_answer_for_release')) if released else ''
 return {'case_id':f['case_id'],'arm':arm,'public_answer':public,'abstained':not released,'citation_reason':reason,'verified_citations':[x.candidate_id for x in citations],'execution':observed,'reader':safe_reader_metadata(meta,ledger),'selected':evidence_hashes(ev),'ledger':ledger.snapshot(),'boundary_ms':1000*(time.perf_counter()-start)}

def prepare():
 assert not (D/'plan.json').exists(),'Frozen plan already exists'
 from transformers import AutoProcessor
 from PIL import Image
 processor=AutoProcessor.from_pretrained(str(SNAP),local_files_only=True,trust_remote_code=False)
 cases={r['case_id']:r for r in read(R/'docs/sdd/omni/m17_c/case_scores.json')};manifest={r['item_id']:r for r in rows(EVAL/'m16s/frozen_v1/corpus_manifest.jsonl')};requests={r['case_id']:r for r in read(EVAL/'m17c/live_plan.json')['requests']};fixtures=[];expected={};fits={};asset_hashes={};historical={};attachments=0
 for cid in IDS:
  old=cases[cid];resp=EVAL/'m17c/responses'/f"{old['id']}.json";raw=read(resp);raw=raw.get('details')or raw;n=raw.get('native',raw);t=n.get('metrics',n.get('telemetry',{}));ex=t['reader_execution'];order=ex['selected_evidence_ids'];byid={x.get('candidate_id')or x['evidence_id']:x for x in n['evidence']};ev=[dict(byid[s]) for s in order]
  assert len(ev)==5
  for e in ev:
   m=manifest[e['candidate_id']]
   if m.get('image_path'):
    p=Path(m['image_path']).resolve(strict=True);assert p.is_relative_to((EVAL/'m16s/frozen_v1/images').resolve());assert filehash(p)==m['source_hash_sha256'];e['image_path']=str(p);asset_hashes[str(p)]=filehash(p)
  f={'case_id':cid,'family':'image_text','question':requests[cid]['body']['query'],'evidence':ev};fixtures.append(f);pair={}
  historical[cid]={'response_sha256':filehash(resp),'native_ids':old['native_image_ids'],'prompt_sha256':ex['dispatches'][0]['prompt_sha256'],'original_public_answer':old['answer']}
  for arm in ['A','B']:
   p=CaptureProvider();result=invoke(f,arm,p);assert len(p.payloads)==1;payload=p.payloads[0];sig=signature(payload);key=cid+'_'+arm;pair[arm]=sig
   prompt=payload['messages'][0]['content'][-1]['text'];raw_prompt_sha=hashlib.sha256(prompt.encode()).hexdigest()
   assert raw_prompt_sha==historical[cid]['prompt_sha256'],'Historical prompt changed; fail closed'
   paths=[e['image_path'] for e in ev if e.get('image_path')][:1 if arm=='A' else 5]
   assert sig['image_sha256']==[filehash(x) for x in paths]
   if arm=='A':assert [e['candidate_id'] for e in ev if e.get('image_path')][:1]==old['native_image_ids']
   messages=[{'role':'user','content':[{'type':'image','image':str(p)} for p in paths]+[{'type':'text','text':prompt}]}]
   encoded=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',enable_thinking=False)
   token_count=int(encoded['input_ids'].shape[-1]);assert token_count+payload['max_tokens']<=16384,'Context does not fit unchanged reader'
   fits[key]={'processor_input_tokens':token_count,'generation_ceiling':payload['max_tokens'],'total':token_count+payload['max_tokens'],'context_limit':16384,'image_grid_thw':encoded['image_grid_thw'].tolist(),'processor_revision':REVISION,'enable_thinking':False}
   expected[key]=sig;attachments+=len(paths);private(D/'payloads'/f'{key}.json',payload)
  for k in ['prompt_sha256','max_tokens','temperature','model','structured']:assert pair['A'][k]==pair['B'][k]
 assert attachments==9
 plan={'base_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),'runner_sha256':filehash(__file__),'model':MODEL,'revision':REVISION,'code_sha256':{p:filehash(R/p) for p in CODE},'image_hashes':asset_hashes,'expected':expected,'context_fit':fits,'historical':historical,'physical_post_ceiling':4,'native_attachment_ceiling':9,'max_images_per_request':5,'concurrency':1,'request_deadline_s':120,'workload_deadline_s':600,'repairs_retries_resends':0}
 private(D/'fixtures.json',fixtures);plan['fixture_sha256']=filehash(D/'fixtures.json');private(D/'plan.json',plan);write(O/'plan.json',plan);print(json.dumps({'frozen_payloads':4,'images':attachments,'context_fit':fits}))

class Provider(CaptureProvider):
 def __init__(self,key,plan):super().__init__();self.key=key;self.plan=plan;self.posts=0;self.body=None;self.elapsed=None
 def _post_with_retry(self,url,payload,request_id,timeout=None):
  import requests
  assert self.posts==0 and signature(payload)==self.plan['expected'][self.key]
  assert digest(payload)==digest(read(D/'payloads'/f'{self.key}.json'))
  assert url=='http://127.0.0.1:1/v1/chat/completions' # Capture base URL; forward only to pinned reader.
  self.posts+=1;private(D/'wire'/f'{self.key}_intent.json',{'payload_signature':signature(payload),'request_id':request_id,'forward_started':True})
  start=time.perf_counter();r=requests.post('http://127.0.0.1:8003/v1/chat/completions',json=payload,headers={'X-Request-ID':request_id},timeout=120,allow_redirects=False);self.elapsed=1000*(time.perf_counter()-start);self.body=r.json();private(D/'wire'/f'{self.key}_response.json',{'http':r.status_code,'body':self.body,'elapsed_ms':self.elapsed});assert r.status_code==200
  return r

def run():
 import httpx
 plan=read(D/'plan.json');assert plan['runner_sha256']==filehash(__file__);assert not (D/'started.json').exists(),'Consumed allocation: never resend'
 assert all(filehash(R/p)==h for p,h in plan['code_sha256'].items());assert all(filehash(p)==h for p,h in plan['image_hashes'].items());assert filehash(D/'fixtures.json')==plan['fixture_sha256']
 with httpx.Client(timeout=10) as c:
  h=c.get('http://127.0.0.1:8003/health');h.raise_for_status();m=c.get('http://127.0.0.1:8003/v1/models');m.raise_for_status();models=m.json()
  assert any(x['id']==MODEL and Path(x.get('root','')).name==REVISION and x['max_model_len']==16384 for x in models['data'])
 write(O/'runtime_before.json',{'head':plan['base_head'],'models':models,'health':h.status_code,'runner_sha256':filehash(__file__)})
 private(D/'started.json',{'plan_sha256':filehash(D/'plan.json'),'no_resends':True});start=time.monotonic();results=[]
 for i,f in enumerate(read(D/'fixtures.json')):
  for arm in (['A','B'] if i==0 else ['B','A']):
   assert time.monotonic()-start<600;key=f['case_id']+'_'+arm;path=D/'cases'/f'{key}.json';assert not path.exists()
   private(path,{'state':'started','key':key});provider=Provider(key,plan)
   try:
    result=invoke(f,arm,provider);result.update(state='completed',physical_posts=provider.posts,provider_response=provider.body,provider_elapsed_ms=provider.elapsed);assert provider.posts==result['ledger']['physical_dispatch_count']==1;private(path,result);results.append(result)
   except BaseException as exc:
    private(path,{'state':'failed','key':key,'error':type(exc).__name__+': '+str(exc),'physical_posts':provider.posts,'provider_response':provider.body,'provider_elapsed_ms':provider.elapsed});raise
   print(json.dumps({'case_id':f['case_id'],'arm':arm,'physical_posts':provider.posts,'answer':result['public_answer'],'provider_ms':provider.elapsed}),flush=True)
 write(O/'accounting.json',{'physical_qwen_posts':sum(r['physical_posts'] for r in results),'image_attachments':9,'other_provider_calls':0,'repairs_retries_resends':0,'calls_completed':len(results)})
if __name__=='__main__':prepare() if sys.argv[1]=='prepare' else run()
