"""Continue unattempted frozen M17-B requests; retain failed primary receipts."""
import json
import os
from pathlib import Path
import sys
import time

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.m17b_contract_parity import DATA,OUT,read,write,filehash,LiveProvider,invoke,check_pair,ARMS,MODEL,REVISION
from src.gateway.dispatch_fence import DispatchFenceError


def bounded_release_failure(exc,provider):
    return (isinstance(exc,DispatchFenceError) and exc.code=='REQUEST_BUDGET_EXHAUSTED' and provider.posts==1
            and bool(provider.response) and provider.response['choices'][0]['finish_reason']=='length')


def prepare():
    assert not (DATA/'continuation_plan.json').exists()
    plan=read(DATA/'plan.json');fixtures=read(DATA/'fixtures.json')
    existing={p.name:filehash(p) for p in (DATA/'cases').glob('*.json')}
    missing=[f['case_id']+'_'+a for f in fixtures for a in ARMS if f['case_id']+'_'+a+'.json' not in existing]
    assert len(existing)==56 and len(missing)==64
    p={'original_plan_sha256':filehash(DATA/'plan.json'),'original_runner_sha256':plan['runner_sha256'],
       'continuation_sha256':filehash(__file__),'existing_receipts_sha256':existing,'unattempted_requests':missing,
       'maximum_new_posts':len(missing),'total_intended_posts':120,'retries':0,'resends':0,
       'reason':'One primary legacy completion reached the unchanged token cap. Its attempted completion_length_repair was blocked by the unchanged one-generation fence. Preserve it as a release failure; never salvage or resend it.',
       'no_contract_or_generation_setting_change':True}
    write(DATA/'continuation_plan.json',p,True);write(OUT/'continuation_plan.json',p)


def run():
    import httpx
    cp=read(DATA/'continuation_plan.json');plan=read(DATA/'plan.json');fixtures=read(DATA/'fixtures.json')
    assert not (DATA/'continuation_started.json').exists(),'Never resend a continuation'
    assert cp['continuation_sha256']==filehash(__file__)
    assert cp['original_plan_sha256']==filehash(DATA/'plan.json')
    assert plan['runner_sha256']==filehash(REPO/'research/experiments/m17b_contract_parity.py')
    assert all(filehash(DATA/'cases'/p)==h for p,h in cp['existing_receipts_sha256'].items())
    assert all(filehash(REPO/p)==h for p,h in plan['code_sha256'].items())
    assert all(filehash(p)==h for p,h in plan['authorized_images'].items())
    with httpx.Client(timeout=10) as c:
        r=c.get('http://127.0.0.1:8003/v1/models');r.raise_for_status();d=r.json()
        assert any(m['id']==MODEL and Path(m.get('root','')).name==REVISION for m in d['data'])
    write(OUT/'continuation_runtime.json',{'pid':os.getpid(),'models':d,'tool_sha256':filehash(__file__),'original_code_sha256':plan['code_sha256']})
    write(DATA/'continuation_started.json',{'no_resends':True,'plan_sha256':filehash(DATA/'continuation_plan.json')},True)
    posts=0;t0=time.monotonic()
    for index,f in enumerate(fixtures):
        order=ARMS if index%2==0 else list(reversed(ARMS))
        for arm in order:
            key=f['case_id']+'_'+arm;path=DATA/'cases'/f'{key}.json'
            if path.exists():continue
            assert key in cp['unattempted_requests'] and posts<cp['maximum_new_posts']
            assert time.monotonic()-t0<plan['workload_deadline_s']
            write(path,{'state':'started','case_id':f['case_id'],'arm':arm,'continuation':True},True)
            provider=LiveProvider(f,arm,plan)
            try:
                record=invoke(f,arm,provider,plan['generation_ceiling_per_case'][f['case_id']])
                record.update(state='completed',wire=provider.wire,physical_posts=provider.posts,provider_response=provider.response)
                assert provider.posts==record['ledger']['physical_dispatch_count']==1
                write(path,record,True)
            except BaseException as exc:
                write(path,{'state':'unresolved','case_id':f['case_id'],'arm':arm,'error':type(exc).__name__+': '+str(exc),
                            'physical_posts':provider.posts,'wire':provider.wire},True)
                if not bounded_release_failure(exc,provider):raise
            posts+=provider.posts
        records=[read(DATA/'cases'/f"{f['case_id']}_{a}.json") for a in ARMS]
        check_pair(records[0]['wire'],records[1]['wire'])
        print(json.dumps({'pair_index':index+1,'family':f['family'],'new_posts':posts}),flush=True)
    assert posts==64 and len(list((DATA/'cases').glob('*.json')))==120
    write(OUT/'continuation_accounting.json',{'new_posts':posts,'old_posts':56,'total_posts':120,'resends':0,
         'existing_receipts_preserved':all(filehash(DATA/'cases'/p)==h for p,h in cp['existing_receipts_sha256'].items())})


if __name__=='__main__':prepare() if sys.argv[1]=='prepare' else run()
