"""Reconcile immutable wire records, stage budgets, CPU checks and historical hashes.

Offline only. Does not replay requests or contact any model/service.
"""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.post_m16_operational_acceptance import write,sha
from bench import omni_smoke as sm
from research.experiments.m16g_score_videoqa import _answer_grade
DATA = eval_data_root(REPO) / 'post_m16_request_budget'
OUT=REPO/'docs/sdd/omni/post_m16_request_budget'


def main():
    rows=[];physical=[];segments=[]
    transcription_gold=json.loads((DATA/'transcription_gold_evaluator_only.json').read_text())
    video_gold=json.loads((eval_data_root(REPO)/'m16g/evaluator_manifest_available.json').read_text())
    video=next(r for r in video_gold['sources'] if r['video_id']=='2574374895' and r['qid']=='8')
    for folder in ['', 'final_confirmation']:
        data=DATA/folder;out=OUT/folder
        records=json.loads((out/'live_results.json').read_text())
        proxy=json.loads((out/'proxies/minicpmo.json').read_text())
        assert proxy['refused_over_cap']==0
        wire=[r for r in json.loads((out/'wire/minicpmo.json').read_text()) if r['method']=='POST']
        assert all(r['http']==200 for r in wire)
        assert sum(r['actual_provider_calls'] for r in records)==len(wire)
        for record in records:
            budget=record['budget']
            attempts=[s for s in budget['stages'] if s['attempted']]
            calls=[r for r in wire if r['case']==record['id']]
            assert len(attempts)==len(calls)==budget['attempted']
            assert sorted(s['request_sha256'] for s in attempts)==sorted(r['request_sha256'] for r in calls)
            assert budget['outstanding_reserved']==budget['workload']['reserved']==0
            if 'insufficient' in record['id']:
                assert record['http']==502 and not calls and budget['denied']==3 and budget['cancelled_reservations']==1
            else:
                assert record['http']==200 and budget['completed']==len(calls)
            row=dict(record)
            if 'audio' in record['id']:
                row['task_score']=sm.score_answer({'dataset_name':'Clotho','ground_truth':['yes']},record['answer'])
            elif 'transcription' in record['id']:
                row['task_score']=sm.score_answer(transcription_gold,record['answer'])
            elif record['id']=='budget_video_canary':
                row['task_score']=_answer_grade(record['answer'],video['options'],int(video['gold_answer_index']))
                row['strict_option_text_em']=float(video['gold_answer'].casefold() in sm.strip_citation_tags(record['answer']).casefold())
                row['semantic_grade']='UNRESOLVED; no semantic error label is inferred from strict option mismatch'
            rows.append(row)
        physical+=wire
        segments.append({'segment':folder or 'initial','forwarded':len(wire),'limit':proxy['caps']['POST'],'proxy_refusals':proxy['refused_over_cap']})
    assert len(physical)==7 and len(physical)<=8
    assert len({r['id'] for r in rows})==6
    assert segments[0]['forwarded']==6 and segments[1]['limit']==2 and segments[1]['forwarded']==1
    suites=ET.parse(DATA/'strict_cpu.xml').getroot().findall('testsuite')
    regression={k:sum(int(s.get(k,0)) for s in suites) for k in ['tests','failures','errors','skipped']}
    assert regression==dict(tests=381,failures=0,errors=0,skipped=0)
    cases=list(ET.parse(DATA/'strict_cpu.xml').getroot().iter('testcase'))
    by_module={}
    for c in cases:by_module[c.get('classname')]=by_module.get(c.get('classname'),0)+1
    # Preserve the original budgeting-failure artifacts and all historical evaluations.
    old=json.loads((REPO/'docs/sdd/omni/post_m16_recovery/artifact_inventory.json').read_text())
    bad=[r['path'] for r in old if not Path(r['path']).is_file() or sha(r['path'])!=r['sha256']]
    assert not bad,bad
    write(OUT/'historical_integrity.json',{'checked':len(old),'mismatches':bad})
    plan=json.loads((OUT/'plan.json').read_text())
    write(OUT/'final_code_integrity.json',{'final_production_sha256':{p:sha(REPO/p) for p in list(plan['code_hashes'])+['src/gateway/reader_accounting.py']},
        'configuration_sha256':{p:sha(REPO/p) for p in ['config/runtime.env','config/model_services.yaml','deploy/minicpmo45/server.py','deploy/minicpmo45/start.sh']},
        'initial_live_plan_sha256':sha(OUT/'plan.json'),'final_confirmation_plan_sha256':sha(OUT/'final_confirmation/plan.json')})
    write(OUT/'regression_summary.json',{'result':regression,'new_tests':by_module.get('tests.test_request_wide_minicpm_budget'),
        'by_module':by_module,
        'python': str(python_bin()),
        'argv':['-m','pytest','-q']+sorted({'tests/'+name.split('.')[1]+'.py' for name in by_module}),
        'seconds':sum(float(s.get('time',0)) for s in suites),'shared_ports_blocked':[6333,6334,8000,8001,8002,8003,8004],
        'guard':'docs/sdd/omni/m16_final/offline_guard/sitecustomize.py','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','CUDA_VISIBLE_DEVICES':''})
    write(OUT/'reconciled_results.json',rows)
    write(OUT/'acceptance_summary.json',{'decision':'PASS — REQUEST_BUDGET_VALIDATED','scope':'Process-local stage/workload budgeting for supported native/ASR workflows; no distributed or provider-side guarantee',
        'workload_requests':len(rows),'physical_mini_generations':7,'absolute_authorized_ceiling':8,
        'segments':segments,'quota_accounting':'First segment actually spent 6; final segment was allocated only the remaining 2. Limits must not be added as independent allowances.',
        'external_proxy_refusals':0,'pre_dispatch_failure_controls':2,
        'planned_stages':sum(r['budget']['planned'] for r in rows),'accepted_reservations':sum(r['budget']['reserved'] for r in rows),
        'cancelled_unsent_reservations':sum(r['budget']['cancelled_reservations'] for r in rows),'denied_stages':sum(r['budget']['denied'] for r in rows),
        'completed':7,'failed_provider_calls':0,'tokens':'UNAVAILABLE from all seven MiniCPM generation responses; existing gateway estimates are not measured totals',
        'regression':regression,'native_joint_reasoning':'NOT_VALIDATED; video is native frames plus separately generated ASR text',
        'multichannel_observer_reservations':'CPU validated; no fresh live source-bound/multi-channel or joint inference claim'})
    inventory=[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for root in [DATA,OUT] for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifact_inventory.json']
    write(OUT/'artifact_inventory.json',inventory)
    print(json.dumps({'physical_calls':7,'proxy_refusals':0,'regression':regression,'historical_artifacts_verified':len(old),'stage_payload_hashes_verified':7},indent=2))


if __name__=='__main__':main()
