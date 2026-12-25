"""Offline smoke/regression reconciliation. Never starts services or inference."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import hashlib
import argparse
import json
import math
import sys
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
BASE=REPO/'docs/sdd/omni/m16z'
EXTERNAL = eval_data_root(REPO) / 'm16z'


def write(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def regression(path):
    root=ET.parse(path).getroot();cases=root.findall('.//testcase')
    errors=sum(c.find('error') is not None for c in cases)
    failures=sum(c.find('failure') is not None for c in cases)
    skipped=[c.find('skipped') for c in cases if c.find('skipped') is not None]
    xfail=sum(s.get('type')=='pytest.xfail' for s in skipped)
    return {'passed':len(cases)-errors-failures-len(skipped),'failed':failures,'errors':errors,
            'skipped':len(skipped)-xfail,'xfailed':xfail,'testcases':len(cases),
            'seconds':sum(float(s.get('time','0')) for s in root.findall('testsuite')),
            'skip_cases':[{'class':c.get('classname'),'name':c.get('name'),
                           'reason':c.find('skipped').get('message')} for c in cases if c.find('skipped') is not None],
            'failure_cases':[{'class':c.get('classname'),'name':c.get('name')}
                             for c in cases if c.find('failure') is not None or c.find('error') is not None],
            'xml_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def main(full_complete=False):
    from src.gateway.native_media_integrity import verify_wire
    rows=[];wires={'reader':[],'reranker':[]}
    cpu_files=['m16z_focused.xml','m16z_final_milestones.xml','m16z_replay_and_integrity.xml']
    if full_complete:cpu_files+=['m16z_full_cpu.xml','m16z_final_full_cpu.xml']
    (EXTERNAL/'cpu').mkdir(parents=True,exist_ok=True)
    for name in cpu_files:
        source=Path('/tmp')/name
        if source.exists():shutil.copyfile(source,EXTERNAL/'cpu'/name)
    for suffix in [Path('.'),Path('confirmation')]:
        folder=BASE/suffix;gate=json.loads((EXTERNAL/suffix/'preflight.json').read_text())
        phase=json.loads((folder/'smoke.json').read_text())
        assert len(phase)==4
        phase_wires={k:json.loads((folder/'wire'/f'{k}.json').read_text()) for k in wires}
        for row_index,row in enumerate(phase):
            assert row['state']=='completed' and row['http_status']==200
            assert row['usage']['model_calls']==row['inference_dispatches']['physical_dispatch_count']==1
            for stage in wires:
                wire=phase_wires[stage][row_index]
                assert wire['status']==200 and wire['state']=='completed'
                assert verify_wire(row['checks'][stage]['candidate_ids'],wire,gate)==row['checks'][stage]
            assert row['reader_execution']['provider_call_count_exact']
        rows+=phase
        for k in wires:wires[k]+=phase_wires[k]
    def percentile(values,p):return sorted(values)[math.ceil(len(values)*p)-1]
    baseline={r['request_id']:r for r in rows[:4]}
    confirmation={r['request_id']:r for r in rows[4:]}
    invariance={q:{
        'same_selection':baseline[q]['selected_ids']==confirmation[q]['selected_ids'],
        'same_prompt_sha256':baseline[q]['reader_execution']['dispatches'][0]['prompt_sha256']==confirmation[q]['reader_execution']['dispatches'][0]['prompt_sha256'],
        'same_reader_fingerprint':baseline[q]['reader_execution']['dispatches'][0]['reader_input_fingerprint']==confirmation[q]['reader_execution']['dispatches'][0]['reader_input_fingerprint']}
        for q in baseline}
    result={'requests':len(rows),'distinct_questions':len({r['request_id'] for r in rows}),
            'application_statuses':[r['application_status'] for r in rows],
            'provider_calls':{k:len(v) for k,v in wires.items()},
            'native_attachments':{k:sum(len(r['images']) for r in v) for k,v in wires.items()},
            'reader_tokens':{k:sum(r['usage'][k] for r in rows) for k in ['input_tokens','output_tokens']},
            'gateway_latency_ms':{k:percentile([r['elapsed_ms'] for r in rows],p) for k,p in [('p50',.5),('p95',.95)]},
            'provider_consumption':'UNOBSERVABLE','query_embedding_http_count':None,
            'runtime_guard_invariance':invariance,
            'final_focused':regression('/tmp/m16z_focused.xml'),
            'final_m12_m16':regression('/tmp/m16z_final_milestones.xml')}
    replay=Path('/tmp/m16z_replay_and_integrity.xml')
    if replay.exists():result['post_compatibility_fix']=regression(replay)
    if full_complete:
        result['initial_full_repository_cpu']=regression('/tmp/m16z_full_cpu.xml')
        result['full_repository_cpu']=regression('/tmp/m16z_final_full_cpu.xml')
    write(BASE/'closeout_summary.json',result)
    write(BASE/'artifact_inventory.json',[{'path':str(p),'bytes':p.stat().st_size,
        'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(EXTERNAL.rglob('*'))
        if p.is_file() and p.suffix in {'.json','.xml'}])
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full-complete',action='store_true',help='Only after the full pytest process exits')
    main(parser.parse_args().full_complete)
