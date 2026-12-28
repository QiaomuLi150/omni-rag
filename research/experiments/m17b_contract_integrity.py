"""Final offline preservation and physical-ledger reconciliation for M17-B."""
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from research.experiments.m17b_contract_offline import DATA,OUT,read,write,filehash


def main():
    gate=read(OUT/'offline_gate.json');plan=read(DATA/'plan.json');summary=read(OUT/'summary.json')
    assert all(filehash(p)==h for p,h in gate['inputs_sha256'].items())
    assert all(filehash(REPO/p)==h for p,h in plan['code_sha256'].items())
    assert filehash(REPO/'research/experiments/m17b_contract_parity.py')==plan['runner_sha256']
    assert filehash(DATA/'frozen_offline_tool_v1.py')==plan['offline_tool_sha256']
    assert filehash(DATA/'fixtures.json')==plan['fixture_sha256']
    assert all(filehash(p)==h for p,h in plan['authorized_images'].items())
    cp=read(DATA/'continuation_plan.json')
    assert all(filehash(DATA/'cases'/p)==h for p,h in cp['existing_receipts_sha256'].items())
    cases=list((DATA/'cases').glob('*.json'));intents=list((DATA/'wire').glob('*_intent.json'));responses=list((DATA/'wire').glob('*_response.json'))
    assert len(cases)==len(intents)==len(responses)==120
    assert sum(read(p)['physical_posts'] for p in cases)==120
    for p in intents:
        key=p.name[:-len('_intent.json')]
        assert read(p)['signature']==plan['reader_expected'][key]
    assert all(read(p)['http']==200 for p in responses)
    assert summary['native_attachment_count']==plan['native_attachment_ceiling']==148
    assert summary['physical_qwen_posts']==120 and summary['all_pairs_evidence_parity']
    suites=list(ET.parse(DATA/'cpu_continuation.xml').getroot().iter('testsuite'))
    cpu={k:sum(int(s.get(k,0)) for s in suites) for k in ['tests','failures','errors','skipped']}
    assert cpu=={'tests':61,'failures':0,'errors':0,'skipped':0}
    previous=REPO/'docs/sdd/omni/m17_a'
    names=subprocess.check_output(['git','ls-tree','-r','--name-only',plan['base_head'],str(previous.relative_to(REPO))],cwd=REPO,text=True).splitlines()
    import hashlib
    assert all(hashlib.sha256(subprocess.check_output(['git','show',plan['base_head']+':'+n],cwd=REPO)).hexdigest()==filehash(REPO/n) for n in names)
    ext=read(previous/'external_inventory.json');root=Path(ext['root'])
    assert all(filehash(root/r['path'])==r['sha256'] for r in ext['files'])
    write(OUT/'integrity.json',{'historical_audit_input_files':len(gate['inputs_sha256']),'historical_input_mismatches':0,
        'previous_m17a_committed_files':len(names),'previous_m17a_external_files':len(ext['files']),'previous_mismatches':0,
        'production_code_config_hashes_unchanged':len(plan['code_sha256']),'original_56_receipts_unchanged':True,
        'original_runner_and_fixture_unchanged':True,'http200_primary_responses':120,'physical_qwen_posts':120,
        'raw_unresolved_receipts_retained':sum(read(p)['state']=='unresolved' for p in cases),
        'failure_disposition':'Three primary responses completed with length finish; local repairs denied, no public answer reconstructed.',
        'native_image_attachments':148,'cpu':cpu,'automatic_retries':0,'resends':0})
    write(OUT/'external_inventory.json',{'root':str(DATA),'files':[{'path':str(p.relative_to(DATA)),'bytes':p.stat().st_size,'sha256':filehash(p)} for p in sorted(DATA.rglob('*')) if p.is_file()]})
    print(json.dumps(read(OUT/'integrity.json')))


if __name__=='__main__':main()
