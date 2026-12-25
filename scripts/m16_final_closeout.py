"""Offline closeout checks and durable artifact inventory; no service calls."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO / 'docs/sdd/omni/m16_final'
DATA = eval_data_root(REPO) / 'm16_final'


def read(name):
    return json.loads((ARCHIVE / name).read_text())


def main():
    assert DATA.is_dir(), DATA
    integrity = read('request_integrity_summary.json')
    assert integrity['matched'] == integrity['intended'] == 400
    assert integrity['native_images'] == 258
    assert not read('official_scorer_reconciliation.json')['port_parity_mismatches']
    assert read('official_scorer_reconciliation.json')['case_comparisons'] == 800
    assert not read('repetition_decision.json')['repeat_required']
    assert read('decision.json')['decision'] == 'COVERAGE_PRIORITY'
    for entry in read('historical_integrity.json'):
        assert not entry['mismatches']
    snapshot = read('configuration_snapshot.json')
    for name, expected in snapshot['files'].items():
        assert hashlib.sha256((REPO / name).read_bytes()).hexdigest() == expected, name
    results = {}
    guard = ARCHIVE / 'offline_guard/sitecustomize.py'
    if not guard.exists():
        guard.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile('/tmp/m14_socket_guard/sitecustomize.py', guard)
    for name, expected in [('m16final_readiness_final.xml', 318),
                           ('m16final_diagnostic_final.xml', 7)]:
        source = Path('/tmp') / name
        destination = DATA / 'cpu' / name
        if source.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        suites = ET.parse(destination).getroot().findall('testsuite')
        totals = {key: sum(int(s.get(key, 0)) for s in suites)
                  for key in ['tests', 'failures', 'errors', 'skipped']}
        assert totals == dict(tests=expected, failures=0, errors=0, skipped=0), totals
        results[name] = totals
    reproduction = {
        'python': snapshot['venv_python'],
        'cwd': str(REPO),
        'env': {'PYTHONPATH': str(guard.parent) + ':' + str(REPO)},
        'bounded_suite_argv': ['-m', 'pytest', '-q'] + read('readiness_regression_plan.json')['files'],
        'diagnostic_argv': ['-m', 'pytest', '-q', 'tests/test_m16_final_study.py'],
        'junit_results': results,
        'scope': '318-test bounded review, not repository-wide; final diagnostic has one additional case',
        'guard': 'Deny shared ports 6333,6334,8000,8001,8002,8003,8004; allow ephemeral fake providers',
    }
    (ARCHIVE / 'regression_reproduction.json').write_text(json.dumps(reproduction, indent=2) + '\n')
    records = []
    for root in [DATA, ARCHIVE]:
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.name == 'artifact_inventory.json':
                continue
            records.append({'path': str(path), 'bytes': path.stat().st_size,
                            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    (ARCHIVE / 'artifact_inventory.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps({'verified_requests': 400, 'official_case_scores': 800,
                      'regression_results': results, 'inventoried_files': len(records),
                      'production_configuration_unchanged': True}, indent=2))


if __name__ == '__main__':
    main()
