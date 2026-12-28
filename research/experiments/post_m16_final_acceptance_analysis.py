"""Offline reconciliation only; never import providers or resend requests."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bench.omni_smoke import score_answer
from research.experiments.m16g_score_videoqa import _answer_grade

DATA = eval_data_root(REPO) / 'post_m16_final_acceptance'
OUT = REPO / 'docs/sdd/omni/post_m16_final_acceptance'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze():
    plan = read(OUT / 'plan.json')
    live = read(OUT / 'live_results.json')
    gold = read(DATA / 'gold_evaluator_only.json')
    accounting = read(OUT / 'gateway_accounting.json')
    assert len(live) == len(plan['requests']) == 20
    assert accounting['completed_or_attempted_http'] == 24
    assert {r['id'] for r in live} == {r['id'] for r in plan['requests']}
    assert all(sha(REPO / p) == h for p, h in plan['code_configuration_sha256'].items())
    rows = []
    totals = {n: 0 for n in plan['call_caps']}
    mini_stage_matches = 0
    for case in live:
        name = case['id']
        raw = read(DATA / 'responses' / (name + '.json'))
        body = raw.get('details') or raw
        native = body.get('native', body)
        metrics = native.get('metrics', native.get('telemetry', {}))
        calls = {n: [c for c in cs if c.get('forward_started')] for n, cs in case['provider_calls'].items()}
        for n, cs in calls.items():
            totals[n] += len(cs)
        invalid = any('UnicodeDecodeError' in c.get('error', '') for c in calls['qdrant'])
        budget = metrics.get('minicpm_request_budget', {})
        if budget:
            stages = [s for s in budget['stages'] if s.get('attempted')]
            assert sorted(s['request_sha256'] for s in stages) == sorted(c['request_sha256'] for c in calls['minicpmo'])
            assert budget['attempted'] == len(calls['minicpmo'])
            assert budget['outstanding_reserved'] == 0
            mini_stage_matches += len(stages)
        score = None
        if not invalid and name in gold and gold[name].get('ground_truth') is not None and body.get('answer'):
            score = score_answer(gold[name], body['answer'])
        citations = native.get('citations', [])
        evidence = native.get('evidence', [])
        selected = [e.get('candidate_id', e.get('evidence_id')) for e in evidence]
        citation_ids = [c.get('citation_id', c.get('evidence_id')) for c in citations]
        assert all(c in selected for c in citation_ids)
        if invalid:
            status = 'UNVERIFIED'
        elif name in {'speech_transcription', 'video_qa'}:
            status = 'PARTIAL'  # functional generation; transcription/format limitations
        else:
            status = 'PASS'
        rows.append(dict(
            id=name, family=case['family'], http=case['http'],
            application_status=native.get('status'), outcome=native.get('outcome'),
            actual_route=metrics.get('route_selected'), verdict=status,
            invalidation='audit_proxy_gzip_response_inspection' if invalid else None,
            elapsed_ms=case['elapsed_ms'], physical_posts={n: len(cs) for n, cs in calls.items()},
            answer=body.get('answer'), abstained=body.get('abstained'), scores=score,
            selected_ids=selected, citations=citation_ids,
            citation_verifier=metrics.get('citation_verifier_status'),
            reader_input_fingerprint=metrics.get('reader_input_fingerprint'),
            typed_contract=metrics.get('typed_contract'),
            stage_budget=budget or None,
            delivered_media=[m for n in ['reasoner', 'minicpmo'] for c in calls[n] for m in c.get('media', [])],
            native_images=[m for c in calls['reasoner'] for m in c.get('native_images', [])],
            retrieval_metric=None,
        ))
    assert totals == dict(embedding=7, reranker=0, reasoner=4, minicpmo=7, qdrant=11)
    assert mini_stage_matches == 7
    assert all(totals[n] <= cap for n, cap in plan['call_caps'].items())
    # Gold answer is read here, offline, from an existing evaluator artifact.
    video_manifest = DATA.parent / 'm16g/evaluator_manifest.json'
    video = next(s for s in read(video_manifest)['sources'] if s['video_id'] == '2574374895' and str(s['qid']) == '8')
    result = next(r for r in rows if r['id'] == 'video_qa')
    # Explicit human-auditable option interpretation, not a new official parser.
    assert video['gold_answer'] == 'lay on floor' and video['gold_answer_index'] == 2
    result['scores'] = {'existing_frozen_option_grader': _answer_grade(result['answer'], video['options'], int(video['gold_answer_index'])),
                        'manual_option_accuracy': 1, 'option_index': 2,
                        'official_automatic_option_score': None,
                        'note': 'Output says lay on the floor; semantic match to C. No bare option emitted.'}
    result['video_gold_provenance'] = {'path': str(video_manifest), 'sha256': sha(video_manifest),
                                      'video_id': video['video_id'], 'qid': video['qid'],
                                      'gold_answer_index': video['gold_answer_index']}
    suites = {}
    for name in ['focused_cpu', 'observer_cpu', 'observer_cpu_sandbox_attempt']:
        root = ET.parse(DATA / (name + '.xml')).getroot()
        entries = list(root.iter('testsuite'))
        suites[name] = {key: sum(int(s.get(key, '0')) for s in entries) for key in ['tests', 'failures', 'errors', 'skipped']}
    assert suites['focused_cpu'] == dict(tests=73, failures=0, errors=0, skipped=0)
    assert suites['observer_cpu'] == dict(tests=4, failures=0, errors=0, skipped=0)
    result = dict(base_head=plan['base_head'], overall='PARTIAL', gateway_http=accounting,
                  physical_posts=totals, mini_stage_request_hash_matches=mini_stage_matches,
                  retrieval_acceptance='UNVERIFIED', rows=rows, cpu=suites,
                  metric_provenance='bench.omni_smoke.score_answer; local diagnostic metrics, not full official benchmark execution',
                  latency_policy='Per-case wall time only; n=1 per distinct QA question, paired APIs are not independent samples. No meaningful P95 estimate.',
                  observer_fix_live_revalidated=False)
    (OUT / 'reconciled_results.json').write_text(json.dumps(result, indent=2) + '\n')
    # Preserve raw response/log evidence without committing full sensitive context.
    paths = sorted(p for p in DATA.rglob('*') if p.is_file())
    inventory = {'external_root': str(DATA), 'files': [{'path': str(p.relative_to(DATA)), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in paths],
                 'observer_script_sha256_after_fix': sha(REPO / 'research/experiments/post_m16_final_acceptance.py'),
                 'observer_script_sha256_before_fix': None,
                 'before_fix_hash_note': 'Not recorded at execution; original raw failure traces preserved. No reconstructed historical response payloads.'}
    (OUT / 'external_evidence_inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    print(json.dumps({'calls': totals, 'mini_matches': mini_stage_matches, 'cpu': suites, 'rows': len(rows)}))


if __name__ == '__main__':
    analyze()
