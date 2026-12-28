"""Offline reconciliation of the bounded M16-Y records; never dispatches inference."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.experiments.m16y_visual_path import BASE, materials, cases, paired, write_json, percentile
from research.experiments.m16t_cross_source_selection import support_ids

OBSERVED = {
    '3e75d8d1d559779c7fb813f40f0f2d24': 'visual_attribute_with_background_ambiguity',
    '408186d526b919ef20d25cef35c7741e': 'visual_laterality_mismatch',
    '3571d93b05d28a311b8401ec25a95e32': 'original_source_question_ambiguity',
    '36f39bfe4d755ee3ed5d43401ac8cd73': 'conditional_entity_row_join',
    '3b3815ccf62820d71c39182ca44b96e3': 'conditional_comparison_mismatch',
    '2bcff55842da41a903a103e2edbf6545': 'original_source_question_ambiguity',
    '280f2aa2719ffaa86694ecc075a1f554': 'answer_realization_granularity',
    '3b7323d5be557c962de4963fd2ed1005': 'incorrect_abstention',
    '25c84177b8cfda63716c68ef94e3cda4': 'original_source_question_ambiguity',
    '2bb9685236b89d5ad2d9cebd7bc0b0c6': 'conditional_entity_row_join',
    '2f997ba98d4d9bf38a75335428ec50a6': 'original_source_question_ambiguity',
    '2a77d2c3768f3a30724ae5c1119f8487': 'original_source_question_ambiguity',
    '42d950e7d9e6c50e1a41de2637581a00': 'conditional_entity_row_join',
    '305e8040899f6044822be2207dffe7a5': 'answer_realization_descriptor_echo',
    '25c60290ed9e72efbc04c19e325c5edc': 'conditional_comparison_mismatch',
    '42e16f6bea7ecf750708fb4036252abd': 'original_source_question_ambiguity',
    '44123fa5c6e06cbba8d03512a9e3c9af': 'conditional_entity_row_join',
}


def latency(values):
    return {k: percentile(values, p) for k, p in [('p50', .5), ('p95', .95)]}


def reconcile(ids, wire, manifest):
    """Compare ordered identities, not ambiguous reverse hash lookups."""
    expected = [manifest[cid]['source_hash_sha256'] for cid in ids]
    actual = [image['sha256'] for image in wire['images']]
    assert expected == actual, 'native payload identity/order mismatch'
    root = (BASE.parent / 'm16x/frozen_v1/images').resolve()
    rows = []
    for cid, image in zip(ids, wire['images']):
        path = Path(manifest[cid]['image_path']).resolve()
        assert root in path.parents
        assert hashlib.sha256(path.read_bytes()).hexdigest() == image['sha256']
        rows.append({'candidate_id': cid, 'authorized_path': str(path),
                     'title': manifest[cid].get('source_name'), 'modality': 'IMAGE', **image})
    return rows


def main():
    req, gold, manifest = materials()
    wire = {label: json.loads((BASE/'wire'/f'{label}.json').read_text())
            for label in ['reader', 'reranker']}
    assert all(r['state'] == 'completed' and r['status'] == 200
               for records in wire.values() for r in records)
    smoke = [json.loads(p.read_text()) for p in sorted((BASE/'smoke/cases').glob('*.json'))]
    identities = []
    for record in smoke:
        q = record['qid']; response = record['response']; t = response['telemetry']
        assert record['http_status'] == 200 and t['rerank_status'] == 'APPLIED'
        assert len(record['wire_indices']['reader']) == len(record['wire_indices']['reranker']) == 1
        selected = t['evidence_candidate_ids']
        # Failure responses can discard reader metadata after a fenced repair.
        # Verify ordered selected images against the independent wire recording;
        # do not reconstruct missing text packaging or typed validity.
        native = t.get('native_evidence_packaging', {}).get('candidate_ids',
                    [cid for cid in selected if cid.startswith('image:')])
        images = [cid for cid in t['retrieval_trace']['reranker']['input_candidate_ids'] if cid.startswith('image:')]
        rr = reconcile(images, wire['reranker'][record['wire_indices']['reranker'][0]], manifest)
        rd = reconcile(native, wire['reader'][record['wire_indices']['reader'][0]], manifest)
        evidence = {e['candidate_id']: e for e in response['evidence']}
        for cid in native:
            if cid not in evidence:
                assert response['status'] == 'TOOL_FAILURE'
                continue  # Failure response dropped attribution metadata too.
            metadata = evidence[cid]['metadata']
            assert evidence[cid]['modality'] == 'IMAGE'
            assert evidence[cid]['source_id'] == cid.split(':',1)[1]
            assert metadata['source_name'] == manifest[cid]['source_name']
            assert metadata['source_hash_sha256'] == manifest[cid]['source_hash_sha256']
            assert metadata['acl_scope'] == 'm16j:official_mmqa'
            assert metadata['acl_status'] == 'inherited_from_authorized_channel'
        blocks = t.get('evidence_pack_observation', {}).get('blocks', [])
        physical = set(native) | {b['candidate_id'] for b in blocks
                                  if not b['candidate_id'].startswith('image:') and not b['truncated']}
        complete = set(support_ids(gold[q])).issubset(physical) if blocks else None
        assert set(native).issubset(selected)
        citations = response['citations']
        authorized = all(c['candidate_id'] in selected and c['citation_valid'] for c in citations)
        assert authorized
        identities.append({'qid': q, 'selected_ids': selected, 'required_support_ids': support_ids(gold[q]),
                           'native_ids_without_response_attribution': [cid for cid in native if cid not in evidence],
                           'physical_complete': complete, 'native_reranker': rr, 'native_reader': rd,
                           'citation_authorized': authorized, 'citation_verifier_status': t['citation_verifier_status'],
                           'typed_contract': t.get('typed_contract', {}), 'answer_release': t.get('answer_release', {}),
                           'canonical_answer': response['answer'], 'official_em': record['official_em'],
                           'official_f1': record['official_f1']})
    write_json(BASE/'gateway_identity_reconciliation.json', identities)
    result = {'smoke': {
        'n': len(smoke), 'em': sum(r['official_em'] for r in smoke),
        'f1': sum(r['official_f1'] for r in smoke)/len(smoke),
        'abstained': sum(r['response']['abstained'] for r in smoke),
        'physical_complete': sum(bool(r['physical_complete']) for r in identities),
        'physical_unobservable': sum(r['physical_complete'] is None for r in identities),
        'correct_complete': sum(bool(r['physical_complete']) and r['official_em'] for r in identities),
        'wrong_complete': sum(bool(r['physical_complete']) and not r['official_em'] for r in identities),
        'typed_status': dict(Counter(r['typed_contract'].get('status','unavailable') for r in identities)),
        'citation_status': dict(Counter(r['citation_verifier_status'] for r in identities)),
        'latency_ms': latency([r['elapsed_ms'] for r in smoke]),
        'reader_wire_ms': latency([r['elapsed_ms'] for r in wire['reader']]),
        'reranker_wire_ms': latency([r['elapsed_ms'] for r in wire['reranker']]),
        'tokens': {k: sum((r['response']['telemetry'].get('tokens') or {}).get(k,0) for r in smoke)
                   for k in ['input_tokens', 'output_tokens']},
        'token_records_nonzero': sum(bool((r['response']['telemetry'].get('tokens') or {}).get('input_tokens')) for r in smoke),
        'provider_calls': {k: len(v) for k,v in wire.items()},
        'image_payloads': {k: sum(len(r['images']) for r in v) for k,v in wire.items()},
        'fallbacks': [r['response']['telemetry']['fallbacks'] for r in smoke],
    }, 'diagnostic': {}}
    plan = json.loads((BASE/'diagnostic_plan.json').read_text()); qs = plan['qids']
    arms = {name: cases(BASE/'diagnostic', name) for name in ['native', 'no_images']}
    result['diagnostic']['paired_native_vs_no_images'] = paired(arms['native'], arms['no_images'], qs)
    parity = []
    for q in qs:
        a, b = (arms[name][q] for name in ['native', 'no_images'])
        assert a['selected_ids'] == b['selected_ids'] == plan['selected_ids'][q]
        ad = a.get('reader_metadata', {}).get('reader_dispatches', [])
        bd = b.get('reader_metadata', {}).get('reader_dispatches', [])
        if ad and bd:
            assert ad[0]['prompt_sha256'] == bd[0]['prompt_sha256']
        parity.append({'qid': q, 'same_selection': True, 'live_prompt_hash_match':
                       ad[0]['prompt_sha256'] == bd[0]['prompt_sha256'] if ad and bd else None,
                       'native': a.get('public_answer'), 'no_images': b.get('public_answer'),
                       'em': [a.get('official_em', False), b.get('official_em', False)],
                       'states': [a['state'], b['state']]})
    write_json(BASE/'diagnostic_paired_comparisons.json', parity)
    for name, records in arms.items():
        done = [r for r in records.values() if r['state'] == 'completed']
        result['diagnostic'][name] = {
            'n': len(records), 'completed': len(done), 'unresolved': len(records)-len(done),
            'em': sum(r.get('official_em', False) for r in records.values()),
            'f1': sum(r.get('official_f1', 0) for r in records.values())/len(qs),
            'abstained_completed': sum(r['abstained'] for r in done),
            'physical_complete': sum(r['physical_support_complete'] for r in done),
            'correct_complete': sum(r['physical_support_complete'] and r['official_em'] for r in done),
            'wrong_complete': sum(r['physical_support_complete'] and not r['official_em'] for r in done),
            'canonical_valid': sum(r['canonical_release_valid'] for r in done),
            'typed_status': dict(Counter(r.get('typed_contract', {}).get('status','unresolved') for r in records.values())),
            'citation_reasons': dict(Counter(r['citation_verifier_reason'] for r in done)),
            'structural_citation_valid': sum(r['structural_citation_valid'] for r in done),
            'native_hashes_match': all(r['native_payload_agreement']['all_hashes_match'] for r in done) if name=='native' else None,
            'image_payload_count': sum(r['payload_count'] for r in done),
            'native_bytes': sum(v['byte_length'] for r in done for v in r['native_payload_agreement']['checked']),
            'reader_calls': sum(r.get('reader_call_count',0) for r in records.values()),
            'provider_calls': sum(r.get('provider_call_count',0) for r in records.values()),
            'reader_latency_ms_completed': latency([r['reader_latency_ms'] for r in done]),
            'tokens_completed': {k: sum(r['reader_metadata'].get(k) or 0 for r in done) for k in ['input_tokens','output_tokens']},
            'subsets_em': {label: [sum(bool(records[q].get('official_em')) for q in subset),len(subset)]
                           for label,subset in [('historical_wrong',qs[:17]),('historical_correct_controls',qs[17:])]},
            'errors': {q: r for q,r in records.items() if r['state']!='completed'},
        }
    write_json(BASE/'summary.json',result)
    archive = Path(__file__).resolve().parents[2]/'docs/sdd/omni/m16y'
    for filename in ['summary.json','gateway_identity_reconciliation.json',
                     'diagnostic_paired_comparisons.json','diagnostic_parity_preflight.json',
                     'diagnostic_plan.json','smoke_plan.json','model_identity.json']:
        write_json(archive/filename,json.loads((BASE/filename).read_text()))
    for label, records in wire.items():
        write_json(archive/'wire'/f'{label}.json',records)
    audit=[]
    for row in json.loads((BASE/'failure_audit.json').read_text()):
        old=row['old'];meta=old['reader_metadata']
        audit.append({k: row[k] for k in ['qid','question','gold','question_type','required','control']} | {
            'observed_discrepancy': OBSERVED.get(row['qid'],'historical_correct_control'),
            'causal_scope': 'Observed discrepancy, not exclusive internal cause; qualifications in report case table',
            'canonical_answer':old['public_answer'],'abstained':old['abstained'],
            'official_em':old['official_em'],'official_f1':old['official_f1'],
            'physical_complete':old['physical_support_complete'],
            'selected_ids':old['selected_ids'],'native_image_ids':old['native_image_ids'],
            'source_order':meta['reader_dispatches'][0]['evidence_contract']['evidence_order'],
            'prompt_sha256':meta['reader_dispatches'][0]['prompt_sha256'],
            'typed_contract':old['typed_contract'],
            'pack_observation':meta['evidence_pack_observation'],
            'structural_citation_valid':old['structural_citation_valid'],
            'sources':[{k:s.get(k) for k in ['item_id','modality','source_name',
                        'image_path','dimensions','source_hash_sha256']}
                       for s in row['sources']],
            'historical_raw_provider_output':'not retained; canonical value and typed status only',
        })
    write_json(archive/'historical_case_audit.json',audit)
    artifact_paths = sorted(p for p in BASE.rglob('*.json') if p.is_file())
    write_json(archive/'artifact_inventory.json',[
        {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
        for p in artifact_paths])
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
