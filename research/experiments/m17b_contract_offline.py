"""Offline gate and immutable, label-separated M17-B reader fixtures."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from collections import Counter

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from research.experiments.m17a_diagnostic_audit import filehash, read, rows, digest
from research.experiments.omni_m15_i_a import hotpot_grade
from research.experiments.omni_m15_i_b import _strip_known_citations
from src.gateway.typed_answer_contract import parse, CONTRACT_ANSWER_CITATIONS, TypedContractError
from research.experiments.m16r_gold_reader_packaging_validation import evidence_from_manifest, evidence_hashes

ROOT = project_root(REPO)
DATA = eval_data_root(REPO) / 'm17b'
OUT = REPO / 'docs/sdd/omni/m17_b'
HP = REPO / 'data/m15_i_a/runtime'
S = eval_data_root(REPO) / 'm16s'

# Codex offline explicit-relation assessments of explicit relations, not a response extractor.
ADJUDICATION = {
 'hotpotqa_distractor_5a711c535542994082a3e59b': 'Legacy explicitly identifies the coalition as an Albanian political party in Montenegro, the same relation stated in the returned coalition source.',
 'hotpotqa_distractor_5a72634d5542997f82783994': 'Legacy names Abidjan as the 2017 games host; returned athlete and event passages establish both links.',
 'hotpotqa_distractor_5a728b1c5542992359bc30e0': 'Legacy names Jonghyun as the Shinee member who released She Is; both returned album and artist passages state this.',
 'hotpotqa_distractor_5a72f0e25542991f9a20c5cf': 'Legacy names Anne and its Netflix title; returned series passage explicitly identifies the 1908 novel adaptation.',
 'hotpotqa_distractor_5a728f505542992359bc30f5': 'Legacy names Dumb and Dumber; returned Matthius and Rocket passages establish the co-anchor and villain relation.',
}


def write(path, value, private=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if private:
        path.parent.chmod(0o700)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as f:
        if private:
            os.fchmod(f.fileno(), 0o600)
        json.dump(value, f, indent=2, ensure_ascii=False, default=str)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def legacy_states():
    values = [read(p) for p in sorted((HP / 'm15_i_j_state').glob('request_*.json'))]
    return {s['case_id']: s for s in values if s['arm'] == 'legacy'}, {s['case_id']: s for s in values if s['arm'] == 'typed'}


def audit():
    assert not (OUT / 'offline_gate.json').exists(), 'Offline gate already frozen'
    legacy, typed = legacy_states()
    assert len(legacy) == len(typed) == 92 and legacy.keys() == typed.keys()
    gold = {g['case_id']: g for g in read(HP / 'private_evaluator_records.json')['records'] if g['case_id'] in legacy}
    result = []; counts = Counter(); inputs = {}
    for cid, s in legacy.items():
        b = s['response']['body']; t = typed[cid]['response']['body']
        allowed = [str(c['candidate_id']) for c in b.get('citations', [])]
        stripped = _strip_known_citations(b.get('answer', ''), allowed)
        raw_grade = hotpot_grade(b.get('answer', ''), gold[cid]['gold_aliases'])
        clean_grade = hotpot_grade(stripped, gold[cid]['gold_aliases'])
        priv = HP / 'm15_i_j_typed_private' / (typed[cid]['request_id'] + '.json')
        d = read(priv); raw_typed = d['dispatches'][0]['raw_response']
        prompt = d['dispatches'][0]['prompt']
        ids = re.findall(r'citation_id: \[([^\]]+)\]', prompt)
        try:
            parsed = parse(raw_typed, CONTRACT_ANSWER_CITATIONS, ids)
            typed_status = parsed.status
            canonical_grade = hotpot_grade(parsed.answer if parsed.status == 'answered' else '', gold[cid]['gold_aliases'])
            invalid_reason = None
        except TypedContractError as exc:
            typed_status = 'INVALID'
            canonical_grade = hotpot_grade('', gold[cid]['gold_aliases'])
            invalid_reason = str(exc)
        substring = any(a.casefold() in stripped.casefold() for a in gold[cid]['gold_aliases'])
        counts['legacy_raw_em'] += bool(raw_grade['em'])
        counts['legacy_stripped_em'] += bool(clean_grade['em'])
        counts['legacy_abstained'] += bool(b.get('abstained'))
        counts['legacy_verbose_gold_substring_signal'] += not b.get('abstained') and not clean_grade['em'] and substring
        counts['stored_typed_valid'] += typed_status != 'INVALID'
        counts['stored_typed_invalid'] += typed_status == 'INVALID'
        counts['stored_typed_answered'] += typed_status == 'answered'
        counts['stored_typed_canonical_em'] += bool(canonical_grade['em'])
        counts['typed_public_abstained'] += bool(t.get('abstained'))
        counts['same_selected_evidence_ids_historical'] += [e['candidate_id'] for e in b.get('evidence', [])] == [e['candidate_id'] for e in t.get('evidence', [])]
        if cid in ADJUDICATION:
            assert not b.get('abstained') and not clean_grade['em'] and substring
        result.append({'case_id': cid, 'legacy_raw': raw_grade, 'legacy_stripped': clean_grade,
                       'legacy_abstained': bool(b.get('abstained')), 'gold_substring_signal_only': substring,
                       'stored_typed_status': typed_status, 'stored_typed_invalid_reason': invalid_reason,
                       'typed_public_abstained': bool(t.get('abstained')), 'stored_typed_canonical': canonical_grade,
                       'semantic_assessment': 'OFFLINE_EXPLICIT_RELATION_SUPPORTED' if cid in ADJUDICATION else 'UNVERIFIED',
                       'assessment_reason': ADJUDICATION.get(cid), 'legacy_answer_sha256': digest(b.get('answer', '')),
                       'typed_raw_sha256': digest(raw_typed)})
        inputs[str(priv)] = filehash(priv)
    mmqa = rows(S / 'live_acceptance_v1/reader_records.jsonl')
    done = [r for r in mmqa if r.get('official_em') is not None]
    mm = {'assigned': len(mmqa), 'completed': len(done), 'canonical_public_exact': sum(bool(r['official_em']) for r in done),
          'citation_free': sum(r['public_answer_is_citation_free'] for r in done), 'typed_valid': sum(r['typed_contract_valid'] for r in done),
          'abstained': sum(r['abstained'] for r in done), 'unresolved': len(mmqa)-len(done)}
    for folder in ['m15_i_j_state']:
        inputs.update({str(p): filehash(p) for p in (HP / folder).glob('request_*.json')})
    for p in [HP/'private_evaluator_records.json', S/'live_acceptance_v1/reader_records.jsonl', S/'frozen_v1/frozen_evaluator.jsonl', REPO/'docs/sdd/omni/m17_a/preflight_reconciled.json']:
        inputs[str(p)] = filehash(p)
    gate = {'base_head': subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
            'decision': 'ACTIONABLE_LEGACY_GENERATION_FORMAT_HEADROOM', 'n_hotpot':92, 'counts':dict(counts),
            'explicit_supported_format_examples':len(ADJUDICATION), 'mmqa_existing_canonical':mm,
            'remaining_semantics':'UNVERIFIED; substring/EM alone is not factual correctness', 'model_calls':0,
            'new_normalizer':False, 'historical_pair_not_a_fixed_evidence_causal_estimate':True,
            'cases':result, 'inputs_sha256':inputs}
    write(OUT/'offline_gate.json',gate)
    print(json.dumps({k:v for k,v in gate.items() if k not in ['cases','inputs_sha256']}))


def freeze_inputs():
    """Freeze consumed sources; grader labels never enter the reader fixtures."""
    assert read(OUT/'offline_gate.json')['explicit_supported_format_examples'] == 5
    assert not (DATA/'fixtures.json').exists(), 'Consumed-development fixtures are immutable'
    legacy, typed = legacy_states(); labels = {r['case_id']:r for r in read(OUT/'offline_gate.json')['cases']}
    chosen = list(ADJUDICATION)
    eligible = [cid for cid in sorted(legacy) if len(legacy[cid]['response']['body'].get('evidence',[])) == 5]
    # Deliberately diagnostic strata, never an unbiased accuracy cohort.
    for candidates, count in [([c for c in eligible if labels[c]['typed_public_abstained']],4),
                               ([c for c in eligible if not labels[c]['stored_typed_canonical']['em']],10),
                               ([c for c in eligible if labels[c]['stored_typed_canonical']['em']],36)]:
        used=0
        for cid in candidates:
            if cid not in chosen and len(chosen)<36:
                chosen.append(cid);used+=1
                if used>=count:break
    assert len(chosen)==36
    fixtures=[]; refs={}
    for cid in chosen:
        s=legacy[cid];b=s['response']['body']
        fixtures.append({'case_id':cid,'family':'hotpot','question':s['request']['query'], 'evidence':b['evidence'],
                         'historical_pool_reference_sha256':digest(b), 'historical_pool_telemetry':b.get('telemetry',{}),
                         'origin':'m15_i_j_legacy_normal_rag', 'historical_stratum':labels[cid]['stored_typed_status'] + ('_exact' if labels[cid]['stored_typed_canonical']['em'] else '_nonexact')})
        refs[cid]={'family':'hotpot','path':str(HP/'private_evaluator_records.json')}
    request_rows={r['qid']:r for r in rows(S/'frozen_v1/frozen_requests.jsonl')}
    snaps={r['qid']:r for r in rows(S/'live_acceptance_v1/retrieval_snapshot.jsonl')}
    records=[r for r in rows(S/'live_acceptance_v1/reader_records.jsonl') if r['arm']=='m16o_cap5' and r.get('official_em') is not None]
    manifest={r['item_id']:r for r in rows(S/'frozen_v1/corpus_manifest.jsonl')}
    for family,mods in [('image_text',{'image','text'}),('image_table',{'image','table'})]:
        pool=sorted([r for r in records if set(r['required_modalities'])==mods],key=lambda r:r['qid'])
        selected=[]
        for pred,quota in [(lambda r:bool(r['official_em']),4),(lambda r:bool(r['abstained']),3),(lambda r:True,12)]:
            added=0
            for r in pool:
                if pred(r) and r not in selected and len(selected)<12:
                    selected.append(r);added+=1
                    if added>=quota:break
        assert len(selected)==12
        for r in selected:
            qid=r['qid'];snap=snaps[qid]
            ev=[evidence_from_manifest(cid,manifest,assembly='M17B_FIXED_HISTORICAL_SELECTION').__dict__ for cid in snap['selected_ids']]
            assert len(ev)<=5 and [e['candidate_id'] for e in ev]==r['selected_evidence']['ordered_candidate_ids']
            fixtures.append({'case_id':qid,'family':family,'question':request_rows[qid]['question'],'evidence':ev,
                             'historical_pool_reference_sha256':digest(snap),'historical_pool_telemetry':snap['response'].get('telemetry',{}),
                             'origin':'m16s_frozen_retrieval','historical_stratum':'already_canonical_correct' if r['official_em'] else 'abstained' if r['abstained'] else 'nonexact'})
            refs[qid]={'family':family,'path':str(S/'frozen_v1/frozen_evaluator.jsonl')}
    # Canary: supported text, canonical image+text control, image+table control, historical text nonexact.
    first=[fixtures[0],next(f for f in fixtures if f['family']=='image_text'),next(f for f in fixtures if f['family']=='image_table'),next(f for f in fixtures if f['family']=='hotpot' and f != fixtures[0] and f['historical_stratum'].endswith('_nonexact'))]
    fixtures=first+[f for f in fixtures if f not in first]
    assert len(fixtures)==60 and len({f['case_id'] for f in fixtures})==60
    assert not any(k in str([list(e) for e in f['evidence']]).lower() for f in fixtures for k in ['gold_aliases','target_ids','supporting_context'])
    write(DATA/'fixtures.json',fixtures,True);write(DATA/'grader_references.json',refs,True)
    write(OUT/'fixture_inventory.json',{'cases':[{k:f[k] for k in ['case_id','family','origin','historical_stratum','historical_pool_reference_sha256']} for f in fixtures],
          'fixture_sha256':filehash(DATA/'fixtures.json'),'exposure':'PREVIOUSLY_CONSUMED_DEVELOPMENT','canonical_controls':8,
          'labels_in_reader_fixtures':False,'new_retrieval':False})
    print(json.dumps({'frozen_cases':len(fixtures),'families':dict(Counter(f['family'] for f in fixtures))}))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['audit','freeze']);a=p.parse_args()
    {'audit':audit,'freeze':freeze_inputs}[a.phase]()
