"""Run the previously acquired unmodified AllenAI evaluator, offline."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]
ROOT = eval_data_root(REPO)
BASE=ROOT/'m16_final';ARCHIVE=REPO/'docs/sdd/omni/m16_final'
OFFICIAL=Path('/tmp/multimodalqa-m16k/baselines')
sys.path.insert(0,str(REPO))
sys.path.insert(0,'/tmp/m16k-official-deps')
sys.path.insert(0,str(OFFICIAL))
from research.experiments.m16k_forensics import official_list_em,official_list_f1


def load(folder):return {p.stem:json.loads(p.read_text()) for p in folder.glob('*.json')}


def main():
    code=OFFICIAL/'evaluate.py'
    expected='18622a55661bd6841d9cf6c8051da23bd0a21e69253e7a340cd6702340413660'
    assert hashlib.sha256(code.read_bytes()).hexdigest()==expected
    spec=importlib.util.spec_from_file_location('m16final_official',code);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    gold={r['qid']:r for r in map(json.loads,(ROOT/'m16x/frozen_v1/frozen_evaluator.jsonl').read_text().splitlines())}
    refs={q:[[str(a['answer']) for a in row['answers']]] for q,row in gold.items()}
    arms={'baseline':load(ROOT/'m16x/reader/cases/current'),'binding_secondary':load(ROOT/'m16x/reader/cases/bound'),
          'gold_only':load(BASE/'cases/0/gold_only'),'closed_book':load(BASE/'cases/0/closed_book')}
    feasibility=json.loads((BASE/'feasibility.json').read_text());result={'evaluator_sha256':expected,
        'evaluator_url':'https://github.com/allenai/multimodalqa/blob/master/baselines/evaluate.py',
        'official_module_executed_unmodified':True,'arms':{},'port_parity_mismatches':[],'case_comparisons':0}
    dest=BASE/'official_evaluator';dest.mkdir(parents=True,exist_ok=True)
    for filename in ['evaluate.py','common_utils.py']:shutil.copyfile(OFFICIAL/filename,dest/filename)
    for name,records in arms.items():
        # Official evaluator itself assigns zero to missing predictions.
        predictions={q:r['public_answer'] for q,r in records.items() if 'public_answer' in r and not r.get('answer_unavailable') and r['state']=='completed'}
        scores,per_case=module.evaluate_predictions(predictions,refs)
        result['arms'][name]={'intended_questions':200,'available_predictions':len(predictions),'scores_percent':{k:float(v) for k,v in scores.items()},'subsets':{}}
        for label,qs in [('previously_incomplete_159',[q for q in gold if not feasibility[q]['baseline_complete']]),
                         ('previously_complete_41',[q for q in gold if feasibility[q]['baseline_complete']])]:
            result['arms'][name]['subsets'][label]={'n':len(qs),'em':sum(float(per_case[q]['list_em']) for q in qs)/len(qs),
                'f1':sum(float(per_case[q]['list_f1']) for q in qs)/len(qs)}
        for q in gold:
            answer=predictions.get(q,'');local=(official_list_em(answer,refs[q][0]),official_list_f1(answer,refs[q][0]))
            observed=(float(per_case[q]['list_em']),float(per_case[q]['list_f1']))
            result['case_comparisons']+=1
            if local!=observed:result['port_parity_mismatches'].append({'qid':q,'arm':name,'local':local,'official':observed})
        (BASE/f'official_predictions_{name}.json').write_text(json.dumps(predictions,indent=2)+'\n')
    (ARCHIVE/'official_scorer_reconciliation.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
