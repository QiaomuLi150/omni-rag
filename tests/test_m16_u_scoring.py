from research.experiments.m16t_live_reader_canary import score
from research.experiments.m16u_audit import score as audit_score

def test_list_answers_are_not_alternative_singletons():
    gold={'answers':[{'answer':'Alice'},{'answer':'Bob'}]}
    assert score('Alice',gold)[0] is False
    assert audit_score('Alice',gold)['em']==0
    assert audit_score(['Alice','Bob'],gold)['em']==1

def test_explanatory_answer_and_citations_are_not_gold_cleaned():
    gold={'answers':[{'answer':'2012'}]}
    assert score('The answer was 2012 [table:source]',gold)[0] is False
    assert score('2012',gold)==(True,1.0)

def test_started_attempt_is_not_resent(tmp_path):
    import json
    from research.experiments.m16t_live_reader_canary import run_case
    path=tmp_path/'cases'/'vanilla'/'q.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'state':'started','qid':'q'}))
    result=run_case(controller=None,qid='q',request={},gold={},manifest={},
                    selected_ids=[],arm='vanilla',output_dir=tmp_path,
                    ordinal=0,physical_budget=0,dispatch_budget=1)
    assert result['state']=='started'
