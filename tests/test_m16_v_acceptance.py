from research.experiments.m16v_acceptance import body
from research.experiments.m16v_analysis import paired, flags

def test_preflight_rejects_support_previously_seen_as_distractor():
    import pytest
    from research.experiments.m16v_acceptance import require_unseen_support
    gold={'q':{'supporting_context':[{'doc_part':'image','doc_id':'old'}]}}
    with pytest.raises(ValueError,match='prior corpus support exposure'):
        require_unseen_support(gold,{'image:old'})
    require_unseen_support(gold,{'image:different'})

def test_retrieval_request_is_label_free_and_never_requests_generation():
    request=body({'qid':'q','question':'Which person?', 'answers':['secret'], 'supporting_context':['secret']})
    assert request['retrieval_only'] is True
    assert 'secret' not in str(request)
    assert request['request_options']['multi_modal_plan']['scopes']=={'text':'m16v_mmqa_text','visual':'m16v_mmqa_visual'}

def test_paired_exact_test_and_missing_as_failure():
    a={'q':{'official_em':True,'official_f1':1}}
    b={'q':{'state':'unresolved'}}
    r=paired(a,b,['q'])
    assert r['losses']==1 and r['em']==[1,0] and r['exact_mcnemar_p']==1

def test_identical_selection_does_not_invent_displacement():
    a={'state':'completed','selected_ids':['text:a']}
    b={'state':'completed','selected_ids':['text:a']}
    assert flags(a,b)['classification']=='reader_variability_identical_selection'
