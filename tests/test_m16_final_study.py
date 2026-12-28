"""Diagnostic construction only; no live inference or serving dependencies."""
from research.experiments.m16_final_study import table_audit,CLOSED_PROTOCOL
from src.gateway.typed_answer_contract import CONTRACT_ANSWER_ONLY,response_format,parse,canonical_answer_for_release


def test_table_usability_checks_rows_without_using_answer_value():
    item={'modality':'TABLE','table':{'header':[{'column_name':'Name'},{'column_name':'Value'}],
          'table_rows':[[{'text':'Alice'},{'text':'7'}],[{'text':'Bob'},{'text':'9'}]]}}
    g={'answers':[{'answer':'PRIVATE_GOLD_SENTINEL','table_indices':[[1,1]]}],'intermediate_answers':[]}
    manifest={'table:t':item}
    present=table_audit(g,['table:t'],manifest,'Name | Value\nBob | 9')
    missing=table_audit(g,['table:t'],manifest,'Name | Value\nAlice | 7')
    assert present[0]['usable'] and not missing[0]['usable']
    assert 'PRIVATE_GOLD_SENTINEL' not in str(present)


def test_invalid_table_coordinates_are_not_called_usable():
    m={'table:t':{'modality':'TABLE','table':{'header':[{'column_name':'x'}],
       'table_rows':[[{'text':'y'}]]}}}
    g={'answers':[{'table_indices':[[99,0]]}],'intermediate_answers':[]}
    assert not table_audit(g,['table:t'],m,'x\ny')[0]['usable']


def test_closed_book_contract_requires_no_nonexistent_citation():
    schema=response_format(CONTRACT_ANSWER_ONLY)['json_schema']['schema']
    assert 'citations' not in schema['properties']
    assert 'evidence blocks' not in CLOSED_PROTOCOL
    answer=parse('{"answer":"blue","status":"answered"}',CONTRACT_ANSWER_ONLY)
    assert canonical_answer_for_release(answer)=='blue'


def test_join_normalization_keeps_entity_qualifiers_and_uses_label_columns():
    from research.experiments.m16_final_analysis import normalize,row_index
    assert normalize('  Film: Blue! ')==normalize('film blue')
    assert normalize('Mercury (planet)')!=normalize('Mercury (element)')
    manifest={'table:t':{'modality':'TABLE','table':{
        'header':[{'column_name':'Entity','metadata':{'is_key_column':True}},{'column_name':'Value'}],
        'table_rows':[[{'text':'Display','links':[{'wiki_title':'Canonical Entity'}]},{'text':'Numeric distractor'}]]}}}
    index,_=row_index(manifest,True)
    assert index['canonical entity']=={('table:t',0,0)}
    assert 'numeric distractor' not in index


def test_source_clusters_prevent_treating_shared_source_questions_as_independent():
    from research.experiments.m16_final_analysis import source_clusters,intervals
    gold={q:{'supporting_context':[{'doc_id':source,'doc_part':'table'}]} for q,source in [('q1','a'),('q2','a'),('q3','b')]}
    clusters=source_clusters(gold,list(gold))
    assert sorted(map(len,clusters))==[1,2]
    result=intervals({q:1 for q in gold},gold,list(gold))
    assert result['source_cluster_ci95']==[1,1] and result['source_clusters']==2


def test_citation_verifier_returns_objects_but_diagnostic_persists_boolean():
    import json
    from src.gateway.production_controller import ProductionMultimodalController
    from src.agent.schemas import SearchEvidence,EvidenceCitation
    c=ProductionMultimodalController.__new__(ProductionMultimodalController)
    e=SearchEvidence('c1','c1','s1','source','TEXT',text='Blue',citation_token='[c1]')
    citation=EvidenceCitation(citation_id='c1',evidence_id='c1',candidate_id='c1',source_name='source')
    result=c._verify_answer('Blue [c1]',[citation],[e])
    assert result[1] and not isinstance(result[1],bool)
    assert json.loads(json.dumps({'citation_valid':bool(result[1])}))=={'citation_valid':True}


def test_whitespace_audit_does_not_repair_or_reclassify_truncated_payloads(monkeypatch,tmp_path):
    import research.experiments.m16_final_analysis as analysis
    monkeypatch.setattr(analysis,'ARCHIVE',tmp_path)
    manifest={'table:t':{'content':'Name | Value | Note\nAlice | 7 |',
                         'table':{'table_rows':[[{'text':'Alice'},{'text':'7'},{'text':''}]]}}}
    row={'physical_complete_planned':True,'usable_complete_planned':False,
         'table_audit':[{'candidate_id':'table:t','headers_present':True,
                         'row_checks':[{'coordinate_valid':True,'row':0}]}],
         'pack_observation':{'blocks':[{'candidate_id':'table:t','truncated':False}]}}
    assert analysis.audit_row_whitespace({'q':row},manifest)=={'q':True}
    assert row['usable_complete_planned'] is False
    row['pack_observation']['blocks'][0]['truncated']=True
    assert analysis.audit_row_whitespace({'q':row},manifest)=={'q':False}
