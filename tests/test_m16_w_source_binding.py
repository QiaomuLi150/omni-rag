from types import SimpleNamespace
from src.gateway.source_binding import bind_native_sources

import pytest


@pytest.fixture(autouse=True)
def _approve_fixture_media(monkeypatch, tmp_path):
    # Server media is read only from folders the operator names; these tests keep theirs in tmp_path.
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))

def test_default_preserves_prompt(monkeypatch):
    monkeypatch.delenv('MMR_M16W_SOURCE_BINDING',raising=False)
    assert bind_native_sources('original',['a'],[])=='original'

def test_binding_follows_actual_media_order_and_does_not_add_undelivered_image(monkeypatch):
    monkeypatch.setenv('MMR_M16W_SOURCE_BINDING','1')
    def ev(i):return SimpleNamespace(image_path=i, candidate_id='image:'+i,source_id=i,source_name='Title '+i)
    result=bind_native_sources('original',['b','a'],[ev('a'),ev('b'),ev('c')])
    import json
    rows=json.loads(result.split('\n')[-2])
    assert [r['candidate_id'] for r in rows]==['image:b','image:a']
    assert [r['image_ordinal'] for r in rows]==[1,2]
    assert result.startswith('original\n\n')
    assert 'Title c' not in result

def test_production_assembly_preserves_title_without_changing_authorized_source(monkeypatch):
    from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute
    controller=ProductionMultimodalController.__new__(ProductionMultimodalController)
    controller.max_evidence_segments=5
    candidate={'candidate_id':'image:a','source_id':'a','source_name':'Human-readable Title','modality':'IMAGE','image_path':'/tmp/a.jpg'}
    monkeypatch.setenv('MMR_M16W_SOURCE_BINDING','1')
    evidence,citations=controller._assemble_evidence([candidate],ProductionRoute.QWEN_IMAGE)
    assert evidence[0].source_id=='a'
    assert evidence[0].metadata['reader_source_title']=='Human-readable Title'
    assert citations[0].candidate_id=='image:a'

def test_actual_reader_call_has_binding_and_identical_media(monkeypatch,tmp_path):
    from src.agent.schemas import SearchEvidence
    from src.gateway.production_controller import ProductionMultimodalController,ProductionRoute
    monkeypatch.setenv('MMR_M16W_SOURCE_BINDING','1')
    image=tmp_path/'a.jpg';image.write_bytes(b'local-fake-image')
    calls=[]
    class Reader:
        def generate(self,**kw):
            calls.append(kw)
            return SimpleNamespace(text='answer [image:a]',finish_reason='stop',prompt_tokens=100,completion_tokens=8,model='fake')
    c=ProductionMultimodalController.__new__(ProductionMultimodalController)
    c.gateway=Reader();c.max_image_pages=5;c.max_generation_tokens=128;c.max_model_calls=1;c.attachment_prompt_enabled=True;c.calculation_prompt='auto'
    ev=SearchEvidence(evidence_id='image:a',candidate_id='image:a',source_id='a',source_name='Actual Title',modality='IMAGE',image_path=str(image),citation_token='[image:a]')
    c._generate_answer('Which image?',ProductionRoute.QWEN_IMAGE,[ev],30)
    assert len(calls)==1 and calls[0]['media']==[str(image)]
    assert 'Actual Title' in calls[0]['prompt'] and '<NATIVE_SOURCE_BINDINGS>' in calls[0]['prompt']
