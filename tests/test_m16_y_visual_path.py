from pathlib import Path
from src.gateway.production_controller import ProductionMultimodalController
from src.gateway.request_media import MediaSettings

def test_exact_corpus_root_preserves_resolution_security(monkeypatch,tmp_path):
    root=tmp_path/'images';root.mkdir();image=root/'ok.png';image.write_bytes(b'fake')
    outside=tmp_path/'other.png';outside.write_bytes(b'outside')
    link=root/'escape.png';link.symlink_to(outside)
    monkeypatch.setenv('MMR_MEDIA_ROOTS',str(root))
    monkeypatch.setenv('MMR_CORPUS_MEDIA_CHECK','1')
    c=ProductionMultimodalController.__new__(ProductionMultimodalController)
    c.media_settings=MediaSettings.from_env()
    assert c._media_in_roots(str(image))==str(image)
    assert c._media_in_roots(str(outside)) is None
    assert c._media_in_roots(str(root/'..'/'other.png')) is None
    assert c._media_in_roots(str(link)) is None

def test_original_sibling_root_does_not_implicitly_authorize_corpus(monkeypatch,tmp_path):
    production=tmp_path/'Production_Project';production.mkdir()
    corpus=tmp_path/'evaluation-data';corpus.mkdir();image=corpus/'a.png';image.write_bytes(b'fake')
    monkeypatch.setenv('MMR_MEDIA_ROOTS',str(production))
    c=ProductionMultimodalController.__new__(ProductionMultimodalController);c.media_settings=MediaSettings.from_env()
    assert c._media_in_roots(str(image)) is None

def test_payload_reconciliation_rejects_changed_order_and_content(monkeypatch,tmp_path):
    import hashlib
    import pytest
    from research.experiments import m16y_analysis as analysis
    monkeypatch.setattr(analysis,'BASE',tmp_path/'m16y')
    root=tmp_path/'m16x/frozen_v1/images';root.mkdir(parents=True)
    manifest={};wire={'images':[]}
    for name,content in [('a',b'first'),('b',b'second')]:
        path=root/(name+'.png');path.write_bytes(content)
        sha=hashlib.sha256(content).hexdigest()
        manifest[name]={'image_path':str(path),'source_hash_sha256':sha}
        wire['images'].append({'sha256':sha})
    assert len(analysis.reconcile(['a','b'],wire,manifest))==2
    with pytest.raises(AssertionError,match='identity/order'):
        analysis.reconcile(['b','a'],wire,manifest)
    (root/'a.png').write_bytes(b'changed')
    with pytest.raises(AssertionError):
        analysis.reconcile(['a','b'],wire,manifest)
