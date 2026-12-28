"""CPU-only frame provenance, observer binding and histogram export acceptance."""
import base64
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from api.observability import MetricsRegistry
from research.experiments.post_m16_operational_closeout import build_frame_inventory,validate_frame_payload,FrameObserver,configure_acceptance_ceiling
from research.experiments.post_m16_corpus_transport import sha


@pytest.fixture
def frames(tmp_path):
    from src.video_segmenter import VideoSegmenter
    parent=tmp_path/'parent.mp4'
    writer=cv2.VideoWriter(str(parent),cv2.VideoWriter_fourcc(*'mp4v'),4.,(32,32))
    assert writer.isOpened()
    for i in range(12):writer.write(np.full((32,32,3),i*20,dtype=np.uint8))
    writer.release()
    root=tmp_path/'indexed'
    VideoSegmenter(str(root),5.,1.,4).segment_video(parent,video_id='parent')
    inventory=build_frame_inventory(parent,root,tmp_path/'regen',[tmp_path])
    parts=[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(Path(r['frame_path']).read_bytes()).decode()}} for r in inventory]
    return parent,root,inventory,{'documents':[{'content':parts}]}


def test_actual_sampler_parent_indices_timestamps_and_provider_payload(frames):
    parent,root,inventory,payload=frames
    assert len(inventory)==4
    assert [r['frame_index'] for r in inventory]==[0,4,7,11]
    assert [r['timestamp_s'] for r in inventory]==[0,1.,1.75,2.75]
    assert all(r['parent_sha256']==sha(parent.read_bytes()) for r in inventory)
    got=validate_frame_payload(payload,inventory)
    assert got[0]['frame_sha256_order']==[r['sha256'] for r in inventory]


@pytest.mark.parametrize('fault',['missing','reordered','hash_mismatch','other_source'])
def test_frame_payload_faults_fail_before_provider(frames,fault):
    _,_,inventory,payload=frames;payload=copy.deepcopy(payload)
    parts=payload['documents'][0]['content']
    if fault=='missing':parts.pop()
    elif fault=='reordered':parts[0],parts[1]=parts[1],parts[0]
    elif fault=='hash_mismatch':parts[0]['image_url']['url']='data:image/jpeg;base64,'+base64.b64encode(b'not-authorized').decode()
    else:inventory=copy.deepcopy(inventory);inventory.pop(0)
    with pytest.raises(AssertionError):validate_frame_payload(payload,inventory)


def test_unapproved_parent_and_frame_symlink_escape_are_rejected(frames,tmp_path):
    parent,root,_,_=frames
    with pytest.raises(AssertionError,match='parent'):build_frame_inventory(parent,root,tmp_path/'new',[root])
    original=root/'parent_seg_0000_f00.jpg';outside=tmp_path/'outside.jpg';outside.write_bytes(original.read_bytes());original.unlink();original.symlink_to(outside)
    with pytest.raises(AssertionError,match='escape'):build_frame_inventory(parent,root,tmp_path/'regen2',[tmp_path])


def test_frame_file_hash_mismatch_rejects_filename_trust(frames,tmp_path):
    parent,root,_,_=frames
    (root/'parent_seg_0000_f00.jpg').write_bytes(b'changed')
    with pytest.raises(AssertionError,match='bytes differ'):build_frame_inventory(parent,root,tmp_path/'regen3',[tmp_path])


def test_native_reranker_construction_and_candidate_binding(frames,monkeypatch):
    from bench.omni_pilot import PilotProxy
    _,_,inventory,payload=frames;calls=[]
    monkeypatch.setattr(PilotProxy,'_forward',lambda *a:(calls.append(a) or (200,b'{"results":[]}',{})))
    observer=FrameObserver('reranker',0,None,1,inventory=inventory,case=lambda:'video_retrieval',
                           allowed_images={r['sha256']:r['frame_path'] for r in inventory},expected_segments=lambda:['parent_seg_0000'])
    body=json.dumps(payload).encode();handler=SimpleNamespace(path='/v2/rerank')
    assert observer._forward('POST',handler,body)[0]==200
    assert len(calls)==1 and len(observer.audits[0]['native_images'])==4
    observer.expected_segments=lambda:['unrelated_segment']
    with pytest.raises(AssertionError,match='source or ordering'):observer._forward('POST',handler,body)
    assert len(calls)==1


@pytest.mark.parametrize('samples',[[],[.02,.2],[0.,.001,.01,.1,1.,5.,70.]])
def test_exported_histograms_are_cumulative_once_with_correct_count_sum(samples):
    metrics=MetricsRegistry()
    for h in [metrics.request_latency_histogram,metrics.queue_wait_histogram]:
        for sample in samples:h.observe(sample)
    lines=metrics.to_prometheus_text().splitlines()
    for hist in [metrics.request_latency_histogram,metrics.queue_wait_histogram]:
        buckets=[]
        for b in hist.buckets:
            line=next(l for l in lines if l.startswith(f'{hist.name}_bucket{{le="{b}"}}'))
            value=int(line.split()[-1]);buckets.append(value)
            assert value==sum(s<=b for s in samples)
        assert buckets==sorted(buckets) and all(b<=len(samples) for b in buckets)
        assert f'{hist.name}_bucket{{le="+Inf"}} {len(samples)}' in lines
        assert f'{hist.name}_count {len(samples)}' in lines
        exported_sum=float(next(l for l in lines if l.startswith(hist.name+'_sum ')).split()[-1])
        assert exported_sum==round(sum(samples),4)


def test_other_metric_families_and_production_prompt_caps_are_unchanged():
    from src.gateway import answer_prompts
    from src.gateway.production_controller import ProductionMultimodalController,LONG_REPLY_TOKENS
    metrics=MetricsRegistry()
    def other():return [l for l in metrics.to_prometheus_text(active_requests=3,queued_requests=2).splitlines() if not ('latency_seconds' in l or 'queue_wait_seconds' in l)]
    before=other();metrics.request_latency_histogram.observe(.2);assert other()==before
    assert 'requests_active 3' in before and 'requests_queued 2' in before
    caps=dict(answer_prompts.MAX_TOKENS);ctrl=object.__new__(ProductionMultimodalController)
    ctrl.max_generation_tokens=256;configure_acceptance_ceiling(ctrl)
    assert ctrl._answer_tokens(answer_prompts.GROUNDED,[])==LONG_REPLY_TOKENS==384
    assert answer_prompts.MAX_TOKENS==caps and caps[answer_prompts.GROUNDED]==128
