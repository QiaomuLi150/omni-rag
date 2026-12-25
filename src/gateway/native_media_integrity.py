"""Opt-in evaluation gates. No network, authorization expansion or inference."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path


class MediaIntegrityError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise MediaIntegrityError(reason)


def image_identity(raw):
    from PIL import Image
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.verify()
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            mime = Image.MIME.get(image.format)
            require(mime in {'image/jpeg','image/png','image/webp','image/bmp','image/gif'}, 'unsupported_content_type')
            return {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
                    'mime': mime, 'dimensions': list(image.size)}
    except MediaIntegrityError:
        raise
    except Exception as exc:
        raise MediaIntegrityError('undecodable_image') from exc


def preflight(manifest_path, *, manifest_sha256, corpus_roots, configured_roots,
              intended_image_ids, authorized_source_ids, acl_scope, authorized_acl_scopes,
              native_reranker, native_reader, rerank_mode, reader_enabled, image_cap,
              maximum_images_per_request, model_pins, model_identities, capabilities):
    """The evaluator supplies an explicit immutable identity/authorization plan.

    Roots must equal the explicitly declared corpus roots, never ancestors.
    Cap is per request, not the total corpus size. Capabilities are declarations,
    model identity is observed metadata; neither proves provider consumption.
    """
    raw = Path(manifest_path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == manifest_sha256, 'manifest_hash_mismatch')
    def roots(values):
        require(bool(values), 'empty_media_roots')
        result=[]
        for value in values:
            p=Path(value)
            require(p.is_absolute() and '..' not in p.parts, 'root_traversal')
            require(not p.is_symlink() and p.is_dir(), 'invalid_corpus_root')
            require(p.resolve()!=Path('/'), 'unrestricted_root')
            result.append(p.resolve())
        return result
    declared=roots(corpus_roots);configured=roots(configured_roots)
    require(set(declared)==set(configured), 'unexpected_root_expansion_or_mismatch')
    require(acl_scope in authorized_acl_scopes, 'unauthorized_acl_scope')
    require(rerank_mode in {'all','leaders','none'}, 'invalid_rerank_mode')
    require(not native_reranker or rerank_mode=='all', 'required_native_reranker_not_all')
    require(not native_reader or reader_enabled, 'required_native_reader_disabled')
    require(not native_reader or 0 < maximum_images_per_request <= image_cap, 'reader_image_capacity')
    rows=[json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    manifest={r['item_id']:r for r in rows}
    require(len(rows)==len(manifest), 'duplicate_source_identity')
    # Validate every source content hash, not just the images selected for smoke.
    for cid,row in manifest.items():
        require(cid==row['modality'].lower()+':'+row['source_id'], 'source_identity_mismatch')
        if not row.get('image_path'):
            require(hashlib.sha256(row.get('content','').encode()).hexdigest()==row['source_hash_sha256'], 'source_hash_mismatch')
    images={}
    require(not (native_reranker or native_reader) or bool(intended_image_ids), 'required_native_images_undeclared')
    require(len(intended_image_ids)==len(set(intended_image_ids)), 'duplicate_intended_image')
    for cid in intended_image_ids:
        require(cid in manifest and cid in authorized_source_ids, 'unauthorized_source')
        row=manifest[cid]
        require(row['modality']=='IMAGE' and row.get('image_path'), 'missing_media')
        p=Path(row['image_path'])
        require(p.is_absolute() and '..' not in p.parts, 'image_path_traversal')
        real=p.resolve()
        require(any(root in real.parents for root in configured), 'unauthorized_resolved_path')
        require(real.is_file(), 'missing_media')
        identity=image_identity(real.read_bytes())
        require(identity['sha256']==row['source_hash_sha256'], 'image_hash_mismatch')
        if row.get('acl_scope') is not None:
            require(row['acl_scope']==acl_scope, 'source_acl_mismatch')
        images[cid]=identity
    require(bool(model_pins), 'model_pins_undeclared')
    for endpoint,(model,revision) in model_pins.items():
        data=model_identities.get(endpoint,{}).get('data',[])
        require(any(r.get('id')==model and (r.get('revision')==revision or r.get('model_revision')==revision or Path(r.get('root','')).name==revision)
                    for r in data), 'model_pin_mismatch:'+endpoint)
    require(not native_reranker or capabilities.get('reranker_native_images') is True, 'reranker_capability_undeclared')
    require(not native_reader or capabilities.get('reader_native_images') is True, 'reader_capability_undeclared')
    require(capabilities.get('visual_embeddings') is True, 'visual_embedding_capability_undeclared')
    return {'schema':'omni-native-preflight-v1','status':'PASS','manifest_sha256':manifest_sha256,
            'roots':[str(p) for p in configured], 'acl_scope':acl_scope,
            'modes':{'visual_embedding_retrieval':True,'native_reranker':native_reranker,'native_reader':native_reader},
            'rerank_mode':rerank_mode,'image_cap':image_cap,'maximum_images_per_request':maximum_images_per_request,
            'model_pins':model_pins,'capabilities_declared':capabilities,'images':images,
            'provider_consumption':'UNOBSERVABLE'}


def payload_identity(payload):
    """Return privacy-safe wire observations; reject paths/non-native URLs."""
    images=[];types=[]
    def walk(value):
        if isinstance(value,dict):
            if 'type' in value: types.append(value['type'])
            if value.get('type')=='image_url':
                uri=value['image_url']['url']
                require(isinstance(uri,str) and uri.startswith('data:image/'), 'non_native_image_payload')
                prefix,encoded=uri.split(',',1)
                require(prefix.endswith(';base64'), 'invalid_image_encoding')
                identity=image_identity(base64.b64decode(encoded,validate=True))
                require(prefix[5:-7]==identity['mime'], 'payload_content_type_mismatch')
                images.append(identity)
            for v in value.values():walk(v)
        elif isinstance(value,list):
            for v in value:walk(v)
    walk(payload)
    return {'payload_types':types,'images':images,'model':payload.get('model'),
            'provider_consumption':'UNOBSERVABLE'}


def verify_wire(ids, observation, gate, *, required=True):
    expected=[gate['images'][cid]['sha256'] for cid in ids]
    actual=[image['sha256'] for image in observation['images']]
    require(expected==actual, 'missing_or_reordered_native_payload')
    require(not required or bool(actual), 'required_native_payload_missing')
    return {'candidate_ids':ids,'attachment_count':len(actual),'sha256':actual,
            'identity_verified':True,'provider_consumption':'UNOBSERVABLE'}


def runtime_gate():
    """Explicit isolated-evaluation opt-in. Never authorize or broaden roots."""
    filename=os.environ.get('MMR_NATIVE_MEDIA_GATE_FILE','').strip()
    if not filename:
        return None
    gate=json.loads(Path(filename).read_text())
    require(gate.get('status')=='PASS','runtime_preflight_not_passed')
    require(os.environ.get('MMR_CORPUS_MEDIA_CHECK','1')=='1','runtime_media_check_disabled')
    require(set(os.environ.get('MMR_MEDIA_ROOTS','').split(os.pathsep))==set(gate['roots']),'runtime_root_mismatch')
    return gate


def guard_payload(payload, stage, expected_ids=None):
    gate=runtime_gate()
    if not gate or not gate['modes'].get('native_'+stage):
        return
    observation=payload_identity(payload)
    if expected_ids is not None:
        verify_wire(expected_ids,observation,gate)
    else:
        allowed={v['sha256'] for v in gate['images'].values()}
        require(bool(observation['images']),'required_native_payload_missing')
        require(all(v['sha256'] in allowed for v in observation['images']),'unauthorized_payload_hash')
        require(len(observation['images'])<=gate['image_cap'],'reader_image_capacity')


def guard_reader_media(evidence, media):
    gate=runtime_gate()
    if not gate or not gate['modes']['native_reader']:
        return
    from src.gateway.base import encode_image_to_data_uri
    ids=[str(e.candidate_id) for e in evidence if str(e.modality).upper()=='IMAGE']
    require(len(ids)<=gate['image_cap'],'reader_image_capacity')
    for path in media:
        p=Path(path).resolve()
        require(any(Path(root) in p.parents for root in gate['roots']),'unauthorized_resolved_path')
    try:
        payload={'parts':[{'type':'image_url','image_url':{'url':encode_image_to_data_uri(path)}} for path in media]}
    except (FileNotFoundError,OSError) as exc:
        raise MediaIntegrityError('missing_media') from exc
    verify_wire(ids,payload_identity(payload),gate)
