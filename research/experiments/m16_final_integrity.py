"""Reconstruct and hash requests offline; never resends inference."""
try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.experiments.m16_final_study import BASE,ARCHIVE,REPO,ROOT,FROZEN,environment,materials,reconstruct,CLOSED_PROTOCOL,PINS
from research.experiments.m16t_cross_source_selection import write_json
from src.gateway.base import encode_image_to_data_uri
from src.gateway.typed_answer_contract import CONTRACT_ANSWER_ONLY,response_format


def main():
    environment();req,_,manifest=materials();plan=json.loads((BASE/'plan.json').read_text());feas=json.loads((BASE/'feasibility.json').read_text())
    wire=json.loads((BASE/'wire/reader_0.json').read_text());by_id={r['request_id']:r for r in wire};rows=[]
    for q in plan['qids']:
        gold,_=reconstruct(req[q]['question'],feas[q]['selected_ids'],manifest,False)
        calls={'gold_only':gold,'closed_book':{'prompt':CLOSED_PROTOCOL+req[q]['question'],'media':[],
             'max_tokens':feas[q]['max_tokens'],'temperature':0.0,'response_format':response_format(CONTRACT_ANSWER_ONLY)}}
        for arm,call in calls.items():
            content=[{'type':'image_url','image_url':{'url':encode_image_to_data_uri(path)}} for path in call['media']]
            content.append({'type':'text','text':call['prompt']})
            payload={'model':PINS[8003][0],'messages':[{'role':'user','content':content}],
                     'max_tokens':call['max_tokens'],'temperature':0.0,'response_format':call['response_format']}
            row=by_id[f'm16final_0_{arm}_{q}']
            matched=hashlib.sha256(json.dumps(payload,allow_nan=False).encode()).hexdigest()==row['request_sha256']
            assert matched,(q,arm)
            rows.append({'qid':q,'arm':arm,'full_request_sha256_matches':matched,'native_count':len(call['media']),
                         'prompt_sha256':hashlib.sha256(call['prompt'].encode()).hexdigest()})
    write_json(ARCHIVE/'request_integrity_summary.json',{'matched':len(rows),'intended':400,'rows':rows,
        'native_images':sum(r['native_count'] for r in rows),'gold_answers_in_constructor':False,
        'unavailable_first_answer_not_reconstructed':True,'provider_consumption':'UNOBSERVABLE'})
    immutable=[]
    for path in [REPO/'docs/sdd/omni/m16y/artifact_inventory.json',REPO/'docs/sdd/omni/m16z/artifact_inventory.json']:
        records=json.loads(path.read_text())
        bad=[r['path'] for r in records if not Path(r['path']).exists() or hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()!=r['sha256']]
        immutable.append({'inventory':str(path),'checked':len(records),'mismatches':bad});assert not bad
    write_json(ARCHIVE/'historical_integrity.json',immutable)
    write_json(ARCHIVE/'configuration_snapshot.json',{'current_head':'a3e6d5b861634727363e52819ea0a2b02fe74b0b',
        'files':{name:hashlib.sha256((REPO/name).read_bytes()).hexdigest() for name in [
            'config/runtime.env','config/model_services.yaml','src/gateway/production_controller.py',
            'src/gateway/native_audio.py','src/gateway/native_media_integrity.py','src/gateway/typed_answer_contract.py',
            'src/omni/multichannel.py','api/routes/search.py','api/admission.py','api/omni_app.py']},
        'venv_python': str(python_bin()),
        'production_files_modified':False})
    print(json.dumps({'wire_requests_verified':len(rows),'native_images':sum(r['native_count'] for r in rows),'historical_inventories':immutable},indent=2))


if __name__=='__main__':main()
