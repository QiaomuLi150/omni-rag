"""CPU tests: diagnostic observation must not alter compressed backend replies."""
import gzip
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import threading
import httpx
import pytest
from bench.omni_pilot import PilotProxy
from research.experiments.post_m16_final_acceptance import observe_response_json


@pytest.mark.parametrize('compressed',[False,True])
def test_response_inspection_preserves_native_bytes_and_headers(compressed):
    source={'result':{'points':[{'id':1,'payload':{'item_id':'source-1'}}]}}
    original=json.dumps(source).encode();body=gzip.compress(original) if compressed else original
    before=bytes(body);headers={'Content-Encoding':'gzip'} if compressed else {}
    saved=dict(headers);row={};seen=[]
    observe_response_json(row,body,headers,seen.append)
    assert seen==[source] and row['response_observation_status']=='RECORDED'
    assert body==before and headers==saved


def test_observer_failure_is_unavailable_telemetry_not_transport_failure():
    row={};body=gzip.compress(b'{"result":"valid"}')
    def broken(data):raise RuntimeError('observer failed')
    observe_response_json(row,body,{'content-encoding':'gzip'},broken)
    assert row['response_observation_status']=='UNAVAILABLE'
    assert 'RuntimeError' in row['response_observation_error']
    assert gzip.decompress(body)==b'{"result":"valid"}'


def test_compressed_http_reply_survives_a_failing_proxy_observer():
    body=gzip.compress(b'{"result":{"points":[]},"status":"ok"}')
    class Backend(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_POST(self):
            self.rfile.read(int(self.headers.get('Content-Length','0')))
            self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Encoding','gzip');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    server=ThreadingHTTPServer(('127.0.0.1',0),Backend)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    row={}
    class Observed(PilotProxy):
        def _forward(self,method,h,data):
            status,raw,headers=super()._forward(method,h,data)
            observe_response_json(row,raw,headers,lambda value:(_ for _ in ()).throw(ValueError('inspection failure')))
            assert raw==body
            return status,raw,headers
    proxy=Observed('qdrant-fake',0,('127.0.0.1',server.server_address[1]),1,read_only=True).start()
    try:
        response=httpx.post(f'http://127.0.0.1:{proxy.port}/collections/fake/points/query',json={})
        assert response.status_code==200 and response.json()=={'result':{'points':[]},'status':'ok'}
        assert row['response_observation_status']=='UNAVAILABLE' and proxy.snapshot()['forwarded']==1
    finally:
        proxy.stop();server.shutdown();server.server_close()
