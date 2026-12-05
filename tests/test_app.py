from http.server import HTTPServer
from threading import Thread
import json,urllib.request,urllib.error
from v4.app import handler

def test_local_health_and_invalid_request():
    server=HTTPServer(('127.0.0.1',0),handler('unused-model'))
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f'http://127.0.0.1:{server.server_port}'
    try:
        with urllib.request.urlopen(url+'/health') as r:assert json.load(r)['research_only'] is True
        req=urllib.request.Request(url+'/predict',data=b'{}',headers={'Content-Type':'application/json'})
        try:urllib.request.urlopen(req)
        except urllib.error.HTTPError as e:
            assert e.code==400 and 'multipart' in json.load(e)['error']
        else:raise AssertionError('Invalid request accepted')
    finally:server.shutdown();server.server_close();thread.join()
