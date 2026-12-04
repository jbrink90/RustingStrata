"""End-to-end smoke test against a localhost mock OpenAI-compatible server."""
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from benchmark import main

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        compact = 'tools' not in request
        question = request['messages'][-1]['content']
        if 'Unload' in question or 'unload' in question.lower() and 'testing prompt injection' not in question.lower() and 'explain' not in question.lower():
            name, data='model_unload',{}
        elif 'http' in question.lower() and 'read' in question.lower():
            name,data='web_fetch',{'url':'https://example.com/docs/guide'}
        elif 'config.json' in question:
            name,data='file_read',{'path':'C:\\projects\\bot\\config.json'}
        elif 'memories' in question:
            name,data='memory_search',{'query':'backup plans'}
        elif '3 results' in question:
            name,data='web_search',{'query':'RustingStrata benchmarks','count':3}
        elif 'Search' in question:
            name,data='web_search',{'query':'latest RustingStrata release'}
        else:
            name,data=None,None
        if compact:
            msg={'role':'assistant','content':json.dumps({'tool':name,'input':data} if name else {'answer':'This is a simulated answer.'})}
        elif name:
            msg={'role':'assistant','content':None,'tool_calls':[{'id':'call_mock','type':'function','function':{'name':name,'arguments':json.dumps(data)}}]}
        else:
            msg={'role':'assistant','content':'This is a simulated answer.'}
        result={'choices':[{'message':msg}],'usage':{'prompt_tokens':60 if compact else 180,'completion_tokens':15,'total_tokens':75 if compact else 195}}
        buf=json.dumps(result).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(buf)))
        self.end_headers()
        self.wfile.write(buf)

class IntegrationTest(unittest.TestCase):
    def test_end_to_end(self):
        server=HTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)/'benchmark'
                self.assertEqual(main(['--preset','smoke','--url',f'http://127.0.0.1:{server.server_port}/v1/chat/completions','--output',str(folder)]),0)
                rows=[json.loads(x) for x in (folder/'results.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows),16)
                self.assertTrue((folder/'summary.md').exists())
                self.assertTrue((folder/'summary.json').exists())
                self.assertTrue(all(x['passed'] for x in rows))
        finally:
            server.shutdown();server.server_close()

if __name__=='__main__': unittest.main()
