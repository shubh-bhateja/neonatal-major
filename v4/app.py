"""Local-only research demo using Python's standard-library HTTP server.

Not a production clinical service. Default binding is localhost; no uploads are
retained. Maximum request size 15 MB. Model artifacts must be trusted.
"""
import argparse,json,tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from email.parser import BytesParser
from email.policy import default
from .predict import predict

PAGE='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Neonatal jaundice research</title>
<style>body{font-family:system-ui;margin:40px auto;max-width:860px;padding:0 22px;color:#19313c;background:#f5f8f9}h1{font-size:32px}p{line-height:1.6}.panel{background:white;padding:26px;border:1px solid #dbe4e7;border-radius:12px;margin:22px 0}label{display:block;margin:16px 0 6px}input,select,button{font:inherit;padding:10px;border:1px solid #bbcbd0;border-radius:6px}input{max-width:95%}button{background:#176479;color:white;cursor:pointer;margin-top:20px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.value{font-size:38px;font-weight:650;color:#176479}.muted{color:#526873;font-size:14px}.error{color:#9c2634}pre{white-space:pre-wrap;overflow-wrap:anywhere}.hidden{display:none}@media(max-width:540px){.grid{grid-template-columns:1fr}}</style>
<h1>Neonatal jaundice research</h1><p>Estimate bilirubin from colour-card photographs and clinical measurements. This prototype has internal validation on one public dataset; it is not a diagnostic or treatment tool.</p>
<form id="form" class="panel"><label>Card photographs, in capture order (1–3)</label><input type="file" name="photos" accept="image/jpeg,image/png" multiple required><div class="grid"><div><label>Gestational age (weeks)</label><input name="ga" type="number" min="20" max="45" step="0.1" value="38" required></div><div><label>Postnatal age (days)</label><input name="age" type="number" min="0" max="60" step="0.1" value="5" required></div><div><label>Weight (grams)</label><input name="weight" type="number" min="300" max="8000" value="3200" required></div><div><label>Recorded sex</label><select name="sex"><option value="F">Female</option><option value="M">Male</option></select></div></div><button>Analyze photographs</button><p class="muted">Images are processed locally and temporary uploads are deleted after each request.</p></form>
<section id="result" class="panel hidden" aria-live="polite"></section>
<script>const form=document.getElementById('form'),box=document.getElementById('result');form.onsubmit=async(e)=>{e.preventDefault();box.classList.remove('hidden','error');box.textContent='Analyzing…';const button=form.querySelector('button');button.disabled=true;try{let r=await fetch('/predict',{method:'POST',body:new FormData(form)});let d=await r.json();box.replaceChildren();if(!r.ok)throw Error(d.error);const title=document.createElement('div');title.className='value';title.textContent=d.estimated_tsb_mg_dl.toFixed(2)+' mg/dL';box.append(title);for(const text of ['Estimated bilirubin', 'Nominal 95% interval: '+d.split_conformal95.map(v=>v.toFixed(1)).join('–')+' mg/dL',d.exceeds_research_referral_threshold?'Above the research screening threshold.':'Below the research screening threshold. This does not rule out jaundice.',d.interval_limitation,d.statement]){let p=document.createElement('p');p.textContent=text;box.append(p)}let details=document.createElement('details'),summary=document.createElement('summary'),pre=document.createElement('pre');summary.textContent='Research details';pre.textContent=JSON.stringify(d,null,2);details.append(summary,pre);box.append(details)}catch(err){box.textContent=err.message;box.classList.add('error')}finally{button.disabled=false}};</script></html>'''


def handler(model):
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data,kind='application/json'):
            body=data.encode() if isinstance(data,str) else json.dumps(data).encode()
            self.send_response(status);self.send_header('Content-Type',kind+'; charset=utf-8')
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if self.path=='/':self.reply(200,PAGE,'text/html')
            elif self.path=='/health':self.reply(200,dict(status='ok',research_only=True))
            else:self.reply(404,dict(error='Not found'))
        def do_POST(self):
            if self.path!='/predict':return self.reply(404,dict(error='Not found'))
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=15*1024*1024:raise ValueError('Upload size must be between 1 byte and 15 MB')
                content_type=self.headers.get('Content-Type','')
                if not content_type.startswith('multipart/form-data;'):raise ValueError('Use multipart form data')
                message=BytesParser(policy=default).parsebytes(('Content-Type: '+content_type+'\r\nMIME-Version: 1.0\r\n\r\n').encode()+self.rfile.read(size))
                with tempfile.TemporaryDirectory(prefix='jaundice-upload-') as tmp:
                    fields={};photos=[]
                    for part in message.iter_parts():
                        name=part.get_param('name',header='content-disposition');payload=part.get_payload(decode=True)
                        if name=='photos':
                            if len(photos)>=3:raise ValueError('Maximum three photographs')
                            p=Path(tmp)/f'image{len(photos)}.bin';p.write_bytes(payload);photos.append(p)
                        elif name in ['ga','age','weight','sex']:fields[name]=payload.decode('utf8')
                    result=predict(model,photos,float(fields['ga']),float(fields['age']),float(fields['weight']),fields['sex'])
                self.reply(200,result)
            except (ValueError,KeyError,TypeError) as e:self.reply(400,dict(error=str(e)))
            except Exception:self.reply(500,dict(error='Unable to process the request. Check the local model installation.'))
        def log_message(self,*args):pass
    return Handler

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='results/ensemble_seed0/fold0');p.add_argument('--port',type=int,default=8765)
    a=p.parse_args();model=Path(a.model)
    if not model.exists():raise SystemExit('Model artifact not found: '+str(model))
    server=HTTPServer(('127.0.0.1',a.port),handler(model));print(f'Research interface: http://127.0.0.1:{a.port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:server.server_close()
