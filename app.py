"""Local-only browser demo. Load only model files you created and trust."""
import argparse, html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs
import joblib
ROOT=Path(__file__).resolve().parent

def predict_text(bundle, text):
    if not isinstance(text,str) or not text.strip(): raise ValueError('Enter some text first.')
    if len(text)>5000: raise ValueError('Text must contain at most 5,000 characters.')
    model=bundle['pipeline']; vector=model.named_steps['tfidf'].transform([text])
    if vector.nnz==0: raise ValueError('No known English text features found. Try a more detailed sentence.')
    return str(model.predict([text])[0])

def render(text='', result='', error='', demo=False):
    e=html.escape
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sentiment Analysis</title><style>
    *{{box-sizing:border-box}} body{{margin:0;background:#f0f4f8;color:#172b41;font:16px system-ui,sans-serif}} main{{max-width:760px;margin:48px auto;padding:36px;background:white;border:1px solid #d7e0ea;border-radius:14px}} .kicker{{font-size:12px;letter-spacing:2px;font-weight:700;color:#456781}} h1{{font-size:34px;margin:12px 0}} p{{line-height:1.6}} label{{display:block;font-weight:600;margin-top:24px}} textarea{{width:100%;min-height:145px;margin:10px 0 16px;padding:14px;border:1px solid #9bafc1;border-radius:8px;font:inherit;resize:vertical}} button{{background:#174d77;color:white;padding:12px 24px;font:inherit;border:0;border-radius:7px;cursor:pointer}} .notice{{padding:12px;background:#fff4d8;border-left:4px solid #b28225;font-size:14px}} .result{{padding:16px;margin-top:20px;border:1px solid #d7e0ea;border-radius:8px}} .error{{color:#a02b20}} footer{{margin-top:24px;font-size:13px;color:#52677a}} @media(max-width:800px){{main{{margin:16px;padding:24px}}}}
    </style></head><body><main><div class="kicker">NLP / MACHINE LEARNING</div><h1>Sentiment Analysis</h1><p>Classify English text as positive, negative or neutral using TF-IDF and a linear classifier.</p>{'<div class="notice">Demo model trained on fictional examples. Predictions are not reliable real-world sentiment assessments.</div>' if demo else '<div class="notice">Educational model. Results may be unreliable outside the training domain.</div>'}<form method="POST"><label for="text">Enter a review or social post</label><textarea id="text" name="text" maxlength="5000" required placeholder="Type a sentence here…">{e(text)}</textarea><button type="submit">Analyze sentiment</button></form>{f'<div class="result"><strong>Predicted sentiment:</strong> {e(result.title())}</div>' if result else ''}{f'<p class="error" role="alert">{e(error)}</p>' if error else ''}<footer>Local browser interface • No text stored by this application • Model predictions are approximate.</footer></main></body></html>'''

def handler_for(bundle):
    demo=bundle['metadata']['dataset']=='synthetic demo'
    class Handler(BaseHTTPRequestHandler):
        def send_page(self, page, status=200):
            body=page.encode('utf-8'); self.send_response(status); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if self.path!='/': self.send_error(404); return
            self.send_page(render(demo=demo))
        def do_POST(self):
            if self.path!='/': self.send_error(404); return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=100000: raise ValueError('Invalid request size.')
                text=parse_qs(self.rfile.read(length).decode('utf-8'),keep_blank_values=True).get('text',[''])[0]
                result=predict_text(bundle,text); self.send_page(render(text,result,demo=demo))
            except (ValueError,UnicodeError) as exc: self.send_page(render(error=str(exc),demo=demo),400)
            except LookupError: self.send_page(render(error='WordNet is missing. Install the required NLTK corpus.',demo=demo),503)
    return Handler

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true'); p.add_argument('--port',type=int,default=8000); a=p.parse_args()
    path=ROOT/'outputs'/('demo' if a.demo else 'real')/'sentiment_model.joblib'
    if not path.exists(): p.error('Model not found. Train it first, or use --demo.')
    bundle=joblib.load(path)
    print(f'Open http://127.0.0.1:{a.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',a.port),handler_for(bundle)).serve_forever()
