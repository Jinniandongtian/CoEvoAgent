"""Loopback-only cache proxy for a slow package mirror, with parallel byte ranges."""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import requests
import time

CACHE = Path('/root/autodl-tmp/pip-download-cache')
CACHE.mkdir(exist_ok=True)
BASE = 'https://mirrors.aliyun.com/pypi/'

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = BASE + self.path.lstrip('/')
        try:
            if self.path.split('?')[0].endswith('.whl'):
                path = CACHE / hashlib.sha256(url.encode()).hexdigest()
                if not path.exists():
                    head = requests.head(url, timeout=30, allow_redirects=True)
                    size = int(head.headers.get('Content-Length', 0))
                    if size > 2_000_000 and head.headers.get('Accept-Ranges') == 'bytes':
                        def fetch(bounds):
                            a,b=bounds
                            for trial in range(4):
                                try:
                                    res=requests.get(url,headers={'Range':f'bytes={a}-{b}'},timeout=90)
                                    res.raise_for_status()
                                    if res.status_code!=206 or len(res.content)!=b-a+1:raise ValueError('Range size mismatch')
                                    return res.content
                                except Exception:
                                    if trial==3:raise
                                    time.sleep(2)
                        ranges=[(a,min(a+2_000_000,size)-1) for a in range(0,size,2_000_000)]
                        with ThreadPoolExecutor(24) as pool:
                            parts=list(pool.map(fetch,ranges))
                        path.write_bytes(b''.join(parts))
                    else:
                        res=requests.get(url,timeout=180);res.raise_for_status();path.write_bytes(res.content)
                self.send_response(200);self.send_header('Content-Length',str(path.stat().st_size));self.end_headers()
                with path.open('rb') as f:
                    while chunk:=f.read(1<<20):self.wfile.write(chunk)
            else:
                res=requests.get(url,timeout=60);res.raise_for_status()
                # Keep mirror-relative URLs on the loopback proxy.
                body=res.content.replace(b'http://mirrors.aliyun.com/pypi/',b'http://127.0.0.1:18765/').replace(b'https://mirrors.aliyun.com/pypi/',b'http://127.0.0.1:18765/')
                self.send_response(200);self.send_header('Content-Type',res.headers.get('Content-Type','text/html'));self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        except Exception as exc:
            self.send_error(502,str(exc))
    def log_message(self,*args):pass

ThreadingHTTPServer(('127.0.0.1',18765),Handler).serve_forever()
