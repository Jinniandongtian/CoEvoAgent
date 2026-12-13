"""Install the exact upstream Playwright Chromium archive using resumable ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import time
import zipfile
import requests
root=Path('/root/autodl-tmp/browser-download');root.mkdir(exist_ok=True)
url='https://storage.googleapis.com/chrome-for-testing-public/159.0.8154.6/linux64/chrome-linux64.zip'
size=208987836;chunk=1<<20
starts=list(range(0,size,chunk))
def fetch(start):
 end=min(start+chunk,size)-1;p=root/f'part-{start}'
 if p.exists() and p.stat().st_size==end-start+1:return
 for attempt in range(8):
  try:
   with requests.get(url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(15,60)) as r:
    r.raise_for_status()
    if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise ValueError('range mismatch')
    with p.open('wb') as out:
     for data in r.iter_content(1<<18):out.write(data)
   if p.stat().st_size!=end-start+1:raise ValueError('short range')
   return
  except Exception:
   if attempt==7:raise
   time.sleep(min(2**attempt,10))
with ThreadPoolExecutor(max_workers=16) as pool:
 for i,_ in enumerate(pool.map(fetch,starts)):
  if i%32==0:print('parts',i+1,'/',len(starts),flush=True)
archive=root/'chrome-linux64.zip'
with archive.open('wb') as out:
 for start in starts:out.write((root/f'part-{start}').read_bytes())
target=Path('/root/.cache/ms-playwright/chromium-1255');target.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(archive) as z:
 if z.testzip() is not None:raise ValueError('archive CRC failure')
 for info in z.infolist():
  path=target/info.filename
  if not path.resolve().is_relative_to(target.resolve()):raise ValueError('unsafe archive path')
  z.extract(info,target)
  if not info.is_dir():path.chmod((info.external_attr>>16)&0o777 or 0o644)
# Same marker written by Playwright after a successful verified archive extraction.
(target/'INSTALLATION_COMPLETE').touch()
print('BROWSER_ARCHIVE_COMPLETE',flush=True)
