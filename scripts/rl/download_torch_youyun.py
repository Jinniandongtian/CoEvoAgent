"""Download pinned CUDA wheel in verified-size ranges, then verify official hash."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import re
import time
import requests
from urllib.parse import unquote

root=Path('/root/autodl-tmp/wheels'); root.mkdir(exist_ok=True)
name='torch-2.1.2+cu118-cp310-cp310-linux_x86_64.whl'
url='https://mirrors.aliyun.com/pytorch-wheels/cu118/'+name.replace('+','%2B')
index=requests.get('https://download.pytorch.org/whl/cu118/torch/',timeout=60); index.raise_for_status()
links=re.findall(r'href="([^"]+)"', index.text)
link=next(link for link in links if unquote(link).split('#')[0].endswith('/'+name))
expected=link.split('#sha256=')[1]
size=2325908864
chunk=8<<20
bounds=[(n,min(n+chunk,size)-1) for n in range(0,size,chunk)]
def fetch(bound):
 start,end=bound; p=root/(name+f'.part-{start}')
 if p.exists() and p.stat().st_size==end-start+1:return p
 for trial in range(6):
  try:
   with requests.get(url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,120)) as r:
    r.raise_for_status()
    if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise ValueError('bad range')
    with p.open('wb') as out:
     for data in r.iter_content(1<<20):out.write(data)
   if p.stat().st_size!=end-start+1:raise ValueError('bad length')
   return p
  except Exception:
   if trial==5:raise
   time.sleep(2**trial)
with ThreadPoolExecutor(max_workers=32) as pool:
 for i,p in enumerate(pool.map(fetch,bounds)):
  if i%16==0:print('parts',i+1,'/',len(bounds),flush=True)
output=root/name; temp=root/(name+'.assembling');h=hashlib.sha256()
with temp.open('wb') as out:
 for bound in bounds:
  p=root/(name+f'.part-{bound[0]}')
  with p.open('rb') as inp:
   for data in iter(lambda:inp.read(8<<20),b''):out.write(data);h.update(data)
if h.hexdigest()!=expected:raise ValueError('official SHA256 mismatch')
temp.replace(output)
for p in root.glob(name+'.part-*'):p.unlink()
print('TORCH_WHEEL_VERIFIED',h.hexdigest(),flush=True)
