"""One-shot authorized migration; validates hashes and always revokes its key."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import shlex
import hashlib
import time

key=Path('/root/autodl-tmp/youyun_migration_key')
ssh=['ssh','-p','36327','-i',str(key),'-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=10','root@autodl.example']
base='/root/autodl-tmp/SkillWeaver/logs/rl_grpo_v2_384_oom_retry/checkpoints/round_020'
target=Path(base); chunk=1<<20
files=['adapter/README.md','adapter/adapter_config.json','adapter/adapter_model.safetensors','complete.json','training_state.pt']
try:
 for name in files:
  src=base+'/'+name;dst=target/name;dst.parent.mkdir(parents=True,exist_ok=True)
  info=subprocess.check_output(ssh+['stat -c %s '+shlex.quote(src)],text=True,timeout=60);size=int(info)
  expected=subprocess.check_output(ssh+['sha256sum '+shlex.quote(src)],text=True,timeout=45).split()[0]
  if dst.exists() and dst.stat().st_size==size and hashlib.sha256(dst.read_bytes()).hexdigest()==expected:
   print('ALREADY_VERIFIED',name,flush=True);continue
  def fetch(start):
   count=min(chunk,size-start);part=dst.with_name(dst.name+f'.sshpart-{start}')
   if part.exists() and part.stat().st_size==count:return part
   for attempt in range(8):
    try:
     with part.open('wb') as out:
      subprocess.run(ssh+['dd if='+shlex.quote(src)+f' bs=1048576 skip={start//1048576} count=1 status=none'],stdout=out,check=True,timeout=45)
     if part.stat().st_size!=count:raise ValueError('short part')
     return part
    except Exception:
     if attempt==7:raise
     time.sleep(2**attempt)
  offsets=list(range(0,size,chunk))
  with ThreadPoolExecutor(max_workers=4) as pool:
   for i,_ in enumerate(pool.map(fetch,offsets)):
    if i%16==0:print(name,'parts',i+1,'/',len(offsets),flush=True)
  stage=dst.with_name(dst.name+'.migrating');h=hashlib.sha256()
  with stage.open('wb') as out:
   for start in offsets:
    part=dst.with_name(dst.name+f'.sshpart-{start}')
    with part.open('rb') as inp:
     for data in iter(lambda:inp.read(4<<20),b''):out.write(data);h.update(data)
  if h.hexdigest()!=expected:raise ValueError('SHA256 mismatch '+name)
  stage.replace(dst)
  for start in offsets:dst.with_name(dst.name+f'.sshpart-{start}').unlink()
  print('VERIFIED',name,h.hexdigest(),flush=True)
 print('MIGRATION_COMPLETE',flush=True)
finally:
 # Remove only the dedicated one-shot public key; preserve all other authorizations.
 command="sed -i '/ skillweaver-youyun-migration$/d' /root/.ssh/authorized_keys"
 try:
  subprocess.run(ssh+[command],check=True,timeout=60)
  key.unlink(missing_ok=True); key.with_suffix('.pub').unlink(missing_ok=True)
  print('MIGRATION_KEY_REVOKED',flush=True)
 except Exception as error:
  print('CLEANUP_REQUIRES_ATTENTION',str(error),flush=True)
