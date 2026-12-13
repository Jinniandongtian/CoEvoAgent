"""Start local-only WebShop and dashboard services on the Youyun deployment."""
from pathlib import Path
import json
import os
import subprocess
import urllib.request
import time

root = Path('/root/autodl-tmp/SkillWeaver')
folder = root / 'deployment_reports/youyun'
folder.mkdir(exist_ok=True)
env = dict(os.environ, DOCKER='1', PYTHONUNBUFFERED='1')
python = '/root/autodl-tmp/sw-venv/bin/python'
services = [('webshop', 'benchmarks.webshop_server:app', 8003, '/__webshop/tasks?split=train'),
            ('dashboard', 'dashboard.app:app', 8001, '/')]
for name, app, port, endpoint in services:
    url = f'http://127.0.0.1:{port}{endpoint}'
    try:
        urllib.request.urlopen(url, timeout=3).close()
        print(name, 'already healthy')
        continue
    except Exception:
        pass
    with (folder / (name + '.log')).open('ab', buffering=0) as log:
        proc = subprocess.Popen([python, '-m', 'uvicorn', app, '--host', '127.0.0.1', '--port', str(port)],
                                cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    (folder / (name + '.pid')).write_text(str(proc.pid))
    for _ in range(60):
        if proc.poll() is not None:
            raise RuntimeError(f'{name} exited with {proc.returncode}; inspect service log')
        try:
            urllib.request.urlopen(url, timeout=3).close()
            print(name, 'healthy', proc.pid)
            break
        except Exception:
            time.sleep(1)
    else:
        raise RuntimeError(name + ' did not become healthy')
