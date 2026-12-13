"""Read-only RL log synchronization from configured SSH machines."""
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

PROFILES = {
    'autodl': ('AutoDL', 'configs/rl/webshop_v1/config.json'),
    'youyun': ('优云', 'configs/rl/youyun_config.json'),
}

# Metadata only: no weights or credentials are inspected by remote discovery.
DISCOVER = '''import json,pathlib,sys
root=pathlib.Path(sys.argv[1])/'logs'
rows=[]
for p in sorted(root.iterdir()):
 if p.is_symlink() or not p.name.startswith(('rl_','eval_rl_')): continue
 if p.is_file():
  if p.suffix=='.log': rows.append({'name':p.name,'kind':'file'})
 elif p.is_dir():
  try: run_id=json.loads((p/'run_config.json').read_text()).get('run_id')
  except (OSError,ValueError): run_id=None
  rows.append({'name':p.name,'kind':'directory','run_id':run_id})
print(json.dumps(rows))
'''


def sync_rl_logs(project_root, logs_dir, reports_dir, *, server='autodl', include_images=False):
    label, config = PROFILES[server]
    cfg = json.loads((Path(project_root) / config).read_text())
    srv = cfg.get('server') or {}
    host, user = str(srv.get('host') or ''), str(srv.get('user') or 'root')
    port = int(srv.get('port') or 22)
    workdir = str(srv.get('workdir') or '').rstrip('/')
    alias = str(srv.get('ssh_alias') or '')
    if not host or not workdir.startswith('/') or not 1 <= port <= 65535:
        raise ValueError('远程 host/workdir/port 配置无效')
    for value in (host, user, alias):
        if value and (value.startswith('-') or not re.fullmatch(r'[A-Za-z0-9_.@-]+', value)):
            raise ValueError('远程 SSH 配置无效')
    target = alias or f'{user}@{host}'
    ssh = ['ssh', '-p', str(port), '-o', 'ConnectTimeout=8', '-o', 'BatchMode=yes',
           '-o', 'StrictHostKeyChecking=accept-new']
    excludes = ['--exclude=' + pattern for pattern in (
        '*.safetensors','*.bin','*.pt','*.pth','adapter/','__pycache__/',
        '.env*','*.pem','*.key','*migration_key*','*.mp4','*.webm','*.tmp-*','.writing-*/')]
    if not include_images:
        excludes += ['--exclude=*.png','--exclude=*.jpg','--exclude=*.jpeg']
    transport = ['rsync', '-az', '--delay-updates', '--safe-links', '-e', shlex.join(ssh), *excludes]
    logs_dir, reports_dir = Path(logs_dir), Path(reports_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    # Keep the existing AutoDL report layout; isolate new machine diagnostics.
    dep_target = reports_dir if server == 'autodl' else reports_dir / ('remote_' + server)
    dep_target.mkdir(parents=True, exist_ok=True)
    synced, errors = [], []

    def run(command, timeout):
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
            if result.returncode:
                return None, (result.stderr or result.stdout or 'command failed').strip()[:300]
            return result.stdout, None
        except (OSError, subprocess.TimeoutExpired) as error:
            return None, str(error)[:300]

    def pull(remote, local, name):
        _, error = run([*transport, f'{target}:{shlex.quote(remote)}', str(local)], 180)
        if error:
            errors.append(f'{name}: {error}')
            return False
        synced.append(name)
        return True

    output, error = run([*ssh, target, 'python3 -c ' + shlex.quote(DISCOVER) + ' ' + shlex.quote(workdir)], 30)
    if error:
        raise RuntimeError('SSH 日志列表获取失败: ' + error)
    try:
        entries = json.loads(output)
        if not isinstance(entries, list):
            raise ValueError('expected list')
    except ValueError as error:
        raise RuntimeError('远程日志列表格式错误') from error

    pull(workdir + '/deployment_reports/', str(dep_target) + '/', 'deployment_reports')
    for entry in entries:
        name = entry.get('name', '')
        if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', name) or '..' in name:
            errors.append('跳过无效远程名称')
            continue
        destination = logs_dir / name
        if entry.get('kind') == 'directory':
            if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
                errors.append(f'{name}: 本地目标类型冲突')
                continue
            metadata = destination / 'run_config.json'
            if metadata.exists():
                try:
                    local_id = json.loads(metadata.read_text()).get('run_id')
                except (OSError, ValueError):
                    errors.append(f'{name}: 本地 run_config.json 无法读取')
                    continue
                if local_id != entry.get('run_id'):
                    errors.append(f'{name}: 同名实验 run_id 不同，已跳过以避免覆盖')
                    continue
            destination.mkdir(exist_ok=True)
            pull(workdir + '/logs/' + name + '/', str(destination) + '/', 'logs/' + name)
        elif entry.get('kind') == 'file' and name.endswith('.log'):
            if destination.is_symlink() or destination.is_dir():
                errors.append(f'{name}: 本地目标类型冲突')
                continue
            pull(workdir + '/logs/' + name, destination, 'logs/' + name)
    if not synced and errors:
        raise RuntimeError('; '.join(errors))
    return {'ok': not errors, 'server': server, 'server_label': label, 'synced': synced,
            'warnings': errors, 'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')}
