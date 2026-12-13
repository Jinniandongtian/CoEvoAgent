import importlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from dashboard.remote_sync import sync_rl_logs

app_module = importlib.import_module('dashboard.app')


class RemoteSyncTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        for name, path, srv in [
            ('autodl','configs/rl/webshop_v1/config.json',{'host':'autodl.example','user':'root','port':36327,'workdir':'/root/project'}),
            ('youyun','configs/rl/youyun_config.json',{'host':'192.0.2.17','ssh_alias':'youyun','port':23,'workdir':'/root/project'}),
        ]:
            p=self.root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps({'server':srv}))
        self.logs=self.root/'logs';self.reports=self.root/'reports'
        self.commands=[]
    def tearDown(self): self.temp.cleanup()
    def fake(self, command, **kwargs):
        self.commands.append(command)
        if command[0]=='ssh':
            return subprocess.CompletedProcess(command,0,json.dumps([
                {'kind':'directory','name':'rl_run','run_id':'new'},
                {'kind':'file','name':'rl_run.log'},
            ]),'')
        return subprocess.CompletedProcess(command,0,'','')
    def sync(self, **kwargs):
        return sync_rl_logs(self.root,self.logs,self.reports,**kwargs)

    def test_youyun_uses_alias_port_and_filters_large_files(self):
        with patch('dashboard.remote_sync.subprocess.run',side_effect=self.fake):
            data=self.sync(server='youyun')
        self.assertTrue(data['ok'])
        self.assertEqual(data['server_label'],'优云')
        self.assertEqual(self.commands[0][1:3],['-p','23'])
        self.assertEqual(self.commands[0][-2],'youyun')
        transfer=self.commands[-1]
        self.assertIn('--exclude=*.safetensors',transfer)
        self.assertIn('--exclude=*.pt',transfer)
        self.assertIn('--exclude=*.png',transfer)
        self.assertIn('--exclude=.env*',transfer)
        self.assertEqual(transfer[-2],'youyun:/root/project/logs/rl_run.log')
        self.assertFalse((self.logs/'rl_run.log').is_dir())
        self.assertIn('logs/rl_run.log',data['synced'])

    def test_autodl_is_preserved_and_images_are_optional(self):
        with patch('dashboard.remote_sync.subprocess.run',side_effect=self.fake):
            self.sync(server='autodl',include_images=True)
        self.assertEqual(self.commands[0][-2],'root@autodl.example')
        self.assertEqual(self.commands[0][1:3],['-p','36327'])
        self.assertNotIn('--exclude=*.png',self.commands[-1])

    def test_same_name_different_run_id_is_not_overwritten(self):
        p=self.logs/'rl_run';p.mkdir(parents=True)
        (p/'run_config.json').write_text(json.dumps({'run_id':'old'}))
        with patch('dashboard.remote_sync.subprocess.run',side_effect=self.fake):
            data=self.sync(server='youyun')
        self.assertFalse(data['ok'])
        self.assertTrue(any('run_id' in text for text in data['warnings']))
        self.assertFalse(any(c[-2].endswith('/logs/rl_run/') for c in self.commands if c[0]=='rsync'))
        self.assertEqual(json.loads((p/'run_config.json').read_text())['run_id'],'old')

    def test_connection_timeout_reports_failure(self):
        with patch('dashboard.remote_sync.subprocess.run',side_effect=subprocess.TimeoutExpired('ssh',8)):
            with self.assertRaisesRegex(RuntimeError,'SSH'):
                self.sync(server='youyun')

    def test_api_profile_selection_and_ui(self):
        with patch.object(app_module,'PROJECT_ROOT',self.root), patch.object(app_module,'LOGS_DIR',self.logs), patch.object(app_module,'RL_REPORTS_DIR',self.reports), patch('dashboard.remote_sync.subprocess.run',side_effect=self.fake):
            client=TestClient(app_module.app)
            response=client.post('/api/rl/sync-remote?server=youyun')
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.json()['server'],'youyun')
            self.assertEqual(client.post('/api/rl/sync-remote?server=unknown').status_code,422)
            self.assertIn('rlRemoteServerSelect',client.get('/').text)

if __name__=='__main__': unittest.main()
