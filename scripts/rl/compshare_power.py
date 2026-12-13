"""Narrow CompShare driver; never prints raw SDK responses or credentials."""
import argparse
import json
import logging
from pathlib import Path
import sys


def get_instance(api, config):
    response=api.invoke('DescribeCompShareInstance',{'Region':config['region'],'UHostIds':[config['instance_id']]})
    rows=response.get('UHostSet',[])
    if len(rows)!=1 or rows[0].get('UHostId')!=config['instance_id']:
        raise ValueError('Instance identity mismatch')
    instance=rows[0]
    if instance.get('State')=='Running' and config['expected_ip'] not in {x.get('IP') for x in instance.get('IPSet',[])}:
        raise ValueError('Instance IP mismatch')
    if instance.get('Zone')!=config['zone']:
        raise ValueError('Instance zone mismatch')
    return instance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['status','stop','inspect','schedule'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--stop-at',type=int)
    args=parser.parse_args()
    # SDK defaults log response bodies including instance passwords. Disable it
    # before client construction, not merely before printing selected fields.
    logging.disable(logging.CRITICAL)
    from dotenv import dotenv_values
    from ucloud.client import Client
    config=json.loads(Path(args.config).read_text())
    keys=dotenv_values(config['credential_file'])
    client=Client({'region':config['region'],'public_key':keys['COMPSHARE_PUBLIC_KEY'],
        'private_key':keys['COMPSHARE_PRIVATE_KEY'],'base_url':'https://api.compshare.cn'})
    api=client.ucompshare()
    instance=get_instance(api,config)
    state=instance['State'].upper()
    if args.action=='status':
        print(state)
    elif args.action=='inspect':
        print(json.dumps({k:instance.get(k) for k in ['UHostId','Region','Zone','State','IsSpot','SchedulerStopTime']}))
    elif args.action=='stop':
        if state=='RUNNING':
            api.invoke('StopCompShareInstance',{'Region':config['region'],'Zone':config['zone'],'UHostId':config['instance_id']})
        elif state not in {'STOPPING','STOPPED'}:
            raise ValueError('Instance not in a stoppable state')
        print('STOP_REQUESTED')
    else:
        import time
        if args.stop_at is None or args.stop_at < time.time()+300:
            raise ValueError('Scheduled stop must be at least five minutes ahead')
        projects=client.invoke('GetProjectList',{})['ProjectSet']
        defaults=[p for p in projects if p.get('IsDefault')]
        selected=defaults or projects if len(projects)==1 else defaults
        if len(selected)!=1:
            raise ValueError('Cannot unambiguously select project')
        api.invoke('UpdateCompShareStopScheduler',{'Region':config['region'],'Zone':config['zone'],
            'UHostId':config['instance_id'],'ProjectId':selected[0]['ProjectId'],'SchedulerStopTime':args.stop_at})
        check=get_instance(api,config)
        if check.get('SchedulerStopTime') != args.stop_at:
            raise ValueError('Platform did not confirm scheduled shutdown')
        print(json.dumps({'scheduled_stop_confirmed':args.stop_at}))

if __name__=='__main__':
    try:main()
    except Exception as error:
        print('CompShare driver failed: '+type(error).__name__,file=sys.stderr)
        sys.exit(1)
