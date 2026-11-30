"""Generate anonymous normal ASDU headers at a supplied event count."""
import argparse,csv
from pathlib import Path
from acceptance import load_reference
from flow_model import CountModel
from couple import ConditionalHeaders
from reference import FIELDS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--events',type=int,required=True)
    p.add_argument('--seed',default='event-normal-demo-20261125')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.events<=0:p.error('positive event count required')
    here=Path(__file__).parent
    norm=load_reference(here/'reference.json')['site_normal']['train']
    nums=CountModel(here/'numix.npz').draw(args.events,args.seed+'/numix')
    headers=ConditionalHeaders(norm).draw(nums,args.seed+'/conditional-header')
    with args.out.open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['event_index',*FIELDS]);w.writerows((i,*h) for i,h in enumerate(headers,1))
if __name__=='__main__':main()
