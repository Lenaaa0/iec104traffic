"""Produce a one-second offline time-marker fixture from the trained model's query."""
import argparse
import json
import struct
from pathlib import Path
from fractions import Fraction
from catalog import inspect_capture
from corpus import OUT, write_json

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--window-seconds',type=int,required=True)
    args=parser.parse_args()
    result=json.loads((OUT/'scores.json').read_text())
    row=result['holdout']['rows'][0]
    q=row.get('query')
    report=dict(text=row['text'],model_raw=row['raw'],query=q,
                catalog_result=row['catalog_result'],test_window_s=args.window_seconds,
                window_source='explicit evaluation setting',link_type='USER0',record='time marker only')
    if not row['passed'] or not q or set(q)!={'scenario','rate_pps'}:
        write_json(OUT/'timing_check.json',dict(report,status='failed_intent'))
        return
    rate=q['rate_pps']
    count=rate*args.window_seconds
    if not 1<=args.window_seconds<=10 or not 2<=count<=100000 or 1000000%rate:
        raise ValueError('outside the supported exact-microsecond fixture sizes')
    # USER0 carries an opaque constant marker, with no network or protocol headers.
    marker=b'TICK'
    label=OUT/'rate-timing-user0.pcap'
    with label.open('wb') as f:
        f.write(struct.pack('<IHHIIII',0xa1b2c3d4,2,4,0,0,len(marker),147))
        for i in range(count):
            sec,micro=divmod(i*(1000000//rate),1000000)
            f.write(struct.pack('<IIII',sec,micro,len(marker),len(marker))+marker)
    stat=inspect_capture(label,'timing markers')
    stat.pop('scenario')
    if stat['packets']!=count or Fraction(stat['mean_rate'])!=rate:
        raise ValueError('offline rate readback failed')
    write_json(OUT/'timing_check.json',dict(report,status='timing_fixture_verified',file=stat,
                                           observed_window_pps=count/args.window_seconds))
if __name__=='__main__': main()
