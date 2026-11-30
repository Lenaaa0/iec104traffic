"""Score raw prefix output before running any PCAP catalog lookup."""
import argparse
import json
from pathlib import Path
from corpus import OUT, prompt, write_json
from catalog import catalog,lookup
from iec104_generation.trafficllm_backend import ChatGLM2Backend

CONTROL='帮我从正常流量样本里选出一份，总共500包。'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--text')
    parser.add_argument('--base',action='store_true')
    args=parser.parse_args()
    backend=ChatGLM2Backend('models/chatglm2/chatglm2-6b', None if args.base else str(OUT/'adapter'),
                            pre_seq_len=None if args.base else 128,dtype='float16',max_new_tokens=72)
    files=catalog()
    def infer(text):
        raw=backend.generate(prompt(text))
        try:
            return dict(text=text,raw=raw,parsed=True,query=json.loads(raw))
        except ValueError:
            return dict(text=text,raw=raw,parsed=False)
    if args.text is not None:
        row=infer(args.text)
        from match import checked_lookup
        row['catalog_result']=checked_lookup(args.text,row.get('query'),row['parsed'],files)
        print(json.dumps(row,ensure_ascii=False,indent=2))
        return
    report={'catalog':files}
    write_json(OUT/'catalog.json',files)
    groups=[
        ('holdout',json.loads((OUT/'holdout.json').read_text())),
        ('control',[dict(text=CONTROL,expected={'scenario':'normal','packets':500})]),
        ('validation',[json.loads(line) for line in (OUT/'validation.jsonl').read_text().splitlines()]),
    ]
    for group, cases in groups:
        rows=[]
        for case in cases:
            row=infer(case['text'])
            row['expected']=case['expected']
            row['passed']=row['parsed'] and row['query']==case['expected']
            if group in ('control','holdout'):
                row['catalog_result']=lookup(row['query'],files) if row['parsed'] else dict(status='invalid_model_output')
            if 'kind' in case: row['kind']=case['kind']
            rows.append(row)
        report[group]=dict(correct=sum(r['passed'] for r in rows),n=len(rows),rows=rows)
        write_json(OUT/('base_scores.json' if args.base else 'scores.json'),report)
        print(group,report[group]['correct'],len(rows),flush=True)
if __name__=='__main__': main()
