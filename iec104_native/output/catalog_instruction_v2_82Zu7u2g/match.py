"""Require explicit numeric evidence before returning an existing capture reference."""
import argparse
import json
import re
import unicodedata
from corpus import OUT,prompt
from catalog import catalog,lookup
from iec104_native.packet_instruction import NUM,SESSION,PACKET,POSTFIX,_number

SCENE=re.compile(r'正常|常规|普通|洪泛|洪水|flood',re.I)
NEGATIVE=re.compile(r'(?:不要|排除|并非|不是)\s*(?:正常|常规|普通|洪泛|洪水|flood)',re.I)
UNRESOLVED=re.compile(r'大约|大概|约|上下|左右|至少|至多|不少于|不超过|以上|以下|附近|还是|未定|没定|ASDU|APDU|字节|[KMG]?bps|帧|[0-9零〇一二两三四五六七八九十百千万]\s*[-~～到至.]\s*[0-9零〇一二两三四五六七八九十百千万]',re.I)
RATE=[re.compile(rf'每秒\s*({NUM})\s*(?:个)?(?:数据包|包)'),re.compile(rf'({NUM})\s*(?:pps|(?:个)?包\s*/\s*秒)',re.I)]
TIME=re.compile(rf'({NUM})\s*(?:秒|s(?![a-z]))',re.I)

def evidence(text):
    text=unicodedata.normalize('NFKC',text)
    text=re.sub(r'IEC[ -]?104|一〇四协议','',text,flags=re.I)
    if UNRESOLVED.search(text): raise ValueError('含近似、范围、未定场景或未支持单位')
    positive=NEGATIVE.sub('',text)
    scenes={'flood' if m[0].lower() in ('洪泛','洪水','flood') else 'normal' for m in SCENE.finditer(positive)}
    if len(scenes)>1 or (NEGATIVE.search(text) and not scenes):
        raise ValueError('请明确所需场景')
    fields={'scenario':next(iter(scenes),'normal')}
    remaining=text
    for field,pats in [('rate_pps',RATE),('duration_s',[TIME]),('sessions',[SESSION]),('packets',[PACKET,POSTFIX])]:
        values=set()
        for pattern in pats:
            values.update(_number(m[1]) for m in pattern.finditer(remaining))
            remaining=pattern.sub(' ',remaining)
        if len(values)>1 or 0 in values: raise ValueError('同一字段有冲突或无效数值')
        if values: fields[field]=values.pop()
    residual=re.sub(r'(?<![零〇一二两三四五六七八九十百千万])一(?:份|共|共计|共要|下|起)|每一条', '',remaining)
    if re.search(NUM,residual): raise ValueError('有未能确定单位的数值')
    if 'sessions' in fields and 'packets' in fields:
        each=bool(re.search(r'每(?:一)?条|各(?:有|自|要)|分别|单条',remaining))
        total=bool(re.search(r'共|合计|合起来|加起来|合在一起|全文件|总',remaining))
        if each==total and fields['sessions']>1: raise ValueError('请明确按每条还是按合计计数')
        fields['scope']='each' if each else 'total'
    return fields

def checked_lookup(text,prediction,parsed,files):
    try:
        known=evidence(text)
        if not parsed or prediction!=known: raise ValueError('模型输出和原文明确给出的条件未能完全对应')
    except ValueError as exc:
        return dict(status='clarification_required',reason=str(exc))
    return lookup(known,files)

if __name__=='__main__':
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    parser=argparse.ArgumentParser()
    parser.add_argument('text')
    args=parser.parse_args()
    backend=ChatGLM2Backend('models/chatglm2/chatglm2-6b',str(OUT/'adapter'),pre_seq_len=128,dtype='float16',max_new_tokens=72)
    raw=backend.generate(prompt(args.text))
    try: parsed,q=True,json.loads(raw)
    except ValueError: parsed,q=False,None
    print(json.dumps({'text':args.text,'raw':raw,'result':checked_lookup(args.text,q,parsed,catalog())},ensure_ascii=False,indent=2))
