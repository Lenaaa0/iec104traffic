"""Build text-to-metadata pairs for read-only searches of a PCAP catalog."""
from pathlib import Path
import json
import random

OUT = Path(__file__).resolve().parent
PROMPT = ("把中文请求转成离线抓包目录的检索条件，一行JSON。场景scenario取normal或flood，省略默认normal。"
          "只填明说的数值：rate_pps每秒包数，duration_s秒数，packets包数。"
          "提到连接时加sessions；每条计数用scope=each，合计用total。"
          "近似、冲突、范围或单位不支持输出null。不要推算或补全。请求：")
KINDS = ('rate','count','duration_count','duration_rate','duration','each','total','invalid')
FORM = {
    'rate': ['{r}pps', '每秒{r}个包', '速率为{r}包/秒', '{r} PPS'],
    'count': ['共{n}个包', '包数为{n}', '{n}个数据包', '总计{n}包'],
    'duration_count': ['{d}秒内共{n}包', '{d}s {n}个包', '全程{d}秒，合计{n}个包', '共{n}包，时长{d}秒'],
    'duration_rate': ['持续{d}秒，每秒{r}包', '{r}pps，时长{d}s', '{d}秒，每秒{r}个数据包', '速率{r}包/秒，共{d}秒'],
    'duration': ['时长{d}秒','持续{d}s','观察窗口为{d}秒','总时长{d}秒'],
    'each': ['{s}条连接，每条{n}包','{s}个会话，各有{n}包','每条{n}个包，一共有{s}条连接'],
    'total': ['{s}条连接，合计{n}包','共{n}包，分布于{s}个会话','一共{s}个会话，全文件{n}包'],
    'invalid': ['速率大概{r}pps','约{d}秒','总共{n}个ASDU','至少{n}包','{s}条连接，{n}包','每秒{r}字节'],
}
DEV = {
    'rate':'平均每秒有{r}包','count':'文件中共有{n}包','duration_count':'用{d}秒收齐{n}个包',
    'duration_rate':'按每秒{r}包观察{d}秒','duration':'取{d}秒长的记录',
    'each':'{s}条会话里各有{n}个包','total':'把{n}个包合计在{s}条会话中','invalid':'包数在{n}上下',
}

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')

def number(i):
    if i<10: return "零一二三四五六七八九"[i]
    for base,unit in [(1000,"千"),(100,"百"),(10,"十")]:
        if i>=base:
            a,b=divmod(i,base)
            prefix=("" if base==10 and a==1 else number(a))+unit
            return prefix+(("零" if b<base//10 else "")+number(b) if b else "")

def label(kind, scene, r,n,d,s):
    if kind=='invalid': return None
    result={'scenario':scene}
    if kind in ('rate','duration_rate'): result['rate_pps']=r
    if kind in ('duration','duration_rate','duration_count'): result['duration_s']=d
    if kind in ('count','duration_count','each','total'): result['packets']=n
    if kind in ('each','total'): result.update(sessions=s,scope=kind)
    return result

def corpus(split, per_cell, seen, rng):
    rows=[]
    for kind in KINDS:
        for scene, tokens in [('normal',['正常','普通','常规','']),('flood',['洪泛','Flood','洪水','flood'])]:
            for i in range(per_cell):
                while True:
                    r,n=(rng.randint(12,9900) for _ in range(2))
                    d,s=rng.randint(1,59),rng.randint(2,8)
                    v={k:(number(x) if rng.random()<.20 else str(x)) for k,x in dict(r=r,n=n,d=d,s=s).items()}
                    body=(rng.choice(FORM[kind]) if split=='train' else DEV[kind]).format(**v)
                    tag=rng.choice(tokens)
                    unit=rng.choice(['流量','抓包','样本','记录'])
                    if split=='train':
                        start=rng.choice(['请筛选','请找出','查一下','我想看','检索','请给我一份','查找'])
                        query=rng.choice([f'{start}{body}的{tag}{unit}',f'{start}{tag}{unit}，{body}',f'{tag}{unit}，要求{body}'])
                    else:
                        query=f'库中有没有这样的{tag}样本：{body}？'
                    if query not in seen and 2000 not in (r,n): break
                seen.add(query)
                rows.append(dict(text=query,kind=kind,expected=label(kind,scene,r,n,d,s)))
    rng.shuffle(rows)
    return rows

def prompt(text): return PROMPT+text+'\nJSON：'

if __name__=='__main__':
    rng=random.Random(1128)
    hold=[
      ('生成2000pps的洪泛流量',dict(scenario='flood',rate_pps=2000)),
      ('生成1s2000个包的洪泛流量',dict(scenario='flood',duration_s=1,packets=2000)),
      ('生成2000个包的洪泛流量',dict(scenario='flood',packets=2000)),
      ('生成2000pps的正常流量',dict(scenario='normal',rate_pps=2000)),
      ('正常抓包，时长三秒，每秒二百包',dict(scenario='normal',rate_pps=200,duration_s=3)),
      ('帮我挑个只持续两秒的洪泛样本',dict(scenario='flood',duration_s=2)),
      ('给我找两条连接合起来六百包的正常样本',dict(scenario='normal',packets=600,sessions=2,scope='total')),
      ('三条会话，每条四十个包',dict(scenario='normal',packets=40,sessions=3,scope='each')),
      ('找洪泛样本，速率大约每秒二千包',None),
      ('取500个ASDU的普通样本',None),
      ('要两条连接，七十个包',None),
      ('查一个一千到两千包的抓包',None),
      ('不要洪泛，我要正常样本，共500个包',dict(scenario='normal',packets=500)),
      ('洪泛抓包，历时二十秒，共四千包',dict(scenario='flood',duration_s=20,packets=4000)),
      ('正常抓包请提供一份',dict(scenario='normal')),
      ('正常还是洪泛都没定，要500包',None),
    ]
    seen={t for t,_ in hold}
    for split,size in [('train',144),('validation',6)]:
        data=corpus(split,size,seen,rng)
        with (OUT/(split+'.jsonl')).open('w') as f:
            for row in data:
                f.write(json.dumps(dict(**row,instruction=prompt(row['text']),output=json.dumps(row['expected'],separators=(',',':'))),ensure_ascii=False)+'\n')
    write_json(OUT/'holdout.json',[dict(text=t,expected=e) for t,e in hold])
