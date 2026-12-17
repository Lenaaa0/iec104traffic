"""Evidence-bound site checks. A local hash proves identity, not authority.

External authority/applicability must be attested by a named reviewer. Observed
profiles and examples produce diagnostics but can never certify site semantics.
"""
import math
import re
from pathlib import Path


def validate_site_contract(c):
    if not isinstance(c,dict):raise ValueError('site_contract must be an object')
    if set(c)-{'name','evidence','capture_sha256','complete_point_table','points'}:raise ValueError('Unknown site contract key')
    e=c.get('evidence',{})
    if not isinstance(e,dict) or set(e)-{'kind','path','sha256','reviewer','scope'}:raise ValueError('Invalid evidence')
    if e.get('kind') not in ('external_reviewed','observed','example'):raise ValueError('Evidence kind required')
    if e['kind']=='external_reviewed' and not all(isinstance(e.get(k),str) and e[k].strip() for k in ('path','sha256','reviewer','scope')):raise ValueError('External evidence needs path/hash/reviewer/scope')
    if e.get('sha256') and not re.fullmatch('[a-f0-9]{64}',e['sha256']):raise ValueError('Invalid evidence hash')
    captures=c.get('capture_sha256',[])
    if not isinstance(captures,list) or any(not isinstance(h,str) or not re.fullmatch('[a-f0-9]{64}',h) for h in captures):raise ValueError('Invalid capture binding')
    if type(c.get('complete_point_table',False)) is not bool:raise ValueError('complete_point_table must be boolean')
    points=c.get('points',{})
    if not isinstance(points,dict):raise ValueError('points must be an object')
    for key,p in points.items():
        try:t,ca,ioa=map(int,key.split(':'))
        except (ValueError,AttributeError):raise ValueError('Point key must be TypeID:CA:IOA')
        if not 1<=t<=255 or not 1<=ca<=65535 or not 0<=ioa<=0xffffff:raise ValueError('Invalid point address')
        if not isinstance(p,dict) or set(p)-{'name','unit','scale','offset','min','max','allowed_values','allowed_cot','required'}:raise ValueError('Invalid point definition')
        if not all(isinstance(p.get(k),str) and p[k].strip() for k in ('name','unit')):raise ValueError('Point name and unit required (use dimensionless when applicable)')
        for k in ('scale','offset','min','max'):
            if k in p and (type(p[k]) not in (int,float) or not math.isfinite(p[k])):raise ValueError('Point bounds/conversion must be finite')
        if p.get('scale',1)==0 or p.get('min',-math.inf)>p.get('max',math.inf):raise ValueError('Invalid scale or reversed range')
        if 'required' in p and type(p['required']) is not bool:raise ValueError('required must be boolean')
        if 'allowed_values' in p and (not isinstance(p['allowed_values'],list) or not p['allowed_values'] or any(type(v) not in (float,int) or not math.isfinite(v) for v in p['allowed_values'])):raise ValueError('Invalid allowed_values')
        if 'allowed_cot' in p and (not isinstance(p['allowed_cot'],list) or not p['allowed_cot'] or any(type(v)!=int or not 0<=v<=63 for v in p['allowed_cot'])):raise ValueError('Invalid allowed_cot')
    return c


def evaluate_site_contract(messages,contract=None,input_sha256=None):
    from .semantic import metric,file_sha256
    if contract is None:return dict(status='not_assessed_missing_site_truth',rate_percent=None,coverage_percent=None,findings=[],note='Protocol compliance does not establish site correctness')
    c=validate_site_contract(contract);e=c['evidence'];reasons=[]
    if e['kind']!='external_reviewed':reasons.append('not_external_reviewed_evidence')
    else:
        p=Path(e['path'])
        if not p.is_file():reasons.append('evidence_file_missing')
        elif file_sha256(p)!=e['sha256']:reasons.append('evidence_hash_mismatch')
        if input_sha256 not in c.get('capture_sha256',[]):reasons.append('capture_not_explicitly_bound_to_site')
    checks=[];observed=set();defined=c.get('points',{})
    for m in messages:
        a=m.get('asdu')
        if not a or a['type_id'] in (100,103):continue
        if m['status']!='pass' or not a.get('objects'):
            checks.append(dict(rule='site_input_evidence',status='unknown',packet_numbers=m['packet_numbers']))
            continue
        for o in a['objects']:
            key=f"{a['type_id']}:{a['ca']}:{o['ioa']}";p=defined.get(key);observed.add(key)
            base=dict(point=key,flow=m['flow'],packet_numbers=m['packet_numbers'])
            checks.append(dict(base,rule='point_membership',status='pass' if p else 'fail' if c.get('complete_point_table') else 'unknown'))
            if p is None:continue
            if 'allowed_cot' in p:checks.append(dict(base,rule='point_cause',status='pass' if a['cot'] in p['allowed_cot'] else 'fail',cot=a['cot']))
            usable=o['value'] is not None and not o.get('nonfinite') and not (o.get('quality') is not None and o['quality']&128)
            value=o['value']*p.get('scale',1)+p.get('offset',0) if usable else None
            if any(k in p for k in ('min','max','allowed_values')):
                ok=usable and p.get('min',-math.inf)<=value<=p.get('max',math.inf) and ('allowed_values' not in p or value in p['allowed_values'])
                checks.append(dict(base,rule='engineering_value',status='unknown' if not usable else 'pass' if ok else 'fail',value=value,unit=p['unit']))
    result=metric(x['status'] for x in checks);required={k for k,p in defined.items() if p.get('required')};missing=sorted(required-observed)
    ready=not reasons
    return dict(status='assessed_against_reviewed_contract' if ready else 'diagnostic_only_unverified_contract',
                rate_percent=result['rate_percent'] if ready else None,coverage_percent=result['coverage_percent'] if ready else None,
                diagnostic_checks=result,evidence=e,evidence_issues=reasons,required_points_missing=missing,
                required_point_coverage_percent=100*len(required&observed)/len(required) if required else None,
                accepted=bool(result['total']) and not result['failed'] and not result['unknown'] and not missing if ready else None,
                findings=[x for x in checks if x['status']!='pass'],
                note='Reviewer attestation is supplied externally; file hashes do not authenticate authority. Range/membership checks are not a physical-process model.')
