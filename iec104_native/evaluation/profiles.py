"""Optional external contract. Never infer site requirements from generated output."""
import math


def validate_profile(profile):
    profile=dict(profile or {})
    allowed={'name','source','clock_response','transaction_timeout_s','allowed_cot','expected_types','required_transactions','point_limits','strict_same_key_outstanding','site_contract'}
    if set(profile)-allowed:raise ValueError(f'Unknown profile keys: {sorted(set(profile)-allowed)}')
    if 'site_contract' in profile:
        from .site_contract import validate_site_contract
        validate_site_contract(profile['site_contract'])
    if profile.get('clock_response','device_time') not in ('echo','ignore_time','device_time'):raise ValueError('clock_response must be echo or device_time (ignore_time alias)')
    if 'strict_same_key_outstanding' in profile and type(profile['strict_same_key_outstanding']) is not bool:raise ValueError('strict_same_key_outstanding must be boolean')
    t=profile.get('transaction_timeout_s')
    if t is not None and (not isinstance(t,(int,float)) or isinstance(t,bool) or not math.isfinite(t) or t<=0):raise ValueError('transaction_timeout_s must be positive and finite')
    for tid,causes in profile.get('allowed_cot',{}).items():
        if not 1<=int(tid)<=255 or not causes or any(type(c)!=int or not 0<=c<=63 for c in causes):raise ValueError('Invalid allowed_cot mapping')
    for t in profile.get('expected_types',[]):
        if type(t)!=int or not 1<=t<=255:raise ValueError('Invalid expected TypeID')
    for family in profile.get('required_transactions',[]):
        if family not in ('interrogation','clock_sync','link_transaction','deactivation'):raise ValueError('Unknown required transaction family')
    for key,limits in profile.get('point_limits',{}).items():
        if len(key.split(':'))!=3:raise ValueError('Point key must be type:CA:IOA')
        if set(limits)-{'min','max'}:raise ValueError('Point limits only support min/max')
        if not limits or any(not isinstance(v,(float,int)) or not math.isfinite(v) for v in limits.values()):raise ValueError('Invalid point limits')
        if limits.get('min',-math.inf)>limits.get('max',math.inf):raise ValueError('Reversed point bounds')
    return profile


def evaluate_profile(messages, obligations, profile):
    from .semantic import metric
    profile=validate_profile(profile);checks=[]
    for m in messages:
        a=m.get('asdu')
        if not a:continue
        if profile.get('allowed_cot'):
            causes=profile['allowed_cot'].get(str(a['type_id']))
            status='unknown' if causes is None else 'pass' if a['cot'] in causes else 'fail'
            checks.append(dict(rule='device_type_cot',status=status,flow=m['flow'],packet_numbers=m['packet_numbers'],type_id=a['type_id'],cot=a['cot']))
        if profile.get('point_limits'):
            for obj in a.get('objects',[]):
                key=f"{a['type_id']}:{a['ca']}:{obj['ioa']}";limit=profile['point_limits'].get(key)
                value=obj['value'];invalid=obj.get('quality') is not None and obj['quality']&128
                status='unknown' if limit is None or value is None or invalid else 'pass' if limit.get('min',-math.inf)<=value<=limit.get('max',math.inf) else 'fail'
                checks.append(dict(rule='point_range',status=status,point=key,value=value,flow=m['flow'],packet_numbers=m['packet_numbers']))
    observed={m['asdu']['type_id'] for m in messages if m.get('asdu')}
    verified={m['asdu']['type_id'] for m in messages if m.get('asdu') and m['status']=='pass'}
    expected=set(profile.get('expected_types',[]));missing=expected-verified
    required=profile.get('required_transactions',[])
    completed={o['family'] for o in obligations if o['status']=='pass' and o.get('response_observed')}
    compatibility=metric(c['status'] for c in checks)
    fully_checked=not (profile.get('allowed_cot') or profile.get('point_limits')) or (compatibility['total']>0 and compatibility['failed']==0 and compatibility['unknown']==0)
    active=any(k in profile for k in ('allowed_cot','point_limits','expected_types','required_transactions','clock_response','transaction_timeout_s','strict_same_key_outstanding'))
    if profile.get('clock_response')=='echo' and any(o['family']=='clock_sync' and o['status']=='fail' for o in obligations):fully_checked=False
    if profile.get('transaction_timeout_s') is not None and any(o['rule']=='transaction_timeout' and o['status']=='fail' for o in obligations):fully_checked=False
    if profile.get('strict_same_key_outstanding') and any(o['rule']=='overlapping_transaction' and o['status']=='fail' for o in obligations):fully_checked=False
    return dict(configured=active,specification=profile,compatibility=compatibility,
                all_requirements_met=not missing and not (set(required)-completed) and fully_checked if active else None,
                findings=[c for c in checks if c['status']!='pass'],
                expected_type_coverage_percent=100*len(expected&verified)/len(expected) if expected else None,
                observed_expected_type_coverage_percent=100*len(expected&observed)/len(expected) if expected else None,
                unobserved_expected_types=sorted(expected-observed),
                missing_expected_types=sorted(missing),missing_required_transactions=sorted(set(required)-completed),
                note='device/point requirements are separate from generic protocol compliance; absent contract is not a pass')
