import pytest
from iec104_native.sandi_fields.support import FieldSupport
from iec104_native.sandi_fields.context import EventContext,rebase_history
from iec104_native.sandi_fields.events import field_range,select_record,encode
from iec104_native.sandi_fields.station import StationPoints


def layout(tid=36):return (True,(('I',tid,0,3,0,1,((100,0,(0,0,0,0,0)),)),))

def fit(vals):
 l=layout();rows=[(0,1200,[v],[0]) for v in vals]
 return FieldSupport([l],[('train',(1,10000,6),rows)],0)


def test_prefix_domains_enforce_both_bounds():
 for lo,hi in [(257,513),(1000,1050),(0,0),(0xffffff-2,0xffffff)]:
  for value in [lo,hi,(lo+hi)//2]:
   g=field_range(3,lo,hi);domain=next(g)
   for token in value.to_bytes(3,'big'):
    assert token in domain
    try:domain=g.send(token)
    except StopIteration as done:assert done.value==value


def test_numeric_candidate_is_point_specific_and_revisited_step_is_bounded():
 s=fit([21.1,21.12,21.14,21.13]);ctx=EventContext('delta');key=(True,1,36,100)
 assert s.candidates(key,ctx)==(21100,21120,21130,21140)
 ctx.ingest(layout(),1200,[21.12],[0]);assert set(s.candidates(key,ctx))=={21110,21140}
 assert s.candidates((True,1,36,999),ctx) is None


def test_sampling_cannot_emit_a_bytewise_numeric_outlier():
 l=layout();s=fit([21.1,21.12,21.14]);c=StationPoints();c.observe(l);c.finish();ctx=EventContext('delta')
 g=select_record(ctx,c,source_shapes=True,support=s);dom=next(g)
 while True:
  try:dom=g.send(dom[-1])
  except StopIteration as done:
   assert 21.1<=done.value[2][0]<=21.14
   assert done.value[0][1][0][-1][0][1]==0
   break


def test_no_validation_tail_enters_support():
 l=layout();rows=[(0,1200,[21.],[0])]*32+[(0,999,[999.],[0])]*8
 s=FieldSupport([l],[('train',(1,10000,5),rows)],1)
 assert s.absolute[(True,1,36,100)]==(21000,)
 assert all(v==(1200,1200) for v in s.gap_bounds.values())


def test_gap_bounds_survive_context_reset_and_preserve_quantile_encoding():
 s=fit([21.,21.01,21.02]);ctx=EventContext('delta');ctx.ingest(layout(),1200,[21.],[0])
 ctx,_=rebase_history([],ctx);assert s.gap_range(ctx,True)==(1200,1200)
 ctx.gap_profile=[100*i for i in range(129)];ctx.gap_jitter=.5
 c=StationPoints();c.observe(layout());c.finish();g=select_record(ctx,c,support=s,gap_bounds=(1200,1200));dom=next(g)
 while True:
  try:dom=g.send(dom[0])
  except StopIteration as done:assert done.value[1]==1200;break


def test_same_record_values_use_the_previous_record_anchor():
    f=layout()[1][0];l=(True,(f,f));rows=[(0,1200,[1.,1.],[0,0]),(0,1200,[2.,3.],[0,0])]
    s=FieldSupport([l],[('x',(1,10000,6),rows)],0)
    assert set(s.steps[(True,1,36,100)])=={1000,2000}


def test_weighted_byte_domains_keep_conditional_empirical_frequencies():
    from iec104_native.sandi_fields.events import weighted_field_choices
    g=weighted_field_choices({256:1,257:3,512:4},2);d=next(g)
    assert tuple(d)==(1,2) and d.prior==(.5,.5)
    d=g.send(1);assert tuple(d)==(0,1) and d.prior==(.25,.75)
    with pytest.raises(StopIteration) as done:g.send(1)
    assert done.value.value==257
