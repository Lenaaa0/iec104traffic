"""Training-support constraints must not silently truncate valid source layouts."""
import gzip
import pickle
from pathlib import Path

from iec104_native.sandi_fields.station import StationPoints
from iec104_native.sandi_fields.events import encode, select_record
from iec104_native.sandi_fields.refine_scene import prepare_flood


def consume(tokens, **kw):
    g=select_record(**kw);domain=next(g)
    for token in tokens:
        assert token in domain
        try:domain=g.send(token)
        except StopIteration as result:return result.value
    raise AssertionError('incomplete')


def test_training_layout_with_thirteen_apdus_remains_representable():
    frame=('I',1,0,3,0,1,((100,0,()),))
    layout=(True,(frame,)*13)
    catalog=StationPoints();catalog.observe(layout);catalog.finish()
    assert catalog.max_frames==13
    assert consume(encode(layout,1000,[0]*13),station=catalog)[0]==layout


def test_explicit_cap_and_single_object_remain_controls():
    frame=('I',1,0,3,0,1,((100,0,()),))
    layout=(True,(frame,));catalog=StationPoints();catalog.observe(layout);catalog.finish()
    assert consume(encode(layout,20000,[0]),station=catalog,gap_cap=20000,single_object=True)[1]==20000
    import pytest
    with pytest.raises(AssertionError):consume(encode(layout,20001,[0]),station=catalog,gap_cap=20000)


def test_new_flood_split_does_not_consume_original_test(tmp_path):
    layout=(True,(('I',1,0,1,0,1,((100,0,()),)),))
    row=lambda sid:(sid,(10,45000,5),[(0,1000,[0],[])])
    source=tmp_path/'source.gz';dest=tmp_path/'catalog.gz'
    with gzip.open(source,'wb') as f:pickle.dump(([layout],[[row('a'),row('b'),row('c')],[row('v')],[row('t')]],{}),f)
    info=prepare_flood(source,dest)
    assert info['train_ids']==['a','v']
    assert info['validation_ids']==['b','c']
    assert info['test_ids']==['t']
    assert not set(info['train_ids'])&set(info['test_ids'])


def test_checkpoint_catalog_binding_and_scene_defaults(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import hashlib
    import pytest
    import iec104_native.shared_scene as shared
    import iec104_native.sandi_fields.generate as generation
    source=tmp_path/'catalog.gz'
    with gzip.open(source,'wb') as f:pickle.dump(([],[[],[],[]],{}),f)
    binding=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    model=SimpleNamespace(scene_conditioned=True,checkpoint={'catalogs':{'normal':binding,'flood':binding},'sampling_policy':{'normal':{'temperature':1.,'gap_temperature':.75},'flood':{'temperature':1.,'gap_temperature':1.}}})
    captured=[]
    def fake(model,**kw):
        captured.append(kw)
        return SimpleNamespace(scene=kw['scene'],constraints=kw['constraints'])
    monkeypatch.setattr(generation,'Generator',fake)
    for scene in ('normal','flood'):
        _,meta=shared.create_generator(scene,model=model)
        assert meta['temperature']==1.0
        assert meta['gap_temperature']==(.75 if scene=='normal' else 1.)
        assert meta['catalog']['sha256']==binding['sha256']
    shared.create_generator('normal',model=model,temperature=.9)
    assert captured[-1]['temperature']==captured[-1]['gap_temperature']==.9
    source.write_bytes(source.read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='catalog hash'):shared.create_generator('flood',model=model)


def test_each_training_window_initializes_its_own_numeric_anchor():
    from iec104_native.sandi_fields.training_windows import training_windows
    from iec104_native.sandi_fields.context import EventContext
    layout=(True,(('I',36,0,3,0,1,((100,0,(0,0,0,0,0)),)),))
    group=[('flow',(10,45000,5),[(0,1000,[100.],[0]),(0,1000,[100.001],[0])])]
    # Each one-record window must encode its own absolute first measurement.
    rows=training_windows([layout],group,max_records=1)
    second=rows[1][7:]  # scene, station, START and four transaction-context bytes
    assert consume(second,context=EventContext('delta'))[2]==[100.001]
    # Within one shared window subsequent measurements retain delta encoding.
    full=training_windows([layout],group,max_records=2)[0]
    assert len(full)>len(rows[0])


def test_chunked_loss_scores_all_targets_without_dropping_long_records(monkeypatch):
    import torch
    from torch.nn.functional import cross_entropy,one_hot
    import iec104_native.sandi_fields.refine_scene as refinement
    original_tensor=torch.tensor
    def cpu_tensor(*args,**kwargs):
        kwargs['device']='cpu'
        return original_tensor(*args,**kwargs)
    monkeypatch.setattr(refinement.torch,'tensor',cpu_tensor)
    class NextTokenModel:
        def __call__(self,x):
            return one_hot((x+1)%50,50).float()*6,None
    tokens=[i%50 for i in range(1400)]
    actual=sum(refinement.loss_terms(NextTokenModel(),tokens,chunk=192))
    logits,_=NextTokenModel()(original_tensor([tokens[:-1]]))
    expected=cross_entropy(logits[0],original_tensor(tokens[1:]))
    assert torch.allclose(actual,expected,atol=1e-6)


def test_window_reset_keeps_known_transaction_state():
    from iec104_native.sandi_fields.training_windows import training_windows
    request=(False,(('I',100,0,6,0,1,((0,0,()),)),))
    confirm=(True,(('I',100,0,7,0,1,((0,0,()),)),))
    group=[('flow',(10,45000,5),[(0,1000,[20],[]),(1,1000,[20],[])])]
    rows=training_windows([request,confirm],group,max_records=1)
    assert rows[0][3]==0
    assert rows[1][3]==1


def test_catalog_is_immutable_once_bound_to_a_checkpoint(tmp_path):
    import pytest
    layout=(True,(('I',1,0,1,0,1,((100,0,()),)),))
    row=lambda sid,value:(sid,(10,45000,5),[(0,1000,[value],[])])
    source=tmp_path/'source.gz';dest=tmp_path/'catalog.gz'
    def write(value):
        with gzip.open(source,'wb') as f:pickle.dump(([layout],[[row('a',0),row('b',0),row('c',0)],[row('v',value)],[row('t',0)]],{}),f)
    write(0);prepare_flood(source,dest);before=dest.read_bytes()
    prepare_flood(source,dest);assert dest.read_bytes()==before
    write(1)
    with pytest.raises(ValueError,match='different dataset'):prepare_flood(source,dest)
    assert dest.read_bytes()==before


def test_quantile_gap_roundtrip_and_explicit_cap():
    from iec104_native.sandi_fields.context import EventContext
    from iec104_native.sandi_fields.gap_codec import gap_bin
    ctx=EventContext('delta');ctx.gap_profile=[1000*i for i in range(129)];ctx.gap_jitter=.5
    layout=(True,(('I',36,0,3,0,1,((100,0,(0,0,0,0,0)),)),))
    tokens=list(encode(layout,3605,[1.25],ctx))
    assert tokens[:3]==[0,0,3]
    event=consume(tokens,context=ctx)
    assert event[1]==3500 and event[2]==[1.25]
    assert gap_bin(event[1],ctx.gap_profile)==3
    assert consume(tokens,context=ctx,gap_cap=3200)[1]==3100


def test_gap_profiles_do_not_fit_validation_tail():
    from iec104_native.sandi_fields.gap_codec import build_profiles
    layout=(True,(('I',1,0,1,0,1,((100,0,()),)),))
    rows=[(0,g,[0],[]) for g in [1000,2000,3000,900000]]
    profile=build_profiles([layout],[('flow',(10,45000,5),rows)],1,max_records=1,holdout_tail=True)
    assert max(profile['1:5'])==3000
    assert len(profile['1:5'])==129


def test_missing_quantile_profile_is_rejected_before_gpu_load(tmp_path):
    import torch,pytest
    from iec104_native.sandi_fields.model import load
    p=tmp_path/'broken.pt'
    torch.save(dict(scene_conditioned=True,gap_encoding='training_quantile_128',weights={'input.weight':torch.zeros(266,1)}),p)
    with pytest.raises(ValueError,match='profile mismatch'):load(p,require_scene=True)


def test_station_envelope_does_not_invent_server_acks_or_client_bundles():
    from iec104_native.sandi_fields.station import SUPERVISORY
    import pytest
    frame=('I',1,0,3,0,1,((100,0,()),))
    catalog=StationPoints();catalog.observe((True,(frame,)*13));catalog.observe((False,(('S',),)));catalog.finish()
    assert SUPERVISORY not in catalog.candidates(True,None,20)
    assert SUPERVISORY in catalog.candidates(False,None,20)
    assert catalog.frame_counts[False]=={1}
    assert consume(encode((False,(('S',),)),1000,[]),station=catalog)[0]==(False,(('S',),))
    with pytest.raises(AssertionError):consume(encode((False,(('S',),('S',))),1000,[]),station=catalog)


def test_source_shape_mode_blocks_field_confusion_but_raw_points_stay_flexible():
    import pytest
    one=(True,(('I',1,0,3,0,1,((100,0,()),)),))
    two=(True,(('I',1,0,3,0,1,((100,0,()),(101,0,()))),))
    catalog=StationPoints();catalog.observe(one);catalog.observe(two);catalog.finish()
    assert consume(encode(two,1000,[0,1]),station=catalog,source_shapes=True)[0]==two
    bad=(True,(('I',1,0,3,0,1,tuple((100,0,()) for _ in range(46))),))
    with pytest.raises(AssertionError):consume(encode(bad,1000,[0]*46),station=catalog,source_shapes=True)
    duplicated=(True,(('I',1,0,3,0,1,((100,0,()),(100,0,()))),))
    with pytest.raises(AssertionError):consume(encode(duplicated,1000,[0,0]),station=catalog,source_shapes=True)
    assert consume(encode(duplicated,1000,[0,0]),station=catalog,source_shapes=False)[0]==duplicated


def test_source_shape_mode_keeps_observed_duplicates():
    duplicated=(True,(('I',1,0,3,0,1,((100,0,()),(100,0,()))),))
    catalog=StationPoints();catalog.observe(duplicated);catalog.finish()
    assert consume(encode(duplicated,1000,[0,1]),station=catalog,source_shapes=True)[0]==duplicated
