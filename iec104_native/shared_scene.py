"""Shared scene-conditioned generation and checked offline delivery.

Both public scenes use the same field model. Their point catalogs and protocol
constraints are explicit, and every report identifies the bytes actually loaded.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

from .packet_instruction import PacketRequest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ADAPTER = ROOT / "iec104_native/output/sandi_fields/scene.pt"
WIRE_PROFILES = ROOT / "iec104_native/output/wire_profiles.json"
DEFAULT_MODEL = ROOT / "models/chatglm2/chatglm2-6b"
CATALOGS = {
    "normal": ROOT / "iec104_native/output/sandi2/sandi2.data.gz",
    "flood": ROOT / "iec104_native/output/sandi_flood/flood.data.gz",
}


def validate_rate(rate):
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) \
            or not 0 < rate <= 1_000_000:
        raise ValueError("速率必须大于0且不超过1000000包/秒（PCAP微秒精度）")
    return float(rate)


def packet_budgets(sessions, packets, scope="total", *, sender_only=False):
    if not sender_only:
        return PacketRequest(sessions, packets, scope).budgets()
    if type(sessions) is not int or type(packets) is not int or sessions < 1 or packets < 1 \
            or scope not in ("each", "total"):
        raise ValueError("连接数和发送包数必须是正整数，scope须为each或total")
    count, extra = (packets, 0) if scope == "each" else divmod(packets, sessions)
    if count < 1:
        raise ValueError("每个发送流至少需要1个包")
    return [count + (i < extra) for i in range(sessions)]


def flood_controls(intent):
    """Translate accepted counts/duration to an exact packet budget and rate."""
    rate, duration, packets = (intent.get(k) for k in ("rate_pps", "duration_s", "packets"))
    for name, value in (("packets", packets), ("duration_s", duration)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name}必须为正整数")
    if rate is not None and duration is not None and packets is not None:
        raise ValueError("请仅指定包数、速率、时长中的两项")
    if rate is not None:
        validate_rate(rate)
        count = packets if packets is not None else rate * (duration if duration is not None else 1)
        if int(count) != count:
            raise ValueError("速率与时长必须对应整数包数")
        return int(count), float(rate)
    if duration is not None:
        if packets is None:
            raise ValueError("仅有时长无法确定包数")
        return packets, validate_rate(packets / duration)
    if packets is None:
        raise ValueError("请指定包数或速率")
    packet_budgets(1, packets, sender_only=True)
    return packets, None


def load_wire_profile(scenario):
    """Load the training-side header profile for a scene; None = legacy headers."""
    if not WIRE_PROFILES.is_file():
        return None
    profile = json.loads(WIRE_PROFILES.read_text())
    return profile.get(scenario)


def wire_profile_meta(wire):
    if not wire:
        return None
    digest = hashlib.sha256(WIRE_PROFILES.read_bytes()).hexdigest()
    return dict(source=str(WIRE_PROFILES), sha256=digest, version=wire.get("version"))


def create_generator(scenario, *, adapter=DEFAULT_ADAPTER, model_path=DEFAULT_MODEL,
                     temperature=None, gap_cap=None, single_object=False,
                     sender_only=False, model=None, gap_temperature=None, flood_type=None,
                     normal_policy="auto", value_prior_mix=None, normal_exploration=None):
    if scenario not in CATALOGS:
        raise ValueError("Unknown shared scene")
    if flood_type is not None:
        if scenario != "flood" or type(flood_type) is not int or not 1 <= flood_type <= 255:
            raise ValueError("flood_type must be a TypeID integer for the flood scene")
    if temperature is not None and (not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("temperature must be finite and positive")
    if gap_temperature is not None and (not math.isfinite(gap_temperature) or gap_temperature <= 0):
        raise ValueError("gap_temperature must be finite and positive")
    if gap_cap is not None and (type(gap_cap) is not int or gap_cap < 0):
        raise ValueError("gap_cap must be a nonnegative integer")
    if sender_only and scenario != "flood":
        raise ValueError("sender-only is supported only for flood")
    from .sandi_fields.model import load
    from .sandi_fields.generate import Generator
    from .sandi_fields.events import SCENE_NORMAL

    model = model if model is not None else load(adapter, model_path, require_scene=True)
    if not getattr(model, "scene_conditioned", False) or not getattr(model, "checkpoint", None):
        raise ValueError("A verified shared scene checkpoint is required; no legacy fallback")
    if model.checkpoint.get("scope") == "normal_only" and scenario != "normal":
        raise ValueError("This adapter was trained only on normal telemetry")
    catalog_meta = model.checkpoint.get("catalogs", {}).get(scenario)
    catalog_path = Path(catalog_meta["path"]) if catalog_meta else CATALOGS[scenario]
    if not catalog_path.is_absolute():
        catalog_path = ROOT / catalog_path
    policy = model.checkpoint.get("sampling_policy", {}).get(scenario, {})
    if temperature is None:
        temperature = policy.get("temperature", .75)
        if gap_temperature is None:
            gap_temperature = policy.get("gap_temperature", temperature)
    if gap_temperature is None:
        gap_temperature = temperature
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(gap_temperature) or gap_temperature <= 0:
        raise ValueError("gap_temperature must be finite and positive")
    payload = catalog_path.read_bytes()
    if catalog_meta and hashlib.sha256(payload).hexdigest() != catalog_meta["sha256"]:
        raise ValueError("Checkpoint catalog hash mismatch")
    data = pickle.load(gzip.GzipFile(fileobj=io.BytesIO(payload)))
    scene = int(scenario == "flood")
    constraints = "transactions" if scenario == "normal" else "points"
    gen = Generator(model, temperature=temperature, constraints=constraints, data=data,
                    scene=scene, gap_cap=gap_cap, single_object=single_object, server_only=sender_only,
                    gap_temperature=gap_temperature, source_shapes=True, training_planner=True, flood_type=flood_type,
                    normal_policy=normal_policy,
                    value_prior_mix=((0.85 if scenario == "normal" else 0.5) if value_prior_mix is None else value_prior_mix),
                    normal_exploration=((0.03 if scenario == "normal" else 0.0) if normal_exploration is None else normal_exploration))
    gen.wire = load_wire_profile(scenario)
    meta = dict(scenario=scenario, scene_id=gen.scene, scene_token=SCENE_NORMAL + gen.scene,
                checkpoint=dict(model.checkpoint), constraints=gen.constraints,
                catalog=dict(path=str(catalog_path), sha256=hashlib.sha256(payload).hexdigest()),
                temperature=temperature, gap_temperature=gap_temperature, gap_cap_us=gap_cap, single_object=single_object,
                sender_only=sender_only, source_shapes=True, training_planner=True, flood_type=flood_type,
                empirical_field_support="optimization-only per-point values, short steps and qualities",
                value_prior_mix=((0.85 if scenario == "normal" else 0.5) if value_prior_mix is None else value_prior_mix),
                normal_exploration=((0.03 if scenario == "normal" else 0.0) if normal_exploration is None else normal_exploration),
                wire_profile=wire_profile_meta(gen.wire),
                empirical_gap_support="observed directional range; explicit gap cap overrides support",
                inference_runtime=getattr(model, "inference_runtime", "bfloat16"),
                field_roles=({"background_fields_and_timing":"shared scene neural model", "transaction_schedule_and_point_enumeration":"training-bound scheduler", "transaction_values_and_quality":"shared scene neural model"} if scenario == "normal" else {"connection_mode":"training-only statistical scheduler", "timing_values_and_quality":"shared scene neural model"}))
    if scenario == "normal":
        meta["normal_policy"] = normal_policy
        meta["trajectory_stations"] = sorted(getattr(gen, "processes", {}))
        if meta["trajectory_stations"]:
            meta["field_roles"]["background_fields_and_timing"] = (
                "trajectory stations: train-only conditional layout scheduler, neural gaps and values with "
                "conditional priors; other stations: original neural background")
            meta["field_roles"]["transaction_values_and_quality"] = (
                "neural fields with shared trajectory priors on supported analog channels")
    return gen, meta


def check_business(path, scenario, gen):
    """Reparse emitted bytes; reject broken normal transactions or unknown points."""
    from .sandi_peft.wire import from_wire, summary
    from .sandi2.fields import entries
    from scapy.all import IP, TCP, PcapReader

    sequences = from_wire(path)
    result = summary(sequences)
    if scenario == "normal":
        gi, clock = result["gi"], result["clock"]
        if gi.get("requests", 0) != gi.get("complete", 0) or any(
            gi.get(k, 0) for k in ("orphan_data_apdus", "orphan_control", "overlapping_requests",
                                  "unfinished", "incomplete_termination")):
            raise ValueError(f"Normal general-interrogation validation failed: {gi}")
        if clock.get("requests", 0) != clock.get("matched", 0) or any(
            clock.get(k, 0) for k in ("orphan_confirmations", "unfinished", "timestamp_difference_over_1ms")):
            raise ValueError(f"Normal clock synchronization validation failed: {clock}")
    stations = {}
    with PcapReader(str(path)) as reader:
        for packet in reader:
            ip, tcp = packet[IP], packet[TCP]
            key = tuple(sorted(((ip.src, tcp.sport), (ip.dst, tcp.dport))))
            server = ip.src if tcp.sport == 2404 else ip.dst
            stations.setdefault(key, int(server.rsplit(".", 1)[1]))
    unknown = 0
    for station, seq in zip(stations.values(), sequences):
        for layout, _, values, clocks in seq:
            for key, _, _ in entries(layout, values, clocks):
                unknown += int(key not in gen.known_points[station])
    if unknown:
        raise ValueError(f"Capture contains {unknown} out-of-catalog points")
    return dict(general_interrogation=result["gi"], clock_sync=result["clock"],
                unknown_points=unknown, statistics=result)


def generate_full(scenario, *, sessions=1, packets=32, scope="total", out,
                  adapter=DEFAULT_ADAPTER, model_path=DEFAULT_MODEL, seed=927,
                  station=None, temperature=None, gap_cap=None, single_object=False,
                  instruction=None, model=None, gap_temperature=None, flood_type=None,
                  normal_policy="auto"):
    budgets = packet_budgets(sessions, packets, scope)
    gen, meta = create_generator(scenario, adapter=adapter, model_path=model_path,
                                temperature=temperature, gap_cap=gap_cap,
                                single_object=single_object, model=model, gap_temperature=gap_temperature, flood_type=flood_type,
                                normal_policy=normal_policy)
    from .sandi2.generate import write

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as directory:
        pending = Path(directory) / "capture.pcap"
        report = write(gen, budgets, seed, pending, pending.with_suffix(".report.json"),
                       "field-peft", instruction, station)
        report.update(meta, request=dict(sessions=sessions, packets=packets, scope=scope),
                      validation=check_business(pending, scenario, gen))
        report_path = pending.with_suffix(".report.json")
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        pending.replace(out)
        report_path.replace(out.with_suffix(".report.json"))
    return report


def project_sender_records(events, count):
    """Keep only emitted I records, preserving elapsed time through omitted context."""
    selected=[];indices=[];elapsed=0
    for index,(layout,gap,values,clocks) in enumerate(events):
        elapsed+=gap
        frames=tuple(f for f in layout[1] if f[0]=='I')
        if layout[0] and frames:
            selected.append(((True,frames),elapsed,values,clocks));indices.append(index);elapsed=0
            if len(selected)==count:break
    return selected,indices


def sample_sender_records(gen,count,rng,station):
    initial=rng.get_state()
    length=max(16,2*count+16)
    for _ in range(4):
        rng.set_state(initial)
        events,traces,stats=gen.sequence(length,rng,station)
        selected,indices=project_sender_records(events,count)
        if len(selected)==count:
            from .sample_receipts import sender_summary
            regimes=gen.planning_profiles[station].regimes
            return selected,dict(stats,output_coverage=sender_summary(selected,regimes),
                                 emitted_records=count,latent_records_sampled=len(events),latent_records_used=indices[-1]+1,
                                 omitted_records=indices[-1]+1-count,projection='I-bearing sender records; omitted-context gaps accumulated; no peer traffic emitted')
        length*=2
    raise RuntimeError('Unable to satisfy sender packet budget from shared scene context')


def generate_sender(*,out,sessions=1,packets=512,scope='total',rate=None,seed=927,station=5,
                    adapter=DEFAULT_ADAPTER,model_path=DEFAULT_MODEL,model=None,temperature=None,gap_cap=None,flood_type=None):
    """Offline one-way flood; exact emitted-packet budget, optional fixed rate."""
    import random
    import torch
    from decimal import Decimal
    from scapy.all import wrpcap
    from .scripts.make_rate_flood import assemble_sender_only,verify_rate_capture
    if rate is not None:rate=validate_rate(rate)
    budgets=packet_budgets(sessions,packets,scope,sender_only=True)
    gen,meta=create_generator('flood',adapter=adapter,model_path=model_path,model=model,temperature=temperature,
                              gap_cap=gap_cap,single_object=True,flood_type=flood_type,sender_only=False)
    pool=[ep for ep in gen.fields['endpoints'] if station is None or ep[-1]==station]
    if not pool:raise ValueError(f'No sender training endpoint for station {station}')
    cpu=random.Random(seed);gpu=torch.Generator(device='cuda').manual_seed(seed);packets_out=[];base=Decimal('1700000000');used=set();endpoints=[];sampling=[];schedules=[]
    for count in budgets:
        client,port,server=cpu.choice(pool)
        while (client,port,server) in used or port==2404:port=1024+(port-1023)%64512
        endpoint=(client,port,server);used.add(endpoint);endpoints.append(endpoint)
        events,stats=sample_sender_records(gen,count,gpu,server);sampling.append(stats)
        elapsed=0;offsets=[]
        for i,event in enumerate(events):
            elapsed+=int(event[1]) if i else 0;offsets.append(elapsed)
        schedules.append(offsets)
        emitted=assemble_sender_only(events,endpoint,base,rate,wire=gen.wire,rng=cpu);packets_out+=emitted;base=emitted[-1].time+1
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as directory:
        pending=Path(directory)/'capture.pcap';wrpcap(str(pending),packets_out)
        validation=verify_rate_capture(pending,budgets,rate,True,gen=gen,sender_expected_offsets=schedules if rate is None else None)
        report=dict(meta,sender_only=True,peer_traffic_emitted=False,context_mode='latent bidirectional context; emitted I records only',
                    seed=seed,budgets=budgets,endpoints=endpoints,field_sampling=sampling,verified=True,
                    request=dict(sessions=sessions,packets=packets,scope=scope,rate_pps=rate),sampled_gap_overridden=rate is not None,validation=validation)
        pending.with_suffix('.report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        pending.replace(out);pending.with_suffix('.report.json').replace(out.with_suffix('.report.json'))
    return report
