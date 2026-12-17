"""Audit the actual generated PCAPs before applying the grouped fidelity benchmark."""
import argparse
import json
import os
from pathlib import Path
import platform

import numpy
import scapy
import scipy
import sklearn

from iec104_native.evaluation.quality import evaluate_quality
from iec104_native.evaluation.canonical import pcap_runs
from iec104_native.evaluation.fidelity import (
    distribution_report, point_report, matched_point_coverage, window_rows, discriminator,
    copying_report, distance_to_training, utility_report, flow_summaries, merge_summaries,
)
from iec104_native.evaluation.semantic import file_sha256
from iec104_native.evaluation.hard_utility import hard_utility_report
from iec104_native.evaluation.diagnostics import dynamics, matched_variability, shared_numeric_support, timed_matches
from iec104_native.evaluation.scan import evaluate_scan
from iec104_native.evaluation.scan_fidelity import scan_report
from iec104_native.evaluation.headers import compare_headers


def scan_stats(path, expected):
    return evaluate_scan(path, expected)


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def verify(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f'Input hash mismatch: {path}')


def validate_cohort(cohort, scenes):
    items, seen, hashes = [], set(), set()
    for item in cohort['files']:
        scene = item['scene']
        if scene not in scenes:
            continue
        key = scene, item['seed']
        if key in seen or item['sha256'] in hashes:
            raise ValueError('Duplicate scene/seed or identical PCAP cannot count as a new sample')
        seen.add(key)
        hashes.add(item['sha256'])
        budget = cohort['requests']['scan' if scene == 'portscan' else scene]
        checkpoint = cohort['scan_checkpoint_sha256' if scene == 'portscan' else 'scene_checkpoint_sha256']
        if budget != item['packets'] or item.get('checkpoint_sha256', checkpoint) != checkpoint:
            raise ValueError(f'Inconsistent budget or checkpoint: {key}')
        path = Path(item['path'])
        verify(path, item['sha256'])
        if 'report_sha256' in item:
            verify(path.with_suffix('.report.json'), item['report_sha256'])
        items.append(item)
    for scene in scenes:
        requested = cohort.get('scan_seeds',cohort['seeds']) if scene == 'portscan' else cohort['seeds']
        if not requested or sorted(seed for kind,seed in seen if kind == scene) != sorted(requested):
            raise ValueError(f'Missing, repeated or unexpected seed for {scene}')
    if len({Path(i['path']).stem for i in items}) != len(items):
        raise ValueError('Capture names collide in reports')
    return items


def assess_scene(scene, items, refs, out, exe, view):
    ds, meta = {}, {}
    for role in ('train_source', 'test'):
        item = refs['subsets'][scene+'_'+role]
        path = Path(item['path'])
        verify(path, item['sha256'])
        ds[role], meta[role] = pcap_runs(path,scene+'-'+role,flood=scene=='flood')
    train, real = ds['train_source'], ds['test']
    captures, synth, protocol, invalid = {}, [], [], []
    header_fidelity = {}
    for item in items:
        path = Path(item['path'])
        print('ASSESS', path.name, flush=True)
        contract = dict(packets=item['packets'], flows=item.get('flows', 1), packet_scope='all', traffic_view=view)
        q = evaluate_quality(path, expected=contract, capture_mode='synthetic', tshark=exe)
        save(out/(path.stem+'.quality.json'), q)
        s = q['protocol']
        protocol.append(dict(name=path.stem, scene=scene, semantic=s['semantic'],
                             business_semantic=s['semantic_components']['business_messages'],
                             interaction=s['interaction'], coverage=s['coverage'],
                             flow_macro=s['flow_macro_semantic_percent'], business=q['business'],
                             wire=s['transport_integrity']['summary'], task=q['task'],
                             decoder=q['independent_decoder']['status'],gate=q['protocol_and_task_gate']))
        accepted = {'assessed_protocol_and_task_checks_pass'}
        if view == 'server_i_only':
            accepted.add('primary_pass_interaction_partial')
        if q['protocol_and_task_gate']['status'] not in accepted or not s['acceptance']['zero_semantic_errors']:
            invalid.append(path.name)
        runs, meta[path.stem] = pcap_runs(path,path.stem,flood=scene=='flood')
        captures[path.stem] = runs
        synth.extend(runs)
        header_fidelity[path.stem] = compare_headers(refs['subsets'][scene+'_test']['path'], path)
    if invalid:
        return dict(status='not_assessed_invalid_cohort',invalid=invalid),protocol,None
    hist = {k:dict(merge_summaries(flow_summaries(v).values())['objects'])
            for k,v in [('real',real),('synthetic',synth)]}
    r = dict(status='retrospective_diagnostic', adapter=meta, object_histograms=hist,
             header_fidelity=header_fidelity,
             distributions=distribution_report(real,synth,300),
             per_file={k:distribution_report(real,v,0) for k,v in captures.items()},
             points=point_report(train,real,synth), matched_point_budget=matched_point_coverage(real,synth),
             point_support=shared_numeric_support(train,real,synth),
             matched_variability=matched_variability(real,synth),
             copying=copying_report(train,real,synth), timed_matches=timed_matches(train,real,synth),discriminators={},
             training_source_diagnostic=distribution_report(train,synth,100))
    if scene == 'normal':
        r['dynamics'] = {name:dynamics(v) for name,v in [('real',real),('synthetic',synth),*captures.items()]}
    for width in (32,16,64):
        rw, sw = window_rows(real,width), window_rows(synth,width)
        save(out/f'{scene}_windows_{width}.json',dict(real=rw,synthetic=sw))
        r['discriminators'][str(width)] = discriminator(rw,sw,99 if width==32 else 0,controls=width==32)
        if width == 32:
            r['dcr'] = distance_to_training(window_rows(train),rw,sw)
    return r, protocol, (train,real,synth)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--references',type=Path,default=Path('reports/evaluation_v2_2026-12-08/raw_reference'))
    ap.add_argument('--scenes',nargs='+',choices=['normal','flood','portscan'])
    ap.add_argument('--flood-view',choices=['server_i_only','full_bidirectional'])
    ap.add_argument('--scan-reference',type=Path,help='Original SANDI scan capture for audited temporal tail')
    ap.add_argument('--scan-corpus',type=Path,default=Path('iec104_native/output/sandi_portscan'))
    ap.add_argument('--expanded-flood',type=Path,help='Additional retrospective reference, never replaces primary')
    ap.add_argument('--tshark',type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cohort = json.loads((args.captures/'cohort.json').read_text())
    scenes = set(args.scenes or [x['scene'] for x in cohort['files']])
    if not scenes or scenes-{'normal','flood','portscan'}:
        ap.error('Empty or unknown scene list')
    items = validate_cohort(cohort,scenes)
    exe = args.tshark
    if exe is None and 'PYTHONUSERBASE' in os.environ:
        candidate = Path(os.environ['PYTHONUSERBASE'])/'opt/tshark/usr/bin/tshark'
        if candidate.is_file():
            exe = candidate
    files = [*Path('iec104_native/evaluation').glob('*.py'),Path(__file__)]
    result = dict(version='cohort-quality-v4',cohort=cohort,evaluated_scenes=sorted(scenes),
                  versions=dict(python=platform.python_version(),numpy=numpy.__version__,
                                scipy=scipy.__version__,sklearn=sklearn.__version__,scapy=scapy.__version__),
                  metric_source_sha256={str(p):file_sha256(p) for p in files},
                  protocol=[],scenes={},portscan=[])
    data = {}
    if scenes & {'normal','flood'}:
        source = args.references/'manifest.json'
        refs = json.loads(source.read_text())
        result['reference_sha256'] = file_sha256(source)
    for scene in ('normal','flood'):
        if scene not in scenes:
            continue
        default_view = 'full_bidirectional' if cohort.get('flood_view') == 'full_bidirectional' else 'server_i_only'
        view = 'full_bidirectional' if scene=='normal' else (args.flood_view or default_view)
        selected = [x for x in items if x['scene']==scene]
        metrics, rows, ds = assess_scene(scene,selected,refs,args.out,exe,view)
        result['protocol'].extend(rows)
        result['scenes'][scene] = metrics
        if ds is not None:
            data[scene] = ds
            if scene == 'flood' and args.expanded_flood:
                extra, info = pcap_runs(args.expanded_flood,'expanded',flood=True)
                metrics['retrospective_only'] = dict(sha256=file_sha256(args.expanded_flood),
                    source=info,distributions=distribution_report(extra,ds[2]))
        save(args.out/'results.json',result)
        print('DONE',scene,flush=True)
    if len(data) == 2:
        cohorts = [data[k][i] for i in range(3) for k in ('normal','flood')]
        result['utility'] = utility_report(*cohorts)
        result['hard_utility'] = hard_utility_report(*cohorts)
    if 'portscan' in scenes:
        scans = {}
        for item in items:
            if item['scene'] != 'portscan':
                continue
            p = Path(item['path'])
            print('ASSESS',p.name,flush=True)
            q,scans[p.stem] = evaluate_scan(p,item['packets'],1,exe,return_runs=True)
            save(args.out/(p.stem+'.quality.json'),q)
            result['portscan'].append(dict(name=p.stem,**q))
            if args.scan_reference and result.get('scan_header_fidelity') is None:
                result['scan_header_fidelity'] = {}
            if args.scan_reference:
                result['scan_header_fidelity'][p.stem] = compare_headers(args.scan_reference, p, syn_only=True, dominant_source=True)
        result['scan_fidelity'] = (scan_report(scans,args.scan_corpus,args.scan_reference,exe)
                                   if args.scan_reference else dict(status='not_assessed_missing_reference'))
    for item in items:
        verify(item['path'],item['sha256'])
    for path, digest in result['metric_source_sha256'].items():
        verify(path,digest)
    result['complete'] = True
    save(args.out/'results.json',result)
    print('EVALUATION COMPLETE',flush=True)


if __name__=='__main__':
    main()
