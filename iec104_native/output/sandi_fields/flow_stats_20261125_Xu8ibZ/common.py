import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
BASE = Path('iec104_native/output/sandi_fields')
JOINT = BASE / 'joint_fields_20261125_YEPTxd'
PHASE = BASE / 'shared_phase_BXua0G'
REFINE = PHASE / 'refine_N15iqm'
EVENT = REFINE / 'event_TCOg3p'
SCENES = ('site_normal', 'lab_flood')
SEEDS = list(range(801,817))
DRAWS = 128
MEASURES = ('n','windows','delta')

def read(path):
    return path.read_text() and json.loads(path.read_text())

def save(name, obj):
    dest=OUT / name
    temp=dest.with_suffix(dest.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(dest)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def protocol():
    return dict(manifest=sha(JOINT/'manifest.json'), parent=sha(PHASE/'phase.pt'),
        original_files={p.name:sha(p) for p in [REFINE/'selected_fields.npz',EVENT/'flow_selected.json',EVENT/'coupling_result.json',EVENT/'reference.pkl']},
        seeds=SEEDS, draws_per_seed=DRAWS, train_seed=9281, epochs=48, candidate_epochs=[4,8,16,32,48],
        sampling='Scene and independent PRNG only. Score after generation. No matched test identities or target lengths.',
        representation='Anonymous flow-level summaries only. Full windows start at first TCP frame. Preserve empty seconds and zero-event flows. Half-open intervals, boundary events in residual bin per original reference.',
        metrics='Wasserstein-1: n ASDU per flow across all TCP flows; ASDU per full second with equal flow weight then equal window weight; per-flow mean absolute adjacent-window change across flows with 2+ complete windows. Undefined values excluded only for the relevant metric.',
        baseline='Legacy idealized fixed cadence 24 events, full windows at 1, adjacent change 0. Empirical baseline uniformly resamples scene training flows.',
        model='Training-only summary prototypes grouped by scene, measurement availability and event presence, then by total-event rank blocks. Shared trainable backbone LoRA and new scene-conditioned prototype logits; same-scene support mask. Representatives minimize distance to within-group feature medians.',
        selection='Minimize largest of six validation W1 distances scaled by 1 + same-scene train/validation W1. Exact population distances. Ties favor earlier epoch.',
        gates='Per endpoint: median seed error strictly lower than fixed cadence for improvement; absolute acceptance uses exact training-vs-validation W1. Normal frozen field branch regression tolerance 1e-9 vs prior matched-seed metrics on validation/test given event counts. Autonomous normal header TV evaluated separately with generated lengths.',
        previously_exposed_test=True)
