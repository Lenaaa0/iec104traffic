# Tamper v1 dataset (IEC-104)

Generated on the training machine by `iec104_native.tamper.build_trajectory_dataset` and
`iec104_native.tamper.instruction_corpus`.  Source normal data are read from
`iec104_native/output/sandi2/sandi2.data.gz`; split groups 0/1/2 are train/validation/test.

## Layout

```
datasets/tamper_iec104_v1/
  trajectory/                         # v1 24-sample target-channel chunks
    train.jsonl, validation.jsonl, test.jsonl
    tokenized/train.jsonl, ...        # edit-list labels
    manifest.json
  trajectory_range/                   # same semantic rows, range+values labels
    train.jsonl, validation.jsonl, test.jsonl
    tokenized/train.jsonl, ...
    manifest.json
  trajectory_range_scale/             # 16000 extra group-0 pairs + official 6000
    train.jsonl, tokenized/train.jsonl
  conditions/                         # unique conditions used by the instruction corpus
  instruction/                        # unified instruction examples
    train.jsonl, validation.jsonl, test.jsonl, test_phrases.jsonl
    holdout_normal_flood.jsonl, manifest.json
  text_field/                         # text prompt, 24-sample chunks (not used for final run)
  text_field_12/                      # text prompt, 12-sample chunks (text field attempt)
```

## Target-channel trajectory schema

- One source flow contains one target channel (`server -> master`, TypeID 9/13/34/36, quality 0).
- A channel is split into consecutive 24-sample chunks by occurrence order.
- `t_ms` is absolute time in milliseconds relative to the first IEC-104 I frame of the flow.
  The range is `[start_ms, end_ms)`.
- A condition targets one `(ca, type_id, ioa)` and has `op=set|add`, plus one signed/absolute
  `value`.  `set` replaces values in the window; `add` adds a signed amount.
- Labels are generated offline by the reference labeler:
  - positive examples: every target-channel sample in the window appears in `edits`;
  - negative examples: no local sample falls in the window, so `edits` is empty.
- Train/validation/test use source groups 0/1/2; no flow is shared between splits.

## Instruction schema

`type` is `normal`, `flood` or `tamper`.  Tamper output example:

```json
{"type":"tamper","op":"set","ca":302,"type_id":36,"ioa":50301,"start_ms":200,"end_ms":600,"value":95.0}
```

Time fields are milliseconds from the first IEC-104 I frame.  The prompt asks the model to
convert seconds to milliseconds itself.  `add` values are signed deltas.  The instruction model
also keeps the existing normal/flood schema and null responses.

## Sizes in the current run

| split | trajectory examples | positive | negative | types | instruction examples |
|---|---:|---:|---:|---|---:|
| train | 6000 | 4500 | 1500 | 1500 each | 6000 tamper + 2658 normal/flood |
| validation | 400 | 300 | 100 | 100 each | 400 tamper + 88 normal/flood |
| test | 600 | 448 | 152 | 150 each | 600 tamper + 17 normal/flood holdout |
| test_phrases | same test conditions | - | - | - | 600 tamper with held-out wrappers |

Field model max token length in the current build: 409 (context configured at 512).

## Additional training variants

- `trajectory_range`: output is `OUT_END | EDIT start end value(start..end) OUT_END`; the
  selected samples must be contiguous.  Used by field checkpoints v3/v4/v5.
- `trajectory_range_scale`: extra 16000 pairs from normal group 0 with 50% positives and
  four TypeIDs; validation/test remain the official group 1/2 split.
- `text_field_12`: each original 24-sample chunk is split into two 12-sample chunks.  Input
  is text (`condition JSON + sample lines`), output is a JSON list `[[idx,new_value],...]`.
  This was a partial attempt (600/2315 steps) and is **not** the selected field model.
- `trajectory_full`: full new target-channel trajectory (every sample's value), no free-form
  index/range list.  This is the later pure-ChatGLM2 field format.
- `trajectory_full_marked`: same, plus an explicit `SAMPLE`/`EDIT` header per sample.
- `trajectory_full_scale`, `trajectory_full_marked_scale`: 22000-example expanded variants.
- The instruction model training corpus was not extended with the scale/text variants.
  The condition parser is evaluated on held-out group-2 conditions and held-out phrasings.

## Ground-truth caveats

These are offline synthetic labeler outputs over real normal event records, not field-labelled
real attacks.  Conditions and tampered values are constructed; the split and labels are
generated before any model training.  No label-derived mapping is used at inference.
