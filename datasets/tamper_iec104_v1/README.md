# Tamper v1 dataset (IEC-104)

Generated on the training machine by `iec104_native.tamper.build_trajectory_dataset` and
`iec104_native.tamper.instruction_corpus`.  Source normal data are read from
`iec104_native/output/sandi2/sandi2.data.gz`; split groups 0/1/2 are train/validation/test.

## Layout

```
datasets/tamper_iec104_v1/
  trajectory/
    train.jsonl, validation.jsonl, test.jsonl       # human-readable semantic examples
    tokenized/train.jsonl, ...                      # input_ids / labels for the field model
    manifest.json
  conditions/
    train.jsonl, validation.jsonl, test.jsonl       # unique tamper conditions
  instruction/
    train.jsonl, validation.jsonl, test.jsonl       # in-distribution phrasing
    test_phrases.jsonl                              # held-out phrasing
    holdout_normal_flood.jsonl
    manifest.json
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

## Ground-truth caveats

These are offline synthetic labeler outputs over real normal event records, not field-labelled
real attacks.  Conditions and tampered values are constructed; the split and labels are
generated before any model training.  No label-derived mapping is used at inference.
