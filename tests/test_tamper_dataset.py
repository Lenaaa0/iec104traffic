"""Dataset-integrity checks for the v1 tamper trajectory/instruction datasets."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from iec104_native.tamper.schema import validate_condition, expected_edits, TrajectoryExample

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "datasets/tamper_iec104_v1/trajectory"
INST = ROOT / "datasets/tamper_iec104_v1/instruction"
SKIP = not (TRAJ / "manifest.json").exists() or not (INST / "manifest.json").exists()


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.skipif(SKIP, reason="tamper v1 data has not been built on this machine")
def test_trajectory_splits_and_token_alignment():
    manifest = json.loads((TRAJ / "manifest.json").read_text())
    assert manifest["version"] == "tamper_iec104_v1"
    flow_sets = {}
    ids = {}
    for split in ("train", "validation", "test"):
        rows = load_jsonl(TRAJ / f"{split}.jsonl")
        token_rows = {row["id"]: row for row in load_jsonl(TRAJ / "tokenized" / f"{split}.jsonl")}
        assert len(rows) == len(token_rows)
        assert len(rows) == manifest["splits_stats"][split]["examples"]
        flow_sets[split] = {row["flow_id"] for row in rows}
        ids[split] = {row["id"] for row in rows}
        for row in rows:
            condition = validate_condition(row["condition"])
            assert row["target"]["ca"] == condition.ca
            assert row["target"]["type_id"] == condition.type_id
            assert row["target"]["ioa"] == condition.ioa
            assert expected_edits(row["baseline"], condition) == row["edits"]
            assert row["positive"] == bool(row["edits"])
            token_row = token_rows[row["id"]]
            assert len(token_row["input_ids"]) <= 512
            example = TrajectoryExample(condition, tuple(row["baseline"]), tuple(row["edits"]))
            full = example.full_tokens()
            assert token_row["input_ids"] + [full[-1]] == full
            assert token_row["labels"][:token_row["prompt_len"] - 1] == [-100] * (
                token_row["prompt_len"] - 1)
    assert flow_sets["train"].isdisjoint(flow_sets["validation"])
    assert flow_sets["train"].isdisjoint(flow_sets["test"])
    assert flow_sets["validation"].isdisjoint(flow_sets["test"])
    assert ids["train"].isdisjoint(ids["test"])
    for split in ("train", "validation", "test"):
        types = {int(t) for t in manifest["splits_stats"][split]["by_type"]}
        assert types == {9, 13, 34, 36}


@pytest.mark.skipif(SKIP, reason="tamper v1 data has not been built on this machine")
def test_instruction_corpus_counts_and_schema():
    manifest = json.loads((INST / "manifest.json").read_text())
    assert manifest["version"] == "tamper_unified_v1"
    counts = manifest["counts"]
    for split, count_key in (("train", "train_tamper"), ("validation", "validation_tamper"),
                             ("test", "test_tamper"), ("test_phrases", "test_phrases_tamper")):
        rows = load_jsonl(INST / f"{split}.jsonl")
        tamper = [row for row in rows if row["kind"] == "tamper"]
        assert len(tamper) == counts[count_key]
        for row in tamper:
            condition = validate_condition(row["expected"])
            assert condition.target is not None
            assert "type" in row["instruction"] and "JSON：" in row["instruction"]
            assert row["text"] in row["instruction"]
            # JSON semantic reconstruction is checked by the schema itself;
            # the stored label must be JSON parseable.
            assert json.loads(row["output"])["type"] == "tamper"
    normal_rows = load_jsonl(INST / "holdout_normal_flood.jsonl")
    assert len(normal_rows) == counts["test_normal_flood"]
