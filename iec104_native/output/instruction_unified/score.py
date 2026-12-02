"""Score the unified router model raw output on holdout + validation."""
import argparse
import json
from corpus import OUT, prompt, write_json
from iec104_generation.trafficllm_backend import ChatGLM2Backend

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text")
    parser.add_argument("--base", action="store_true")
    parser.add_argument("--adapter", default="adapter", help="adapter dir name under OUT")
    args = parser.parse_args()
    backend = ChatGLM2Backend("models/chatglm2/chatglm2-6b",
                              None if args.base else str(OUT / args.adapter),
                              pre_seq_len=None if args.base else 128,
                              dtype="float16", max_new_tokens=72)
    def infer(text):
        raw = backend.generate(prompt(text))
        try:
            return dict(text=text, raw=raw, parsed=True, query=json.loads(raw))
        except ValueError:
            return dict(text=text, raw=raw, parsed=False)
    if args.text is not None:
        print(json.dumps(infer(args.text), ensure_ascii=False, indent=2))
        return
    report = {}
    groups = [
        ("holdout", json.loads((OUT / "holdout.json").read_text())),
        ("validation", [json.loads(l) for l in (OUT / "validation.jsonl").read_text().splitlines()]),
    ]
    for group, cases in groups:
        rows = []
        for case in cases:
            row = infer(case["text"])
            if "expected" in case:
                expected = case["expected"]
            else:
                expected = None if case["output"] == "null" else json.loads(case["output"])
            row["expected"] = expected
            row["passed"] = row["parsed"] and row["query"] == expected
            if "kind" in case:
                row["kind"] = case["kind"]
            rows.append(row)
        report[group] = dict(correct=sum(r["passed"] for r in rows), n=len(rows), rows=rows)
        print(group, report[group]["correct"], len(rows), flush=True)
    write_json(OUT / ("base_scores.json" if args.base else "scores.json"), report)

if __name__ == "__main__":
    main()
