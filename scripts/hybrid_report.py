"""Pair the saved demo outcomes with a completed hybrid test manifest."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.hybrid_data import ROOT
from sign_language.models.connect import sha256


def summarize(rows):
    correct = sum(r["correct"] for r in rows)
    rejected = sum(r["prediction"] is None for r in rows)
    return dict(clips=len(rows), correct=correct, rejected=rejected,
                wrong=len(rows)-correct-rejected, accuracy=correct/len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    out = parser.parse_args().candidate
    model = sha256(Path("artifacts/connect/demo50/best.pt"))
    manifest = json.loads((out/"manifest.json").read_text())
    scores = json.loads((out/"results.json").read_text())
    demo = []
    counts = Counter()
    for split, path, digest in manifest:
        p = Path(path)
        counts[split+"_"+p.suffix[1:]] += 1
        if split != "test":
            continue
        source = p.relative_to(ROOT)
        record = json.loads((ROOT/"baseline"/model/source.with_suffix(".json")).read_text())
        if (record["sha256"] != digest or record["model"] != model or
                record["source"] != str(source.with_suffix(".mp4"))):
            raise ValueError(f"Unmatched baseline for {path}")
        demo.append(record)
    if len(demo) != scores["hybrid_test"]["clips"]:
        raise ValueError("Incomplete test pairing")
    baseline = summarize(demo)
    baseline["by_signer"] = {
        user: summarize([r for r in demo if Path(r["source"]).parent.name == user])
        for user in scores["hybrid_test"]["by_signer"]}
    report = dict(demo_model=model, sources=counts, demo=baseline,
                  graph=scores["graph_test"], hybrid=scores["hybrid_test"],
                  deployment="Retain current demo. Hybrid has no rejection policy or volunteer validation.")
    with (out/"comparison.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    print(report)


if __name__ == "__main__":
    main()
