"""Exploratory evaluation after observing a handedness imbalance in test signers."""
from scripts.recover_connect import *


def run():
    src = base/"full_recovered"
    dst = base/"full_hands"
    dst.mkdir(exist_ok=True)
    engine = connect.load_connect(src)
    net = connect.HandPreference(engine.model)
    mapping = json.loads((src/"label_map.json").read_text())
    dev, _ = read_split(mapping, "validation")
    validation = torch.load(out/"validation.pt", weights_only=True)
    metrics, _ = train.evaluate(net, validation, len(mapping))
    metrics["include"], _ = train.evaluate(net, dev, len(mapping))
    print("Validation", metrics, flush=True)
    check = torch.load(out/"unseen.pt", weights_only=True)
    results, predictions = train.evaluate(net, check, len(mapping))
    print("Exploratory", results, flush=True)
    saved = torch.load(src/"best.pt", weights_only=True)
    saved.update(normalize_left=True, validation=metrics, score=train.validation_score(metrics))
    atomic_write(dst/"best.pt", lambda f: torch.save(saved, f))
    digest = connect.sha256(dst/"best.pt")
    report = json.loads((src/"unseen.json").read_text())
    report.update(model_id=digest, exploratory=True)
    for row, pred in zip(report["trials"], predictions, strict=True):
        row["prediction"] = engine.label_map.get(pred)
    write_json(dst/"unseen.json", report)
    write_json(dst/"label_map.json", mapping)
    manifest = json.loads((src/"metrics.json").read_text())
    manifest.update(model_id=digest, validation=metrics, unseen=results, unseen_accuracy=results["accuracy"],
                    normalize_left=True, exploratory=True)
    write_json(dst/"metrics.json", manifest)
    assert train.evaluate(connect.load_connect(dst).model, check, len(mapping))[1] == predictions


if __name__ == "__main__":
    torch.set_num_threads(3)
    run()
