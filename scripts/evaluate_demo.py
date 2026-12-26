"""Evaluate the frozen demo on INCLUDE and separate Amrita test takes."""
import csv
import json
import numpy as np
import torch
from scripts.train_demo import c, out, metrics, probabilities, write_json
from scripts.check_expansion import held_out
from sign_language.models.connect import load_connect
from sign_language.labels import word


@torch.inference_mode()
def run():
    engine = load_connect(out)
    labels = {s.lower():i for i,s in engine.label_map.items()}
    with (c.data/"feature_manifest.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"]=="test" and r["status"]=="success"]
    arr = np.load(c.data/"test_X.npy", mmap_mode="r")
    assert len(rows) == len(arr)
    x = torch.from_numpy(np.stack([c.features(a) for a in arr]))
    y = torch.tensor([labels.get(word(r["class_name"]).replace(" ","").lower(),50) for r in rows])
    more = held_out(json.loads((out.parent/"context_more/extra.json").read_text()),c.rows)
    ax = torch.from_numpy(np.stack([c.features(c.relative_features(
        np.load(c.work/(r["sha256"]+"_0.npy")))) for r in more]))
    ay = torch.tensor([labels[r["target"].lower()] for r in more])
    tests = [(x,y),(ax,ay)]
    probs = [torch.cat([probabilities(engine.model,b) for b in a.split(64)]) for a,_ in tests]
    _, counts = metrics(probs,tests,engine.threshold)
    print(counts)
    write_json(out/"test.json",dict(model_id=engine.model_id,include=counts[0],amrita=counts[1]))


if __name__ == "__main__":
    run()
