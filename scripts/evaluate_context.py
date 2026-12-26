"""Run a paired test after freezing the context policy. Never train on these rows."""
import csv
import hashlib
import numpy as np
import torch
from scripts.fuse_context import folder, data, full, scores, summarize, features, load_connect, write_json
from sign_language.features.isl_connect import encode
from sign_language.labels import word


def test_rows(label_map):
    with open("data/splits/test.csv") as stream:
        files={hashlib.sha256(r["video"].encode()).hexdigest()[:24]+".npz":r for r in csv.DictReader(stream)}
    with (data/"feature_manifest.csv").open() as stream:
        manifest=[r for r in csv.DictReader(stream) if r["split"]=="test" and r["status"]=="success"]
    arr=np.load(data/"test_X.npy",mmap_mode="r")
    assert len(manifest)==len(arr)==len(files)
    labels={s.lower():s for s in label_map.values()}
    items=[]
    for i,row in enumerate(manifest):
        original=files[row["file"]]
        assert original["class_name"]==row["class_name"]
        size=np.array([int(original["width"]),int(original["height"])])
        scaled=np.maximum(1,np.rint(size*256/size.max()))
        with np.load(data.parent/"test"/row["file"]) as f:
            hands=[]
            for side in ("left_hand","right_hand"):
                pts=f[side].copy()
                pts[...,:2]=(pts[...,:2]*256-(256-scaled)//2)/scaled
                pts[...,2]*=256/scaled[0]
                pts[~f[side+"_mask"].astype(bool)]=0
                hands.append(pts)
        raw=np.stack(hands,axis=1)
        label=labels.get(word(row["class_name"]).replace(" ","").lower())
        try:
            encoded=encode(raw)
        except ValueError:
            encoded=np.zeros((32,128),np.float32)
        items.append((label,torch.from_numpy(encoded),features(arr[i])))
    return items


if __name__=="__main__":
    import sys
    if "--expanded" in sys.argv:
        folder=folder.parent/"full_context_v2"
    torch.set_num_threads(2)
    engine=load_connect(folder)
    samples=test_rows(engine.label_map)
    results=scores(engine,engine.context_net,samples)
    for i,(_,hand,_) in enumerate(samples):
        if not hand[:,-2:].any():
            results[i]=(results[i][0],(None,0.),(None,0.))
    report=dict(model_id=engine.model_id,baseline=summarize(results,dict(bypass=0.)),
                combined=summarize(results,engine.policy))
    write_json(folder/"include_test.json",report)
    print(report)
