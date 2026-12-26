"""Choose a selective second pass on development clips, then freeze and evaluate."""
import csv
import hashlib
import itertools
from scripts.train_context import (ContextNet, work, data, full, rows, names, features,
                                   relative_features, write_json, atomic_write)
import torch
import numpy as np
import json
from pathlib import Path
from sign_language.models.context import decide
from sign_language.models.connect import load_connect, sha256
from sign_language.features.include_hands import read_split
from sign_language.labels import word

folder=full.parent/"full_context"


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def include_pairs(split):
    manifest=[r for r in csv.DictReader((data/"feature_manifest.csv").open())
              if r["split"]==split and r["status"]=="success"]
    arr=np.load(data/f"{split}_X.npy",mmap_mode="r")
    assert len(manifest)==len(arr)
    index={r["file"]:i for i,r in enumerate(manifest)}
    labels={k.lower():k for k in json.loads((full/"label_map.json").read_text())}
    labels_all=sorted({word(r["class_name"]).replace(" ","").lower() for r in manifest})
    hands,hashes=read_split(dict(zip(labels_all,range(len(labels_all)))),split)
    table={r["sha256"]:r for r in csv.DictReader(open(f"data/splits/{split}.csv"))}
    records=[]
    for i,digest in enumerate(hashes):
        row=table[digest]
        key=hashlib.sha256(row["video"].encode()).hexdigest()[:24]+".npz"
        j=index[key]
        assert manifest[j]["class_name"]==row["class_name"]
        name=labels_all[int(hands[1][i])]
        assert word(row["class_name"]).replace(" ","").lower()==name
        records.append((labels.get(name),hands[0][i],features(arr[j])))
    return records


@torch.inference_mode()
def scores(engine,net,records):
    results=[]
    for start in range(0,len(records),64):
        group=records[start:start+64]
        a=torch.stack([r[1] for r in group])
        x=torch.from_numpy(np.stack([r[2] for r in group]))
        h=engine.model(a).softmax(1).max(1)
        c=net(x).softmax(1).max(1)
        for i,(label,_,_) in enumerate(group):
            p=(engine.label_map[int(h.indices[i])],float(h.values[i]))
            aux=(names[int(c.indices[i])],float(c.values[i]))
            if x[i,:,-4:-2].bool().any(1).sum()<4 or x[i,:,-2].sum()<4:
                aux=(None,0.)
            results.append((label,p,aux))
    return results


def amrita_pairs(engine,net,records=rows,split="validation"):
    results=[]
    for row in records:
        if row["split"]!=split:
            continue
        sha=row["sha256"]
        raw=np.load(f"data/amrita/{sha}.npy")
        p=engine.predict(raw)
        seen=(np.linalg.norm(raw[:,:,9]-raw[:,:,0],axis=-1)>1e-5).any(1)
        primary=(p["sign"],p["confidence"]) if seen.sum()>=4 and seen.mean()>=.25 else (None,0.)
        ctx=np.load(work/f"{sha}_0.npy")
        second=(None,0.)
        if ctx[:,-4:-2].any(1).sum()>=4 and ctx[:,-2].sum()>=4:
            with torch.inference_mode():
                prob,idx=net(torch.from_numpy(features(relative_features(ctx)))[None]).softmax(1)[0].max(0)
            second=(names[int(idx)],float(prob))
        results.append((row["target"],primary,second))
    return results


def summarize(items,policy):
    out=[(label,decide(p,q,policy)) for label,p,q in items]
    known=[x for x in out if x[0] is not None]
    unknown=[x for x in out if x[0] is None]
    return dict(total=len(known),correct=sum(a==b for a,b in known),wrong=sum(a!=b and b!=None for a,b in known),
                unknown=len(unknown),false_accept=sum(b is not None for a,b in unknown))


def run(folder=folder, phases=("base","adapt")):
    torch.set_num_threads(3)
    folder.mkdir(exist_ok=False)
    engine=load_connect(full)
    records=include_pairs("validation")
    candidates=[]
    for phase in phases:
        saved=load(work/(phase+".pt"))
        assert names==saved["labels"]
        net=ContextNet(len(names))
        net.load_state_dict(saved["weights"])
        net.eval()
        inc=scores(engine,net,records)
        am=amrita_pairs(engine,net)
        for bypass,conflict,rescue,minimum in itertools.product((.7,.85,.95),( .5,.75),(.65,.85),(.5,.6)):
            policy=dict(bypass=bypass,conflict=conflict,rescue=rescue,minimum=minimum)
            a,b=summarize(inc,policy),summarize(am,policy)
            # Weight both domains equally and penalize false speech.
            utility=sum((r["correct"]-.5*r["wrong"])/r["total"] for r in (a,b))-a["false_accept"]/max(1,a["unknown"])
            candidates.append(dict(phase=phase,policy=policy,include=a,amrita=b,utility=utility))
    baseline=dict(bypass=0.)
    best=max(candidates,key=lambda c:c["utility"])
    report=dict(baseline=[summarize(inc,baseline),summarize(am,baseline)],best=best,candidates=candidates)
    write_json(folder/"selection.json",report)
    print(report["baseline"],best,flush=True)
    hand=load(full/"best.pt")
    hand["context"]=dict(load(work/(best["phase"]+".pt")),policy=best["policy"])
    atomic_write(folder/"best.pt",lambda f:torch.save(hand,f))
    write_json(folder/"label_map.json",json.loads((full/"label_map.json").read_text()))
    write_json(folder/"metrics.json",dict(model_id=sha256(folder/"best.pt"),source_id=engine.model_id,
        context_classes=len(names),validation=best,exploratory=True))
    load_connect(folder)


if __name__=="__main__":
    import sys
    if "--expanded" in sys.argv:
        run(full.parent/"full_context_v2", ("expanded",))
    else:
        run()
