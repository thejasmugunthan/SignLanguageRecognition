"""Train on overlapping INCLUDE labels, then adapt on Amrita development groups."""
from pathlib import Path
import copy
import json
import sys
import numpy as np
import torch
from sign_language.features.geometry import relative_features
from sign_language.models.context import ContextNet, features, augment
from sign_language.labels import word
from sign_language.utils.persistence import write_json, atomic_write
from scripts.train_connect import evaluate

work=Path("artifacts/connect/fusion_work")
data=Path("data/features/engineered")
full=Path("artifacts/connect/full_camera")
labels=json.loads((full/"label_map.json").read_text())
lookup={k.lower():k for k in labels}
include=json.loads((data/"label_map.json").read_text())
pairs={v:lookup[word(k).replace(" ","").lower()] for k,v in include.items()
       if word(k).replace(" ","").lower() in lookup}
rows=json.loads(Path("data/amrita/split.json").read_text())
names=sorted(set(pairs.values())|{r["target"] for r in rows if r["split"]=="train"})
mapping={s:i for i,s in enumerate(names)}


def pack(items):
    x,y=zip(*items)
    x=torch.from_numpy(np.stack(x))
    return x,torch.tensor(y),x[:,:,-4:-2].bool().any(-1).sum(1)>=4


def cached(split):
    if json.loads((data/"feature_schema.json").read_text())["version"]!=2:
        raise ValueError("Require schema 2")
    x=np.load(data/f"{split}_X.npy",mmap_mode="r")
    y=np.load(data/f"{split}_y.npy")
    return pack([(features(x[i]),mapping[pairs[label]]) for i,label in enumerate(y) if label in pairs])


def amrita(split,variants=False):
    items=[]
    for row in rows:
        if row["split"]!=split:
            continue
        sha=row["sha256"]
        for v in ([0,1+int(sha[0],16)%2] if variants else [0]):
            raw=np.load(work/f"{sha}_{v}.npy")
            items.append((features(relative_features(raw)),mapping[row["target"]]))
    return pack(items)


def run(adapt,expanded=False):
    adapt=adapt or expanded
    torch.manual_seed(813)
    torch.set_num_threads(3)
    net=ContextNet(len(names))
    phase="expanded" if expanded else "adapt" if adapt else "base"
    path=work/(phase+".pt")
    if path.exists():
        raise FileExistsError(path)
    x,y,v=cached("train")
    x,y=x[v],y[v]
    val=cached("validation")
    epochs=10 if adapt else 24
    if adapt:
        saved=torch.load(work/("adapt.pt" if expanded else "base.pt"),map_location="cpu",weights_only=True)
        if saved["labels"]!=names:
            raise ValueError("Vocabulary mismatch")
        net.load_state_dict(saved["weights"])
        ax,ay,av=amrita("train",True)
        ax,ay=ax[av],ay[av]
        if expanded:
            extra=json.loads(Path("artifacts/connect/context_more/extra.json").read_text())
            groups={(r["target"],r["group"]) for r in rows if r["split"]=="train"}
            used={r["sha256"] for r in rows}
            items=[]
            for r in extra:
                if r["split"]!="train":
                    continue
                sha=r["sha256"]
                if sha in used or (r["target"],r["group"]) not in groups:
                    raise ValueError("Unexpected training clip")
                used.add(sha)
                raw=np.load(work/f"{sha}_0.npy")
                items.append((features(relative_features(raw)),mapping[r["target"]]))
            ex,ey,ev=pack(items)
            ax,ay=torch.cat([ax,ex[ev]]),torch.cat([ay,ey[ev]])
            print("Added",int(ev.sum()),"usable training clips")
        dev=amrita("validation")
        print("Amrita",len(ay),"validation",len(dev[1]),flush=True)
    print("INCLUDE",len(y),"validation",len(val[1]),"classes",len(names),flush=True)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0005 if adapt else .002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00005)
    best=-1
    history=[]
    for epoch in range(1,epochs+1):
        net.train()
        for idx in torch.randperm(len(y)).split(64):
            bx,by=x[idx],y[idx]
            if adapt:
                ids=torch.randint(len(ay),(32 if expanded else 16,))
                bx,by=torch.cat([bx,ax[ids]]),torch.cat([by,ay[ids]])
            logits=net(augment(bx))
            loss=torch.nn.functional.cross_entropy(logits,by,label_smoothing=.03)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        sched.step()
        metrics=evaluate(net,val,len(names))[0]
        score=metrics["macro_f1"]
        if adapt:
            metrics["amrita"]=evaluate(net,dev,len(names))[0]
            score=(score+metrics["amrita"]["macro_f1"])/2
        history.append(metrics)
        if score>best:
            best=score
            record=dict(weights=copy.deepcopy(net.state_dict()),labels=names,epoch=epoch,validation=metrics)
        print(phase,epoch,epochs,round(metrics["accuracy"],4),round(score,4),flush=True)
    atomic_write(path,lambda f:torch.save(record,f))
    write_json(work/(phase+".json"),history)


if __name__=="__main__":
    run("--adapt" in sys.argv,"--expanded" in sys.argv)
