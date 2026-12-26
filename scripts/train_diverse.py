"""Train a separate classifier head, never modify the live camera bundle."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from scripts.train_camera import tracks, load, dest, base, train, connect, encode, write_json, atomic_write
from scripts.diverse_tracks import folder
from sign_language.features.isl_connect import STEPS, DIM

source = base/"full_camera"
target = base/"full_diverse"


def dataset(split, mapping):
    rows=json.loads((folder/"split.json").read_text())
    if len({r["source"] for r in rows})!=len(rows) or len({r["sha256"] for r in rows})!=len(rows):
        raise ValueError("Repeated external source")
    samples=[]
    for r in rows:
        if r["split"]!=split:
            continue
        raw=np.load(folder/(r["sha256"]+".npy"))
        seen=(np.linalg.norm(raw[:,:,9]-raw[:,:,0],axis=-1)>1e-5).any(1)
        ok=bool(len(raw)>=8 and seen.sum()>=4 and seen.mean()>=.25)
        samples.append((encode(raw) if ok else np.zeros((STEPS,DIM),np.float32),mapping[r["target"]],ok))
    x,y,ok=zip(*samples)
    return torch.from_numpy(np.stack(x)),torch.tensor(y),torch.tensor(ok)


def run():
    torch.set_num_threads(1)
    torch.manual_seed(141)
    target.mkdir(exist_ok=True)
    if (target/"best.pt").exists():
        raise FileExistsError(target)
    state=load(source/"best.pt")
    labels=state["labels"]
    mapping={k:i for i,k in enumerate(labels)}
    model=connect.ConnectNet(len(labels))
    model.load_state_dict(state["weights"])
    model.eval().requires_grad_(False)
    head=model.layers[-1]
    head.requires_grad_(True)
    net=connect.DualView(model)
    (x,y,v),(u,z,_),dev=load(dest/"inputs.pt")
    replay=torch.cat([x[v],u])
    ry=torch.cat([y[v],z])
    x,y,v=dataset("train",mapping)
    x,y=x[v],y[v]
    print("New usable clips",len(x),"classes",len(y.unique()),flush=True)
    val=load(base/"recovery/validation.pt")
    dev_sets=[tracks("validation",mapping),dev,tuple(t[::5] for t in val)]
    def measure():
        return [train.evaluate(net,d,len(labels))[0] for d in dev_sets]
    opt=torch.optim.AdamW(head.parameters(),lr=.00065)
    baseline=measure()
    history=[baseline]
    print("Baseline",baseline,flush=True)
    best=None
    for epoch in range(1,5):
        for _ in range(15):
            new_ids=torch.randint(len(x),(16,))
            old_ids=torch.randint(len(replay),(80,))
            batch=connect.augment(torch.cat([x[new_ids],replay[old_ids]]))
            truth=torch.cat([y[new_ids],ry[old_ids]])
            a,b=model(torch.cat((batch,connect.reflect(batch)))).chunk(2)
            losses=[torch.nn.functional.cross_entropy(logits,truth,reduction="none",label_smoothing=.03) for logits in (a,b)]
            loss=torch.minimum(*losses).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
            opt.step()
        metrics=measure()
        score=sum(m["macro_f1"] for m in metrics)/3
        print(epoch,score,[r["accuracy"] for r in metrics],flush=True)
        history.append(metrics)
        if best is None or score>best["score"]:
            best=dict(state,weights=copy.deepcopy(model.state_dict()),score=score,diversity_epoch=epoch)
    write_json(target/"selection.json",history)
    atomic_write(target/"best.pt",lambda f:torch.save(best,f))
    write_json(target/"label_map.json",mapping)
    model.load_state_dict(best["weights"])
    validation=train.evaluate(net,val,len(labels))[0]
    validation["include"]=history[best["diversity_epoch"]][1]
    write_json(target/"metrics.json",dict(model_id=connect.sha256(target/"best.pt"),
        labels=labels,validation=validation,camera_validation=history[best["diversity_epoch"]][0],
        diversity_epoch=best["diversity_epoch"],source_id=connect.sha256(source/"best.pt"),
        exploratory=True,train_extra=len(x),threshold=best["threshold"]))
    holdout=dataset("holdout",mapping)
    report={}
    for path in (source,target):
        engine=connect.load_connect(path)
        report[path.name]=train.evaluate(engine.model,holdout,len(labels))[0]
    print("Frozen comparison",report)
    write_json(target/"holdout.json",report)


if __name__=="__main__":
    run()
