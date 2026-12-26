"""Fit a classifier with mixed replay and validate before opening the test group."""
import copy
import json
import numpy as np
import torch
from scripts.amrita_tracks import folder, source
from scripts.train_camera import base, dest, connect, load, tracks, train, encode, write_json, atomic_write

work=base/"amrita_work"
target=base/"full_amrita"


def classifier():
    state=load(source/"best.pt")
    net=connect.ConnectNet(len(state["labels"]))
    net.load_state_dict(state["weights"])
    net.eval().requires_grad_(False)
    return state,net


@torch.no_grad()
def embed(net,data):
    x,y,ok=data
    features=[]
    for batch in x.split(64):
        both=torch.cat([batch,connect.reflect(batch)])
        delta=torch.diff(both,dim=1,prepend=both[:,:1])
        emb=net.layers[:-1](torch.cat((both,delta),dim=-1).transpose(1,2))
        features.append(torch.stack(emb.chunk(2),dim=1))
    return torch.cat(features),y,ok


class Readout(torch.nn.Module):
    def __init__(self,head):
        super().__init__()
        self.head=head

    def forward(self,x):
        logits=self.head(x)
        ids=logits.softmax(-1).amax(-1).argmax(-1)
        return logits[torch.arange(len(ids)),ids]


def precompute():
    work.mkdir(exist_ok=True)
    state,net=classifier()
    mapping={s:i for i,s in enumerate(state["labels"])}
    (x,y,v),(u,z,_),dev=load(dest/"inputs.pt")
    replay=torch.cat([x[v],u])
    labels=torch.cat([y[v],z])
    sets={"connect":load(base/"recovery/validation.pt"),"include":dev,
          "camera":tracks("validation",mapping),"replay":(replay,labels,torch.ones_like(labels,dtype=torch.bool))}
    saved={"source":connect.sha256(source/"best.pt")}
    for key,data in sets.items():
        saved[key]=embed(net,data)
        print("Encoded",key,len(data[1]),flush=True)
    atomic_write(work/"features.pt",lambda f:torch.save(saved,f))


def dataset(split,mapping):
    rows=json.loads((folder/"split.json").read_text())
    items=[]
    for row in rows:
        if row["split"]!=split:
            continue
        raw=np.load(folder/(row["sha256"]+".npy"))
        seen=(np.linalg.norm(raw[:,:,9]-raw[:,:,0],axis=-1)>1e-5).any(1)
        good=bool(len(raw)>=8 and seen.sum()>=4 and seen.mean()>=.25)
        items.append((encode(raw) if good else np.zeros((32,128),np.float32),mapping[row["target"]],good))
    x,y,v=zip(*items)
    return torch.from_numpy(np.stack(x)),torch.tensor(y),torch.tensor(v)


def eligible(m,b):
    return (m["amrita"]["accuracy"]>b["amrita"]["accuracy"]
            and all(m[k]["accuracy"]>=b[k]["accuracy"]-.01 for k in ("connect","include","camera")))


def run(target=target):
    torch.manual_seed(2026)
    torch.set_num_threads(3)
    target.mkdir(exist_ok=True)
    if (target/"best.pt").exists():
        raise FileExistsError("Refusing to overwrite a frozen run")
    state,net=classifier()
    mapping={s:i for i,s in enumerate(state["labels"])}
    datasets=load(work/"features.pt")
    if datasets.pop("source")!=connect.sha256(source/"best.pt"):
        raise ValueError("Stale cache")
    old,old_y,_=datasets.pop("replay")
    datasets["amrita"]=embed(net,dataset("validation",mapping))
    x,y,v=dataset("train",mapping)
    print("New clips",len(y),"usable",int(v.sum()),flush=True)
    x,y=x[v],y[v]
    new=torch.cat([embed(net,(connect.augment(x) if i else x,y,None))[0] for i in range(10)])
    ny=y.repeat(10)
    head=net.layers[-1].requires_grad_(True)
    readout=Readout(head)
    def measure():
        return {k:train.evaluate(readout,d,len(mapping))[0] for k,d in datasets.items()}
    initial=measure()
    history=[initial]
    chosen=copy.deepcopy(head.state_dict())
    best=0
    research=0
    research_weights=None
    opt=torch.optim.AdamW(head.parameters(),lr=.001)
    for epoch in range(1,9):
        for _ in range(20):
            ids=torch.randint(len(ny),(24,))
            mix=torch.randint(len(old_y),(104,))
            batch=torch.cat((new[ids],old[mix]))
            truth=torch.cat((ny[ids],old_y[mix]))
            logits=head(batch)
            losses=[torch.nn.functional.cross_entropy(view,truth,reduction="none",label_smoothing=.02)
                    for view in logits.unbind(1)]
            loss=torch.minimum(*losses).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
            opt.step()
        metrics=measure()
        history.append(metrics)
        print("Epoch",epoch,{k:round(m["accuracy"],4) for k,m in metrics.items()},flush=True)
        if not research or metrics["amrita"]["accuracy"]>history[research]["amrita"]["accuracy"]:
            research=epoch
            research_weights=copy.deepcopy(head.state_dict())
        if eligible(metrics,initial) and metrics["amrita"]["accuracy"]>history[best]["amrita"]["accuracy"]:
            best=epoch
            chosen=copy.deepcopy(head.state_dict())
    write_json(target/"selection.json",dict(epoch=best,history=history))
    # Archive the strongest Amrita-only candidate separately, without promotion.
    head.load_state_dict(research_weights)
    research_model=dict(state,weights=net.state_dict(),amrita_epoch=research,
                        validation=dict(history[research]["connect"],include=history[research]["include"]))
    research_model["score"]=train.validation_score(research_model["validation"])
    atomic_write(target/"research.pt",lambda f:torch.save(research_model,f))
    head.load_state_dict(chosen)
    state.update(weights=net.state_dict(),amrita_epoch=best,validation=dict(history[best]["connect"],include=history[best]["include"]))
    state["score"]=train.validation_score(state["validation"])
    atomic_write(target/"best.pt",lambda f:torch.save(state,f))
    write_json(target/"label_map.json",mapping)
    write_json(target/"metrics.json",dict(model_id=connect.sha256(target/"best.pt"),labels=state["labels"],
        source_id=connect.sha256(source/"best.pt"),validation=state["validation"],camera_validation=history[best]["camera"],
        amrita_validation=history[best]["amrita"],amrita_epoch=best,train_extra=int(v.sum()),exploratory=True))
    holdout=dataset("test",mapping)
    report={}
    for loc in (source,target):
        engine=connect.load_connect(loc)
        report[loc.name]=train.evaluate(engine.model,holdout,len(mapping))[0]
    net.load_state_dict(load(target/"research.pt")["weights"])
    report["research_epoch_"+str(research)]=train.evaluate(connect.DualView(net),holdout,len(mapping))[0]
    print("Selected",best,report,flush=True)
    write_json(target/"test.json",report)


if __name__=="__main__":
    run()
