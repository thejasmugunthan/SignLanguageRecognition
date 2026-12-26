"""Fit only the final layer using app-tracked hands. Select before diagnostics."""
import copy
import json

import numpy as np
import torch
from scripts.adapt_connect import base, connect, dest, load, out, train, write_json, atomic_write
from sign_language.features.isl_connect import encode

work = base/"camera_work"
target = base/"full_camera"
source = base/"full_adapt"


def tracks(split, mapping):
    data = []
    for row in json.loads((work/"tracks.json").read_text()):
        if row["split"] != split:
            continue
        raw = np.load(work/(row["digest"]+".npy"))
        seen = (np.linalg.norm(raw[:,:,9]-raw[:,:,0],axis=-1)>1e-5).any(1)
        good = len(raw)>=8 and seen.sum()>=4 and seen.mean()>=.25
        data.append((encode(raw) if good else np.zeros((32,128),np.float32), mapping[row["target"]],bool(good)))
    x,y,valid=zip(*data)
    return torch.from_numpy(np.stack(x)),torch.tensor(y),torch.tensor(valid,dtype=torch.bool)


def eligible(metrics, baseline):
    return (metrics["camera"]["accuracy"] > baseline["camera"]["accuracy"]
            and all(metrics[k]["accuracy"] >= baseline[k]["accuracy"]-.01
                    for k in ("connect","include")))


def run():
    torch.set_num_threads(3)
    torch.manual_seed(83)
    target.mkdir(exist_ok=True)
    if (target/"metrics.json").exists():
        raise FileExistsError("Preserving existing camera results")
    saved=load(source/"best.pt")
    labels=saved["labels"]
    mapping={s:i for i,s in enumerate(labels)}
    model=connect.ConnectNet(len(labels))
    model.load_state_dict(saved["weights"])
    model.eval().requires_grad_(False)
    head=model.layers[-1]
    head.requires_grad_(True)
    net=connect.DualView(model)
    cam, y, ok=tracks("train",mapping)
    cam, y=cam[ok],y[ok]
    (replay, ry, valid), (ix,iy,_), dev=load(dest/"inputs.pt")
    replay=torch.cat((replay[valid],ix))
    ry=torch.cat((ry[valid],iy))
    sets={"camera":tracks("validation",mapping),"include":dev,"connect":load(out/"validation.pt")}
    print("Camera training clips",len(y),"replay",len(ry),flush=True)

    def measure():
        return {k:train.evaluate(net,v,len(labels))[0] for k,v in sets.items()}

    baseline=measure()
    print("Baseline",baseline,flush=True)
    history=[baseline]
    best=0
    chosen=copy.deepcopy(saved)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.0008)
    for epoch in range(1,4):
        for batch in range(20):
            ids=torch.randint(len(cam),(24,))
            others=torch.randint(len(ry),(104,))
            x=connect.augment(torch.cat((cam[ids], replay[others])))
            targets=torch.cat((y[ids],ry[others]))
            # Train the orientation that best represents each training label.
            logits=model(torch.cat((x,connect.reflect(x)))).chunk(2)
            losses=[torch.nn.functional.cross_entropy(p,targets,reduction="none",label_smoothing=.02)
                    for p in logits]
            loss=torch.minimum(*losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
            optimizer.step()
        metrics=measure()
        print("Epoch",epoch,metrics,flush=True)
        history.append(metrics)
        if eligible(metrics,baseline) and metrics["camera"]["accuracy"]>history[best]["camera"]["accuracy"]:
            chosen["weights"]=copy.deepcopy(model.state_dict())
            best=epoch
    chosen.update(camera_epoch=best, validation=dict(history[best]["connect"],include=history[best]["include"]))
    chosen["score"]=train.validation_score(chosen["validation"])
    write_json(target/"selection.json",dict(selected=best,history=history))
    atomic_write(target/"best.pt",lambda f:torch.save(chosen,f))
    write_json(target/"label_map.json",mapping)
    model.load_state_dict(chosen["weights"])
    digest=connect.sha256(target/"best.pt")
    report=json.loads((source/"unseen.json").read_text())
    metrics, predictions=train.evaluate(net,load(out/"unseen.pt"),len(labels))
    for row,p in zip(report["trials"],predictions,strict=True):
        row["prediction"]=labels[p] if p>=0 else None
    report.update(model_id=digest,exploratory=True)
    write_json(target/"unseen.json",report)
    manifest=json.loads((source/"metrics.json").read_text())
    manifest.update(model_id=digest,validation=chosen["validation"],camera_epoch=best,
                    camera_validation=history[best]["camera"],unseen=metrics,unseen_accuracy=metrics["accuracy"])
    write_json(target/"metrics.json",manifest)
    connect.load_connect(target)
    print("Selected",best,metrics,flush=True)


if __name__=="__main__":
    run()
