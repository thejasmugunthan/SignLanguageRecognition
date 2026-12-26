"""Freeze selection on validation alone before reading test predictions."""
import json
import torch
from scripts.adapt_connect import train, connect, dest, base, out, load, atomic_write, write_json


def main():
    folder=base/"full_adapt"
    folder.mkdir(exist_ok=True)
    if (folder/"metrics.json").exists():
        raise FileExistsError(folder)
    dev=load(dest/"inputs.pt")[2]
    val=load(out/"validation.pt")
    candidates=[]
    for name,path in [("tuned",dest/"tuned.pt"),("original",base/"full_recovered/best.pt")]:
        state=load(path)
        model=connect.ConnectNet(len(state["labels"]))
        model.load_state_dict(state["weights"])
        net=connect.DualView(model)
        metrics,_=train.evaluate(net,val,500)
        metrics["include"],_=train.evaluate(net,dev,500)
        score=train.validation_score(metrics)
        print(name,score,metrics,flush=True)
        candidates.append((score,name,dict(state,validation=metrics,score=score,dual_view=True,temporal_radius=0)))
    score,name,chosen=max(candidates,key=lambda x:x[0])
    atomic_write(folder/"best.pt",lambda f:torch.save(chosen,f))
    model_id=connect.sha256(folder/"best.pt")
    labels=chosen["labels"]
    write_json(folder/"label_map.json",{s:i for i,s in enumerate(labels)})
    write_json(folder/"selection.json",[dict(name=n,score=s,validation=c["validation"]) for s,n,c in candidates])
    model=connect.ConnectNet(len(labels))
    model.load_state_dict(chosen["weights"])
    metrics,preds=train.evaluate(connect.DualView(model),load(out/"unseen.pt"),500)
    reference=base/"full_recovered"
    report=json.loads((reference/"unseen.json").read_text())
    report.update(model_id=model_id,exploratory=True)
    for row,p in zip(report["trials"],preds,strict=True):
        row["prediction"]=labels[p] if p>=0 else None
    write_json(folder/"unseen.json",report)
    manifest=json.loads((reference/"metrics.json").read_text())
    manifest.update(model_id=model_id,best_epoch=chosen["epoch"],weights_source=name,
                    validation=chosen["validation"],unseen=metrics,unseen_accuracy=metrics["accuracy"],
                    temporal_radius=0,dual_view=True,exploratory=True)
    write_json(folder/"metrics.json",manifest)
    connect.load_connect(folder)
    print("Selected",name,metrics,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    main()
