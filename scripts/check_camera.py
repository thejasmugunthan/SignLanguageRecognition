"""Check actual upload and webcam endpoints without submitting volunteer evidence."""
from pathlib import Path
import json
import requests
from scripts import replay_connect as replay

api = "http://127.0.0.1:8014"
origin = "http://127.0.0.1:5178"


def check():
    replay.origin = origin
    replay.api = api
    labels=requests.get(api+"/vocabulary",timeout=10).json()
    assert len(labels)==500 and sum(s["demo"] for s in labels)==30
    names={s["id"].lower():s["id"] for s in labels}
    rows=[]
    for path in sorted(Path("data/cislr_check").glob("*.mp4")):
        label=names[path.stem.replace("_","")]
        with path.open("rb") as stream:
            r=requests.post(api+"/recognize/video",headers={"Content-Type":"application/octet-stream",
                            "Origin":origin},data=stream,timeout=40)
        r.raise_for_status()
        prediction=(r.json()["prediction"] or {}).get("id")
        cam,ms=replay.replay(path)
        rows.append(dict(target=label,upload=prediction,replay=cam,ms=ms))
        print(label,prediction,cam,round(ms),flush=True)
    assert len(rows)==20
    results=dict(simulated=True, reviewed=False,total=len(rows),fast=sum(r["ms"]<2000 for r in rows))
    for key in ("upload","replay"):
        results[key]=dict(correct=sum(r[key]==r["target"] for r in rows),
                          rejected=sum(r[key] is None for r in rows))
    print(results)
    Path("artifacts/connect/camera_work/transport.json").write_text(json.dumps(dict(**results,rows=rows),indent=2))


if __name__=="__main__":
    check()
