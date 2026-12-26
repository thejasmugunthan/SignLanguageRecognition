"""Run held-out videos via unscored HTTP and WebSocket endpoints."""
from time import perf_counter
import argparse
import json
import requests
from scripts import replay_connect
from scripts.amrita_tracks import folder
from scripts.train_amrita import work


def run(port):
    api=f"http://127.0.0.1:{port}"
    origin=f"http://127.0.0.1:{port-2836}"
    replay_connect.api=api
    replay_connect.origin=origin
    items=[r for r in json.loads((folder/"split.json").read_text()) if r["split"]=="test"]
    results=[]
    for row in items:
        video=folder/(row["sha256"]+".mp4")
        with video.open("rb") as f:
            r=requests.post(api+"/recognize/video",data=f,headers={"Content-Type":"application/octet-stream","Origin":origin},timeout=45)
        r.raise_for_status()
        pred=(r.json()["prediction"] or {}).get("id")
        start=perf_counter()
        sim,ms=replay_connect.replay(video)
        wall=(perf_counter()-start)*1000
        results.append(dict(target=row["target"],sha256=row["sha256"],upload=pred,replay=sim,ms=ms,wall_ms=wall))
        print(len(results),len(items),row["target"],pred,sim,round(ms),flush=True)
    summary=dict(simulation=True,total=len(results),under2s=sum(t["ms"]<2000 for t in results))
    for key in ("upload","replay"):
        summary[key]=dict(correct=sum(t[key]==t["target"] for t in results),
                          rejected=sum(t[key] is None for t in results))
    (work/f"transport_{port}.json").write_text(json.dumps(dict(**summary,trials=results),indent=2))
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,choices=(8014,8015,8016,8017,8018),default=8014)
    run(parser.parse_args().port)
