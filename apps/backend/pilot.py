"""Keep first attempts only, without storing camera frames."""
import asyncio
import json
import math
import time
from fastapi import APIRouter, HTTPException, Request, WebSocketDisconnect
from scripts.connect_control import ROOT, PILOT, maybe_start, status, read

router = APIRouter()


def prompts(engine):
    names = set(engine.label_map.values())
    if getattr(engine, "demo50", False):
        demo = read(ROOT / "ml/configs/connect_pilot.json")
        return sorted([n for n in demo if n in names] + sorted(names-set(demo))[:30-len(names.intersection(demo))])
    if len(names) > 30:
        demo = read(ROOT / "ml/configs/connect_pilot.json")
        if len(set(demo)) != 30 or not set(demo) <= names:
            raise ValueError("Incomplete test vocabulary")
        return sorted(demo)
    return sorted(names)


def session(engine, participant):
    if participant not in ("1", "2", "3"):
        raise HTTPException(400, "Invalid participant")
    path = PILOT / engine.model_id / f"live-{participant}.json"
    return path, read(path, dict(model_id=engine.model_id, participant=participant, trials=[]))


@router.get("/pilot/{participant}")
def progress(request: Request, participant: str):
    _, report = session(request.app.state.engine, participant)
    return dict(**report, gate=status())


async def score(socket, engine, frames, classify):
    q = socket.query_params
    path, report = session(engine, q["participant"])
    trials = report["trials"]
    labels = prompts(engine)
    if (q.get("model") != engine.model_id or len(trials) >= len(labels)
            or q.get("target") != labels[len(trials)]):
        await socket.send_json({"error": "Session changed. Reload the page."})
        return
    path.parent.mkdir(exist_ok=True)
    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report))
        tmp.replace(path)
    trial = dict(target=q["target"], prediction=None, ms=None)
    trials.append(trial)
    save()
    start = time.monotonic()
    try:
        result = await asyncio.to_thread(classify, engine, frames)
        minimum = (time.monotonic()-start)*1000
        await socket.send_json(result)
        ms = await asyncio.wait_for(socket.receive_json(), 4)
        if type(ms) in (int, float) and math.isfinite(ms) and ms >= 0:
            trial.update(prediction=(result.get("prediction") or {}).get("id"),
                         ms=max(ms, minimum))
            save()
            await socket.send_json({"saved": True})
    except (WebSocketDisconnect, TimeoutError):
        return
    finally:
        if len(trials) == 30 and not getattr(engine, "demo50", False):
            maybe_start()
