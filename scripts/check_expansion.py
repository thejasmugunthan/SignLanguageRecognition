"""Paired offline diagnostic on unused takes from held-out recording groups."""
import json
from concurrent.futures import ProcessPoolExecutor


def cache(row):
    from scripts.amrita_tracks import extract, folder
    from scripts.context_cache import process
    extract(row)
    process((folder/(row["sha256"]+".mp4"),0))


def held_out(extra,original):
    groups={(r["target"],r["group"]) for r in original if r["split"]=="test"}
    seen={r["sha256"] for r in original}
    test=[]
    for r in extra:
        if r["sha256"] in seen:
            raise ValueError("Repeated clip")
        seen.add(r["sha256"])
        if r["split"]=="test":
            if (r["target"],r["group"]) not in groups:
                raise ValueError("Unknown test group")
            test.append(r)
    if not test:
        raise ValueError("No test clips")
    return test


if __name__=="__main__":
    from scripts.fuse_context import amrita_pairs, summarize, full, load_connect, write_json, rows
    from scripts.expand_context import work
    test=held_out(json.loads((work/"extra.json").read_text()),rows)
    with ProcessPoolExecutor(2) as pool:
        for i,_ in enumerate(pool.map(cache,test),1):
            print(i,len(test),flush=True)
    report={}
    for variant in ("full_context","full_context_v2"):
        engine=load_connect(full.parent/variant)
        pairs=amrita_pairs(engine,engine.context_net,test,"test")
        report[variant]=dict(model_id=engine.model_id,counts=summarize(pairs,engine.policy),
                             pairs=pairs)
        print(variant,report[variant]["counts"])
    write_json(work/"paired.json",dict(clips=test,models=report))
