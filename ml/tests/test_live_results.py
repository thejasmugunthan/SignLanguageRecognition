from scripts.live_results import summarize


def test_live_incomplete_and_exact_boundaries():
    rows=[dict(target="hello",prediction="hello",ms=1999.9) for _ in range(26)]
    assert not summarize(rows)["passed"]
    rows.extend(dict(target="hi",prediction=None,ms=ms) for ms in (None,2000,2123,1500))
    report=summarize(rows)
    assert report["passed"] and report["correct"]==26
    assert report["under_two_seconds"]==27
    rows[0]["prediction"]=None
    assert not summarize(rows)["passed"]


def test_no_score_without_attempts():
    assert summarize([])["accuracy"] is None
