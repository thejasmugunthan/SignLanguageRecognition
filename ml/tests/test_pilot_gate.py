import pytest

from sign_language.pipeline.pilot_gate import evaluate_gate


@pytest.fixture
def evidence():
    labels = [f"sign-{i}" for i in range(30)]

    def report(errors, **fields):
        return dict(model_id="frozen", trials=[
            dict(target=label, prediction=None if i < errors else label, ms=1999.99)
            for i, label in enumerate(labels)
        ], **fields)

    live = [report(4, participant=p) for p in ("A", "B", "C")]
    live[0]["trials"][0]["ms"] = None
    for row in live[1]["trials"][:3]:
        row["ms"] = 2000
    live[2]["trials"][0]["prediction"] = labels[1]
    return dict(model_id="frozen", labels=labels, unseen=report(3),
                external=report(6, reviewed=True, independent=True), live=live)


def test_exact_thresholds(evidence):
    result = evaluate_gate(**evidence)
    assert result["passed"] and not result["reasons"]
    assert result["under_2000ms"] == 86
    assert result["unseen"]["accuracy"] == .9
    assert result["external"]["accuracy"] == .8
    assert result["live"][2] == dict(participant="C", correct=26, wrong=1,
                                     rejected=3, total=30, accuracy=26/30, under_2000ms=30)


@pytest.mark.parametrize("key", ["model_id", "labels", "unseen", "external", "live"])
def test_missing_evidence(evidence, key):
    evidence[key] = None
    assert not evaluate_gate(**evidence)["passed"]


@pytest.mark.parametrize("change", [
    lambda e: e["labels"].__setitem__(1, e["labels"][0]),
    lambda e: e["external"].update(reviewed="yes"),
    lambda e: e["external"].pop("independent"),
    lambda e: e["live"].pop(),
    lambda e: e["live"][1].update(participant=" a "),
    lambda e: e["live"][2]["trials"].append(e["live"][2]["trials"][0]),
    lambda e: e["live"][0]["trials"][0].update(target="sign-1"),
    lambda e: e["live"][0]["trials"][8].update(prediction=None),
    lambda e: e["live"][1]["trials"][5].pop("ms"),
    lambda e: e["live"][2]["trials"][4].update(ms=2000),
    lambda e: e["live"][2]["trials"][4].update(ms=-1),
    lambda e: e["live"][2]["trials"][4].update(ms=True),
    lambda e: e["live"][2]["trials"][4].update(ms=float("nan")),
    lambda e: e["live"][2]["trials"][4].update(ms=None),
])
def test_invalid_or_insufficient_evidence(evidence, change):
    change(evidence)
    result = evaluate_gate(**evidence)
    assert not result["passed"] and result["reasons"]


@pytest.mark.parametrize("source", ["unseen", "external", "live"])
@pytest.mark.parametrize("change", [
    lambda r: r.update(model_id="changed"),
    lambda r: r["trials"].pop(0),
    lambda r: r["trials"][0].pop("prediction"),
    lambda r: r["trials"][-1].update(prediction="sign-0"),
])
def test_all_sources_must_pass(evidence, source, change):
    change(evidence[source][0] if source == "live" else evidence[source])
    assert not evaluate_gate(**evidence)["passed"]


def test_external_requires_reviewed_fresh_clips(evidence, tmp_path, monkeypatch):
    from scripts import external_connect
    from sign_language.models.connect import sha256

    monkeypatch.setattr(external_connect, "SPLITS_DIR", tmp_path)
    for name in ("train", "validation", "test"):
        (tmp_path / f"{name}.csv").write_text("sha256\n")
    manifest = tmp_path / "trials.csv"
    labels = evidence["labels"]
    lines = ["video,sign,reviewed,independent"]
    for label in labels:
        (tmp_path / label).write_text(label)
        lines.append(f"{label},{label},true,true")
    content = "\n".join(lines)
    manifest.write_text(content)
    assert len(external_connect.reviewed_rows(manifest, labels)) == 30
    for invalid in (content.replace("true,true", "true,false", 1),
                    content.replace("true,true", "false,true", 1),
                    "\n".join(lines[:-1]), content + "\n" + lines[1]):
        manifest.write_text(invalid)
        with pytest.raises(ValueError):
            external_connect.reviewed_rows(manifest, labels)
    manifest.write_text(content)
    (tmp_path / "test.csv").write_text("sha256\n" + sha256(tmp_path / labels[0]))
    with pytest.raises(ValueError, match="previously used"):
        external_connect.reviewed_rows(manifest, labels)


def test_diagnostic_cannot_pass_even_with_perfect_predictions(evidence):
    from types import SimpleNamespace
    from scripts.external_connect import evaluate

    rows = [dict(path=s, sign=s, sha256=s) for s in evidence["labels"]]
    engine = SimpleNamespace(model_id=evidence["model_id"])
    report = evaluate(engine, rows, lambda _, path: {"prediction": {"id": path}}, False)
    assert report["accuracy"] == 1 and not report["reviewed"] and not report["independent"]
    evidence["external"] = report
    assert not evaluate_gate(**evidence)["passed"]


def test_extra_prediction_is_wrong_not_invalid(evidence):
    evidence["live"][2]["trials"][0]["prediction"]="non-demo"
    result=evaluate_gate(**evidence,prediction_labels=evidence["labels"]+["non-demo"])
    assert result["passed"] and result["live"][2]["wrong"]==1
