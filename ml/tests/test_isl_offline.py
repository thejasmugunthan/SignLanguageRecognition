import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from scripts import isl_archive as archive, isl_features, isl_offline as job, isl_volunteers as volunteers
from sign_language.models import isl50


def sources():
    fixed = json.loads(job.BENCH.read_text())
    reverse = {(u, label): h for h, (u, label, _) in fixed["clips"].items()}
    rows = []
    for number in range(1, 16):
        user = f"user{number:03}"
        for label in archive.LABELS:
            key = reverse.get((user, label), user+label)
            rows.append(dict(path=Path(key), sha256=key, user=user, label=label))
    return rows, fixed


def test_signers_and_fixed_benchmark():
    rows, fixed = sources()
    split = job.partition(rows, archive.LABELS, fixed)
    assert [len(v) for v in split.values()] == [550, 50, 50, 100]
    assert len(set.union(*[{r["user"] for r in v} for v in split.values()])) == 15
    demo = [dict(label=l, prediction=p) for u, l, p in fixed["clips"].values()]
    assert job.summary(demo) == dict(clips=100, correct=22, wrong=29, rejected=49, accuracy=.22)
    with pytest.raises(ValueError, match="Duplicate"):
        job.partition(rows+[rows[0]], archive.LABELS, fixed)
    rows[-1]["sha256"] = "changed"
    with pytest.raises(ValueError, match="benchmark"):
        job.partition(rows, archive.LABELS, fixed)


def test_review_cannot_silently_remove_fixed_clip(tmp_path):
    p = tmp_path/"review.csv"
    p.write_text("sha256,label,signer,decision,reviewer\nabc,Book,user001,rejected,A\n")
    rows = [dict(sha256="abc", label="Book", user="user001")]
    assert job.reviewed_rows(rows, p, {})[0] == []
    with pytest.raises(ValueError, match="disputed"):
        job.reviewed_rows(rows, p, {"abc"})


def test_rejection():
    points = torch.ones(4, 32, 67, 4)
    points[1] = 0
    policy = dict(temperature=1., threshold=.8, evidence_floor=0.)
    logits = torch.tensor([[5., 1.], [5., 1.], [1., 1.], [-20., -40.]])
    assert job.predict(logits, points, policy)[0].tolist() == [0, -1, -1, -1]


def test_expansion_requires_both_gates():
    fixed = dict(clips=100, correct=39, wrong=29)
    rows = [dict(user=i//50, label="a", prediction="a" if i < 128 else None, demo=None)
            for i in range(150)]
    assert volunteers.results(rows, fixed)["expansion_allowed"]
    for bad in (dict(fixed, correct=38), dict(fixed, wrong=30), dict(fixed, clips=99)):
        assert not volunteers.results(rows, bad)["expansion_allowed"]
    rows[0]["prediction"] = None
    assert not volunteers.results(rows, fixed)["expansion_allowed"]


def test_volunteer_manifest(tmp_path):
    p = tmp_path/"trial.csv"
    volunteers.template(p)
    with pytest.raises(ValueError, match="consent"):
        volunteers.validate(p, set())
    with p.open() as f:
        data = list(csv.DictReader(f))
    with p.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        for row in data:
            video = tmp_path/row["video"]
            video.parent.mkdir(exist_ok=True)
            video.write_text(row["video"])
            writer.writerow(dict(row, consent="yes", fresh="yes", first_attempt="yes"))
    assert len(volunteers.validate(p, set())) == 150
    with pytest.raises(ValueError, match="Duplicate"):
        volunteers.validate(p, {job.sha(tmp_path/data[0]["video"])})


def test_offline_autorun_through_report_and_resume(monkeypatch, tmp_path):
    rows, _ = sources()
    class Features:
        def __init__(self, device):
            pass

        def extract(self, path, augment=False):
            return np.ones((4, 512), 'f'), np.ones((32, 67, 4), 'f')

    class Tiny(torch.nn.Module):
        def __init__(self, classes, dropout):
            super().__init__()
            self.fc = torch.nn.Linear(512, classes)

        def forward(self, x, p):
            return self.fc(x[:, 0])

    monkeypatch.setattr(job, "OUT", tmp_path/"out")
    monkeypatch.setattr(job, "DATA", tmp_path)
    (tmp_path/"r3d_18.pth").write_bytes(b"fixture")
    monkeypatch.setattr(job, "device_name", lambda: "cpu")
    monkeypatch.setattr(archive, "verify_local", lambda: rows)
    monkeypatch.setattr(isl_features, "Extractor", Features)
    monkeypatch.setattr(isl50, "Model", Tiny)
    fit = job.fit
    monkeypatch.setattr(job, "fit", lambda *args: fit(*args, epochs=1))
    with patch("requests.sessions.Session.request", side_effect=AssertionError("network")):
        job.runner()
        report = next(job.OUT.glob("*/report.json"))
        result = json.loads(report.read_text())
        assert result["fixed_100"]["clips"] == 100
        assert result["demo_fixed_100"]["correct"] == 22
        assert not result["deployed"] and not result["expansion_allowed"]
        report.unlink()
        monkeypatch.setattr(Features, "extract", Features.extract)
        monkeypatch.setattr(job, "fit", lambda *args: fit(*args, epochs=2))
        job.runner()
        history = json.loads((report.parent/"training.json").read_text())
        assert all(len(t["history"]) == 2 for t in history)
        job.runner()
